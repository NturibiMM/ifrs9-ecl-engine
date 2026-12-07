"""
src/staging_engine.py

IFRS 9 Staging and Expected Credit Loss (ECL) Calculation Engine:
  - Assigns Stage 1, Stage 2 (SICR + 30 DPD backstop), and Stage 3 (90+ DPD)
  - Computes 12-Month ECL (Stage 1), Lifetime ECL (Stage 2), and
	Credit-Impaired ECL (Stage 3) discounted at the Effective Interest Rate (EIR)
  - Aggregates probability-weighted ECL across Base, Upside, and Downside scenarios
"""

from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import yaml

from src.pd_model import run_pd_pipeline
from src.lgd_ead_model import compute_scenario_lgd, build_ead_schedule


def load_config(config_path: str = "config/model_params.yaml") -> Dict[str, Any]:
	with open(config_path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def assign_ifrs9_stages(tape_df: pd.DataFrame, staging_cfg: Dict[str, Any]) -> pd.DataFrame:
	"""Classify each loan into IFRS 9 Stage 1, 2, or 3 with an explicit audit reason."""
	df = tape_df.copy()

	dpd = df["dpd"].values
	orig_pd = df["model_orig_pd_12m"].values
	curr_pd = df["model_curr_pd_12m"].values

	rel_mult = staging_cfg["sicr_relative_pd_multiplier"]
	abs_inc = staging_cfg["sicr_absolute_pd_increase"]
	dpd_s2 = staging_cfg["dpd_stage2_backstop"]
	dpd_s3 = staging_cfg["dpd_stage3_default"]

	is_stage3 = dpd >= dpd_s3
	is_dpd_s2 = (~is_stage3) & (dpd >= dpd_s2)
	is_sicr_pd = (~is_stage3) & (~is_dpd_s2) & (
		(curr_pd >= orig_pd * rel_mult) | ((curr_pd - orig_pd) >= abs_inc)
	)

	stage = np.ones(len(df), dtype=int)
	stage = np.where(is_dpd_s2 | is_sicr_pd, 2, stage)
	stage = np.where(is_stage3, 3, stage)

	reason = np.full(len(df), "Performing", dtype=object)
	reason = np.where(is_sicr_pd, "SICR_PD_Trigger", reason)
	reason = np.where(is_dpd_s2, "DPD_30_Backstop", reason)
	reason = np.where(is_stage3, "Default_90_DPD", reason)

	df["ifrs9_stage"] = stage
	df["staging_reason"] = reason
	return df


def compute_ecl(
	staged_df: pd.DataFrame,
	term_structures: Dict[str, Dict[str, np.ndarray]],
	cfg: Dict[str, Any],
) -> pd.DataFrame:
	"""Compute scenario-specific and probability-weighted IFRS 9 ECL for every loan."""
	df = staged_df.copy()
	lgd_cfg = cfg["lgd_ead_assumptions"]
	scenarios_cfg = cfg["macro_scenarios"]

	first_scen = next(iter(term_structures.values()))
	max_years = first_scen["unconditional_pd"].shape[1]

	# Build EAD schedule (n_loans, max_years) and reporting-date EAD_0.
	ead_schedule = build_ead_schedule(df, ccf=lgd_cfg["revolving_ccf"], max_years=max_years)
	ead_0 = df["drawn_balance"].values + np.where(
		df["segment"].values == "SME_Working_Capital",
		lgd_cfg["revolving_ccf"] * df["undrawn_limit"].values,
		0.0,
	)
	df["ead_reporting"] = np.round(ead_0, 2)

	# Discount using the mid-year default convention.
	eir = df["eir"].values[:, np.newaxis]
	t_grid = np.arange(1, max_years + 1, dtype=float)[np.newaxis, :] - 0.5
	discount_factors = 1.0 / np.power(1.0 + eir, t_grid)

	stage = df["ifrs9_stage"].values
	weighted_ecl = np.zeros(len(df), dtype=float)
	total_weight = sum(s["weight"] for s in scenarios_cfg.values())
	if not np.isclose(total_weight, 1.0):
		raise ValueError(f"Scenario weights must sum to 1.0, got {total_weight:.4f}")

	for scen_name, scen_params in scenarios_cfg.items():
		weight = scen_params["weight"]
		uncond_pd = term_structures[scen_name]["unconditional_pd"]
		lgd = compute_scenario_lgd(df, lgd_cfg, scen_name)

		annual_el = uncond_pd * lgd[:, np.newaxis] * ead_schedule * discount_factors

		ecl_stage1 = annual_el[:, 0]
		ecl_stage2 = np.sum(annual_el, axis=1)
		ecl_stage3 = lgd * ead_0

		scen_ecl = np.where(
			stage == 1,
			ecl_stage1,
			np.where(stage == 2, ecl_stage2, ecl_stage3),
		)

		df[f"ecl_{scen_name.lower()}"] = np.round(scen_ecl, 2)
		weighted_ecl += weight * scen_ecl

	df["ecl_weighted"] = np.round(weighted_ecl, 2)
	df["coverage_ratio"] = np.round(
		df["ecl_weighted"] / np.maximum(df["ead_reporting"], 1e-6), 6
	)
	return df


def summarize_ecl(ecl_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
	"""Produce executive IFRS 9 summary tables by Stage and by Segment."""
	stage_summary = (
		ecl_df.groupby("ifrs9_stage")
		.agg(
			loan_count=("loan_id", "count"),
			total_ead=("ead_reporting", "sum"),
			ecl_base=("ecl_base", "sum"),
			ecl_downside=("ecl_downside", "sum"),
			ecl_weighted=("ecl_weighted", "sum"),
		)
		.reset_index()
	)
	stage_summary["coverage_pct"] = (
		100.0 * stage_summary["ecl_weighted"] / stage_summary["total_ead"]
	).round(2)

	seg_summary = (
		ecl_df.groupby("segment")
		.agg(
			loan_count=("loan_id", "count"),
			total_ead=("ead_reporting", "sum"),
			ecl_weighted=("ecl_weighted", "sum"),
		)
		.reset_index()
	)
	seg_summary["coverage_pct"] = (
		100.0 * seg_summary["ecl_weighted"] / seg_summary["total_ead"]
	).round(2)

	return stage_summary, seg_summary


def run_ecl_engine(
	config_path: str = "config/model_params.yaml",
	raw_dir: str = "data/raw",
	processed_dir: str = "data/processed",
) -> pd.DataFrame:
	"""Full end-to-end execution: PD -> Staging -> LGD/EAD -> Weighted ECL."""
	cfg = load_config(config_path)
	out_path = Path(processed_dir)
	out_path.mkdir(parents=True, exist_ok=True)

	tape_df, term_structures = run_pd_pipeline(config_path, raw_dir, processed_dir)
	staged_df = assign_ifrs9_stages(tape_df, cfg["ifrs9_staging"])
	ecl_df = compute_ecl(staged_df, term_structures, cfg)

	ecl_df.to_csv(out_path / "ecl_results.csv", index=False)

	stage_summary, seg_summary = summarize_ecl(ecl_df)
	print("\n=== IFRS 9 ECL Summary by Stage ===")
	print(stage_summary.to_string(index=False))
	print("\n=== IFRS 9 ECL Summary by Segment ===")
	print(seg_summary.to_string(index=False))
	print(f"\nSaved full loan-level ECL output to '{out_path / 'ecl_results.csv'}'")

	return ecl_df


if __name__ == "__main__":
	run_ecl_engine()
