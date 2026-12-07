"""Generate reproducible synthetic datasets for the IFRS 9 ECL pipeline."""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str = "config/model_params.yaml") -> Dict[str, Any]:
	with open(config_path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def sigmoid(x: np.ndarray) -> np.ndarray:
	return 1.0 / (1.0 + np.exp(-x))


def generate_historical_macro(
	n_quarters: int, reporting_date: str, rng: np.random.Generator
) -> pd.DataFrame:
	"""Generate quarterly macroeconomic series and portfolio default rates."""
	if n_quarters < 1:
		raise ValueError("n_quarters must be at least 1")

	dates = pd.date_range(end=reporting_date, periods=n_quarters, freq="QE")
	gdp = np.zeros(n_quarters)
	inflation = np.zeros(n_quarters)
	policy_rate = np.zeros(n_quarters)
	gdp[0], inflation[0], policy_rate[0] = 0.052, 0.055, 0.105

	cov_matrix = np.array([
		[0.00010, -0.00005, -0.00004],
		[-0.00005, 0.00014, 0.00009],
		[-0.00004, 0.00009, 0.00010],
	])
	shocks = rng.multivariate_normal([0, 0, 0], cov_matrix, size=n_quarters)
	for t in range(1, n_quarters):
		gdp[t] = 0.70 * gdp[t - 1] + 0.30 * 0.052 + shocks[t, 0]
		inflation[t] = 0.75 * inflation[t - 1] + 0.25 * 0.055 + shocks[t, 1]
		policy_rate[t] = 0.80 * policy_rate[t - 1] + 0.20 * 0.105 + shocks[t, 2]

	stress_idx = n_quarters // 2
	stress = np.array([0.028, 0.032, 0.018])[: min(3, n_quarters - stress_idx)]
	gdp[stress_idx : stress_idx + len(stress)] -= stress
	stress = np.array([0.025, 0.035, 0.020])[: min(3, n_quarters - stress_idx)]
	inflation[stress_idx : stress_idx + len(stress)] += stress
	stress = np.array([0.020, 0.030, 0.025])[: min(3, n_quarters - stress_idx)]
	policy_rate[stress_idx : stress_idx + len(stress)] += stress

	latent_stress = (
		-3.55
		- 18.0 * (gdp - 0.052)
		+ 8.5 * (inflation - 0.055)
		+ 6.0 * (policy_rate - 0.105)
		+ rng.normal(0, 0.08, size=n_quarters)
	)
	return pd.DataFrame({
		"quarter_end": dates,
		"gdp_growth": np.round(gdp, 4),
		"inflation": np.round(inflation, 4),
		"policy_rate": np.round(policy_rate, 4),
		"observed_default_rate": np.round(sigmoid(latent_stress), 5),
	})


def generate_borrower_features(
	n_loans: int, segments_cfg: Dict[str, Any], rng: np.random.Generator
) -> pd.DataFrame:
	"""Generate borrower- and facility-level risk features."""
	if n_loans < 0:
		raise ValueError("n_loans must not be negative")
	seg_names = list(segments_cfg)
	if n_loans and not seg_names:
		raise ValueError("segments_cfg must contain at least one segment")
	weights = np.asarray([segments_cfg[s]["weight"] for s in seg_names], dtype=float)
	if seg_names and (np.any(weights < 0) or not np.isclose(weights.sum(), 1.0)):
		raise ValueError("segment weights must be non-negative and sum to 1")
	segments = rng.choice(seg_names, size=n_loans, p=weights) if n_loans else []

	records = []
	for i, seg in enumerate(segments):
		cfg = segments_cfg[seg]
		is_secured = int(rng.random() < cfg["secured_ratio"])
		bureau_score = np.clip(rng.normal(660, 75), 350, 850)
		dti = np.clip(rng.beta(2.5, 4.5) * 0.85, 0.05, 0.85)
		ltv = np.clip(rng.normal(0.72, 0.15), 0.20, 1.05) if is_secured else 1.00
		utilization = np.clip(rng.beta(2.0, 3.0), 0.02, 1.00)
		tenure_months = int(np.clip(rng.exponential(36), 3, 180))

		balance = float(np.round(rng.lognormal(np.log(cfg["mean_balance"]), 0.45), 2))
		undrawn_limit = float(
			np.round(balance * rng.uniform(0.0, 0.35), 2)
			if seg == "SME_Working_Capital" else 0.0
		)
		eir = float(np.round(np.clip(rng.normal(cfg["mean_eir"], 0.018), 0.08, 0.24), 4))
		orig_term = int(np.clip(rng.normal(cfg["mean_term_months"], 12), 12, 240))
		months_on_book = int(rng.integers(1, max(2, orig_term - 3)))
		remaining_months = orig_term - months_on_book

		seg_intercept = np.log(cfg["base_pd"] / (1.0 - cfg["base_pd"]))
		logit_pd_orig = (
			seg_intercept
			- 0.012 * (bureau_score - 660)
			+ 2.40 * (dti - 0.35)
			+ 1.35 * (utilization - 0.40)
			+ 0.80 * (ltv - 0.70) * is_secured
			- 0.008 * (tenure_months - 36)
		)
		origination_pd = float(sigmoid(logit_pd_orig))
		records.append({
			"loan_id": f"LN-{i + 1:06d}",
			"segment": seg,
			"is_secured": is_secured,
			"bureau_score": round(bureau_score, 1),
			"dti": round(dti, 4),
			"ltv": round(ltv, 4),
			"utilization": round(utilization, 4),
			"tenure_months": tenure_months,
			"drawn_balance": balance,
			"undrawn_limit": undrawn_limit,
			"eir": eir,
			"orig_term_months": orig_term,
			"remaining_months": remaining_months,
			"origination_pd": round(origination_pd, 6),
		})
	return pd.DataFrame(records)


def build_datasets(
	config_path: str = "config/model_params.yaml", out_dir: str = "data/raw"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	cfg = load_config(config_path)
	rng = np.random.default_rng(cfg["project"]["random_seed"])
	out_path = Path(out_dir)
	out_path.mkdir(parents=True, exist_ok=True)

	macro_df = generate_historical_macro(
		cfg["portfolio_generation"]["n_historical_quarters"],
		cfg["project"]["reporting_date"], rng,
	)
	n_loans = cfg["portfolio_generation"]["n_loans"]
	segments_cfg = cfg["portfolio_generation"]["segments"]
	dev_df = generate_borrower_features(n_loans * 2, segments_cfg, rng)
	dev_df["cohort_year"] = rng.choice([2021, 2022, 2023, 2024, 2025], size=len(dev_df))
	dev_df["default_12m"] = (
		rng.random(len(dev_df)) < dev_df["origination_pd"]
	).astype(int)

	tape_df = generate_borrower_features(n_loans, segments_cfg, rng)
	score_drift = rng.normal(-5.0, 45.0, size=len(tape_df))
	tape_df["current_bureau_score"] = np.clip(
		tape_df["bureau_score"] + score_drift, 320, 850
	).round(1)
	tape_df["current_dti"] = np.clip(
		tape_df["dti"] + rng.normal(0.01, 0.06, size=len(tape_df)), 0.05, 0.95
	).round(4)

	distress_prob = sigmoid(-4.2 - 0.015 * (tape_df["current_bureau_score"] - 620))
	u = rng.random(len(tape_df))
	dpd = np.zeros(len(tape_df), dtype=int)
	dpd = np.where(u < distress_prob * 0.35, rng.integers(91, 180, size=len(tape_df)), dpd)
	dpd = np.where((dpd == 0) & (u < distress_prob), rng.integers(31, 89, size=len(tape_df)), dpd)
	dpd = np.where((dpd == 0) & (u < distress_prob * 1.6), rng.integers(1, 29, size=len(tape_df)), dpd)
	tape_df["dpd"] = dpd

	macro_df.to_csv(out_path / "historical_macro.csv", index=False)
	dev_df.to_csv(out_path / "development_sample.csv", index=False)
	tape_df.to_csv(out_path / "reporting_loan_tape.csv", index=False)

	print(f"Generated datasets in '{out_path}':")
	print(f"  - historical_macro.csv   : {len(macro_df):,} quarters")
	print(
		f"  - development_sample.csv : {len(dev_df):,} loans "
		f"(Default rate: {dev_df['default_12m'].mean():.2%})"
	)
	print(
		f"  - reporting_loan_tape.csv: {len(tape_df):,} active loans "
		f"(DPD>=30: {(tape_df['dpd'] >= 30).mean():.2%}, "
		f"DPD>=90: {(tape_df['dpd'] >= 90).mean():.2%})"
	)
	return macro_df, dev_df, tape_df


if __name__ == "__main__":
	build_datasets()
