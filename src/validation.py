"""
src/validation.py

Model Validation, Drift Monitoring, and Sensitivity Analysis for the IFRS 9 ECL Engine:
  - Population Stability Index (PSI) with standard traffic-light thresholds
  - Hosmer-Lemeshow calibration test (decile-level predicted vs. actual default rates)
  - ECL sensitivity check to LGD and macroeconomic scenario weight shocks
"""

from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2


def compute_psi(
	expected: np.ndarray,
	actual: np.ndarray,
	n_bins: int = 10,
	eps: float = 1e-6,
) -> Tuple[float, str]:
	"""
	Compute Population Stability Index (PSI) between a baseline (expected)
	distribution and a current (actual) distribution using quantile bins
	defined on the expected sample.

	Traffic-light thresholds:
	  - PSI < 0.10        : Green (No significant drift)
	  - 0.10 <= PSI < 0.25: Amber (Moderate drift — investigate)
	  - PSI >= 0.25       : Red   (Significant drift — recalibrate)
	"""
	quantiles = np.linspace(0.0, 1.0, n_bins + 1)
	bin_edges = np.unique(np.quantile(expected, quantiles))
	bin_edges[0] = -np.inf
	bin_edges[-1] = np.inf

	exp_counts, _ = np.histogram(expected, bins=bin_edges)
	act_counts, _ = np.histogram(actual, bins=bin_edges)

	exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, 1.0)
	act_pct = np.clip(act_counts / max(len(actual), 1), eps, 1.0)

	psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

	if psi_val < 0.10:
		status = "GREEN (Stable)"
	elif psi_val < 0.25:
		status = "AMBER (Moderate Drift)"
	else:
		status = "RED (Significant Drift)"

	return round(psi_val, 4), status


def hosmer_lemeshow_test(
	y_true: np.ndarray,
	y_prob: np.ndarray,
	n_bins: int = 10,
) -> Dict[str, Any]:
	"""
	Hosmer-Lemeshow goodness-of-fit test for PD model calibration.
	Groups observations into risk deciles and tests whether predicted
	default counts match observed defaults.
	"""
	df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob})
	df["decile"] = pd.qcut(df["y_prob"], q=n_bins, duplicates="drop")

	grouped = df.groupby("decile", observed=True).agg(
		n=("y_true", "count"),
		obs_defaults=("y_true", "sum"),
		exp_defaults=("y_prob", "sum"),
		mean_pred_pd=("y_prob", "mean"),
		mean_obs_dr=("y_true", "mean"),
	)

	# Chi-squared statistic across bins (df = G - 2)
	eps = 1e-9
	exp_non_def = np.maximum(grouped["n"] - grouped["exp_defaults"], eps)
	exp_def = np.maximum(grouped["exp_defaults"], eps)
	obs_non_def = grouped["n"] - grouped["obs_defaults"]

	hl_stat = float(
		np.sum(
			((grouped["obs_defaults"] - exp_def) ** 2) / exp_def
			+ ((obs_non_def - exp_non_def) ** 2) / exp_non_def
		)
	)
	dof = max(len(grouped) - 2, 1)
	p_value = float(1.0 - chi2.cdf(hl_stat, df=dof))

	return {
		"hl_statistic": round(hl_stat, 4),
		"degrees_of_freedom": dof,
		"p_value": round(p_value, 4),
		"calibrated_at_5pct": p_value >= 0.05,
		"decile_table": grouped.reset_index(drop=True),
	}


def ecl_scenario_sensitivity(ecl_df: pd.DataFrame) -> pd.DataFrame:
	"""
	Evaluate portfolio ECL sensitivity under alternative macroeconomic
	scenario weightings (100% Base, 100% Downside, 100% Upside, and
	a Severe-Weighted stress overlay: 30% Base / 60% Downside / 10% Upside).
	"""
	total_ead = ecl_df["ead_reporting"].sum()
	base_total = ecl_df["ecl_base"].sum()
	up_total = ecl_df["ecl_upside"].sum()
	down_total = ecl_df["ecl_downside"].sum()
	weighted_total = ecl_df["ecl_weighted"].sum()

	severe_overlay = 0.30 * base_total + 0.60 * down_total + 0.10 * up_total

	rows = [
		("Reported Probability-Weighted", weighted_total),
		("100% Upside Scenario", up_total),
		("100% Base Scenario", base_total),
		("100% Downside Scenario", down_total),
		("Severe Weighting (30/60/10)", severe_overlay),
	]

	summary = pd.DataFrame(rows, columns=["scenario_case", "total_ecl"])
	summary["total_ecl"] = summary["total_ecl"].round(2)
	summary["coverage_pct"] = (100.0 * summary["total_ecl"] / total_ead).round(2)
	summary["delta_vs_reported_pct"] = (
		100.0 * (summary["total_ecl"] - weighted_total) / weighted_total
	).round(2)
	return summary


def run_validation_report(processed_dir: str = "data/processed") -> None:
	"""Run drift and sensitivity diagnostics on the latest ECL output."""
	ecl_path = Path(processed_dir) / "ecl_results.csv"
	ecl_df = pd.read_csv(ecl_path)

	psi_pd, psi_status = compute_psi(
		expected=ecl_df["model_orig_pd_12m"].values,
		actual=ecl_df["model_curr_pd_12m"].values,
	)
	sens_df = ecl_scenario_sensitivity(ecl_df)

	print("=== Portfolio Drift Monitoring (Origination vs. Current PD) ===")
	print(f"  PD PSI : {psi_pd:.4f} -> {psi_status}")
	print("\n=== ECL Scenario Sensitivity Analysis ===")
	print(sens_df.to_string(index=False))


if __name__ == "__main__":
	run_validation_report()
