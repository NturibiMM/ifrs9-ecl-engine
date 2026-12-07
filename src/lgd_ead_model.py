"""
src/lgd_ead_model.py

Loss Given Default (LGD) and Exposure at Default (EAD) calculators
for the IFRS 9 Expected Credit Loss (ECL) Engine:
  - Collateral- and scenario-adjusted LGD
  - Annualized EAD schedules using level-payment amortization (term loans)
	and Credit Conversion Factors (revolving / working capital facilities)
"""

from typing import Dict, Any

import numpy as np
import pandas as pd


def compute_scenario_lgd(
	tape_df: pd.DataFrame,
	lgd_cfg: Dict[str, Any],
	scenario_name: str,
) -> np.ndarray:
	"""Compute borrower-level LGD adjusted for collateral and scenario severity."""
	is_secured = tape_df["is_secured"].values.astype(bool)
	ltv = tape_df["ltv"].values

	# Secured loans scale with LTV around a 70% benchmark.
	secured_lgd = lgd_cfg["secured_lgd_base"] + 0.20 * (ltv - 0.70)
	unsecured_lgd = np.full(
		len(tape_df), lgd_cfg["unsecured_lgd_base"], dtype=float
	)
	base_lgd = np.where(is_secured, secured_lgd, unsecured_lgd)

	uplift = lgd_cfg["downturn_lgd_uplift"]
	if scenario_name == "Downside":
		adjusted_lgd = base_lgd + uplift
	elif scenario_name == "Upside":
		adjusted_lgd = base_lgd - 0.5 * uplift
	else:
		adjusted_lgd = base_lgd

	return np.clip(adjusted_lgd, 0.05, 0.95)


def build_ead_schedule(
	tape_df: pd.DataFrame,
	ccf: float,
	max_years: int,
) -> np.ndarray:
	"""Build an (n_loans, max_years) EAD schedule."""
	n_loans = len(tape_df)
	ead_matrix = np.zeros((n_loans, max_years), dtype=float)

	drawn = tape_df["drawn_balance"].values
	undrawn = tape_df["undrawn_limit"].values
	eir = tape_df["eir"].values
	remaining_months = tape_df["remaining_months"].values
	is_revolving = tape_df["segment"].values == "SME_Working_Capital"

	# At t=0, revolving facilities include the CCF-weighted undrawn limit.
	initial_ead = drawn + np.where(is_revolving, ccf * undrawn, 0.0)

	for year in range(max_years):
		months_elapsed = year * 12
		active = remaining_months > months_elapsed
		year_fraction = np.clip(
			(remaining_months - months_elapsed) / 12.0, 0.0, 1.0
		)

		# Outstanding annuity balance factor at the start of the annual bucket.
		monthly_rate = eir / 12.0
		term_months = np.maximum(remaining_months, 1)
		elapsed_months = np.minimum(months_elapsed, term_months)
		power_n = np.power(1.0 + monthly_rate, term_months)
		power_k = np.power(1.0 + monthly_rate, elapsed_months)
		amortization_factor = np.where(
			monthly_rate > 1e-8,
			(power_n - power_k) / np.maximum(power_n - 1.0, 1e-8),
			1.0 - elapsed_months / term_months,
		)
		amortization_factor = np.clip(amortization_factor, 0.0, 1.0)

		# Term loans amortize; revolving facilities retain their EAD to maturity.
		exposure = np.where(
			is_revolving, initial_ead, initial_ead * amortization_factor
		)
		ead_matrix[:, year] = np.where(
			active, exposure * year_fraction, 0.0
		)

	return ead_matrix
