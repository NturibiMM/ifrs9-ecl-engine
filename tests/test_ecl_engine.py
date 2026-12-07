"""
tests/test_ecl_engine.py

Pytest unit tests verifying core mathematical, statistical, and IFRS 9
business-logic invariants of the ECL engine.
"""

import numpy as np
import pandas as pd
import pytest

from src.pd_model import build_pit_term_structures
from src.staging_engine import assign_ifrs9_stages, compute_ecl
from src.validation import compute_psi


@pytest.fixture
def sample_config():
	return {
		"ifrs9_staging": {
			"sicr_relative_pd_multiplier": 2.0,
			"sicr_absolute_pd_increase": 0.015,
			"dpd_stage2_backstop": 30,
			"dpd_stage3_default": 90,
		},
		"lgd_ead_assumptions": {
			"secured_lgd_base": 0.30,
			"unsecured_lgd_base": 0.65,
			"downturn_lgd_uplift": 0.10,
			"revolving_ccf": 0.75,
		},
		"macro_scenarios": {
			"Base": {"weight": 0.50},
			"Upside": {"weight": 0.20},
			"Downside": {"weight": 0.30},
		},
	}


@pytest.fixture
def sample_tape():
	return pd.DataFrame({
		"loan_id": ["LN-1", "LN-2", "LN-3", "LN-4"],
		"segment": ["Retail_Personal", "SME_Working_Capital", "Mortgage", "Retail_Personal"],
		"is_secured": [0, 1, 1, 0],
		"ltv": [1.0, 0.70, 0.65, 1.0],
		"drawn_balance": [500_000.0, 2_000_000.0, 10_000_000.0, 300_000.0],
		"undrawn_limit": [0.0, 500_000.0, 0.0, 0.0],
		"eir": [0.16, 0.14, 0.12, 0.17],
		"remaining_months": [36, 24, 120, 48],
		"model_orig_pd_12m": [0.02, 0.02, 0.01, 0.03],
		"model_curr_pd_12m": [0.021, 0.055, 0.011, 0.09],  # LN-2 triggers SICR (>2x)
		"dpd": [0, 10, 45, 120],  # LN-3: 30+ DPD, LN-4: 90+ DPD
	})


def test_pit_term_structure_probabilities_valid():
	ttc_pd = np.array([0.02, 0.05, 0.10])
	logit_shifts = {
		"Upside": np.array([-0.25, -0.20, -0.10]),
		"Base": np.array([0.0, 0.0, 0.0]),
		"Downside": np.array([0.45, 0.35, 0.20]),
	}
	ts = build_pit_term_structures(ttc_pd, logit_shifts, max_years=5)

	for mats in ts.values():
		uncond = mats["unconditional_pd"]
		cum = mats["cumulative_pd"]
		assert np.all(uncond >= 0.0) and np.all(uncond <= 1.0)
		assert np.all(cum[:, -1] <= 1.0 + 1e-9)

	# Monotonicity across macro severity: Upside < Base < Downside in Year 1
	assert np.all(ts["Upside"]["conditional_pd"][:, 0] < ts["Base"]["conditional_pd"][:, 0])
	assert np.all(ts["Base"]["conditional_pd"][:, 0] < ts["Downside"]["conditional_pd"][:, 0])


def test_ifrs9_staging_rules(sample_tape, sample_config):
	staged = assign_ifrs9_stages(sample_tape, sample_config["ifrs9_staging"])
	assert list(staged["ifrs9_stage"]) == [1, 2, 2, 3]
	assert list(staged["staging_reason"]) == [
		"Performing",
		"SICR_PD_Trigger",
		"DPD_30_Backstop",
		"Default_90_DPD",
	]


def test_ecl_monotonicity_and_stage3_identity(sample_tape, sample_config):
	staged = assign_ifrs9_stages(sample_tape, sample_config["ifrs9_staging"])
	logit_shifts = {
		"Upside": np.array([-0.20, -0.15]),
		"Base": np.array([0.0, 0.0]),
		"Downside": np.array([0.40, 0.30]),
	}
	ts = build_pit_term_structures(staged["model_curr_pd_12m"].values, logit_shifts, max_years=10)
	ecl_df = compute_ecl(staged, ts, sample_config)

	# Scenario ordering: Upside <= Base <= Downside for every loan
	assert np.all(ecl_df["ecl_upside"] <= ecl_df["ecl_base"])
	assert np.all(ecl_df["ecl_base"] <= ecl_df["ecl_downside"])

	# Stage 3 ECL must equal LGD_base * EAD_0 in Base scenario (PD = 100%)
	stage3_row = ecl_df[ecl_df["ifrs9_stage"] == 3].iloc[0]
	expected_lgd = sample_config["lgd_ead_assumptions"]["unsecured_lgd_base"]
	assert np.isclose(stage3_row["ecl_base"], expected_lgd * stage3_row["ead_reporting"], rtol=1e-4)

	# Weighted ECL equals exact probability-weighted average
	expected_weighted = (
		0.50 * ecl_df["ecl_base"]
		+ 0.20 * ecl_df["ecl_upside"]
		+ 0.30 * ecl_df["ecl_downside"]
	)
	assert np.allclose(ecl_df["ecl_weighted"], expected_weighted, atol=0.05)


def test_invalid_scenario_weights_raise(sample_tape, sample_config):
	bad_cfg = dict(sample_config)
	bad_cfg["macro_scenarios"] = {"Base": {"weight": 0.60}, "Downside": {"weight": 0.60}}
	staged = assign_ifrs9_stages(sample_tape, sample_config["ifrs9_staging"])
	ts = build_pit_term_structures(
		staged["model_curr_pd_12m"].values,
		{"Base": np.array([0.0]), "Downside": np.array([0.3])},
		max_years=5,
	)
	with pytest.raises(ValueError, match="Scenario weights must sum to 1.0"):
		compute_ecl(staged, ts, bad_cfg)


def test_psi_identical_distributions_is_zero():
	rng = np.random.default_rng(42)
	dist = rng.beta(2, 10, size=2000)
	psi_val, status = compute_psi(dist, dist)
	assert np.isclose(psi_val, 0.0, atol=1e-6)
	assert "GREEN" in status
