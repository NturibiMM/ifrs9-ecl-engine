"""
src/pd_model.py

Probability of Default (PD) modeling module for the IFRS 9 ECL Engine:
  1. Through-the-Cycle (TTC) PD Model (Logistic Regression with OOT validation)
  2. Macroeconomic Satellite Model (Logit-link OLS linking macro drivers to default rates)
  3. Point-in-Time (PIT) Multi-Year PD Term Structure Builder (conditional & unconditional PDs)
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(config_path: str = "config/model_params.yaml") -> Dict[str, Any]:
	with open(config_path, "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
	p_clipped = np.clip(p, eps, 1.0 - eps)
	return np.log(p_clipped / (1.0 - p_clipped))


def sigmoid(x: np.ndarray) -> np.ndarray:
	return 1.0 / (1.0 + np.exp(-x))


def compute_discrimination_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
	"""Compute AUROC, Gini coefficient, and Kolmogorov-Smirnov (KS) statistic."""
	auroc = float(roc_auc_score(y_true, y_prob))
	gini = 2.0 * auroc - 1.0
	fpr, tpr, _ = roc_curve(y_true, y_prob)
	ks = float(np.max(tpr - fpr))
	return {"auroc": round(auroc, 4), "gini": round(gini, 4), "ks": round(ks, 4)}


class TTCPDModel:
	"""
	Through-the-Cycle (TTC) 12-Month PD Model.
	Uses a scikit-learn Pipeline (StandardScaler + OneHotEncoder + LogisticRegression).
	"""

	NUMERICAL_FEATURES = ["bureau_score", "dti", "ltv", "utilization", "tenure_months", "is_secured"]
	CATEGORICAL_FEATURES = ["segment"]

	def __init__(self, random_state: int = 42):
		preprocessor = ColumnTransformer(
			transformers=[
				("num", StandardScaler(), self.NUMERICAL_FEATURES),
				("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), self.CATEGORICAL_FEATURES),
			]
		)
		self.pipeline = Pipeline(
			steps=[
				("preprocessor", preprocessor),
				("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
			]
		)
		self.validation_metrics_: Dict[str, Dict[str, float]] = {}

	def fit_and_validate(self, dev_df: pd.DataFrame, oot_year: int = 2025) -> Dict[str, Dict[str, float]]:
		"""Train on historical cohorts (< oot_year) and validate Out-of-Time (== oot_year)."""
		features = self.NUMERICAL_FEATURES + self.CATEGORICAL_FEATURES
		train_df = dev_df[dev_df["cohort_year"] < oot_year]
		oot_df = dev_df[dev_df["cohort_year"] == oot_year]

		X_train, y_train = train_df[features], train_df["default_12m"].values
		X_oot, y_oot = oot_df[features], oot_df["default_12m"].values

		self.pipeline.fit(X_train, y_train)

		train_probs = self.pipeline.predict_proba(X_train)[:, 1]
		oot_probs = self.pipeline.predict_proba(X_oot)[:, 1]

		self.validation_metrics_ = {
			"in_sample": compute_discrimination_metrics(y_train, train_probs),
			"out_of_time": compute_discrimination_metrics(y_oot, oot_probs),
			"calibration": {
				"train_actual_dr": round(float(y_train.mean()), 5),
				"train_pred_pd": round(float(train_probs.mean()), 5),
				"oot_actual_dr": round(float(y_oot.mean()), 5),
				"oot_pred_pd": round(float(oot_probs.mean()), 5),
			},
		}
		return self.validation_metrics_

	def predict_pd(self, df: pd.DataFrame, use_current_features: bool = False) -> np.ndarray:
		"""
		Score 12-month TTC PD.
		If use_current_features=True, maps reporting-date drifted features
		('current_bureau_score', 'current_dti') onto the model's feature schema.
		"""
		scored_df = df.copy()
		if use_current_features:
			scored_df["bureau_score"] = scored_df["current_bureau_score"]
			scored_df["dti"] = scored_df["current_dti"]

		features = self.NUMERICAL_FEATURES + self.CATEGORICAL_FEATURES
		return self.pipeline.predict_proba(scored_df[features])[:, 1]


class MacroSatelliteModel:
	"""
	Macroeconomic Satellite Model linking macroeconomic variables to
	portfolio-level default rates in logit space.
	"""

	MACRO_FEATURES = ["gdp_growth", "inflation", "policy_rate"]

	def __init__(self):
		self.model = LinearRegression()
		self.long_run_logit_dr_: float = 0.0
		self.r_squared_: float = 0.0

	def fit(self, macro_df: pd.DataFrame) -> Dict[str, Any]:
		"""Fit OLS on logit(observed_default_rate) ~ macro variables."""
		X = macro_df[self.MACRO_FEATURES].values
		y_logit = logit(macro_df["observed_default_rate"].values)

		self.model.fit(X, y_logit)
		self.r_squared_ = float(self.model.score(X, y_logit))
		self.long_run_logit_dr_ = float(np.mean(self.model.predict(X)))

		coefs = dict(zip(self.MACRO_FEATURES, np.round(self.model.coef_, 4)))
		return {
			"r_squared": round(self.r_squared_, 4),
			"intercept": round(float(self.model.intercept_), 4),
			"coefficients": coefs,
			"long_run_dr": round(float(sigmoid(self.long_run_logit_dr_)), 5),
		}

	def project_logit_shifts(self, scenarios_cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
		"""
		Compute annual logit PD shifts (scenario_logit - long_run_logit)
		for each macroeconomic scenario over the forecast horizon.
		"""
		shifts: Dict[str, np.ndarray] = {}
		for scen_name, scen_data in scenarios_cfg.items():
			X_scen = np.column_stack([
				scen_data["gdp_growth"],
				scen_data["inflation"],
				scen_data["policy_rate"],
			])
			pred_logit = self.model.predict(X_scen)
			shifts[scen_name] = pred_logit - self.long_run_logit_dr_
		return shifts


def build_pit_term_structures(
	ttc_pd_12m: np.ndarray,
	logit_shifts: Dict[str, np.ndarray],
	max_years: int = 15,
) -> Dict[str, Dict[str, np.ndarray]]:
	"""
	Construct annual Point-in-Time (PIT) PD term structures for every loan
	across all macroeconomic scenarios.

	Beyond the reasonable-and-supportable forecast horizon (len(shift_vector)),
	the shift reverts to 0.0 (long-run TTC PD).

	Returns a nested dict:
	  term_structures[scenario]["conditional_pd"]   -> shape (n_loans, max_years)
	  term_structures[scenario]["unconditional_pd"] -> shape (n_loans, max_years)
	  term_structures[scenario]["cumulative_pd"]    -> shape (n_loans, max_years)
	"""
	n_loans = len(ttc_pd_12m)
	base_logit = logit(ttc_pd_12m)[:, np.newaxis]  # shape (n_loans, 1)
	term_structures: Dict[str, Dict[str, np.ndarray]] = {}

	for scen_name, shifts in logit_shifts.items():
		horizon = len(shifts)
		full_shifts = np.zeros(max_years, dtype=float)
		full_shifts[: min(horizon, max_years)] = shifts[: min(horizon, max_years)]

		# Conditional annual PIT PD: P(Default in year t | Survived to t-1)
		cond_pd = sigmoid(base_logit + full_shifts[np.newaxis, :])

		# Survival probability up to start of year t: S(t-1)
		survival = np.cumprod(1.0 - cond_pd, axis=1)
		survival_prev = np.hstack([np.ones((n_loans, 1)), survival[:, :-1]])

		# Unconditional (marginal) PD in year t: S(t-1) * cond_pd(t)
		uncond_pd = survival_prev * cond_pd
		cum_pd = np.cumsum(uncond_pd, axis=1)

		term_structures[scen_name] = {
			"conditional_pd": cond_pd,
			"unconditional_pd": uncond_pd,
			"cumulative_pd": cum_pd,
		}

	return term_structures


def run_pd_pipeline(
	config_path: str = "config/model_params.yaml",
	raw_dir: str = "data/raw",
	processed_dir: str = "data/processed",
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
	"""End-to-end execution of TTC PD, Macro Satellite, and PIT Term Structure generation."""
	cfg = load_config(config_path)
	raw_path = Path(raw_dir)
	out_path = Path(processed_dir)
	out_path.mkdir(parents=True, exist_ok=True)

	macro_df = pd.read_csv(raw_path / "historical_macro.csv")
	dev_df = pd.read_csv(raw_path / "development_sample.csv")
	tape_df = pd.read_csv(raw_path / "reporting_loan_tape.csv")

	# 1. Fit & Validate TTC PD Model
	ttc_model = TTCPDModel(random_state=cfg["project"]["random_seed"])
	val_metrics = ttc_model.fit_and_validate(dev_df, oot_year=2025)

	# Score both origination TTC PD and current reporting-date TTC PD on active tape
	tape_df["model_orig_pd_12m"] = np.round(ttc_model.predict_pd(tape_df, use_current_features=False), 6)
	tape_df["model_curr_pd_12m"] = np.round(ttc_model.predict_pd(tape_df, use_current_features=True), 6)

	# 2. Fit Macro Satellite Model & Project Logit Shifts
	macro_model = MacroSatelliteModel()
	macro_summary = macro_model.fit(macro_df)
	logit_shifts = macro_model.project_logit_shifts(cfg["macro_scenarios"])

	# 3. Build PIT Term Structures up to max remaining maturity in the portfolio
	max_years = int(np.ceil(tape_df["remaining_months"].max() / 12.0))
	term_structures = build_pit_term_structures(
		ttc_pd_12m=tape_df["model_curr_pd_12m"].values,
		logit_shifts=logit_shifts,
		max_years=max_years,
	)

	# Attach Year-1 PIT PDs per scenario to the scored tape for quick diagnostics
	for scen_name, ts in term_structures.items():
		tape_df[f"pit_pd_12m_{scen_name.lower()}"] = np.round(ts["conditional_pd"][:, 0], 6)

	tape_df.to_csv(out_path / "scored_loan_tape.csv", index=False)

	print("=== TTC PD Model Validation ===")
	print(f"  In-Sample   : {val_metrics['in_sample']}")
	print(f"  Out-of-Time : {val_metrics['out_of_time']}")
	print(f"  Calibration : {val_metrics['calibration']}")
	print("\n=== Macro Satellite Model ===")
	print(f"  R-squared   : {macro_summary['r_squared']}")
	print(f"  Coefficients: {macro_summary['coefficients']}")
	print(f"\nSaved scored loan tape to '{out_path / 'scored_loan_tape.csv'}'")

	return tape_df, term_structures


if __name__ == "__main__":
	run_pd_pipeline()
