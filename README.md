```markdown
# IFRS 9 Expected Credit Loss (ECL) Engine

A modular, parameterized Python credit risk modeling engine implementing end-to-end **IFRS 9 Expected Credit Loss (ECL)** estimation, macroeconomic scenario integration, staging logic, and independent model validation diagnostics.

Designed to mirror production banking and DFI risk architectures—separating configuration, data generation, statistical modeling, cash-flow discounting, and automated unit testing.

---

## Key Capabilities

* **Through-the-Cycle (TTC) PD Modeling:** Regularized logistic regression pipeline with Out-of-Time (OOT) validation reporting AUROC, Gini, KS statistic, and calibration alignment.
* **Macroeconomic Satellite & PIT Term Structures:** Logit-link OLS linking historical portfolio default rates to GDP growth, inflation, and policy rates—projecting multi-year conditional, unconditional, and cumulative Point-in-Time (PIT) PDs across **Base**, **Upside**, and **Downside** scenarios with long-run TTC reversion.
* **LGD & EAD Modeling:** Collateral- and scenario-adjusted Loss Given Default (LGD) paired with level-payment annuity amortization schedules for term loans and Credit Conversion Factors (CCF) for revolving SME facilities.
* **IFRS 9 Staging & Discounting:** Automated Stage 1 / 2 / 3 classification (relative & absolute SICR PD triggers + 30/90 DPD backstops) with full audit-trail reasons and mid-year Effective Interest Rate (EIR) discounting.
* **Model Validation & Governance:** Population Stability Index (PSI) drift monitoring, Hosmer-Lemeshow calibration testing, scenario-weight sensitivity analysis, and `pytest` mathematical invariant checks.

---

## Repository Structure

```text
ifrs9-ecl-engine/
├── config/
│   └── model_params.yaml         # Central parameters (portfolio mix, SICR rules, macro paths)
├── data/
│   └── synthetic_generator.py    # Reproducible macro panel, dev sample & reporting loan tape
├── src/
│   ├── __init__.py
│   ├── pd_model.py               # TTC PD model, macro satellite & PIT term structures
│   ├── lgd_ead_model.py          # Scenario LGD & amortized/revolving EAD schedules
│   ├── staging_engine.py         # IFRS 9 staging, EIR discounting & weighted ECL engine
│   └── validation.py             # PSI drift, Hosmer-Lemeshow calibration & sensitivity checks
├── tests/
│   └── test_ecl_engine.py        # Pytest unit tests for mathematical & IFRS 9 invariants
├── requirements.txt
└── README.md
```
```
