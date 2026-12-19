# Phase 4.6 Run Guide: SHAP Explanations (O3) & Retention Actions (O4)

## 1. Inputs Attached
- `hafsabiibii/phase-4-1` (`snapshots_v2.parquet`)
- `hafsabiibii/phase-4-2` (`model_data_v2.parquet`, `eval_utils.py`)
- `frozishbatool/phase-4-5-lead-subgroups` (`xgb_raw_lead14_4_5.joblib`, `preds_lead14_4_5.parquet`)

## 2. Expected Outputs
- `user_actions_4_6.parquet` (4,913 test users with risk, reasons, actions)
- `action_budget_summary_4_6.csv`, `save_rate_sensitivity_4_6.csv`, `shap_summary_4_6.csv`
- `data_dictionary_4_6.json`, `shap_4_6.png`
