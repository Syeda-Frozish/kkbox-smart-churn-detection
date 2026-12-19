# Phase 4.4a Run Guide: Random Forest & Calibration

## 1. Upload & Attach Inputs on Kaggle
1. Create a new Kaggle notebook (e.g., `phase-4-4a-random-forest`) or upload `phase-4-4a-random-forest.ipynb`.
2. Click **Add Input → Your Work** and attach:
   - `hafsabiibii/phase-4-1` (provides `snapshots_v2.parquet`)
   - `hafsabiibii/phase-4-2` (provides `model_data_v2.parquet` and `eval_utils.py`)
3. Run **Save & Run All (Commit)** so all outputs are saved to `/kaggle/working`.

## 2. Expected Outputs
- `results_4_4a.csv` — metrics for `RF_raw` and `RF_cal` (Train/CV/Test PR-AUC, 95% CI, ROC-AUC, F1, Recall@Top-10%, Brier, Log Loss)
- `preds_test_4_4a.parquet` — test-set probabilities (`p_rf_raw`, `p_rf_cal`)
- `oof_preds_4_4a.parquet` — out-of-fold train probabilities (`p_rf_raw_oof`, `p_rf_cal_oof`)
- `best_params_4_4a.json` — chosen hyperparameters and OOF best-F1 thresholds
- `rf_calibrated_4_4a.joblib` — fitted calibrated Random Forest pipeline
- Plots: `overfitting_check_4_4a.png`, `calibration_4_4a.png`, `test_results_4_4a.png`, `explain_4_4a.png`

## 3. After Running
Share or commit the notebook, and we will fill **Section 9 (Summary)** with the real numbers and move to **Phase 4.4b (XGBoost)**.
