# KKBox Smart Churn Detection — Full Session Summary & Project Progress
**Course:** CS 245 Machine Learning — NUST SEECS  
**Team:** Syeda Frozish (501165), Hafsa Bibi (520162), Arooj Ghaffar (511584)  
**Last Updated:** 19 December 2026  

---

## 1. Environment & Kaggle Setup Completed
- **Python Environment:** Python `3.12.7` with `kaggle` (`2.2.5`), `kagglehub` (`1.0.3`), and `xgboost` (`3.4.1`) installed.
- **Kaggle Authentication:** Configured for account `frozishbatool` (`C:\Users\Lenovo\.kaggle\access_token` and `kaggle.json`).
- **Project Workspace:** `E:\ML\kkbox-churn-v2\`

---

## 2. Project Overview & Goals (O1–O4)
Predict which KKBox music-subscription users will churn (cancel) when their subscription expires, and turn predictions into business actions:
- **O1 (Early Warning):** How many days before expiry (`30 / 14 / 7 / 0` days) can we reliably flag a churner?
- **O2 (User Groups):** What user types exist (*Declining, Power listeners, Casual listeners, Inactive* via K-Means `K=3`)?
- **O3 (Explainable Reasons):** Why is a user flagged (4 mechanisms: *Renewal friction, Disengagement, Payment history, Price*, plus *Context*)?
- **O4 (Retention Action):** What action should KKBox take for each group under a **Top-10% retention budget**?

**v1 vs. v2 Rule:**
- **v1 (Phases 0–3b):** Kept untouched as historical baseline record (had March-only features and pre-split K-Means leakage).
- **v2 (Phases 4.0–4.6):** Locked, leak-free pipeline (Decisions D1–D16).

---

## 3. Work Completed in This Session

### A. Phase 4.3 — LR, DT & Mechanism Ablation (Downloaded & Filled)
- **Kaggle Kernel:** `hafsabiibii/phase-4-3`
- **Local Folder:** `E:\ML\kkbox-churn-v2\phase-4-3\`
- **Action Taken:** Pulled notebook and all outputs from Kaggle; filled **Section 10** of `phase-4-3.ipynb` with verified real numbers.
- **Key Results (14-day snapshot: `19,764` train at `8.79%` churn, `4,913` test at `8.57%` churn):**
  - **LR (`C=1`):** CV PR-AUC `0.5990 ± 0.0299`, Test PR-AUC `0.5531` (`0.5053–0.5993`), ROC-AUC `0.8589`, F1 `0.5362`, Recall@Top-10% `58.7%`, Brier `0.1193`.
  - **DT (`max_depth=8, min_samples_leaf=50`):** CV PR-AUC `0.6381 ± 0.0324`, Test PR-AUC `0.6053` (`0.5582–0.6535`), ROC-AUC `0.8820`, F1 `0.5853`, Recall@Top-10% `62.0%`, Brier `0.1119`.
  - **Paired Bootstrap:** DT beat LR by `+0.0525` Test PR-AUC (95% CI `+0.0228` to `+0.0830`, winning `100%` of resamples).
  - **Ablation:** *Payment history* and *Renewal friction* carry most of the churn signal; *Disengagement (listening + K-Means)* adds a small boost (`+0.0132` LR, `+0.0025` DT).
  - **8-week vs. 12-week baseline check (LR):** `0.5984` vs `0.5990` (difference `-0.0006`, negligible) — 12 weeks stays main.

---

### B. Phase 4.4 Architecture Decision (Modular Design)
Agreed to train each Phase 4.4 model in a **separate notebook** (avoiding timeouts and keeping experiments clean) and compare all 5 models in a **separate comparison & selection notebook**:
- **4.4a:** Random Forest (`frozishbatool/phase-4-4a-random-forest`)
- **4.4b:** XGBoost (`frozishbatool/phase-4-4b-xgboost`)
- **4.4c:** KNN (`frozishbatool/phase-4-4c-knn`)
- **4.4d:** 5-Model Comparison & Winner Selection (`frozishbatool/phase-4-4d-compare-select`)

All 4.4a–c notebooks use:
- Exact same leak-free per-fold pipeline (median imputation + missing indicator, `np.log1p`, rare-category grouping at `1%`, K-Means `K=3` + Inactive fitted inside each CV training fold; plus `StandardScaler` for KNN).
- Anti-overfitting constraints & Train vs. CV PR-AUC gap checks.
- Leak-free **Isotonic Calibration** (`CalibratedClassifierCV` inside 5-fold CV).
- Out-of-fold best-F1 threshold selection and single test-set evaluation with 1,000-resample bootstrap 95% CI.
- Local mock-data test passed before every Kaggle run.

---

### C. Phase 4.4a — Random Forest & Calibration
- **Kaggle Kernel:** `frozishbatool/phase-4-4a-random-forest`
- **Local Folder:** `E:\ML\kkbox-churn-v2\phase-4-4a\`
- **Chosen Settings:** `max_depth=12`, `max_features=0.3`, `min_samples_leaf=20`, `n_estimators=300`, `class_weight='balanced_subsample'`.
- **Results:**
  - Train PR-AUC `0.7722` | CV PR-AUC **`0.6527 ± 0.0315`** (gap `0.1195`).
  - **Raw RF:** Test PR-AUC `0.6067` (`0.5580–0.6565`), ROC-AUC `0.8902`, F1 `0.5792`, Recall@Top-10% `62.5%`, Brier `0.0854`, Log Loss `0.3034`.
  - **Calibrated RF:** Test PR-AUC `0.6025` (`0.5533–0.6512`), ROC-AUC `0.8893`, F1 `0.5836`, Recall@Top-10% `62.2%`, **Brier `0.0482`**, **Log Loss `0.1800`**.
- **Top Mechanism Shares (RF Gini):** Renewal friction `35.29%`, Payment history `29.39%`, Disengagement `16.49%`, Price `13.83%`, Context `5.00%`.

---

### D. Phase 4.4b — XGBoost & Calibration
- **Kaggle Kernel:** `frozishbatool/phase-4-4b-xgboost`
- **Local Folder:** `E:\ML\kkbox-churn-v2\phase-4-4b\`
- **Chosen Settings:** `max_depth=3`, `learning_rate=0.03`, `min_child_weight=10`, `scale_pos_weight=1.0`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_lambda=5.0`.
- **Results:**
  - Train PR-AUC `0.7173` | CV PR-AUC **`0.6769 ± 0.0280`** (tiny gap **`0.0404`** — minimal overfitting).
  - **Raw XGB:** Test PR-AUC **`0.6320`** (`0.5889–0.6732`), ROC-AUC `0.8903`, F1 `0.5890`, Recall@Top-10% `61.3%`, Brier `0.0474`, Log Loss `0.1770`.
  - **Calibrated XGB:** Test PR-AUC **`0.6308`** (`0.5872–0.6730`), ROC-AUC `0.8890`, F1 `0.5813`, Recall@Top-10% `61.3%`, Brier **`0.0475`**, Log Loss `0.1782`.
- **Top Mechanism Shares (XGBoost Gain):** Renewal friction `50.85%`, Payment history `17.68%`, Disengagement `13.76%`, Price `9.10%`, Context `8.61%`.

---

### E. Phase 4.4c — KNN & Calibration
- **Kaggle Kernel:** `frozishbatool/phase-4-4c-knn`
- **Local Folder:** `E:\ML\kkbox-churn-v2\phase-4-4c\`
- **Chosen Settings:** `n_neighbors=51`, `weights='distance'` (with `StandardScaler` inside each fold).
- **Results:**
  - CV PR-AUC **`0.5443 ± 0.0273`** (uniform `K=51` had Train `0.5748` vs CV `0.5376`, gap `0.0372`).
  - **Raw KNN:** Test PR-AUC `0.5196` (`0.4688–0.5693`), ROC-AUC `0.8300`, F1 `0.4962`, Recall@Top-10% `54.4%`, Brier `0.0552`, Log Loss `0.2867`.
  - **Calibrated KNN:** Test PR-AUC **`0.5270`** (`0.4778–0.5762`), ROC-AUC **`0.8359`**, F1 `0.4870`, Recall@Top-10% **`54.9%`**, Brier `0.0550`, **Log Loss `0.2057`**.

---

### F. Phase 4.4d — 5-Model Comparison & Winner Selection
- **Kaggle Kernel:** `frozishbatool/phase-4-4d-compare-select`
- **Local Folder:** `E:\ML\kkbox-churn-v2\phase-4-4d\`
- **Final Leaderboard (sorted by 5-fold CV PR-AUC):**

| Rank | Model | CV PR-AUC (Mean ± SD) | Test PR-AUC (95% CI) | Test ROC-AUC | Test F1 | Recall @ Top 10% | Brier Score |
|---|---|---|---|---|---|---|---|
| **1** | **XGBoost (Calibrated)** | **`0.6769 ± 0.0280`** | **`0.6308`** (`0.5872–0.6730`) | `0.8890` | `0.5813` | `61.3%` | **`0.0475`** |
| **2** | **Random Forest (Calibrated)** | `0.6527 ± 0.0315` | `0.6025` (`0.5533–0.6512`) | **`0.8893`** | `0.5836` | **`62.2%`** | `0.0482` |
| **3** | **Decision Tree** | `0.6381 ± 0.0324` | `0.6053` (`0.5582–0.6535`) | `0.8820` | **`0.5853`** | `62.0%` | `0.1119` |
| **4** | **Logistic Regression** | `0.5990 ± 0.0299` | `0.5531` (`0.5053–0.5993`) | `0.8589` | `0.5362` | `58.7%` | `0.1193` |
| **5** | **KNN (Calibrated)** | `0.5443 ± 0.0273` | `0.5270` (`0.4778–0.5762`) | `0.8359` | `0.4870` | `54.9%` | `0.0550` |

- **Paired Bootstrap Proof (1,000 resamples on Test PR-AUC):**
  - `XGB_cal` minus `RF_cal`: **`+0.0272`** (95% CI `+0.0122` to `+0.0450`, wins `100.0%` of resamples)
  - `XGB_cal` minus `DT`: **`+0.0252`** (95% CI `+0.0057` to `+0.0454`, wins `99.6%` of resamples)
  - `XGB_cal` minus `LR`: **`+0.0777`** (95% CI `+0.0559` to `+0.0989`, wins `100.0%` of resamples)
  - `XGB_cal` minus `KNN_cal`: **`+0.1041`** (95% CI `+0.0773` to `+0.1332`, wins `100.0%` of resamples)
- **Locked Winner:** **Calibrated XGBoost (`XGB_cal`)**

---

## 4. Key Concepts Covered (Viva Quick Reference)
- **5-Fold Stratified CV:** A testing method on training data (`19,764` users) that splits users into 5 equal folds with the same `~8.8%` churn rate, trains/preprocesses on 4 folds, scores on 1 fold, and averages the 5 scores. Keeps the `4,913` test users untouched.
- **PR-AUC (`0` to `1`):** Area under the Precision–Recall curve across all thresholds. Random baseline = churn rate (`0.086`). Closer to `1` means the model catches more real churners with fewer false alarms.
- **ROC-AUC (`0.5` to `1`):** Probability a random churner is ranked above a random stayer (`0.889` for `XGB_cal`).
- **Recall & F1:** At a chosen threshold (`0.302` for `XGB_cal`), Recall = % of actual churners caught; F1 = harmonic balance of Precision and Recall.
- **Brier Score (`0` to `1`, lower = better):** Measures probability honesty/calibration (`0.0475` for `XGB_cal`).
- **Raw vs. Calibrated:** We report both to prove calibration preserves ranking (PR-AUC) while improving probability honesty (Brier/Log Loss). Final business decisions and the frontend use **Calibrated** probabilities.
- **Ablation:** Removing or isolating one feature mechanism at a time to measure how much CV PR-AUC drops (shows association, not causation).
- **Random Forest vs. XGBoost vs. KNN vs. K-Means:**
  - *K-Means* = unsupervised clustering (creates the 4 user groups).
  - *Random Forest* = 300 independent trees voting together (bagging).
  - *XGBoost* = sequential shallow trees correcting prior errors (gradient boosting).
  - *KNN* = predicts churn from the `K=51` most similar scaled training users.

---

## 5. Remaining Work (Next Steps)
1. **Phase 4.5:** Lead-time early-warning curve (`30 / 14 / 7 / 0` days) + Auto vs. Manual + New vs. Established + Silent churn share using **XGBoost**.
2. **Phase 4.6:** Per-user explainable churn reasons (**O3**, e.g., SHAP grouped into the 4 mechanisms) + retention actions (**O4**) + export bundle.
3. **Frontend (Python / Streamlit):** Interactive *KKBox Retention Command Center* (Top-K% retention budget slider, user risk inspector, lead-time curve, ablation & v1 vs. v2 view).
4. **Final Deliverables:** 4-page IEEE report & viva prep (English + Roman Urdu).
