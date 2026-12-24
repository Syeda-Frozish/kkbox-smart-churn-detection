# KKBox Smart Churn Detection & Retention System — Detailed Project Documentation

**Course:** CS 245 Machine Learning — NUST SEECS  
**Team:** Syeda Frozish (501165), Hafsa Bibi (520162), Arooj Ghaffar (511584)  
**GitHub Repository:** https://github.com/Syeda-Frozish/kkbox-smart-churn-detection  
**Local Workspace:** `E:\ML\kkbox-churn-v2\`  
**Status Date:** 24 December 2026  

---

## 1. Executive Summary & Project Goals (O1–O4)

This project predicts which KKBox music-subscription users will **churn (cancel)** when their subscription expires, explains **why** they are at risk, and maps each flagged user to a **concrete retention action** under a realistic budget.

The pipeline answers four core questions:
- **O1 (Early Warning):** How many days before expiry (`30, 14, 7, 0` days) can we reliably flag a likely churner?
- **O2 (User Groups):** What behavioral segments exist (K-Means `K=3` + *Inactive*)?
- **O3 (Explainable Reasons):** What mechanisms and user-level drivers push a user's churn risk upward?
- **O4 (Retention Actions):** What action should KKBox take for each flagged user under a **Top-10% retention budget**?

### Version 1 (v1) vs. Version 2 (v2)
- **v1 (Phases 0–3b):** Kept untouched as the historical baseline record. Known issues included March-only features, K-Means fitted before train/test splitting, and an unbounded decline score.
- **v2 (Phases 4.0–4.6):** The locked, leak-free pipeline (Decisions D1–D16), using sliding snapshots before each user's expiry, per-fold preprocessing & clustering, bounded decline scores `(P - R) / (P + R)`, PR-AUC evaluation for ~9% class imbalance, and SHAP-driven retention actions.

---

## 2. Dataset & Locked Pipeline Rules (D1–D16)

- **Source:** WSDM Cup 2018 KKBox Churn Prediction Challenge (`user_logs`, `user_logs_v2`, `transactions.csv`, `members_v3`, `train_v2`). `transactions_v2.csv` (March renewals) is **never used** because it reveals the target.
- **Population:** `24,684` users expiring in March 2017 (`~8.6–8.8%` churn rate).
- **Split:** Exact same 80/20 user-level train/test split as v1 (Phase 3.0 IDs):
  - **Train (14d lead):** `19,764` users (`8.79%` churn)
  - **Test (14d lead):** `4,913` users (`8.57%` churn, `421` churners)
- **Time Windows:** Recent window = `14` days before snapshot; Baseline = `12` weeks (`84` days). Listening window = `1 Oct 2016 – 31 Mar 2017`.
- **Eligibility:** First payment before snapshot and at least `7` days of history (`short_history` flag if `< 98` days).
- **Leak-Free Per-Fold Pipeline:** Median imputation (+ missingness indicator), `np.log1p` for skewed columns, rare-category grouping (`1%` threshold) + one-hot encoding, and K-Means (`K=3` + *Inactive*) are **fitted inside every 5-fold Stratified CV training fold**.
- **Four Churn Mechanisms (+ Context):**
  1. **Renewal friction:** `last_auto_renew`, `last_cancel`, `n_cancels`, `n_pay_methods`, `last_pay_method`
  2. **Disengagement:** 19 listening features + 4 K-Means segment indicators
  3. **Payment history:** `n_lapses`, `n_payments`, `history_days`, `short_history`, `days_since_payment`
  4. **Price:** `last_list_price`, `last_paid`, `last_discount`, `total_paid`, `last_plan_days`
  5. **Context (always kept):** `age`, `reg_days`, `city`, `registered_via`, `gender`

---

## 3. Phase-by-Phase Work Completed

### Phase 4.0 — Listening Logs Cleanup (`frozishbatool/phase-4-0`)
- Streamed `user_logs` (`392,106,543` rows read, `1,585,257` kept) and `user_logs_v2` (`18,396,362` read, `347,294` kept) → **`1,932,551` clean rows** for Oct 2016–Mar 2017.
- Clipped `total_secs` to `[0, 86400]` (`516` user-days capped; `4,118` users never listened).
- Verified March user count (`19,362`, PASS) and DAU continuity (`1.01`, PASS).

### Phase 4.1 — Leak-Free Snapshot Features (`hafsabiibii/phase-4-1`)
- Built snapshots at `30, 14, 7, 0` days before each user's expiry (`snapshots_v2.parquet`: `97,946` rows, `46` columns).
- Eligible users per lead: `23,912` (30d) / `24,677` (14d) / `24,677` (7d) / `24,680` (0d).
- Asserted zero post-snapshot listening or payment data. Highest single-feature AUC = `0.736` (`last_auto_renew`, PASS `< 0.90`).

### Phase 4.2 — Split, Preparation & K-Means Groups (`hafsabiibii/phase-4-2`)
- Applied v1 80/20 split (`19,764` train / `4,913` test at 14d lead; 0 overlap, PASS).
- Defined `74` features, `eval_utils.py`, and K-Means rule-based segment naming (*Declining*, *Power listeners*, *Casual listeners*, *Inactive*).
- Key finding: Manual-renewal users are `12%` of users (`38–44%` churn) but account for **over half of all churners**.

### Phase 4.3 — Logistic Regression, Decision Tree & Ablation (`hafsabiibii/phase-4-3`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-3\` (Section 10 filled with real Kaggle outputs).
- Fixed Phase 4.2 CV leakage by moving all preprocessing + K-Means inside each CV fold (verified K-Means cluster naming consistency across all 5 folds: PASS).
- **Results (5-fold CV & Single Test Evaluation):**
  - **LR (`C=1`):** CV PR-AUC `0.5990 ± 0.0299`, Test PR-AUC `0.5531` (`0.5053–0.5993`), ROC-AUC `0.8589`, F1 `0.5362`, Recall@Top-10% `58.7%`, Brier `0.1193`.
  - **DT (`max_depth=8, min_samples_leaf=50`):** CV PR-AUC `0.6381 ± 0.0324`, Test PR-AUC `0.6053` (`0.5582–0.6535`), ROC-AUC `0.8820`, F1 `0.5853`, Recall@Top-10% `62.0%`, Brier `0.1119`.
  - **Paired Bootstrap (1,000 resamples):** DT beat LR by `+0.0525` PR-AUC (`95% CI +0.0228 to +0.0830`), winning in `100%` of resamples.
- **Mechanism Ablation (5-fold CV PR-AUC, random baseline `0.088`):**
  - Strongest alone: *Payment history* (`0.4880` LR, `0.6122` DT).
  - Biggest drop when removed: *Renewal friction* for LR (`-0.1087`), *Payment history* for DT (`-0.0923`).
  - *Disengagement* added `+0.0132` (LR) and `+0.0025` (DT) on top of the rest.
- **8-Week vs. 12-Week Baseline Check (LR):** `0.5984` vs `0.5990` (`-0.0006` difference, negligible vs `0.0299` fold SD) — 12 weeks stays main.

### Phase 4.4a — Random Forest & Isotonic Calibration (`frozishbatool/phase-4-4a-random-forest`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-4a\` (mock-tested locally, run on Kaggle, Section 9 filled).
- **GridSearchCV (18 configs × 5 folds):** Chosen `max_depth=12, max_features=0.3, min_samples_leaf=20, n_estimators=300, class_weight='balanced_subsample'`.
- **Overfitting Check:** Train PR-AUC `0.7722` vs CV PR-AUC `0.6527 ± 0.0315` (gap `0.1195`).
- **Results:**
  - `RF_raw`: Test PR-AUC `0.6067` (`0.5580–0.6565`), ROC-AUC `0.8902`, F1 `0.5792`, Top-10% Recall `62.5%`, Brier `0.0854`, Log Loss `0.3034`.
  - `RF_cal`: Test PR-AUC `0.6025` (`0.5533–0.6512`), ROC-AUC `0.8893`, F1 `0.5836`, Top-10% Recall `62.2%`, **Brier `0.0482`** (43.6% better), **Log Loss `0.1800`**.
- **Mechanism Share (RF Gini):** Renewal friction `35.29%`, Payment history `29.39%`, Disengagement `16.49%`, Price `13.83%`, Context `5.00%`.

### Phase 4.4b — XGBoost & Isotonic Calibration (`frozishbatool/phase-4-4b-xgboost`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-4b\` (mock-tested locally, run on Kaggle, Section 9 filled).
- **GridSearchCV (16 configs × 5 folds):** Chosen `max_depth=3, learning_rate=0.03, min_child_weight=10, scale_pos_weight=1.0, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0`.
- **Overfitting Check:** Train PR-AUC `0.7173` vs CV PR-AUC **`0.6769 ± 0.0280`** (tiny gap **`0.0404`**).
- **Results:**
  - **OOF Validation:** `XGB_raw` PR-AUC `0.6746`, Brier `0.0452` vs `XGB_cal` PR-AUC `0.6680`, Brier `0.0456`.
  - `XGB_raw` (Test): PR-AUC **`0.6320`** (`0.5889–0.6732`), ROC-AUC **`0.8903`**, F1 **`0.5890`**, Top-10% Recall `61.3%`, Brier **`0.0474`**, Log Loss **`0.1770`**.
  - `XGB_cal` (Test): PR-AUC `0.6308` (`0.5872–0.6730`), ROC-AUC `0.8890`, F1 `0.5813`, Top-10% Recall `61.3%`, Brier `0.0475`, Log Loss `0.1782`.
- **Mechanism Share (XGBoost Gain):** Renewal friction `50.85%`, Payment history `17.68%`, Disengagement `13.76%`, Price `9.10%`, Context `8.61%`.

### Phase 4.4c — KNN & Isotonic Calibration (`frozishbatool/phase-4-4c-knn`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-4c\` (mock-tested locally, run on Kaggle, Section 8 filled).
- **GridSearchCV (8 configs × 5 folds, with `StandardScaler` per fold):** Chosen `n_neighbors=51, weights='distance'`.
- **Results:** CV PR-AUC `0.5443 ± 0.0273` (`uniform K=51` had Train `0.5748` vs CV `0.5376`, gap `0.0372`).
  - `KNN_raw`: Test PR-AUC `0.5196` (`0.4688–0.5693`), ROC-AUC `0.8300`, F1 `0.4962`, Top-10% Recall `54.4%`, Brier `0.0552`, Log Loss `0.2867`.
  - `KNN_cal`: Test PR-AUC `0.5270` (`0.4778–0.5762`), ROC-AUC `0.8359`, F1 `0.4870`, Top-10% Recall `54.9%`, Brier `0.0550`, Log Loss **`0.2057`**.

### Phase 4.4d — 5-Model Comparison & Winner Selection (`frozishbatool/phase-4-4d-compare-select`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-4d\` (verified locally, run on Kaggle v2, Section 6 filled).
- **Selection Rule:** Winning model family chosen strictly by **5-fold CV PR-AUC (`cv_pr_auc_raw`)**; Test set scored once afterward to confirm. *(Note: CV scores are slightly optimistic because settings were tuned on them; Test PR-AUC is the honest estimate.)*

| Rank | Model | CV PR-AUC (raw) | OOF PR-AUC (variant) | Test PR-AUC (95% CI) | Test ROC-AUC | Test F1 | Recall @ Top 10% | Brier Score |
|---|---|---|---|---|---|---|---|---|
| **1** | **XGB_cal** | **`0.6769 ± 0.0280`** | `0.6680` | **`0.6308`** (`0.5872–0.6730`) | `0.8890` | `0.5813` | `61.3%` | **`0.0475`** |
| **2** | **RF_cal** | `0.6527 ± 0.0315` | `0.6449` | `0.6025` (`0.5533–0.6512`) | **`0.8893`** | `0.5836` | **`62.2%`** | `0.0482` |
| **3** | **DT** | `0.6381 ± 0.0324` | — | `0.6053` (`0.5582–0.6535`) | `0.8820` | **`0.5853`** | `62.0%` | `0.1119` |
| **4** | **LR** | `0.5990 ± 0.0299` | — | `0.5531` (`0.5053–0.5993`) | `0.8589` | `0.5362` | `58.7%` | `0.1193` |
| **5** | **KNN_cal** | `0.5443 ± 0.0273` | `0.5538` | `0.5270` (`0.4778–0.5762`) | `0.8359` | `0.4870` | `54.9%` | `0.0550` |

- **Paired Bootstrap on Test PR-AUC (1,000 resamples):**
  - `XGB_cal` minus `RF_cal`: `+0.0272` (`+0.0122` to `+0.0450`, wins `100.0%`)
  - `XGB_cal` minus `DT`: `+0.0252` (`+0.0057` to `+0.0454`, wins `99.6%`)
  - `XGB_cal` minus `LR`: `+0.0777` (`+0.0559` to `+0.0989`, wins `100.0%`)
  - `XGB_cal` minus `KNN_cal`: `+0.1041` (`+0.0773` to `+0.1332`, wins `100.0%`)

### Phase 4.5 — Early-Warning Lead Curve & Subgroups (`frozishbatool/phase-4-5-lead-subgroups`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-5\` (mock-tested across 4 leads, run on Kaggle, Section 6 filled).
- **Documented Amendment 1 (`Raw XGB`):** Selected `XGB_raw` over `XGB_cal` based on OOF validation (`0.6746` PR-AUC, `0.0452` Brier vs. `0.6680` / `0.0456`), avoiding unnecessary isotonic step-variance and enabling direct SHAP in Phase 4.6.
- **O1 Lead-Time Curve (Retrained separately per lead on Common Eligible Set: `23,912` users; `4,759` test / `396` churners):**

| Lead | Test PR-AUC (95% CI) | Recall @ Top 10% | ROC-AUC | F1 *(secondary)* | Brier |
|---|---|---|---|---|---|
| **30d** | `0.5149` (`0.4628–0.5718`) | `56.6%` | `0.8612` | `0.4993` | `0.0541` |
| **14d (Main)** | **`0.6207`** (`0.5691–0.6725`) | **`62.1%`** | `0.8880` | `0.5842` | `0.0464` |
| **7d** | `0.6376` (`0.5874–0.6866`) | `63.1%` | `0.8913` | `0.5844` | `0.0455` |
| **0d** | `0.6394` (`0.5898–0.6878`) | `63.6%` | `0.8956` | `0.5903` | `0.0454` |

- **Subgroup Analysis (14d Full Test Set: `4,913` users, `421` churners; global threshold & Top-10%; all subgroups `>= 39` churners):**
  - **Manual (`601`, `228` churners = `37.9%`):** PR-AUC **`0.6971`**, Top-10% catches **`80.7%`**.
  - **Auto-renew (`4,312`, `193` churners = `4.5%`):** PR-AUC `0.4921`, Top-10% catches `38.3%` (`85.9%` precision at global threshold).
  - **New `<98d` (`412`, `48` churners = `11.7%`):** PR-AUC **`0.6497`**, Top-10% catches **`83.3%`**.
  - **Established (`4,501`, `373` churners = `8.3%`):** PR-AUC `0.6323`, Top-10% catches `58.4%`.
  - **Silent Churn (`rec_active_share == 0`, `1,262` users, `100` churners = `23.8%` of all churners):** PR-AUC `0.6244`, Top-10% catches `50.0%` (`84.5%` precision at global threshold). *(Note: `62 / 421 = 14.7%` had zero listening across the full 6-month window.)*

### Phase 4.6 — SHAP Explainability (O3) & Retention Playbook (O4) (`frozishbatool/phase-4-6-explain-actions`)
- **Location:** `E:\ML\kkbox-churn-v2\phase-4-6\` (mock-tested locally, run on Kaggle, Section 7 filled).
- **SHAP Method:** `shap.TreeExplainer(feature_perturbation='tree_path_dependent')` on `Raw XGBoost` in exact **log-odds** units.
- **Global Mechanism Impact (Mean `|SHAP|` log-odds across `4,913` test users):**
  1. Renewal friction: **`0.7638`** (`+0.7421` churners vs `-0.4704` stayers)
  2. Payment history: **`0.6920`** (`+1.0730` churners vs `-0.5513` stayers)
  3. Disengagement: `0.3566` (`+0.0991` vs `+0.0472`)
  4. Price: `0.1926` (`+0.1004` vs `-0.1167`)
  5. Context *(non-actionable)*: `0.0650`
- **Action Playbook (Top-10% Default Budget = `491` Flagged Users):**
  - Caught **`258 / 421`** churners = **`61.3%`** (`95% CI: 57.4% to 66.0%`); False alarms: `233` (`47.5%`).
  - *1-Click Renewal Link + Auto-Renew Bonus:* `260` users (`86` churners, `33.1%` precision)
  - *Early Payment Reminder + Grace-Period Offer:* `174` users (**`140` churners, `80.5%` precision**, `NT$115,062` expected rev at risk)
  - *Payment Method Check + Frictionless Renewal Prompt:* `45` users (`29` churners, `64.4%` precision)
  - *Low-Cost Win-Back Offer + Re-Engagement Push:* `11` users (`3` churners, `27.3%` precision)
  - *Personalized Playlist Rescue + New-Release Nudge:* `1` user (`0` churners)
- **Save-Rate Sensitivity Table (`Caught ≠ Saved`; requires A/B holdout test):**
  - `10%` assumed save rate → `25.8` churners saved (`6.1%` of all churners, `NT$12,061`)
  - `20%` assumed save rate → `51.6` churners saved (`12.3%`, `NT$24,122`)
  - `30%` assumed save rate → `77.4` churners saved (`18.4%`, `NT$36,183`)
- **Frontend-Ready Export:** `user_actions_4_6.parquet` includes plain-English `reason_1`–`reason_3`, `primary_mechanism`, `retention_action`, and `expected_rev_at_risk = p_xgb * last_list_price` for Risk-First vs. Revenue-First prioritization.

---

## 4. Key Limitations to State in Report & Viva
1. Single dataset (KKBox) and one 6-month window (`Oct 2016–Mar 2017`).
2. Imbalanced target (~`9%` churn), making PR-AUC and Top-10% Recall more informative than Accuracy.
3. CV scores are slightly optimistic because hyperparameters were tuned on them; Test PR-AUC is the honest estimate.
4. Ablation and SHAP show **association**, not proven causation.
5. `Caught ≠ Saved`: actual retention impact requires an A/B holdout test (reported via save-rate sensitivity).
6. Silent churn definition (`rec_active_share == 0`) overlaps with listening/segment input features.
7. LR (`C=1`) and DT (`min_samples_leaf=50`) hit edges of their locked Phase 4.3 grids.
8. Test set was evaluated across 4 leads for O1 reporting (not for tuning or model selection).

---

## 5. Final IEEE Paper, Presentation Guide & Remaining Work
- **Frontend Decision:** Skipped for final submission (the CS 245 final rubric evaluates the 5–6 page IEEE conference paper, A4, excluding references, and the in-class presentation with graphs).
- **Final IEEE Paper Ready (`E:\ML\kkbox-churn-v2\final_paper\`):**
  - `main.tex` (`\documentclass[conference,a4paper]{IEEEtran}`) using strictly verified Phase 4.0–4.6 numbers, v1 vs. v2 framing, Related Work citations (Han et al. 2026, Cheng & He 2025, Belchior et al. 2024, Gregory 2018, Ascarza et al. 2018, Einav et al. 2025, Verhelst et al. 2023), and honest limitations.
  - `figures/` containing all 6 verified Kaggle PNGs: `comparison_pr_auc_4_4d.png`, `comparison_lift_brier_4_4d.png`, `ablation_4_3.png`, `lead_curve_4_5.png`, `subgroups_4_5.png`, `shap_4_6.png`.
- **Remaining Tasks (Tonight's 11:59 PM Deadline):**
  1. Upload `final_paper/main.tex` + `final_paper/figures/` to Overleaf, verify it is 5–6 pages excluding references, and export the PDF.
  2. Prepare slides using the 6 verified figures and viva talking points.
  3. *(Optional)* Push `final_paper/` and this updated `.md` file to `Syeda-Frozish/kkbox-smart-churn-detection` on GitHub so teammates can access everything.
