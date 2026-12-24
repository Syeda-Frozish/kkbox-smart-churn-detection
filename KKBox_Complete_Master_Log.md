# KKBox Smart Churn Detection & Retention — Complete Master Log (Every Detail, Change, Number & Decision)

**Course:** CS 245 Machine Learning — NUST SEECS  
**Team:** Syeda Frozish (501165), Hafsa Bibi (520162), Arooj Ghaffar (511584)  
**GitHub Repository:** https://github.com/Syeda-Frozish/kkbox-smart-churn-detection  
**Workspace:** `E:\ML\kkbox-churn-v2\`  
**Final Paper Submission:** 24 December 2026, 11:59 PM (IEEE Conference Template, 5–6 pages excluding references, A4 size + presentation)  

---

## 1. Environment, Tooling & Repository Setup
- **Python:** `3.12.7` with `kaggle` (`2.2.5`), `kagglehub` (`1.0.3`), `xgboost` (`3.4.1`), `shap` (`0.54.1`), `scikit-learn`.
- **Kaggle Auth Fix:** `KGAT_...` tokens require `~/.kaggle/access_token` (`C:\Users\Lenovo\.kaggle\access_token`) in Kaggle CLI 2.2.5 (in addition to `kaggle.json`) for `kaggle kernels` commands.
- **GitHub Repo:** Initialized on `main` branch (`Syeda-Frozish/kkbox-smart-churn-detection`, Public), with `.gitignore` protecting credentials (`kaggle.json`, `access_token`, `.env`, `*.log`, `__pycache__/`).

---

## 2. Project Objectives (O1–O4) & v1 → v2 Evolution
- **O1 (Early Warning):** How many days before expiry (`30, 14, 7, 0` days) can we reliably flag a likely churner?
- **O2 (User Groups):** What behavioral segments exist (K-Means `K=3` + *Inactive*)?
- **O3 (Explainable Reasons):** Why is a user flagged (4 mechanisms + human-readable drivers)?
- **O4 (Retention Actions):** What should KKBox do for each flagged user under a **Top-10% contact budget**?

### Why v1 Was Replaced by v2 (v1 Kept Untouched)
- **v1 (Phases 0–3b, Mid-Sem Report):** 25,000-user sample (`9%` churn), March-only listening logs, K-Means fitted *before* train/test split, unbounded decline score `(P - R)/P`, and initially had 41 leaky March renewal columns from `transactions_v2` (removed in v1). **Rule:** v1 notebooks are kept untouched as historical baseline record.
- **v2 (Phases 4.0–4.6):** Rebuilt cleanly on `24,684` March-2017 expiring users with 6 months of listening logs, strictly pre-snapshot features, bounded decline score `(B - R)/(B + R) ∈ [-1, 1]`, per-fold preprocessing & K-Means, and PR-AUC evaluation.

---

## 3. All Minor Changes, Bug Fixes & Plan Amendments (Chronological)

1. **Phase 4.0:** Replaced old monthly check printouts with explicit `PASS` / `LOOK` checks and rule D1 text.
2. **Phase 4.1:** Known gap noted — 8-week baseline features were not built in 4.1 (later rebuilt & checked directly in 4.3).
3. **Phase 4.2:** Removed duplicate column `tenure_days` (identical to `history_days`). Identified CV leakage (medians & K-Means fitted once on all train users).
4. **Phase 4.3:**
   - **CV Leakage Fix:** Moved median imputation (+ missingness indicator), `log1p`, rare-category OHE (`1%`), K-Means (`K=3`), and `StandardScaler` (for LR) **inside each 5-fold CV training fold**.
   - **Ablation Fix:** Added K-Means segment indicators to the *Disengagement* mechanism (when listening is removed, K-Means is removed too).
   - **8-Week Baseline Check:** Reinstated as planned (report-only, LR-only).
   - **Chart Fix:** Moved legend below ablation bars and prefixed loss values with `+`.
5. **Phase 4.4 Modular Architecture Change:** Instead of one large Phase 4.4 notebook, split into **4 modular notebooks** (`4.4a` RF, `4.4b` XGBoost, `4.4c` KNN, `4.4d` 5-Model Comparison & Selection) to avoid Kaggle timeouts and isolate each experiment.
6. **Phase 4.4a Pickling Bug Fix (caught by local mock test):** `joblib.dump` failed with `PicklingError` on custom `__main__.log1p0` inside `FunctionTransformer`. Replaced with standard `np.log1p` ufunc; re-tested cleanly (`80.8s`).
7. **Phase 4.4d Reporting Clarity Fix (from 11-point review):**
   - Separated `cv_pr_auc_raw` (5-fold CV PR-AUC of raw tuned model, used strictly to pick winning model family) from `oof_pr_auc` (out-of-fold PR-AUC of each exact variant — raw or calibrated).
   - Documented explicitly: CV scores are slightly optimistic because hyperparameters were tuned on them; test set is scored once to confirm; each threshold is computed on that exact variant's OOF predictions.
8. **Phase 4.5 Amendment 1 (`Raw XGB` instead of `Calibrated XGB`):**
   - *Locked plan* originally specified isotonic calibration for the winner.
   - *Evidence (on OOF validation, NOT test):* Because `scale_pos_weight = 1.0` won in XGBoost, `XGB_raw` already achieved better OOF PR-AUC (`0.6746` vs `0.6680`) and OOF Brier (`0.0452` vs `0.0456`) than `XGB_cal` (and Test PR-AUC `0.6320` vs `0.6308`, Brier `0.0474` vs `0.0475`).
   - *Decision:* Selected `Raw XGB` for Phases 4.5 & 4.6 as a documented **Amendment**, avoiding extra isotonic step-variance and enabling direct `shap.TreeExplainer`.
9. **Phase 4.5 Code Bug Fix (caught by local mock test):** `(te14["is_churn"] == 1).dot(te14["rec_active_share"] == 0)` returned boolean `1` instead of integer sum. Fixed to `((...) & (...)).sum()`.
10. **Phase 4.5 Design Fixes (from 6-point statistical review):**
    - Retrained `XGB_raw` separately at each lead (`30, 14, 7, 0` days).
    - Used **PR-AUC** and **Recall@Top-10%** as primary lead metrics (F1 secondary, since per-lead F1 thresholds are noisy).
    - Used **Common Eligible User Set (`23,912` users)** as primary lead curve + full `n` table alongside.
    - Locked **Silent Churn definition:** `rec_active_share == 0` in the recent 14-day window (while also printing `no_listen_in_window == 1` count).
    - Applied **global** threshold & **global** Top-10% cut-off to all subgroups; enforced `n_churners >= 30` rule for full metrics + 95% CI.
11. **Phase 4.6 Improvements (from 5-point SHAP/Action review):**
    - Corrected reviewer's mix-up (`0.0474`/`0.6320` were Test numbers; cited real OOF validation `0.6746`/`0.0452`).
    - Reported SHAP strictly in **log-odds** (`tree_path_dependent` on `Raw XGB`), never `%`.
    - Defined **Primary Reason** as the actionable mechanism with the **largest positive** log-odds contribution; excluded non-actionable `Context` indicators (e.g., `missingindicator_age`) from Top-3 business reasons.
    - Added plain-English translations for all baseline listening features (`base_mins_pd`, `rec_full_ratio`, `rec_skip_ratio`, etc.).
    - Connected **Decision 2 (SHAP)** directly to **Decision 4 (Action Playbook)** + added **Save-Rate Sensitivity Table (`10% / 20% / 30%`)** (`Caught ≠ Saved`) + **Expected Revenue at Risk (`p_xgb * last_list_price`)** + marked all actions as **A/B test hypotheses**.
12. **Frontend Decision (24 Dec 2026):** Skipped building the Streamlit frontend because the CS 245 final rubric evaluates only the **5–6 page IEEE conference paper (A4, excluding references)** and **in-class presentation with graphs**.

---

## 4. Complete Phase-by-Phase Results (Verified Kaggle Runs)

### Phase 4.0 (`frozishbatool/phase-4-0`)
- Streamed `user_logs` (`392,106,543` read → `1,585,257` kept) + `user_logs_v2` (`18,396,362` read → `347,294` kept) = **`1,932,551` rows**.
- `516` user-days capped at `86,400` secs; `4,118` users never listened; March users `19,362` (`PASS`); DAU ratio `1.01` (`PASS`).

### Phase 4.1 (`hafsabiibii/phase-4-1`)
- `snapshots_v2.parquet`: `97,946` rows, `46` columns across leads `30, 14, 7, 0` days.
- Eligible users: `23,912` (30d) / `24,677` (14d) / `24,677` (7d) / `24,680` (0d). New users at 14d: `2,125`.
- Max single-feature AUC = `0.736` (`last_auto_renew`, `PASS < 0.90`). Decline score at 14d: `0.11` vs `0.11`. Auto-renew: churners `45%` vs stayers `92%`.

### Phase 4.2 (`hafsabiibii/phase-4-2`)
- Lead 14 split: `19,764` train (`8.79%` churn) / `4,913` test (`8.57%` churn, `421` churners). `74` features.
- K-Means test churn: Declining `10.1%`, Power `8.9%`, Casual `8.7%`, Inactive `6.9%`. Manual users = `12%` of users (`40–44%` churn) but `>50%` of churners.

### Phase 4.3 (`hafsabiibii/phase-4-3`)
- **LR (`C=1`):** CV PR-AUC `0.5990 ± 0.0299` (OOF `0.5958`, thr `0.780`), Test PR-AUC `0.5531` (`0.5053–0.5993`), ROC-AUC `0.8589`, Precision `0.5201`, Recall `0.5534`, F1 `0.5362`, Recall@Top-10% `0.5867`, Brier `0.1193`, TP `233`, FP `215`, FN `188`, TN `4277`.
- **DT (`max_depth=8, min_samples_leaf=50`):** CV PR-AUC `0.6381 ± 0.0324` (OOF `0.6437`, thr `0.815`), Test PR-AUC `0.6053` (`0.5582–0.6535`), ROC-AUC `0.8820`, Precision `0.5682`, Recall `0.6033`, F1 `0.5853`, Recall@Top-10% `0.6200`, Brier `0.1119`, TP `254`, FP `193`, FN `167`, TN `4299`.
- **DT vs LR Paired Bootstrap:** `+0.0525` PR-AUC (`95% CI +0.0228 to +0.0830`), DT better in `100%` of 1,000 resamples.
- **Ablation (CV PR-AUC, random `0.088`):**
  - *All:* LR `0.5990`, DT `0.6381`
  - *Only Payment history:* LR `0.4880`, DT `0.6122`
  - *Only Renewal friction:* LR `0.4675`, DT `0.4776`
  - *Only Price:* LR `0.4006`, DT `0.4361`
  - *Only Disengagement:* LR `0.1784`, DT `0.1722`
  - *All minus Renewal friction:* LR `0.4903` (`-0.1087`), DT `0.6181` (`-0.0199`)
  - *All minus Payment history:* LR `0.5414` (`-0.0576`), DT `0.5458` (`-0.0923`)
  - *All minus Disengagement:* LR `0.5859` (`-0.0132`), DT `0.6355` (`-0.0025`)
  - *All minus Price:* LR `0.5993` (`+0.0003`), DT `0.6352` (`-0.0028`)
- **8-Week vs 12-Week Baseline (LR):** `0.5984` vs `0.5990` (diff `-0.0006`).

### Phase 4.4a — Random Forest (`frozishbatool/phase-4-4a-random-forest`)
- **Grid:** `max_depth {8,12,16}`, `min_samples_leaf {20,50,100}`, `max_features {'sqrt', 0.3}`, `n_estimators=300`, `class_weight='balanced_subsample'`.
- **Chosen:** `max_depth=12, max_features=0.3, min_samples_leaf=20`. Train `0.7722`, CV `0.6527 ± 0.0315` (gap `0.1195`).
- **`RF_raw`:** OOF `0.6480` (thr `0.716`), Test PR-AUC `0.6067` (`0.5580–0.6565`), ROC `0.8902`, P/R/F1 `0.6320/0.5344/0.5792`, R@10% `0.6247`, Brier `0.0854`, LogLoss `0.3034`.
- **`RF_cal`:** OOF `0.6449` (thr `0.325`), Test PR-AUC `0.6025` (`0.5533–0.6512`), ROC `0.8893`, P/R/F1 `0.6607/0.5226/0.5836`, R@10% `0.6223`, Brier `0.0482`, LogLoss `0.1800`.

### Phase 4.4b — XGBoost (`frozishbatool/phase-4-4b-xgboost`)
- **Grid:** `max_depth {3,5,7}`, `learning_rate {0.03,0.08}`, `min_child_weight {10,30}`, `scale_pos_weight {1.0, 10.38}`, `n_estimators=300`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_lambda=5.0`.
- **Chosen:** `max_depth=3, learning_rate=0.03, min_child_weight=10, scale_pos_weight=1.0`. Train `0.7173`, CV **`0.6769 ± 0.0280`** (gap **`0.0404`**).
- **`XGB_raw`:** OOF `0.6746` (Brier `0.0452`, thr `0.315`), Test PR-AUC **`0.6320`** (`0.5889–0.6732`), ROC **`0.8903`**, P/R/F1 `0.6560/0.5344/0.5890`, R@10% `0.6128`, Brier **`0.0474`**, LogLoss **`0.1770`**.
- **`XGB_cal`:** OOF `0.6680` (Brier `0.0456`, thr `0.302`), Test PR-AUC `0.6308` (`0.5872–0.6730`), ROC `0.8890`, P/R/F1 `0.6306/0.5392/0.5813`, R@10% `0.6128`, Brier `0.0475`, LogLoss `0.1782`.

### Phase 4.4c — KNN (`frozishbatool/phase-4-4c-knn`)
- **Grid:** `n_neighbors {15,31,51,81}`, `weights {'uniform','distance'}` + `StandardScaler` per fold.
- **Chosen:** `n_neighbors=51, weights='distance'`. CV `0.5443 ± 0.0273` (`uniform K=51`: Train `0.5748` vs CV `0.5376`, gap `0.0372`).
- **`KNN_raw`:** OOF `0.5408` (thr `0.232`), Test PR-AUC `0.5196` (`0.4688–0.5693`), ROC `0.8300`, F1 `0.4962`, R@10% `0.5439`, Brier `0.0552`, LogLoss `0.2867`.
- **`KNN_cal`:** OOF `0.5538` (thr `0.288`), Test PR-AUC `0.5270` (`0.4778–0.5762`), ROC `0.8359`, F1 `0.4870`, R@10% `0.5487`, Brier `0.0550`, LogLoss `0.2057`.

### Phase 4.4d — 5-Model Comparison (`frozishbatool/phase-4-4d-compare-select`)
- **Paired Bootstrap (`XGB_cal` vs others, 1,000 resamples):** vs `RF_cal +0.0272` (`+0.0122` to `+0.0450`, `100%`), vs `DT +0.0252` (`+0.0057` to `+0.0454`, `99.6%`), vs `LR +0.0777` (`+0.0559` to `+0.0989`, `100%`), vs `KNN_cal +0.1041` (`+0.0773` to `+0.1332`, `100%`).

### Phase 4.5 — Lead Curve & Subgroups (`frozishbatool/phase-4-5-lead-subgroups`)
- **Common Set (`23,912` total; `19,153` train / `4,759` test, `396` churners = `8.32%`):**
  - `30d`: CV `0.5838`, Test PR-AUC `0.5149` (`0.4628–0.5718`), R@10% `56.6%`, ROC `0.8612`, F1 `0.4993`, Brier `0.0541`
  - `14d`: CV `0.6748`, Test PR-AUC **`0.6207`** (`0.5691–0.6725`), R@10% **`62.1%`**, ROC `0.8880`, F1 `0.5842`, Brier `0.0464`
  - `7d`: CV `0.6880`, Test PR-AUC `0.6376` (`0.5874–0.6866`), R@10% `63.1%`, ROC `0.8913`, F1 `0.5844`, Brier `0.0455`
  - `0d`: CV `0.6984`, Test PR-AUC `0.6394` (`0.5898–0.6878`), R@10% `63.6%`, ROC `0.8956`, F1 `0.5903`, Brier `0.0454`
- **Full Set (`14d/7d/0d`, `4,913` test, `421` churners):** PR-AUC `0.6320` / `0.6458` / `0.6470`.
- **Subgroups (14d Full, global threshold & Top-10%):**
  - Manual (`601`, `228` churners = `37.9%`): PR-AUC `0.6971`, Top-10% `80.7%`
  - Auto-renew (`4,312`, `193` churners = `4.5%`): PR-AUC `0.4921`, Top-10% `38.3%`
  - New `<98d` (`412`, `48` churners = `11.7%`): PR-AUC `0.6497`, Top-10% `83.3%`
  - Established (`4,501`, `373` churners = `8.3%`): PR-AUC `0.6323`, Top-10% `58.4%`
  - Silent (`rec_active_share == 0`, `1,262`, `100` churners = `23.8%` of churn): PR-AUC `0.6244`, Top-10% `50.0%` (`no_listen_in_window == 1`: `62/421 = 14.7%`)
  - Active (`3,651`, `321` churners = `76.2%` of churn): PR-AUC `0.6214`, Top-10% `64.8%`

### Phase 4.6 — SHAP & Retention Actions (`frozishbatool/phase-4-6-explain-actions`)
- **Global Mean `|SHAP|` (log-odds):** Renewal friction `0.7638` > Payment history `0.6920` > Disengagement `0.3566` > Price `0.1926` > Context `0.0650`.
- **Top-10% (`491` users):** Caught `258 / 421` = `61.3%` (`95% CI 57.4%–66.0%`); False alarms `233` (`47.5%`).
- **Playbook:** 1-Click Renewal (`260`, `86` churners, `33.1%` prec), Early Payment Reminder (`174`, `140` churners, `80.5%` prec, `NT$115,062`), Payment Method Check (`45`, `29` churners, `64.4%` prec), Win-Back (`11`, `3` churners), Playlist Rescue (`1`).
- **Save-Rate Sensitivity (`10% / 20% / 30%`):** `25.8 / 51.6 / 77.4` churners saved (`NT$12,061 / NT$24,122 / NT$36,183`).

---

## 5. Complete List of Limitations (10 Honest Points)
1. **Single dataset & 6-month window:** 24,684 KKBox users expiring in March 2017 only.
2. **Class imbalance (~9% churn):** Accuracy is misleading; PR-AUC and Top-10% Recall are required.
3. **CV optimism:** CV PR-AUC is slightly optimistic because hyperparameters were tuned on it; Test PR-AUC is the honest estimate.
4. **Multi-lead test reporting:** Scoring the test set across 4 leads is 4 looks (reporting-only, no tuning).
5. **Association, not causation:** Ablation and SHAP explain model reliance, not causal churn causes.
6. **Caught ≠ Saved:** Catching `258` churners does not mean `258` are saved; retention actions are untested hypotheses requiring A/B holdouts.
7. **Silent churn feature overlap:** `rec_active_share == 0` overlaps with listening/segment features fed into XGBoost.
8. **No sequence deep learning:** Summary listening features were used; daily sequence models (CNN/Transformer) might extract additional signal.
9. **Locked Phase 4.3 grid edges:** LR (`C=1`) and DT (`min_samples_leaf=50`) hit grid boundaries (though LR had plateaued `+0.0001` and RF tested `min_samples_leaf=20`).
10. **Old-file clipping:** Listening was clipped at `86,400` seconds per user-day (`516` user-days capped).

---

## 6. Related Work & Novelty Notes
- **Closest paper:** Han et al. (Sept 2026, `arXiv:2607.00473`) — KKBox, contract features dominate behavior, manual vs auto-renew.
- **Other key citations:** Cheng & He (2025, `Scientific Reports`), Belchior et al. (2024, field trials), Gregory (2018, WSDM winner), Ascarza et al. (2018, overt/silent), Einav et al. (2025, payment friction), Verhelst et al. (2023, risk vs uplift).
- **Important check:** Do NOT use the unverified `Overt/Quiet` (`0.822` vs `0.105` PR-AUC) numbers from the separate Related Work note in the final paper — use our verified Kaggle Phase 4.3–4.6 numbers (`Auto vs Manual` & `Silent rec_active_share == 0`).

---

## 7. Final Paper & Presentation Package
- **LaTeX Paper:** `E:\ML\kkbox-churn-v2\final_paper\main.tex` (`\documentclass[conference,a4paper]{IEEEtran}`)
- **Figures (`E:\ML\kkbox-churn-v2\final_paper\figures\`):** `comparison_pr_auc_4_4d.png`, `comparison_lift_brier_4_4d.png`, `ablation_4_3.png`, `lead_curve_4_5.png`, `subgroups_4_5.png`, `shap_4_6.png`.
- **Upload to Overleaf:** Upload `main.tex` + `figures/` folder, compile to PDF, verify 5–6 pages excluding references, and submit before **11:59 PM tonight (24 Dec 2026)**.
