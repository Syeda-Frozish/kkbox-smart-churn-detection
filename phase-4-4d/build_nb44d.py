"""Build Phase 4.4d notebook: 5-Model Comparison & Winner Selection."""
import json
import os

OUT_DIR = r"E:\ML\kkbox-churn-v2\phase-4-4d"
os.makedirs(OUT_DIR, exist_ok=True)

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": text.strip("\n"),
        }
    )


md(
    """
# KKBox Smart Churn Detection — Phase 4.4d: 5-Model Comparison & Winner Selection
**CS 245 Machine Learning — NUST SEECS**

**What this notebook does**
1. Loads the verified metrics and test predictions from all 5 models:
   - **Phase 4.3:** Logistic Regression (`LR`), Decision Tree (`DT`)
   - **Phase 4.4a:** Random Forest (`RF_raw`, `RF_cal`)
   - **Phase 4.4b:** XGBoost (`XGB_raw`, `XGB_cal`)
   - **Phase 4.4c:** KNN (`KNN_raw`, `KNN_cal`)
2. Builds a unified comparison table across **CV PR-AUC**, **Test PR-AUC (with 95% CI)**, **ROC-AUC**, **F1**, **Recall@Top-10%**, **Brier Score**, and **Log Loss**.
3. Selects the **single winning model by 5-fold CV PR-AUC** (per locked project plan).
4. Runs **paired bootstrap tests (1,000 resamples)** comparing the winner against every other model on Test PR-AUC.
5. Generates publication-ready comparison plots and saves the unified comparison bundle for **Phase 4.5**, **Phase 4.6**, and the **Streamlit frontend**.

**Attach before running (Add Input → Your Work):** Phase 4.2 (`hafsabiibii/phase-4-2`), Phase 4.3 (`hafsabiibii/phase-4-3`), Phase 4.4a (`frozishbatool/phase-4-4a-random-forest`), Phase 4.4b (`frozishbatool/phase-4-4b-xgboost`), Phase 4.4c (`frozishbatool/phase-4-4c-knn`).
"""
)

md("## 1. Setup & Load All 5 Models' Outputs")

code(
    """
import os, glob, json, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 220)

INPUT_DIR = os.environ.get("INPUT_DIR", "/kaggle/input")
WORK_DIR = os.environ.get("WORK_DIR", "/kaggle/working")
os.makedirs(WORK_DIR, exist_ok=True)


def find_one(pattern):
    hits = sorted(glob.glob(f"{INPUT_DIR}/**/{pattern}", recursive=True))
    return hits[0] if hits else None


P = {
    "eval_utils": find_one("eval_utils.py"),
    "res_4_3": find_one("results_4_3.csv"),
    "preds_4_3": find_one("preds_test_4_3.parquet") or find_one("preds_test_4_3.csv"),
    "res_4_4a": find_one("results_4_4a.csv"),
    "preds_4_4a": find_one("preds_test_4_4a.parquet"),
    "res_4_4b": find_one("results_4_4b.csv"),
    "preds_4_4b": find_one("preds_test_4_4b.parquet"),
    "res_4_4c": find_one("results_4_4c.csv"),
    "preds_4_4c": find_one("preds_test_4_4c.parquet"),
}
for k, v in P.items():
    print(f"{k:12s}: {v}")
assert all(P.values()), "Missing one or more input files from Phases 4.2, 4.3, 4.4a, 4.4b, 4.4c."

sys.path.insert(0, os.path.dirname(P["eval_utils"]))
import eval_utils as ev

from IPython.display import display, HTML

def show_html(df, title, color="#2a78d6"):
    display(HTML(f"<h4>{title}</h4>"))
    display(df.style.hide(axis="index").set_table_styles([
        {"selector": "th", "props": [("background-color", color), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
        {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0"), ("white-space", "nowrap")]},
    ]))

read = lambda p: pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
"""
)

md("## 2. Unified 5-Model Comparison Table")

code(
    """
r43 = pd.read_csv(P["res_4_3"])
r44a = pd.read_csv(P["res_4_4a"])
r44b = pd.read_csv(P["res_4_4b"])
r44c = pd.read_csv(P["res_4_4c"])

all_res = pd.concat([r43, r44a, r44b, r44c], ignore_index=True)
all_res = all_res.rename(columns={"cv_pr_auc": "cv_pr_auc_raw"})

# Primary comparison uses the final calibrated version of each 4.4 model + LR & DT from 4.3.
# Note: Model family & hyperparameters are chosen strictly by 5-fold CV PR-AUC (raw tuning);
# Isotonic calibration is chosen over raw for probability honesty (Brier / Log Loss on OOF);
# Each threshold is the best-F1 cut-off on that exact variant's OOF predictions;
# Test set is scored ONCE afterward to confirm generalization.
MAIN_MODELS = ["XGB_cal", "RF_cal", "DT", "LR", "KNN_cal"]
main_df = all_res[all_res["model"].isin(MAIN_MODELS)].copy()
main_df = main_df.sort_values("cv_pr_auc_raw", ascending=False).reset_index(drop=True)

cols = [
    "model", "cv_pr_auc_raw", "cv_sd", "oof_pr_auc", "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high",
    "roc_auc", "precision", "recall", "f1", "recall_top10", "precision_top10",
    "brier", "log_loss", "threshold",
]
show_html(main_df[cols].round(4), "Primary 5-Model Comparison (Sorted by 5-Fold CV PR-AUC of Raw Tuned Model)")
print("Note: CV scores are slightly optimistic because hyperparameters were tuned on them; Test PR-AUC is the honest estimate.")

winner_row = main_df.iloc[0]
winner_name = winner_row["model"]
print(f"\\nWINNER (by 5-fold CV PR-AUC): {winner_name} | CV PR-AUC (raw) = {winner_row['cv_pr_auc_raw']:.4f} | OOF PR-AUC (cal) = {winner_row['oof_pr_auc']:.4f} | Test PR-AUC = {winner_row['pr_auc']:.4f}")
"""
)

md("## 3. Paired Bootstrap Significance Tests (Winner vs. All Other Models)")

code(
    """
p43 = read(P["preds_4_3"])
p44a = read(P["preds_4_4a"])
p44b = read(P["preds_4_4b"])
p44c = read(P["preds_4_4c"])

merged = (
    p43[["msno", "is_churn", "auto_group", "user_type", "p_lr", "p_dt"]]
    .merge(p44a[["msno", "p_rf_raw", "p_rf_cal"]], on="msno", validate="one_to_one")
    .merge(p44b[["msno", "p_xgb_raw", "p_xgb_cal"]], on="msno", validate="one_to_one")
    .merge(p44c[["msno", "p_knn_raw", "p_knn_cal"]], on="msno", validate="one_to_one")
)
assert len(merged) == len(p43), "User count mismatch when merging test predictions!"

y_te = merged["is_churn"].values
pred_map = {
    "LR": merged["p_lr"].values,
    "DT": merged["p_dt"].values,
    "RF_cal": merged["p_rf_cal"].values,
    "XGB_cal": merged["p_xgb_cal"].values,
    "KNN_cal": merged["p_knn_cal"].values,
}

boot_rows = []
p_win = pred_map[winner_name]
for other in [m for m in main_df["model"] if m != winner_name]:
    d, (lo, hi), share = ev.paired_bootstrap(y_te, p_win, pred_map[other], n=1000)
    boot_rows.append({
        "comparison": f"{winner_name} minus {other}",
        "diff_pr_auc": d,
        "ci_low": lo,
        "ci_high": hi,
        "winner_win_pct": share * 100,
        "significant_95": bool(lo > 0 or hi < 0),
    })

boot_df = pd.DataFrame(boot_rows)
show_html(boot_df.round(4), "Paired Bootstrap Significance Tests on Test PR-AUC (1,000 Resamples)", color="#1b9e77")
"""
)

md("## 4. Comparison Graphs")

code(
    """
PALETTE = {
    "XGB_cal": "#1b9e77",
    "RF_cal": "#2a78d6",
    "DT": "#7570b3",
    "LR": "#8a8a85",
    "KNN_cal": "#d95f02",
}
LABELS = {
    "XGB_cal": "XGBoost (cal)",
    "RF_cal": "Random Forest (cal)",
    "DT": "Decision Tree",
    "LR": "Logistic Regression",
    "KNN_cal": "KNN (cal)",
}

# Plot 1: CV vs Test PR-AUC + Overlaid PR Curves
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
order_m = main_df["model"].tolist()[::-1]
y_pos = np.arange(len(order_m))

cv_vals = [main_df.set_index("model").loc[m, "cv_pr_auc_raw"] for m in order_m]
te_vals = [main_df.set_index("model").loc[m, "pr_auc"] for m in order_m]
te_lo = [main_df.set_index("model").loc[m, "pr_auc"] - main_df.set_index("model").loc[m, "pr_auc_ci_low"] for m in order_m]
te_hi = [main_df.set_index("model").loc[m, "pr_auc_ci_high"] - main_df.set_index("model").loc[m, "pr_auc"] for m in order_m]

axes[0].barh(y_pos + 0.18, cv_vals, 0.34, color="#b8c9e0", label="5-Fold CV PR-AUC (raw tuned)")
axes[0].barh(y_pos - 0.18, te_vals, 0.34, xerr=[te_lo, te_hi], color=[PALETTE[m] for m in order_m],
             capsize=3, label="Test PR-AUC (95% CI)")
for i, (cv_v, te_v) in enumerate(zip(cv_vals, te_vals)):
    axes[0].text(cv_v + 0.008, i + 0.18, f"{cv_v:.3f}", va="center", fontsize=8.5)
    axes[0].text(te_v + 0.032, i - 0.18, f"{te_v:.3f}", va="center", fontsize=8.5, fontweight="bold")
axes[0].axvline(y_te.mean(), color="k", ls=":", lw=0.9, label=f"Random ({y_te.mean():.3f})")
axes[0].set_yticks(y_pos, [LABELS[m] for m in order_m])
axes[0].set(xlabel="PR-AUC", xlim=(0, 0.78), title="5-Model Comparison: CV vs Test PR-AUC")
axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)

for m in main_df["model"]:
    pr, rc, _ = precision_recall_curve(y_te, pred_map[m])
    auc_v = main_df.set_index("model").loc[m, "pr_auc"]
    axes[1].plot(rc, pr, lw=2, color=PALETTE[m], label=f"{LABELS[m]} ({auc_v:.3f})")
axes[1].axhline(y_te.mean(), color="k", ls=":", lw=0.9, label=f"Random ({y_te.mean():.3f})")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Test Precision-Recall Curves (All 5 Models)")
axes[1].legend(frameon=False, fontsize=8.5)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/comparison_pr_auc_4_4d.png", dpi=150)
plt.show()
"""
)

code(
    """
# Plot 2: Top-K% Budget Lift + Brier Score Comparison
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
ks = [5, 10, 15, 20, 25, 30]
for m in main_df["model"]:
    idx = np.argsort(-pred_map[m])
    ys = y_te[idx]
    recs = [ys[: max(1, int(len(y_te) * k / 100))].sum() / y_te.sum() * 100 for k in ks]
    axes[0].plot(ks, recs, "o-", lw=2, color=PALETTE[m], label=LABELS[m])
axes[0].plot(ks, ks, "k:", lw=1, label="Random targeting")
axes[0].set(xlabel="Top K% users targeted", ylabel="% of all churners caught",
            title="Retention Budget Lift Curve (Test)", ylim=(0, 100))
axes[0].legend(frameon=False, fontsize=8.5)

briers = [main_df.set_index("model").loc[m, "brier"] for m in order_m]
axes[1].barh(y_pos, briers, 0.5, color=[PALETTE[m] for m in order_m])
for i, b in enumerate(briers):
    axes[1].text(b + 0.002, i, f"{b:.4f}", va="center", fontsize=9)
axes[1].set_yticks(y_pos, [LABELS[m] for m in order_m])
axes[1].set(xlabel="Brier Score (lower = more honest probabilities)", xlim=(0, max(briers) * 1.2),
            title="Probability Calibration (Brier Score, Test)")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/comparison_lift_brier_4_4d.png", dpi=150)
plt.show()
"""
)

md("## 5. Save Unified Comparison & Winner Files")

code(
    """
all_res.to_csv(f"{WORK_DIR}/all_models_raw_and_cal_4_4d.csv", index=False)
main_df.to_csv(f"{WORK_DIR}/model_comparison_4_4d.csv", index=False)
boot_df.to_csv(f"{WORK_DIR}/paired_bootstrap_4_4d.csv", index=False)
merged.to_parquet(f"{WORK_DIR}/preds_test_all_4_4d.parquet", index=False)

winner_info = {
    "winner_model": winner_name,
    "selection_criterion": "5-fold CV PR-AUC (raw tuned); calibrated selected for probability honesty",
    "cv_pr_auc_raw": float(winner_row["cv_pr_auc_raw"]),
    "oof_pr_auc_cal": float(winner_row["oof_pr_auc"]),
    "cv_sd": float(winner_row["cv_sd"]),
    "test_pr_auc": float(winner_row["pr_auc"]),
    "test_pr_auc_ci": [float(winner_row["pr_auc_ci_low"]), float(winner_row["pr_auc_ci_high"])],
    "test_roc_auc": float(winner_row["roc_auc"]),
    "test_f1": float(winner_row["f1"]),
    "recall_top10": float(winner_row["recall_top10"]),
    "brier": float(winner_row["brier"]),
    "threshold": float(winner_row["threshold"]),
}
with open(f"{WORK_DIR}/winner_4_4d.json", "w") as f:
    json.dump(winner_info, f, indent=2)

print("Saved files:", sorted(os.listdir(WORK_DIR)))
"""
)

md(
    """
## 6. Summary (fill after running on Kaggle)

* **Winning Model (by CV PR-AUC):** ___
* **CV PR-AUC / Test PR-AUC (95% CI):** ___ / ___
* **Paired Bootstrap vs. Runner-up:** ___
* **Next:** Phase 4.5 (Lead-time curve 30/14/7/0d & subgroup breakdown using the winning model).
"""
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": cells,
}

nb_path = os.path.join(OUT_DIR, "phase-4-4d-compare-select.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Wrote {nb_path} ({len(cells)} cells)")
