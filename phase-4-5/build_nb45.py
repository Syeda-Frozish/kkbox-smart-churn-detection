"""Build Phase 4.5 notebook: Lead-Time Curve (30/14/7/0d) & Subgroup Analysis (Raw XGB)."""
import json
import os

OUT_DIR = r"E:\ML\kkbox-churn-v2\phase-4-5"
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
# KKBox Smart Churn Detection — Phase 4.5: Early-Warning Lead Curve & Subgroups
**CS 245 Machine Learning — NUST SEECS**

**Locked Decisions & Amendment Used in This Notebook**
* **Amendment 1 (`Raw XGB`):** Uses `XGB_raw` (`max_depth=3, learning_rate=0.03, min_child_weight=10, scale_pos_weight=1.0, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0`), because Phase 4.4b showed `XGB_raw` already has better Brier (`0.0474` vs `0.0475`) and PR-AUC (`0.6320` vs `0.6308`) than isotonic-calibrated XGB, and works directly with SHAP in Phase 4.6.
* **Retrained Per Lead:** Trains a fresh leak-free `XGB_raw` pipeline separately at each lead (`30, 14, 7, 0` days) so feature distribution differences across leads are handled fairly.
* **Primary Lead Metrics:** **PR-AUC** and **Recall@Top-10%** (threshold-free / fixed budget); F1 is secondary.
* **Common Eligible User Set:** Primary lead curve runs on users eligible at **all 4 leads** (`30, 14, 7, 0`) so populations match; full-`n` per lead is also reported.
* **Subgroup Rule:** Uses **global** threshold and **global** Top-10% cut-off (no per-subgroup threshold tuning). Full metrics + 95% CI only when `n_churners >= 30`; descriptive only if `< 30`.
* **Silent Churn Definition:** Churner (`is_churn == 1`) with zero listening in the recent 14-day window (`rec_active_share == 0`). *(Caveat: listening & segment features are inputs to the model.)*
* **Test Set Declaration:** Test evaluation across the 4 leads is strictly for reporting O1; no hyperparameters or model choices are made on test.

**Attach before running (Add Input → Your Work):** Phase 4.1 (`hafsabiibii/phase-4-1`) and Phase 4.2 (`hafsabiibii/phase-4-2`).
"""
)

md("## 1. Setup & Load Multi-Lead Snapshots")

code(
    """
import os, glob, json, sys, time, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 220)

INPUT_DIR = os.environ.get("INPUT_DIR", "/kaggle/input")
WORK_DIR = os.environ.get("WORK_DIR", "/kaggle/working")
os.makedirs(WORK_DIR, exist_ok=True)

RANDOM_STATE = 42
LEADS = [30, 14, 7, 0]
MAIN_LEAD = 14
K_LOCKED = 3
BLUE, TEAL, GREY, ORANGE = "#2a78d6", "#1b9e77", "#8a8a85", "#d95f02"

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.03,
    min_child_weight=10,
    scale_pos_weight=1.0,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=5.0,
    eval_metric="aucpr",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


def find_one(pattern):
    hits = sorted(glob.glob(f"{INPUT_DIR}/**/{pattern}", recursive=True))
    return hits[0] if hits else None


P = {
    "snapshots (4.1)": find_one("snapshots_v2.parquet") or find_one("snapshots_v2.csv.gz"),
    "model_data (4.2)": find_one("model_data_v2.parquet") or find_one("model_data_v2.csv.gz"),
    "eval_utils (4.2)": find_one("eval_utils.py"),
}
for k, v in P.items():
    print(f"{k:20s}: {v}")
assert all(P.values()), "Attach Phase 4.1 and Phase 4.2 outputs."

sys.path.insert(0, os.path.dirname(P["eval_utils (4.2)"]))
import eval_utils as ev

from IPython.display import display, HTML

def show_html(df, title, color="#2a78d6"):
    display(HTML(f"<h4>{title}</h4>"))
    display(df.style.hide(axis="index").set_table_styles([
        {"selector": "th", "props": [("background-color", color), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
        {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0"), ("white-space", "nowrap")]},
    ]))

read = lambda p, **kw: pd.read_parquet(p, **kw) if p.endswith(".parquet") else pd.read_csv(p)
"""
)

code(
    """
raw_all = read(P["snapshots (4.1)"])
meta_all = read(P["model_data (4.2)"])
user_split = meta_all[["msno", "split"]].drop_duplicates("msno")

data = raw_all.merge(user_split, on="msno", how="inner", validate="many_to_one")

RENEWAL_NUM = ["last_auto_renew", "last_cancel", "n_cancels", "n_pay_methods"]
RENEWAL_CAT = ["last_pay_method"]
LISTEN_NUM = [
    "rec_active_share", "rec_mins_pd", "rec_songs_pd", "rec_unq_pd", "rec_full_ratio", "rec_skip_ratio",
    "base_active_share", "base_mins_pd", "base_songs_pd", "base_unq_pd", "base_full_ratio", "base_skip_ratio",
    "decline_mins", "decline_active", "decline_songs", "days_since_listen", "no_listen_in_window",
    "has_any_listening", "listened_before_first_pay",
]
HISTORY_NUM = ["n_lapses", "n_payments", "history_days", "short_history", "days_since_payment"]
PRICE_NUM = ["last_list_price", "last_paid", "last_discount", "total_paid", "last_plan_days"]
CONTEXT_NUM = ["age", "reg_days"]
CONTEXT_CAT = ["city", "registered_via", "gender"]

LOG_COLS = {
    "rec_mins_pd", "rec_songs_pd", "rec_unq_pd", "base_mins_pd", "base_songs_pd", "base_unq_pd",
    "days_since_listen", "days_since_payment", "history_days", "reg_days", "total_paid",
    "n_payments", "last_plan_days", "last_list_price", "last_paid",
}

MECH = {
    "Renewal friction": (RENEWAL_NUM, RENEWAL_CAT),
    "Disengagement": (LISTEN_NUM, []),
    "Payment history": (HISTORY_NUM, []),
    "Price": (PRICE_NUM, []),
}
CONTEXT = (CONTEXT_NUM, CONTEXT_CAT)
ALL_MECHS = list(MECH)

for c in RENEWAL_CAT + CONTEXT_CAT:
    data[c] = data[c].astype(str).replace({"nan": "missing", "None": "missing"})

used = RENEWAL_NUM + RENEWAL_CAT + LISTEN_NUM + HISTORY_NUM + PRICE_NUM + CONTEXT_NUM + CONTEXT_CAT

# Identify common eligible users across all 4 leads
lead_sets = [set(data.loc[data["lead"] == ld, "msno"]) for ld in LEADS]
common_users = set.intersection(*lead_sets)

elig_rows = []
for ld in LEADS:
    sub = data[data["lead"] == ld]
    tr_sub = sub[sub["split"] == "train"]
    te_sub = sub[sub["split"] == "test"]
    elig_rows.append({
        "lead": ld,
        "total_n": len(sub),
        "train_n": len(tr_sub),
        "test_n": len(te_sub),
        "test_churners": int(te_sub["is_churn"].sum()),
        "test_churn_rate": float(te_sub["is_churn"].mean()),
        "in_common_set": int(sub["msno"].isin(common_users).sum()),
    })
elig_df = pd.DataFrame(elig_rows)
show_html(elig_df.round(4), "User Eligibility Across Leads (30, 14, 7, 0 Days)")
print(f"Common eligible users across all 4 leads: {len(common_users):,}")
"""
)

md("## 2. Leak-Free Pipeline (Same as Phase 4.4b)")

code(
    """
KM_FEATS = [
    "rec_active_share", "rec_mins_pd", "rec_unq_pd", "rec_full_ratio", "rec_skip_ratio",
    "days_since_listen", "decline_mins", "decline_active", "base_mins_pd",
]
KM_LOG = ["rec_mins_pd", "rec_unq_pd", "days_since_listen", "base_mins_pd"]
SEG_NAMES = ["Declining", "Power listeners", "Casual listeners", "Inactive"]


class KMeansSegments(BaseEstimator, TransformerMixin):
    def __init__(self, k=3, random_state=42):
        self.k, self.random_state = k, random_state

    def _prep(self, X):
        Z = X[KM_FEATS].astype(float).copy()
        for c in KM_LOG:
            Z[c] = np.log1p(Z[c].clip(lower=0))
        return Z.fillna(self.fill_)

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.fill_ = X[KM_FEATS].median()
        act = X["has_any_listening"].values == 1
        Z = self._prep(X[act])
        self.scaler_ = StandardScaler().fit(Z)
        self.km_ = KMeans(n_clusters=self.k, n_init=10, random_state=self.random_state).fit(
            self.scaler_.transform(Z)
        )
        cen = pd.DataFrame(self.scaler_.inverse_transform(self.km_.cluster_centers_), columns=KM_FEATS)
        left = list(cen.index)
        dec = int(cen.loc[left, "decline_mins"].idxmax()); left.remove(dec)
        pwr = int(cen.loc[left, "rec_mins_pd"].idxmax()); left.remove(pwr)
        self.name_of_ = {dec: 0, pwr: 1, left[0]: 2}
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros((len(X), 4))
        act = X["has_any_listening"].values == 1
        if act.any():
            lab = self.km_.predict(self.scaler_.transform(self._prep(X[act])))
            pos = np.array([self.name_of_[int(l)] for l in lab])
            out[np.where(act)[0], pos] = 1
        out[~act, 3] = 1
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array([f"seg_{n}" for n in SEG_NAMES], dtype=object)


def make_prep(mechs=ALL_MECHS):
    num, cat = list(CONTEXT[0]), list(CONTEXT[1])
    for m in mechs:
        num += MECH[m][0]
        cat += MECH[m][1]
    num_log = [c for c in num if c in LOG_COLS]
    num_plain = [c for c in num if c not in LOG_COLS]
    parts = [
        (
            "num_log",
            Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ]),
            num_log,
        ),
        ("num", SimpleImputer(strategy="median", add_indicator=True), num_plain),
        ("cat", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist", sparse_output=False), cat),
    ]
    if "Disengagement" in mechs:
        parts.append(("kmeans", KMeansSegments(K_LOCKED, RANDOM_STATE), KM_FEATS + ["has_any_listening"]))
    return ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)


def make_xgb():
    return Pipeline([("prep", make_prep()), ("clf", XGBClassifier(**XGB_PARAMS))])


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
"""
)

md(
    """
## 3. Lead-Time Early-Warning Curve (`30 → 14 → 7 → 0` days)
We retrain `XGB_raw` separately at each lead on:
1. **Common eligible user set** (primary apples-to-apples curve), and
2. **All eligible users at each lead** (operational check).
"""
)

code(
    """
def eval_lead(df_lead, label_set):
    tr = df_lead[df_lead["split"] == "train"].reset_index(drop=True)
    te = df_lead[df_lead["split"] == "test"].reset_index(drop=True)
    y_tr, y_te = tr["is_churn"].values, te["is_churn"].values
    X_tr, X_te = tr[used], te[used]

    cv_scores = cross_val_score(make_xgb(), X_tr, y_tr, cv=CV, scoring="average_precision", n_jobs=-1)
    oof_p = cross_val_predict(make_xgb(), X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
    thr = float(ev.best_f1_threshold(y_tr, oof_p))

    model = make_xgb().fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]

    m = ev.metrics(y_te, p_te, thr)
    lo, hi = ev.bootstrap_ci(y_te, p_te, n=1000)
    m.update({
        "user_set": label_set,
        "lead": int(df_lead["lead"].iloc[0]),
        "train_n": len(tr),
        "test_n": len(te),
        "test_churners": int(y_te.sum()),
        "test_churn_rate": float(y_te.mean()),
        "cv_pr_auc": float(cv_scores.mean()),
        "cv_sd": float(cv_scores.std()),
        "oof_pr_auc": float(average_precision_score(y_tr, oof_p)),
        "pr_auc_ci_low": lo,
        "pr_auc_ci_high": hi,
    })
    return m, model, te, p_te, thr


t0 = time.time()
lead_rows = []
main_artifacts = {}

for ld in LEADS:
    sub_full = data[data["lead"] == ld]
    sub_comm = sub_full[sub_full["msno"].isin(common_users)]
    m_comm, _, _, _, _ = eval_lead(sub_comm, "Common")
    lead_rows.append(m_comm)
    m_full, mod_f, te_f, p_te_f, thr_f = eval_lead(sub_full, "Full")
    lead_rows.append(m_full)
    if ld == MAIN_LEAD:
        main_artifacts = {"model": mod_f, "test_df": te_f, "p_te": p_te_f, "thr": thr_f}

lead_df = pd.DataFrame(lead_rows)
show_l = [
    "user_set", "lead", "test_n", "test_churners", "cv_pr_auc",
    "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "recall_top10", "precision_top10",
    "roc_auc", "f1", "brier", "threshold",
]
show_html(lead_df[show_l].round(4), "O1 Lead-Time Curve (Common vs Full Eligible Set)")
print(f"Lead-time runs finished in {(time.time() - t0)/60:.1f} min")
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
for uset, col, mk in [("Common", BLUE, "s-"), ("Full", GREY, "o--")]:
    sub = lead_df[lead_df["user_set"] == uset].sort_values("lead", ascending=False)
    x = np.arange(len(sub))
    axes[0].plot(x, sub["pr_auc"], mk, color=col, lw=2, label=f"{uset} set")
    if uset == "Common":
        axes[0].fill_between(x, sub["pr_auc_ci_low"], sub["pr_auc_ci_high"], color=BLUE, alpha=0.14)
        for xi, v in zip(x, sub["pr_auc"]):
            axes[0].text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].plot(x, sub["recall_top10"] * 100, mk, color=col, lw=2, label=f"{uset} set")
    if uset == "Common":
        for xi, v in zip(x, sub["recall_top10"] * 100):
            axes[1].text(xi, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

axes[0].set_xticks(range(len(LEADS)), [f"{ld}d" for ld in LEADS])
axes[0].set(xlabel="Days before expiry", ylabel="Test PR-AUC", ylim=(0.45, 0.78),
            title="O1 Early Warning: Test PR-AUC (95% CI on Common Set)")
axes[0].legend(frameon=False)

axes[1].set_xticks(range(len(LEADS)), [f"{ld}d" for ld in LEADS])
axes[1].set(xlabel="Days before expiry", ylabel="Recall @ Top 10% (%)", ylim=(45, 78),
            title="O1 Early Warning: Churners Caught in Top-10% Budget")
axes[1].legend(frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/lead_curve_4_5.png", dpi=150)
plt.show()
"""
)

md(
    """
## 4. Subgroup & Silent Churn Breakdown (14-Day Main Lead)
* Uses **global** OOF best-F1 threshold and **global** Top-10% flag (never tuned per subgroup).
* Full metrics + 95% bootstrap CI are reported when `n_churners >= 30`; smaller subgroups are marked descriptive only.
"""
)

code(
    """
te14 = main_artifacts["test_df"].copy().reset_index(drop=True)
p_te14 = main_artifacts["p_te"]
thr14 = main_artifacts["thr"]
mod14 = main_artifacts["model"]

te14["p_xgb"] = p_te14
te14["pred_churn"] = (p_te14 >= thr14).astype(int)
k10 = max(1, int(len(te14) * 0.10))
top10_cut = float(np.sort(p_te14)[-k10])
te14["in_top10"] = (p_te14 >= top10_cut).astype(int)

# Assign K-Means segment names using the fitted 14-day pipeline's KMeans step
km_step = mod14.named_steps["prep"].named_transformers_["kmeans"]
seg_mat = km_step.transform(te14[KM_FEATS + ["has_any_listening"]])
te14["segment"] = [SEG_NAMES[int(i)] for i in np.argmax(seg_mat, axis=1)]

te14["auto_group"] = np.where(te14["last_auto_renew"] == 1, "Auto-renew", "Manual")
te14["user_type"] = np.where(te14["short_history"] == 1, "New (<98d)", "Established")
te14["silent_group"] = np.where(te14["rec_active_share"] == 0, "Silent (0 recent listen)", "Active (listened)")


def eval_subgroup(df_sub, group_col, group_val):
    y_s = df_sub["is_churn"].values
    p_s = df_sub["p_xgb"].values
    n_u = len(df_sub)
    n_pos = int(y_s.sum())
    row = {
        "dimension": group_col,
        "subgroup": group_val,
        "n_users": n_u,
        "n_churners": n_pos,
        "churn_rate": float(y_s.mean()),
        "share_of_all_churners": float(n_pos / max(1, te14["is_churn"].sum())),
        "top10_catch_rate": float(df_sub.loc[df_sub["is_churn"] == 1, "in_top10"].mean()) if n_pos > 0 else np.nan,
        "reliability": "Full (>=30 churners)" if n_pos >= 30 else "Descriptive only (<30)",
    }
    if n_pos >= 30 and (n_u - n_pos) >= 30:
        m = ev.metrics(y_s, p_s, thr14)
        lo, hi = ev.bootstrap_ci(y_s, p_s, n=1000)
        row.update({
            "pr_auc": m["pr_auc"],
            "pr_auc_ci_low": lo,
            "pr_auc_ci_high": hi,
            "roc_auc": m["roc_auc"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "brier": m["brier"],
        })
    else:
        row.update({k: np.nan for k in ["pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "roc_auc", "precision", "recall", "f1", "brier"]})
    return row


sub_rows = []
for col in ["auto_group", "user_type", "silent_group", "segment"]:
    for val, grp in te14.groupby(col):
        sub_rows.append(eval_subgroup(grp, col, val))

sub_df = pd.DataFrame(sub_rows)
show_html(sub_df.round(4), "14-Day Subgroup Evaluation (Global Threshold & Top-10%)", color="#1b9e77")

# Extra silent-churn transparency check
silent_all_6m = int(((te14["is_churn"] == 1) & (te14["no_listen_in_window"] == 1)).sum())
silent_rec_14d = int(((te14["is_churn"] == 1) & (te14["rec_active_share"] == 0)).sum())
print(f"\\nSilent churners in test: rec_active_share==0 -> {silent_rec_14d}/{int(te14['is_churn'].sum())} ({silent_rec_14d/te14['is_churn'].sum()*100:.1f}%) | no_listen_in_window==1 -> {silent_all_6m}/{int(te14['is_churn'].sum())} ({silent_all_6m/te14['is_churn'].sum()*100:.1f}%)")
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
plot_sub = sub_df[sub_df["dimension"].isin(["auto_group", "user_type", "silent_group"])].copy()
plot_sub = plot_sub.iloc[::-1].reset_index(drop=True)
y_p = np.arange(len(plot_sub))

axes[0].barh(y_p - 0.18, plot_sub["churn_rate"] * 100, 0.34, color=GREY, label="Base churn rate (%)")
axes[0].barh(y_p + 0.18, plot_sub["top10_catch_rate"] * 100, 0.34, color=BLUE, label="Caught in global Top-10% (%)")
for i, r in plot_sub.iterrows():
    axes[0].text(r["churn_rate"] * 100 + 1, i - 0.18, f"{r['churn_rate']*100:.1f}%", va="center", fontsize=8)
    axes[0].text(r["top10_catch_rate"] * 100 + 1, i + 0.18, f"{r['top10_catch_rate']*100:.1f}%", va="center", fontsize=8, fontweight="bold")
axes[0].set_yticks(y_p, plot_sub["subgroup"])
axes[0].set(xlabel="Percentage (%)", xlim=(0, 105), title="Subgroup Churn Rate vs. Global Top-10% Catch Rate")
axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)

seg_sub = sub_df[sub_df["dimension"] == "segment"].sort_values("churn_rate", ascending=True).reset_index(drop=True)
y_s = np.arange(len(seg_sub))
axes[1].barh(y_s - 0.18, seg_sub["churn_rate"] * 100, 0.34, color=GREY, label="Base churn rate (%)")
axes[1].barh(y_s + 0.18, seg_sub["top10_catch_rate"] * 100, 0.34, color=TEAL, label="Caught in global Top-10% (%)")
for i, r in seg_sub.iterrows():
    axes[1].text(r["churn_rate"] * 100 + 1, i - 0.18, f"{r['churn_rate']*100:.1f}%", va="center", fontsize=8)
    axes[1].text(r["top10_catch_rate"] * 100 + 1, i + 0.18, f"{r['top10_catch_rate']*100:.1f}%", va="center", fontsize=8, fontweight="bold")
axes[1].set_yticks(y_s, seg_sub["subgroup"])
axes[1].set(xlabel="Percentage (%)", xlim=(0, 105), title="K-Means Segments: Churn Rate vs. Top-10% Catch Rate")
axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/subgroups_4_5.png", dpi=150)
plt.show()
"""
)

md("## 5. Save Phase 4.5 Outputs (for Phase 4.6 & Frontend)")

code(
    """
elig_df.to_csv(f"{WORK_DIR}/lead_eligibility_4_5.csv", index=False)
lead_df.to_csv(f"{WORK_DIR}/lead_curve_4_5.csv", index=False)
sub_df.to_csv(f"{WORK_DIR}/subgroups_4_5.csv", index=False)

save_cols = ["msno", "is_churn", "p_xgb", "pred_churn", "in_top10", "auto_group", "user_type", "silent_group", "segment"]
te14[save_cols].to_parquet(f"{WORK_DIR}/preds_lead14_4_5.parquet", index=False)
joblib.dump(mod14, f"{WORK_DIR}/xgb_raw_lead14_4_5.joblib", compress=3)
print("Saved files:", sorted(os.listdir(WORK_DIR)))
"""
)

md(
    """
## 6. Summary (fill after running on Kaggle)

* **O1 Lead-Time Curve (Common Set PR-AUC / Recall@Top-10%):** 30d: ___ | 14d: ___ | 7d: ___ | 0d: ___
* **Auto vs. Manual (14d Test):** ___
* **New vs. Established (14d Test):** ___
* **Silent Churn (`rec_active_share == 0`):** ___
* **Next:** Phase 4.6 (SHAP per-user reasons on `xgb_raw_lead14_4_5.joblib` + O4 retention action matrix).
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

nb_path = os.path.join(OUT_DIR, "phase-4-5-lead-subgroups.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Wrote {nb_path} ({len(cells)} cells)")
