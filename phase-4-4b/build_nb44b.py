"""Build Phase 4.4b notebook: XGBoost + Calibration (leak-free, anti-overfitting)."""
import json
import os

OUT_DIR = r"E:\ML\kkbox-churn-v2\phase-4-4b"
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
# KKBox Smart Churn Detection — Phase 4.4b: XGBoost & Calibration
**CS 245 Machine Learning — NUST SEECS**

**What this notebook does**
1. Loads the **14-day snapshot** (`snapshots_v2`) and the exact v1 train/test split (`model_data_v2`) from Phases 4.1 and 4.2.
2. Uses the **exact same leak-free per-fold pipeline** as Phases 4.3 and 4.4a (median imputation + missingness indicator, `log1p`, rare-category grouping at 1%, and K-Means `K=3` + Inactive fitted inside each CV training fold).
3. Tunes an **XGBoost** classifier with explicit **anti-overfitting constraints** (`max_depth`, `min_child_weight`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_lambda`) via 5-fold Stratified CV scored by **PR-AUC**.
4. Checks **Train vs CV PR-AUC** (overfitting diagnostic) and plots a validation curve across `max_depth`.
5. Applies **Isotonic Calibration** inside 5-fold CV (`CalibratedClassifierCV`) so predicted probabilities reflect true churn risk, without touching test data.
6. Chooses the **best-F1 threshold** on out-of-fold (OOF) predictions, then scores the untouched test set **once** (with 1,000-resample bootstrap 95% CI).
7. Saves all predictions, metrics, plots, and the calibrated pipeline for **Phase 4.4d (Model Comparison)** and the **Streamlit frontend**.

**Attach before running (Add Input → Your Work):** Phase 4.1 (`hafsabiibii/phase-4-1`) and Phase 4.2 (`hafsabiibii/phase-4-2`).
"""
)

md("## 1. Setup")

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
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
    log_loss,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)

INPUT_DIR = os.environ.get("INPUT_DIR", "/kaggle/input")
WORK_DIR = os.environ.get("WORK_DIR", "/kaggle/working")
os.makedirs(WORK_DIR, exist_ok=True)

RANDOM_STATE = 42
MAIN_LEAD = 14
K_LOCKED = 3
BLUE, TEAL, GREY = "#2a78d6", "#1b9e77", "#8a8a85"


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
assert P["snapshots (4.1)"] and P["model_data (4.2)"] and P["eval_utils (4.2)"], (
    "Attach Phase 4.1 and Phase 4.2 outputs."
)

sys.path.insert(0, os.path.dirname(P["eval_utils (4.2)"]))
import eval_utils as ev

from IPython.display import display, HTML

def show_html(df, title, color="#2a78d6", index=False):
    display(HTML(f"<h4>{title}</h4>"))
    st = df.style if index else df.style.hide(axis="index")
    display(st.set_table_styles([
        {"selector": "th", "props": [("background-color", color), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
        {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0"), ("white-space", "nowrap")]},
    ]))

read = lambda p, **kw: pd.read_parquet(p, **kw) if p.endswith(".parquet") else pd.read_csv(p)
"""
)

md("## 2. Load 14-day snapshot & exact train/test split")

code(
    """
raw = read(P["snapshots (4.1)"])
raw = raw[raw["lead"] == MAIN_LEAD].copy()
meta = read(P["model_data (4.2)"])
meta = meta[meta["lead"] == MAIN_LEAD][["msno", "lead", "split", "auto_group", "user_type"]]
data = raw.merge(meta, on=["msno", "lead"], how="inner", validate="one_to_one")

for c in ["snap", "first_pay"]:
    if c in data.columns:
        data[c] = pd.to_datetime(data[c])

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
assert len(used) == len(set(used)), "Duplicate column in mechanism definitions"
missing_cols = [c for c in used if c not in data.columns]
assert not missing_cols, f"Missing columns: {missing_cols}"

train = data[data["split"] == "train"].reset_index(drop=True)
test = data[data["split"] == "test"].reset_index(drop=True)
y_tr, y_te = train["is_churn"].values, test["is_churn"].values
X_tr, X_te = train[used], test[used]

assert train["msno"].isin(test["msno"]).sum() == 0, "Train/test user overlap detected!"
pos_weight = round(float((y_tr == 0).sum() / max(1, (y_tr == 1).sum())), 2)
print(f"Train: {len(train):,} users, churn {y_tr.mean()*100:.2f}% (neg/pos={pos_weight}) | Test: {len(test):,} users, churn {y_te.mean()*100:.2f}%")
print(f"Raw features used: {len(used)}")
"""
)

md(
    """
## 3. Leak-free per-fold pipeline
Every data-dependent step (median imputation, rare-category grouping, K-Means `K=3` + Inactive) is fitted **inside each CV training fold**, identical to Phases 4.3 and 4.4a.
"""
)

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


def make_xgb(**params):
    defaults = dict(
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    defaults.update(params)
    return Pipeline([("prep", make_prep()), ("clf", XGBClassifier(**defaults))])


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("Pipeline output columns:", len(make_prep().fit(X_tr).get_feature_names_out()))
"""
)

md(
    """
## 4. Hyperparameter tuning & overfitting check (5-fold CV on train only)
We constrain tree depth (`{3, 5, 7}`), leaf weight (`min_child_weight` in `{10, 30}`), learning rate (`{0.03, 0.08}`), and `scale_pos_weight` (`{1.0, pos_weight}`) with `subsample=0.8`, `colsample_bytree=0.7`, and `reg_lambda=5.0` to prevent overfitting. We inspect **Train vs. CV PR-AUC** directly.
"""
)

code(
    """
t0 = time.time()
XGB_GRID = {
    "clf__max_depth": [3, 5, 7],
    "clf__learning_rate": [0.03, 0.08],
    "clf__min_child_weight": [10, 30],
    "clf__scale_pos_weight": [1.0, pos_weight],
}

gs = GridSearchCV(
    make_xgb(),
    XGB_GRID,
    scoring="average_precision",
    cv=CV,
    n_jobs=-1,
    return_train_score=True,
    refit=True,
)
gs.fit(X_tr, y_tr)

cv_df = pd.DataFrame(gs.cv_results_)
show_cols = [
    "param_clf__max_depth", "param_clf__learning_rate", "param_clf__min_child_weight",
    "param_clf__scale_pos_weight", "mean_train_score", "mean_test_score", "std_test_score",
]
cv_table = cv_df[show_cols].sort_values("mean_test_score", ascending=False).copy()
cv_table["train_cv_gap"] = cv_table["mean_train_score"] - cv_table["mean_test_score"]
show_html(cv_table.head(8).round(4), "Top 8 XGBoost Configurations (5-Fold CV PR-AUC)")

best_params = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
best_cv_pr = float(gs.best_score_)
best_cv_sd = float(cv_df.loc[gs.best_index_, "std_test_score"])
best_train_pr = float(cv_df.loc[gs.best_index_, "mean_train_score"])
print(f"\\nChosen XGB params: {best_params}")
print(f"Train PR-AUC: {best_train_pr:.4f} | CV PR-AUC: {best_cv_pr:.4f} +/- {best_cv_sd:.4f} | Gap: {best_train_pr - best_cv_pr:.4f}")
print(f"GridSearch finished in {(time.time() - t0)/60:.1f} min")
"""
)

code(
    """
# Validation curve across max_depth (fixing best lr, min_child_weight, scale_pos_weight)
vc_sub = cv_df[
    (cv_df["param_clf__learning_rate"] == best_params["learning_rate"])
    & (cv_df["param_clf__min_child_weight"] == best_params["min_child_weight"])
    & (cv_df["param_clf__scale_pos_weight"] == best_params["scale_pos_weight"])
].sort_values("param_clf__max_depth")

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
depths = vc_sub["param_clf__max_depth"].astype(int)
axes[0].plot(depths, vc_sub["mean_train_score"], "o--", color=GREY, label="Train PR-AUC")
axes[0].plot(depths, vc_sub["mean_test_score"], "s-", color=BLUE, lw=2, label="5-Fold CV PR-AUC")
axes[0].fill_between(
    depths,
    vc_sub["mean_test_score"] - vc_sub["std_test_score"],
    vc_sub["mean_test_score"] + vc_sub["std_test_score"],
    color=BLUE, alpha=0.15,
)
axes[0].set(
    xlabel="max_depth", ylabel="PR-AUC",
    title=f"Overfitting check (lr={best_params['learning_rate']}, mcw={best_params['min_child_weight']}, spw={best_params['scale_pos_weight']})",
)
axes[0].legend(frameon=False)

top6 = cv_table.head(6).iloc[::-1]
labels = [
    f"d={int(r.param_clf__max_depth)}, lr={r.param_clf__learning_rate}, mcw={int(r.param_clf__min_child_weight)}, spw={r.param_clf__scale_pos_weight}"
    for r in top6.itertuples()
]
y_pos = np.arange(len(top6))
axes[1].barh(y_pos - 0.18, top6["mean_train_score"], 0.35, color=GREY, label="Train PR-AUC")
axes[1].barh(y_pos + 0.18, top6["mean_test_score"], 0.35, color=BLUE, label="CV PR-AUC")
axes[1].set_yticks(y_pos, labels)
axes[1].set(xlabel="PR-AUC", title="Top 6 XGB configs: Train vs CV")
axes[1].legend(frameon=False, loc="lower right")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/overfitting_check_4_4b.png", dpi=150)
plt.show()
"""
)

md(
    """
## 5. Isotonic calibration & out-of-fold threshold selection
We compute out-of-fold (OOF) predictions for **Raw XGB** and **Calibrated XGB** (`CalibratedClassifierCV` with `method='isotonic'` inside 5-fold CV), pick each variant's **best-F1 threshold** on OOF training predictions, and compare Brier scores.
"""
)

code(
    """
oof_raw = cross_val_predict(
    make_xgb(**best_params), X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1
)[:, 1]

cal_model = CalibratedClassifierCV(estimator=make_xgb(**best_params), method="isotonic", cv=CV)
oof_cal = cross_val_predict(
    cal_model, X_tr, y_tr, cv=CV, method="predict_proba", n_jobs=-1
)[:, 1]

cal_model.fit(X_tr, y_tr)

thr_raw = float(ev.best_f1_threshold(y_tr, oof_raw))
thr_cal = float(ev.best_f1_threshold(y_tr, oof_cal))

print(f"OOF Raw XGB        -> PR-AUC: {average_precision_score(y_tr, oof_raw):.4f} | Brier: {brier_score_loss(y_tr, oof_raw):.4f} | Best-F1 Thr: {thr_raw:.3f}")
print(f"OOF Calibrated XGB -> PR-AUC: {average_precision_score(y_tr, oof_cal):.4f} | Brier: {brier_score_loss(y_tr, oof_cal):.4f} | Best-F1 Thr: {thr_cal:.3f}")
"""
)

md("## 6. Test set evaluation (scored once)")

code(
    """
p_te_raw = gs.best_estimator_.predict_proba(X_te)[:, 1]
p_te_cal = cal_model.predict_proba(X_te)[:, 1]

rows = []
for name, p_te, thr, oof_p in [
    ("XGB_raw", p_te_raw, thr_raw, oof_raw),
    ("XGB_cal", p_te_cal, thr_cal, oof_cal),
]:
    m = ev.metrics(y_te, p_te, thr)
    lo, hi = ev.bootstrap_ci(y_te, p_te, n=1000)
    m.update({
        "model": name,
        "pr_auc_ci_low": lo,
        "pr_auc_ci_high": hi,
        "train_pr_auc": best_train_pr,
        "cv_pr_auc": best_cv_pr,
        "cv_sd": best_cv_sd,
        "oof_pr_auc": float(average_precision_score(y_tr, oof_p)),
        "settings": json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in best_params.items()}),
    })
    rows.append(m)

res = pd.DataFrame(rows).set_index("model")
show = [
    "pr_auc", "pr_auc_ci_low", "pr_auc_ci_high", "roc_auc",
    "precision", "recall", "f1", "recall_top10", "precision_top10",
    "brier", "log_loss", "threshold", "tp", "fp", "fn", "tn",
]
show_html(res[show].round(4).T.reset_index().rename(columns={"index": "Metric"}), "Phase 4.4b Test Results (Raw vs Calibrated XGBoost)")
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for name, p_te, col, mk in [("Raw XGB", p_te_raw, GREY, "o--"), ("Calibrated XGB", p_te_cal, BLUE, "s-")]:
    prob_true, prob_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    key = "XGB_raw" if "Raw" in name else "XGB_cal"
    axes[0].plot(prob_pred, prob_true, mk, color=col, lw=2, label=f"{name} (Brier {res.loc[key, 'brier']:.4f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1, label="Perfect calibration")
axes[0].set(xlabel="Mean predicted probability", ylabel="Actual churn fraction", title="Calibration curve (Test)")
axes[0].legend(frameon=False)

axes[1].hist(p_te_raw, bins=30, alpha=0.45, color=GREY, label="Raw XGB", density=True)
axes[1].hist(p_te_cal, bins=30, alpha=0.55, color=BLUE, label="Calibrated XGB", density=True)
axes[1].set(xlabel="Predicted churn probability", ylabel="Density", title="Score distribution (Test)")
axes[1].legend(frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/calibration_4_4b.png", dpi=150)
plt.show()
"""
)

code(
    """
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for name, p_te, col in [("XGB Raw", p_te_raw, GREY), ("XGB Calibrated", p_te_cal, BLUE)]:
    pr, rc, _ = precision_recall_curve(y_te, p_te)
    key = "XGB_raw" if "Raw" in name else "XGB_cal"
    axes[0].plot(rc, pr, color=col, lw=2, label=f"{name} (PR-AUC {res.loc[key, 'pr_auc']:.3f})")
axes[0].axhline(y_te.mean(), color="k", ls=":", lw=0.9, label=f"Random ({y_te.mean():.3f})")
axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve (Test)")
axes[0].legend(frameon=False)

r = res.loc["XGB_cal"]
cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
axes[1].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        axes[1].text(j, i, f"{int(cm[i, j]):,}", ha="center", va="center", fontsize=12,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
axes[1].set_xticks([0, 1], ["Pred stay", "Pred churn"])
axes[1].set_yticks([0, 1], ["Stayed", "Churned"])
axes[1].set_title(f"Calibrated XGB Confusion Matrix (thr {r['threshold']:.3f})")

ks = [5, 10, 15, 20, 25, 30]
order = np.argsort(-p_te_cal)
y_sorted = y_te[order]
recalls = [y_sorted[: max(1, int(len(y_te) * k / 100))].sum() / y_te.sum() * 100 for k in ks]
axes[2].plot(ks, recalls, "o-", color=BLUE, lw=2, label="Calibrated XGB")
axes[2].plot(ks, ks, "k:", lw=1, label="Random targeting")
for k, rec in zip(ks, recalls):
    axes[2].text(k, rec + 2.5, f"{rec:.1f}%", ha="center", fontsize=8)
axes[2].set(xlabel="Top K% users targeted", ylabel="% of all churners caught", title="Retention budget lift (Test)", ylim=(0, 105))
axes[2].legend(frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/test_results_4_4b.png", dpi=150)
plt.show()
"""
)

md("## 7. Feature & mechanism importance (XGBoost)")

code(
    """
xgb_fitted = gs.best_estimator_
feat_names = xgb_fitted.named_steps["prep"].get_feature_names_out()
imp = pd.Series(xgb_fitted.named_steps["clf"].feature_importances_, index=feat_names)
top15 = imp.sort_values(ascending=False)[:15][::-1]


def map_mech(col):
    base = col.replace("missingindicator_", "")
    if base.startswith("seg_") or any(base == c for c in LISTEN_NUM):
        return "Disengagement"
    if any(base == c or base.startswith("last_pay_method_") for c in RENEWAL_NUM + RENEWAL_CAT):
        return "Renewal friction"
    if any(base == c for c in HISTORY_NUM):
        return "Payment history"
    if any(base == c for c in PRICE_NUM):
        return "Price"
    return "Context"


mech_share = imp.groupby([map_mech(c) for c in imp.index]).sum().sort_values(ascending=True) * 100

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
axes[0].barh(top15.index, top15.values, color=BLUE)
axes[0].set(xlabel="Gain importance", title="XGBoost: Top 15 features")
axes[0].tick_params(axis="y", labelsize=8)

axes[1].barh(mech_share.index, mech_share.values, color=TEAL)
for i, v in enumerate(mech_share.values):
    axes[1].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9)
axes[1].set(xlabel="% share of total importance", title="XGBoost importance by churn mechanism")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/explain_4_4b.png", dpi=150)
plt.show()

show_html(top15[::-1][:10].round(4).reset_index().rename(columns={"index": "Feature", 0: "Gain"}), "Top 10 XGBoost Features")
show_html(mech_share[::-1].round(2).reset_index().rename(columns={"index": "Mechanism", 0: "Share (%)"}), "XGBoost Mechanism Importance Share (%)", color="#1b9e77")
"""
)

md("## 8. Save outputs for Phase 4.4d & Frontend")

code(
    """
res.reset_index().to_csv(f"{WORK_DIR}/results_4_4b.csv", index=False)

preds_te = pd.DataFrame({
    "msno": test["msno"],
    "is_churn": y_te,
    "auto_group": test["auto_group"],
    "user_type": test["user_type"],
    "p_xgb_raw": p_te_raw,
    "p_xgb_cal": p_te_cal,
})
preds_te.to_parquet(f"{WORK_DIR}/preds_test_4_4b.parquet", index=False)

preds_oof = pd.DataFrame({
    "msno": train["msno"],
    "is_churn": y_tr,
    "p_xgb_raw_oof": oof_raw,
    "p_xgb_cal_oof": oof_cal,
})
preds_oof.to_parquet(f"{WORK_DIR}/oof_preds_4_4b.parquet", index=False)

with open(f"{WORK_DIR}/best_params_4_4b.json", "w") as f:
    clean_params = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in best_params.items()}
    json.dump({"params": clean_params, "thr_raw": thr_raw, "thr_cal": thr_cal}, f, indent=2)

joblib.dump(cal_model, f"{WORK_DIR}/xgb_calibrated_4_4b.joblib", compress=3)
print("Saved files:", sorted(os.listdir(WORK_DIR)))
"""
)

md(
    """
## 9. Summary (fill after running on Kaggle)

| Item | Raw XGB | Calibrated XGB |
|---|---|---|
| Chosen settings | ___ | same (isotonic CV) |
| Train PR-AUC / CV PR-AUC | ___ / ___ | — |
| Threshold (OOF best F1) | ___ | ___ |
| Test PR-AUC (95% CI) | ___ | ___ |
| Test ROC-AUC | ___ | ___ |
| Test Precision / Recall / F1 | ___ | ___ |
| Recall in top 10% | ___ | ___ |
| Brier score (lower = better) | ___ | ___ |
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

nb_path = os.path.join(OUT_DIR, "phase-4-4b-xgboost.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Wrote {nb_path} ({len(cells)} cells)")
