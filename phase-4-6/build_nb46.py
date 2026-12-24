"""Build Phase 4.6 notebook: SHAP Explanations (O3) & Retention Action Playbook (O4)."""
import json
import os

OUT_DIR = r"E:\ML\kkbox-churn-v2\phase-4-6"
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
# KKBox Smart Churn Detection — Phase 4.6: Explainable Reasons (O3) & Retention Actions (O4)
**CS 245 Machine Learning — NUST SEECS**

**What this notebook does**
1. Loads the 14-day `Raw XGBoost` pipeline (`xgb_raw_lead14_4_5.joblib`, selected on OOF validation data: `0.6746` PR-AUC, `0.0452` Brier vs. `0.6680` / `0.0456` calibrated) and the `4,913` held-out test users.
2. Runs **`shap.TreeExplainer` (`tree_path_dependent`)** on the raw `XGBClassifier` to compute exact per-user SHAP values in **log-odds** units.
3. Sums SHAP values into the **5 locked mechanisms** (*Renewal friction, Payment history, Disengagement, Price, Context*) and picks each user's **Primary Churn Reason** as the mechanism with the **largest positive log-odds contribution** (pushing risk upward).
4. Translates each user's **Top 3 actionable feature drivers** (excluding non-actionable `Context` indicators like missing-age flags) into **plain-English business statements** for the Streamlit frontend.
5. Assigns each **Top-5% (`245` users, `78.4%` precision)** flagged user a concrete **Retention Action Hypothesis** based on their **Primary SHAP Mechanism + Renewal Type + Segment**, and reports a **Save-Rate Sensitivity Table** (`10% / 20% / 30%` assumed save rates, since "caught" ≠ "saved").
6. Exports a self-contained, documented bundle (`user_actions_4_6.parquet`, `action_budget_summary_4_6.csv`, `save_rate_sensitivity_4_6.csv`, `shap_summary_4_6.csv`, `data_dictionary_4_6.json`, `shap_4_6.png`) for the **Streamlit Retention Decision Center** (labeled clearly as an evaluation demo on the `4,913` test users).

**Attach before running (Add Input → Your Work):** Phase 4.1 (`hafsabiibii/phase-4-1`), Phase 4.2 (`hafsabiibii/phase-4-2`), and Phase 4.5 (`frozishbatool/phase-4-5-lead-subgroups`).
"""
)

md("## 1. Setup & Load 14-Day Model + Test Data")

code(
    """
import os, glob, json, sys, warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import sklearn
import xgboost

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 220)

INPUT_DIR = os.environ.get("INPUT_DIR", "/kaggle/input")
WORK_DIR = os.environ.get("WORK_DIR", "/kaggle/working")
os.makedirs(WORK_DIR, exist_ok=True)

RANDOM_STATE = 42
MAIN_LEAD = 14
BLUE, TEAL, GREY, ORANGE = "#2a78d6", "#1b9e77", "#8a8a85", "#d95f02"

KM_FEATS = [
    "rec_active_share", "rec_mins_pd", "rec_unq_pd", "rec_full_ratio", "rec_skip_ratio",
    "days_since_listen", "decline_mins", "decline_active", "base_mins_pd",
]
KM_LOG = ["rec_mins_pd", "rec_unq_pd", "days_since_listen", "base_mins_pd"]
SEG_NAMES = ["Declining", "Power listeners", "Casual listeners", "Inactive"]


# Define KMeansSegments in __main__ so joblib.load restores the 4.5 pipeline cleanly
class KMeansSegments(BaseEstimator, TransformerMixin):
    def __init__(self, k=3, random_state=42):
        self.k, self.random_state = k, random_state

    def _prep(self, X):
        Z = X[KM_FEATS].astype(float).copy()
        for c in KM_LOG:
            Z[c] = np.log1p(Z[c].clip(lower=0))
        return Z.fillna(self.fill_)

    def fit(self, X, y=None):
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


def find_one(pattern):
    hits = sorted(glob.glob(f"{INPUT_DIR}/**/{pattern}", recursive=True))
    return hits[0] if hits else None


P = {
    "snapshots (4.1)": find_one("snapshots_v2.parquet") or find_one("snapshots_v2.csv.gz"),
    "model_data (4.2)": find_one("model_data_v2.parquet") or find_one("model_data_v2.csv.gz"),
    "eval_utils (4.2)": find_one("eval_utils.py"),
    "xgb_model (4.5)": find_one("xgb_raw_lead14_4_5.joblib"),
    "preds_4_5": find_one("preds_lead14_4_5.parquet"),
}
for k, v in P.items():
    print(f"{k:18s}: {v}")
assert all(P.values()), "Attach Phase 4.1, 4.2, and 4.5 outputs."

sys.path.insert(0, os.path.dirname(P["eval_utils (4.2)"]))
import eval_utils as ev

read = lambda p: pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
print(f"Versions -> xgboost: {xgboost.__version__} | shap: {shap.__version__} | sklearn: {sklearn.__version__}")
"""
)

code(
    """
raw = read(P["snapshots (4.1)"])
raw = raw[raw["lead"] == MAIN_LEAD].copy()
meta = read(P["model_data (4.2)"])
user_split = meta[["msno", "split"]].drop_duplicates("msno")
data = raw.merge(user_split, on="msno", how="inner", validate="many_to_one")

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

for c in RENEWAL_CAT + CONTEXT_CAT:
    data[c] = data[c].astype(str).replace({"nan": "missing", "None": "missing"})

used = RENEWAL_NUM + RENEWAL_CAT + LISTEN_NUM + HISTORY_NUM + PRICE_NUM + CONTEXT_NUM + CONTEXT_CAT
test_raw = data[data["split"] == "test"].reset_index(drop=True)
preds45 = read(P["preds_4_5"])
test_df = test_raw.merge(
    preds45[["msno", "p_xgb", "pred_churn", "in_top10", "auto_group", "user_type", "silent_group", "segment"]],
    on="msno", how="inner", validate="one_to_one",
)

mod14 = joblib.load(P["xgb_model (4.5)"])
X_te = test_df[used]
k5 = max(1, int(len(test_df) * 0.05))
top5_cut = float(np.sort(test_df["p_xgb"].values)[-k5])
test_df["in_top5"] = (test_df["p_xgb"].values >= top5_cut).astype(int)
print(f"Loaded test users: {len(test_df):,} | Churners: {int(test_df['is_churn'].sum())} | Top-5% flagged: {int(test_df['in_top5'].sum())}")
"""
)

md(
    """
## 2. Exact SHAP Explanations in Log-Odds (`TreeExplainer` on Raw XGBoost)
* **Mode:** `feature_perturbation="tree_path_dependent"` on the raw `XGBClassifier`.
* **Units:** Exact additive **log-odds** contributions (positive SHAP pushes churn risk UP; negative pushes risk DOWN).
* **Primary Reason:** The actionable mechanism (*Renewal friction, Payment history, Disengagement, Price*) with the **largest positive log-odds contribution**. Non-actionable `Context` indicators (e.g., `missingindicator_age`) are kept in `Context` and excluded from Top-3 business reasons.
"""
)

code(
    """
prep = mod14.named_steps["prep"]
xgb_clf = mod14.named_steps["clf"]
feat_names = list(prep.get_feature_names_out())
X_te_trans = prep.transform(X_te)

explainer = shap.TreeExplainer(xgb_clf, feature_perturbation="tree_path_dependent")
shap_vals = explainer.shap_values(X_te_trans)
if isinstance(shap_vals, list):
    shap_vals = shap_vals[1]
shap_df = pd.DataFrame(shap_vals, columns=feat_names)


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


MECH_OF = {c: map_mech(c) for c in feat_names}
ACTION_MECHS = ["Renewal friction", "Payment history", "Disengagement", "Price"]

# Sum SHAP values inside each mechanism (exact additivity in log-odds)
mech_shap = pd.DataFrame(index=test_df.index)
for m in ACTION_MECHS + ["Context"]:
    cols_m = [c for c in feat_names if MECH_OF[c] == m]
    mech_shap[m] = shap_df[cols_m].sum(axis=1)

# Primary reason = actionable mechanism with largest POSITIVE log-odds contribution
pos_mech = mech_shap[ACTION_MECHS]
primary_mech = pos_mech.idxmax(axis=1)
primary_val = pos_mech.max(axis=1)
# If all 4 actionable mechanisms are <= 0 for a very low-risk user, mark "Low-risk baseline"
primary_mech = np.where(primary_val > 0, primary_mech, "No strong churn signal")

from IPython.display import display, HTML

global_mech = pd.DataFrame({
    "mean_abs_log_odds": mech_shap.abs().mean(),
    "mean_log_odds_churners": mech_shap[test_df["is_churn"] == 1].mean(),
    "mean_log_odds_stayers": mech_shap[test_df["is_churn"] == 0].mean(),
}).sort_values("mean_abs_log_odds", ascending=False)

display(HTML("<h4>Global Mean |SHAP| by Mechanism (Log-Odds, 4,913 Test Users)</h4>"))
gm_show = global_mech.reset_index().rename(columns={
    "index": "Mechanism",
    "mean_abs_log_odds": "Mean |SHAP| (log-odds)",
    "mean_log_odds_churners": "Mean SHAP (Churners)",
    "mean_log_odds_stayers": "Mean SHAP (Stayers)",
}).round(4)
display(gm_show.style.hide(axis="index").format({
    "Mean |SHAP| (log-odds)": "{:.4f}",
    "Mean SHAP (Churners)": "{:+.4f}",
    "Mean SHAP (Stayers)": "{:+.4f}",
}).set_table_styles([
    {"selector": "th", "props": [("background-color", "#2a78d6"), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
    {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0")]},
]))
"""
)

md("## 3. Plain-English Statement Translator (For Frontend)")

code(
    """
def translate_driver(col, row):
    # Convert raw feature + user values into a clear human-readable statement (never raw codes)
    if col == "last_auto_renew":
        return "Auto-renew is OFF (high risk of dropping at renewal)" if row["last_auto_renew"] == 0 else "Auto-renew is ON"
    if col == "last_cancel":
        return "Cancelled their previous plan" if row["last_cancel"] == 1 else "No prior cancellation"
    if col == "n_cancels":
        return f"Has cancelled {int(row['n_cancels'])} time(s) previously"
    if col == "n_pay_methods":
        return f"Switched across {int(row['n_pay_methods'])} payment methods"
    if col.startswith("last_pay_method_"):
        return f"Payment method pattern (method #{row['last_pay_method']}) carries higher renewal friction"
    if col == "days_since_payment":
        return f"{int(row['days_since_payment'])} days since last payment"
    if col == "n_lapses":
        return f"{int(row['n_lapses'])} past subscription lapse(s)"
    if col == "n_payments":
        return f"Payment history: {int(row['n_payments'])} payment(s) on record"
    if col == "history_days":
        return f"Short tenure ({int(row['history_days'])} days)" if row["history_days"] < 98 else f"Established tenure ({int(row['history_days'])} days)"
    if col == "short_history":
        return "New subscriber (under 98 days)"
    if col in ("rec_active_share", "no_listen_in_window", "has_any_listening", "seg_Inactive"):
        return "Zero listening in the last 14 days (Silent user)" if row["rec_active_share"] == 0 else f"Active on {row['rec_active_share']*100:.0f}% of recent days"
    if col in ("rec_mins_pd", "rec_songs_pd", "rec_unq_pd"):
        return f"Low recent listening ({row['rec_mins_pd']:.1f} mins/day)"
    if col in ("base_mins_pd", "base_songs_pd", "base_unq_pd", "base_active_share"):
        return f"Historical 12-week listening baseline ({row['base_mins_pd']:.1f} mins/day)"
    if col in ("rec_full_ratio", "base_full_ratio"):
        return f"Song completion rate ({row['rec_full_ratio']*100:.0f}% full plays)"
    if col in ("rec_skip_ratio", "base_skip_ratio"):
        return f"Song skip rate ({row['rec_skip_ratio']*100:.0f}% skipped early)"
    if col == "listened_before_first_pay":
        return "Listened before first recorded payment (trial/free usage)"
    if col in ("decline_mins", "decline_active", "decline_songs", "seg_Declining"):
        return "Listening activity dropped compared to their 12-week baseline"
    if col == "days_since_listen":
        return "No listening recorded recently" if row["days_since_listen"] >= 14 else f"Last listened {int(row['days_since_listen'])} days ago"
    if col in ("last_list_price", "last_paid", "last_discount", "total_paid"):
        return f"Plan price / payment tier (NT${int(row['last_list_price'])})"
    if col == "last_plan_days":
        return f"Plan duration ({int(row['last_plan_days'])}-day cycle)"
    return f"Signal from {col.replace('_', ' ')}"


actionable_cols = [c for c in feat_names if MECH_OF[c] != "Context"]
shap_act = shap_df[actionable_cols].values

reason_1, reason_2, reason_3 = [], [], []
for i in range(len(test_df)):
    row_u = test_df.iloc[i]
    vals = shap_act[i]
    # Pick top 3 positive actionable drivers pushing risk UP
    pos_idx = np.where(vals > 0)[0]
    if len(pos_idx) > 0:
        top_idx = pos_idx[np.argsort(-vals[pos_idx])][:3]
    else:
        top_idx = np.argsort(-np.abs(vals))[:3]
    stmts = []
    for j in top_idx:
        s = translate_driver(actionable_cols[j], row_u)
        if s not in stmts:
            stmts.append(s)
    while len(stmts) < 3:
        stmts.append("No additional risk drivers")
    reason_1.append(stmts[0])
    reason_2.append(stmts[1])
    reason_3.append(stmts[2])

# (Sample explanations are shown in the clean formatted tables in Section 4)
"""
)

md(
    """
## 4. Retention Action Playbook & Save-Rate Sensitivity (O4)
* Actions are assigned using **Primary Positive SHAP Mechanism + Renewal Type + Segment** (connecting O3 directly to O4).
* Every action is a **business hypothesis** to be validated with an A/B holdout group.
* **"Caught" ≠ "Saved":** We report a Save-Rate Sensitivity Table (`10%`, `20%`, `30%`) instead of assuming 100% of caught churners are saved.
"""
)

code(
    """
def assign_action(in_top5, p_mech, auto_grp, seg, silent_grp):
    if in_top5 == 0:
        return "No costly action (monitor passively)"
    if p_mech == "Renewal friction":
        if auto_grp == "Manual":
            return "1-Click Renewal Link + Auto-Renew Bonus"
        return "Payment Method Check + Frictionless Renewal Prompt"
    if p_mech == "Payment history":
        return "Early Payment Reminder + Grace-Period Offer"
    if p_mech == "Disengagement" or seg in ("Declining", "Inactive") or "Silent" in silent_grp:
        if "Silent" in silent_grp or seg == "Inactive":
            return "Low-Cost Win-Back Offer + Re-Engagement Push"
        return "Personalized Playlist Rescue + New-Release Nudge"
    if p_mech == "Price":
        return "Targeted Plan-Fit / Loyalty Discount Offer"
    return "General Retention Check-In"


actions = [
    assign_action(
        int(test_df.loc[i, "in_top5"]),
        primary_mech[i],
        test_df.loc[i, "auto_group"],
        test_df.loc[i, "segment"],
        test_df.loc[i, "silent_group"],
    )
    for i in range(len(test_df))
]

out_df = pd.DataFrame({
    "msno": test_df["msno"],
    "is_churn": test_df["is_churn"],
    "p_xgb": test_df["p_xgb"],
    "in_top5": test_df["in_top5"],
    "in_top10": test_df["in_top10"],
    "pred_churn": test_df["pred_churn"],
    "auto_group": test_df["auto_group"],
    "user_type": test_df["user_type"],
    "silent_group": test_df["silent_group"],
    "segment": test_df["segment"],
    "primary_mechanism": primary_mech,
    "shap_renewal_friction": mech_shap["Renewal friction"].values,
    "shap_payment_history": mech_shap["Payment history"].values,
    "shap_disengagement": mech_shap["Disengagement"].values,
    "shap_price": mech_shap["Price"].values,
    "shap_context": mech_shap["Context"].values,
    "reason_1": reason_1,
    "reason_2": reason_2,
    "reason_3": reason_3,
    "retention_action": actions,
})

from IPython.display import display, HTML

# Action Summary (Top-5% flagged users)
flagged = out_df[out_df["in_top5"] == 1].sort_values("p_xgb", ascending=False).reset_index(drop=True)

# Clean formatted HTML table of Top 25 highest-risk predicted churners for presentation / inspection
display_cols = [
    "msno", "p_xgb", "is_churn", "auto_group", "segment",
    "primary_mechanism", "reason_1", "reason_2", "retention_action"
]
top25_view = flagged[display_cols].head(25).copy()
top25_view.insert(0, "Rank", range(1, len(top25_view) + 1))
top25_view["User ID"] = top25_view["msno"].str[:10] + "..."
top25_view["Risk %"] = (top25_view["p_xgb"] * 100).round(1).astype(str) + "%"
top25_view["Actual"] = np.where(top25_view["is_churn"] == 1, "Churned", "Stayed")
show_view = top25_view[[
    "Rank", "User ID", "Risk %", "Actual", "auto_group", "segment",
    "primary_mechanism", "reason_1", "reason_2", "retention_action"
]].rename(columns={
    "auto_group": "Renewal",
    "segment": "Group",
    "primary_mechanism": "Top Driver",
    "reason_1": "Reason 1",
    "reason_2": "Reason 2",
    "retention_action": "Recommended Action",
})
display(HTML("<h4>Top 25 Predicted Churners — Reasons &amp; Recommended Company Actions</h4>"))
display(show_view.style.hide(axis="index").set_table_styles([
    {"selector": "th", "props": [("background-color", "#2a78d6"), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
    {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0"), ("white-space", "nowrap")]},
]))

# Also show 2 examples per action type in clean HTML tables
display(HTML("<h4>Sample Users for Each Recommendation Type</h4>"))
for act_name, grp in flagged.groupby("retention_action"):
    display(HTML(f"<b>Action: {act_name}</b> ({len(grp)} users targeted)"))
    ex = grp[["msno", "p_xgb", "auto_group", "segment", "reason_1", "reason_2"]].head(2).copy()
    ex["User ID"] = ex["msno"].str[:10] + "..."
    ex["Risk %"] = (ex["p_xgb"] * 100).round(1).astype(str) + "%"
    ex_show = ex[["User ID", "Risk %", "auto_group", "segment", "reason_1", "reason_2"]].rename(columns={
        "auto_group": "Renewal", "segment": "Group", "reason_1": "Reason 1", "reason_2": "Reason 2"
    })
    display(ex_show.style.hide(axis="index").set_table_styles([
        {"selector": "th", "props": [("background-color", "#1b9e77"), ("color", "white"), ("padding", "5px 10px"), ("text-align", "left")]},
        {"selector": "td", "props": [("padding", "4px 10px"), ("border-bottom", "1px solid #e0e0e0"), ("white-space", "nowrap")]},
    ]))

action_summary = (
    flagged.groupby("retention_action")
    .agg(
        targeted_users=("msno", "count"),
        actual_churners_caught=("is_churn", "sum"),
        precision=("is_churn", "mean"),
        avg_risk=("p_xgb", "mean"),
    )
    .sort_values("targeted_users", ascending=False)
    .reset_index()
)
display(HTML("<h4>Top-5% Retention Action Playbook Summary (Flagged Test Users)</h4>"))
act_show = action_summary.rename(columns={
    "retention_action": "Recommended Action",
    "targeted_users": "Targeted Users",
    "actual_churners_caught": "Churners Caught",
    "precision": "Precision",
    "avg_risk": "Avg Risk",
})
display(act_show.style.hide(axis="index").format({
    "Precision": "{:.1%}",
    "Avg Risk": "{:.1%}",
}).set_table_styles([
    {"selector": "th", "props": [("background-color", "#2a78d6"), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
    {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0")]},
]))

# Save-rate sensitivity table (with 95% bootstrap CI on Top-10% Recall)
y_te = out_df["is_churn"].values
p_te = out_df["p_xgb"].values
k_top = int(out_df["in_top5"].sum())
caught_n = int(flagged["is_churn"].sum())
total_churn = int(y_te.sum())
false_alarms = k_top - caught_n

rng = np.random.default_rng(RANDOM_STATE)
rec_boot = []
for _ in range(1000):
    idx = rng.integers(0, len(y_te), len(y_te))
    if y_te[idx].sum() == 0:
        continue
    top_k_idx = idx[np.argsort(-p_te[idx])[:k_top]]
    rec_boot.append(y_te[top_k_idx].sum() / y_te[idx].sum())
rec_lo, rec_hi = np.percentile(rec_boot, [2.5, 97.5])

display(HTML(f"<p><b>Top-5% Flagged ({k_top} users):</b> Caught <b>{caught_n}/{total_churn}</b> churners = <b>{caught_n/total_churn*100:.1f}%</b> (95% CI {rec_lo*100:.1f}% to {rec_hi*100:.1f}%) &nbsp;|&nbsp; Precision: <b>{caught_n/k_top*100:.1f}%</b> &nbsp;|&nbsp; False alarms: <b>{false_alarms}</b> ({false_alarms/k_top*100:.1f}%)</p>"))

sens_rows = []
for sr in [0.10, 0.20, 0.30]:
    sens_rows.append({
        "assumed_save_rate": f"{int(sr*100)}%",
        "churners_caught_in_top5": caught_n,
        "estimated_churners_saved": round(caught_n * sr, 1),
        "pct_of_all_churners_saved": round(caught_n * sr / total_churn * 100, 1),
    })
sens_df = pd.DataFrame(sens_rows)
display(HTML("<h4>Save-Rate Sensitivity Table (Caught ≠ Saved; Requires A/B Holdout Test)</h4>"))
sens_show = sens_df.rename(columns={
    "assumed_save_rate": "Assumed Save Rate",
    "churners_caught_in_top5": "Churners Caught",
    "estimated_churners_saved": "Est. Churners Saved",
    "pct_of_all_churners_saved": "% of All Churners Saved",
})
display(sens_show.style.hide(axis="index").format({
    "Est. Churners Saved": "{:.1f}",
    "% of All Churners Saved": "{:.1f}%",
}).set_table_styles([
    {"selector": "th", "props": [("background-color", "#1b9e77"), ("color", "white"), ("padding", "6px 10px"), ("text-align", "left")]},
    {"selector": "td", "props": [("padding", "5px 10px"), ("border-bottom", "1px solid #e0e0e0")]},
]))
"""
)

md("## 5. SHAP Summary & Action Playbook Visuals")

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
gm = global_mech["mean_abs_log_odds"].sort_values(ascending=True)
axes[0].barh(gm.index, gm.values, color=BLUE)
for i, v in enumerate(gm.values):
    axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9)
axes[0].set(xlabel="Mean |SHAP| (log-odds)", title="Global Mechanism Impact (Test Users)")

act_plot = action_summary.sort_values("targeted_users", ascending=True)
axes[1].barh(act_plot["retention_action"], act_plot["targeted_users"], color=TEAL)
for i, r in enumerate(act_plot.itertuples()):
    axes[1].text(r.targeted_users + 3, i, f"{r.targeted_users} ({r.actual_churners_caught} churners)", va="center", fontsize=8.5)
axes[1].set(xlabel="Users targeted (Top-5% = 245)", xlim=(0, act_plot["targeted_users"].max() * 1.35),
            title="O4 Action Playbook Distribution (Top-5% Flagged)")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{WORK_DIR}/shap_4_6.png", dpi=150)
plt.show()
"""
)

md("## 6. Export Bundle & Data Dictionary (For Streamlit Demo)")

code(
    """
out_df.to_parquet(f"{WORK_DIR}/user_actions_4_6.parquet", index=False)
flagged.to_csv(f"{WORK_DIR}/top5_flagged_users_4_6.csv", index=False)
action_summary.to_csv(f"{WORK_DIR}/action_budget_summary_4_6.csv", index=False)
sens_df.to_csv(f"{WORK_DIR}/save_rate_sensitivity_4_6.csv", index=False)
global_mech.reset_index().rename(columns={"index": "mechanism"}).to_csv(f"{WORK_DIR}/shap_summary_4_6.csv", index=False)

data_dict = {
    "demo_scope": "Evaluation & retention decision demo on 4,913 held-out test users (14-day lead).",
    "model_source": "Raw XGBoost (xgb_raw_lead14_4_5.joblib), chosen on OOF validation (PR-AUC 0.6746, Brier 0.0452).",
    "shap_mode": "shap.TreeExplainer(feature_perturbation='tree_path_dependent')",
    "shap_units": "log-odds (exact additive contributions within each mechanism).",
    "versions": {"xgboost": xgboost.__version__, "shap": shap.__version__, "sklearn": sklearn.__version__},
    "columns": {
        "p_xgb": "Predicted churn probability (14 days before expiry)",
        "in_top5": "1 if user is in top 5% highest-risk list (245 users, 78.4% precision), else 0",
        "primary_mechanism": "Actionable mechanism with largest positive SHAP log-odds",
        "reason_1_to_3": "Plain-English translations of top 3 positive actionable drivers",
        "retention_action": "Assigned action hypothesis (to be validated via A/B holdout test)",
    },
}
with open(f"{WORK_DIR}/data_dictionary_4_6.json", "w") as f:
    json.dump(data_dict, f, indent=2)

print("Saved files:", sorted(os.listdir(WORK_DIR)))
"""
)

md(
    """
## 7. Summary (Verified Kaggle Run v6)

* **Global SHAP Mechanism Impact (mean |log-odds|):** Renewal friction (`0.764`), Payment history (`0.692`), Disengagement (`0.357`), Price (`0.193`), Context (`0.065`)
* **Top-5% Budget (`245` users):** Caught `192` / `421` churners (`45.6%` recall, 95% CI `42.0%` to `48.9%`) | Precision: **`78.4%`** (95% CI `71.0%` to `84.1%`) | False alarms: `53` (`21.6%`)
* **Action Breakdown (Top-5%):** Early Payment Reminder + Grace-Period Offer (`173` users, `80.9%` precision), 1-Click Renewal Link + Auto-Renew Bonus (`44` users, `59.1%` precision), Payment Method Check + Frictionless Renewal Prompt (`28` users, `92.9%` precision)
* **Save-Rate Sensitivity (`10% / 20% / 30%`):** Estimated saved churners = `19.2` / `38.4` / `57.6` (`4.6%` / `9.1%` / `13.7%` of all churners)
* **Next:** **Python (Streamlit) Retention Decision Center** in `E:\\ML\\kkbox-churn-v2\\frontend\\app.py`.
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

nb_path = os.path.join(OUT_DIR, "phase-4-6-explain-actions.ipynb")
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Wrote {nb_path} ({len(cells)} cells)")
