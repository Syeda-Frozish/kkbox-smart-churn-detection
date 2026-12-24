"""KKBox Smart Churn Detection & Retention Decision Center (Streamlit Demo)."""
import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="KKBox Retention Decision Center",
    page_icon="🎵",
    layout="wide",
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@st.cache_data
def load_data():
    users = pd.read_parquet(os.path.join(ROOT, "phase-4-6", "outputs", "user_actions_4_6.parquet"))
    lead = pd.read_csv(os.path.join(ROOT, "phase-4-5", "outputs", "lead_curve_4_5.csv"))
    subgroups = pd.read_csv(os.path.join(ROOT, "phase-4-5", "outputs", "subgroups_4_5.csv"))
    models = pd.read_csv(os.path.join(ROOT, "phase-4-4d", "outputs", "model_comparison_4_4d.csv"))
    shap_sum = pd.read_csv(os.path.join(ROOT, "phase-4-6", "outputs", "shap_summary_4_6.csv"))
    return users, lead, subgroups, models, shap_sum


def assign_action_row(row):
    p_mech = row["primary_mechanism"]
    auto_grp = row["auto_group"]
    seg = row["segment"]
    silent_grp = row["silent_group"]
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


users, lead_df, sub_df, mod_df, shap_df = load_data()

# Header
st.title("🎵 KKBox Smart Churn Detection & Retention Decision Center")
st.caption(
    "CS 245 Machine Learning — NUST SEECS (Syeda Frozish, Hafsa Bibi, Arooj Ghaffar) | "
    "Decision Demo on 4,913 Held-Out Test Users (14-Day Lead, Raw XGBoost)"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Churn Predictions & Actions (O3–O4)",
    "2. Customer Risk & Reason Card (O2–O4)",
    "3. Early Warning & Who Is Missed (O1)",
    "4. Model Leaderboard & Proof",
])

# ---------------------------------------------------------
# TAB 1: CHURN PREDICTIONS & ACTIONS OVERVIEW
# ---------------------------------------------------------
with tab1:
    st.subheader("14-Day Flagged Churners & Recommended Actions")
    c_ctrl1, c_ctrl2 = st.columns([1.2, 1.8])
    with c_ctrl1:
        tier_mode = st.radio(
            "Company Action Tier",
            ["Top 5% — Focused High-Precision (245 users)", "Top 10% — Wider Coverage Benchmark (491 users)"],
            index=0,
        )
    with c_ctrl2:
        save_rate_pct = st.slider("Assumed Offer Save Rate (%)", 10, 30, 20, step=5)

    is_top5 = "Top 5%" in tier_mode
    tier_col = "in_top5" if is_top5 else "in_top10"
    tier_label = "Top 5%" if is_top5 else "Top 10%"
    flagged = users[users[tier_col] == 1].sort_values("p_xgb", ascending=False).copy()
    if not is_top5:
        flagged["retention_action"] = flagged.apply(assign_action_row, axis=1)

    total_users = len(users)
    total_churners = int(users["is_churn"].sum())
    n_flagged = len(flagged)
    caught = int(flagged["is_churn"].sum())
    precision_pct = caught / max(1, n_flagged) * 100
    recall_pct = caught / max(1, total_churners) * 100
    est_saved = caught * (save_rate_pct / 100)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Flagged Users ({tier_label})", f"{n_flagged:,} / {total_users:,}")
    k2.metric("True Churners Caught", f"{caught} / {total_churners}", f"{recall_pct:.1f}% of all churners")
    k3.metric("Precision", f"{precision_pct:.1f}%", f"{n_flagged - caught} false alarms")
    k4.metric(f"Est. Saved (@ {save_rate_pct}% save rate)", f"{est_saved:.1f} users", f"{est_saved / max(1, total_churners) * 100:.1f}% of all churners")

    st.info(
        "**Note (Caught ≠ Saved):** Flagging a churner does not guarantee saving them. "
        "Actual retention uplift requires a randomized A/B holdout test."
    )

    st.markdown("#### Recommended Company Action Breakdown")
    act_tbl = (
        flagged.groupby("retention_action")
        .agg(
            Flagged_Users=("msno", "count"),
            True_Churners=("is_churn", "sum"),
            Precision=("is_churn", "mean"),
            Avg_Risk=("p_xgb", "mean"),
        )
        .sort_values("Flagged_Users", ascending=False)
        .reset_index()
    )
    col_ch, col_tb = st.columns([1.1, 1.4])
    with col_ch:
        st.bar_chart(act_tbl.set_index("retention_action")[["Flagged_Users", "True_Churners"]])
    with col_tb:
        disp_act = act_tbl.copy()
        disp_act["Precision"] = (disp_act["Precision"] * 100).round(1).astype(str) + "%"
        disp_act["Avg_Risk"] = (disp_act["Avg_Risk"] * 100).round(1).astype(str) + "%"
        st.dataframe(disp_act, use_container_width=True, hide_index=True)

    st.markdown(f"#### Full Flagged Churners List — IDs, Reasons & Recommendations ({n_flagged:,} Users)")
    list_view = flagged[[
        "msno", "p_xgb", "is_churn", "auto_group", "segment",
        "primary_mechanism", "reason_1", "reason_2", "reason_3", "retention_action"
    ]].copy()
    list_view["p_xgb"] = (list_view["p_xgb"] * 100).round(1).astype(str) + "%"
    list_view["is_churn"] = np.where(list_view["is_churn"] == 1, "Churned", "Stayed")
    list_view.columns = [
        "User ID", "Risk %", "Actual", "Renewal", "Group",
        "Top Driver", "Reason 1", "Reason 2", "Reason 3", "Recommended Action"
    ]
    st.dataframe(list_view, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Full Flagged Users CSV",
        data=flagged.to_csv(index=False).encode("utf-8"),
        file_name="top5_flagged_users_4_6.csv" if is_top5 else "top10_flagged_users_4_6.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------
# TAB 2: CUSTOMER RISK & REASON CARD
# ---------------------------------------------------------
with tab2:
    st.subheader("Individual Customer Risk & Retention Playbook")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        tier_filter = st.selectbox("Risk Tier", ["Top-5% Flagged (245 users)", "Top-10% Flagged (491 users)", "All Test Users (4,913)"])
    with f2:
        auto_filter = st.selectbox("Renewal Type", ["All", "Manual", "Auto-renew"])
    with f3:
        seg_filter = st.selectbox("Behavioral Group", ["All", "Declining", "Power listeners", "Casual listeners", "Inactive"])
    with f4:
        silent_filter = st.selectbox("Listening Status", ["All", "Silent (0 recent listen)", "Active (listened)"])

    df_f = users.copy()
    if "Top-5%" in tier_filter:
        df_f = df_f[df_f["in_top5"] == 1]
    elif "Top-10%" in tier_filter:
        df_f = df_f[df_f["in_top10"] == 1]
        df_f["retention_action"] = df_f.apply(assign_action_row, axis=1)
    if auto_filter != "All":
        df_f = df_f[df_f["auto_group"] == auto_filter]
    if seg_filter != "All":
        df_f = df_f[df_f["segment"] == seg_filter]
    if silent_filter != "All":
        df_f = df_f[df_f["silent_group"] == silent_filter]

    df_f = df_f.sort_values("p_xgb", ascending=False).reset_index(drop=True)
    st.write(f"Showing **{len(df_f):,}** matching users.")

    if len(df_f) > 0:
        options = [
            f"#{i+1} | {r.msno[:12]}... | Risk {r.p_xgb*100:.1f}% | {r.auto_group} • {r.segment}"
            for i, r in df_f.head(100).iterrows()
        ]
        sel_idx = st.selectbox("Select a Customer to Inspect (Top 100 shown)", range(len(options)), format_func=lambda i: options[i])
        u = df_f.iloc[sel_idx]

        card_l, card_r = st.columns([1, 1.3])
        with card_l:
            risk_label = "HIGH RISK" if u["in_top5"] == 1 else "LOWER RISK"
            st.markdown(f"### Customer Decision Card (`{risk_label}`)")
            st.metric("14-Day Churn Probability", f"{u['p_xgb']*100:.1f}%")
            st.write(f"**User ID:** `{u['msno'][:16]}...`")
            st.write(f"**Profile:** {u['auto_group']} • {u['segment']} • {u['user_type']}")
            st.write(f"**Listening:** {u['silent_group']}")
            st.write(f"**Actual Outcome (Test):** {'Churned' if u['is_churn'] == 1 else 'Stayed'}")
        with card_r:
            st.markdown("### Why Flagged? (Plain-English SHAP Drivers)")
            st.write(f"**Primary Mechanism:** `{u['primary_mechanism']}`")
            st.markdown(
                f"1. **{u['reason_1']}**\n"
                f"2. **{u['reason_2']}**\n"
                f"3. **{u['reason_3']}**"
            )
            st.markdown("### Recommended Company Action")
            st.success(f"**{u['retention_action']}**")

        st.markdown("#### Top Filtered Users Table")
        tbl_u = df_f[["msno", "p_xgb", "auto_group", "segment", "primary_mechanism", "reason_1", "retention_action"]].head(25).copy()
        tbl_u["msno"] = tbl_u["msno"].str[:12] + "..."
        tbl_u["p_xgb"] = (tbl_u["p_xgb"] * 100).round(1).astype(str) + "%"
        tbl_u.columns = ["User ID", "Risk %", "Renewal", "Group", "Primary Driver", "Top Reason", "Recommended Action"]
        st.dataframe(tbl_u, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: EARLY WARNING & SUBGROUPS
# ---------------------------------------------------------
with tab3:
    st.subheader("O1: When Should KKBox Intervene? (Common Eligible Cohort, n=23,912)")
    comm = lead_df[lead_df["user_set"] == "Common"].sort_values("lead", ascending=False).copy()
    comm["Lead"] = comm["lead"].astype(str) + " days"
    c_l1, c_l2 = st.columns(2)
    with c_l1:
        st.markdown("**Test PR-AUC by Lead Time**")
        st.line_chart(comm.set_index("Lead")["pr_auc"])
    with c_l2:
        st.markdown("**Recall @ Top-10% Budget by Lead Time**")
        st.line_chart((comm.set_index("Lead")["recall_top10"] * 100).rename("Recall@Top10% (%)"))

    st.success("**Takeaway:** 14 days before expiry is the sweet spot (PR-AUC jumps from `0.5149` at 30d to `0.6207` at 14d; gains after 14d are small).")

    st.subheader("Who Does the Top-10% Budget Catch vs. Miss?")
    sub_plot = sub_df[sub_df["dimension"].isin(["auto_group", "user_type", "silent_group"])].copy()
    sub_plot["Base Churn Rate (%)"] = (sub_plot["churn_rate"] * 100).round(1)
    sub_plot["Caught in Top-10% (%)"] = (sub_plot["top10_catch_rate"] * 100).round(1)
    st.bar_chart(sub_plot.set_index("subgroup")[["Base Churn Rate (%)", "Caught in Top-10% (%)"]])
    st.caption("Notice: Top-10% catches 80.7% of Manual and 83.3% of New churners, but only 38.3% of Auto-renew and 50.0% of Silent churners.")

# ---------------------------------------------------------
# TAB 4: MODEL LEADERBOARD & PROOF
# ---------------------------------------------------------
with tab4:
    st.subheader("5-Model Comparison (14-Day Main Lead)")
    m_show = mod_df[["model", "cv_pr_auc_raw", "oof_pr_auc", "pr_auc", "roc_auc", "f1", "recall_top10", "brier"]].copy()
    m_show.columns = ["Model", "CV PR-AUC (raw)", "OOF PR-AUC", "Test PR-AUC", "Test ROC-AUC", "Test F1", "Recall@Top10%", "Brier Score"]
    st.dataframe(m_show.round(4), use_container_width=True, hide_index=True)

    st.subheader("Global SHAP Mechanism Impact (Log-Odds)")
    st.bar_chart(shap_df.set_index("mechanism")["mean_abs_log_odds"])
