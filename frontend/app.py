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


users, lead_df, sub_df, mod_df, shap_df = load_data()

# Header
st.title("🎵 KKBox Smart Churn Detection & Retention Decision Center")
st.caption(
    "CS 245 Machine Learning — NUST SEECS (Syeda Frozish, Hafsa Bibi, Arooj Ghaffar) | "
    "Decision Demo on 4,913 Held-Out Test Users (14-Day Lead, Raw XGBoost)"
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Retention Budget & Actions (O4)",
    "2. Customer Risk & Reason Card (O2–O4)",
    "3. Early Warning & Who Is Missed (O1)",
    "4. Model Leaderboard & Proof",
])

# ---------------------------------------------------------
# TAB 1: RETENTION BUDGET & ACTIONS
# ---------------------------------------------------------
with tab1:
    st.subheader("Retention Budget Simulator")
    c_ctrl1, c_ctrl2 = st.columns([1.2, 1.8])
    with c_ctrl1:
        priority_mode = st.radio(
            "Business Priority Mode",
            ["Catch Most Churners (Risk-First)", "Protect Most Revenue (Risk × Price)"],
            help="Risk-First maximizes churners caught; Revenue-First prioritizes higher-paying users.",
        )
    with c_ctrl2:
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            budget_pct = st.slider("Outreach Budget (% of Expiring Users)", 5, 30, 10, step=5)
        with col_s2:
            save_rate_pct = st.slider("Assumed Offer Save Rate (%)", 10, 30, 20, step=5)

    n_target = max(1, int(len(users) * budget_pct / 100))
    sort_col = "p_xgb" if "Risk-First" in priority_mode else "expected_rev_at_risk"
    targeted = users.sort_values(sort_col, ascending=False).head(n_target).copy()

    total_churners = int(users["is_churn"].sum())
    caught = int(targeted["is_churn"].sum())
    catch_pct = caught / total_churners * 100
    precision_pct = caught / n_target * 100
    est_saved = caught * (save_rate_pct / 100)
    est_rev_saved = float(targeted.loc[targeted["is_churn"] == 1, "last_list_price"].sum()) * (save_rate_pct / 100)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Users Contacted", f"{n_target:,} ({budget_pct}%)")
    k2.metric("Churners Caught", f"{caught} / {total_churners}", f"{catch_pct:.1f}% of all churners")
    k3.metric("Precision", f"{precision_pct:.1f}%", f"{n_target - caught} false alarms")
    k4.metric(f"Est. Saved (@ {save_rate_pct}% save rate)", f"{est_saved:.1f} users", f"NT${est_rev_saved:,.0f} revenue")

    st.info(
        "**Note (Caught ≠ Saved):** Flagging a churner does not guarantee saving them. "
        "Actual retention uplift requires a randomized A/B holdout test."
    )

    st.markdown("#### Recommended Company Action Breakdown")
    act_tbl = (
        targeted.groupby("retention_action")
        .agg(
            Targeted_Users=("msno", "count"),
            Churners_Caught=("is_churn", "sum"),
            Precision=("is_churn", "mean"),
            Avg_Risk=("p_xgb", "mean"),
            Revenue_at_Risk=("expected_rev_at_risk", "sum"),
        )
        .sort_values("Targeted_Users", ascending=False)
        .reset_index()
    )
    col_ch, col_tb = st.columns([1.1, 1.4])
    with col_ch:
        st.bar_chart(act_tbl.set_index("retention_action")[["Targeted_Users", "Churners_Caught"]])
    with col_tb:
        disp_act = act_tbl.copy()
        disp_act["Precision"] = (disp_act["Precision"] * 100).round(1).astype(str) + "%"
        disp_act["Avg_Risk"] = (disp_act["Avg_Risk"] * 100).round(1).astype(str) + "%"
        disp_act["Revenue_at_Risk"] = disp_act["Revenue_at_Risk"].map(lambda v: f"NT${v:,.0f}")
        st.dataframe(disp_act, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 2: CUSTOMER RISK & REASON CARD
# ---------------------------------------------------------
with tab2:
    st.subheader("Individual Customer Risk & Retention Playbook")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        tier_filter = st.selectbox("Risk Tier", ["Top-10% Flagged (491 users)", "All Test Users (4,913)"])
    with f2:
        auto_filter = st.selectbox("Renewal Type", ["All", "Manual", "Auto-renew"])
    with f3:
        seg_filter = st.selectbox("Behavioral Group", ["All", "Declining", "Power listeners", "Casual listeners", "Inactive"])
    with f4:
        silent_filter = st.selectbox("Listening Status", ["All", "Silent (0 recent listen)", "Active (listened)"])

    df_f = users.copy()
    if "Top-10%" in tier_filter:
        df_f = df_f[df_f["in_top10"] == 1]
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
            risk_label = "HIGH RISK" if u["in_top10"] == 1 else "LOWER RISK"
            st.markdown(f"### Customer Decision Card (`{risk_label}`)")
            st.metric("14-Day Churn Probability", f"{u['p_xgb']*100:.1f}%", f"Expected Rev at Risk: NT${u['expected_rev_at_risk']:.0f}")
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
