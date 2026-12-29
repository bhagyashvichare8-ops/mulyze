import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mulyze", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600;700&display=swap');
h1, h2, h3, p, label {font-family: 'IBM Plex Sans', sans-serif;}
h1 {font-size: 3rem; letter-spacing: -0.02em;}
[data-testid="stMetric"] {border-left: 3px solid #F2B134; padding-left: 14px;}
.reason {background: #17263D; border-left: 3px solid #E5484D;
         padding: 10px 14px; margin-bottom: 8px; border-radius: 4px;}
</style>""", unsafe_allow_html=True)

alerts = pd.read_csv("alerts.csv")
trail = pd.read_csv("trail.csv")

st.title("Mulyze")
st.write("Find likely mule accounts, see why they were flagged "
         "and follow the money. Built on IBM synthetic AML data.")

investigate, performance = st.tabs(["Investigate alerts", "Model performance"])

with investigate:
    n = st.slider("Accounts your team can check", 10, 100, 50)
    top = alerts.head(n).reset_index(drop=True)
    hits = int(top.actual_mule.sum())

    a, b, c = st.columns(3)
    a.metric("Alerts to review", n)
    b.metric("True mules in test data", hits)
    c.metric("Hit rate", f"{hits / n:.0%}")

    queue, case = st.columns([2, 3], gap="large")
    with queue:
        st.subheader("Alert queue")
        st.caption("Tick a row to open the account.")
        picked = st.dataframe(
            top[["account", "score"]], hide_index=True, height=520,
            on_select="rerun", selection_mode="single-row",
            column_config={
                "account": "Account",
                "score": st.column_config.ProgressColumn(
                    "Risk score", min_value=0, max_value=1, format="%.2f")})

    rows = picked.selection.rows
    row = top.iloc[rows[0] if rows and rows[0] < n else 0]
    acc = row.account

    with case:
        st.subheader(f"Account {acc}")
        st.metric("Risk score", f"{row.score:.2f}")
        st.write("Why it was flagged")
        for reason in str(row.reasons).split(" | "):
            st.markdown(f'<div class="reason">{reason}</div>',
                        unsafe_allow_html=True)

    st.subheader("Money trail")
    st.caption("Blue accounts paid this one, amber accounts were paid by it. "
               "Numbers are payments. Up to five on each side.")
    lines = ['digraph {', 'rankdir=LR', 'bgcolor="transparent"',
             'node [shape=box style="rounded,filled" fontcolor="#0F1B2D" penwidth=0]',
             'edge [color="#8CA0BF" fontcolor="#E8EEF7"]',
             f'"{acc}" [fillcolor="#E5484D" fontcolor="white"]']
    for r in trail[trail.account == acc].itertuples():
        incoming = r.direction == "in"
        # separate node ids, so a two-way partner shows on both sides
        node = f"{r.direction}:{r.other}"
        colour = "#5AA9E6" if incoming else "#F2B134"
        lines.append(f'"{node}" [label="{r.other}" fillcolor="{colour}"]')
        a_, b_ = (node, acc) if incoming else (acc, node)
        lines.append(f'"{a_}" -> "{b_}" [label="{r.payments}"]')
    st.graphviz_chart("\n".join(lines + ["}"]), width="stretch")

with performance:
    perf = pd.read_csv("perf.csv")
    st.subheader("True mules found for each alert budget")
    st.line_chart(perf, x="budget", y=["Model", "Senders rule", "ACH rule"],
                  color=["#F2B134", "#5AA9E6", "#8CA0BF"],
                  x_label="Accounts checked", y_label="True mules")
    left, right = st.columns([3, 2])
    left.dataframe(perf, hide_index=True)
    right.dataframe(pd.read_csv("auc.csv"), hide_index=True)
    st.info("Synthetic data: ACH makes up most laundering payments, "
            "so scores may not carry over to real banks.")