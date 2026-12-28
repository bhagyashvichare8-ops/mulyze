import pandas as pd
import streamlit as st

st.title("Mulyze")
st.caption("Mule account alerts on IBM synthetic AML data")

alerts = pd.read_csv("alerts.csv")
n = st.slider("Accounts your team can check", 10, 100, 50)
top = alerts.head(n)

a, b = st.columns(2)
a.metric("Alerts to review", n)
b.metric("True mules (test data)", int(top.actual_mule.sum()))

st.dataframe(top[["account", "score"]], hide_index=True)

acc = st.selectbox("Open an account", top.account)
row = top[top.account == acc].iloc[0]
st.subheader(f"Risk score: {row.score:.2f}")
for reason in str(row.reasons).split(" | "):
    st.write("•", reason)

st.subheader("Money trail")
trail = pd.read_csv("trail.csv")
lines = ["digraph {", "rankdir=LR", f'"{acc}" [style=filled]']
for r in trail[trail.account == acc].itertuples():
    a, b = (r.other, acc) if r.direction == "in" else (acc, r.other)
    lines.append(f'"{a}" -> "{b}" [label="{r.payments}"]')
st.graphviz_chart("\n".join(lines + ["}"]))