import pandas as pd
from features import load

df = load()
df = df[(df.Timestamp >= "2022-09-06") & (df.Timestamp < "2022-09-11")]
ids = pd.read_csv("alerts.csv").account

money_in = df[df.dst.isin(ids)].rename(
    columns={"dst": "account", "src": "other"}).assign(direction="in")
money_out = df[df.src.isin(ids)].rename(
    columns={"src": "account", "dst": "other"}).assign(direction="out")

t = pd.concat([money_in, money_out])
g = t.groupby(["account", "direction", "other"]).size()
g = g.rename("payments").reset_index()
g = g.sort_values("payments", ascending=False)
g.groupby(["account", "direction"]).head(5).to_csv("trail.csv", index=False)