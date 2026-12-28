import pandas as pd
from train import model, X, test, ml

names = {"out_count": "Payments sent",
         "in_count": "Payments received",
         "senders": "Different senders",
         "receivers": "Different receivers",
         "usd_out": "USD sent",
         "usd_in": "USD received",
         "out_in_ratio": "USD sent / received",
         "hours_to_first_send": "Hours to first send",
         "sender_spread": "Avg accounts its senders pay",
         "receiver_crowd": "Avg senders of its receivers",
         "two_way": "Two-way partners"}

def describe(col, v):
    if pd.isna(v):
        return f"{names.get(col, col)}: no data"
    if col in names:
        return f"{names[col]}: {v:,.1f}"
    side, fmt = col.split("_", 1)
    word = "sent" if side == "out" else "received"
    return f"{v:.0%} of payments {word} by {fmt}"

typical = X.median()
rows = test[X.columns].astype(float)
scored = test.assign(score=ml).nlargest(100, "score")
cards = []
for acc, info in scored.iterrows():
    row = rows.loc[acc]
    swapped = pd.DataFrame([row] * len(row), columns=X.columns)
    for i, col in enumerate(X.columns):
        swapped.iloc[i, i] = typical[col]
    drop = info.score - model.predict_proba(swapped)[:, 1]
    top = pd.Series(drop, index=X.columns).nlargest(3)
    why = [describe(c, row[c]) for c in top[top > 0].index]
    cards.append({"account": acc, "score": info.score,
                  "reasons": " | ".join(why),
                  "actual_mule": info.is_mule})

pd.DataFrame(cards).to_csv("alerts.csv", index=False)
for c in cards[:3]:
    print(c["account"], round(c["score"], 2), "->", c["reasons"])