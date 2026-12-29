from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from features import load, build

df = load()
t = df.Timestamp
train = build(df[t < "2022-09-06"])
test = build(df[(t >= "2022-09-06") & (t < "2022-09-11")])

X = train.drop(columns="is_mule")
model = HistGradientBoostingClassifier(
    learning_rate=0.05, max_iter=200,
    min_samples_leaf=100, random_state=42)
model.fit(X, train.is_mule)

y = test.is_mule
ml = model.predict_proba(test[X.columns])[:, 1]
print("mules in train:", train.is_mule.sum(), "test:", y.sum())
print("random PR-AUC:", round(y.mean(), 4))
for name, score in [("senders rule", test.senders), ("model", ml)]:
    top = test.assign(s=score).nlargest(100, "s")
    print(name, "PR-AUC:", round(average_precision_score(y, score), 4),
          "| mules in top 100:", top.is_mule.sum())
    known = set(train[train.is_mule == 1].index)
top = test.assign(s=ml).nlargest(100, "s")
new = top[~top.index.isin(known)]
print("top 100 new mules:", new.is_mule.sum(), "of", len(new))
rule = test.senders * test.in_ACH
top = test.assign(s=rule).nlargest(100, "s")
print("ACH rule PR-AUC:",
      round(average_precision_score(y, rule), 4),
      "| mules in top 100:", top.is_mule.sum())
import pandas as pd
scores = pd.DataFrame({"Model": ml,
                       "Senders rule": test.senders,
                       "ACH rule": test.senders * test.in_ACH},
                      index=test.index)
perf = {n: {m: int(y.loc[scores[m].nlargest(n).index].sum())
            for m in scores}
        for n in [10, 25, 50, 100, 200, 500]}
pd.DataFrame(perf).T.to_csv("perf.csv", index_label="budget")
auc = {m: average_precision_score(y, scores[m]) for m in scores}
pd.Series(auc, name="PR-AUC").to_csv("auc.csv", index_label="method")