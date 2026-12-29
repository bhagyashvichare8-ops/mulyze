from sklearn.base import clone
from sklearn.metrics import average_precision_score
from features import load, build
from train import df, train, test, model, X

def report(name, data, m, cols):
    x = data.reindex(columns=cols, fill_value=0)
    s = m.predict_proba(x)[:, 1]
    top = data.assign(s=s).nlargest(100, "s")
    print(name, "| PR-AUC:",
          round(average_precision_score(data.is_mule, s), 4),
          "| random:", round(data.is_mule.mean(), 4),
          "| top 100:", top.is_mule.sum())

formats = set(df["Payment Format"])
keep = [c for c in X.columns
        if c.split("_", 1)[-1] not in formats]
plain = clone(model).fit(train[keep], train.is_mule)
report("No payment type", test, plain, keep)

li = load("data/LI-Small_Trans.csv")
t = li.Timestamp
li_test = build(li[(t >= "2022-09-06") & (t < "2022-09-11")])
report("LI-Small (unseen)", li_test, model, X.columns)