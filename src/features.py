import pandas as pd

ids = ["From Bank", "Account", "To Bank", "Account.1"]
df = pd.read_csv("data/HI-Small_Trans.csv",
                 dtype={c: str for c in ids},
                 parse_dates=["Timestamp"])
df["src"] = df["From Bank"] + "_" + df["Account"]
df["dst"] = df["To Bank"] + "_" + df["Account.1"]
df = df[df.src != df.dst]  # drop self-transfers

out = df.groupby("src").agg(out_count=("dst", "size"),
                            receivers=("dst", "nunique"),
                            first_out=("Timestamp", "min"))
inn = df.groupby("dst").agg(in_count=("src", "size"),
                            senders=("src", "nunique"),
                            first_in=("Timestamp", "min"))
f = out.join(inn, how="outer")

usd_out = df[df["Payment Currency"] == "US Dollar"]
usd_in = df[df["Receiving Currency"] == "US Dollar"]
f["usd_out"] = usd_out.groupby("src")["Amount Paid"].sum()
f["usd_in"] = usd_in.groupby("dst")["Amount Received"].sum()

cols = ["out_count", "receivers", "in_count",
        "senders", "usd_out", "usd_in"]
f[cols] = f[cols].fillna(0)
f["out_in_ratio"] = f.usd_out / f.usd_in.where(f.usd_in > 0)
gap = f.first_out - f.first_in
f["hours_to_first_send"] = gap.dt.total_seconds() / 3600
f = f.drop(columns=["first_out", "first_in"])

bad = df[df["Is Laundering"] == 1]
mules = set(bad.src) & set(bad.dst)
f["is_mule"] = f.index.isin(mules).astype(int)

f.to_csv("data/features.csv", index_label="account")
print(f.shape, "mules:", f.is_mule.sum())