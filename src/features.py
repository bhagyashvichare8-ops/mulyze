import pandas as pd

def load(path="data/HI-Small_Trans.csv"):
    ids = ["From Bank", "Account", "To Bank", "Account.1"]
    df = pd.read_csv(path,
                     dtype={c: str for c in ids},
                     parse_dates=["Timestamp"])
    df["src"] = df["From Bank"] + "_" + df["Account"]
    df["dst"] = df["To Bank"] + "_" + df["Account.1"]
    return df[df.src != df.dst]

def build(df):
    out = df.groupby("src").agg(out_count=("dst", "size"),
                                receivers=("dst", "nunique"),
                                first_out=("Timestamp", "min"))
    inn = df.groupby("dst").agg(in_count=("src", "size"),
                                senders=("src", "nunique"),
                                first_in=("Timestamp", "min"))
    f = out.join(inn, how="inner")  # sent AND received
    usd_out = df[df["Payment Currency"] == "US Dollar"]
    usd_in = df[df["Receiving Currency"] == "US Dollar"]
    f["usd_out"] = usd_out.groupby("src")["Amount Paid"].sum()
    f["usd_in"] = usd_in.groupby("dst")["Amount Received"].sum()
    f[["usd_out", "usd_in"]] = f[["usd_out", "usd_in"]].fillna(0)
    f["out_in_ratio"] = f.usd_out / f.usd_in.where(f.usd_in > 0)
    gap = f.first_out - f.first_in
    f["hours_to_first_send"] = gap.dt.total_seconds() / 3600
    bad = df[df["Is Laundering"] == 1]
    mules = set(bad.src) & set(bad.dst)
    f["is_mule"] = f.index.isin(mules).astype(int)
    fmt = df["Payment Format"]
    fmt_out = pd.crosstab(df.src, fmt, normalize="index")
    fmt_in = pd.crosstab(df.dst, fmt, normalize="index")
    f = f.join(fmt_out.add_prefix("out_"))
    f = f.join(fmt_in.add_prefix("in_"))
    pairs = df[["src", "dst"]].drop_duplicates()
    spread = pairs.assign(v=pairs.src.map(out.receivers))
    f["sender_spread"] = spread.groupby("dst").v.mean()
    crowd = pairs.assign(v=pairs.dst.map(inn.senders))
    f["receiver_crowd"] = crowd.groupby("src").v.mean()
    flipped = pairs.rename(columns={"src": "dst", "dst": "src"})
    f["two_way"] = pairs.merge(flipped).groupby("src").size()
    f["two_way"] = f["two_way"].fillna(0)
    return f.drop(columns=["first_out", "first_in"])