"""Streaming search intent matching, then event-time and delayed label features."""
from zipfile import ZipFile
import numpy as np
import pandas as pd
from cpu_lab import ad_file

BASE = ["price", "sales", "collected", "pv", "page", "hour", "shop_reviews",
        "shop_positive", "shop_star", "service", "delivery", "description", "property_count"]
MATCH = ["q_categories", "q_properties", "category_hit", "first_hit", "match_reciprocal_rank",
         "property_overlap", "query_coverage", "property_jaccard"]
RAW = ["instance", "context", "ts", "user", "item", "brand", "shop", "category", "query",
       "price", "sales", "collected", "pv", "page", "shop_reviews", "shop_positive",
       "shop_star", "service", "delivery", "description", "trade", "property_count"]


def intent(text):
    pairs = [s.split(":") for s in text.split(";") if ":" in s]
    props = {p for _, values in pairs for p in values.split(",") if p != "-1"}
    return [c for c, _ in pairs if c != "-1"], props


def match(categories, properties, query):
    cats, props = query
    first = next((i for i, cat in enumerate(cats, 1) if cat in categories), 0)
    count = len(props & properties)
    return (len(cats), len(props), int(first > 0), int(first == 1),
            1 / first if first else 0., count, count / max(1, len(props)),
            count / max(1, len(properties) + len(props) - count))


def parse():
    cols = RAW + MATCH
    arr = np.empty(478138, dtype=[(c, 'f8' if c in
                   ['shop_positive','service','delivery','description'] + MATCH else 'i8') for c in cols])
    queries, catalogue = {}, {}
    with ZipFile(ad_file()) as z, z.open("round1_ijcai_18_train_20180301.txt") as f:
        next(f)
        for i, row in enumerate(f):
            v = row.decode().split()
            q = v[18]
            if q not in queries:
                queries[q] = len(queries), intent(q)
            qid, query = queries[q]
            # Cache only identical strings, never take later metadata for earlier events.
            key = v[2], v[3]
            if key not in catalogue:
                catalogue[key] = v[2].split(";"), set(v[3].split(";")) - {"-1"}
            cats, props = catalogue[key]
            arr[i] = (v[0],v[15],v[16],v[10],v[1],v[4],v[19],cats[-1],qid,
                      *v[6:10],v[17],*v[20:27],len(props),
                      *match(cats[1:],props,query))
    assert i + 1 == len(arr)
    df = pd.DataFrame(arr)
    distinct = df.drop_duplicates()
    if distinct.context.duplicated().any():
        raise ValueError("Unexpected duplicate context. Check the data release.")
    return distinct.sort_values(["ts","context"]).reset_index(drop=True)


def strict_counts(df, keys):
    """History for simultaneous clicks is identical, independent of row order."""
    return df.groupby(keys, sort=False).ts.rank(method="min").astype("int32")-1


def delayed(df, key, lag=2, prior=.02, strength=50):
    """Day d reads aggregate outcomes through day d-lag, including inactive days."""
    agg = df.groupby([key,"day"],sort=True).trade.agg(["sum","size"]).reset_index()
    agg[["sum","size"]] = agg.groupby(key)[["sum","size"]].cumsum()
    agg["day"] += lag
    left = df[[key,"day"]].sort_values("day",kind="stable")
    available = pd.merge_asof(left, agg.sort_values("day"), by=key, on="day").fillna(0)
    rate = (available["sum"] + prior*strength)/(available["size"]+strength)
    return pd.Series(rate.to_numpy(), index=left.index).reindex(df.index)


def engineer(df):
    stamp = pd.to_datetime(df.ts,unit="s",utc=True).dt.tz_convert("Asia/Shanghai")
    df["day"], df["hour"] = stamp.dt.day, stamp.dt.hour
    hist, rates = [], []
    for keys in [["user"],["item"],["shop"],["brand"],["query"],["user","item"],
                 ["user","category"],["user","shop"],["user","brand"],["user","query"],
                 ["query","item"],["query","shop"]]:
        name = "_".join(keys)+"_past"
        df[name] = strict_counts(df, keys)
        hist.append(name)
    unique = df[["user","ts"]].drop_duplicates().copy()
    unique["gap"] = unique.groupby("user").ts.diff().fillna(-1)
    df = df.merge(unique,how="left",on=["user","ts"],validate="many_to_one")
    df["item_share"] = df.user_item_past/(1+df.user_past)
    df["q_share"] = df.query_item_past/(1+df.query_past)
    hist += ["gap","item_share","q_share"]
    for key in ["item","shop","brand","query","category"]:
        name = key + "_mature"
        df[name] = delayed(df,key)
        rates.append(name)
    return df, hist, rates
