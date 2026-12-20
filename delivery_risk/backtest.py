"""Monthly refits, daily queues. Only resolved promise dates enter history."""

import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json

import numpy as np
import pandas as pd
from prepare import CACHE, OUT
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = [
    "items",
    "sellers",
    "goods",
    "freight",
    "grams",
    "volume",
    "interstate",
    "approval_hours",
    "approved_dow",
    "lead",
    "due_dow",
]
HISTORY = [f"{key}_{field}" for key in ("shop", "state", "route") for field in ("risk", "n")]
RATES = (5, 10, 20)
MODELS = [
    "route",
    "basket",
    "no_promise",
    "full",
    "logistic_static",
    "logistic_no_promise",
    "logistic",
]


def cohort(orders):
    period = orders.approved.between("2017-01-01", "2018-08-01", inclusive="left")
    valid = orders["items"].notna() & (orders.approved.dt.normalize() <= orders.due)
    pending = orders.received.isna() | (orders.received >= orders.approved)
    d = (
        orders.loc[period & valid & pending]
        .sort_values(["approved", "order_id"])
        .reset_index(drop=True)
    )
    d["day"] = d.approved.dt.normalize()
    d["available"] = d.due + pd.Timedelta(days=1)
    d["miss"] = (d.received.isna() | (d.received >= d.available)).astype(int)
    d["lead"] = (d.due - d.day).dt.days
    d["due_dow"] = d.due.dt.weekday
    d["approved_dow"] = d.day.dt.weekday
    d["approval_hours"] = (d.approved - d.purchased).dt.total_seconds() / 3600
    d["interstate"] = (d.state != d.origin).astype(int)
    d["route"] = d.origin + "-" + d.state
    return d


def add_history(d, key, days=90, strength=25, prior=0.1):
    """As-of cumulative differences on (day - days, day]. An order matures at due + 1."""
    daily = d.groupby(["available", key], as_index=False).agg(
        n=("miss", "size"), bad=("miss", "sum")
    )
    daily[["n", "bad"]] = daily.groupby(key)[["n", "bad"]].cumsum()

    def at(offset):
        left = d[[key, "day"]].copy()
        left["available"] = left.day - pd.Timedelta(days=offset)
        counts = pd.merge_asof(left, daily, on="available", by=key)
        return counts[["n", "bad"]].fillna(0).to_numpy()

    n, bad = (at(0) - at(days)).T
    d[f"{key}_n"] = n
    d[f"{key}_risk"] = (bad + strength * prior) / (n + strength)


def features(orders):
    d = cohort(orders)
    for key in ("shop", "state", "route"):
        add_history(d, key)
    return d


def predict(train, test):
    scores = {"route": test.route_risk.to_numpy()}
    for name, cols in [
        ("logistic", BASE + HISTORY),
        ("logistic_static", BASE),
        ("logistic_no_promise", [x for x in BASE + HISTORY if x not in ("lead", "due_dow")]),
        ("basket", BASE),
        ("no_promise", [x for x in BASE + HISTORY if x not in ("lead", "due_dow")]),
        ("full", BASE + HISTORY),
    ]:
        if name.startswith("logistic"):
            model = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)
            )
        else:
            model = HistGradientBoostingClassifier(
                max_iter=90,
                learning_rate=0.06,
                max_leaf_nodes=15,
                min_samples_leaf=55,
                l2_regularization=2,
                early_stopping=False,
                random_state=42,
            )
        model.fit(train[cols], train.miss)
        scores[name] = model.predict_proba(test[cols])[:, 1]
    return scores


def replay(d, months):
    chunks = []
    for start in months:
        train = d.loc[d.available <= start]
        test = d.loc[(d.day >= start) & (d.day < start + pd.offsets.MonthBegin())]
        if train.empty or test.empty:
            raise ValueError(f"No history or orders for {start.date()}")
        out = test[
            ["day", "order_id", "miss", "state", "status", "received", "lead", "shop_n"]
        ].copy()
        out["month"] = start.strftime("%Y-%m")
        out["train_n"] = len(train)
        for name, score in predict(train, test).items():
            out[name] = score
        chunks.append(out)
        print(start.date(), "train", len(train), "score", len(test), flush=True)
    return pd.concat(chunks, ignore_index=True)


def select(frame, name, percent):
    # Tie-break by a stable key independent of the outcome.
    ordered = frame.sort_values(["day", name, "order_id"], ascending=[True, False, True])
    days = ordered.groupby("day")
    chosen = days.cumcount() < np.ceil(days["miss"].transform("size") * percent / 100)
    return chosen.reindex(frame.index)


def metrics(frame, model, pct):
    chosen = select(frame, model, pct)
    y = frame.miss
    hits = int(y[chosen].sum())
    return {
        "model": model,
        "budget": pct,
        "n": len(y),
        "misses": int(y.sum()),
        "flags": int(chosen.sum()),
        "hits": hits,
        "precision": hits / chosen.sum(),
        "recall": hits / y.sum(),
        "lift": y[chosen].mean() / y.mean(),
        "prevalence": y.mean(),
        "mean_score": frame[model].mean(),
        "ap": average_precision_score(y, frame[model]),
        "auc": roc_auc_score(y, frame[model]),
        "brier": brier_score_loss(y, frame[model]),
    }


def paired(frame, baseline, repeats=4000):
    """Resample paired calendar weeks; interval conditional on fitted predictions."""
    a, b = [select(frame, name, 10) for name in ("logistic", baseline)]
    weeks = pd.DataFrame(
        {"delta": frame.miss * (a.astype(int) - b.astype(int)), "n": a.astype(int)}
    )
    grouped = weeks.groupby(frame.day.dt.to_period("W")).sum().to_numpy()
    idx = np.random.default_rng(42).integers(0, len(grouped), size=(repeats, len(grouped)))
    delta, size = grouped[idx].sum(axis=1).T
    lo, hi = np.quantile(delta / size, [0.025, 0.975])
    return {
        "baseline": baseline,
        "weeks": len(grouped),
        "extra": int(weeks.delta.sum()),
        "precision_diff": weeks.delta.sum() / weeks.n.sum(),
        "low": lo,
        "high": hi,
    }


def report(frame):
    all_rows = [metrics(frame, m, p) for p in RATES for m in MODELS]
    monthly = [
        dict(month=k, train_n=int(f.train_n.iloc[0]), **metrics(f, m, 10))
        for k, f in frame.groupby("month")
        for m in MODELS
    ]
    intervals = [paired(frame, m) for m in MODELS[:-1]]
    segments = []
    chosen = select(frame, "logistic", 10)
    for kind, mask in {
        "no_shop_history": frame.shop_n == 0,
        "known_shop": frame.shop_n > 0,
        "confirmed_delivery": frame.received.notna() & frame.status.eq("delivered"),
        "no_receipt": frame.received.isna(),
    }.items():
        y = frame.loc[mask, "miss"]
        hits = int(frame.loc[mask & chosen, "miss"].sum())
        flags = int((mask & chosen).sum())
        segments.append(
            {
                "segment": kind,
                "n": len(y),
                "misses": y.sum(),
                "flags": flags,
                "hits": hits,
                "precision": hits / flags if flags else None,
                "recall": hits / y.sum() if y.sum() else None,
            }
        )
    for key, rows in [
        ("capacity", all_rows),
        ("monthly_scores", monthly),
        ("paired_weeks", intervals),
        ("segments", segments),
    ]:
        pd.DataFrame(rows).to_csv(OUT / f"{key}.csv", index=False, float_format="%.7f")
    print(pd.DataFrame(all_rows).query("budget == 10").round(4).to_string(index=False))
    print(pd.DataFrame(intervals).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", help="Export one local queue for YYYY-MM, 2018-01 to 2018-07")
    args = parser.parse_args()
    orders = pd.read_pickle(CACHE / "orders.pkl")
    d = features(orders)
    if args.month:
        if args.month not in pd.date_range("2018-01", "2018-07", freq="MS").strftime("%Y-%m"):
            parser.error("Choose 2018-01 through 2018-07")
        frame = replay(d, [pd.Timestamp(args.month)])
        queue = frame.loc[
            select(frame, "logistic", 10), ["day", "order_id", "state", "lead", "logistic"]
        ]
        queue.sort_values(["day", "logistic"], ascending=[True, False]).to_csv(
            CACHE / f"queue_{args.month}.csv", index=False
        )
        return
    test = replay(d, pd.date_range("2018-03", "2018-07", freq="MS"))
    summary = {
        "cohort": len(d),
        "last_due": str(d.due.max().date()),
        "latest_observed_receipt": str(orders.received.max().date()),
        "test_days": test.day.nunique(),
    }
    (OUT / "cohort.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    report(test)


if __name__ == "__main__":
    main()
