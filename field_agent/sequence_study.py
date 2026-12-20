"""Template regression on all adjacent months and three rates using independent CSV arithmetic."""

import csv
import math
from collections import defaultdict

import pandas as pd

from lab_utils import ROOT, save

from .agent import run, sql
from .followup import Orders


def data():
    rows = defaultdict(dict)
    with sql.CUBE.open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            rows[r["month"]][r["state"]] = {
                k: int(v) for k, v in r.items() if k not in ("state", "month")
            }
    return rows


def pair(row, metric):
    if metric == "晚到率":
        return row["late"], row["delivered"]
    if metric == "准时率":
        return row["delivered"] - row["late"], row["delivered"]
    return row["canceled"], row["orders"]


def cases():
    groups = data()
    months = sorted(groups)
    for prev, now in zip(months, months[1:]):
        for metric in ("晚到率", "准时率", "取消率"):
            a, b = [{k: pair(r, metric) for k, r in groups[m].items()} for m in (prev, now)]
            n, m = sum(t[1] for t in a.values()), sum(t[1] for t in b.values())
            current = 100 * sum(t[0] for t in b.values()) / m
            # Net state contributions equal the difference in numerator shares.
            delta = {
                k: 100 * (b.get(k, (0, 0))[0] / m - a.get(k, (0, 0))[0] / n)
                for k in sorted(set(a) | set(b))
            }
            largest = max(delta, key=lambda k: abs(delta[k]))
            expected = [(now, "", current, "lookup"), (now, "", current, "explain")]
            for key, month in [(b, now), (a, prev)]:
                num, den = key.get(largest, (0, 0))
                expected.append((month, largest, 100 * num / den if den else None, "lookup"))
            user = [now + metric, "按州拆解", "贡献最大的州呢", "上个月呢"]
            expanded = [
                now + metric,
                now + metric + "按州拆解",
                now + largest + metric,
                prev + largest + metric,
            ]
            yield metric, now, user, expanded, expected, delta


def run_all():
    rows = []
    for metric, now, user, expanded, expected, delta in cases():
        for policy in ("single", "context", "expanded"):
            session = Orders()
            for turn, ((month, region, value, task), q) in enumerate(
                zip(expected, expanded if policy == "expanded" else user), 1
            ):
                try:
                    r = session.ask(q) if policy == "context" else run(q)
                    ok = (
                        value is not None
                        and r["month"] == month
                        and r["state"] == region
                        and r["metric"] == metric
                        and r["task"] == task
                        and math.isclose(r["current"], value, abs_tol=1e-8)
                    )
                    if task == "explain":
                        ok = (
                            ok
                            and all(
                                math.isclose(p["total"], delta[p["state"]], abs_tol=1e-8)
                                for p in r["pieces"]
                            )
                            and math.isclose(r["delta"], sum(delta.values()), abs_tol=1e-8)
                        )
                except sql.Clarify:
                    ok = value is None
                rows.append(
                    dict(metric=metric, month=now, policy=policy, turn=turn, correct=int(ok))
                )
    return pd.DataFrame(rows)


def main():
    df = run_all()
    save(ROOT / "data/rail/order_turns.csv", df)
    tab = df.groupby(["policy", "month", "metric"]).correct.agg(["sum", "min"])
    summary = (
        tab.groupby(level=0)
        .agg(turns_correct=("sum", "sum"), complete=("min", "sum"), sessions=("min", "size"))
        .reset_index()
    )
    save(ROOT / "field_agent/results/followup.csv", summary)
    print(summary.to_string(index=False))
    print(df.query("policy=='context' and correct==0").head(5))


if __name__ == "__main__":
    main()
