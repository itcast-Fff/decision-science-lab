"""Compare independently computed CSV answers against the SQL tool chain."""

import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta

import pandas as pd

from lab_utils import save

from .agent import render, run, sql
from .router import HERE, replay

OUT = HERE / "results"


def reference():
    by = defaultdict(lambda: [0] * 6)
    with sql.CUBE.open(encoding="utf8") as f:
        lines = csv.reader(f)
        next(lines)
        for month, state, *data in lines:
            for region in ("", state):
                acc = by[month, region]
                for i, v in enumerate(data):
                    acc[i] += int(v)

    def gold(month, state, metric):
        orders, delivered, late, cancel, goods, freight = by[month, state]
        return [
            orders,
            delivered,
            late,
            late * 100 / delivered,
            100 * (delivered - late) / delivered,
            cancel,
            100 * cancel / orders,
            goods / 100,
            freight / 100,
            goods / (100 * delivered),
        ][int(metric)]

    return gold


def correct(gold, expected, result):
    q, m, task, month, state = expected
    if result is None:
        return task == "reject"
    if task == "reject":
        return False
    if (m, task, month, state) != (
        result["code"],
        result["task"],
        result["month"],
        result["state"],
    ):
        return False
    if not math.isclose(result["current"], gold(month, state, m), abs_tol=1e-8):
        return False
    if task != "lookup":
        prior = (datetime.strptime(month, "%Y-%m") - timedelta(days=1)).strftime("%Y-%m")
        if not math.isclose(result.get("previous", -1), gold(prior, state, m), abs_tol=1e-8):
            return False
    if task == "explain":
        return bool(result.get("pieces")) and result["reconciliation_error"] < 1e-8
    return True


def main():
    infer = replay()
    gold = reference()
    with (HERE / "questions.csv").open(encoding="utf8") as f:
        cases = list(csv.reader(f))[1:]
    if len({c[0] for c in cases}) != len(cases):
        raise ValueError("Duplicate evaluation question")
    with (HERE / "results/labels.csv").open(encoding="utf8") as f:
        if {r["question"] for r in csv.DictReader(f)} != {c[0] for c in cases}:
            raise ValueError("Incomplete prediction log")
    rows = []
    for policy in ["rules", "model", "unchecked", "hybrid"]:
        for i, case in enumerate(cases):
            try:
                res = run(case[0], infer, policy)
            except sql.Clarify:
                res = None
            rows.append(
                dict(
                    policy=policy,
                    case=i + 1,
                    task=case[2],
                    correct=int(correct(gold, case, res)),
                    response="answer" if res else "clarify",
                    predicted=res["code"] if res else "-",
                )
            )
    save(OUT / "decisions.csv", rows)
    df = pd.DataFrame(rows)
    table = df.groupby(["policy", "task"]).correct.agg(["size", "sum"]).reset_index()
    save(OUT / "metrics.csv", table)
    result = run("2018年3月晚到率为什么变化")
    render(result, OUT)
    print(table.to_string(index=False))
    print(result["text"])


if __name__ == "__main__":
    main()
