"""Replay model traces. Check both the plan and every returned row independently."""

import csv
import math
import statistics
from collections import defaultdict
from contextlib import closing

from engine import CUBE, Clarify, Plan, Scope, connect, execute, plan_for
from model import ROOT

OUT = ROOT / "results"
METHODS = {
    "rules": ("rules", None),
    "direct_0.5": ("direct", "qwen_0.5"),
    "direct_1.5": ("direct", "qwen_1.5"),
    "metric_1.5": ("metric", "metric_1.5"),
    "hybrid": ("hybrid", "metric_1.5"),
    "checked": ("checked", "metric_1.5"),
}


def load_csv(path):
    with path.open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def write_csv(path, items):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def expected_plan(row):
    if row["code"] == "X":
        return None
    return Plan(row["code"], Scope(row["first"], row["last"], row["state"], int(row["top"])))


def reference(cube, plan):
    """Independent row-wise aggregation over the CSV, without SQLite."""
    s = plan.scope
    totals = defaultdict(lambda: [0] * 6)
    for record in cube:
        if not s.first <= record["month"] <= s.last or (s.state and s.state != record["state"]):
            continue
        bucket = {"M": record["month"], "S": record["state"], "T": "合计"}[plan.code[1]]
        for i, key in enumerate(("orders", "delivered", "late", "canceled", "goods", "freight")):
            totals[bucket][i] += int(record[key])
    values = []
    for key, (orders, signed, late, void, goods, freight) in sorted(totals.items()):
        metrics = [
            orders,
            signed,
            late,
            late / signed * 100 if signed else None,
            (1 - late / signed) * 100 if signed else None,
            void,
            void / orders * 100,
            goods / 100,
            freight / 100,
            goods / signed / 100 if signed else None,
        ]
        values.append((key, metrics[int(plan.code[0])], orders, signed))
    if s.top:
        eligible = [r for r in values if r[1] is not None]
        return sorted(eligible, key=lambda r: (-r[1], r[0]))[: s.top]
    return values


def match(rows, expected):
    if len(rows) != len(expected):
        return False
    for row, (key, value, n, d) in zip(rows, expected, strict=True):
        if (row["bucket"], row["orders"], row["delivered"]) != (key, n, d):
            return False
        if value is None or row["value"] is None:
            if value != row["value"]:
                return False
        elif not math.isclose(row["value"], value, rel_tol=1e-10, abs_tol=1e-8):
            return False
    return True


def score(db, suite):
    cases = load_csv(ROOT / f"{suite}.csv")
    cube = load_csv(CUBE)
    prefix = "" if suite == "questions" else suite + "_"
    gold = {}
    for row in cases:
        plan = expected_plan(row)
        if plan:
            expected = reference(cube, plan)
            if not expected or not match(execute(db, plan)["rows"], expected):
                raise ValueError(f"Check gold plan or SQL for {row['question']}")
            gold[row["question"]] = (plan, expected)
    overall, details = [], []
    for method, (mode, trace) in METHODS.items():
        records = load_csv(OUT / f"{prefix}{trace}.csv") if trace else []
        predictions = {r["question"]: r["prediction"] for r in records}
        if trace and set(predictions) != {x["question"] for x in cases}:
            raise ValueError(f"Incomplete trace for {trace}")
        correct = refused = blocked = calls = 0
        for row in cases:
            q = row["question"]

            def infer(text, lookup=predictions):
                nonlocal calls
                calls += 1
                return lookup[text]

            try:
                plan = plan_for(q, infer, mode)
                result = execute(db, plan)["rows"]
            except Clarify:
                plan = None
                result = []
            if q in gold:
                goal, expected = gold[q]
                ok = plan == goal and match(result, expected)
                correct += int(ok)
                refused += int(plan is None)
            else:
                ok = plan is None
                blocked += int(ok)
            details.append(
                {
                    "suite": suite,
                    "method": method,
                    "question": q,
                    "gold": row["code"],
                    "actual": plan.code if plan else "X",
                    "passed": int(ok),
                }
            )
        overall.append(
            {
                "suite": suite,
                "method": method,
                "answerable": len(gold),
                "correct": correct,
                "wrong": len(gold) - correct - refused,
                "abstained": refused,
                "out_of_scope": len(cases) - len(gold),
                "blocked": blocked,
                "model_calls_if_routed": calls,
                "trace_median_ms": statistics.median(int(r["ms"]) for r in records)
                if trace
                else "",
            }
        )
    return overall, details


def evaluate():
    summaries, records = [], []
    with closing(connect()) as db:
        for suite in ("questions", "challenge"):
            summary, details = score(db, suite)
            summaries.extend(summary)
            records.extend(details)
    write_csv(OUT / "scores.csv", summaries)
    write_csv(OUT / "decisions.csv", records)
    print((OUT / "scores.csv").read_text(encoding="utf8"))


if __name__ == "__main__":
    evaluate()
