"""Constrained metric planner. Month, scope, permission and tool dispatch stay in code."""

import csv
from pathlib import Path

from metric_lens.model import MetricPlanner

HERE = Path(__file__).resolve().parent


def record():
    infer = MetricPlanner(threads=3)
    with (HERE / "questions.csv").open(encoding="utf8") as f:
        questions = [r["question"] for r in csv.DictReader(f)]
    with (HERE / "results/labels.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question", "prediction"])
        for i, q in enumerate(questions):
            w.writerow([q, infer(q)])
            f.flush()
            if i % 10 == 0:
                print("metric", i, flush=True)


def replay():
    with (HERE / "results/labels.csv").open(encoding="utf8") as f:
        values = {r["question"]: r["prediction"] for r in csv.DictReader(f)}
    return lambda q: values.get(q, "X")


if __name__ == "__main__":
    record()
