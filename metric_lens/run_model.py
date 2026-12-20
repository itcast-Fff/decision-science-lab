import argparse
import csv
import time

from model import REVISIONS, ROOT, MetricPlanner, Planner


def run(size, path, threads, mode, suite):
    plan = (MetricPlanner if mode == "metric" else Planner)(size, path, threads)
    prefix = "" if suite == "questions" else suite + "_"
    with (
        (ROOT / f"{suite}.csv").open(encoding="utf8") as src,
        (ROOT / f"results/{prefix}{mode}_{size}.csv").open("w", encoding="utf8", newline="") as dst,
    ):
        out = csv.writer(dst, lineterminator="\n")
        out.writerow(["question", "prediction", "ms"])
        for row in csv.DictReader(src):
            start = time.perf_counter()
            code = plan(row["question"])
            out.writerow([row["question"], code, round(1000 * (time.perf_counter() - start))])
            dst.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=REVISIONS, default="1.5")
    ap.add_argument("--mode", choices=["qwen", "metric"], default="qwen")
    ap.add_argument("--suite", choices=["questions", "challenge"], default="questions")
    ap.add_argument("--weights")
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args()
    run(args.size, args.weights, args.threads, args.mode, args.suite)
