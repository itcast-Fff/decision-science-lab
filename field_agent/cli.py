import argparse
from pathlib import Path

from lab_utils import DATA, save

from .agent import render, run, sql
from .router import replay


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", default="2018年3月晚到率为什么变化")
    p.add_argument("--live", action="store_true")
    p.add_argument("--output", type=Path, default=DATA / "brief")
    args = p.parse_args()
    if args.live:
        from metric_lens.model import MetricPlanner

        infer = MetricPlanner(threads=3)
    else:
        infer = replay()
    try:
        r = run(args.question, infer)
    except sql.Clarify as e:
        p.error(str(e))
    render(r, args.output)
    save(args.output / "trace.json", r)
    print(r["text"])
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
