"""Run two CPU inference policies. Keep outputs separate from the evaluation labels."""

import argparse
import json
import time

from lab_utils import DATA, ROOT, save
from report_rag.index import corpus
from report_rag.reader import Reader, evidence, select_row

OUT = ROOT / "agent_eval/results"
OPERATIONS = {
    "subtract",
    "divide",
    "add",
    "multiply",
    "table_average",
    "table_max",
    "table_min",
    "table_sum",
}


def eligible(page):
    qa = page["qa"]
    gold = list(qa["gold_inds"])
    program = qa["program"]
    return (
        len(gold) == 1
        and gold[0].startswith("table_")
        and program.count("(") == 1
        and program.partition("(")[0] in OPERATIONS
    )


def tasks():
    ranks = json.loads((DATA / "rankings.json").read_text(encoding="utf8"))
    for page in corpus("dev"):
        if eligible(page):
            yield page, ranks[page["id"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    model = Reader(args.weights, args.threads)
    cases = list(tasks())
    records = []
    for policy in ["plan", "direct"]:
        for i, (p, ranks) in enumerate(cases):
            key = select_row(ranks["full"])
            content = evidence(p, p["qa"]["question"], key) if key else ""
            start = time.perf_counter()
            response = model.call(policy, content) if key else ""
            elapsed = time.perf_counter() - start
            records.append(
                dict(id=p["id"], policy=policy, key=key, output=response, ms=round(elapsed * 1000))
            )
            if i % 10 == 0:
                print(policy, i, key, response, round(elapsed, 2), flush=True)
                save(DATA / "calls.part.csv", records)
    save(OUT / "calls.csv", records)


if __name__ == "__main__":
    main()
