"""Record a paired, reproducibly sampled CPU Qwen experiment."""

import argparse
import csv
import random
import time

from .intent import CODES, LocalPlanner, probe
from .source import CACHE, OUT, selected


def sample(ds):
    return random.Random(2026).sample(ds, 128)


def run(resume=False):
    dest = OUT / "qwen.csv"
    cases = sample(selected("test"))
    tmp = CACHE / "qwen.part.csv"
    model = LocalPlanner()
    completed = set()
    if resume and tmp.exists():
        with tmp.open(encoding="utf8") as f:
            completed = {(r["dialogue"], r["mode"]) for r in csv.DictReader(f)}
    with tmp.open("a" if completed else "w", encoding="utf8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        if not completed:
            w.writerow(["dialogue", "turn", "mode", "action", "ms"])
        for i, dialogue in enumerate(cases):
            pos, h, q = probe(dialogue)
            for j in [i % 2, 1 - i % 2]:
                mode = ["current", "history"][j]
                key = dialogue["dialogue_id"]
                if (key, mode) in completed:
                    continue
                start = time.perf_counter()
                code = model.predict(h if j else [], q)
                if code not in CODES:
                    raise ValueError("Unexpected action: " + code)
                ms = round(1000 * (time.perf_counter() - start))
                w.writerow([key, pos, mode, code, ms])
                stream.flush()
                if i % 8 == 0:
                    print(i, mode, code, ms, flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    run(p.parse_args().resume)
