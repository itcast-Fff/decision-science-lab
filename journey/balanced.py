"""Diagnostic stratified by reference action on dialogues disjoint from the first probe."""

import argparse
import csv
import random
import time

import pandas as pd

from .infer import sample
from .intent import CODES, LocalPlanner, decision_turns
from .replay import labels, route_predictions
from .source import CACHE, OUT, selected
from .study import probe_metrics
from .understand import fit_routers


def cases(ds):
    used = {d["dialogue_id"] for d in sample(ds)}
    rng = random.Random(2027)
    chosen = []
    for target in ["book_train", "find_train", "NONE"]:
        eligible = []
        for d in ds:
            if d["dialogue_id"] in used:
                continue
            options = [
                t for t in decision_turns(d) if t[0] > 0 and labels(d["turns"][t[0]])[0] == target
            ]
            if options:
                eligible.append((d, options))
        for d, options in rng.sample(eligible, 24):
            chosen.append((d, rng.choice(options)))
            used.add(d["dialogue_id"])
    rng.shuffle(chosen)
    return chosen


def run(live=False):
    ds = selected("test")
    probes = cases(ds)
    out = OUT / "balanced"
    out.mkdir(exist_ok=True)
    calls = out / "qwen.csv"
    if live:
        llm = LocalPlanner(threads=3)
        tmp = CACHE / "balanced.part.csv"
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["dialogue", "turn", "mode", "action", "ms"])
            for i, (d, (pos, h, q)) in enumerate(probes):
                for j in [i % 2, 1 - i % 2]:
                    t = time.perf_counter()
                    a = llm.predict(h if j else [], q)
                    if a not in CODES:
                        raise ValueError(a)
                    writer.writerow(
                        [
                            d["dialogue_id"],
                            pos,
                            ["current", "history"][j],
                            a,
                            round(1000 * (time.perf_counter() - t)),
                        ]
                    )
                    f.flush()
                if i % 5 == 0:
                    print(i, flush=True)
        tmp.replace(calls)
    models = fit_routers(selected("dev"))
    pred = route_predictions(models, [d for d, t in probes])
    probe_metrics(ds, pred, calls, out, probes)
    counts = pd.read_csv(out / "route_cases.csv").query("method == 'rules'").expected.value_counts()
    assert set(counts.index) == set(CODES.values()) and counts.eq(24).all()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    run(p.parse_args().live)
