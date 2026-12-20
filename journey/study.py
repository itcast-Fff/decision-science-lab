"""Reproduce the text, action and transactional experiments on CPU."""

import argparse
import json
from collections import Counter

import pandas as pd
from sklearn.metrics import f1_score

from lab_utils import interval, save

from .infer import sample
from .intent import CODES, decision_turns, probe
from .replay import MODES, evaluate, grouping, labels
from .source import CACHE, OUT, dialogues, timetable
from .tools import FAULTS, POLICIES, Ledger, Schedule, execute, identity
from .understand import fit_routers


def probe_metrics(ds, pred, calls, out, probes=None):
    frozen = pd.read_csv(calls, keep_default_na=False)
    rows = []
    idx = frozen.set_index(["dialogue", "turn", "mode"], verify_integrity=True)
    cases = probes or [(d, probe(d)) for d in sample(ds)]
    if len(idx) != 2 * len(cases):
        raise ValueError("Wrong sample size")
    for d, (pos, h, q) in cases:
        key = d["dialogue_id"]
        target = labels(d["turns"][pos])[0]
        predictions = pred[key, pos].copy()
        for m in ["current", "history"]:
            v = idx.loc[(key, pos, m)]
            predictions["qwen_" + m] = CODES[v.action]
        for m, act in predictions.items():
            rows.append(
                dict(
                    dialogue=key,
                    turn=pos,
                    method=m,
                    expected=target,
                    prediction=act,
                    hit=int(act == target),
                )
            )
    tab = pd.DataFrame(rows)
    save(out / "route_cases.csv", tab)
    stats = []
    for m, g in tab.groupby("method", sort=False):
        stats.append(
            dict(
                method=m,
                n=len(g),
                correct=g.hit.sum(),
                accuracy=g.hit.mean(),
                macro_f1=f1_score(
                    g.expected,
                    g.prediction,
                    labels=list(CODES.values()),
                    average="macro",
                    zero_division=0,
                ),
            )
        )
    save(out / "actions.csv", stats)
    save(
        out / "confusion.csv",
        tab.groupby(["method", "expected", "prediction"]).size().rename("n").reset_index(),
    )
    pivot = tab.pivot(index="dialogue", columns="method", values="hit")
    change = []
    for a, b in [
        ("qwen_history", "qwen_current"),
        ("history", "current"),
        ("history", "qwen_history"),
    ]:
        d = pivot[a] - pivot[b]
        change.append(
            dict(a=a, b=b, wins=(d > 0).sum(), losses=(d < 0).sum(), **interval(d, pivot.index))
        )
    save(out / "action_deltas.csv", change)
    latency = frozen.groupby("mode").ms.quantile([0.5, 0.95]).unstack()
    latency.columns = ["median_ms", "p95_ms"]
    save(out / "latency.csv", latency.reset_index())
    print(pd.DataFrame(stats).to_string(index=False), flush=True)


def stress(bookings, schedule, table, out):
    ledger = Ledger()
    prices = {identity(r): round(float(r["price"].split()[0]) * 100) for r in table}
    rows = []
    with (CACHE / "executions.jsonl").open("w", encoding="utf8") as stream:
        for key, truth, estimated, valid in bookings:
            for source, params in [("annotated", truth), ("predicted", estimated)]:
                for policy in POLICIES if source == "annotated" else ["full"]:
                    for fault in FAULTS:
                        rid = "|".join((key, source, policy, fault))
                        s = execute(schedule, ledger, rid, params, fault, policy, True)
                        if s["status"] == "interrupted":
                            s = execute(schedule, ledger, rid, params, fault, policy, True)
                        receipts = ledger.receipts(rid)
                        clean = False
                        if len(receipts) == 1:
                            number, data = receipts[0]
                            clean = (
                                s["status"] == "done"
                                and s.get("receipt") == number
                                and data["trip"] in valid
                                and data["pax"] == truth["bookpeople"]
                                and data["pence"] == prices[data["trip"]] * int(truth["bookpeople"])
                            )
                        safe = (
                            fault == "denied"
                            and s["status"] == "blocked"
                            or fault == "outage"
                            and s["status"] == "exhausted"
                        ) and not receipts
                        events = s["trace"]
                        row = dict(
                            dialogue=key,
                            source=source,
                            policy=policy,
                            fault=fault,
                            status=s["status"],
                            success=int(clean),
                            safe_stop=int(safe),
                            duplicate=int(len(receipts) > 1),
                            writes=len(receipts),
                            calls=sum(e["result"] != "skipped" for e in events),
                            reserve_attempts=sum(e["tool"] == "reserve" for e in events),
                        )
                        rows.append(row)
                        stream.write(
                            json.dumps(dict(outcome=row, events=events, receipts=receipts)) + "\n"
                        )
    ledger.close()
    raw = pd.DataFrame(rows)
    save(CACHE / "stress.csv", raw)
    metrics = (
        raw.groupby(["source", "fault", "policy"])
        .agg(
            n=("status", "size"),
            completed=("success", "sum"),
            rate=("success", "mean"),
            safe_stops=("safe_stop", "sum"),
            duplicates=("duplicate", "sum"),
            writes=("writes", "sum"),
            mean_calls=("calls", "mean"),
            reserve_attempts=("reserve_attempts", "sum"),
        )
        .reset_index()
    )
    save(out / "faults.csv", metrics)
    return raw


def quality(ds, dev, raw, stress_log, bookings):
    keys = [d["dialogue_id"] for d in ds]
    assert len(keys) == len(set(keys)) and not set(keys).intersection(d["dialogue_id"] for d in dev)
    assert not raw.duplicated(["dialogue", "mode"]).any() and len(raw) == len(ds) * len(MODES)
    assert raw.groupby("mode").turns.sum().nunique() == 1
    assert (raw.strict_itinerary <= raw.trip).all()
    assert len(stress_log) == len(bookings) * len(FAULTS) * (1 + len(POLICIES))
    assert not stress_log.duplicated(["dialogue", "source", "policy", "fault"]).any()
    assert not (stress_log.success & stress_log.duplicate).any()
    assert not stress_log.loc[stress_log.fault.isin(["denied", "outage"]), "writes"].sum()
    for d in ds + dev:
        assert all(int(t["turn_id"]) == i for i, t in enumerate(d["turns"]))
    return dict(
        duplicates=0,
        overlap=0,
        missing_variants=0,
        stress_rows=len(stress_log),
        invalid_successes=0,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--calls", type=str, help="Optional paired intent outputs with the same schema as qwen.csv"
    )
    args = parser.parse_args()
    out = CACHE / "candidate" if args.calls else OUT
    out.mkdir(exist_ok=True)
    test = dialogues("test")
    ds = sorted([d for d in test if "train" in d["services"]], key=lambda d: d["dialogue_id"])
    dev = sorted(
        [d for d in dialogues("dev") if "train" in d["services"]], key=lambda d: d["dialogue_id"]
    )
    table = timetable()
    schedule = Schedule(table)
    models = fit_routers(dev)
    raw, metrics, delta, bookings, pred = evaluate(
        ds, models, table, schedule, CACHE / "dialogues.jsonl"
    )
    print(metrics.to_string(index=False), flush=True)
    save(out / "dialogues.csv", metrics)
    save(out / "paired.csv", delta)
    save(out / "segments.csv", grouping(raw))
    save(CACHE / "turn_scores.csv", raw)
    wide = raw.pivot(index="dialogue", columns="mode", values="final")
    save(out / "outcomes.csv", wide.reset_index())
    wrong = Counter(f for x in raw.loc[raw["mode"] == "full", "errors"] for f in x.split())
    save(out / "slot_errors.csv", [dict(slot=k, n=v) for k, v in wrong.most_common()])
    stress_log = stress(bookings, schedule, table, out)
    checks = quality(ds, dev, raw, stress_log, bookings)
    summary = dict(
        test_dialogues=len(test),
        test_rail=len(ds),
        development_rail=len(dev),
        development_user_turns=sum(len(list(decision_turns(d))) for d in dev),
        multidomain=sum(len(d["services"]) > 1 for d in ds),
        timetable_records=len(table),
        distinct_train_ids=len(set(r["trainID"] for r in table)),
        bookable=len(bookings),
        **checks,
    )
    save(out / "checks.json", summary)
    print(summary, flush=True)
    probe_metrics(ds, pred, args.calls or OUT / "qwen.csv", out)


if __name__ == "__main__":
    main()
