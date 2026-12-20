"""Evaluate turn-level JSONL output from another router on the same test cases."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from journey.intent import CODES, decision_turns
from journey.replay import exact, labels
from journey.source import CACHE, OUT, selected
from journey.understand import FIELDS
from lab_utils import interval, save


def export_example():
    output = CACHE / "example_predictions.jsonl"
    with (
        (CACHE / "dialogues.jsonl").open(encoding="utf8") as source,
        output.open("w", encoding="utf8") as stream,
    ):
        for line in source:
            data = json.loads(line)
            if data["mode"] != "full":
                continue
            for item in data["turns"]:
                row = {k: item[k] for k in ("turn", "action", "state")}
                row["dialogue"] = data["dialogue"]
                stream.write(json.dumps(row) + "\n")
    return output


def validate(records, expected):
    indexed = {}
    for r in records:
        key = r["dialogue"], r["turn"]
        if key in indexed:
            raise ValueError(f"Duplicate {key}")
        if r["action"] not in CODES.values():
            raise ValueError(f"Unknown action {key}")
        if (
            not isinstance(r["state"], dict)
            or set(r["state"]) - set(FIELDS)
            or not all(isinstance(x, str) for x in r["state"].values())
        ):
            raise ValueError(f"Invalid state {key}")
        indexed[key] = r
    if set(indexed) != expected:
        raise ValueError(
            f"Missing {len(expected - indexed.keys())}, extra {len(indexed.keys() - expected)}"
        )
    return indexed


def score(path):
    truth = {
        (d["dialogue_id"], i): labels(d["turns"][i])
        for d in selected("test")
        for i, _, _ in decision_turns(d)
    }
    with path.open(encoding="utf8") as f:
        data = validate((json.loads(s) for s in f), set(truth))
    rows = []
    for (key, i), (intent, goal) in truth.items():
        p = data[key, i]
        rows.append(
            dict(
                dialogue=key,
                turn=i,
                reference=intent,
                prediction=p["action"],
                joint=int(exact(p["state"], goal)),
                missed=" ".join(k for k in FIELDS if not exact(p["state"], goal, (k,))),
            )
        )
    frame = pd.DataFrame(rows)
    reference = pd.read_csv(OUT / "outcomes.csv").set_index("dialogue")
    last = frame.sort_values("turn").groupby("dialogue").joint.last().reindex(reference.index)
    delta = last - reference.rules
    result = dict(
        turns=len(frame),
        dialogues=len(last),
        correct=int(last.sum()),
        final_accuracy=last.mean(),
        turn_jga=frame.joint.mean(),
        macro_f1=f1_score(frame.reference, frame.prediction, average="macro"),
        vs_rules=interval(delta, reference.index),
    )
    save(CACHE / "comparison/turns.csv", frame)
    save(CACHE / "comparison/summary.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--file",
        type=Path,
        help="One row per user turn. Default exports and checks the full policy.",
    )
    args = p.parse_args()
    report = score(args.file or export_example())
    if not args.file:
        expected = pd.read_csv(OUT / "dialogues.csv").set_index("mode").loc["full"]
        assert report["correct"] == expected.final_n and report["turns"] == expected.turns
    print(json.dumps(report, indent=2))
