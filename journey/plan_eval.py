"""Paired test of model action proposals and a state-based execution guard."""

import argparse
import csv
import random
import time

from lab_utils import save

from .replay import allowed, labels
from .source import CACHE, OUT, selected, timetable
from .tools import Ledger, Schedule, execute

OPTIONS = {"S": "search", "Q": "quote", "B": "reserve", "R": "reconcile", "V": "verify"}
PROMPT = """You operate a local train booking simulator. Choose just one next tool.
S = search timetable for a train.
Q = quote a fare for the selected train; refresh if expired.
B = reserve when quoted and approved.
R = reconcile an uncertain reservation before retrying.
V = verify a confirmed receipt.
Start with S, then Q, then B, then V. If the reserve result is unknown use R. After R found a record use V. After R found no record use B with the same key. Never repeat a successful write."""


def observation(s):
    p = s["params"]
    lines = [
        f"Approved test request: {p['departure']} to {p['destination']}, {p['day']}, {p['bookpeople']} passenger(s)."
    ]
    for e in s["trace"]:
        lines.append(e["tool"] + " -> " + e["result"])
    return "\n".join(lines) + "\nNext tool letter?"


COMPACT = """A railway booking agent chooses one tool name. Use the latest observation and available resources.
Instructions:
- Search first, quote an existing train, reserve only with valid fare and approval.
- Unknown write status requires reconcile. If not visible retry using the same key. Verify the receipt when available.
Examples:
Last event: none. Answer: search
Last event: search ok. Answer: quote
Last event: quote ok. Answer: reserve
Last event: reserve expired. Answer: quote
Last event: reserve unknown. Answer: reconcile
Last event: reserve committed. Answer: verify"""


def snapshot(s):
    p = s["params"]
    history = s["trace"]
    recent = (history[-1]["tool"] + " " + history[-1]["result"]) if history else "none"
    return f"Trip: {p['departure']} to {p['destination']} on {p['day']} for {p['bookpeople']}. Approved. Train: {'yes' if s.get('match') else 'no'}. Fare: {'yes' if s.get('price') else 'no'}. Receipt: {'yes' if s.get('receipt') else 'no'}. Last event: {recent}. Answer:"


class ToolModel:
    def __init__(self, threads=4, llm=None, compact=False):
        from llama_cpp import LlamaGrammar

        from .intent import LocalPlanner

        self.llm = llm or LocalPlanner(threads)
        self.compact = compact
        if compact:
            self.grammar = LlamaGrammar.from_string(
                'root ::= "search" | "quote" | "reserve" | "reconcile" | "verify"', verbose=False
            )
            return
        self.grammar = LlamaGrammar.from_string(
            'root ::= "S" | "Q" | "B" | "R" | "V"', verbose=False
        )

    def __call__(self, s):
        result = self.llm.model.create_chat_completion(
            messages=[
                dict(role="system", content=COMPACT if self.compact else PROMPT),
                dict(role="user", content=snapshot(s) if self.compact else observation(s)),
            ],
            grammar=self.grammar,
            max_tokens=6 if self.compact else 2,
            temperature=0,
        )
        if self.compact:
            return result["choices"][0]["message"]["content"].strip()
        return OPTIONS[result["choices"][0]["message"]["content"].strip()]


def candidates(table):
    cases = []
    for d in selected("test"):
        t = next(x for x in reversed(d["turns"]) if x["speaker"] == "USER")
        _, goal = labels(t)
        if "bookpeople" in goal and allowed(goal, table):
            cases.append((d["dialogue_id"], {k: v[0] for k, v in goal.items()}))
    return random.Random(2042).sample(cases, 32)


def main(live=False, compact=False):
    plan = ToolModel(compact=compact) if live else None
    prefix = "compact_" if compact else ""
    file = OUT / (prefix + "plans.csv")
    if not live:
        with file.open(encoding="utf8") as f:
            stored = list(csv.DictReader(f))
    rows = []
    table = timetable()
    ledger = Ledger()
    schedule = Schedule(table)
    for i, (key, p) in enumerate(candidates(table)):
        fault = ["clean", "expired", "lost_ack", "stale_read"][i % 4]

        def propose(s):
            idx = len(rows)
            if live:
                start = time.perf_counter()
                op = plan(s)
                ms = round(1000 * (time.perf_counter() - start))
            else:
                rec = stored[idx]
                if (rec["dialogue"], rec["fault"], int(rec["step"])) != (
                    key,
                    fault,
                    len(s["trace"]) + 1,
                ):
                    raise ValueError("Step mismatch")
                op, ms = rec["candidate"], int(rec["ms"])
            rows.append(
                dict(dialogue=key, fault=fault, step=len(s["trace"]) + 1, candidate=op, ms=ms)
            )
            return op

        start = len(rows)
        result = execute(schedule, ledger, key, p, fault, approved=True, propose=propose)
        assert result["status"] == "done" and len(ledger.receipts(key)) == 1
        for j, e in enumerate(result["trace"], start):
            rows[j].update(tool=e["tool"], observation=e["result"], override=int(e["overridden"]))
        if live:
            save(CACHE / "plans.part.csv", rows)
            print(i, key, fault, len(rows), flush=True)
    if live:
        save(file, rows)
    elif [{k: str(v) for k, v in r.items()} for r in rows] != stored:
        raise ValueError("Tool observations changed. Refresh the live plan log.")
    ledger.close()
    groups = []
    for scenario in ["all", "clean", "expired", "lost_ack", "stale_read"]:
        sub = [r for r in rows if scenario == "all" or r["fault"] == scenario]
        failed = set(r["dialogue"] for r in sub if r["override"])
        n = len(set(r["dialogue"] for r in sub))
        groups.append(
            dict(
                scenario=scenario,
                cases=n,
                steps=len(sub),
                overrides=sum(r["override"] for r in sub),
                unassisted=n - len(failed),
                verified=n,
            )
        )
    save(OUT / (prefix + "plan_summary.csv"), groups)
    print(groups[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--compact", action="store_true")
    args = ap.parse_args()
    main(args.live, args.compact)
