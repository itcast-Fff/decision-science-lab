"""Score text-only plans against held-out MultiWOZ annotations after the turn."""

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from lab_utils import interval

from .intent import decision_turns
from .tools import identity, lookup
from .understand import CORE, FIELDS, Memory, gold_frame, heuristic, tokens

MODES = ("rules", "no_context", "no_memory", "no_scope", "first_write", "full", "oracle_intent")


def canonical(v, field):
    v = v.lower().strip()
    if field not in ("train-arriveby", "train-leaveat"):
        return v
    if v == "noon":
        return "12:00"
    m = re.fullmatch(r"(?:after )?(\d{1,2})(?:[:.]?(\d{2}))?\s*(am|pm|hrs)?\.?", v)
    if not m:
        return v
    hr = int(m[1])
    if m[3] in ("am", "pm"):
        hr = hr % 12 + 12 * (m[3] == "pm")
    return f"{hr:02d}:{int(m[2] or 0):02d}"


def labels(turn):
    fr = gold_frame(turn)
    slots = {
        k[6:]: sorted({canonical(v, k) for v in vs if v != "dontcare"})
        for k, vs in fr["slot_values"].items()
        if k.startswith("train-")
    }
    return fr["active_intent"], {k: v for k, v in slots.items() if v}


def exact(state, goal, fields=FIELDS):
    return all((state.get(k) in goal[k]) if k in goal else k not in state for k in fields)


def allowed(goal, rows):
    if not all(k in goal for k in CORE):
        return set()

    def clock(s):
        h, m = s.split(":")
        return int(h) * 60 + int(m)

    lo = min((clock(x) for x in goal.get("leaveat", ["00:00"]) if ":" in x), default=9999)
    hi = max((clock(x) for x in goal.get("arriveby", ["48:00"]) if ":" in x), default=-1)
    return {
        identity(r)
        for r in rows
        if r["departure"] in goal["departure"]
        and r["destination"] in goal["destination"]
        and r["day"] in goal["day"]
        and clock(r["leaveAt"]) >= lo
        and clock(r["arriveBy"]) <= hi
    }


def route_predictions(models, ds):
    samples = [(d["dialogue_id"], i, h, q) for d in ds for i, h, q in decision_turns(d)]
    out = {}
    for name, model in models.items():
        preds = model.predict(
            [tokens(h if name == "history" else (), q) for key, i, h, q in samples]
        )
        for (key, i, h, q), guess in zip(samples, preds):
            out.setdefault((key, i), {"rules": heuristic(h, q)})[name] = str(guess)
    return out


def play(d, pred, schedule, mode="full", record=False):
    key = d["dialogue_id"]
    memory = Memory()
    state = {}
    events = []
    actions = []
    last_hit = False
    active = correct = all_hits = 0
    first_error = ""
    for pos, h, q in decision_turns(d):
        guess = pred[key, pos]
        target, goal = labels(d["turns"][pos])
        action = {
            "oracle_intent": target,
            "rules": guess["rules"],
            "no_context": guess["current"],
        }.get(mode, guess["history"])
        previous = state
        action, state, patch = memory.step(h, q, action, schedule.places, mode)
        hit = exact(state, goal)
        actions.append((target, action))
        if target != "NONE":
            active += 1
            correct += int(hit)
            if not hit and not first_error:
                first_error = "routing" if action == "NONE" else "slot_update"
        last_hit = hit
        all_hits += int(hit)
        if record:
            search = lookup(schedule, state) if action != "NONE" else {}
            search.pop("item", None)
            events.append(
                dict(
                    turn=pos,
                    user=q,
                    prior=h[-1] if h else "",
                    action=action,
                    patch=patch,
                    previous=previous,
                    state=state,
                    observation=search,
                    expected=goal,
                    reference=target,
                    exact=hit,
                )
            )
    summary = dict(
        dialogue=key,
        mode=mode,
        turns=len(actions),
        active=active,
        correct=correct,
        all_hits=all_hits,
        final=int(last_hit),
        first_error=first_error or "none",
    )
    return summary, state, goal, actions, events


def evaluate(ds, models, table, schedule, trace_path):
    pred = route_predictions(models, ds)
    log = []
    intents = {m: [] for m in MODES}
    bookings = []
    goals = {}
    with trace_path.open("w", encoding="utf8") as traces:
        for d in ds:
            key = d["dialogue_id"]
            for m in MODES:
                row, state, goal, actions, steps = play(d, pred, schedule, m, True)
                if key not in goals:
                    goals[key] = allowed(goal, table)
                valid = goals[key]
                reply = lookup(schedule, state)
                row.update(
                    feasible=int(bool(valid)),
                    trip=int(reply.get("trip") in valid),
                    strict_itinerary=int(
                        reply.get("trip") in valid
                        and exact(state, goal, CORE + ("leaveat", "arriveby"))
                    ),
                )
                row["domains"] = len(d["services"])
                row["errors"] = " ".join(k for k in FIELDS if not exact(state, goal, (k,)))
                log.append(row)
                intents[m].extend(actions)
                traces.write(
                    json.dumps(
                        dict(dialogue=key, mode=m, turns=steps, final=row), ensure_ascii=False
                    )
                    + "\n"
                )
                if m == "full" and valid and "bookpeople" in goal:
                    bookings.append((key, {k: v[0] for k, v in goal.items()}, state, valid))
    raw = pd.DataFrame(log)
    metrics = []
    for m, g in raw.groupby("mode", sort=False):
        y, p = zip(*intents[m])
        feasible = g[g.feasible.eq(1)]
        metrics.append(
            dict(
                mode=m,
                n=len(g),
                turns=g.turns.sum(),
                active=g.active.sum(),
                intent_accuracy=np.mean(np.array(y) == np.array(p)),
                macro_f1=f1_score(y, p, average="macro"),
                active_jga=g.correct.sum() / g.active.sum(),
                all_jga=g.all_hits.sum() / g.turns.sum(),
                final_n=g.final.sum(),
                final_rate=g.final.mean(),
                feasible=len(feasible),
                valid_trip=feasible.trip.sum(),
                strict_itinerary=feasible.strict_itinerary.sum(),
            )
        )
    contrasts = []
    for metric in ["final", "strict_itinerary", "trip"]:
        g = raw if metric == "final" else raw[raw.feasible.eq(1)]
        pivot = g.pivot(index="dialogue", columns="mode", values=metric)
        for other in MODES:
            if other == "full":
                continue
            diff = pivot.full - pivot[other]
            contrasts.append(
                dict(
                    metric=metric,
                    against=other,
                    n=len(diff),
                    wins=(diff > 0).sum(),
                    losses=(diff < 0).sum(),
                    **interval(diff, pivot.index),
                )
            )
    return raw, pd.DataFrame(metrics), contrasts, bookings, pred


def grouping(raw):
    rows = []
    for name, mask in [
        ("single", raw.domains.eq(1)),
        ("multi", raw.domains.gt(1)),
        ("up_to_6", raw.turns.le(6)),
        ("7_or_more", raw.turns.gt(6)),
    ]:
        for mode, g in raw[mask].groupby("mode"):
            rows.append(
                dict(
                    segment=name,
                    mode=mode,
                    n=len(g),
                    final_n=g.final.sum(),
                    final_rate=g.final.mean(),
                )
            )
    return rows
