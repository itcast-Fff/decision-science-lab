"""A real timetable, a local SQLite ledger and restartable, bounded tool execution."""

import json
import sqlite3
from collections import defaultdict
from decimal import Decimal

from .understand import CORE, FIELDS


def identity(r):
    return "/".join(r[k] for k in ["day", "departure", "destination", "leaveAt", "trainID"])


class Schedule:
    def __init__(self, rows):
        self.routes = defaultdict(list)
        self.places = set()
        for r in rows:
            self.routes[tuple(r[k] for k in CORE)].append(r)
            self.places.update((r["departure"], r["destination"]))
        self.places = frozenset(self.places)
        for trips in self.routes.values():
            trips.sort(key=lambda r: (r["leaveAt"], r["arriveBy"], r["trainID"]))

    def find(self, state):
        route = tuple(state.get(k) for k in CORE)
        return [
            r
            for r in self.routes.get(route, ())
            if r["leaveAt"] >= state.get("leaveat", "00:00")
            and r["arriveBy"] <= state.get("arriveby", "99:99")
        ]


def lookup(schedule, state):
    missing = [k for k in CORE if not state.get(k)]
    if missing:
        return {"status": "clarify", "missing": missing, "matches": 0}
    rows = schedule.find(state)
    if not rows:
        return {"status": "empty", "matches": 0}
    chosen = rows[-1] if "arriveby" in state and "leaveat" not in state else rows[0]
    return {"status": "found", "matches": len(rows), "trip": identity(chosen), "item": chosen}


def quote(choice, n):
    return {
        "trip": choice["trip"],
        "pax": n,
        "pence": int(Decimal(choice["item"]["price"].split()[0]) * 100) * int(n),
    }


def to_json(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


class Ledger:
    """Persistent per-operation journal. Each tool write is a separate transaction."""

    def __init__(self, filename=":memory:"):
        self.db = sqlite3.connect(filename)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS receipts (
            id INTEGER PRIMARY KEY, request TEXT NOT NULL, token TEXT UNIQUE, payload TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS receipts_request ON receipts(request);
        CREATE TABLE IF NOT EXISTS journal(request TEXT PRIMARY KEY, state TEXT NOT NULL);
        """)

    def close(self):
        self.db.close()

    def issue(self, rid, payload, deduplicate=True):
        token = rid if deduplicate else None
        with self.db:
            result = self.db.execute(
                "INSERT OR IGNORE INTO receipts(request,token,payload) VALUES(?,?,?)",
                (rid, token, to_json(payload)),
            )
            if result.rowcount:
                return result.lastrowid
            key, value = self.db.execute(
                "SELECT id,payload FROM receipts WHERE token=?", (rid,)
            ).fetchone()
            if json.loads(value) != payload:
                raise ValueError("Conflicting payload")
            return key

    def receipts(self, rid):
        return [
            (idx, json.loads(v))
            for idx, v in self.db.execute(
                "SELECT id,payload FROM receipts WHERE request=? ORDER BY id", (rid,)
            )
        ]

    def load(self, rid):
        row = self.db.execute("SELECT state FROM journal WHERE request=?", (rid,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, rid, s):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO journal VALUES(?,?)", (rid, to_json(s)))


FAULTS = ("clean", "timeout", "expired", "lost_ack", "stale_read", "restart", "denied", "outage")
POLICIES = ("stop", "blind", "no_replan", "no_check", "no_key", "full")


def next_action(s):
    if s.get("uncertain"):
        return "reconcile"
    if "match" not in s:
        return "search"
    if "price" not in s:
        return "quote"
    if not s.get("receipt"):
        return "reserve"
    return "verify"


def execute(
    schedule,
    ledger,
    rid,
    params,
    fault="clean",
    policy="full",
    approved=False,
    budget=9,
    propose=None,
    confirm_price=None,
):
    """Resume the same request after a crash. Local simulation only, no external booking."""
    if fault not in FAULTS or policy not in POLICIES:
        raise ValueError("Unknown scenario")
    params = {k: params[k] for k in FIELDS if k in params}
    journal = ledger.load(rid)
    if journal:
        if (journal["params"], journal["fault"], journal["policy"]) != (params, fault, policy):
            raise ValueError("Request already bound to other inputs")
        if journal["status"] in ("done", "blocked", "failed", "exhausted", "clarify", "empty"):
            return journal
        s = journal
        if s.get("uncertain") and s["trace"][-1]["result"] == "pending":
            s["used"] = True
    else:
        s = dict(params=params, fault=fault, policy=policy, trace=[], status="running", used=False)

    def stop(status):
        s["status"] = status
        ledger.save(rid, s)
        return s

    if not str(params.get("bookpeople", "")).isdigit() or not 1 <= int(params["bookpeople"]) <= 10:
        return stop("clarify")
    s["status"] = "running"
    while len(s["trace"]) < budget:
        op = next_action(s)
        if op in ("reserve", "reconcile") and not approved:
            return stop("awaiting_confirmation")
        event = dict(step=len(s["trace"]) + 1, tool=op, result="ok")
        if propose is not None:
            guess = propose(s)
            event.update(proposed=guess, overridden=guess != op)
        s["trace"].append(event)
        if op == "search":
            event["args"] = params
            if fault == "outage" or (fault == "timeout" and not s["used"]):
                event["result"] = "timeout"
                s["used"] = True
                if policy == "stop":
                    return stop("failed")
                if sum(e["tool"] == "search" for e in s["trace"]) >= 3:
                    return stop("exhausted")
                continue
            found = lookup(schedule, params)
            event["matches"] = found["matches"]
            if found["status"] != "found":
                event["result"] = found["status"]
                return stop(found["status"])
            s["match"] = found
            event["selected"] = found["trip"]
        elif op == "quote":
            s["price"] = quote(s["match"], params["bookpeople"])
            event["args"] = s["price"]
        elif op == "reserve":
            event["args"] = s["price"]
            if confirm_price is not None and s["price"] != confirm_price:
                event["result"] = "quote_changed"
                return stop("blocked")
            if fault == "denied":
                event["result"] = "denied"
                return stop("blocked")
            if fault == "expired":
                if sum(e["tool"] == "quote" for e in s["trace"]) < 2:
                    event["result"] = "expired"
                    if policy in ("stop", "no_replan"):
                        return stop("failed")
                    if policy != "blind":
                        del s["price"]
                    continue
            # Mark an uncertain write before committing. Recovery can query by request key.
            s["uncertain"] = True
            event["result"] = "pending"
            ledger.save(rid, s)
            receipt = ledger.issue(rid, s["price"], policy not in ("blind", "no_key"))
            if fault in ("lost_ack", "stale_read", "restart") and not s["used"]:
                if fault == "restart":
                    # The receipt is committed but the journal still records a pending operation.
                    return {**s, "status": "interrupted"}
                s["used"] = True
                event["result"] = "unknown"
                if policy == "stop":
                    return stop("failed")
                if policy in ("blind", "no_check"):
                    s["uncertain"] = False
            else:
                s["receipt"] = receipt
                s["uncertain"] = False
                event["result"] = "committed"
        elif op == "reconcile":
            if policy == "stop":
                return stop("failed")
            if policy in ("blind", "no_check"):
                event["result"] = "skipped"
            else:
                rows = ledger.receipts(rid)
                if fault == "stale_read" and sum(e["tool"] == "reconcile" for e in s["trace"]) == 1:
                    rows = []
                if rows:
                    s["receipt"] = rows[0][0]
                    event["result"] = "found"
                else:
                    event["result"] = "not_visible"
            s["uncertain"] = False
        elif op == "verify":
            rows = ledger.receipts(rid)
            event["count"] = len(rows)
            if rows != [(s["receipt"], s["price"])]:
                event["result"] = "mismatch"
                return stop("failed")
            return stop("done")
    return stop("exhausted")
