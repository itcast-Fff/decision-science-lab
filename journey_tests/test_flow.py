import tempfile
import unittest
from pathlib import Path

from field_agent.followup import Orders, month_after, sql
from journey.app import Session
from journey.intent import decision_turns
from journey.replay import allowed, canonical, exact
from journey.tools import Ledger, Schedule, execute, identity, lookup, quote
from journey.understand import Memory

PARAMS = dict(
    departure="norwich", destination="cambridge", day="monday", arriveby="18:00", bookpeople="2"
)
ROW = dict(
    departure="norwich",
    destination="cambridge",
    day="monday",
    leaveAt="16:16",
    arriveBy="17:35",
    price="17.60 pounds",
    trainID="TR0192",
)
ROWS = [
    ROW,
    dict(ROW, day="tuesday"),
    dict(ROW, trainID="TR0200", arriveBy="19:00", leaveAt="18:33"),
]


class Tools(unittest.TestCase):
    def setUp(self):
        self.table = Schedule(ROWS)
        self.db = Ledger()
        self.addCleanup(self.db.close)

    def apply(self, fault="clean", strategy="full", **kwargs):
        return execute(self.table, self.db, "r", PARAMS, fault, strategy, True, **kwargs)

    def test_confirmation_required(self):
        self.assertEqual(
            execute(self.table, self.db, "r", PARAMS)["status"], "awaiting_confirmation"
        )
        self.assertEqual(self.db.receipts("r"), [])
        self.assertEqual(self.apply()["status"], "done")

    def test_stale_quote_does_not_write(self):
        self.assertEqual(self.apply(confirm_price={})["status"], "blocked")
        self.assertFalse(self.db.receipts("r"))

    def test_duplicates_and_payload_binding(self):
        a = self.apply()
        self.assertEqual(self.apply(), a)
        self.assertEqual(len(self.db.receipts("r")), 1)
        with self.assertRaises(ValueError):
            execute(self.table, self.db, "r", {**PARAMS, "bookpeople": "3"}, approved=True)
        with self.assertRaises(ValueError):
            self.db.issue("r", {"pax": "3"})

    def test_stale_read(self):
        s = self.apply("stale_read")
        self.assertEqual(
            [j["tool"] for j in s["trace"]],
            ["search", "quote", "reserve", "reconcile", "reserve", "verify"],
        )
        self.assertEqual(len(self.db.receipts("r")), 1)

    def test_no_key(self):
        self.assertEqual(self.apply("stale_read", "no_key")["status"], "failed")
        self.assertEqual(len(self.db.receipts("r")), 2)

    def test_reconciliation(self):
        s = self.apply("lost_ack")
        self.assertEqual(s["status"], "done")
        self.assertEqual(sum(e["tool"] == "reserve" for e in s["trace"]), 1)

    def test_refresh(self):
        s = self.apply("expired")
        self.assertEqual(s["status"], "done")
        self.assertEqual(sum(e["tool"] == "quote" for e in s["trace"]), 2)

    def test_ablate_refresh(self):
        self.assertEqual(self.apply("expired", "no_replan")["status"], "failed")
        self.assertFalse(self.db.receipts("r"))

    def test_deadline(self):
        s = self.apply("outage")
        self.assertEqual((len(s["trace"]), s["status"]), (3, "exhausted"))
        self.assertFalse(self.db.receipts("r"))

    def test_denial(self):
        self.assertEqual(self.apply("denied")["status"], "blocked")
        self.assertFalse(self.db.receipts("r"))

    def test_timeout(self):
        self.assertEqual(self.apply("timeout")["status"], "done")

    def test_budget(self):
        self.assertEqual(self.apply("timeout", budget=2)["status"], "exhausted")
        self.assertFalse(self.db.receipts("r"))

    def test_reopen_sqlite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "test.sqlite")
            db = Ledger(path)
            self.assertEqual(
                execute(self.table, db, "abc", PARAMS, "restart", approved=True)["status"],
                "interrupted",
            )
            db.close()
            db = Ledger(path)
            try:
                self.assertEqual(
                    execute(self.table, db, "abc", PARAMS, "restart", approved=True)["status"],
                    "done",
                )
                self.assertEqual(len(db.receipts("abc")), 1)
            finally:
                db.close()

    def test_guard_blocks_bad_order(self):
        result = self.apply("lost_ack", propose=lambda s: "reserve")
        self.assertEqual(result["status"], "done")
        self.assertEqual(sum(e["overridden"] for e in result["trace"]), 4)

    def test_empty_and_missing(self):
        self.assertEqual(lookup(self.table, {})["status"], "clarify")
        self.assertEqual(lookup(self.table, dict(PARAMS, day="sunday"))["status"], "empty")
        self.assertEqual(lookup(self.table, dict(PARAMS, leaveat="17:01"))["status"], "empty")

    def test_station_constraints(self):
        p = dict(PARAMS, leaveat="16:16", arriveby="17:35")
        expected = allowed({k: [v] for k, v in p.items()}, ROWS)
        self.assertEqual(expected, {identity(ROW)})
        self.assertEqual(expected, {identity(r) for r in self.table.find(p)})
        self.assertNotEqual(identity(ROWS[0]), identity(ROWS[1]))
        self.assertEqual(quote(lookup(self.table, p), "2")["pence"], 3520)

    def test_no_cross_session(self):
        a = Session(lambda h, q: "find_train", self.table, self.db)
        b = Session(lambda h, q: "find_train", self.table, self.db)
        rid = a.speak("A train from Norwich to Cambridge on Monday for two people.", "clean")[
            "request"
        ]
        with self.assertRaises(ValueError):
            b.confirm(rid)
        a.speak("Actually three tickets.", "clean")
        with self.assertRaises(ValueError):
            a.confirm(rid)
        self.assertEqual(b.memory.state, {})


class Dialogues(unittest.TestCase):
    def test_history_is_past_only(self):
        t = [
            dict(speaker=role, utterance=str(i), turn_id=i, frames=["private"])
            for i, role in enumerate(["USER", "SYSTEM", "USER", "SYSTEM", "USER"])
        ]
        self.assertEqual(
            list(decision_turns(dict(turns=t))),
            [(0, (), "0"), (2, ("0", "1"), "2"), (4, ("2", "3"), "4")],
        )

    def test_state_corrections(self):
        m = Memory()
        for q in [
            "Train from Norwich to Cambridge",
            "on Monday before 18:00",
            "3 tickets",
            "Actually 2 tickets",
        ]:
            m.step((), q, "find_train", Schedule(ROWS).places)
        self.assertEqual(m.state, PARAMS)
        m.step(
            (), "I need a restaurant on friday for 7 people", "book_train", Schedule(ROWS).places
        )
        self.assertEqual(m.state, PARAMS)

    def test_field_carry(self):
        m = Memory()
        m.step((), "A hotel for 3 people on Monday", "NONE", Schedule(ROWS).places)
        m.step(
            (),
            "Train to Cambridge from Norwich on the same day for the same number of people",
            "find_train",
            Schedule(ROWS).places,
        )
        self.assertEqual(m.state["day"], "monday")
        self.assertEqual(m.state["bookpeople"], "3")

    def test_aliases(self):
        self.assertEqual(canonical("5:45 pm", "train-leaveat"), "17:45")
        self.assertEqual(canonical("0930", "train-leaveat"), "09:30")
        self.assertTrue(exact({"day": "monday"}, {"day": ["monday", "tuesday"]}))
        self.assertFalse(exact(PARAMS, {"day": ["monday"]}))

    def test_order_reference(self):
        s = Orders()
        s.ask("2018年3月晚到率")
        self.assertAlmostEqual(s.ask("按州拆解")["delta"], 4.836680542)
        self.assertEqual(s.ask("贡献最大的州呢")["state"], "MG")
        self.assertEqual(s.ask("换成下个月")["month"], "2018-04")
        self.assertEqual(s.ask("全国取消率环比")["state"], "")

    def test_order_invalid_turn(self):
        s = Orders()
        s.ask("2018年3月晚到率")
        with self.assertRaises(sql.Clarify):
            s.ask("按用户退款率")
        self.assertEqual(s.ask("下个月")["month"], "2018-04")
        self.assertEqual(month_after("2017-12"), "2018-01")

    def test_reference_requires_explanation(self):
        s = Orders()
        s.ask("2018年3月晚到率")
        with self.assertRaises(sql.Clarify):
            s.ask("贡献最大的州呢")
