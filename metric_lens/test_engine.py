import sqlite3
import unittest
from contextlib import closing

from app import Assistant
from engine import Clarify, Plan, Scope, compile_sql, connect, execute, plan_for
from evaluate import OUT, load_csv, score


class EngineTests(unittest.TestCase):
    def test_period_and_group(self):
        p = plan_for("2018年第二季度每月SP州晚到率")
        self.assertEqual(p, Plan("3M", Scope("2018-04", "2018-06", "SP")))
        p = plan_for("2017年销售额前5个州")
        self.assertEqual(p, Plan("7S", Scope("2017-01", "2017-12", "", 5)))

    def test_out_of_scope(self):
        for q in [
            "2018年全年下单量",
            "2017年2月1日客单价",
            "2017年利润",
            "2017年SP州RJ州的订单量",
            "2017年每月各州取消率",
            "2017年按周看订单数",
            "2017年ZZ州订单量",
            "2017年排名前0个州的销售额",
        ]:
            with self.subTest(q=q), self.assertRaises(Clarify):
                plan_for(q)

    def test_readonly_and_parameters(self):
        with closing(connect()) as db:
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("UPDATE cube SET orders=0")
            plan = Plan("0T", Scope("2017-01", "2017-12", "invalid-state"))
            sql, params = compile_sql(plan)
            self.assertNotIn("invalid-state", sql)
            self.assertIn("invalid-state", params)
            self.assertEqual(execute(db, plan)["rows"], [])
            with self.assertRaises(Clarify):
                compile_sql(Plan("invalid", plan.scope))

    def test_weighted_rate(self):
        with closing(connect()) as db:
            rates = execute(db, plan_for("2018年上半年晚到率"))["rows"]
            self.assertEqual(len(rates), 1)
            self.assertAlmostEqual(
                rates[0]["value"],
                100
                * (403 + 926 + 1328 + 306 + 443 + 71)
                / (7069 + 6555 + 7003 + 6798 + 6749 + 6096),
            )

    def test_dimension_is_stable_on_paraphrases(self):
        with closing(connect()) as db:
            plan = plan_for("2017年每月有多少包裹最终交到了客户手里", lambda q: "1")
            self.assertEqual(plan.code, "1M")
            self.assertEqual(len(execute(db, plan)["rows"]), 12)

    def test_replay_labels_source(self):
        bot = Assistant()
        self.addCleanup(bot.db.close)
        self.assertIn("已录制", bot.ask("2018年上半年每月有多少笔送晚了")["source"])
        self.assertEqual(bot.ask("2018年6月取消率")["source"], "指标词典")
        self.assertIn("clarify", bot.ask("2017年做点分析"))

    def test_sql_against_reference_and_published_scores(self):
        with closing(connect()) as db:
            for suite in ("questions", "challenge"):
                expected = [r for r in load_csv(OUT / "scores.csv") if r["suite"] == suite]
                actual, details = score(db, suite)
                self.assertEqual([{k: str(v) for k, v in r.items()} for r in actual], expected)
                self.assertTrue(
                    all(
                        r["passed"]
                        for r in details
                        if r["method"] == "checked" and r["gold"] == "X"
                    )
                )


if __name__ == "__main__":
    unittest.main()
