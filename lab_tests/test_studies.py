import json
import sqlite3
import unittest

import numpy as np
import pandas as pd

from experiment_lab.study import adjust, contrast, holm, null_replay, plan, ratio_values
from field_agent.agent import breakdown, previous, run, sql
from field_agent.router import replay
from lab_utils import ROOT
from workbench import design, route


class TrialTests(unittest.TestCase):
    def test_power(self):
        self.assertEqual(plan(0.1, 0.01), 14751)
        self.assertGreater(plan(0.1, 0.005), plan(0.1, 0.01))
        self.assertGreater(design({"looks": "4"})["n"], 14751)

    def test_invalid_effect(self):
        for d in (0, 0.97, -0.2):
            with self.assertRaises(ValueError):
                plan(0.1, d)

    def test_holm_order(self):
        np.testing.assert_allclose(holm([0.02, 0.5, 0.001, 0.021]), [0.06, 0.5, 0.004, 0.06])

    def test_ratio_delta_estimate(self):
        x = ratio_values(np.array([2.0, 0.0, 6.0]), np.array([1, 0, 1]))
        self.assertAlmostEqual(x.mean(), 4.0)
        with self.assertRaises(ValueError):
            ratio_values(np.zeros(3), np.zeros(3))

    def test_adjust_for_preperiod(self):
        arm = np.array([0, 0, 1, 1])
        x = np.array([[0.0], [1.0], [1.0], [2.0]])
        y = 3 * x + arm[:, None]
        v = adjust(y, x, arm)
        self.assertAlmostEqual(contrast(v[:2], v[2:])["effect"], 1.0)
        self.assertAlmostEqual(v.mean(), y.mean())

    def test_monitoring(self):
        x = null_replay(np.arange(4000) % 2)
        self.assertGreaterEqual(x[1]["reject"], x[0]["reject"])
        self.assertLessEqual(x[2]["reject"], x[1]["reject"])

    def test_reference_readout(self):
        f = ROOT / "experiment_lab/results"
        info = json.loads((f / "design.json").read_text())
        self.assertEqual(sum(info["allocation"].values()), 64000)
        d = pd.read_csv(f / "results.csv")
        self.assertTrue((d.holm_p >= d.p - 1e-12).all())
        self.assertEqual(len(d), 18)


class OrderTests(unittest.TestCase):
    def test_year_rollover(self):
        self.assertEqual(previous("2018-01"), "2017-12")

    def test_scope(self):
        for q in [
            "2018年3月利润",
            "2018年3月订单数和取消率",
            "2018年4月商家电话",
            "2017年1月晚到率环比",
            "2018年2月信用卡订单数",
            "2018年10月订单量",
            "2018年3月SP州晚到率分解",
        ]:
            with self.assertRaises(sql.Clarify):
                run(q)

    def test_sql_is_read_only(self):
        db = sql.connect()
        self.addCleanup(db.close)
        with self.assertRaises(sqlite3.OperationalError):
            db.execute("UPDATE cube SET orders=0")

    def test_explanation_conservation(self):
        for label in ("取消率", "准时率", "晚到率"):
            r = run("2018年3月" + label + "按州拆解")
            self.assertEqual(len(r["calls"]), 4)
            self.assertAlmostEqual(r["mix"] + r["within"], r["delta"])
            self.assertAlmostEqual(r["delta"], r["current"] - r["previous"])

    def test_new_state_goes_to_mix(self):
        old = [dict(bucket="A", orders=20, value=10)]
        now = [dict(bucket="A", orders=10, value=10), dict(bucket="B", orders=10, value=20)]
        pieces = breakdown(old, now, "orders")
        self.assertEqual(sum(r["within"] for r in pieces), 0)
        self.assertEqual(sum(r["mix"] for r in pieces), 5)

    def test_weighted_ratio(self):
        r = run("2018年3月晚到率")
        self.assertAlmostEqual(r["current"], 100 * 1328 / 7003)
        self.assertEqual(r["delivered"], 7003)

    def test_exact_replay_key(self):
        infer = replay()
        self.assertEqual(infer("未知指标"), "X")
        self.assertEqual(run("2018年3月有多少笔送晚了", infer)["current"], 1328)

    def test_http_route_values(self):
        data = route("/query", {"q": "2018年3月SP州晚到率"}, replay())
        self.assertEqual(data["orders"], 3037)
        self.assertAlmostEqual(data["current"], 100 * 280 / 2971)

    def test_raw_cube_reconciled(self):
        d = pd.read_csv(ROOT / "delivery_risk/results/changes.csv")
        self.assertEqual(len(d), 18)
        self.assertLess(d.reconciliation.max(), 1e-8)
