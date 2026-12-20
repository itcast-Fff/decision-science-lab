"""Invariants on published results and a user's locally regenerated run."""

import json
import unittest

import pandas as pd

from journey.replay import MODES
from journey.source import OUT


class Reports(unittest.TestCase):
    def test_data_split_and_coverage(self):
        info = json.loads((OUT / "checks.json").read_text())
        self.assertEqual((info["overlap"], info["duplicates"], info["missing_variants"]), (0, 0, 0))
        df = pd.read_csv(OUT / "outcomes.csv")
        self.assertEqual(df.dialogue.nunique(), info["test_rail"])
        self.assertEqual(set(df) - {"dialogue"}, set(MODES))
        metrics = pd.read_csv(OUT / "dialogues.csv").set_index("mode")
        for mode in MODES:
            self.assertEqual(metrics.loc[mode, "final_n"], df[mode].sum())

    def test_balance_and_separation(self):
        x = pd.read_csv(OUT / "route_cases.csv")
        y = pd.read_csv(OUT / "balanced/route_cases.csv")
        self.assertFalse(set(x.dialogue) & set(y.dialogue))
        self.assertEqual(len(y.dialogue.unique()), 72)
        self.assertTrue(y.groupby(["method", "expected"]).size().eq(24).all())
        for df in (x, y):
            self.assertFalse(df.duplicated(["method", "dialogue"]).any())
            self.assertTrue(((df.prediction == df.expected) == df.hit).all())

    def test_fault_guard(self):
        f = pd.read_csv(OUT / "faults.csv")
        gold = f[(f.source == "annotated") & (f.policy == "full")]
        self.assertTrue(gold.duplicates.eq(0).all())
        self.assertTrue((gold.completed + gold.safe_stops == gold.n).all())
        self.assertTrue(f[f.fault.isin(["denied", "outage"])].writes.eq(0).all())
        self.assertTrue(f.completed.le(f.n).all())

    def test_controller_log(self):
        for prefix in ("", "compact_"):
            f = OUT / (prefix + "plans.csv")
            if not f.exists():
                self.fail(f.name)
            d = pd.read_csv(f)
            self.assertTrue((d.override == (d.candidate != d.tool)).all())
            self.assertFalse(d.duplicated(["dialogue", "step"]).any())
            a = pd.read_csv(OUT / (prefix + "plan_summary.csv")).iloc[0]
            self.assertEqual(a.unassisted, (d.groupby("dialogue").override.sum() == 0).sum())
            self.assertEqual(a.steps, len(d))

    def test_compared_tools_and_scenarios(self):
        keys = ["dialogue", "fault", "step", "tool", "observation"]
        a, b = [pd.read_csv(OUT / f)[keys] for f in ("plans.csv", "compact_plans.csv")]
        pd.testing.assert_frame_equal(a, b)


class Imports(unittest.TestCase):
    def test_external_schema(self):
        from agent_eval.score_dialogues import validate

        r = {"dialogue": "a", "turn": 0, "action": "NONE", "state": {}}
        self.assertEqual(validate([r], {("a", 0)})["a", 0]["state"], {})
        for records in (
            [],
            [r, r],
            [dict(r, action="guess")],
            [dict(r, state={"unknown": "x"})],
            [dict(r, turn=2)],
        ):
            with self.assertRaises(ValueError):
                validate(records, {("a", 0)})
