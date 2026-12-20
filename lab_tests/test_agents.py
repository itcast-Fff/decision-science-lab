import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from agent_eval.infer import OUT, eligible
from agent_eval.study import METHODS, answer, match
from lab_utils import ROOT, interval
from report_rag.ask import grounded, search_notes
from report_rag.index import chunks, features, ranks, scores
from report_rag.reader import cells, formula, number, resolve, select_row
from report_rag.study import evaluate

PAGE = dict(
    table=[["sales", "2019", "2018"], ["total", "100", "25"]], pre_text=["One."], post_text=["Two."]
)


class RetrievalTests(unittest.TestCase):
    def test_index_offsets(self):
        ids = [x[0] for x in chunks(PAGE)]
        self.assertEqual(ids, ["table_0", "table_1", "text_0", "text_1"])

    def test_model_does_not_need_gold(self):
        a = features("total sales", PAGE)[1]
        b = features("total sales", {**PAGE, "qa": {"answer": "nonsense"}})[1]
        np.testing.assert_array_equal(a, b)

    def test_missing_gold(self):
        r = evaluate({"a", "b"}, ["c", "a"])
        self.assertEqual((r["recall3"], r["complete3"], r["mrr"]), (0.5, 0, 0.5))

    def test_ties(self):
        np.testing.assert_array_equal(ranks(np.array([0.9, 0.2, 0.9])), [1, 3, 2])

    def test_rank_fusion_is_local(self):
        a = np.array([[2.0, 1.0], [1.0, 2.0]])
        b = np.array([[2.1, 0.1], [0.4, 2.1], [2.5, 2.0]])
        batch = scores(np.vstack([a, b]), {}, [len(a), len(b)])
        expected = np.r_[scores(a, {})["rrf"], scores(b, {})["rrf"]]
        np.testing.assert_array_equal(batch["rrf"], expected)

    def test_page_cluster(self):
        r = interval([1.0, 1.0, -1.0], ["a", "a", "b"])
        self.assertAlmostEqual(r["delta"], 1 / 3)
        self.assertEqual((r["low"], r["high"]), (-1.0, 1.0))

    def test_local_files(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "doc.md").write_text("晚到率的分母为签收量。", encoding="utf8")
            self.assertEqual(search_notes("签收量", d)[0][0], "doc.md#part1")
            self.assertFalse(search_notes("unrelated", d))

    def test_citation_bounds(self):
        class Fake:
            model = type("Model", (), dict(tokenize=lambda self, _: []))()

            def generate(self, *args, **kwargs):
                return "result [8]"

        self.assertIn("回退", grounded(Fake(), "what?", [("doc", "evidence")]))


class ActionTests(unittest.TestCase):
    def test_filter(self):
        q = dict(gold_inds={"table_2": "a"}, program="subtract(100, 25)")
        self.assertTrue(eligible({"qa": q}))
        q["program"] += ", divide(#0, 25)"
        self.assertFalse(eligible({"qa": q}))

    def test_row(self):
        self.assertEqual(select_row(["table_0", "text_3", "table_2"]), "table_2")
        self.assertIsNone(select_row(["text_4"]))

    def test_arithmetic(self):
        f = cells(PAGE, "table_1")
        self.assertEqual(formula(f, "DIV A B"), 4)
        self.assertEqual(formula(f, "AVG A B"), 62.5)
        self.assertEqual(number("$ -1,025 ( 1025 )"), -1025)

    def test_invalid_operands(self):
        for action in ["DIV A X", "ADD B B", "OTHER A B", "bad format"]:
            with self.assertRaises(ValueError):
                formula(cells(PAGE, "table_1"), action)
        self.assertIsNone(answer(PAGE, "change", "table_1", "calculator", "SUB A D")[0])

    def test_year_repair(self):
        f = cells(PAGE, "table_1")
        self.assertEqual(resolve("change 2018 to 2019", f, "SUB B A"), "SUB A B")
        self.assertEqual(resolve("change 2018 to 2019", f, "SUB B D"), "SUB A B")

    def test_match_boundaries(self):
        self.assertTrue(match(0.123456, 0.12346))
        for x in (None, float("nan"), float("inf"), 0.125):
            self.assertFalse(match(x, 0.12346))

    def test_scores(self):
        d = pd.read_csv(OUT / "decisions.csv")
        self.assertEqual(set(d.method), set(METHODS))
        self.assertEqual(len(d), 140 * len(METHODS))
        self.assertTrue((d.grounded == d.hit * d.numeric).all())
        self.assertFalse(d.duplicated(["method", "id"]).any())

    def test_replayed_ablation(self):
        budget = pd.read_csv(OUT / "budget.csv").set_index("threshold")
        methods = pd.read_csv(OUT / "metrics.csv").set_index("method")
        repairs = pd.read_csv(OUT / "repairs.csv")
        self.assertTrue(budget.calls.is_monotonic_increasing)
        self.assertEqual(budget.loc[0.75, "grounded"], methods.loc["routed", "grounded"])
        self.assertEqual(budget.loc[0.75, "calls"], methods.loc["routed", "llm"])
        self.assertEqual(repairs.grounded.iloc[-1], methods.loc["checked", "grounded"])
        self.assertEqual(
            (repairs.won - repairs.lost).sum(),
            methods.loc["checked", "grounded"] - methods.loc["calculator", "grounded"],
        )

    def test_protocol(self):
        df = pd.read_csv(ROOT / "report_rag/results/metrics.csv")
        self.assertTrue((df.recall1 <= df.recall3).all())
        self.assertTrue((df.recall3 <= df.recall5).all())
        self.assertTrue((df.complete3 <= df.recall3).all())
        self.assertTrue(df.questions.eq(883).all())
