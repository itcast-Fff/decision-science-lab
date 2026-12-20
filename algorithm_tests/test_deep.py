"""Tiny constructed counterexamples for the sequence and multi-task models."""

import json
import unittest

import numpy as np
import pandas as pd
import torch

from common import ROOT
from cpu_lab import configure
from experiments.shared import SEEDS, tensors
from recommender.challengers import by_user, recent_affinity
from recommender.experts import CGC, MultiTask, objective
from recommender.sequence import SASRec, histories
from sponsored_search.interest import DIN, previous, sequence_features


def setUpModule():
    configure()


class VideoSequenceTests(unittest.TestCase):
    def test_ties_click_filter_and_truncation(self):
        df = pd.DataFrame(
            dict(
                user_id=[1, 1, 1, 1, 1],
                video_id=[5, 4, 3, 2, 7],
                time_ms=[3, 2, 2, 1, 4],
                is_click=[1, 1, 1, 1, 0],
            )
        )
        seq, audit = histories(df, 3, 2)
        self.assertEqual(seq.tolist(), [[0, 0], [4, 6], [0, 0]])
        self.assertEqual((audit["transitions"], audit["tied_removed"]), (1, 1))

    def test_future_does_not_change_prefix(self):
        net = SASRec(np.arange(6)).eval()
        x = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
        h = net(x)
        torch.testing.assert_close(h[0, :2], h[1, :2])
        self.assertFalse(torch.allclose(h[0, -1], h[1, -1]))

    def test_right_padding_and_empty_history(self):
        net = SASRec(np.arange(3)).eval()
        out = net(torch.tensor([[2, 0, 0], [0, 0, 0]]))
        torch.testing.assert_close(out[0, 0], net(torch.tensor([[2]]))[0, 0])
        self.assertEqual(out[:, 1:].count_nonzero().item() + out[1].count_nonzero().item(), 0)

    def test_position_disabled(self):
        net = SASRec(np.arange(4), position=False).eval()
        seq = torch.tensor([[1, 2, 3]])
        before = net(seq)
        with torch.no_grad():
            net.pos.weight.fill_(99)
        torch.testing.assert_close(net(seq), before)

    def test_recent_counts_ignore_padding(self):
        seq = np.array([[2, 1, 2, 0], [0, 0, 0, 0]])
        rows = np.array([[0, 1], [1, 1]])
        np.testing.assert_allclose(recent_affinity(seq, np.arange(2), rows), [2.5 / 4, 0.5])

    def test_tied_scores_and_full_pool_denominator(self):
        rows = np.zeros((20, 4))
        rows[[0, 5], 2] = 1
        r = by_user(rows, np.array([3, 0]), np.ones(20))
        self.assertAlmostEqual(r[0, 0], 1 / (1 + 1 / np.log2(3) + 0.5))
        np.testing.assert_allclose(r[0, 1:], [0.2, 1 / 3])
        self.assertTrue(np.isnan(r[1, 0]) and np.isnan(r[1, 2]))
        self.assertEqual(r[1, 1], 0)


class ExpertTests(unittest.TestCase):
    def test_shared_and_task_specific_gates(self):
        x = torch.randn(6, 3)
        for kind in ("common_gate", "mmoe"):
            _, (a, b) = MultiTask(3, kind)(x, True)
            self.assertEqual(torch.allclose(a, b), kind == "common_gate")
            torch.testing.assert_close(a.sum(1), torch.ones(6))

    def test_private_experts_stay_in_their_task(self):
        layer = CGC(4, 8)
        x = torch.randn(3, 4)
        old, w = layer([x, x, x])
        new, _ = layer([x, 2 * x, x])
        self.assertEqual([k.shape[1] for k in w], [4, 4, 6])
        torch.testing.assert_close(old[0], new[0])
        self.assertFalse(torch.allclose(old[2], new[2]))

    def test_ple_routes_gradient_through_shared_gate(self):
        model = MultiTask(4, "ple")
        logits = model(torch.randn(5, 4))
        self.assertEqual(tuple(logits.shape), (5, 2))
        logits[:, 0].sum().backward()
        self.assertGreater(model.first.gates[2].weight.grad.abs().sum().item(), 0)
        self.assertIsNone(MultiTask(4, "cgc").second)

    def test_auxiliary_weight_and_single_task(self):
        z = torch.zeros(5, 2)
        self.assertAlmostEqual(objective(z, z).item(), 1.35 * np.log(2), places=6)
        self.assertAlmostEqual(objective(z[:, :1], z).item(), np.log(2), places=6)

    def test_train_only_scaling(self):
        r = tensors(np.array([[0.0], [2.0], [1000.0]]), 2)
        torch.testing.assert_close(r.flatten(), torch.tensor([-1.0, 1.0, 6.0]))


class ClickSequenceTests(unittest.TestCase):
    def test_strict_time_and_user_in_unsorted_frame(self):
        df = pd.DataFrame(dict(user=[1, 2, 1, 1, 1], ts=[1, 1, 3, 2, 2], context=[1, 2, 3, 5, 4]))
        h = previous(df, 3)
        np.testing.assert_array_equal(h, [[0, 0, 0], [0, 0, 0], [4, 5, 1], [1, 0, 0], [1, 0, 0]])

    def test_bounded_window_and_no_lookahead(self):
        df = pd.DataFrame(dict(user=[1] * 4, ts=[1, 1802, 1803, 1804], context=[1, 2, 3, 4]))
        for key in ["item", "shop", "query", "category", "brand", "price"]:
            df[key] = [1, 1, 1, 2]
        hist = previous(df, 2)
        np.testing.assert_array_equal(hist[-1], [3, 2])
        z = sequence_features(df, hist)
        self.assertEqual(z.item_recent.tolist(), [0, 0, 1, 0])
        self.assertEqual(z.price_delta.tolist(), [0, 0, 0, 1])

    def test_empty_history_zero_and_masked_padding(self):
        q, h = torch.randn(2, 4), torch.randn(2, 3, 4)
        mask = torch.tensor([[True, False, False], [False, False, False]])
        for kind in ("din", "mean", "agnostic"):
            model = DIN(20, 1, kind, 0.02)
            z = model.pool(q, h, mask)
            torch.testing.assert_close(z, model.pool(q, h[:, :1], mask[:, :1]))
            self.assertEqual(z[1].abs().sum().item(), 0)

    def test_target_conditioning_only_in_din_activation(self):
        q, h = torch.randn(2, 4), torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        for kind in ("din", "mean", "agnostic"):
            model = DIN(20, 1, kind, 0.02)
            same = torch.allclose(model.pool(q, h, mask), model.pool(-q, h, mask))
            self.assertEqual(same, kind != "din")

    def test_short_din_ignores_third_event(self):
        ids = torch.ones(1, 10, dtype=torch.long)
        table = torch.arange(16).view(4, 4)
        net = DIN(20, 2, "din2", 0.02).eval()
        x = torch.ones(1, 2)
        torch.testing.assert_close(
            net(ids, x, torch.tensor([[1, 2, 3]]), table),
            net(ids, x, torch.tensor([[1, 2, 1]]), table),
        )


class PublishedReports(unittest.TestCase):
    def test_selection_from_validation_and_seed_counts(self):
        for task, metric, selection in [
            ("recommender", "val_ndcg5", "idxmax"),
            ("sponsored_search", "valid", "idxmin"),
        ]:
            d = ROOT / task / "experiments"
            audit = json.loads((d / "protocol.json").read_text())
            rows = pd.read_csv(d / "per_seed.csv")
            for _, g in rows.groupby("model"):
                self.assertEqual(sorted(g.seed), list(SEEDS))
            scores = rows.groupby("model")[metric].mean()
            self.assertEqual(getattr(scores, selection)(), audit["selected_by_validation"])

    def test_old_pipelines_recovered(self):
        for task, file, old, new, metric in [
            ("recommender", "policies", "rank", "base", "ndcg5"),
            ("sponsored_search", "models", "calibrated", "old_blend", "logloss"),
        ]:
            base = ROOT / task
            ref = pd.read_csv(base / "results" / (file + ".csv")).set_index("method")
            report = pd.read_csv(base / "experiments" / "metrics.csv").set_index("model")
            self.assertAlmostEqual(ref.loc[old, metric], report.loc[new, metric], places=6)

    def test_segment_bookkeeping(self):
        for name, col, total in [("recommender", "users", 8356), ("sponsored_search", "n", 57418)]:
            frame = pd.read_csv(ROOT / name / "experiments" / "history.csv")
            self.assertTrue(frame.groupby("model")[col].sum().eq(total).all())


if __name__ == "__main__":
    unittest.main()
