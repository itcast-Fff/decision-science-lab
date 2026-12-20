import unittest

import numpy as np
import pandas as pd
from backtest import add_history, cohort, select
from prepare import CACHE, OUT, aggregate


class TemporalTests(unittest.TestCase):
    def test_midnight(self):
        d = pd.DataFrame(
            {
                "order_id": ["a", "b", "c"],
                "state": "SP",
                "origin": "RJ",
                "items": 1,
                "purchased": pd.Timestamp("2018-02-01"),
                "approved": pd.Timestamp("2018-02-02"),
                "due": pd.Timestamp("2018-02-05"),
                "received": pd.to_datetime(["2018-02-05 23:59", "2018-02-06 00:00", None]),
            }
        )
        result = cohort(d)
        self.assertEqual(result.miss.tolist(), [0, 1, 1])
        self.assertTrue((result.available == pd.Timestamp("2018-02-06")).all())

    def test_no_future_or_expired_outcomes(self):
        d = pd.DataFrame(
            {
                "day": pd.date_range("2018-01-01", periods=6),
                "available": pd.to_datetime(
                    [
                        "2018-01-03",
                        "2018-01-03",
                        "2018-01-05",
                        "2018-01-06",
                        "2018-01-09",
                        "2018-01-10",
                    ]
                ),
                "shop": list("aaaaba"),
                "miss": [1, 0, 0, 1, 0, 0],
            }
        )
        add_history(d, "shop", days=3)
        self.assertEqual(d.shop_n.tolist(), [0, 0, 2, 2, 0, 2])
        before = d.shop_risk.copy()
        d.loc[3:, "miss"] = 0
        add_history(d, "shop", days=3)
        np.testing.assert_allclose(before.iloc[:5], d.shop_risk.iloc[:5])
        self.assertLess(d.shop_risk.iloc[-1], before.iloc[-1])

    def test_budget_resets_each_day(self):
        d = pd.DataFrame(
            {"day": [1] * 11 + [2], "order_id": list(range(12)), "risk": 1.0, "miss": 0}
        )
        shuffled = d.sample(frac=1, random_state=5)
        self.assertEqual(set(shuffled.loc[select(shuffled, "risk", 10)].order_id), {0, 1, 11})

    def test_published_numbers(self):
        d = pd.read_csv(OUT / "capacity.csv").query("budget == 10")
        self.assertEqual(d["flags"].nunique(), 1)
        self.assertTrue((d.hits <= d["flags"]).all())
        monthly = pd.read_csv(OUT / "monthly_scores.csv")
        for model in d.model:
            x = monthly.loc[monthly.model == model]
            self.assertEqual(x.hits.sum(), d.loc[d.model == model, "hits"].item())
            self.assertTrue((x.train_n.diff().dropna() > 0).all())

    @unittest.skipUnless((CACHE / "orders.pkl").exists(), "run prepare.py first")
    def test_cube_and_history_against_raw_rows(self):
        raw = pd.read_pickle(CACHE / "orders.pkl")
        pd.testing.assert_frame_equal(aggregate(raw), pd.read_csv(OUT / "monthly.csv"))
        d = cohort(raw)
        add_history(d, "state")
        for i in range(0, len(d), 4321):
            r = d.iloc[i]
            window = (d.available <= r.day) & (d.available > r.day - pd.Timedelta(days=90))
            history = d.loc[window & d.state.eq(r.state), "miss"]
            self.assertEqual(len(history), r.state_n)
            self.assertAlmostEqual((history.sum() + 2.5) / (len(history) + 25), r.state_risk)


if __name__ == "__main__":
    unittest.main()
