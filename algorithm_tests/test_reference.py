import json
import unittest
import pandas as pd
from common import ROOT


class ReferenceTests(unittest.TestCase):
    def test_rank_accounting(self):
        d=ROOT/"recommender"/"results"
        x=pd.read_csv(d/"policies.csv")
        self.assertTrue(x.users.eq(8356).all())
        self.assertTrue(x.users_positive.eq(6474).all())
        z=pd.read_csv(d/"shortlist.csv")
        self.assertTrue(z.recall_pool.is_monotonic_increasing)
        self.assertTrue((z.recall_pool>=z.recall5).all())
        self.assertTrue(x.ndcg5.between(0,1).all())

    def test_ad_accounting(self):
        d=ROOT/"sponsored_search"/"results"
        summary=json.loads((d/"summary.json").read_text())
        days=pd.read_csv(d/"days.csv")
        self.assertEqual(days['size'].sum(),summary['rows'])
        self.assertEqual(summary['rows'],478111)
        test=pd.read_csv(d/"models.csv")
        self.assertTrue(test.n.eq(57418).all())
        self.assertTrue(test.trades.eq(968).all())
        self.assertTrue(pd.read_csv(d/"calibration.csv").groupby("method").n.sum().eq(57418).all())
