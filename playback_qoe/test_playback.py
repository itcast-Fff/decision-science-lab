import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np

import analyze as a


class PlaybackTest(unittest.TestCase):
    def test_trigger_boundary(self):
        x = pd.DataFrame({"user_id":[0,1,1,2], "video_id":[2,3,4,5],
                          "date":[20220501,20220502,20220506,20220507],
                          "duration_ms":[28500]*4, "watched":[2000,2001,4000,4001]})
        z=a.trigger_curve(x)
        r=z.query("period=='all' and trigger_ms==2000 and upper_s_exclusive==32").iloc[0]
        self.assertEqual((r.requests,r.unused_requests,r.lead_ms),(3,2,2000))

    def test_sql(self):
        names=["RateBased","Rdos"]
        m=pd.DataFrame(dict(abr=names,streaming_log=names,content="movie",device="phone",
                            encoding_profile="H264",trace=1,mos=[50,55]))
        c=pd.DataFrame(dict(streaming_log=names*2, pos=[2,2,1,1], seconds=4,
                            nbytes=[100,80,100,90],stall_s=[2,0,0,0],vmaf=80,level=[1,2,2,2]))
        with TemporaryDirectory() as tmp, patch.object(a,"CACHE",Path(tmp)):
            s,p,h=a.session_tables(m,c)
        row=s.set_index("abr").loc["RateBased"]
        self.assertEqual((row.switches,row.wait_share,row.stalled),(1,.2,1))
        self.assertEqual(p.set_index("abr").loc["Rdos","d_stall_pp"],-100)
        self.assertEqual(h.share.sum(),1)

    def test_no_holdout_leakage(self):
        x=pd.read_csv(a.OUT/"by_network.csv").rename(columns={"stall_rate":"stalled","vmaf":"quality"})
        before=a.replay(x).set_index("trace").loc[3,"choice"]
        x.loc[x.trace==3,"mos"] *= -30
        self.assertEqual(before,a.replay(x).set_index("trace").loc[3,"choice"])

    def test_accounting(self):
        q=pd.read_csv(a.OUT/"triggers.csv")
        np.testing.assert_allclose(q.unused_share+q.reach_second+q.avoid_share,1,atol=2e-8)
        for _,g in q.groupby(["period","upper_s_exclusive"]):
            self.assertTrue(g.requests.is_monotonic_decreasing)
        net=pd.read_csv(a.OUT/"by_network.csv")
        self.assertEqual(net.n.sum(),450)
        h=pd.read_csv(a.OUT/"hotspots.csv")
        self.assertAlmostEqual((net.n*net.wait_s).sum(),h.wait_s.sum(),places=5)

    def test_consistency(self):
        d=pd.read_csv(a.OUT/"deltas.csv").query("abr=='Rdos'")
        f=pd.read_csv(a.OUT/"holdout.csv")
        self.assertEqual(len(d),9)
        self.assertAlmostEqual(d.d_mos.mean(),8.0019333,places=5)
        self.assertTrue(f.choice.eq("Rdos").all())
        np.testing.assert_allclose(d.d_mb, f.mb-f.baseline_mb,atol=1e-6)
        self.assertEqual(a.sample_size(),82850)


if __name__=="__main__":
    unittest.main()
