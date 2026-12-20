import json
import unittest
import numpy as np
import pandas as pd
from common import ROOT
from growth.study import ARMS, assign, delta, pseudo
from moderation.study import partitions, route, template, upper
from search.study import decomposition, sessions


class SearchTests(unittest.TestCase):
    def test_duplicate_orphan_click_before_search_and_checkin(self):
        rows = [
            ("a",20160301110000,"1","a","searchResultPage",None,"s",0,None),
            ("a",20160301110000,"1","a","searchResultPage",None,"s",0,None),
            ("b",20160301110002,"1","a","searchResultPage",None,"t",5,None),
            ("c",20160301110004,"1","a","visitPage",None,"u",None,None),
            ("d",20160301110034,"1","a","checkin",30,"u",None,None),
            ("e",20160301110001,"2","b","visitPage",None,"u",None,1),
            ("f",20160301110002,"2","b","searchResultPage",None,"v",3,None),
            ("g",20160301110003,"3","a","visitPage",None,"w",None,1)]
        x = pd.DataFrame(rows,columns="uuid timestamp session_id group action checkin page_id n_results result_position".split())
        y = sessions(x).set_index("session_id")
        self.assertEqual(len(y),2)
        self.assertEqual(list(y.loc["1",["searches","zeros","clicked","ranked","engaged"]]),[2,1,1,0,1])
        self.assertEqual(y.loc["2","clicked"],0)
        self.assertEqual(y.loc["1","first_window"],0)
        x.loc[x.uuid=="c","group"]="b"
        with self.assertRaises(ValueError):
            sessions(x)

    def test_first_window_ends_at_second_search(self):
        rows = [
            ("a",20160301100000,"1","a","searchResultPage",None,"s",10,None),
            ("b",20160301100005,"1","a","visitPage",None,"u",None,1),
            ("c",20160301100005,"1","a","searchResultPage",None,"t",4,None)]
        x = pd.DataFrame(rows,columns="uuid timestamp session_id group action checkin page_id n_results result_position".split())
        self.assertEqual(sessions(x).iloc[0].first_window,0)
        self.assertEqual(sessions(x.iloc[:2]).iloc[0].first_window,1)

    def test_decomposition(self):
        x = pd.DataFrame(dict(bucket=[0,1,1,0,0,1],grp=list("aaabbb"),clicked=[0,1,1,1,0,0]))
        parts=decomposition(x)
        self.assertAlmostEqual(parts.mix_pp.sum()+parts.within_pp.sum(),-100/3)


class PolicyTests(unittest.TestCase):
    def test_caps_and_control(self):
        mu = np.array([[.1,.7,.4],[.1,.1,.8],[.2,.2,.2],[.2,.3,.4]])
        for rule in ("lottery","response","single","personal"):
            p=assign(mu,.5,rule,1)
            np.testing.assert_allclose(p.sum(axis=1),1)
            self.assertAlmostEqual(p[:,1:].sum(),2)
        np.testing.assert_array_equal(assign(mu,.5,"personal",1).argmax(axis=1),[1,2,0,0])
        np.testing.assert_array_equal(delta(mu,assign(mu,0,"single",2)),np.zeros(4))

    def test_aipw_identity_on_balanced_micro_trial(self):
        x=pd.DataFrame({"segment":ARMS,"visit":[0,1,0]})
        mu=np.tile([.25,.31,.07],(3,1))
        scores=pseudo(x,mu)
        np.testing.assert_allclose(scores.mean(axis=0),[0,1,0],atol=1e-12)

    def test_response_can_disagree_with_uplift(self):
        mu=np.array([[.9,.91,.88],[.1,.12,.40]])
        self.assertEqual(assign(mu,.5,"personal",1)[1,2],1)
        self.assertEqual(assign(mu,.5,"response",1)[0,1],1)


class QueueTests(unittest.TestCase):
    def test_template_split(self):
        self.assertEqual(template("CALL 72 https://x.test"),template("call 128 https://y.test"))
        x=pd.DataFrame({"spam":[1,0]*60,"template":[i//2 for i in range(120)]})
        groups=[set(x.iloc[ids].template) for ids in partitions(x)]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))

    def test_routing_and_capacity(self):
        b,r=route(np.array([.95,.6,.7,.05,.35]),.7,.15,.20)
        self.assertFalse((b&r).any())
        self.assertEqual(int(r.sum()),1)
        self.assertTrue(r[1])
        self.assertTrue(b[2])

    def test_zero_observed_is_not_zero_risk(self):
        self.assertAlmostEqual(upper(0,902),1-.05**(1/902))
        self.assertGreater(upper(1,902),upper(0,902))


class OutputTests(unittest.TestCase):
    def test_published_totals(self):
        def read(name):
            p=ROOT/name/"results"/"summary.json"
            return json.loads(p.read_text())
        x=read("search")
        self.assertEqual(x["searches"],136234)
        self.assertEqual(x["orphan_sessions"]+x["search_sessions"],68028)
        g=read("growth")
        self.assertEqual(g["test"]+g["train"]+g["validation"],64000)
        q=read("moderation")
        self.assertEqual(sum(row["messages"] for row in q["splits"]),5574)


if __name__ == "__main__":
    unittest.main()
