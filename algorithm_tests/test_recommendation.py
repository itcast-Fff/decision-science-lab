import unittest
import numpy as np
import pandas as pd
import torch
from recommender.evaluation import evaluate, panel, rerank, top
from recommender.model import DualEncoder, smooth
from recommender.retrieve import lookup
from recommender.study import choose


class RankingTests(unittest.TestCase):
    def test_pool_is_user_specific(self):
        users=np.repeat([0,1],4)
        scores=np.array([0.,.7,.7,.5,.4,.6,.3,.8])
        np.testing.assert_array_equal(top(users,scores,2),[[1,2],[7,5]])

    def test_empty_positive_pool(self):
        d=pd.DataFrame(dict(user_id=np.repeat([0,1],6),video_id=np.tile(np.arange(6),2),
                            long_view=[1]+[0]*11,is_click=[1]+[0]*11))
        self.assertTrue(panel(d).empty)
        t={"tag":np.arange(6),"count":np.array([0,6])}
        r=evaluate(panel(d,6),t,-d.video_id.to_numpy(dtype=float),depth=5)
        self.assertEqual(r.ndcg5[0],1.)
        self.assertTrue(np.isnan(r.ndcg5[1]))
        self.assertAlmostEqual(r.long5.mean(),.1)

    def test_rerank_penalty(self):
        s=np.array([[.95,.93,.92,.7,.4,.3]])
        t=np.array([[2,2,3,4,2,1]])
        np.testing.assert_array_equal(rerank(s,t,0),[[0,1,2,3,4]])
        order=rerank(s,t,.2)[0]
        self.assertEqual(list(order[:2]),[0,2])
        self.assertEqual(len(set(order)),5)

    def test_guardrail_on_validation(self):
        grid=pd.DataFrame({"penalty":[0,.01,.1],"ndcg5":[.33,.329,.32],"unique_tags":[3,4,5]})
        self.assertEqual(choose(grid),.01)

    def test_missing_video_prior(self):
        self.assertEqual(smooth(np.array([0,0]),np.array([0,1]),2,5)[1],.5)

    def test_embedding_export_matches_forward(self):
        torch.manual_seed(2026)
        model=DualEncoder(3,4,8)
        u,v=torch.rand(3,3),torch.rand(8,4)
        ids=torch.tensor([0,2,4])
        with torch.no_grad():
            out=model(u,v[ids],ids)
            x=model.user(u).view(3,2,24)
            z=(model.video(v)+model.residual.weight).view(8,2,24)
            torch.testing.assert_close(out,(x*z[ids]).sum(2)+model.bias)
            np.testing.assert_array_equal(lookup(x[0,0].numpy(),z[:,0].numpy(),3),
                torch.topk(z[:,0]@x[0,0],3).indices.numpy())
