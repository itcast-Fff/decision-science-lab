import unittest
import numpy as np
import pandas as pd
import torch
from sponsored_search.features import intent,match,strict_counts,delayed
from sponsored_search.models import DeepFM,encode,FIELDS
from sponsored_search.evaluation import blend_weight,calibrate,metrics,clustered_delta


class AdTests(unittest.TestCase):
    def test_intent_and_missing(self):
        self.assertEqual(intent("-1"),([],set()))
        q=intent("A:-1;B:x,y;C:y")
        self.assertEqual(match(["B"],{"x","z"},q),(3,2,1,0,.5,1,.5,1/3))

    def test_strictly_past_events(self):
        x=pd.DataFrame({"u":[1,1,2,1,1],"ts":[10,10,20,30,30]})
        np.testing.assert_array_equal(strict_counts(x,["u"]),[0,0,0,2,2])

    def test_delay_and_missing_day(self):
        x=pd.DataFrame(dict(item=[4,4,5,4,4,5],day=[18,19,19,20,22,22],trade=[1,0,0,1,0,0]))
        z=delayed(x,"item")
        np.testing.assert_allclose(z,[.02,.02,.02,2/51,3/53,1/51])
        x.loc[x.day>18,"trade"]=1
        np.testing.assert_allclose(delayed(x,"item").iloc[:4],z.iloc[:4])

    def test_vocab_scope(self):
        train=pd.DataFrame({s:[1]*5+[2] for s in FIELDS})
        test=pd.DataFrame({s:[5]*10 for s in FIELDS})
        ids,_=encode(train,test)
        self.assertTrue(torch.equal(ids[5],ids[-1]))
        self.assertFalse(torch.equal(ids[0],ids[-1]))

    def test_fm_terms(self):
        x=torch.arange(24,dtype=torch.float32).view(2,4,3)
        expected=sum((x[:,i]*x[:,j]).sum(1) for i in range(4) for j in range(i))
        torch.testing.assert_close(expected,DeepFM.interaction(x))

    def test_average_tied_lift(self):
        y=np.tile([1,0,0,0],10)
        result=metrics(y,np.full(len(y),.25))
        self.assertAlmostEqual(result["top10_lift"],1.)
        self.assertAlmostEqual(result["ece10"],0.)

    def test_calibration_preserves_ranking_for_positive_slope(self):
        y=np.array([0,0,0,1,0,1,1,1])
        p=np.arange(1,9)/10
        a,b,_=calibrate(p,y,p)
        self.assertGreater(b,0)
        np.testing.assert_array_equal(np.argsort(a),np.argsort(p))

    def test_selection_and_clustered_interval(self):
        y=np.array([0,1,0,1])
        w,_=blend_weight(y,np.where(y,.8,.2),np.repeat(.5,4))
        self.assertEqual(w,0.)
        np.testing.assert_allclose(clustered_delta(np.array([0,1,1,2]),np.zeros(4)),[0,0,0])
