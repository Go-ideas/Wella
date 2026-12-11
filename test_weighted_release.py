import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from weighted_view import weight_column,weights,neff,distribution,conditional,drivers,fit_pl,shelf

class WeightedTests(unittest.TestCase):
    def setUp(self):
        self.d=pd.DataFrame({"weight":[1.,2.,3.,4.],"PONDERAD":[1.,2.,3.,4.],
            "decision_1":["A","A","B","B"],"decision_2":["B","C","A","C"],
            "decision_3":["C","B","C","A"],"anaquel_1":["A","A","B","C"],
            "anaquel_2":["B","C","C","A"],"md1":[10,20,30,40],"md2":[90,80,70,60]})
    def test_legacy_and_invalid(self):
        self.assertIsNone(weight_column(self.d.drop(columns=["weight","PONDERAD"])))
        for v in [0,-1,np.nan,np.inf,2]:
            x=self.d.copy(); x.loc[0,"weight"]=v
            with self.assertRaises(ValueError): weight_column(x)
    def test_distributions(self):
        original=self.d.copy(deep=True)
        t=distribution(self.d,"decision_1").set_index("decision_1")
        self.assertAlmostEqual(t.loc["A","pct"],30)
        self.assertAlmostEqual(t.loc["B","pct"],70)
        self.assertAlmostEqual(neff(weights(self.d)),100/30)
        t=conditional(self.d,["decision_1"],"decision_2")
        np.testing.assert_allclose(t.groupby("decision_1").pct_condicional.sum(),100)
        t=drivers(self.d,{"md1":"one","md2":"two"}).set_index("driver")
        self.assertAlmostEqual(t.loc["one","score"],30)
        self.assertAlmostEqual(t.score.sum(),100)
        assert_frame_equal(self.d,original)
    def test_pl(self):
        opts,p=fit_pl(self.d)
        self.assertAlmostEqual(p.sum(),1)
        self.assertTrue((p>0).all())
        t=shelf(self.d,reps=10)
        self.assertAlmostEqual(t.prob_estimada.sum(),100)
        self.assertAlmostEqual(t.nivel_recomendacion.max(),100)
    def test_scale_invariance(self):
        x=self.d.copy(); x[["weight","PONDERAD"]]*=5
        np.testing.assert_allclose(distribution(x,"decision_1").pct,distribution(self.d,"decision_1").pct)
        self.assertAlmostEqual(neff(weights(x)),neff(weights(self.d)))

if __name__=="__main__": unittest.main()
