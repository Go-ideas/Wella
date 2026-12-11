import unittest
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from weighted_models import fit_weighted, journey, shelf_conditional

class AdvancedWeightedTests(unittest.TestCase):
    def setUp(self):
        self.d=pd.DataFrame({
            'decision_1':['A','A','B','C']*12,
            'decision_2':['B','C','C','A']*12,
            'decision_3':['C','B','A','B']*12,
            'anaquel_1':['A','A','B','C']*12,
            'anaquel_2':['B','C','C','A']*12,
            'weight':[4.,1.,2.,.5]*12
        })
    def test_journey(self):
        original=self.d.copy(deep=True)
        t=journey(self.d,self.d,simulations=500)
        self.assertAlmostEqual(t.posterior_mean_pct.sum(),100,places=8)
        self.assertAlmostEqual(t.p_top1_pct.sum(),100,places=8)
        self.assertTrue(((t['first']!=t['second']) & (t['first']!=t['third']) & (t['second']!=t['third'])).all())
        self.assertTrue((t.ci_high_pct>=t.ci_low_pct).all())
        self.assertTrue((t.n_eff_d2<=t.base_d2+1e-9).all())
        self.assertTrue((t.n_eff_d3<=t.base_d3+1e-9).all())
        assert_frame_equal(self.d,original)
    def test_scale_invariance(self):
        x=self.d.copy(); x.weight*=7
        a=fit_weighted(self.d,self.d); b=fit_weighted(x,x)
        np.testing.assert_allclose(a.stage1_mean(),b.stage1_mean())
        for k in a.stage2_alpha:
            np.testing.assert_allclose(a.stage2_mean(k),b.stage2_mean(k))
    def test_shelf(self):
        t=shelf_conditional(self.d,'A',self.d)
        self.assertAlmostEqual(t.prob_condicional.sum(),100)
        self.assertNotIn('A',t.organizacion.tolist())
        self.assertTrue((t.ic_high>=t.ic_low).all()) if 'ic_high' in t else self.assertTrue((t.ic_alto>=t.ic_bajo).all())
        self.assertTrue((t.n_eff<=t.n_rama+1e-9).all())
    def test_missing(self):
        d=self.d.copy(); d['decision_3']=None
        with self.assertRaises(ValueError): fit_weighted(d)
if __name__=='__main__': unittest.main()
