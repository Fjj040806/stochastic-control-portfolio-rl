import unittest
import numpy as np
from portfolio_control.inference import bootstrap_counts,paired_bootstrap_ce,ce_moment,ce_from_moment,ce_gap,intervals,summarize_rollout
from portfolio_control.market import MarketConfig,utility
from portfolio_control.ppo import rollout_policy
class InferenceTests(unittest.TestCase):
    def test_ce_inverts_expected_utility(self):
        x=np.array([.7,1,1.6])
        for gamma in (1,2,3,5):
            ce=ce_from_moment(ce_moment(x,gamma).mean(),gamma)
            self.assertAlmostEqual(utility(ce,gamma),utility(x,gamma).mean(),places=12)
    def test_counts_reproducible_and_sums(self):
        c=bootstrap_counts(30,15,88)
        np.testing.assert_array_equal(c,bootstrap_counts(30,15,88))
        np.testing.assert_array_equal(c.sum(1),np.full(15,30))
    def test_paired_identical_zero_gap(self):
        x=np.linspace(.8,1.3,30)
        for gamma in (1,3):
            b=paired_bootstrap_ce(np.stack([x,x],axis=1),gamma,bootstrap_counts(30,40,88))
            np.testing.assert_allclose(ce_gap(b[:,0],b[:,1]),0,atol=1e-10)
            np.testing.assert_allclose(intervals(ce_gap(b[:,0],b[:,1])),0,atol=1e-10)
    def test_paired_bootstrap_known_scale(self):
        x=np.linspace(.8,1.3,30)
        for gamma in (1,3):
            b=paired_bootstrap_ce(np.stack([x,.99*x],axis=1),gamma,bootstrap_counts(30,40,88))
            np.testing.assert_allclose(ce_gap(b[:,0],b[:,1]),100,atol=1e-9)
    def test_manual_counts(self):
        x=np.array([[1.,2],[2.,1],[3.,3]]);c=np.array([[2,0,1],[0,3,0]],dtype=np.uint16)
        for gamma in [1,3]:
            got=paired_bootstrap_ce(x,gamma,c)
            want=np.array([ce_from_moment(ce_moment(np.repeat(x,row.astype(int),axis=0),gamma).mean(0),gamma) for row in c])
            np.testing.assert_allclose(got,want)
    def test_summary_hold_rollout(self):
        cfg=MarketConfig(fee=.005,steps=4)
        rr=rollout_policy(cfg,np.zeros((8,4)),lambda k,b,x:np.full(len(b),cfg.hold_index,dtype=int))
        s=summarize_rollout(cfg,rr)
        self.assertEqual(s['mean_turnover'],0);self.assertEqual(s['mean_fees_over_initial_wealth'],0)
        self.assertEqual(s['mean_exact_hold_fraction'],1)
        self.assertTrue(np.isfinite(s['expected_utility']))
if __name__=='__main__':unittest.main()
