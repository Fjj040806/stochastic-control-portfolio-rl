import unittest
import importlib.util
from dataclasses import replace
import numpy as np
from scipy.optimize import brentq
from portfolio_control.market import (MarketConfig,PortfolioCore,fee_factor,exact_trade,
  transition,utility,utility_increment,targets_for_indices,risky_gross,generate_shocks)
from portfolio_control.dp import solve_dp,predicted_ce,greedy_actions,normal_quadrature
from portfolio_control.evaluation import rollout_dp,certainty_equivalent

class AccountingTests(unittest.TestCase):
    def test_random_self_financing(self):
        rng=np.random.default_rng(104)
        x=np.exp(rng.normal(0,.5,1000)); b=rng.random(1000); a=rng.random(1000);c=.005
        t=exact_trade(x,b,a,c)
        np.testing.assert_allclose(t.wealth_after_fee,x-t.fee_paid,rtol=1e-13)
        np.testing.assert_allclose(t.risky_holding,x*b+t.signed_notional,atol=1e-13)
        np.testing.assert_allclose(t.bank_holding,x*(1-b)-t.signed_notional-t.fee_paid,atol=1e-13)
        self.assertTrue(np.all(t.risky_holding>=0));self.assertTrue(np.all(t.bank_holding>=0))
    def test_zero_fee(self):
        np.testing.assert_allclose(fee_factor(.42,np.linspace(0,1,51),0),1)
    def test_hold_off_grid(self):
        t=exact_trade(1.2,.4321,.4321,.005)
        self.assertEqual(float(t.fee_paid),0.);self.assertEqual(float(t.signed_notional),0.)
        self.assertEqual(float(t.wealth_after_fee),1.2)
    def test_extreme_trade(self):
        self.assertAlmostEqual(float(fee_factor(0,1,.005)),1/1.005,14)
        self.assertAlmostEqual(float(fee_factor(1,0,.005)),.995,14)
    def test_nonfinite_weight_rejected(self):
        with self.assertRaises(ValueError):fee_factor(.5,np.nan,.005)
    def test_return_edge_cases(self):
        cfg=MarketConfig(fee=.0025)
        t=transition(cfg,1,.4,0,.71)
        self.assertEqual(float(t.risky_weight),0.)
        self.assertAlmostEqual(float(t.wealth),float(fee_factor(.4,0,cfg.fee))*cfg.rf,14)
        t=transition(cfg,1,.4,1,.71)
        self.assertAlmostEqual(float(t.risky_weight),1.,14)
        self.assertAlmostEqual(float(t.wealth),float(fee_factor(.4,1,cfg.fee))*float(risky_gross(cfg,.71)),14)
    def test_quadrature(self):
        cfg=MarketConfig()
        z,w=normal_quadrature(41)
        self.assertAlmostEqual(w.sum(),1,14);self.assertAlmostEqual(float(w@z),0,14)
        self.assertAlmostEqual(float(w@(z*z)),1,14)
        self.assertAlmostEqual(float(w@risky_gross(cfg,z)),np.exp(cfg.mu*cfg.dt),13)
    def test_crra_increment(self):
        for g in [1,2,3,5]:
            self.assertAlmostEqual(float(utility_increment(1.04,.99,g)),float(utility(.99,g)-utility(1.04,g)),13)

class EnvironmentTests(unittest.TestCase):
    def test_observation_and_seed(self):
        env=PortfolioCore(MarketConfig(steps=7))
        def run():
            obs,info=env.reset(seed=77)
            self.assertEqual(obs.dtype,np.float32)
            self.assertEqual(obs.shape,(3,))
            self.assertTrue(np.allclose(obs,[1,.5,0]))
            return [env.step(23) for _ in range(7)]
        a,b=run(),run()
        for q,r in zip(a,b):
            np.testing.assert_array_equal(q[0],r[0]);self.assertEqual(q[1:],r[1:])
    def test_telescopes_all_gamma(self):
        for g in [1,2,3,5]:
            cfg=MarketConfig(gamma=g,fee=.005,steps=52)
            core=PortfolioCore(cfg);core.reset(seed=100)
            rewards=[]; rng=np.random.default_rng(10)
            for i in range(cfg.steps):
                obs,rew,done,trunc,info=core.step(int(rng.integers(0,cfg.action_count+1)))
                rewards.append(rew); self.assertTrue(0<=obs[1]<=1)
                self.assertEqual(done,i==cfg.steps-1);self.assertFalse(trunc)
            self.assertAlmostEqual(sum(rewards),float(utility(info["wealth"],g)-utility(cfg.initial_wealth,g)),13)
            self.assertEqual(float(obs[0]),0)
            with self.assertRaises(RuntimeError):core.step(1)
    def test_hold_zero_fee_and_drift(self):
        cfg=MarketConfig(steps=2,initial_weight=.435)
        core=PortfolioCore(cfg);core.reset(options={"shock_path":[1.,-.5]})
        obs,rew,done,trunc,info=core.step(cfg.hold_index)
        self.assertEqual(info["fee_paid"],0.)
        self.assertEqual(info["target_weight"],.435)
        self.assertNotEqual(info["risky_weight"],.435)
    def test_no_terminal_liquidation(self):
        cfg=MarketConfig(steps=1,initial_weight=1.,fee=.005)
        core=PortfolioCore(cfg);core.reset(options={"shock_path":[0.]})
        _,_,done,_,info=core.step(cfg.hold_index)
        self.assertTrue(done);self.assertEqual(info["cumulative_fees"],0.)
        self.assertEqual(info["risky_weight"],1.)
        self.assertAlmostEqual(info["wealth"],float(risky_gross(cfg,0)),14)
    def test_invalid_actions(self):
        cfg=MarketConfig();core=PortfolioCore(cfg);core.reset(seed=1)
        for a in [-1,cfg.action_count+1,2.5,True]:
            with self.assertRaises(ValueError):core.step(a)
    def test_invalid_shock_path(self):
        core=PortfolioCore(MarketConfig(steps=3))
        with self.assertRaises(ValueError):core.reset(options={"shock_path":[1,2]})
    def test_explicit_path_matches_transition(self):
        cfg=MarketConfig(steps=3);core=PortfolioCore(cfg)
        core.reset(options={"shock_path":[.1,.2,.3]});x,b=1.,.5
        for i,a in enumerate([3,cfg.hold_index,47]):
            target=targets_for_indices(cfg,np.int64(a),b)
            t=transition(cfg,x,b,target,[.1,.2,.3][i]);x,b=float(t.wealth),float(t.risky_weight)
            *_,info=core.step(a)
            self.assertAlmostEqual(info["wealth"],x,14);self.assertAlmostEqual(info["risky_weight"],b,14)

class DPTests(unittest.TestCase):
    def test_continuous_nominal_zero_fee_exact_discrete(self):
        cfg=MarketConfig(fee=0,steps=52)
        sol=solve_dp(cfg)
        z,w=normal_quadrature(81);g=.5*risky_gross(cfg,z)+.5*cfg.rf
        reference=float((w@(g**(1-cfg.gamma)))**(cfg.steps/(1-cfg.gamma)))
        self.assertAlmostEqual(predicted_ce(sol),reference,12)
        self.assertTrue(np.all(sol.indices[:,100]==cfg.hold_index))
    def test_log_case_all_risky_when_drift_large(self):
        cfg=MarketConfig(fee=0,gamma=1)
        sol=solve_dp(cfg)
        expected=np.exp((cfg.mu-.5*cfg.sigma**2)*cfg.horizon)
        self.assertAlmostEqual(predicted_ce(sol),expected,12)
    def test_positive_power_branch(self):
        cfg=MarketConfig(fee=0,gamma=.7,steps=4)
        sol=solve_dp(cfg)
        self.assertTrue(np.all(sol.policy_targets[:,0]>.99));self.assertTrue(np.all(sol.values>0))
    def test_one_step_direct_expected_utility_all_branches(self):
        for gamma in [.8,1,3,5]:
            cfg=MarketConfig(gamma=gamma,steps=1,fee=.005)
            sol=solve_dp(cfg,201,41);z,w=normal_quadrature(41);rs=risky_gross(cfg,z)
            for b in [.033,.359,.52,.731,.988]:
                a=np.r_[cfg.targets,b]
                xs=fee_factor(b,a,cfg.fee)[:,None]*(cfg.rf+a[:,None]*(rs-cfg.rf))
                eu=utility(xs,gamma)@w
                idx=int(greedy_actions(sol,0,b))
                self.assertLess(float(eu.max()-eu[idx]),1e-11)
    def test_last_week_band_against_phase2(self):
        cfg=MarketConfig(fee=.001,steps=52,action_count=201)
        sol=solve_dp(cfg,401,81)
        held=sol.states[sol.indices[-1]==cfg.hold_index]
        self.assertLess(abs(held.min()-.0668000681),.008)
        self.assertLess(abs(held.max()-.9336328478),.008)
    def test_full_last_week_hold_high_fees(self):
        for c in [.0025,.005]:
            cfg=MarketConfig(fee=c);s=solve_dp(cfg)
            self.assertTrue(np.all(s.indices[-1]==cfg.hold_index))
    def test_greedy_matches_saved_indices(self):
        cfg=MarketConfig();sol=solve_dp(cfg)
        for k in [0,13,26,51]:
            np.testing.assert_array_equal(greedy_actions(sol,k,sol.states),sol.indices[k])
    def test_initial_value_decreases_as_fees_increase(self):
        vals=[predicted_ce(solve_dp(MarketConfig(fee=c))) for c in [0,.001,.0025,.005]]
        self.assertTrue(np.all(np.diff(vals)<=1e-10))
    def test_grid_refinement_small_value_change(self):
        for c in [0,.001,.0025,.005]:
            coarse=solve_dp(MarketConfig(fee=c),201,21)
            fine=solve_dp(MarketConfig(fee=c,action_count=201),401,81)
            self.assertLess(abs(predicted_ce(coarse)-predicted_ce(fine)),2e-5)
    def test_common_path_forward_rollout(self):
        cfg=MarketConfig(steps=6);sol=solve_dp(cfg)
        shock=generate_shocks(cfg,20,123)
        np.testing.assert_array_equal(shock,generate_shocks(cfg,20,123))
        rr=rollout_dp(sol,shock)
        self.assertEqual(rr["wealth_trace"].shape,(20,7))
        core=PortfolioCore(cfg);core.reset(options={"shock_path":shock[0]})
        for k in range(cfg.steps):
            idx=int(greedy_actions(sol,k,core.b));*_,info=core.step(idx)
        self.assertAlmostEqual(rr["terminal_wealth"][0],info["wealth"],13)
    def test_ce_metric(self):
        for g in [1,3,5]:
            ce,se=certainty_equivalent([1.04]*10,g)
            self.assertAlmostEqual(ce,1.04,14);self.assertLess(se,1e-14)

@unittest.skipUnless(importlib.util.find_spec("gymnasium"),"optional Gymnasium package is not installed")
class OptionalGymTests(unittest.TestCase):
    def test_gym_checker(self):
        from gymnasium.utils.env_checker import check_env
        from portfolio_control.gym_env import PortfolioEnv
        check_env(PortfolioEnv(),skip_render_check=True)

if __name__=="__main__":unittest.main()
