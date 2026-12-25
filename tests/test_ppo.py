import tempfile,unittest
from pathlib import Path
import numpy as np
from portfolio_control.market import MarketConfig,generate_shocks,PortfolioCore,utility
from portfolio_control.ppo import MLP,feature,softmax,ppo_loss_gradient,gae,save_policy,load_policy,rollout_policy,greedy_policy,collect,Adam,OrderedActor

class TestPPO(unittest.TestCase):
    def setUp(self): self.rng=np.random.default_rng(123)
    def test_softmax(self):
        p=softmax(np.array([[1000,1001],[0,-1000.]]));np.testing.assert_allclose(p.sum(1),1);self.assertTrue(np.all(np.isfinite(p)))
    def test_gae_terminal_and_lambda_one(self):
        r=np.array([[1.,2.],[3.,4.],[5.,6.]])
        v=np.array([[.3,.2],[1.,2.],[7.,8.]])
        a,y=gae(r,v,1.);np.testing.assert_allclose(y,np.cumsum(r[::-1],axis=0)[::-1]);np.testing.assert_allclose(a[-1],r[-1]-v[-1])
        a,y=gae(r,v,0.);np.testing.assert_allclose(y,r+np.vstack([v[1:],np.zeros((1,2))]))
    def test_clipped_gradient(self):
        z=self.rng.normal(size=(5,4));a=np.array([0,1,2,3,1]);p=softmax(z)
        lp=np.log(p[np.arange(5),a])-np.log(np.array([1.,1.6,.6,1.5,.7]))
        adv=np.array([1.,2.,-2.,-1.,1.])
        l,g,s=ppo_loss_gradient(z,a,lp,adv,.2,.015)
        eps=1e-5
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                q=z.copy();q[i,j]+=eps;w=z.copy();w[i,j]-=eps
                ng=(ppo_loss_gradient(q,a,lp,adv,.2,.015)[0]-ppo_loss_gradient(w,a,lp,adv,.2,.015)[0])/(2*eps)
                self.assertAlmostEqual(float(g[i,j]),ng,places=5)
        self.assertAlmostEqual(s['clip_fraction'],.8)
    def test_mlp_gradient(self):
        net=MLP(self.rng,4,hidden=(5,4))
        x=self.rng.normal(size=(8,3)).astype(np.float32);v,c=net.forward(x,cache=True);d=self.rng.normal(size=v.shape).astype(np.float32)
        grads=net.backward(c,d)
        for param,g in zip(net.params,grads):
            for flat in [0,param.size-1]:
                i=np.unravel_index(flat,param.shape);orig=param[i].copy();eps=.001
                param[i]=orig+eps;hi=np.sum(net.forward(x)*d)
                param[i]=orig-eps;lo=np.sum(net.forward(x)*d);param[i]=orig
                self.assertAlmostEqual(float(g[i]),float((hi-lo)/(2*eps)),places=3)
    def test_ordered_actor_gradient_and_homogeneity(self):
        net=OrderedActor(self.rng,52,hidden=(5,4))
        x=self.rng.normal(size=(8,3)).astype(np.float32)
        v,c=net.forward(x,cache=True);d=(self.rng.normal(size=v.shape)*.05).astype(np.float32)
        xx=x.copy();xx[:,2]+=3
        np.testing.assert_array_equal(v,net.forward(xx))
        grads=net.backward(c,d)
        for param,g in zip(net.params,grads):
            for flat in [0,param.size-1]:
                i=np.unravel_index(flat,param.shape);orig=param[i].copy();eps=.005
                param[i]=orig+eps;hi=np.sum(net.forward(x)*d)
                param[i]=orig-eps;lo=np.sum(net.forward(x)*d);param[i]=orig
                self.assertAlmostEqual(float(g[i]),float((hi-lo)/(2*eps)),places=3)
    def test_adam_descent(self):
        net=MLP(self.rng,1,hidden=(4,4));x=self.rng.normal(size=(16,3)).astype(np.float32);y=np.full((16,1),.5)
        opt=Adam(net.params);initial=np.mean((net.forward(x)-y)**2)
        for _ in range(30):
            p,c=net.forward(x,cache=True);opt.step(net.backward(c,((p-y)/len(y)).astype(np.float32)),.01,.5)
        self.assertLess(np.mean((net.forward(x)-y)**2),initial)
    def test_checkpoint_exact(self):
        a=MLP(self.rng,52);c=MLP(self.rng,1);x=feature(.5,np.array([.1,.7]),np.ones(2))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.npz';save_policy(p,a,c);aa,cc=load_policy(p)
            np.testing.assert_array_equal(a.forward(x),aa.forward(x));np.testing.assert_array_equal(c.forward(x),cc.forward(x))
    def test_vectorized_rollout_matches_core(self):
        cfg=MarketConfig();shocks=generate_shocks(cfg,5,12)
        policy=lambda k,b,x: np.full(len(b),cfg.hold_index if k%2 else 25,dtype=int)
        result=rollout_policy(cfg,shocks,policy)
        for i in range(len(shocks)):
            core=PortfolioCore(cfg);core.reset(options={'shock_path':shocks[i]});cum=0.
            for k in range(cfg.steps):
                _,r,_,_,info=core.step(cfg.hold_index if k%2 else 25);cum+=r
            self.assertAlmostEqual(info['wealth'],result['terminal_wealth'][i],places=13)
            self.assertAlmostEqual(info['cumulative_fees'],result['fees'][i],places=13)
            self.assertAlmostEqual(cum,float(utility(info['wealth'],cfg.gamma)-utility(cfg.initial_wealth,cfg.gamma)),places=12)
    def test_collect_reproducibility_and_telescoping(self):
        cfg=MarketConfig();a=MLP(self.rng,52);c=MLP(self.rng,1)
        r1=collect(cfg,a,c,12,np.random.default_rng(42),.5,100)
        r2=collect(cfg,a,c,12,np.random.default_rng(42),.5,100)
        for a1,a2 in zip(r1,r2):np.testing.assert_array_equal(a1,a2)
        np.testing.assert_allclose(r1[4].sum(0)/100,utility(r1[-1],cfg.gamma),atol=1e-7)
        self.assertTrue(np.all((r1[1]>=0)&(r1[1]<=cfg.hold_index)))
if __name__=='__main__': unittest.main()
