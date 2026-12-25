"""Exact self-financing, finite-horizon two-asset dynamics (Phase 2 equations)."""
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

@dataclass(frozen=True)
class MarketConfig:
    mu: float = .08
    r: float = .02
    sigma: float = .20
    gamma: float = 3.
    fee: float = .001
    horizon: float = 1.
    steps: int = 52
    initial_wealth: float = 1.
    initial_weight: float = .50
    action_count: int = 51

    def __post_init__(self):
        vals=[self.mu,self.r,self.sigma,self.gamma,self.fee,self.horizon,
              self.initial_wealth,self.initial_weight]
        if not np.all(np.isfinite(vals)): raise ValueError("nonfinite market parameter")
        if self.sigma<0 or self.gamma<=0 or self.horizon<=0 or self.initial_wealth<=0:
            raise ValueError("invalid volatility, risk aversion, horizon or initial wealth")
        if not 0<=self.fee<1 or not 0<=self.initial_weight<=1:
            raise ValueError("fee outside [0,1) or initial weight outside [0,1]")
        if not isinstance(self.steps,(int,np.integer)) or self.steps<1:
            raise ValueError("steps must be a positive integer")
        if not isinstance(self.action_count,(int,np.integer)) or self.action_count<2:
            raise ValueError("action_count must be at least two")

    @property
    def dt(self): return self.horizon/self.steps

    @property
    def rf(self): return float(np.exp(self.r*self.dt))

    @property
    def targets(self): return np.linspace(0.,1.,self.action_count)

    @property
    def hold_index(self): return self.action_count

def risky_gross(cfg, z):
    """Exact GBM gross return over one decision interval."""
    return np.exp((cfg.mu-.5*cfg.sigma**2)*cfg.dt+cfg.sigma*np.sqrt(cfg.dt)*np.asarray(z))

def generate_shocks(cfg, paths, seed):
    if paths<1: raise ValueError("paths must be positive")
    return np.random.default_rng(seed).standard_normal((paths,cfg.steps))

def utility(x, gamma):
    x=np.asarray(x,dtype=float)
    if np.any(x<=0): raise ValueError("positive wealth required")
    p=1.-gamma
    return np.log(x) if p==0 else np.expm1(p*np.log(x))/p

def utility_increment(x, y, gamma):
    """Stable difference U(y)-U(x), not a raw log return except gamma=1."""
    x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
    if np.any(x<=0) or np.any(y<=0): raise ValueError("positive wealth required")
    p=1.-gamma
    lr=np.log(y)-np.log(x)
    return lr if p==0 else np.exp(p*np.log(x))*np.expm1(p*lr)/p

def fee_factor(b,a,c):
    b,a=np.asarray(b,dtype=float),np.asarray(a,dtype=float)
    if not 0<=c<1 or np.any(~np.isfinite(b)) or np.any(~np.isfinite(a)) or np.any((b<0)|(b>1)) or np.any((a<0)|(a>1)):
        raise ValueError("invalid trade weight or cost")
    return np.where(a>=b,(1+c*b)/(1+c*a),(1-c*b)/(1-c*a))

class Trade(NamedTuple):
    factor: np.ndarray
    signed_fraction: np.ndarray
    signed_notional: np.ndarray
    fee_paid: np.ndarray
    wealth_after_fee: np.ndarray
    risky_holding: np.ndarray
    bank_holding: np.ndarray

def exact_trade(x,b,a,c):
    x,b,a=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(b,dtype=float),np.asarray(a,dtype=float))
    if np.any(~np.isfinite(x)) or np.any(x<=0): raise ValueError("positive finite wealth required")
    f=fee_factor(b,a,c)
    q=a*f-b
    # HOLD must be exactly zero (including off-grid holdings).
    q=np.where(a==b,0.,q)
    post=x*f
    return Trade(f,q,x*q,c*x*np.abs(q),post,post*a,post*(1-a))

class Transition(NamedTuple):
    wealth: np.ndarray
    risky_weight: np.ndarray
    fee_paid: np.ndarray
    traded_notional: np.ndarray
    risky_gross: np.ndarray
    riskfree_gross: float
    post_fee_wealth: np.ndarray

def transition(cfg, x,b,a,z):
    a=np.asarray(a,dtype=float)
    if np.any(~np.isfinite(z)): raise ValueError("nonfinite shock")
    tr=exact_trade(x,b,a,cfg.fee)
    rs=risky_gross(cfg,z)
    g=a*rs+(1-a)*cfg.rf
    # Represent the exact-drifted portfolio fraction with roundoff protection.
    bnext=np.clip(a*rs/g,0.,1.)
    return Transition(tr.wealth_after_fee*g,bnext,tr.fee_paid,np.abs(tr.signed_notional),
                      rs,cfg.rf,tr.wealth_after_fee)

def targets_for_indices(cfg, indices, current_weight):
    ids=np.asarray(indices)
    if not np.issubdtype(ids.dtype,np.integer) or np.any((ids<0)|(ids>cfg.hold_index)):
        raise ValueError("action index is not an integer in the action space")
    return np.where(ids==cfg.hold_index,current_weight,cfg.targets[np.minimum(ids,cfg.action_count-1)])

class PortfolioCore:
    """Dependency-free core with Gymnasium-style reset/step data and fixed horizon.

    Explicit shock paths are for testing/evaluation only; never exposed in observations.
    """
    def __init__(self,cfg):
        self.cfg=cfg; self.rng=np.random.default_rng(); self._active=False

    def _obs(self):
        return np.array([(self.cfg.steps-self.k)/self.cfg.steps,self.b,np.log(self.x)],dtype=np.float32)

    def reset(self,seed=None,options=None,rng=None):
        if seed is not None and rng is not None: raise ValueError("pass seed OR external rng")
        if rng is not None: self.rng=rng
        elif seed is not None: self.rng=np.random.default_rng(seed)
        options=dict(options or {})
        self.x=float(options.get("initial_wealth",self.cfg.initial_wealth))
        self.b=float(options.get("initial_weight",self.cfg.initial_weight))
        if not np.isfinite(self.x) or self.x<=0 or not 0<=self.b<=1: raise ValueError("invalid start")
        self.k=0; self._active=True; self.cumulative_fees=0.; self.cumulative_trade=0.
        path=options.get("shock_path")
        if path is None: self._path=None
        else:
            self._path=np.asarray(path,dtype=float).copy()
            if self._path.shape!=(self.cfg.steps,) or not np.all(np.isfinite(self._path)):
                raise ValueError("shock_path must be one finite shock per decision")
        return self._obs(),{"wealth":self.x,"risky_weight":self.b,"step":0}

    def step(self,action):
        if not self._active: raise RuntimeError("reset required before stepping or after termination")
        if isinstance(action,(bool,np.bool_)) or not isinstance(action,(int,np.integer)):
            raise ValueError("categorical integer action required")
        a=float(targets_for_indices(self.cfg,np.int64(action),self.b))
        z=float(self.rng.standard_normal()) if self._path is None else float(self._path[self.k])
        prev,pre_b=self.x,self.b
        t=transition(self.cfg,self.x,self.b,a,z)
        self.x=float(t.wealth); self.b=float(t.risky_weight); self.k+=1
        self.cumulative_fees+=float(t.fee_paid);self.cumulative_trade+=float(t.traded_notional)
        reward=float(utility_increment(prev,self.x,self.cfg.gamma))
        done=self.k==self.cfg.steps; self._active=not done
        info={"wealth":self.x,"pretrade_weight":pre_b,"risky_weight":self.b,"target_weight":a,
              "step":self.k,"fee_paid":float(t.fee_paid),"traded_notional":float(t.traded_notional),
              "post_fee_wealth":float(t.post_fee_wealth),"risky_gross":float(t.risky_gross),
              "riskfree_gross":self.cfg.rf,"cumulative_fees":self.cumulative_fees,"cumulative_trade":self.cumulative_trade}
        return self._obs(),reward,done,False,info
