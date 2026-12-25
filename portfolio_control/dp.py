"""Homogeneous Bellman recursion. Gridded states and targets + explicit HOLD."""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.hermite import hermgauss
from .market import MarketConfig, fee_factor, risky_gross, targets_for_indices

@dataclass
class DPSolution:
    cfg: MarketConfig
    states: np.ndarray
    values: np.ndarray
    indices: np.ndarray
    policy_targets: np.ndarray
    quadrature_nodes: int
    quadrature_z: np.ndarray
    quadrature_w: np.ndarray

def normal_quadrature(n):
    if n<3: raise ValueError("quadrature requires >=3 nodes")
    nodes,w=hermgauss(n)
    return np.sqrt(2)*nodes,w/np.sqrt(np.pi)

def _expected(cfg,targets,z,w,state_grid,next_v):
    a=np.asarray(targets).reshape(-1,1)
    rs=risky_gross(cfg,z).reshape(1,-1)
    g=cfg.rf+a*(rs-cfg.rf)
    bnext=np.clip(a*rs/g,0,1)
    cont=np.interp(bnext,state_grid,next_v)
    p=1-cfg.gamma
    return np.sum(w*(np.log(g)+cont),axis=1) if p==0 else np.sum(w*g**p*cont,axis=1)

def _select(cfg,b,fixed,hold,tol=2e-13):
    p=1-cfg.gamma
    f=fee_factor(b[:,None],cfg.targets[None,:],cfg.fee)
    v=np.log(f)+fixed[None,:] if p==0 else f**p*fixed[None,:]
    idx=np.argmin(v,axis=1) if p<0 else np.argmax(v,axis=1)
    best=v[np.arange(len(b)),idx]
    # Prefer HOLD on ties, including exact grid-weight matches; avoid fake turnover.
    hold_wins=hold<=best+tol*np.maximum(1.,np.abs(best)) if p<0 else hold>=best-tol*np.maximum(1.,np.abs(best))
    return np.where(hold_wins,cfg.hold_index,idx),np.where(hold_wins,hold,best)

def solve_dp(cfg, state_count=201, quadrature_nodes=41):
    if state_count<3: raise ValueError("at least three state nodes required")
    b=np.linspace(0.,1.,state_count)
    z,w=normal_quadrature(quadrature_nodes)
    n=cfg.steps;p=1-cfg.gamma
    v=np.empty((n+1,state_count)); v[-1]=0. if p==0 else 1.
    ids=np.empty((n,state_count),dtype=np.int16 if cfg.action_count<32767 else np.int32)
    for k in range(n-1,-1,-1):
        fixed=_expected(cfg,cfg.targets,z,w,b,v[k+1])
        hold=_expected(cfg,b,z,w,b,v[k+1])
        ids[k],v[k]=_select(cfg,b,fixed,hold)
    tgt=targets_for_indices(cfg,ids,b[None,:])
    return DPSolution(cfg,b,v,ids,tgt,quadrature_nodes,z,w)

def greedy_actions(sol,k,current_weight):
    """Greedy reevaluation from the numerical continuation, not interpolated actions."""
    b=np.asarray(current_weight,dtype=float); shape=b.shape; flat=b.reshape(-1)
    if not 0<=k<sol.cfg.steps or np.any(~np.isfinite(flat)) or np.any((flat<0)|(flat>1)):
        raise ValueError("invalid time or state")
    cfg=sol.cfg; future=sol.values[k+1]
    fixed=_expected(cfg,cfg.targets,sol.quadrature_z,sol.quadrature_w,sol.states,future)
    # Chunk to keep memory bounded on large path batches.
    ids=[]
    for i in range(0,len(flat),2048):
        cur=flat[i:i+2048]
        hold=_expected(cfg,cur,sol.quadrature_z,sol.quadrature_w,sol.states,future)
        ids.append(_select(cfg,cur,fixed,hold)[0])
    return np.concatenate(ids).reshape(shape) if len(flat) else np.empty(shape,dtype=int)

def predicted_ce(sol, x=None,b=None):
    x=sol.cfg.initial_wealth if x is None else x
    b=sol.cfg.initial_weight if b is None else b
    val=np.interp(b,sol.states,sol.values[0])
    p=1-sol.cfg.gamma
    return x*np.exp(val) if p==0 else x*val**(1/p)
