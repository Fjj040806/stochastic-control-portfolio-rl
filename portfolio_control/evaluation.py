"""Paired-path rollouts and economically matched statistics; no training."""
import numpy as np
from .market import transition,targets_for_indices,utility
from .dp import greedy_actions

def certainty_equivalent(x,gamma):
    x=np.asarray(x,dtype=float); p=1-gamma
    if np.any(x<=0): raise ValueError("nonpositive terminal wealth")
    moment=np.log(x) if p==0 else x**p
    m=moment.mean()
    ce=np.exp(m) if p==0 else m**(1/p)
    se_m=moment.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else 0.
    se=ce*se_m if p==0 else abs(ce/(p*m))*se_m
    return float(ce),float(se)

def rollout_dp(sol,shocks):
    cfg=sol.cfg;shocks=np.asarray(shocks,dtype=float)
    if shocks.ndim!=2 or shocks.shape[1]!=cfg.steps: raise ValueError("shocks must have shape (paths,steps)")
    paths=shocks.shape[0]
    x=np.full(paths,cfg.initial_wealth); b=np.full(paths,cfg.initial_weight)
    fees=np.zeros(paths);trade=np.zeros(paths);turnover=np.zeros(paths);holds=np.zeros(paths,dtype=int)
    wealth_trace=np.empty((paths,cfg.steps+1));wealth_trace[:,0]=x; peak=x.copy();drawdown=np.zeros(paths)
    for k in range(cfg.steps):
        ids=greedy_actions(sol,k,b)
        a=targets_for_indices(cfg,ids,b)
        t=transition(cfg,x,b,a,shocks[:,k]); holds+=(ids==cfg.hold_index)
        fees+=t.fee_paid;trade+=t.traded_notional;turnover+=t.traded_notional/x
        x,b=t.wealth,t.risky_weight
        wealth_trace[:,k+1]=x
        peak=np.maximum(peak,x); drawdown=np.maximum(drawdown,1-x/peak)
    ce,se=certainty_equivalent(x,cfg.gamma)
    return {"terminal_wealth":x,"fees":fees,"traded_notional":trade,"turnover":turnover,
            "wealth_trace":wealth_trace,"hold_fraction":holds/cfg.steps,"max_drawdown":drawdown,
            "summary":{"cew":ce,"cew_monte_carlo_se":se,"expected_utility":float(np.mean(utility(x,cfg.gamma))),
                       "mean_terminal_wealth":float(x.mean()),"mean_fees_over_initial_wealth":float(fees.mean()/cfg.initial_wealth),
                       "mean_turnover":float(turnover.mean()),"mean_hold_fraction":float((holds/cfg.steps).mean()),
                       "mean_max_drawdown":float(drawdown.mean())}}
