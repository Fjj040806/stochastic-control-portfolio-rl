"""Fixed checkpoint evaluation: paired bootstrap, seed-level summaries and metrics."""
import numpy as np
from .market import utility

def ce_moment(x,gamma):
    x=np.asarray(x,dtype=float)
    if not np.all(np.isfinite(x)) or np.any(x<=0): raise ValueError('wealth must be finite and positive')
    return np.log(x) if gamma==1 else np.power(x,1-gamma)

def ce_from_moment(m,gamma):
    return np.exp(m) if gamma==1 else np.power(m,1/(1-gamma))

def ce_gap(reference,other):
    return 10000*(1-other/reference)

def bootstrap_counts(n,replicates,seed):
    """Rows are paired resample counts; same indices for all compared methods."""
    rng=np.random.default_rng(seed)
    out=np.empty((replicates,n),dtype=np.uint16)
    for i in range(replicates):
        c=np.bincount(rng.integers(0,n,size=n,dtype=np.int32),minlength=n)
        assert c.max()<=np.iinfo(np.uint16).max
        out[i]=c
    return out

def paired_bootstrap_ce(wealth,gamma,counts,batch=100):
    """wealth shape (n paths, m methods). Return (replicates,m) CEWs."""
    wealth=np.asarray(wealth,dtype=float)
    if wealth.ndim!=2 or counts.ndim!=2 or counts.shape[1]!=wealth.shape[0]:raise ValueError('shape mismatch')
    m=ce_moment(wealth,gamma)
    out=np.empty((counts.shape[0],wealth.shape[1]))
    for start in range(0,len(counts),batch):
        c=counts[start:start+batch].astype(float)
        out[start:start+batch]=ce_from_moment((c@m)/c.sum(axis=1,keepdims=True),gamma)
    return out

def intervals(x,confidence=.95):
    alpha=(1-confidence)/2
    return np.quantile(x,[alpha,1-alpha],axis=0)

def summarize_rollout(cfg,out):
    x=out['terminal_wealth'];trace=out['wealth_trace']
    r=trace[:,1:]/trace[:,:-1]-1; excess=r-(cfg.rf-1)
    sd=float(excess.std(ddof=1))
    # Pooled path-week Sharpe is descriptive; no assertion of IID step returns.
    sharpe=float(excess.mean()/sd*np.sqrt(cfg.steps/cfg.horizon)) if sd>1e-12 else None
    return {
        'expected_utility':float(utility(x,cfg.gamma).mean()),
        'mean_terminal_wealth':float(x.mean()),
        'terminal_wealth_sd':float(x.std(ddof=1)),
        'terminal_wealth_q05':float(np.quantile(x,.05)),
        'terminal_wealth_q50':float(np.quantile(x,.50)),
        'terminal_wealth_q95':float(np.quantile(x,.95)),
        'mean_turnover':float(out['turnover'].mean()),
        'mean_fees_over_initial_wealth':float(out['fees'].mean()/cfg.initial_wealth),
        'mean_exact_hold_fraction':float(out['hold_fraction'].mean()),
        'mean_max_drawdown':float(out['max_drawdown'].mean()),
        'pooled_weekly_excess_sharpe_annualized':sharpe,
    }
