"""Post-test diagnostic, not model selection: known GBM buy-and-hold population CEW."""
from pathlib import Path
import csv,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from portfolio_control.dp import normal_quadrature
from portfolio_control.inference import ce_moment,ce_from_moment,ce_gap
OUT=ROOT/'results/phase5'
with (OUT/'methods_all.csv').open() as f:rows=list(csv.DictReader(f))
def pop_ce(mu,sigma,gamma,n):
    z,w=normal_quadrature(n)
    # Initial wealth 1, risky weight 0.5, one-year horizon, rate 0.02.
    x=.5*np.exp((mu-.5*sigma**2)+sigma*z)+.5*np.exp(.02)
    return float(ce_from_moment(w@ce_moment(x,gamma),gamma))
data=[]
for r in rows:
    if r['arm']!='matched_dp':continue
    s=r['scenario'];fee=int(r['fee_bp']);mu=float(r['mu']);sigma=float(r['sigma']);gamma=float(r['gamma'])
    bh=next(q for q in rows if q['scenario']==s and int(q['fee_bp'])==fee and q['arm']=='buy_hold')
    fine=next(q for q in rows if q['scenario']==s and int(q['fee_bp'])==fee and q['arm']=='refined_dp')
    ce81=pop_ce(mu,sigma,gamma,81);ce161=pop_ce(mu,sigma,gamma,161)
    data.append({'scenario':s,'fee_bp':fee,'bh_population_cew_81':ce81,'bh_population_cew_161':ce161,
        'matched_dp_predicted_cew':float(r['dp_predicted_cew']),'refined_dp_predicted_cew':float(fine['dp_predicted_cew']),
        'population_gap_vs_matched_dp_bp':float(ce_gap(float(r['dp_predicted_cew']),ce161)),
        'heldout_gap_vs_matched_dp_bp':float(bh['dp_gap_bp']),
        'heldout_ci_low':float(bh['dp_gap_ci_low']),'heldout_ci_high':float(bh['dp_gap_ci_high'])})
with (OUT/'buy_hold_population_check.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
for r in data:
    if r['scenario']=='nominal':print(r)
