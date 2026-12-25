"""Locked Phase 5 evaluation. No calls to training or checkpoint selection."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,json,hashlib,sys,time
from pathlib import Path
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,yaml
from portfolio_control.market import MarketConfig,generate_shocks,targets_for_indices
from portfolio_control.dp import solve_dp,predicted_ce
from portfolio_control.evaluation import rollout_dp
from portfolio_control.ppo import load_policy,greedy_policy,rollout_policy
from portfolio_control.inference import ce_moment,ce_from_moment,ce_gap,paired_bootstrap_ce,bootstrap_counts,intervals,summarize_rollout
OUT=ROOT/'results/phase5'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
P=yaml.safe_load((ROOT/'configs/phase5_evaluation.yaml').read_text())
LOCK=json.loads((OUT/'pre_evaluation_lock.json').read_text())
def verified_lock():
    assert LOCK['plan_sha256']==sha(ROOT/'configs/phase5_evaluation.yaml')
    assert LOCK['protocol_sha256']==sha(ROOT/'configs/protocol.yaml')
    for arm,a in LOCK['arms'].items():
        assert a['config_sha256']==sha(ROOT/a['config'])
        for m in a['models']:assert m['selected_sha256']==sha(ROOT/m['path'])
def base_cfg(s,fee,actions=51):
    protocol=yaml.safe_load((ROOT/'configs/protocol.yaml').read_text());m=protocol['market'];po=protocol['portfolio']
    return MarketConfig(mu=s['mu'],r=m['annual_risk_free_rate'],sigma=s['sigma'],gamma=s['gamma'],fee=fee/10000,
        horizon=po['annual_horizon'],steps=po['decisions'],initial_wealth=po['initial_wealth'],
        initial_weight=po['initial_risky_fraction'],action_count=actions)
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
    verified_lock()
    counts=bootstrap_counts(P['paths'],P['bootstrap_replicates'],P['bootstrap_seed'])
    np.save(OUT/'_bootstrap_counts.npy',counts,allow_pickle=False)
    print('Prepared paired bootstrap index counts. Test-shock generation not yet performed.',flush=True)
def run(s,fee):
    verified_lock();started=time.perf_counter()
    cfg=base_cfg(s,fee);shocks=generate_shocks(cfg,P['paths'],P['nominal_test_seed'])
    counts=np.load(OUT/'_bootstrap_counts.npy',mmap_mode='r',allow_pickle=False)
    assert counts.shape==(P['bootstrap_replicates'],P['paths']) and np.all(counts.sum(axis=1)==P['paths'])
    out=OUT/f'{s["id"]}_fee_{fee:02d}bp';out.mkdir(exist_ok=True)
    common={'scenario':s['id'],'fee_bp':fee,'mu':cfg.mu,'sigma':cfg.sigma,'gamma':cfg.gamma,'paths':P['paths']}
    methods=[];term=[];stats=[];fan=[];region=[];struct=[]
    def record(method,arm,seed,rr,extra=None):
        idx=len(methods);methods.append(method);term.append(rr['terminal_wealth'])
        stats.append({**common,'method':method,'arm':arm,'seed':seed,**summarize_rollout(cfg,rr),
                      'dp_predicted_cew':None if extra is None else extra})
        if s['id']=='nominal':
            tr=rr['wealth_trace'];q=np.quantile(tr,[.05,.5,.95],axis=0);mean=tr.mean(axis=0)
            for k in range(cfg.steps+1):
                fan.append({'method':method,'week':k,'mean':float(mean[k]),'q05':float(q[0,k]),'median':float(q[1,k]),'q95':float(q[2,k])})
        return idx
    for key,params in [('matched_dp',P['matched_dp']),('refined_dp',P['refined_dp'])]:
        dc=replace(cfg,action_count=params['actions']);sol=solve_dp(dc,params['states'],params['quadrature'])
        rr=rollout_dp(sol,shocks);record(key,key,None,rr,float(predicted_ce(sol)))
        for k,ids in enumerate(sol.indices):
            h=ids==dc.hold_index;hold=sol.states[h];components=int(np.sum(h&~np.r_[False,h[:-1]]))
            region.append({**common,'method':key,'decision':k,'weeks_remaining':dc.steps-k,
                'hold_fraction_of_grid':float(h.mean()),'hold_lower':float(hold.min()) if len(hold) else None,
                'hold_upper':float(hold.max()) if len(hold) else None,'hold_components':components,
                'hold_width_span':float(hold.max()-hold.min()) if len(hold) else 0.,
                'target_at_initial_weight':float(sol.policy_targets[k,np.argmin(abs(sol.states-cfg.initial_weight))])})
        if key=='matched_dp':matched_sol=sol
    record('buy_hold','buy_hold',None,rollout_policy(cfg,shocks,lambda k,b,x:np.full(len(b),cfg.hold_index,dtype=int)))
    target=float(np.clip((cfg.mu-cfg.r)/(cfg.gamma*cfg.sigma**2),0,1))
    idx=int(np.argmin(np.abs(cfg.targets-target)))
    record('merton_grid','merton_grid',None,rollout_policy(cfg,shocks,lambda k,b,x:np.full(len(b),idx,dtype=int)))
    # Grid diagnostics at X=1; independent from stochastic path evaluation.
    states=matched_sol.states;dp_mask=matched_sol.indices==cfg.hold_index
    for arm,a in LOCK['arms'].items():
        settings=yaml.safe_load((ROOT/a['config']).read_text())
        for m in a['models']:
            if m['fee_bp']!=fee:continue
            actor,_=load_policy(ROOT/m['path'],settings=settings)
            policy=lambda k,b,x:greedy_policy(actor,cfg,k,b,x)
            name=f'{arm}_{m["seed"]}'
            record(name,arm,m['seed'],rollout_policy(cfg,shocks,policy))
            ids=np.array([policy(k,states,np.ones_like(states)) for k in range(cfg.steps)])
            mask=ids==cfg.hold_index; union=int(np.sum(mask|dp_mask))
            tgt=targets_for_indices(cfg,ids,states[None,:])
            struct.append({**common,'arm':arm,'seed':m['seed'],'grid_states':len(states),'time_steps':cfg.steps,
                'hold_iou':float(np.sum(mask&dp_mask)/union) if union else 1.,
                'hold_grid_fraction':float(mask.mean()),'dp_hold_grid_fraction':float(dp_mask.mean()),
                'target_mae_percentage_points':float(100*np.mean(np.abs(tgt-matched_sol.policy_targets))),
                'hold_agreement':float(np.mean(mask==dp_mask))})
    assert len(methods)==14 and len(set(methods))==14
    terminal=np.stack(term,axis=1)
    ces=ce_from_moment(ce_moment(terminal,cfg.gamma).mean(0),cfg.gamma)
    bc=paired_bootstrap_ce(terminal,cfg.gamma,counts)
    gaps=ce_gap(ces[0],ces);bg=ce_gap(bc[:,0,None],bc)
    ce_ci=intervals(bc,P['bootstrap_confidence']);gap_ci=intervals(bg,P['bootstrap_confidence'])
    for i,row in enumerate(stats):
        row.update({'cew':float(ces[i]),'cew_ci_low':float(ce_ci[0,i]),'cew_ci_high':float(ce_ci[1,i]),
           'dp_gap_bp':float(gaps[i]),'dp_gap_ci_low':float(gap_ci[0,i]),'dp_gap_ci_high':float(gap_ci[1,i])})
    groups=[]
    for arm in ['matched_dp','refined_dp','buy_hold','merton_grid','standard_ppo','ordered_ppo']:
        j=np.array([i for i,m in enumerate(stats) if m['arm']==arm]);assert len(j)==(5 if 'ppo' in arm else 1)
        c=ces[j];g=gaps[j];cb=bc[:,j].mean(1);gb=bg[:,j].mean(1)
        ci=intervals(cb,P['bootstrap_confidence']);gi=intervals(gb,P['bootstrap_confidence'])
        # Conditional mean contrasts use paired paths and fixed seeds, not a mixed ensemble portfolio.
        bm=ce_gap(bc[:,3],cb);bb=ce_gap(bc[:,2],cb)
        cm=intervals(bm,P['bootstrap_confidence']);ch=intervals(bb,P['bootstrap_confidence'])
        vals={k:float(np.mean([stats[i][k] for i in j])) for k in ['expected_utility','mean_terminal_wealth','terminal_wealth_sd','terminal_wealth_q05',
                'terminal_wealth_q50','terminal_wealth_q95','mean_turnover','mean_fees_over_initial_wealth','mean_exact_hold_fraction','mean_max_drawdown',
                'pooled_weekly_excess_sharpe_annualized']}
        groups.append({**common,'arm':arm,'trained_seed_count':len(j) if 'ppo' in arm else 0,**vals,
            'cew_mean':float(c.mean()),'cew_seed_sd':float(c.std(ddof=1)) if len(j)>1 else 0.,'cew_ci_low':float(ci[0]),'cew_ci_high':float(ci[1]),
            'dp_gap_mean_bp':float(g.mean()),'dp_gap_seed_sd_bp':float(g.std(ddof=1)) if len(j)>1 else 0.,
            'dp_gap_ci_low':float(gi[0]),'dp_gap_ci_high':float(gi[1]),'dp_gap_seed_min':float(g.min()),'dp_gap_seed_max':float(g.max()),
            'merton_gap_mean_bp':float(ce_gap(ces[3],c.mean())),'merton_gap_ci_low':float(cm[0]),'merton_gap_ci_high':float(cm[1]),
            'buy_hold_gap_mean_bp':float(ce_gap(ces[2],c.mean())),'buy_hold_gap_ci_low':float(ch[0]),'buy_hold_gap_ci_high':float(ch[1])})
    j_std=[i for i,row in enumerate(stats) if row['arm']=='standard_ppo'];j_ord=[i for i,row in enumerate(stats) if row['arm']=='ordered_ppo']
    contrast=10000*(bc[:,j_ord].mean(1)-bc[:,j_std].mean(1))/bc[:,0]
    ci=intervals(contrast,P['bootstrap_confidence'])
    diff={'scenario':s['id'],'fee_bp':fee,'ordered_minus_standard_cew_bp_relative_dp':float(10000*(ces[j_ord].mean()-ces[j_std].mean())/ces[0]),
          'conditional_path_ci_low':float(ci[0]),'conditional_path_ci_high':float(ci[1])}
    write(out/'methods.csv',stats);write(out/'groups.csv',groups);write(out/'dp_regions.csv',region);write(out/'structures.csv',struct)
    if fan:write(out/'wealth_fan.csv',fan)
    np.savez_compressed(out/'terminal_wealth.npz',wealth=terminal,methods=np.array(methods))
    # Preserve conditional bootstrap output for full validation (small).
    np.savez_compressed(out/'bootstrap_cew.npz',cew=bc,methods=np.array(methods))
    (out/'contrast.json').write_text(json.dumps(diff,indent=2))
    meta={**common,'test_seed':P['nominal_test_seed'],'shock_sha256':hashlib.sha256(shocks.tobytes()).hexdigest(),
        'method_count':len(methods),'bootstrap_replicates':P['bootstrap_replicates'],'bootstrap_seed':P['bootstrap_seed'],
        'merton_continuous_target':target,'merton_grid_target':float(cfg.targets[idx]),'selected_model_count':10,
        'plan_sha256':LOCK['plan_sha256'],'elapsed_seconds':time.perf_counter()-started}
    (out/'completed.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--scenario');ap.add_argument('--fee',type=int);a=ap.parse_args()
    if a.prepare:prepare()
    else:
        assert a.fee in P['fees_bp'];run(next(s for s in P['scenarios'] if s['id']==a.scenario),a.fee)
