"""Phase 3 numerical verification only. No PPO or Phase 5 held-out evaluation."""
from pathlib import Path
from dataclasses import replace
import sys,csv,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from portfolio_control.market import MarketConfig,generate_shocks
from portfolio_control.dp import solve_dp,predicted_ce,greedy_actions,normal_quadrature
from portfolio_control.market import risky_gross
from scipy.optimize import brentq
from portfolio_control.evaluation import rollout_dp

OUT=ROOT/'results';FIG=ROOT/'figures'
OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
protocol=yaml.safe_load((ROOT/'configs/protocol.yaml').read_text())
m=protocol['market'];p=protocol['portfolio'];d=protocol['dp']
BASE=MarketConfig(mu=m['annual_drift'],r=m['annual_risk_free_rate'],sigma=m['annual_volatility'],
    gamma=protocol['utility']['risk_aversion'],horizon=p['annual_horizon'],steps=p['decisions'],
    initial_wealth=p['initial_wealth'],initial_weight=p['initial_risky_fraction'],
    action_count=d['action_grid_points'])
FEES=protocol['transaction_fee_per_dollar']
RESOLUTIONS=[('matched_201_51_41',201,51,41),('quadrature_21',201,51,21),
    ('quadrature_81',201,51,81),('state_401',401,51,41),('action_101',201,101,41),
    ('action_201',201,201,41),('refined_401_101_81',401,101,81),('refined_401_201_81',401,201,81)]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':140})
NAVY='#203A5B';BLUE='#0072B2';GREEN='#009E73';ORANGE='#D55E00'

def writecsv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)

def savefig(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=220,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)

def components(mask):
    return int(np.sum(mask & ~np.r_[False,mask[:-1]]))

def save_solution(sol,fname):
    np.savez_compressed(OUT/fname,states=sol.states,values=sol.values,indices=sol.indices,
       policy_targets=sol.policy_targets,fee=sol.cfg.fee,gamma=sol.cfg.gamma,
       actions=sol.cfg.action_count,quadrature_nodes=sol.quadrature_nodes,steps=sol.cfg.steps)

def main():
    convergence=[];regions=[];policy_cmp=[];pilot=[];frictionless=[];base_solutions={};fine_solutions={}
    # A diagnostic stream, not Phase 5 test paths.
    pilot_seed=2026122403; pilot_paths=4096
    shocks=generate_shocks(BASE,pilot_paths,pilot_seed)
    for c in FEES:
        solutions={}
        for name,ns,na,nq in RESOLUTIONS:
            cfg=replace(BASE,fee=c,action_count=na)
            t0=time.perf_counter();sol=solve_dp(cfg,ns,nq);elapsed=time.perf_counter()-t0
            solutions[name]=sol
            convergence.append({'fee_bp':c*1e4,'resolution':name,'state_nodes':ns,'target_nodes':na,
                'quadrature_nodes':nq,'predicted_cew':float(predicted_ce(sol)),'solve_seconds':elapsed})
        coarse=solutions[RESOLUTIONS[0][0]];fine=solutions[RESOLUTIONS[-1][0]]
        base_solutions[c]=coarse;fine_solutions[c]=fine
        for name,sol in [('matched',coarse),('refined',fine)]:
            save_solution(sol,f"{name}_fee_{int(round(c*1e4)):02d}bp.npz")
            for k in range(sol.cfg.steps):
                mask=sol.indices[k]==sol.cfg.hold_index
                h=sol.states[mask]
                lo=float(h.min()) if len(h) else float('nan')
                hi=float(h.max()) if len(h) else float('nan')
                regions.append({'fee_bp':c*1e4,'resolution':name,'decision':k,
                   'weeks_remaining':sol.cfg.steps-k,'hold_lower':lo,'hold_upper':hi,
                   'hold_width':hi-lo if len(h) else 0.,'hold_nodes':len(h),'hold_components':components(mask)})
        b=coarse.states
        coarse_h=coarse.indices==coarse.cfg.hold_index
        fine_ids=np.array([greedy_actions(fine,k,b) for k in range(BASE.steps)])
        fine_h=fine_ids==fine.cfg.hold_index
        fine_target=np.where(fine_h,b[None,:],fine.cfg.targets[np.minimum(fine_ids,fine.cfg.action_count-1)])
        policy_cmp.append({'fee_bp':c*1e4,'hold_classification_agreement':float(np.mean(coarse_h==fine_h)),
            'mean_abs_target_difference_bp':float(1e4*np.mean(np.abs(coarse.policy_targets-fine_target))),
            'max_abs_target_difference_bp':float(1e4*np.max(np.abs(coarse.policy_targets-fine_target)))})
        rr=rollout_dp(coarse,shocks);s=rr['summary'];v=float(predicted_ce(coarse))
        pilot.append({'fee_bp':c*1e4,'paths':pilot_paths,'seed':pilot_seed,'dp_predicted_cew':v,
           **s,'cew_difference_in_mc_se':(s['cew']-v)/s['cew_monte_carlo_se']})
        # Store terminal samples only, for the reproducible Phase 3 diagnostic (not held-out test).
        np.savez_compressed(OUT/f"pilot_fee_{int(round(c*1e4)):02d}bp.npz",
            terminal_wealth=rr['terminal_wealth'],fees=rr['fees'],turnover=rr['turnover'],
            hold_fraction=rr['hold_fraction'])
        print(f"fee={c*1e4:g} bp, matched CE={predicted_ce(coarse):.9f}, refined CE={predicted_ce(fine):.9f}, pilot CE={s['cew']:.9f}",flush=True)
    for row in convergence:
        fine=float(predicted_ce(fine_solutions[row['fee_bp']/1e4]))
        row['relative_cew_diff_from_refined_bp']=1e4*(row['predicted_cew']/fine-1.)
    writecsv('dp_convergence.csv',convergence)
    writecsv('hold_regions.csv',regions)
    writecsv('policy_grid_comparison.csv',policy_cmp)
    writecsv('pilot_rollouts.csv',pilot)

    # Verify all three Bellman preference cases against the exact frictionless
    # continuous-action discrete reference from Phase 2 (independent root solving).
    for gamma in protocol['sensitivity']['risk_aversion']:
        for n in protocol['sensitivity']['frictionless_decisions']:
            cfg=replace(BASE,fee=0.,gamma=gamma,steps=n,action_count=201)
            sol=solve_dp(cfg,401,81)
            z,w=normal_quadrature(81);rs=risky_gross(cfg,z);D=rs-cfg.rf
            score=lambda a:float(w@(D*(cfg.rf+a*D)**(-gamma)))
            a=0. if score(0)<=0 else 1. if score(1)>=0 else brentq(score,0,1,xtol=5e-14)
            a_ct=float(np.clip((cfg.mu-cfg.r)/(gamma*cfg.sigma**2),0,1))
            h=cfg.r+a_ct*(cfg.mu-cfg.r)-.5*gamma*cfg.sigma**2*a_ct*a_ct
            g=cfg.rf+a*D; pp=1-gamma
            ce_discrete=np.exp(cfg.steps*(w@np.log(g))) if pp==0 else (w@g**pp)**(cfg.steps/pp)
            ce_discrete*=cfg.initial_wealth; ce_ct=cfg.initial_wealth*np.exp(h*cfg.horizon)
            value=float(predicted_ce(sol)); i=int(greedy_actions(sol,0,cfg.initial_weight))
            target=cfg.initial_weight if i==cfg.hold_index else cfg.targets[i]
            frictionless.append({'gamma':gamma,'steps':n,'continuous_target':a_ct,
                'discrete_continuous_action_target':a,'dp_initial_grid_target':target,
                'continuous_cew':ce_ct,'discrete_continuous_action_cew':ce_discrete,'gridded_dp_cew':value,
                'dp_relative_cew_diff_vs_discrete_bp':1e4*(value/ce_discrete-1.)})
    writecsv('frictionless_dp_checks.csv',frictionless)

    fig,axs=plt.subplots(2,2,figsize=(10,6.7),layout='constrained',sharex=True,sharey=True)
    cmap=LinearSegmentedColormap.from_list('allocation_change',[ORANGE,'#f7f7f7',BLUE])
    norm=TwoSlopeNorm(vmin=-.5,vcenter=0,vmax=.5)
    for ax,c in zip(axs.ravel(),FEES):
        sol=fine_solutions[c]
        diff=sol.policy_targets-sol.states[None,:]
        im=ax.imshow(diff[::-1],origin='lower',extent=[0,1,.5,52.5],aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
        rset=[r for r in regions if r['resolution']=='refined' and r['fee_bp']==c*1e4]
        rset.sort(key=lambda r:r['weeks_remaining'])
        for bound in ['hold_lower','hold_upper']:
            ax.plot([r[bound] for r in rset],[r['weeks_remaining'] for r in rset],color='#006d52',lw=.8,alpha=.95)
        ax.set_title(f"{c*1e4:g} bp per traded dollar")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks([1,13,26,39,52])
    fig.supxlabel('Pre-trade risky-asset weight');fig.supylabel('Weeks remaining')
    cb=fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.85,pad=.02)
    cb.set_label('Target minus pre-trade weight (buy +, sell −)')
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1))
    savefig(fig,'01_full_horizon_policy_heatmaps')

    fig,axs=plt.subplots(1,3,figsize=(10.5,3.5),layout='constrained',sharex=True,sharey=True)
    for ax,c in zip(axs,FEES[1:]):
        r=[x for x in regions if x['resolution']=='refined' and x['fee_bp']==c*1e4]
        r.sort(key=lambda x:x['weeks_remaining'])
        x=np.array([y['weeks_remaining'] for y in r]);l=np.array([y['hold_lower'] for y in r]);h=np.array([y['hold_upper'] for y in r])
        ax.fill_between(x,l,h,color=GREEN,alpha=.24,label='HOLD interval')
        ax.plot(x,l,color=GREEN,lw=1.7);ax.plot(x,h,color=GREEN,lw=1.7)
        ax.axhline(.5,linestyle=':',color=NAVY,alpha=.7)
        ax.set_title(f'{c*1e4:g} bp fee');ax.set(xlim=(1,52),ylim=(0,1))
        ax.set_xticks([1,13,26,39,52]);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
    axs[0].set_ylabel('Pre-trade risky weight');fig.supxlabel('Weeks remaining')
    axs[1].legend(loc='upper right',frameon=False,fontsize=9)
    savefig(fig,'02_dynamic_hold_boundaries')

    # Value convergence on relative CEW scale (signed discrepancies, no monotonicity claim).
    names=[x[0] for x in RESOLUTIONS[:-1]]
    labels=['Matched','Quad 21','Quad 81','State 401','Action 101','Action 201','401/101/81']
    fig,ax=plt.subplots(figsize=(9.5,3.8),layout='constrained')
    xx=np.arange(len(names));width=.20
    for i,(c,color) in enumerate(zip(FEES,[NAVY,BLUE,GREEN,ORANGE])):
        vals=[next(r['relative_cew_diff_from_refined_bp'] for r in convergence if r['fee_bp']==c*1e4 and r['resolution']==name) for name in names]
        ax.bar(xx+(i-1.5)*width,vals,width=width,label=f'{c*1e4:g} bp fee',color=color)
    ax.axhline(0,color=NAVY,lw=1);ax.set_xticks(xx,labels,rotation=18,ha='right')
    ax.set_ylabel('Relative CEW difference (bp)');ax.set_title('Resolution sensitivity relative to 401 states / 201 targets / 81 nodes')
    ax.legend(ncol=4,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.27));ax.grid(axis='y',alpha=.18)
    savefig(fig,'03_value_grid_sensitivity')

    fig,ax=plt.subplots(figsize=(8.9,3.7),layout='constrained')
    x=np.arange(len(FEES));v=np.array([r['dp_predicted_cew'] for r in pilot]);est=np.array([r['cew'] for r in pilot]);se=np.array([r['cew_monte_carlo_se'] for r in pilot])
    ax.plot(x,v,marker='s',color=NAVY,lw=1.6,label='Matched DP predicted CEW')
    ax.errorbar(x,est,1.96*se,fmt='o',capsize=4,color=ORANGE,label='Pilot path estimate (approx. 95% MC interval)')
    ax.set_xticks(x,[f'{c*1e4:g} bp' for c in FEES]);ax.set_ylabel('Certainty-equivalent wealth');ax.set_xlabel('Transaction fee per traded dollar')
    ax.set_title('Forward-simulation consistency check (4,096 diagnostic paths)')
    ax.legend(frameon=False,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.18));ax.grid(alpha=.17)
    savefig(fig,'04_forward_diagnostic')

    summary={
     'scope':'Full-horizon DP and forward simulator diagnostic; PPO untrained; Phase 5 held-out paths unused',
     'matched_resolution':{'state_nodes':201,'target_actions':51,'hold':True,'quadrature_nodes':41},
     'fine_resolution':{'state_nodes':401,'target_actions':201,'hold':True,'quadrature_nodes':81},
     'configurations_solved':len(convergence),'frictionless_checks':len(frictionless),'max_abs_frictionless_dp_vs_discrete_cew_bp':max(abs(row['dp_relative_cew_diff_vs_discrete_bp']) for row in frictionless),'pilot_paths':pilot_paths,'pilot_seed':pilot_seed,
     'max_abs_matched_vs_refined_cew_bp':max(abs(r['relative_cew_diff_from_refined_bp']) for r in convergence if r['resolution']==RESOLUTIONS[0][0]),
     'max_abs_any_resolution_vs_refined_cew_bp':max(abs(r['relative_cew_diff_from_refined_bp']) for r in convergence),
     'max_abs_pilot_z_from_predicted_cew':max(abs(r['cew_difference_in_mc_se']) for r in pilot),
     'all_hold_sets_connected':all(r['hold_components']<=1 for r in regions),
     'gymnasium_installed':__import__('importlib').util.find_spec('gymnasium') is not None}
    (OUT/'phase3_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
