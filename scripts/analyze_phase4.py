"""Phase 4 validation diagnostics and policy maps. No Phase 5 test stream."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,csv,json,hashlib
from pathlib import Path
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import yaml,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
from portfolio_control.market import MarketConfig,generate_shocks,targets_for_indices
from portfolio_control.dp import solve_dp,greedy_actions,predicted_ce
from portfolio_control.ppo import load_policy,greedy_policy,action_probabilities,rollout_policy
from portfolio_control.evaluation import rollout_dp
STRUCTURED='--structured' in sys.argv
CONFIG=ROOT/'configs'/('phase4_structured.yaml' if STRUCTURED else 'phase4_ppo.yaml')
H=yaml.safe_load(CONFIG.read_text())
P=yaml.safe_load((ROOT/'configs/protocol.yaml').read_text())
m=P['market'];po=P['portfolio']
BASE=MarketConfig(mu=m['annual_drift'],r=m['annual_risk_free_rate'],sigma=m['annual_volatility'],gamma=P['utility']['risk_aversion'],
   steps=po['decisions'],horizon=po['annual_horizon'],initial_wealth=po['initial_wealth'],
   initial_weight=po['initial_risky_fraction'],action_count=P['dp']['action_grid_points'])
OUT=ROOT/'results'/('phase4_structured' if STRUCTURED else 'phase4');FIG=ROOT/'figures'
FEES=H['fees_bp'];SEEDS=H['training_seeds']
COLORS=['#0072B2','#009E73','#D55E00','#835BB0','#68737D']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.titleweight':'bold','figure.dpi':140})
def save(fig,name):
    if STRUCTURED: name=f'{int(name[:2])+4:02d}_structured_'+name[3:]
    fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paired_gap(dp,ppo,gamma):
    p=1-gamma
    u,v=(np.log(dp),np.log(ppo)) if p==0 else (dp**p,ppo**p)
    c1,c2=(np.exp(u.mean()),np.exp(v.mean())) if p==0 else (u.mean()**(1/p),v.mean()**(1/p))
    # delta-method influence for 1e4(1 - CE_PPO/CE_DP), paired paths.
    if p==0: infl=1e4*c2/c1*((u-u.mean())-(v-v.mean()))
    else: infl=1e4*c2/c1/p*((u-u.mean())/u.mean()-(v-v.mean())/v.mean())
    return float(1e4*(1-c2/c1)),float(infl.std(ddof=1)/np.sqrt(len(infl)))
def main():
    val=generate_shocks(BASE,H['validation_paths'],H['validation_seed'])
    rows=[];structure=[];baseline=[];all_logs={};maps={};manifest_rows=[]
    for fee in FEES:
        cfg=replace(BASE,fee=fee/1e4);sol=solve_dp(cfg,201,41)
        dp=rollout_dp(sol,val);dpce=dp['summary']['cew']
        dpidx=sol.indices;dp_t=sol.policy_targets;states=sol.states
        # Nominal wealth (homogeneous true control); PPO can vary with wealth.
        maps[fee]={'dp':dp_t-states[None,:]}; bmask=dpidx==cfg.hold_index
        for method,pol in [('Buy-and-hold',lambda k,b,x:np.full(len(b),cfg.hold_index,dtype=int)),('Merton-grid',lambda k,b,x:np.full(len(b),25,dtype=int))]:
            rr=rollout_policy(cfg,val,pol)
            gap,se=paired_gap(dp['terminal_wealth'],rr['terminal_wealth'],cfg.gamma)
            baseline.append({'fee_bp':fee,'method':method,'validation_cew':rr['cew'],'dp_gap_bp':gap,'paired_gap_se_bp':se,
                             'turnover':rr['mean_turnover'],'hold_fraction':rr['mean_hold_fraction']})
        baseline.append({'fee_bp':fee,'method':'Matched DP','validation_cew':dpce,'dp_gap_bp':0.,'paired_gap_se_bp':0.,
                        'turnover':dp['summary']['mean_turnover'],'hold_fraction':dp['summary']['mean_hold_fraction']})
        phase=[]
        for seed in SEEDS:
            d=OUT/f'fee_{fee:02d}bp_seed_{seed}'
            meta=json.loads((d/'manifest.json').read_text())
            assert meta['test_stream_used'] is False
            assert meta['config_sha256']==hashlib.sha256(CONFIG.read_bytes()).hexdigest()
            assert meta['selected_sha256']==hashlib.sha256((d/'selected.npz').read_bytes()).hexdigest()
            assert meta['final_sha256']==hashlib.sha256((d/'final.npz').read_bytes()).hexdigest()
            actor,_=load_policy(d/'selected.npz',settings=H);frozen,_=load_policy(d/'final.npz',settings=H)
            pp=rollout_policy(cfg,val,lambda k,b,x:greedy_policy(actor,cfg,k,b,x))
            ff=rollout_policy(cfg,val,lambda k,b,x:greedy_policy(frozen,cfg,k,b,x))
            assert abs(pp['cew']-meta['selected_validation_cew'])<1e-12
            with (d/'training.csv').open() as f:l=list(csv.DictReader(f))
            assert len(l)==H['updates']+1
            eligible=[r for r in l if bool(r.get('val_cew')) and int(r['update'])>0]
            expected=max(eligible,key=lambda r:float(r['val_cew']))
            assert int(expected['update'])==meta['selected_update']
            all_logs[(fee,seed)]=l
            gap,se=paired_gap(dp['terminal_wealth'],pp['terminal_wealth'],cfg.gamma)
            row={'fee_bp':fee,'seed':seed,'selected_update':meta['selected_update'],'transitions':meta['transitions'],
                 'validation_cew':pp['cew'],'final_validation_cew':ff['cew'],'dp_validation_cew':dpce,
                 'dp_gap_bp':gap,'paired_gap_se_bp':se,'turnover':pp['mean_turnover'],
                 'exact_hold_fraction':pp['mean_hold_fraction'],'fees_over_initial_wealth':pp['mean_fees']}
            rows.append(row);phase.append(row);manifest_rows.append(meta)
            ids=np.array([greedy_policy(actor,cfg,k,states,np.ones_like(states)) for k in range(cfg.steps)])
            probs=np.array([action_probabilities(actor,cfg,k,states,np.ones_like(states)) for k in range(cfg.steps)])
            tgt=targets_for_indices(cfg,ids,states[None,:]);hmask=ids==cfg.hold_index
            union=np.sum(bmask|hmask);iou=float(np.sum(bmask&hmask)/union) if union else 1.
            idx_low=np.array([greedy_policy(actor,cfg,k,states,np.full_like(states,.8)) for k in range(cfg.steps)])
            idx_high=np.array([greedy_policy(actor,cfg,k,states,np.full_like(states,1.2)) for k in range(cfg.steps)])
            structure.append({'fee_bp':fee,'seed':seed,'state_grid_nodes':len(states),'time_nodes':cfg.steps,
               'target_mae_percentage_points':float(100*np.mean(np.abs(tgt-dp_t))),
               'hold_iou':iou,'hold_classification_agreement':float(np.mean(hmask==bmask)),
               'ppo_hold_grid_fraction':float(hmask.mean()),'dp_hold_grid_fraction':float(bmask.mean()),
               'ppo_mean_hold_probability':float(probs[:,:,-1].mean()),
               'action_agreement':float(np.mean(ids==dpidx)),
               'wealth_08_12_action_agreement':float(np.mean(idx_low==idx_high))})
            maps[fee][seed]=(tgt-states[None,:],hmask,probs[:,:,-1])
        print(f'{fee}bp: '+', '.join(f'{r["seed"]}: {r["dp_gap_bp"]:.2f}bp gap' for r in phase),flush=True)
    write('validation_by_seed.csv',rows);write('policy_structure.csv',structure);write('validation_baselines.csv',baseline)
    aggregate=[]
    for fee in FEES:
        a=[r for r in rows if r['fee_bp']==fee];s=[r for r in structure if r['fee_bp']==fee]
        r={'fee_bp':fee,'n_seeds':len(a),'dp_validation_cew':a[0]['dp_validation_cew']}
        for key in ['validation_cew','final_validation_cew','dp_gap_bp','turnover','exact_hold_fraction','fees_over_initial_wealth']:
            z=np.array([i[key] for i in a]);r[key+'_mean']=float(z.mean());r[key+'_sd']=float(z.std(ddof=1));r[key+'_min']=float(z.min());r[key+'_max']=float(z.max())
        for key in ['target_mae_percentage_points','hold_iou','ppo_hold_grid_fraction','dp_hold_grid_fraction','wealth_08_12_action_agreement']:
            z=np.array([i[key] for i in s]);r[key+'_mean']=float(z.mean());r[key+'_sd']=float(z.std(ddof=1))
        med=sorted(a,key=lambda r:(r['validation_cew'],r['seed']))[len(a)//2]['seed']
        r['median_validation_seed']=med;aggregate.append(r)
    write('validation_aggregate.csv',aggregate)
    (OUT/'frozen_manifest.json').write_text(json.dumps({'scope':'validation-selected PPO; no held-out test use',
      'model_count':len(manifest_rows),'total_transitions':sum(m['transitions'] for m in manifest_rows),
      'validation_seed':H['validation_seed'],'test_seed_reserved':H['final_test_seed_reserved'],
      'selection':H['checkpoint_selection'],'models':manifest_rows},indent=2))
    # 1. Learning curves: validation CEW minus matched DP (same validation paths); no test.
    fig,axs=plt.subplots(2,2,figsize=(10,6.6),sharex=True,layout='constrained')
    for ax,fee in zip(axs.ravel(),FEES):
        reference=next(r['dp_validation_cew'] for r in rows if r['fee_bp']==fee)
        allx=[];ally=[]
        for color,seed in zip(COLORS,SEEDS):
            ll=[r for r in all_logs[(fee,seed)] if r.get('val_cew')]
            x=np.array([float(r['env_steps']) for r in ll])/1e6;y=1e4*(np.array([float(r['val_cew']) for r in ll])/reference-1)
            allx.append(x);ally.append(y);ax.plot(x,y,alpha=.7,lw=1.2,color=color,label=str(seed))
        ax.plot(allx[0],np.mean(ally,axis=0),color='black',lw=2.1,label='Seed mean')
        ax.axhline(0,color='#888888',ls='--',lw=1);ax.set_title(f'{fee} bp');ax.grid(alpha=.17)
        ax.set_ylabel('CEW relative to DP (bp)')
    for ax in axs[-1]:ax.set_xlabel('Training transitions (million)')
    axs[0,0].legend(fontsize=8,ncol=2,loc='lower right')
    fig.suptitle('Deterministic validation learning curves | fixed independent validation paths',fontweight='bold',fontsize=13)
    save(fig,'05_ppo_validation_learning')
    # 2. Actual selected policies, median seed (not selected by map quality).
    fig,axs=plt.subplots(4,2,figsize=(9,10),layout='constrained',sharex=True,sharey=True)
    cmap=LinearSegmentedColormap.from_list('change',['#D55E00','#f7f7f7','#0072B2'])
    norm=TwoSlopeNorm(vmin=-.5,vcenter=0,vmax=.5)
    for i,fee in enumerate(FEES):
        med=aggregate[i]['median_validation_seed'];m=maps[fee][med]
        for j,arr in enumerate([maps[fee]['dp'],m[0]]):
            ax=axs[i,j];im=ax.imshow(arr[::-1],origin='lower',extent=[0,1,.5,52.5],aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
            ax.set_title(f'{fee} bp | '+('Matched DP' if j==0 else f'PPO seed {med}'))
            ax.set_ylabel('Weeks remaining');ax.xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs[-1]:ax.set_xlabel('Pre-trade risky weight')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Target minus pre-trade weight',shrink=.73)
    fig.suptitle('Greedy policy maps at initial wealth 1 | median validation seed',fontsize=13,fontweight='bold')
    save(fig,'06_ppo_vs_dp_policy_maps')
    # 3. Selected checkpoints, validation paired gaps and diagnostic turnover.
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for i,fee in enumerate(FEES):
        ar=[r for r in rows if r['fee_bp']==fee]
        y=np.array([r['dp_gap_bp'] for r in ar])
        axs[0].scatter(i+np.linspace(-.16,.16,len(y)),y,c=COLORS,s=38,zorder=3)
        axs[0].errorbar(i,y.mean(),yerr=y.std(ddof=1),fmt='D',color='black',capsize=4,zorder=4)
        y=np.array([r['turnover'] for r in ar]);axs[1].scatter(i+np.linspace(-.16,.16,len(y)),y,c=COLORS,s=38,zorder=3)
        axs[1].errorbar(i,y.mean(),yerr=y.std(ddof=1),fmt='D',color='black',capsize=4,zorder=4)
        b=next(r for r in baseline if r['fee_bp']==fee and r['method']=='Matched DP')
        axs[1].scatter(i,b['turnover'],marker='x',color='#009E73',s=75,zorder=5,label='Matched DP' if i==0 else None)
    for ax in axs:ax.set_xticks(range(len(FEES)),[f'{x} bp' for x in FEES]);ax.grid(axis='y',alpha=.2);ax.set_xlabel('Proportional fee')
    axs[0].axhline(0,ls='--',color='#888888');axs[0].set_ylabel('DP minus PPO CEW (bp)');axs[0].set_title('Validation gap')
    axs[1].set_ylabel('Cumulative turnover');axs[1].set_title('Turnover on validation paths');axs[1].legend()
    fig.suptitle('Five independent seeds | diamonds = mean ± seed SD',fontsize=13,fontweight='bold')
    save(fig,'07_ppo_validation_gap_turnover')
    # 4. Exact HOLD identification over full uniform state grid and validation paths.
    fig,axs=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for i,fee in enumerate(FEES):
        s=[r for r in structure if r['fee_bp']==fee];y=np.array([r['hold_iou'] for r in s])
        axs[0].scatter(i+np.linspace(-.16,.16,len(y)),y,c=COLORS,s=38)
        axs[0].errorbar(i,y.mean(),yerr=y.std(ddof=1),color='black',fmt='D',capsize=4)
        ar=[r for r in rows if r['fee_bp']==fee];y=np.array([r['exact_hold_fraction'] for r in ar])
        axs[1].scatter(i+np.linspace(-.16,.16,len(y)),y,c=COLORS,s=38)
        axs[1].errorbar(i,y.mean(),yerr=y.std(ddof=1),color='black',fmt='D',capsize=4)
        b=next(r for r in baseline if r['fee_bp']==fee and r['method']=='Matched DP')
        axs[1].scatter(i,b['hold_fraction'],marker='x',color='#009E73',s=75,label='Matched DP' if i==0 else None)
    for ax in axs:
        ax.set_ylim(-.035,1.035);ax.set_xticks(range(len(FEES)),[f'{x} bp' for x in FEES]);ax.grid(axis='y',alpha=.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Proportional fee')
    axs[0].set_title('Exact HOLD region overlap');axs[0].set_ylabel('Intersection / union (grid)')
    axs[1].set_title('Realized HOLD action rate');axs[1].set_ylabel('Share of validation decisions');axs[1].legend()
    fig.suptitle('HOLD behavior is not equivalent to low CEW gap',fontsize=13,fontweight='bold')
    save(fig,'08_ppo_hold_diagnostics')
    print('Frozen manifest and all four figures written.',flush=True)
if __name__=='__main__':main()
