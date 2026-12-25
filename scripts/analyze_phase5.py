"""Aggregate locked evaluation and generate publication-quality figures."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from portfolio_control.inference import ce_gap,ce_moment,ce_from_moment,intervals
P=yaml.safe_load((ROOT/'configs/phase5_evaluation.yaml').read_text());OUT=ROOT/'results/phase5';FIG=ROOT/'figures'
FEES=P['fees_bp'];SCEN=P['scenarios'];ARMS=['matched_dp','refined_dp','buy_hold','merton_grid','standard_ppo','ordered_ppo']
labels={'matched_dp':'Matched DP','refined_dp':'Refined DP','buy_hold':'Buy-and-hold','merton_grid':'Merton grid',
 'standard_ppo':'Standard PPO','ordered_ppo':'Ordered PPO'}
colors={'matched_dp':'#263C59','refined_dp':'#62758C','buy_hold':'#009E73','merton_grid':'#D55E00',
 'standard_ppo':'#0072B2','ordered_ppo':'#A4508B'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
     'axes.titleweight':'bold','figure.dpi':145})
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=220,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',facecolor='white');plt.close(fig)
def get(rows,s,fee,arm):
    return next(r for r in rows if r['scenario']==s and int(r['fee_bp'])==fee and r['arm']==arm)
def floatcol(rows,k):return np.array([float(r[k]) for r in rows])
def main():
    methods=[];groups=[];regions=[];structures=[];contrasts=[];meta=[]
    for s in SCEN:
        for f in FEES:
            out=OUT/f'{s["id"]}_fee_{f:02d}bp';m=json.loads((out/'completed.json').read_text())
            assert m['test_seed']==P['nominal_test_seed'] and m['method_count']==14 and m['paths']==P['paths']
            assert m['plan_sha256']==hashlib.sha256((ROOT/'configs/phase5_evaluation.yaml').read_bytes()).hexdigest()
            a=read(out/'methods.csv');g=read(out/'groups.csv')
            assert len(a)==14 and len(g)==6 and len(set(r['method'] for r in a))==14
            # Verify archived path data against the metrics, and paired conditional intervals.
            with np.load(out/'terminal_wealth.npz',allow_pickle=False) as z:
                x=z['wealth'];names=z['methods'];assert x.shape==(P['paths'],14) and np.array_equal(names,[r['method'] for r in a])
                ce=ce_from_moment(ce_moment(x,s['gamma']).mean(0),s['gamma'])
                np.testing.assert_allclose(ce,floatcol(a,'cew'),atol=1e-13,rtol=1e-13)
            with np.load(out/'bootstrap_cew.npz',allow_pickle=False) as z:
                boot=z['cew'];assert boot.shape==(P['bootstrap_replicates'],14) and np.array_equal(z['methods'],names)
                q=intervals(ce_gap(boot[:,0,None],boot));np.testing.assert_allclose(q[0],floatcol(a,'dp_gap_ci_low'),atol=1e-8)
                np.testing.assert_allclose(q[1],floatcol(a,'dp_gap_ci_high'),atol=1e-8)
                for r in g:
                    j=[i for i,t in enumerate(a) if t['arm']==r['arm']]
                    q=intervals(ce_gap(boot[:,0,None],boot[:,j]).mean(1))
                    np.testing.assert_allclose(q,[float(r['dp_gap_ci_low']),float(r['dp_gap_ci_high'])],atol=1e-8)
            methods+=a;groups+=g;regions+=read(out/'dp_regions.csv');structures+=read(out/'structures.csv');contrasts.append(json.loads((out/'contrast.json').read_text()));meta.append(m)
    assert len(methods)==448 and len(groups)==192 and len(meta)==32 and len(set(m['shock_sha256'] for m in meta))==1
    for name,rows in [('methods_all.csv',methods),('groups_all.csv',groups),('dp_regions_all.csv',regions),
                      ('policy_structure_all.csv',structures),('architecture_contrasts.csv',contrasts),('execution_manifest.csv',meta)]:
        write(OUT/name,rows)
    nom=[r for r in groups if r['scenario']=='nominal'];write(OUT/'nominal_summary.csv',nom)
    # 1. Nominal comparison: conditional path bootstrap intervals plus individual trained seed markers.
    fig,axs=plt.subplots(2,2,figsize=(11,6.8),sharex=False,layout='constrained')
    plot_arms=['refined_dp','buy_hold','merton_grid','ordered_ppo','standard_ppo']
    for ax,fee in zip(axs.ravel(),FEES):
        ax.axvline(0,color='#62758C',ls='--',lw=1);ax.grid(axis='x',alpha=.17)
        for i,arm in enumerate(plot_arms):
            r=get(groups,'nominal',fee,arm);v=float(r['dp_gap_mean_bp']);lo=float(r['dp_gap_ci_low']);hi=float(r['dp_gap_ci_high'])
            ax.hlines(i,lo,hi,color=colors[arm],lw=2)
            ax.scatter(v,i,color=colors[arm],s=46,marker='D',zorder=3)
            if 'ppo' in arm:
                ss=[q for q in methods if q['scenario']=='nominal' and int(q['fee_bp'])==fee and q['arm']==arm]
                ax.scatter(floatcol(ss,'dp_gap_bp'),i+np.linspace(-.16,.16,len(ss)),s=20,facecolors='white',edgecolors=colors[arm],zorder=2)
        ax.set_yticks(range(5),[labels[a] for a in plot_arms]);ax.invert_yaxis()
        ax.set_title(f'{fee} bp fee');ax.set_xlabel('Matched DP minus method CEW (bp)')
    fig.suptitle('Held-out CEW gaps | diamonds: estimates, lines: 95% paired path CIs, open circles: individual seeds',fontsize=12,fontweight='bold')
    save(fig,'14_heldout_nominal_cew_gaps')
    # 2. The economic cost and inaction mechanisms (Buy-and-hold is zero turnover by construction).
    fig,axs=plt.subplots(1,3,figsize=(12,4.1),layout='constrained')
    for arm in ['matched_dp','buy_hold','merton_grid','standard_ppo','ordered_ppo']:
        r=[get(groups,'nominal',fee,arm) for fee in FEES]
        for ax,metric,mult in zip(axs,['mean_turnover','mean_fees_over_initial_wealth','mean_exact_hold_fraction'],[1.,1e4,1.]):
            ax.plot(FEES,floatcol(r,metric)*mult,marker='o',ms=5,lw=1.6,color=colors[arm],label=labels[arm])
    axs[0].set_yscale('symlog',linthresh=.001);axs[0].set_ylabel('Total turnover (wealth multiples)');axs[0].set_title('Turnover (symlog scale)')
    axs[1].set_ylabel('Total fee / initial wealth (bp)');axs[1].set_title('Explicit trading costs')
    axs[2].set_ylabel('Fraction of decisions');axs[2].yaxis.set_major_formatter(PercentFormatter(1));axs[2].set_ylim(-.04,1.04);axs[2].set_title('Exact HOLD action')
    for ax in axs:ax.set_xlabel('Fee per dollar traded (bp)');ax.set_xticks(FEES);ax.grid(alpha=.18)
    axs[2].legend(fontsize=7.7,loc='center left',bbox_to_anchor=(.02,.52),frameon=True)
    fig.suptitle('Held-out economic behavior | nominal parameters, PPO values averaged across five seeds',fontsize=12,fontweight='bold')
    save(fig,'15_heldout_turnover_fees_hold')
    # 3. Representative validation-selected median seeds (not selected on test).
    fee=10;d=OUT/'nominal_fee_10bp'
    median={}
    for arm,folder in [('standard_ppo','phase4'),('ordered_ppo','phase4_structured')]:
        r=next(r for r in read(ROOT/'results'/folder/'validation_aggregate.csv') if int(r['fee_bp'])==fee)
        median[arm]=f'{arm}_{r["median_validation_seed"]}'
    selected=['matched_dp','buy_hold','merton_grid',median['standard_ppo'],median['ordered_ppo']]
    with np.load(d/'terminal_wealth.npz',allow_pickle=False) as z:x=z['wealth'];names=list(z['methods'])
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    pairs=[('matched_dp','matched_dp'),('buy_hold','buy_hold'),('merton_grid','merton_grid'),('standard_ppo',median['standard_ppo']),('ordered_ppo',median['ordered_ppo'])]
    for arm,method in pairs:
        xx=np.sort(x[:,names.index(method)]);axs[0].plot(xx,(np.arange(len(xx))+1)/len(xx),label=labels[arm],color=colors[arm],lw=1.6)
    axs[0].set_title('Terminal wealth distribution');axs[0].set_xlabel('Terminal wealth');axs[0].set_ylabel('Empirical cumulative probability');axs[0].legend(fontsize=8);axs[0].grid(alpha=.18)
    fan=read(d/'wealth_fan.csv')
    for arm,method in [('matched_dp','matched_dp'),('ordered_ppo',median['ordered_ppo'])]:
        z=[r for r in fan if r['method']==method];w=floatcol(z,'week');axs[1].fill_between(w,floatcol(z,'q05'),floatcol(z,'q95'),color=colors[arm],alpha=.12)
        axs[1].plot(w,floatcol(z,'median'),color=colors[arm],lw=1.6,label=labels[arm])
    axs[1].set_title('Median and 5–95% path quantiles');axs[1].set_xlabel('Week');axs[1].set_ylabel('Wealth');axs[1].legend(fontsize=9);axs[1].grid(alpha=.18)
    fig.suptitle('10 bp nominal test paths | PPO seeds chosen by Phase 4 median validation CEW',fontsize=12,fontweight='bold')
    save(fig,'16_heldout_wealth_distribution')
    # 4. Policy structure vs performance. A small CEW gap need not mean exact HOLD recovery.
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained',sharex=True,sharey=False)
    for ax,arm in zip(axs,['standard_ppo','ordered_ppo']):
        for fee,color in zip(FEES,['#68737D','#0072B2','#009E73','#D55E00']):
            ss=[r for r in structures if r['scenario']=='nominal' and int(r['fee_bp'])==fee and r['arm']==arm]
            yy=[float(next(q['dp_gap_bp'] for q in methods if q['scenario']=='nominal' and int(q['fee_bp'])==fee and q['arm']==arm and q['seed']==r['seed'])) for r in ss]
            ax.scatter(floatcol(ss,'hold_iou'),yy,s=37,label=f'{fee} bp',color=color,alpha=.85)
        ax.set_title(labels[arm]);ax.axhline(0,color='#8A949F',ls='--');ax.set_xlabel('HOLD grid intersection / union');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlim(-.025,1.025);ax.set_ylabel('Held-out CEW gap (bp)');ax.grid(alpha=.18)
    axs[1].legend(fontsize=9);fig.suptitle('Policy recovery and economic optimality are distinct metrics',fontweight='bold',fontsize=12)
    save(fig,'17_heldout_value_vs_hold_overlap')
    # 5. DP parameter sensitivity: share of discrete state nodes choosing exact HOLD.
    fig,axs=plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    for i,(scens,ylab) in enumerate([(['gamma_1','gamma_2','nominal','gamma_5'],['1','2','3','5']),(['sigma_15','nominal','sigma_30'],['15%','20%','30%'])]):
        for j,k in enumerate([0,51]):
            ax=axs[i,j];data=np.array([[float(next(r['hold_fraction_of_grid'] for r in regions if r['scenario']==s and int(r['fee_bp'])==f and int(r['decision'])==k and r['method']=='refined_dp')) for f in FEES] for s in scens])
            im=ax.imshow(data,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
            for a in range(len(scens)):
                for b in range(len(FEES)):ax.text(b,a,f'{100*data[a,b]:.1f}%',ha='center',va='center',fontsize=10,color='white' if data[a,b]>.55 else '#172638')
            ax.set_xticks(range(4),[str(f) for f in FEES]);ax.set_yticks(range(len(ylab)),ylab);ax.set_xlabel('Fee (bp)')
            ax.set_ylabel('Risk aversion γ' if i==0 else 'Annual volatility');ax.set_title('52 weeks remaining' if k==0 else '1 week remaining')
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Exact HOLD share of refined state grid',shrink=.85)
    fig.suptitle('Scenario-informed refined DP | parameter sensitivity of inaction',fontsize=12,fontweight='bold')
    save(fig,'18_dp_inaction_sensitivity')
    # 6. Off-nominal frozen policy CEW gaps, same scale for both architectures.
    mats=[np.array([[float(get(groups,s['id'],f,arm)['dp_gap_mean_bp']) for f in FEES] for s in SCEN]) for arm in ['standard_ppo','ordered_ppo']]
    mn=float(min(a.min() for a in mats));mx=float(max(a.max() for a in mats));norm=TwoSlopeNorm(vmin=min(mn,-1),vcenter=0,vmax=max(mx,1)) if mn<0 else plt.Normalize(vmin=0,vmax=max(mx,1));cmap='RdYlBu_r' if mn<0 else 'YlOrRd'
    fig,axs=plt.subplots(1,2,figsize=(10.5,6.2),layout='constrained')
    for ax,arm,data in zip(axs,['standard_ppo','ordered_ppo'],mats):
        im=ax.imshow(data,norm=norm,cmap=cmap,aspect='auto')
        for i in range(len(SCEN)):
            for j in range(len(FEES)):ax.text(j,i,f'{data[i,j]:.1f}',ha='center',va='center',color='white' if norm(data[i,j])>.75 else '#1d2630',fontsize=9,fontweight='bold' if i==0 else 'normal')
        ax.set_xticks(range(4),[f'{f} bp' for f in FEES]);ax.set_yticks(range(len(SCEN)),[s['label'] for s in SCEN]);ax.set_title(labels[arm]);ax.set_xlabel('Trading fee');ax.axhline(.5,color='#253B54',lw=1.5)
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Matched DP minus frozen PPO CEW (bp)',shrink=.8)
    fig.suptitle('Frozen-policy stress | re-optimized DP, fixed trained weights, five-seed mean gap',fontsize=12,fontweight='bold')
    save(fig,'19_frozen_policy_stress')
    # 7. Compare structured versus primary using paired conditional path intervals and seed heterogeneity separately.
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for i,f in enumerate(FEES):
        c=next(r for r in contrasts if r['scenario']=='nominal' and int(r['fee_bp'])==f)
        v=float(c['ordered_minus_standard_cew_bp_relative_dp']);lo=float(c['conditional_path_ci_low']);hi=float(c['conditional_path_ci_high'])
        axs[0].plot([i,i],[lo,hi],color='#A4508B',lw=2);axs[0].scatter(i,v,marker='D',s=48,color='#A4508B')
        for arm,offset in [('standard_ppo',-.14),('ordered_ppo',.14)]:
            g=get(groups,'nominal',f,arm);v=float(g['dp_gap_mean_bp']);sd=float(g['dp_gap_seed_sd_bp'])
            axs[1].errorbar(i+offset,v,yerr=sd,fmt='o',color=colors[arm],capsize=4,label=labels[arm] if i==0 else None)
    axs[0].axhline(0,color='#87929C',ls='--');axs[0].set_title('Ordered minus standard: conditional CI');axs[0].set_ylabel('CEW advantage relative to matched DP (bp)')
    axs[1].set_title('Separate between-seed variability');axs[1].set_ylabel('CEW gap, mean ± seed SD (bp)');axs[1].legend()
    for ax in axs:ax.set_xticks(range(4),[f'{f} bp' for f in FEES]);ax.grid(axis='y',alpha=.17);ax.set_xlabel('Fee')
    fig.suptitle('Path uncertainty is not training-seed uncertainty',fontsize=12,fontweight='bold')
    save(fig,'20_heldout_conditional_vs_seed_variability')
    summary={'scenarios':len(SCEN),'scenario_fee_pairs':len(meta),'policy_scenario_rollouts':len(methods),'paths_per_pair':P['paths'],
        'total_method_path_rollouts':P['paths']*len(methods),'unique_test_shock_paths':P['paths'],'bootstrap_replicates':P['bootstrap_replicates'],
        'frozen_models':40,'nominal_results':nom,'nominal_architecture_contrasts':[r for r in contrasts if r['scenario']=='nominal'],
        'common_shock_sha256':meta[0]['shock_sha256'],'nominal_representative_seeds_at_10bp':median,'all_path_and_bootstrap_checks_passed':True}
    (OUT/'phase5_summary.json').write_text(json.dumps(summary,indent=2))
    print('Verified',len(methods),'method/scenario pairs; generated 7 figures.')
if __name__=='__main__':main()
