"""Compare both PPO arms without accessing the reserved test stream."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1]
arms=[('Unstructured','phase4'),('Ordered / homogeneous','phase4_structured')]
fees=[0,10,25,50]; colors=['#0072B2','#D55E00']
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def main():
    data=[];seed_rows=[]
    for name,folder in arms:
        root=ROOT/'results'/folder
        for row in rows(root/'validation_by_seed.csv'):
            fee=int(row['fee_bp']);seed=int(row['seed']);p=root/f'fee_{fee:02d}bp_seed_{seed}'/'training.csv'
            log=rows(p);init=float(log[0]['val_cew']);select=float(row['validation_cew']);final=float(row['final_validation_cew'])
            seed_rows.append({'arm':name,**row,'initial_cew':init,'initial_gap_bp':1e4*(1-init/float(row['dp_validation_cew'])),
                'selected_minus_initial_bp':1e4*(select/init-1),'final_minus_initial_bp':1e4*(final/init-1)})
        for fee in fees:
            s=[r for r in seed_rows if r['arm']==name and int(r['fee_bp'])==fee]
            a=next(r for r in rows(root/'validation_aggregate.csv') if int(r['fee_bp'])==fee)
            data.append({'arm':name,'fee_bp':fee,**{k:float(a[k]) for k in ['dp_gap_bp_mean','dp_gap_bp_sd','turnover_mean',
               'exact_hold_fraction_mean','hold_iou_mean','target_mae_percentage_points_mean','wealth_08_12_action_agreement_mean']},
               'initial_gap_bp_mean':float(np.mean([r['initial_gap_bp'] for r in s])),
               'selected_minus_initial_bp_mean':float(np.mean([r['selected_minus_initial_bp'] for r in s])),
               'final_minus_initial_bp_mean':float(np.mean([r['final_minus_initial_bp'] for r in s]))})
    for name,r in [('arm_comparison.csv',data),('arm_seed_comparison.csv',seed_rows)]:
        with (ROOT/'results/phase4'/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    fig,axs=plt.subplots(2,2,figsize=(10,6.9),layout='constrained')
    x=np.arange(4)
    for i,(name,folder) in enumerate(arms):
        d=[r for r in data if r['arm']==name];off=(i-.5)*.32
        axs[0,0].bar(x+off,[r['dp_gap_bp_mean'] for r in d],width=.3,yerr=[r['dp_gap_bp_sd'] for r in d],capsize=3,color=colors[i],label=name)
        axs[0,1].bar(x+off,[r['turnover_mean'] for r in d],width=.3,color=colors[i])
        axs[1,0].bar(x+off,[r['hold_iou_mean'] for r in d],width=.3,color=colors[i])
        axs[1,1].bar(x+off,[r['selected_minus_initial_bp_mean'] for r in d],width=.3,color=colors[i])
    axs[0,0].axhline(0,color='#888888',ls='--');axs[0,0].legend(fontsize=9)
    axs[1,1].axhline(0,color='#888888',ls='--')
    axs[0,0].set_title('Selected validation CEW gap');axs[0,0].set_ylabel('DP minus PPO (bp)')
    axs[0,1].set_title('Realized cumulative turnover');axs[0,1].set_ylabel('Traded fraction of wealth')
    axs[1,0].set_title('Exact HOLD overlap with DP');axs[1,0].set_ylabel('Intersection / union')
    axs[1,0].yaxis.set_major_formatter(PercentFormatter(1));axs[1,0].set_ylim(0,1)
    axs[1,1].set_title('Selected versus untrained policy');axs[1,1].set_ylabel('CEW change (bp)')
    for ax in axs.ravel():
        ax.set_xticks(x,[f'{f} bp' for f in fees]);ax.grid(axis='y',alpha=.18)
    fig.suptitle('Primary PPO and exploratory ordered actor | development validation only',fontweight='bold',fontsize=13)
    f=ROOT/'figures/13_ppo_architecture_comparison'
    fig.savefig(f.with_suffix('.png'),dpi=210,bbox_inches='tight');fig.savefig(f.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
