"""Editorial poster graphics, regenerated from the archived matched experiments."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from numpy.polynomial.hermite import hermgauss
P=Path(__file__).resolve().parent; F=P/'figures';F.mkdir(exist_ok=True)
def read(n):
    with (P/'data'/f'{n}.csv').open() as f:return list(csv.DictReader(f))
rows=read('groups_all'); dd={(r['scenario'],int(r['fee_bp']),r['arm']):r for r in rows}
paper='#FBF9F4'; ink='#29282A'; plum='#69283D'; gray='#7B8490'; green='#356C64'; mustard='#B8823D'; grid='#DCD5CC'; muted='#625F60'; pale='#F0DFE1'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':20,'axes.labelsize':22,'axes.titlesize':24,
    'axes.titleweight':'semibold','axes.labelcolor':ink,'text.color':ink,
    'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':grid,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':1.0,'legend.fontsize':19,'pdf.fonttype':42,
    'ps.fonttype':42,'figure.facecolor':paper,'axes.facecolor':paper,
    'axes.axisbelow':True,'xtick.labelsize':19,'ytick.labelsize':19})
def save(fig,n):
    fig.savefig(F/f'{n}.pdf',facecolor=paper,bbox_inches='tight',pad_inches=.055);plt.close(fig)
def arr(arm,fees,field,scenario='nominal'):
    return np.array([float(dd[scenario,f,arm][field]) for f in fees])

# Interval-dots replace the original bars, with exactly the same quantities.
fees=[0,10,25,50]; y=np.arange(4)
fig,ax=plt.subplots(figsize=(14,4.9),layout='constrained')
for arm,label,col,offset,marker in [('standard_ppo','Standard PPO',gray,-.15,'o'),('ordered_ppo','Ordered PPO',plum,.15,'D')]:
    g=arr(arm,fees,'dp_gap_mean_bp');lo=arr(arm,fees,'dp_gap_ci_low');hi=arr(arm,fees,'dp_gap_ci_high')
    ax.errorbar(g,y+offset,xerr=[g-lo,hi-g],fmt=marker,color=col,ecolor=col,capsize=5,ms=11,lw=2.6,label=label,zorder=3)
    for j,v in enumerate(g):ax.text(hi[j]+1.1,y[j]+offset,f'{v:.1f}',va='center',ha='left',fontsize=19,fontweight='semibold',color=col)
ax.set_yticks(y,[f'{f} bp' for f in fees]);ax.invert_yaxis();ax.set_xlim(0,67)
ax.set_ylim(3.45,-.45);ax.set_xticks([0,15,30,45,60])
ax.set_xlabel('CE loss vs. matched DP (bp)  |  lower is better')
ax.grid(axis='x',color=grid,linewidth=.85);ax.spines['left'].set_visible(False)
ax.tick_params(axis='y',length=0)
ax.legend(loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.10),columnspacing=2.5)
save(fig,'ce_intervals')

# Actual exact-HOLD frequency. Positive costs only.
fees=[10,25,50];x=np.arange(3);w=.24
fig,ax=plt.subplots(figsize=(14,4.9),layout='constrained')
for i,(arm,label,col) in enumerate([('matched_dp','Matched DP',green),('standard_ppo','Standard PPO',gray),('ordered_ppo','Ordered PPO',plum)]):
    yy=arr(arm,fees,'mean_exact_hold_fraction')*100;xx=x+(i-1)*w
    ax.bar(xx,yy,width=w*.88,color=col,label=label,zorder=2)
    for z,v in zip(xx,yy):ax.text(z,v+2.1,f'{v:.1f}',ha='center',va='bottom',fontsize=17,fontweight='semibold',color=col)
ax.set_xticks(x,[f'{f} bp' for f in fees]);ax.set_ylim(0,114);ax.set_yticks([0,25,50,75,100])
ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.set_ylabel('Exact HOLD frequency')
ax.set_xlabel('Transaction cost per dollar traded');ax.grid(axis='y',color=grid,linewidth=.8)
ax.legend(loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.10),columnspacing=.9,fontsize=17)
save(fig,'hold_frequency')

# Actual time-varying no-trade intervals, from the refined DP.
reg=read('hold_regions')
fig,axes=plt.subplots(1,3,figsize=(16,4.45),sharey=True,layout='constrained')
fig.set_layout_engine('constrained',w_pad=.14,wspace=.07)
for ax,fee in zip(axes,[10,25,50]):
    rr=sorted([r for r in reg if int(float(r['fee_bp']))==fee and r['resolution']=='refined'],key=lambda r:int(r['decision']))
    k=np.array([int(r['decision']) for r in rr]);lo=np.array([float(r['hold_lower']) for r in rr]);hi=np.array([float(r['hold_upper']) for r in rr])
    ax.fill_between(k,lo,hi,color=pale,alpha=1);ax.plot(k,lo,color=plum,lw=2.6);ax.plot(k,hi,color=plum,lw=2.6)
    ax.axhline(.5,color=gray,lw=1.2,ls='--')
    ax.set_title(f'{fee} bp');ax.set(xlim=(0,51),ylim=(0,1),xticks=[0,25,51],yticks=[0,.25,.5,.75,1])
    ax.grid(axis='y',color=grid,linewidth=.7);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
axes[0].set_ylabel('Inherited risky weight')
fig.supxlabel('Decision week (0 = start, 51 = last)',fontsize=20)
save(fig,'dp_hold_bands')

# Analytic one-step marginal-benefit curve, evaluated by quadrature.
z,wq=hermgauss(81);z=np.sqrt(2)*z;wq=wq/np.sqrt(np.pi)
dt=1/52;mu=.08;sigma=.2;r=.02;gamma=3;rf=np.exp(r*dt)
rs=np.exp((mu-sigma**2/2)*dt+sigma*np.sqrt(dt)*z);d=rs-rf
b=np.linspace(0,1,801);G=rf+b[:,None]*d
psi=(G**(-gamma)*(d/rf))@wq/((G**(-gamma))@wq)*1e4
fig,ax=plt.subplots(figsize=(12,4.45),layout='constrained')
ax.axhspan(-10,10,color=pale);ax.plot(b,psi,color=plum,lw=3)
ax.axhline(10,color=plum,lw=1.3,ls='--');ax.axhline(-10,color=plum,lw=1.3,ls='--')
ax.axvline(.0668,color=plum,lw=1.25,ls=':');ax.axvline(.9336,color=plum,lw=1.25,ls=':')
ax.set(xlim=(0,1),ylim=(-13.5,13.5),xlabel='Inherited risky weight',ylabel='Marginal benefit (bp)',yticks=[-10,0,10])
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.text(.50,5,'HOLD interval at 10 bp',ha='center',color=plum,fontsize=20,fontweight='semibold')
ax.text(.085,11.4,'6.7%',ha='left',va='center',fontsize=18);ax.text(.915,-11.4,'93.4%',ha='right',va='center',fontsize=18)
save(fig,'terminal_inaction')

# Difference in mean gap, not absolute profitability. Positive favors ordered.
sc=['nominal','gamma_1','gamma_2','gamma_5','sigma_15','sigma_30','mu_04','mu_12']
labels=['Nominal',r'$\gamma=1$',r'$\gamma=2$',r'$\gamma=5$',r'$\sigma=15\%$',r'$\sigma=30\%$',r'$\mu=4\%$',r'$\mu=12\%$']
fees=[0,10,25,50]
z=np.array([arr('standard_ppo',fees,'dp_gap_mean_bp',s)-arr('ordered_ppo',fees,'dp_gap_mean_bp',s) for s in sc])
cmap=LinearSegmentedColormap.from_list('editorial',['#B98345','#FBF9F4','#69283D'])
norm=TwoSlopeNorm(vmin=-10,vcenter=0,vmax=125)
fig,ax=plt.subplots(figsize=(14.5,6.25),layout='constrained')
im=ax.imshow(z,aspect='auto',cmap=cmap,norm=norm)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j,i,f'{z[i,j]:+.1f}',ha='center',va='center',fontsize=20,fontweight='semibold',color=('white' if z[i,j]>74 else ink))
ax.set_xticks(np.arange(4),[f'{f} bp' for f in fees]);ax.set_yticks(np.arange(8),labels)
ax.xaxis.tick_top();ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,8,1),minor=True)
ax.grid(which='minor',color=paper,lw=2.4);ax.tick_params(which='minor',bottom=False,left=False)
for sp in ax.spines.values():sp.set_visible(False)
save(fig,'robustness_heatmap')
print('Generated five vector charts from archived data and terminal quadrature.')
