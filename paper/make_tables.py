"""Regenerate typeset tables from the archived Phase 3/5 outputs."""
import csv
from pathlib import Path
from statistics import mean
p = Path(__file__).resolve().parent
def rows(name):
    with (p/'data'/f'{name}.csv').open(newline='') as f:
        return list(csv.DictReader(f))
d = {(r['scenario'], int(r['fee_bp']), r['arm']):r for r in rows('groups_all')}
b = {int(r['fee_bp']):r for r in rows('buy_hold_population_check') if r['scenario']=='nominal'}
struct = rows('policy_structure_all')
fees = [0,10,25,50]
def v(r,k): return float(r[k])
def get(f,a,s='nominal'): return d[s,f,a]
def fmt(x,n=2): return f'{x:.{n}f}'
def ci(r): return f"{v(r,'dp_gap_mean_bp'):.2f} [{v(r,'dp_gap_ci_low'):.2f}, {v(r,'dp_gap_ci_high'):.2f}]"
def table(filename, lines):
    (p/filename).write_text('\n'.join(lines)+'\n')
eol = r' \\'
table('table_nominal.tex', [r'\begin{tabular}{r l rr rr}',r'\toprule',r'Fee (bp) & Policy & CEW & Gap (bp) & 95\% path CI (bp) & Seed SD (bp) \\',r'\midrule']+[
    ' & '.join([str(f) if a=='matched_dp' else '',
    {'matched_dp':'Matched DP','refined_dp':'Refined DP','buy_hold':'Buy and hold','merton_grid':'Merton grid','standard_ppo':'Standard PPO','ordered_ppo':'Ordered PPO'}[a],
    fmt(v(get(f,a),'cew_mean'),6),fmt(v(get(f,a),'dp_gap_mean_bp')),
    '--' if a=='matched_dp' else f"[{v(get(f,a),'dp_gap_ci_low'):.2f}, {v(get(f,a),'dp_gap_ci_high'):.2f}]",
    fmt(v(get(f,a),'dp_gap_seed_sd_bp')) if 'ppo' in a else '--'])+eol
    for f in fees for a in ['matched_dp','refined_dp','buy_hold','merton_grid','standard_ppo','ordered_ppo']
    ]+[r'\bottomrule',r'\end{tabular}'])
# compact per-arm rows, including action agreement on a uniform state grid
table('table_structure.tex',[r'\begin{tabular}{r l rrrr}',r'\toprule',r'Fee (bp) & Policy & Exact HOLD (\%) & Turnover & HOLD IoU (\%) & Target MAE (pp) \\',r'\midrule']+[
    ' & '.join([str(f) if a=='matched_dp' else '', {'matched_dp':'Matched DP','standard_ppo':'Standard PPO','ordered_ppo':'Ordered PPO'}[a],
    fmt(v(get(f,a),'mean_exact_hold_fraction')*100),fmt(v(get(f,a),'mean_turnover'),4),
    '--' if a=='matched_dp' else fmt(100*mean(v(r,'hold_iou') for r in struct if r['scenario']=='nominal' and int(r['fee_bp'])==f and r['arm']==a)),
    '--' if a=='matched_dp' else fmt(mean(v(r,'target_mae_percentage_points') for r in struct if r['scenario']=='nominal' and int(r['fee_bp'])==f and r['arm']==a))
    ])+eol for f in fees for a in ['matched_dp','standard_ppo','ordered_ppo']]+[r'\bottomrule',r'\end{tabular}'])
table('table_population.tex',[r'\begin{tabular}{r rrr r}',r'\toprule', r'Fee (bp) & Matched DP & Refined DP & Buy-and-hold & BH gap (bp, population$^*$) \\',r'\midrule']+[
    ' & '.join([str(f),fmt(v(b[f],'matched_dp_predicted_cew'),8),fmt(v(b[f],'refined_dp_predicted_cew'),8),fmt(v(b[f],'bh_population_cew_161'),8),fmt(v(b[f],'population_gap_vs_matched_dp_bp'),3)])+eol for f in fees]+[r'\bottomrule',r'\end{tabular}'])
table('table_stress.tex',[r'\begin{tabular}{lrrrr}',r'\toprule',r'Scenario & 0 bp & 10 bp & 25 bp & 50 bp \\',r'\midrule']+[
    label+' & '+' & '.join(f"{v(get(f,'standard_ppo',s),'dp_gap_mean_bp'):.1f} / {v(get(f,'ordered_ppo',s),'dp_gap_mean_bp'):.1f}" for f in fees)+eol
    for s,label in [('nominal','Nominal'),('gamma_1',r'$\gamma=1$'),('gamma_2',r'$\gamma=2$'),('gamma_5',r'$\gamma=5$'),('sigma_15',r'$\sigma=0.15$'),('sigma_30',r'$\sigma=0.30$'),('mu_04',r'$\mu=0.04$'),('mu_12',r'$\mu=0.12$')]]+[r'\bottomrule',r'\end{tabular}'])
