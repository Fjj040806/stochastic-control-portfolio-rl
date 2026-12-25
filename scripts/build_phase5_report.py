"""Build the reproducible Phase 5 report from the locked held-out evaluation."""
from pathlib import Path
import csv,json
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from PIL import Image as PILImage
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import matplotlib
FONTROOT=Path(matplotlib.get_data_path())/'fonts'/'ttf'
for name,file in [('RSerif','DejaVuSerif.ttf'),('RSerifItalic','DejaVuSerif-Italic.ttf'),('RSans','DejaVuSans.ttf'),('RSansBold','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTROOT/file)))
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT.parent/'Phase5_Experimental_Evaluation.pdf'
RES=ROOT/'results/phase5'
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
A=read(RES/'groups_all.csv')
D=read(RES/'methods_all.csv')
B=read(RES/'buy_hold_population_check.csv')
C=read(RES/'architecture_contrasts.csv')
S=read(RES/'policy_structure_all.csv')
import numpy as np
navy=colors.HexColor('#233B56');blue=colors.HexColor('#0072B2');gray=colors.HexColor('#52616B');pale=colors.HexColor('#EEF3F7')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleResearch',fontName='RSansBold',fontSize=22,leading=26,textColor=navy,spaceAfter=10))
styles.add(ParagraphStyle(name='SubtitleResearch',fontName='RSans',fontSize=12,leading=16,textColor=gray,spaceAfter=12))
styles.add(ParagraphStyle(name='SectionResearch',fontName='RSansBold',fontSize=16,leading=20,textColor=navy,spaceAfter=10))
styles.add(ParagraphStyle(name='SubResearch',fontName='RSansBold',fontSize=11,leading=14,textColor=navy,spaceBefore=8,spaceAfter=4))
styles.add(ParagraphStyle(name='BodyResearch',fontName='RSerif',fontSize=11,leading=15,spaceAfter=8,textColor=colors.HexColor('#252B31')))
styles.add(ParagraphStyle(name='CaptionResearch',fontName='RSans',fontSize=9,leading=12,textColor=gray,spaceAfter=8))
styles.add(ParagraphStyle(name='CellResearch',fontName='RSans',fontSize=9,leading=11))
styles.add(ParagraphStyle(name='HeadCellResearch',fontName='RSansBold',fontSize=9,leading=11,textColor=colors.white))
styles.add(ParagraphStyle(name='EqResearch',fontName='RSerifItalic',fontSize=11,leading=16,alignment=TA_CENTER,spaceBefore=3,spaceAfter=7))
story=[]
def p(t,style='BodyResearch'):story.append(Paragraph(t,styles[style]))
def h(t):p(t,'SectionResearch')
def sub(t):p(t,'SubResearch')
def eq(t):p(t,'EqResearch')
def br():story.append(PageBreak())
def table(header,rows,widths):
    data=[[Paragraph(str(x),styles['HeadCellResearch']) for x in header]]+[[Paragraph(str(x),styles['CellResearch']) for x in r] for r in rows]
    t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,pale]),
    ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
    ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,-1),(-1,-1),.5,navy)]))
    story.append(t);story.append(Spacer(1,8))
def fig(name,w=6.8,maxh=6.9):
    path=ROOT/'figures'/f'{name}.png'
    with PILImage.open(path) as im: ratio=im.height/im.width
    width=min(w,maxh/ratio)
    story.append(Image(str(path),width=width*inch,height=width*ratio*inch))
def get(arm,fee,scenario='nominal'):return next(r for r in A if r['arm']==arm and int(r['fee_bp'])==fee and r['scenario']==scenario)
def f(r,k,d=2):return f"{float(r[k]):.{d}f}"
def footer(c,d):
    c.saveState();W,H=letter
    c.setStrokeColor(colors.HexColor('#CED7DF'));c.line(42,43,W-42,43)
    c.setFillColor(gray);c.setFont('RSans',8)
    c.drawString(42,30,'DYNAMIC PORTFOLIO OPTIMIZATION  |  PHASE 5  |  HELD-OUT EVALUATION')
    c.drawRightString(W-42,30,str(d.page));c.restoreState()
FEES=[0,10,25,50]
LABEL={'matched_dp':'Matched DP','refined_dp':'Refined DP','buy_hold':'Buy-and-hold','merton_grid':'Merton grid','standard_ppo':'Standard PPO','ordered_ppo':'Ordered PPO'}
def gap(arm,fee,s='nominal'):
    v=float(get(arm,fee,s)['dp_gap_mean_bp']);return '0.00' if abs(v)<.005 else f'{v:.2f}'
def interval(r):return f"[{float(r['dp_gap_ci_low']):.2f}, {float(r['dp_gap_ci_high']):.2f}]"
p('Dynamic Portfolio Optimization under Transaction Costs','TitleResearch')
p('A Stochastic Optimal Control and Deep Reinforcement Learning Approach','SubtitleResearch')
p('PHASE 5  /  LOCKED HELD-OUT EVALUATION AND ROBUSTNESS  /  DECEMBER 2026','CaptionResearch')
h('1. Evaluation design and scope')
p('This phase evaluates the 40 frozen, validation-selected PPO checkpoints from Phase 4 on an untouched synthetic GBM test stream. The central questions are whether categorical PPO can approximate the utility of a numerical optimal-control reference, whether it recovers the inaction region, and whether its behavior transfers to altered market conditions or investor risk preferences.')
table(['Design element','Locked specification'],[
 ['Economic model','One risky GBM asset and risk-free account; one year; 52 weekly decisions; wealth 1 and risky fraction 0.5 initially; no leverage, shorting or terminal liquidation.'],
 ['Nominal parameters','Annual drift 8%, risk-free rate 2%, volatility 20%, CRRA risk aversion γ=3; fees 0, 10, 25, 50 bp per traded dollar.'],
 ['Frozen PPO policies','Standard actor and exploratory ordered/homogeneous actor; 5 selected seeds per fee per architecture. No further learning, tuning or selection.'],
 ['Test and resampling','10,000 independent standardized shock paths (seed 2026122405), common across methods and scenarios; 2,000 paired path resamples (seed 2026122406).'],
 ['Numerical references','Matched DP: 201 states, 51 grid targets plus HOLD, 41 quadrature nodes. Refined DP: 401 states, 201 targets plus HOLD, 81 nodes.'],
 ['Other baselines','Buy-and-hold: exact HOLD always. Merton grid: scenario-informed constrained continuous-time Merton target rounded to nearest 51-point target, rebalanced each week with actual fees.'],
 ['Scope of experiment','8 scenarios × 4 fees × 14 individual methods = 448 method/scenario comparisons; 4,480,000 method-path rollouts, not 4,480,000 independent paths.']
],[150,378])
p('The full experiment plan and SHA-256 hashes of all 40 selected checkpoints were recorded before generating the test paths. The two PPO architectures remain distinct: the ordered actor was an exploratory architecture specified after inspection of primary validation results, not a pre-planned confirmatory comparison. Both are assessed here.')
p('This is a controlled model-based simulation study, not a historical backtest or investment recommendation. The data-generating process is intentionally stationary within each scenario.','CaptionResearch')
br()
h('2. Statistical estimands and nominal results')
p('The primary metric is certainty-equivalent wealth (CEW), i.e. the deterministic wealth with the same expected CRRA utility as the random terminal wealth. For each frozen policy, with M = 10,000 independent test paths:')
eq('CEW = [M<super>−1</super> ∑<sub>i</sub> X<sub>T,i</sub><super>1−γ</super>]<super>1/(1−γ)</super>  (γ ≠ 1);')
eq('CEW = exp[M<super>−1</super> ∑<sub>i</sub> log X<sub>T,i</sub>]  (γ = 1).')
eq('Gap (bp) = 10,000 (1 − CEW<sub>method</sub>/CEW<sub>matched DP</sub>).')
p('For each fee and architecture, report the arithmetic mean of five seed-specific CEWs (and therefore of their gaps). This is a summary over the five trained policies, not the CEW of a portfolio ensemble or mixed policy. For each paired bootstrap replicate we resample path indices jointly across all methods and recompute these quantities; the 2.5th and 97.5th percentiles form a 95% conditional interval. Seed-to-seed sample SD is reported separately. The intervals are pointwise, not adjusted for multiple comparisons, and do not cover uncertainty from drawing new training seeds.')
table(['Fee (bp)','Matched DP CEW','Standard gap (bp) [95% CI]','Ordered gap (bp) [95% CI]'],[
 [fee,f(get('matched_dp',fee),'cew_mean',6),gap('standard_ppo',fee)+' '+interval(get('standard_ppo',fee)),gap('ordered_ppo',fee)+' '+interval(get('ordered_ppo',fee))] for fee in FEES
],[62,116,175,175])
sub('Nominal benchmark gaps')
table(['Fee (bp)','Refined DP','Buy-and-hold','Merton grid','Ordered PPO'],[
 [fee,gap('refined_dp',fee),gap('buy_hold',fee),gap('merton_grid',fee),gap('ordered_ppo',fee)] for fee in FEES
],[80,110,117,110,111])
p('All gap entries are basis points relative to matched DP; positive means lower CEW. The ordered actor has a smaller test gap at every fee than the standard actor but still trails matched DP. Buy-and-hold has a slightly higher sample CEW than matched DP; Section 8 reconciles this with population integration and finite-grid approximation.')
br()
h('3. Held-out gaps and uncertainty')
fig('14_heldout_nominal_cew_gaps',w=7.1,maxh=4.9)
p('Figure 1. Each panel uses the same 10,000 test shock paths. Diamonds denote the observed gap of a baseline or five-seed mean, horizontal lines the paired percentile 95% path interval, and open circles the individual PPO seed gaps. Panel x-axis ranges differ to preserve small gaps.','CaptionResearch')
fig('20_heldout_conditional_vs_seed_variability',w=7.1,maxh=3.0)
p('Figure 2. Left: positive ordered-minus-standard CEW indicates an advantage of the fixed five-seed mean, normalized by matched DP. Right: per-architecture mean gap ± between-seed SD. These two measures quantify different sources of variability; neither establishes superiority over a population of future trained policies.','CaptionResearch')
br()
h('4. Economic mechanism: cost and inaction')
fig('15_heldout_turnover_fees_hold',w=7.1,maxh=3.0)
p('Figure 3. Nominal realized behavior. Cumulative turnover is ∑|traded dollars| / pre-trade wealth (summed over weekly decisions); fees are scaled by initial wealth. Exact HOLD is the dedicated action indicator, not rounding a near-zero trade to zero. The turnover panel uses a symmetric-log axis to show both near-zero and large values.','CaptionResearch')
table(['10 bp method','CEW','Turnover','Fees (bp)','Mean max drawdown'],[
 [LABEL[a],f(get(a,10),'cew_mean',6),f(get(a,10),'mean_turnover',4),
 f"{1e4*float(get(a,10)['mean_fees_over_initial_wealth']):.2f}",
 f"{100*float(get(a,10)['mean_max_drawdown']):.2f}%"] for a in ['matched_dp','refined_dp','buy_hold','merton_grid','standard_ppo','ordered_ppo']
],[120,105,93,89,121])
p('At 10 bp, matched DP uses HOLD on 96.87% of decisions, versus 10.34% for standard PPO and 7.41% for ordered PPO. Ordered PPO therefore closes much of the CEW gap without reproducing the high exact-HOLD frequency. At 50 bp it outperforms the mechanical Merton-grid rebalancer by 5.41 bp of CEW relative to Merton (path-conditional 95% interval 4.57–6.23 bp), but still trails buy-and-hold by 10.31 bp relative to buy-and-hold. Cost sensitivity alone should not be mistaken for learning the DP boundary.')
p('All secondary statistics (expected utility, terminal wealth mean and quantiles, cumulative turnover, actual fees, exact HOLD, maximum drawdown and pooled weekly excess-return Sharpe annualized by √52) are archived. Sharpe is descriptive, not an IID-return inference; PPO summaries average seed-specific statistics.','CaptionResearch')
br()
h('5. Economic value versus policy recovery')
fig('16_heldout_wealth_distribution',w=7.1,maxh=3.0)
p('Figure 4. Left: empirical terminal wealth CDF at 10 bp. Right: pointwise median and 5th–95th path quantiles (not a confidence band). The PPO examples are the median validation-CEW seeds from Phase 4, selected without consulting test outcomes. The overlap illustrates that wealth trajectories alone can obscure control differences.','CaptionResearch')
fig('17_heldout_value_vs_hold_overlap',w=7.1,maxh=3.0)
p('Figure 5. Test CEW gap versus exact HOLD intersection-over-union (IoU), evaluated from all 52 times and 201 pre-trade-risky-weight states at wealth 1. The two panels use different vertical scales. Each point denotes one validation-selected model; the grid metric is deterministic, not calculated from test visitation frequencies.','CaptionResearch')
p('Ordered PPO has mean target-weight error of 6.9–9.6 percentage points at positive fees, versus 16.6–19.1 for standard PPO. Its mean HOLD IoU at 50 bp is only 14.05% (standard 7.18%), and at 10 bp only 1.09%. Thus the mathematical actor structure improves allocation precision but does not establish recovery of the free-boundary-like discrete inaction policy. This distinction is a central research result.')
br()
h('6. Numerical optimal-control sensitivity')
p('The refined DP is re-solved separately under each scenario’s true parameters; this isolates the effect of changing preferences and market characteristics on the approximate optimal-control policy. The figure reports the exact HOLD share of the full 401-node uniform state grid, including boundary/tie nodes. A small nonzero share need not be a nontrivial interval.')
fig('18_dp_inaction_sensitivity',w=7.1,maxh=5.15)
p('Figure 6. Risk aversion (top) and volatility (bottom), with 52 weeks remaining (left) and one week remaining (right). Fee nodes are 0, 10, 25 and 50 bp. Other model parameters stay nominal. Values are fraction of state nodes selecting exact HOLD, not probability of visiting that region under the nominal initial condition.','CaptionResearch')
p('For nominal risk aversion 3 and volatility 20%, the initial HOLD share grows from 0.2% at zero cost to 11.2% at 50 bp, while the final-week region covers the entire grid at 25 and 50 bp. For the nominal 10 bp fee, higher volatility (30%) yields a final-week inaction share of 38.7% versus 87.0% at 20% volatility. The precise widths depend on horizon, preferences, price risk, admissibility constraints, and discrete target grid. These are numerical findings, not a general monotonicity theorem.')
br()
h('7. Frozen-policy robustness and preference mismatch')
p('All PPO weights remain frozen at their γ=3, μ=8%, σ=20% training settings, separately by their original fee. Change exactly one parameter at a time. This compares transfer against a scenario-informed DP (and a scenario-informed Merton-grid target), not retraining under changed conditions.')
fig('19_frozen_policy_stress',w=7.1,maxh=5.2)
p('Figure 7. Five-seed mean CEW gap in basis points versus matched DP under the changed scenario. Common standardized shocks are used across all scenarios. Heatmap cells are descriptive point estimates; conditional paired intervals are available in the archived CSVs.','CaptionResearch')
p('Ordered PPO is closer to matched DP than standard PPO in 31 of 32 scenario/fee comparisons, but substantial gaps remain. In the 10 bp case, the ordered gap rises from 6.48 bp nominally to 163.56 bp for log utility (γ=1), 104.26 bp at 30% annual volatility, and 63.13 bp at 4% drift. Risk-aversion changes are preference mismatch, not changes to the price process. None of these frozen policies was given the changed parameter as a condition or retrained. The results demonstrate lack of automatic adaptation rather than a failure of PPO in a reoptimized scenario.')
br()
h('8. Why buy-and-hold sometimes exceeds DP on the sample')
p('Buy-and-hold is a particularly strong comparator when the initial risky weight is already the nominal Merton target and trading is costly. It has no fees, and its population terminal payoff follows directly from the GBM law:')
eq('X<sub>T</sub> = X<sub>0</sub>[(1−b<sub>0</sub>) exp(rT) + b<sub>0</sub> exp((μ−σ<super>2</super>/2)T + σ√T Z)],   Z ∼ N(0,1).')
p('As a post-test diagnostic, independent Gauss–Hermite quadrature at 81 and 161 nodes evaluates this one-dimensional certainty-equivalent expectation. Both orders give nominal buy-and-hold CEW = 1.035544038288. The table compares this population integral with the Bellman-predicted matched-DP value, and separately reports the actual held-out sample gap. This diagnostic does not use test outcomes to modify any policy.')
table(['Fee (bp)','DP predicted CEW','Population BH gap (bp)','Held-out BH gap (bp)','Held-out 95% CI (bp)'],[
 [int(r['fee_bp']),f(r,'matched_dp_predicted_cew',8),f(r,'population_gap_vs_matched_dp_bp',4),f(r,'heldout_gap_vs_matched_dp_bp',3),
 f"[{float(r['heldout_ci_low']):.3f}, {float(r['heldout_ci_high']):.3f}]"] for r in B if r['scenario']=='nominal'
],[65,115,112,110,126])
p('At 0 and 10 bp, Bellman-predicted CEW exceeds the population buy-and-hold integral while the held-out sample comparison reverses the ordering. Finite Monte Carlo sampling can yield such reversals, even in a nominal pointwise 95% interval. In the 50 bp case, predicted matched DP is 0.0547 bp below the population buy-and-hold value and the refined DP is nearly identical to it; this is consistent with the small numerical approximation scale detected in Phase 3.')
p('Therefore neither the realized Monte Carlo ranking nor the interpolated DP prediction is a proof of an exact optimality ordering. The refined benchmark is a numerical reference, not a certified bound for unrestricted actions. These small gaps should be interpreted in the context of discretization and sampling rather than framed as a trading advantage.')
sub('Verification')
p('All 32 result directories contain 14 terminal wealth vectors, 2,000 paired bootstrap CEW replicates, grid diagnostics, method/architecture tables and completion metadata. The aggregate script independently recomputes CEWs and interval endpoints from archived samples and verifies identical shock hashes across every scenario/fee. All 40 frozen checkpoint hashes are verified before evaluation.')
br()
h('9. Conclusions and reproducibility')
table(['Research question','Held-out evidence'],[
 ['Does conventional PPO approximate the DP reference?','Not closely in the nominal costly market: five-seed mean gaps 45.68–51.32 bp at 10–50 bp fees.'],
 ['Does mathematical structure help?','Ordered/homogeneous actor narrows the nominal gaps to 6.48–10.28 bp at the same fees; conditional path intervals for ordered-minus-standard mean are positive, but between-seed variation remains.'],
 ['Does economic value imply strategy recovery?','No reliable recovery of the exact HOLD grid: ordered actor mean IoU 1.09%, 3.83%, 14.05% at 10, 25, 50 bp respectively.'],
 ['Are frozen policies robust?','No automatic adaptation to changed preferences or price dynamics. Scenario-informed DP gives substantially higher CEW for many stress cases; the ordered actor retains smaller gaps in most scenarios.']
],[178,350])
sub('Limits of scope and interpretation')
p('The 10,000 test paths are independent across path index but reused across methods and scenarios; 4.48 million rollouts do not imply 4.48 million independent observations. Bootstrap intervals are conditional on the finite set of selected trained seeds, pointwise, and not multiplicity-adjusted. Only five seeds per fee/actor are available. Ordered actor design was motivated by earlier validation and has a near-neutral initialization favorable for the nominal market. A separate study with additional training seeds and genuinely new market processes would be required to support stronger generalization claims. No nonnominal PPO retraining is performed in this phase; DP sensitivity and frozen-policy transfer are separate investigations.')
sub('Reproduction checklist')
p('The source checkpoint includes the pre-evaluation lock, immutable scenario design, both model families, all model checkpoints and test metrics, paired terminal wealth arrays, bootstrap CEW arrays, the code implementing all 448 method/scenario rollouts, test logs, and seven new figure sets as PNG and vector PDF. The bootstrap count cache is regenerated from the documented seed and omitted from the ZIP. Tests: 41 passed; one optional Gymnasium checker remains skipped because the package is unavailable. The NumPy training/evaluation stack was executed.')
sub('Next phase')
p('Phase 6 will consolidate Phases 1–5 into the English research paper, preserving the mathematical derivations, exact transaction accounting, matched benchmarks, conditional statistical inference, negative findings, and reproducibility details. Phase 7 will create a research poster and Phase 8 will prepare the final public-facing repository. The test results are now locked; subsequent drafting must not use test outcomes to retune models.')
doc=SimpleDocTemplate(str(OUT),pagesize=letter,leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=53,
                      title='Phase 5: Experimental Evaluation and Robustness',author='Independent research project')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
