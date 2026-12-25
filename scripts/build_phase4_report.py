"""Build the reproducible Phase 4 technical report from the saved validation results."""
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
OUT=ROOT.parent/'Phase4_Reinforcement_Learning.pdf'
RES=ROOT/'results/phase4'
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
A=read(RES/'arm_comparison.csv')
D=read(RES/'validation_baselines.csv')
S=read(RES/'arm_seed_comparison.csv')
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
def get(arm,fee):return next(r for r in A if r['arm']==arm and int(r['fee_bp'])==fee)
def f(r,k,d=2):return f"{float(r[k]):.{d}f}"
def footer(c,d):
    c.saveState();W,H=letter
    c.setStrokeColor(colors.HexColor('#CED7DF'));c.line(42,43,W-42,43)
    c.setFillColor(gray);c.setFont('RSans',8)
    c.drawString(42,30,'DYNAMIC PORTFOLIO OPTIMIZATION  |  PHASE 4  |  DEVELOPMENT ONLY')
    c.drawRightString(W-42,30,str(d.page));c.restoreState()
p('Dynamic Portfolio Optimization under Transaction Costs','TitleResearch')
p('A Stochastic Optimal Control and Deep Reinforcement Learning Approach','SubtitleResearch')
p('PHASE 4  /  PPO TRAINING AND VALIDATION  /  DECEMBER 2026','CaptionResearch')
h('1. Objective and experimental design')
p('This phase implements and actually trains reinforcement learning policies in the exact finite-horizon market developed in Phases 2 and 3. The economic question is whether a model-free policy-gradient method can recover the numerical control solution, especially the inaction region induced by proportional transaction costs. The primary experiment is an unstructured categorical PPO actor; a second, explicitly exploratory, ordered/homogeneous actor was specified after inspecting primary validation outcomes. Both are retained.')
table(['Fixed economic setting','Training and validation'],[
 ['One GBM risky asset + risk-free bank account','Separate policy for each of four fee levels'],
 ['Annual drift 8%; risk-free rate 2%; volatility 20%','5 independent seeds per fee per actor architecture'],
 ['T = 1 year; 52 weekly decisions; CRRA risk aversion 3','160 PPO updates; 128 complete episodes per update'],
 ['X0 = 1; risky fraction b0 = 0.5 at validation','1,064,960 transitions/model; 40 models, 42,598,400 total'],
 ['Long-only, unlevered; fees: 0, 10, 25, 50 bp','2,048 common validation paths; 10,000 test paths reserved'],
 ['51 target weights + exact HOLD; no terminal liquidation','Checkpoint selected by deterministic validation CEW']
],[244,284])
sub('What constitutes completion?')
p('Verified implementation, immutable training settings, independent seeded training, actual checkpoint files and training logs, numerical comparisons with the matched DP, and interpretable diagnostic figures. Held-out inference and sensitivity belong to Phase 5; every CEW number here is development-validation evidence, not final test performance.')
sub('Implementation choice and limits')
p('PyTorch, Stable-Baselines3 and Gymnasium were unavailable. PPO was implemented in NumPy with explicit backpropagation and Adam, on the previously verified economic core. The Gymnasium adapter remains optional and unverified by its external checker. No DP labels, optimal boundary, or target action is used to train either actor.')
br()
h('2. Markov decision process and PPO')
p('The observed state is s = (remaining fraction of horizon, b, log X), where b is the risky fraction immediately before trading. Action indices 0 through 50 choose a post-fee target a = j/50; index 51 preserves the current (possibly off-grid) b. The exact self-financing trading factor from Phase 2 is retained.')
eq('F(b,a) = (1+cb)/(1+ca) for a ≥ b;  (1−cb)/(1−ca) otherwise.')
eq('X<sub>k+1</sub> = X<sub>k</sub> F(b<sub>k</sub>,a<sub>k</sub>) [a<sub>k</sub>R<sub>k+1</sub> + (1−a<sub>k</sub>)R<sub>f</sub>].')
p('For CRRA U(X) = (X<super>1−γ</super>−1)/(1−γ), the one-step reward is 100[U(X<sub>k+1</sub>)−U(X<sub>k</sub>)]. The fixed positive scaling improves numerical conditioning without changing the economic ordering of policies. With undiscounted rewards, their sum equals 100[U(X<sub>N</sub>)−U(X<sub>0</sub>)]. No terminal sale or separate turnover penalty is introduced.')
sub('Actor-critic update')
p('Each network uses two 32-unit tanh hidden layers. The primary actor emits 52 logits, converted by softmax to a categorical policy. The separate critic estimates scaled future utility increments. Denote ρ = π<sub>θ</sub>(a|s)/π<sub>old</sub>(a|s). PPO minimizes the negative clipped objective and an entropy bonus [1].')
eq('L<sub>clip</sub> = E[min(ρ Â, clip(ρ, 1−ε, 1+ε) Â)],  ε = 0.2.')
eq('δ<sub>k</sub> = r<sub>k</sub> + V(s<sub>k+1</sub>) − V(s<sub>k</sub>),   Â<sub>k</sub> = δ<sub>k</sub> + λ Â<sub>k+1</sub>,  λ = 0.95.')
p('The critic uses half the mean squared error against V<sub>old</sub> + Â; advantage estimates are normalized before optimization. Full episodes terminate with zero continuation. Adam updates actor and critic separately, using learning rates 0.0008 and 0.001, linearly reduced to 20%, three epochs/update, 512-sample minibatches, gradient norm cap 0.5, and entropy coefficient declining from 0.004 to 0.0001. GAE follows [2]; it trades variance against bias.')
sub('Sampling and selection')
p('Training starts half the episodes at b=0.5 and half at a uniform random b in [0,1], improving state coverage. X0=1 in both. Initialization, trajectory generation and minibatch shuffling use spawned RNG streams; validation uses independent seed 2026122404 and always starts at the nominal state. Select the highest deterministic validation CEW among updates 20,40,...,160 (earliest tie). Untrained update 0 is plotted but ineligible.')
p('The frozen manifests record SHA-256 hashes of model/config bytes. Phase 5 must use a distinct untouched stream (reserved seed 2026122405), common paths across methods, and paired uncertainty estimates. Validation selection induces optimism; the validation sample cannot provide unbiased post-selection inference.','CaptionResearch')
br()
h('3. Primary categorical PPO: actual learning curves')
fig('05_ppo_validation_learning',w=6.95,maxh=5.1)
p('Figure 1. Deterministic validation CEW relative to matched DP, evaluated at every 20 updates. Lines represent the five independently seeded policies; the dark line is their mean. Positive values can occur from Monte Carlo or approximation; DP is not an exact certified bound.','CaptionResearch')
table(['Fee','Mean gap (bp)','Seed SD (bp)','Turnover','Exact HOLD'],[
 [str(fee)+' bp',f(get('Unstructured',fee),'dp_gap_bp_mean'),f(get('Unstructured',fee),'dp_gap_bp_sd'),f(get('Unstructured',fee),'turnover_mean',3),f"{100*float(get('Unstructured',fee)['exact_hold_fraction_mean']):.1f}%"] for fee in [0,10,25,50]
],[70,122,115,110,111])
p('The conventional actor reduces some turnover as fees increase but generally fails to match utility or inaction structure. In costly cases, mean validation gaps remain about 43 bp. Results vary materially across seeds and are not monotonically improving. This negative result is preserved rather than discarded.')
br()
h('4. Primary actor: policy structure')
fig('06_ppo_vs_dp_policy_maps',w=6.4,maxh=7.55)
p('Figure 2. Matched DP versus the deterministic selected PPO with the median validation CEW seed for each fee. Each cell shows target minus pre-trade weight on the common 201-point state grid and all 52 decision times at X=1. Color near zero is small change, not necessarily exact HOLD. The plotted seeds are representative by a pre-specified median rule, not chosen for visual similarity.','CaptionResearch')
br()
h('5. Exploratory ordered / homogeneous PPO')
p('The primary outcome motivated an architectural sensitivity study, not replacement of the primary experiment. The action lattice has an order and the underlying CRRA optimum is wealth-homogeneous. The second actor therefore masks log wealth internally (the critic still observes it) and uses three network outputs to parameterize ordered target weights and one HOLD category. No DP supervision is supplied.')
eq('m = sigmoid(h<sub>1</sub>),   w = 0.02 + 0.30 sigmoid(h<sub>2</sub>),   z<sub>j</sub> = −(a<sub>j</sub>−m)<super>2</super>/(2w<super>2</super>).')
eq('L<sub>j</sub> = z<sub>j</sub> − log ∑<sub>i</sub> exp(z<sub>i</sub>),   L<sub>H</sub> = h<sub>3</sub> − log 51.')
p('A softmax over these 52 logits gives the final categorical distribution. Training still uses the clipped PPO loss, same utility, action set, randomized starting-weight mixture, training budget and validation set. The actor incorporates smooth ordered targets and the theoretical invariance in wealth, so it is no longer an unrestricted policy class. Symmetric near-zero initialization gives a 50% greedy initial target in all exploratory runs. This is favorable in the nominal Merton case and must not be confused with learned improvement.')
fig('09_structured_ppo_validation_learning',w=6.95,maxh=4.6)
p('Figure 3. Independent exploratory runs (seeds 42001–42005). Results use the same development-validation paths; the architecture was designed after observing the primary arm, so comparisons are exploratory.','CaptionResearch')
br()
h('6. Ordered actor: policy structure')
fig('10_structured_ppo_vs_dp_policy_maps',w=6.4,maxh=7.55)
p('Figure 4. Matched DP and the ordered/homogeneous actor, again choosing the median validation seed for illustration. Smooth action preference is an architectural property; similarity to DP must be measured, not inferred from smoothness. Exact HOLD overlap is evaluated separately. The actor is invariant to wealth by construction.','CaptionResearch')
br()
h('7. Comparative validation results')
fig('13_ppo_architecture_comparison',w=6.95,maxh=4.9)
p('Figure 5. Five-seed means, with sample seed standard deviations on the first panel only. All values use checkpoint selection on the same 2,048 validation paths and should not be treated as confirmatory test results.','CaptionResearch')
table(['Fee','Primary gap','Ordered gap','Primary HOLD IoU','Ordered HOLD IoU'],[
 [str(fee)+' bp',f(get('Unstructured',fee),'dp_gap_bp_mean')+' bp', f(get('Ordered / homogeneous',fee),'dp_gap_bp_mean')+' bp',
 f"{100*float(get('Unstructured',fee)['hold_iou_mean']):.1f}%",f"{100*float(get('Ordered / homogeneous',fee)['hold_iou_mean']):.1f}%"] for fee in [0,10,25,50]
],[64,112,112,120,120])
p('The CEW gap is 10,000(1−CEW<sub>PPO</sub>/CEW<sub>DP</sub>). Exact HOLD intersection-over-union (IoU) counts the overlap divided by the union of HOLD cells on the time/state grid, not merely the absence of observed trades. A policy with favorable CEW may still fail to recover the correct policy structure. At 10 bp the mean gap narrows from 43.89 to 2.03 bp, yet ordered HOLD overlap is only 1.1%. At 50 bp the ordered gap is 8.94 bp and overlap just 14.0%. The negative gap at zero fees is not proof of beating the optimal control: validation selection and path sampling matter. Both arms will be carried forward.')
br()
h('8. Verification, limitations and next phase')
sub('Development evidence and safeguards')
table(['Verification','Outcome'],[
 ['Market and numerical tests + PPO tests','35 passed, 1 optional Gymnasium checker skipped.'],
 ['PPO gradient tests','Finite differences for clipped loss, MLP and ordered decoder; GAE terminal handling, Adam descent, reproducible trajectories and exact checkpoint reload.'],
 ['Cost accounting','Vectorized rollouts reproduce scalar environment wealth and fees; training reward telescopes to utility.'],
 ['Training completion','40 separate completed runs; every selected/final checkpoint hashed; 42,598,400 actual transitions.'],
 ['Reproducibility','Settings, all seeds, logs, validation comparisons, figures and frozen manifests included in source checkpoint.']
],[150,378])
sub('Interpretation')
p('The ordinary PPO estimates are noisy in a small-signal stochastic-control problem: the expected difference between nearby actions is often far smaller than realized market-return variation. Exact hold-region structure is more demanding than a low utility gap near the nominal initial holding. The ordered actor is an exploratory change in inductive bias; symmetric initialization and model selection affect its apparent validation gains. A state grid diagnostic at X=1 is not a probability-weighted measure of realized visitation. Development results alone cannot establish asymptotic convergence, statistical superiority, or robustness to changed markets.')
p('The scalar and vectorized environments use synthetic GBM, not historical security returns. No trading recommendation or live-market claim is made. Neither DP nor the learned policies are exact globally optimal unrestricted controls.')
sub('Phase 5: locked evaluation')
p('Use both frozen policy families on 10,000 independent common paths per configuration. Compare against buy-and-hold, the cost-paying frictionless target, grid-matched DP and refined DP. Compute paired bootstrap intervals conditional on each trained policy, report across-seed variation separately, and analyze fees, turnover, drawdown, utility and frozen-policy stress under altered drift and volatility. Test data must not be used for checkpoint selection, architecture selection or hyperparameter tuning.')
sub('References')
p('[1] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., &amp; Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347. https://arxiv.org/abs/1707.06347','CaptionResearch')
p('[2] Schulman, J., Moritz, P., Levine, S., Jordan, M., &amp; Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR. https://arxiv.org/abs/1506.02438','CaptionResearch')
doc=SimpleDocTemplate(str(OUT),pagesize=letter,leftMargin=42,rightMargin=42,topMargin=42,bottomMargin=53,
                      title='Phase 4: Reinforcement Learning for Dynamic Portfolio Optimization',author='Independent research project')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
