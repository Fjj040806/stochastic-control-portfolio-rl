# Dynamic Portfolio Optimization under Transaction Costs

### Stochastic Optimal Control · Numerical Dynamic Programming · Deep Reinforcement Learning

**Jiajun Fu | Duke Kunshan University | December 2026**

A computational research project examining whether reinforcement learning recovers both the economic value and the optimal trading structure of a finite-horizon portfolio control problem with proportional transaction costs.

[Research manuscript (PDF)](paper/main.pdf) · [Research poster (PDF)](poster_modern/poster.pdf) · [Reproducibility guide](docs/REPRODUCIBILITY.md)

> **Scope:** All market paths are generated from a stylized geometric Brownian motion (GBM) model. This is a simulation-based benchmark study, not a backtest on historical market data or evidence of live trading profitability. The manuscript is a research draft, not a peer-reviewed publication. OpenAI assistance was used in developing the implementation, analysis, and research materials; the repository is a personal project, not an institutional endorsement.

## Research question

Can a model-free PPO agent learn a cost-aware trading policy that approximates the Bellman optimum, including the no-trade region?

The market has one risky asset and one risk-free account. The investor maximizes expected terminal constant-relative-risk-aversion (CRRA) utility subject to exact self-financing, proportional trading costs, and no short selling or leverage.

## Methodology

1. **Stochastic control:** Derive exact wealth and portfolio-weight transitions, apply CRRA homogeneity to reduce the discrete Bellman problem, and characterize the continuous-action terminal no-trade region.
2. **Numerical benchmark:** Solve the finite-horizon Bellman recursion using interpolation and Gauss–Hermite quadrature; check convergence and the frictionless Merton limit.
3. **Reinforcement learning:** Compare standard categorical PPO with an exploratory wealth-homogeneous, ordered-target actor and explicit HOLD action. The PPO implementation uses NumPy and analytic gradients.
4. **Evaluation:** Train 40 policies across two architectures, four fee levels and five seeds; freeze validation-selected models before evaluation on 10,000 common held-out simulated paths and 32 market/preference × fee settings.

![Dynamic programming no-trade boundaries](figures/02_dynamic_hold_boundaries.png)

## Main results

Mean certainty-equivalent (CE) wealth loss relative to matched-grid dynamic programming, in basis points (lower is better):

| Transaction cost | Standard PPO | Ordered PPO |
|---:|---:|---:|
| 0 bp | 20.63 | 3.62 |
| 10 bp | 51.32 | 6.48 |
| 25 bp | 45.68 | 9.78 |
| 50 bp | 47.91 | 10.28 |

![Held-out certainty-equivalent wealth comparisons](figures/14_heldout_nominal_cew_gaps.png)

The ordered actor reduced the nominal 10 bp fee CE deficit by 44.83 bp (conditional paired path-bootstrap interval: 40.70–48.97 bp). However, neither learned architecture recovered the exact HOLD region well, and both were below buy-and-hold in the nominal held-out sample. Under parameter shifts, frozen-policy absolute utility deteriorated. The ordered architecture is exploratory, not a confirmatory comparison; conditional path uncertainty is distinct from training-seed variability.

![Frozen-policy parameter stress tests](figures/19_frozen_policy_stress.png)

See the [manuscript](paper/main.pdf) for definitions, derivations, comparisons, and limitations.

## Research poster

[Open the full-resolution research poster](poster_modern/poster.pdf)

[![Research poster](poster_modern/preview.png)](poster_modern/poster.pdf)

## Repository structure

| Directory | Contents |
|---|---|
| `portfolio_control/` | Market dynamics, dynamic programming, PPO, evaluation and inference |
| `configs/` | Market, model, training and locked evaluation settings |
| `scripts/` | Benchmark generation, training, evaluation, analysis and report generation |
| `tests/` | Numerical consistency, PPO gradient and inference tests |
| `results/` | Numerical benchmarks, frozen selected/final weights, training records and aggregate held-out results |
| `figures/` | Computational plots |
| `paper/` | PDF manuscript, editable LaTeX, figures and numerical tables |
| `poster_modern/` | PDF poster, LaTeX, figures and archived numerical tables |
| `docs/` | Detailed reproducibility guide |

## Reproduce

From the repository root, using Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/lock_phase5.py
```

The frozen Phase 4 model checkpoints and evaluation lock are archived. The full experiment can be reproduced following the [reproducibility guide](docs/REPRODUCIBILITY.md), including all model training, Phase 3 numerical calculations, and Phase 5 held-out evaluation. Per-scenario raw wealth/resample arrays, the regenerated bootstrap cache and build logs are deliberately omitted from the public repository to reduce size; all aggregate results and the required frozen model checkpoints are retained. Re-running training overwrites local checkpoints; use a separate copy if preserving archived weights.

## Citation

Jiajun Fu, *Dynamic Portfolio Optimization under Transaction Costs: A Stochastic Optimal Control and Deep Reinforcement Learning Approach*, research manuscript, December 2026.
