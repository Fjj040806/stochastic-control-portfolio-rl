# Dynamic Portfolio Optimization under Transaction Costs

**Jiajun Fu — Duke Kunshan University**

Modern editorial alternative to the Phase 7 research poster. One print-ready 48 x 36 inch landscape PDF, warm ivory and burgundy palette, asymmetrical two-column composition, five vector scientific visualizations. The paper, original poster, models and test results are unchanged.

## Rebuild
Use Python 3 with NumPy and Matplotlib, plus a standard TeX Live or MiKTeX installation:
    python3 make_figures.py
    pdflatex -interaction=nonstopmode -halt-on-error ./poster.tex
    pdflatex -interaction=nonstopmode -halt-on-error ./poster.tex

The source uses geometry, fontenc, lmodern, amsmath, amssymb, graphicx, xcolor, colortbl, array, booktabs, textpos and hyperref. Figure PDFs are included for direct compilation. Always check that the poster fits on one page after changing text or fonts.

## Data provenance
- ce_intervals.pdf: Phase 5 mean seed-level certainty-equivalent gaps and conditional paired path-bootstrap intervals, from groups_all.csv.
- hold_frequency.pdf: realized exact-HOLD decision fractions at positive fees, from groups_all.csv.
- dp_hold_bands.pdf: actual Phase 3 refined DP HOLD intervals, from hold_regions.csv.
- terminal_inaction.pdf: 81-node Gauss-Hermite quadrature of the analytical terminal derivative under the nominal parameters.
- robustness_heatmap.pdf: standard PPO minus ordered PPO mean DP-relative CE gap, directly computed from groups_all.csv, for the 32 scenario-fee combinations. Positive favors ordered; negative favors standard.
Other archived CSVs support reported contrasts and sensitivity checks. No new performance claims or synthetic experimental data are introduced. Consult the companion paper for complete mathematical definitions, proofs and limitations, and the Phase 5 checkpoint for the simulation implementation.

Research presentation based on a stylized simulated market, not a publication or institutional endorsement. Accurately disclose contributions and assistance when presenting the work.
