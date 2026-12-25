# Dynamic Portfolio Optimization under Transaction Costs

Phase 6 — standalone research manuscript, December 2026.

This archive contains the complete editable LaTeX manuscript, eleven vector PDF plots generated in Phases 2–5, numerical results used in the manuscript, four generated table fragments and the dependency-free Python table-generation script. No placeholder experimental values are used.

## Build

From this directory on a standard TeX Live or MiKTeX installation:

    python3 make_tables.py
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex

Run pdflatex once more if cross-references require it. All bibliography entries are embedded in main.tex, so BibTeX is not required. Required LaTeX packages: geometry, fontenc, lmodern, amsmath, amssymb, amsthm, graphicx, booktabs, caption, xcolor, float, placeins, hyperref, and fancyhdr.

## Data provenance

- Phase 3: data/dp_convergence.csv, data/hold_regions.csv, data/frictionless_dp_checks.csv, and data/pilot_rollouts.csv.
- Phase 5: data/groups_all.csv and data/nominal_summary.csv contain fixed-policy or arm summaries on the held-out simulations. data/architecture_contrasts.csv contains ordered-minus-standard CE contrasts with paired path intervals; data/policy_structure_all.csv contains per-seed grid results. data/dp_regions_all.csv and data/buy_hold_population_check.csv support inaction and population benchmark diagnostics.
- make_tables.py generates all four .tex table fragments from those archived CSV files. The vector figures are actual outputs of the preceding phases, not synthetic illustrations.
- Full implementation, trained weights, configurations, validation results and reproducible evaluation scripts are in the separate Phase5_Source_Checkpoint.zip; this archive makes the manuscript independently compilable but does not duplicate the full computational checkpoint.

The manuscript is a draft for review, not a peer-reviewed publication. Author: Jiajun Fu, Duke Kunshan University. Acknowledge assistance and claim contributions accurately in any application materials.
