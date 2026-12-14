# CIA v7 E2: repair (b), the private median, at matched accuracy on the frozen head

Pre-registration: `results/cia_v7/e2_repair_b/STATE.md` (committed before any run). Reduced design (stated there): frozen
head only, because the EuroSAT CNN arm was projected over the 15 GPU-hour cap from committed per-run cost. Code:
`results/cia_v7/e2_repair_b/run_e2.py` (runs through `results/cia_v5/dispersion_inflation/head.py` unchanged). Analysis:
`results/cia_v7/e2_repair_b/analysis.json`.

## Protocol

48 clients, the head of `head.py`, arms `pmed` (private-median calibration, no attacker) and `pmedinf` (private median,
one inflating client at lambda 10). New levels mu 1.5, 6 and 8 with 32 replicates each, added to the committed levels
0.5, 1, 2 and 4, so the private-median accuracy curve now spans the two targets from both sides. Hyperparameters: mu 8
has its own tuned entry; 1.5 and 6 use the entries of levels 2 and 4 (rule and clarification in STATE.md, logged before
any run). Statistic: `formal_cia.matched` (AUC interpolated at the target accuracy, difference to global DP, 97.5% pair
jackknife, 500 resamples); margin 0.03. Equivalent if the interval lies inside +/-0.03; leaks more or less if it excludes 0
on that side; otherwise inconclusive.

Checks: (1) rerunning `pmed` and `pmedinf` at mu 2, replicate 0, reproduced the committed run files exactly (largest
difference 0 in final accuracy and every shadow loss); (2) with committed levels only, the analysis reproduces
`head_analysis.json`'s four `matched_vs_gdp` cells exactly (largest difference 0). 192 runs, 0 failures, 0.0331 CPU
wall-clock hours of the 15-hour cap.

## Accuracy (mean final server test accuracy, 32 replicates)

| mu | pmed | pmedinf |
|---|---|---|
| 0.5 | 0.287 | 0.282 |
| 1 | 0.462 | 0.454 |
| 1.5 | 0.683 | 0.681 |
| 2 | 0.736 | 0.736 |
| 4 | 0.838 | 0.839 |
| 6 | 0.877 | 0.877 |
| 8 | 0.912 | 0.913 |

## Primary cells (matched AUC difference to global DP, 97.5% pair jackknife)

| Target | Cell | AUC (mechanism, gDP) | Difference | Verdict | TPR at 5% FPR difference |
|---|---|---|---|---|---|
| 0.843 | pmed-gdp | 0.635, 0.641 | -0.006 [-0.054, +0.043] | inconclusive | +0.006 [-0.099, +0.110] |
| 0.843 | pmedinf-gdp | 0.638, 0.641 | -0.003 [-0.053, +0.048] | inconclusive | +0.004 [-0.098, +0.106] |
| 0.714 | pmed-gdp | 0.550, 0.578 | -0.027 [-0.078, +0.024] | inconclusive | -0.009 [-0.071, +0.052] |
| 0.714 | pmedinf-gdp | 0.553, 0.578 | -0.025 [-0.077, +0.027] | inconclusive | -0.012 [-0.068, +0.045] |

## Secondary cells

| Target | Cell | Difference | Verdict |
|---|---|---|---|
| 0.843 | pmedinf-pmed | +0.003 [-0.002, +0.008] | equivalent |
| 0.843 | pmed-mp | -0.013 [-0.061, +0.035] | inconclusive |
| 0.714 | pmedinf-pmed | +0.002 [-0.001, +0.005] | equivalent |
| 0.714 | pmed-mp | -0.022 [-0.072, +0.028] | inconclusive |

## Reading

All four primary cells are inconclusive: the point estimates are small (between -0.027 and -0.003) but each interval is
about 0.1 wide, wider than the +/-0.03 margin, so the private median is neither shown equivalent to global DP nor shown to
differ from it at matched accuracy. Adding the new levels changed the intervals little (committed levels only: 0.843
+0.003 [-0.044, +0.050] and 0.714 -0.023 [-0.072, +0.026] for `pmed - gdp`); every cross-mechanism interval here is
about 0.1 wide at 32 replicates per level, while the same-mechanism comparison below is about 0.01 wide. The attack's effect on the private median is
shown equivalent to zero at both targets (`pmedinf - pmed`), which is the repair's claim; the comparison of the private
median with unrepaired metric privacy (`pmed - mp`) is inconclusive. TPR at 5% FPR agrees: every interval includes 0.

