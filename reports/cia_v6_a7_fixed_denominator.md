# CIA roadmap v6, item 15: A-7 with a secret participant count (fixed noise denominator)

**PROVISIONAL (2026-12-11): the IN worlds below were trained on another machine than the OUT worlds, which the attacker could read. They are being retrained; do not quote these numbers until this line is removed (STATE.md Amendment 1).**

Roadmap v6 Section 5 item 15 (Section 10 decision 4, 2026-12-10). Agent L, branch `feature/cia-v6-a7-fixed-denominator`. Design and the reading rule, fixed before any run:
`results/cia_v6/a7_fixed_denominator/STATE.md`. Numbers: `analysis.json`, `tables/a7_fixed_denominator.csv`, from `analyze_fd.py`.

## 1. Question

In P1's 3-client setting the noise std is `z C / (n_t d_t)` with `n_t` = 3 (IN) or 2 (OUT), so the participant count is readable from the noise level under global DP too. How much
of A-7's calibrated AUC (0.973-1.000) is that count? The rerun uses a fixed denominator `N = 3` in both worlds (noise `z C / N` for global DP, `z C / (N d_t)` for metric privacy).

## 2. Design as run

P1's setting, 20 pairs, `design_seed = 1`, `z = 0.01` and `z = 0.024`. IN worlds are P1's committed runs (their noise is the same law since `n_t = 3 = N`); the 80 OUT worlds
(20 per configuration) are new. P1's reproduction check passed first (M2 vanilla AUC 0.723; P1's `analysis.json` regenerated identically). **Determinism check:** rerunning pair 0's IN world
under the new flag does not reproduce P1's run exactly (max absolute difference of the per-round noisy-shadow loss 0.311 for global DP and 0.418 for metric privacy; of the clean shadow
loss 0.150 and 0.047): GPU training is not bitwise reproducible. The IN worlds are the same law, not the same draws, so reusing them is valid but the IN accuracies below are P1's, not independent.

## 3. Results (calibrated attacker, 95% pair jackknife, 20 pairs)

| Configuration | Calibrated AUC, fixed denominator | P1 (count readable) | Clean-shadow AUC | Noise-level-only attacker | Accuracy IN / OUT (fixed) | Accuracy IN / OUT (P1) |
|---|---|---|---|---|---|---|
| Global DP, `z = 0.01` | 0.965 [0.919, 1.011] | 1.000 [1.000, 1.000] | 1.000 | 0.500 [0.500, 0.500] | 0.947 / 0.908 | 0.947 / 0.862 |
| Metric privacy, `z = 0.01` | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 0.887 [0.762, 1.013] | 0.957 / 0.915 | 0.957 / 0.911 |
| Global DP, `z = 0.024` | 0.762 [0.603, 0.922] | 0.973 [0.927, 1.018] | 0.978 | 0.500 [0.500, 0.500] | 0.672 / 0.723 | 0.672 / 0.617 |
| Metric privacy, `z = 0.024` | 0.945 [0.880, 1.010] | 0.985 [0.956, 1.014] | 1.000 | 0.828 [0.662, 0.993] | 0.915 / 0.878 | 0.915 / 0.773 |

Paper's statistic, median over pairs, fixed denominator: 0.735, 0.890, 0.634 and 0.759 (P1: 0.853, 0.887, 0.497, 0.812). TPR at 5% FPR: 0.85, 1.00, 0.10, 0.85. Mean noise std (global DP): 0.0167 in both worlds at
`z = 0.01` and 0.0400 at `z = 0.024` (the count channel is closed: the noise-level attacker is exactly 0.500). Metric privacy's noise differs between worlds only through `d_t`
(0.0105 IN against 0.0117 OUT at `z = 0.01`), which the noise-level attacker still reads (0.887, 0.828).

## 4. Reading (the rule in STATE.md)

- **At the paper's accuracy (`z = 0.024`): no verdict.** Metric privacy's lower bound (0.880) is above 0.65, but global DP's (0.603) is not, and its interval excludes 0.5, so neither "stands" nor "count channel" applies to both mechanisms.
- **At `z = 0.01`: "A-7 stands without the count channel"** (lower bounds 0.919 and 1.000).
- **What the numbers say, without a verdict:** for global DP at `z = 0.024` the AUC falls from 0.973 to 0.762, so most of that headline number came from the count; the clean-shadow attacker still identifies the target (0.978), so
  the target's records are memorized, but the calibrated attacker on the noisy shadow is much weaker once the count is hidden (TPR at 5% FPR 0.10). For metric privacy the AUC stays high (0.945), but a second channel remains:
  its noise level still separates IN from OUT (0.828-0.887) through the distance factor `d_t`. Accuracy moved with the fixed denominator (OUT accuracy of global DP at `z = 0.024` 0.723 against 0.617);
  the OUT accuracy is not matched between mechanisms, so no mechanism comparison is made here.
- **For the papers:** the count channel is real and applies to global DP; closing it lowers the global-DP number at the paper's accuracy to 0.762 [0.603, 0.922], leaves metric privacy near 0.945, and leaves A-7's
  qualitative claim (the target is identifiable at the paper's noise) intact at `z = 0.01`. A-3, not A-7, leads the audit paper.

## 5. Cost and anomalies

About 3.3 h of wall-clock (2026-12-10 16:00 to 19:19, one worker, 82 runs) against the 12 GPU-h cap. No run failed. Intervals above 1 are P1's unclipped pair-jackknife bounds.
