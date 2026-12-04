# Q1 findings: A-3 under the every-round attacker

Roadmap v4 Q1 (`feature/cia-v4-every-round`), gate computed 2026-12-01 21:45. Source: `analysis.json` (written by
`analyze.py` from the committed run folders). Protocol `PROTOCOL.md`; design and gate `STATE.md`. The owner closes the
package and decides the A-3 text.

## Reproduce first

P3 metric privacy 1x, 11 checkpoints: AUC **0.706** (published 0.706). Z2 every-round gain at 1x: **+0.025 [-0.000,
0.051]** (published). Both to 3 decimals, before any new number.

## Gate G-Q1 (51-checkpoint calibrated attacker, metric privacy minus global DP, pair jackknife 97.5%)

| Target | MP AUC | GDP AUC | Difference [97.5%] | Two-way bootstrap | `d'` ratio | Outcome |
|---|---|---|---|---|---|---|
| 0.740 | 0.730 | 0.721 | +0.008 [-0.010, +0.027] | [-0.015, +0.030] | 1.04 | **equivalent at every round** |
| 0.660 | 0.714 | 0.698 | +0.015 [+0.000, +0.030] | [-0.010, +0.042] | 1.09 | **different** |

Both targets are testable: the global-DP curve now spans 0.542-0.785 (with the declared `q1-gdp-r8x`), metric privacy
0.606-0.752, and every leave-one-pair-out curve reaches both targets.

**Reading of 0.660.** The protocol's label is "different": the interval excludes 0 (low end +0.0003) and leaves
[-0.03, +0.03] at its upper end (+0.0303). Both margins are a fraction of a thousandth. The two-way bootstrap interval
contains 0, the 11-checkpoint statistic on the same runs shows no detectable difference, and the `d'` ratio is 1.09.
So the every-round attacker finds metric privacy at most about 0.03 AUC leakier than global DP at 0.660, with the
interval touching both edges; under the gate's wording, the A-3 text changes at this target.

## Alongside (same runs)

| View | 0.740 | 0.660 |
|---|---|---|
| 11 vs 11 checkpoints | +0.002 [-0.018, +0.022], equivalent | +0.010 [-0.023, +0.043], no detectable difference |
| MP 51 vs GDP 11 | +0.030 [-0.010, +0.070] | +0.044 [+0.004, +0.083] |
| MP 11 vs GDP 51 | -0.020 [-0.047, +0.008] | -0.018 [-0.044, +0.008] |
| Top decile, 51 vs 51 | -0.012 [-0.058, +0.034] | -0.001 [-0.037, +0.036] |

The every-round view raises both mechanisms: per-level gains (51 minus 11) are +0.013 to +0.029 for global DP and
+0.011 to +0.041 for metric privacy. Comparing a 51-checkpoint attacker on one mechanism with an 11-checkpoint attacker on
the other would wrongly suggest a gap; matched attackers remove most of it.

Published A-3 at 0.740 (11 checkpoints): -0.000 [-0.019, 0.018]; Q1's own runs, 11 checkpoints: +0.002 [-0.018, 0.022].

## Per configuration (51 checkpoints, all candidates)

| Config | Accuracy | Lowest client | AUC [97.5%] | TPR at 1% / 5% FPR |
|---|---|---|---|---|
| `q1-gdp-r1x` | 0.785 | 0.577 | 0.733 [0.687, 0.779] | 0.037 / 0.156 |
| `q1-gdp-r2x` | 0.741 | 0.512 | 0.721 [0.670, 0.772] | 0.037 / 0.164 |
| `q1-gdp-r4x` | 0.662 | 0.365 | 0.699 [0.644, 0.754] | 0.037 / 0.170 |
| `q1-gdp-r8x` | 0.542 | 0.175 | 0.679 [0.628, 0.729] | 0.047 / 0.195 |
| `p3-mp-r1x` | 0.752 | 0.517 | 0.731 [0.681, 0.782] | 0.051 / 0.139 |
| `p3-mp-r2x` | 0.678 | 0.393 | 0.720 [0.668, 0.771] | 0.043 / 0.168 |
| `q1-mp-r4x` | 0.606 | 0.261 | 0.696 [0.639, 0.753] | 0.041 / 0.186 |

No AUC exceeds 0.95 (no clipped bootstrap needed). Lowest-client accuracy at the targets: 0.497 (MP) vs 0.510 (GDP) at
0.740; 0.360 vs 0.362 at 0.660.

## Reported, not gated

- **Determinism across GPUs:** Q1's global-DP runs are not bit-identical to M2's on the same seeds (largest
  shadow-loss difference at the 11 checkpoints 0.28-0.48), but the 11-checkpoint AUCs agree within 0.004 (M2 vs Q1:
  0.720/0.720, 0.702/0.700, 0.666/0.670, 0.671/0.672) and accuracies within 0.002.
- **Mixed machines in the metric-privacy curve:** `p3-mp-r1x/r2x` ran on the compute server, `q1-mp-r4x` on the
  laptop; at 0.660 the curve interpolates between `p3-mp-r2x` (0.678) and `q1-mp-r4x` (0.606). The determinism check
  above bounds the machine effect on AUC at a few thousandths, below the gate's resolution, but it is not zero.

## Limits

One dataset (EuroSAT), one design (`design_seed = 2`, `R = 32`), one attacker family (calibrated loss trajectory). The
0.660 label rests on interval edges within 0.001 of both thresholds.
