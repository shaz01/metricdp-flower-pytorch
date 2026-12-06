# CIA v5 X1: dispersion inflation against metric privacy (T-C)

Agent L, CUDA laptop, 2026-12-04. Branch `feature/cia-v5-dispersion-inflation`. Protocol and decisions:
`results/cia_v5/dispersion_inflation/STATE.md`. Numbers: `prediction.json` (X1-0), `head_analysis.json` (frozen head),
`eurosat_analysis.json` (EuroSAT stage). All T-C numbers stand apart from every passive gate (ROADMAP Section 2, item 7).

## Attack

Metric privacy's noise is `z C / (N d_t)`, with `d_t` the largest pairwise mean layer-wise distance between submitted
models. One participant (threat model T-C, an active client present in both worlds) adds a vector `v_t` of size
`lambda sqrt(2) s_t` in that metric (`s_t` its own update size, random direction per layer) to its submission. The
server clips its update like any other, so its influence on the aggregate stays bounded, but `d_t` grows and the noise
shrinks for everyone. Repairs: (a) measure `d_t` on clipped models (then `d_t <= 2C`); (b) A-5's private median.

## X1-0 (zero GPU)

The mapping "mean metric-privacy noise placed on global DP's curve of the same design" reproduces unattacked metric
privacy on EuroSAT: predicted AUC 0.703 and 0.678 against observed 0.706 and 0.679 at 1x and 2x (4x: 0.671 against
0.685). It predicts that `lambda >= 5` brings attacked metric privacy within 0.02 of vanilla (0.723) at every level.
Caveat: unattacked metric privacy at 1x (0.706) is already within 0.02 of vanilla, so only 2x and 4x are informative.

## Frozen head (CPU; P5's design, 48 clients, `R = 32`, `lambda = 10`)

P5's global DP mu 2 AUC 0.639 reproduced first. Vanilla 0.921 [0.905, 0.938].

| mu | Config | Accuracy | AUC [97.5%] | TPR 1% | TPR 5% | Mean noise std |
|---|---|---|---|---|---|---|
| 2 | global DP | 0.842 | 0.639 [0.598, 0.680] | 0.037 | 0.107 | 0.0306 |
| 2 | metric privacy | 0.830 | 0.631 [0.591, 0.672] | 0.029 | 0.088 | 0.0331 |
| 2 | attacked, every round | 0.916 | 0.810 [0.783, 0.836] | 0.086 | 0.361 | 0.0071 |
| 2 | attacked, alternate rounds | 0.854 | 0.747 [0.714, 0.780] | 0.078 | 0.236 | 0.0212 |
| 2 | repair (a), unattacked | 0.688 | 0.565 [0.519, 0.611] | 0.020 | 0.053 | 0.0615 |
| 2 | repair (a), attacked | 0.740 | 0.592 [0.549, 0.635] | 0.023 | 0.066 | 0.0504 |
| 2 | repair (b), unattacked | 0.736 | 0.558 [0.524, 0.592] | 0.016 | 0.064 | 0.0514 |
| 2 | repair (b), attacked | 0.736 | 0.560 [0.525, 0.594] | 0.014 | 0.064 | 0.0505 |
| 2 | global DP, attacked | 0.839 | 0.642 [0.600, 0.683] | 0.041 | 0.107 | 0.0306 |
| 4 | global DP | 0.900 | 0.726 [0.690, 0.762] | 0.057 | 0.205 | 0.0153 |
| 4 | metric privacy | 0.888 | 0.708 [0.673, 0.743] | 0.051 | 0.193 | 0.0187 |
| 4 | attacked, every round | 0.920 | 0.865 [0.846, 0.884] | 0.117 | 0.477 | 0.0036 |
| 4 | attacked, alternate rounds | 0.899 | 0.802 [0.778, 0.826] | 0.123 | 0.332 | 0.0116 |
| 4 | repair (a), attacked | 0.864 | 0.665 [0.624, 0.706] | 0.049 | 0.131 | 0.0252 |
| 4 | repair (b), attacked | 0.839 | 0.633 [0.588, 0.678] | 0.018 | 0.109 | 0.0293 |

Levels mu 0.5 and 1 are in `head_analysis.json`.

**Outcome rule** (attacked AUC within 0.02 of vanilla, pair jackknife at 97.5%): not met at any level. Closest:
attacked every round at mu 4, -0.056 [-0.072, -0.040] from vanilla.

Matched accuracy against global DP (A1 statistic, 97.5%; `d'` ratio):

| Comparison | 0.843 | 0.714 |
|---|---|---|
| Metric privacy | +0.008 [-0.001, +0.017] (1.06) | -0.005 [-0.015, +0.004] (0.93) |
| Attacked, every round | +0.024 [-0.001, +0.050] (1.18) | not testable |
| Attacked, alternate rounds | +0.099 [+0.051, +0.148] (1.79) | +0.083 [+0.038, +0.128] (2.11) |
| Repair (a), attacked | +0.012 [+0.001, +0.023] (1.09) | +0.008 [-0.003, +0.019] (1.10) |
| Repair (b), attacked | +0.004 [-0.046, +0.054] (1.03) | -0.021 [-0.071, +0.029] (0.73) |
| Global DP, attacked | +0.006 [+0.003, +0.010] (1.05) | +0.004 [+0.001, +0.007] (1.06) |

Reading:
- The attack works on the configured level: one participant cuts the noise 4-5x and lifts AUC by 0.16-0.18 at mu 2
  and 4, with TPR at 5% FPR up 2.5-4x. It does not remove the protection entirely on this design.
- Inflating every round mostly moves metric privacy along global DP's curve (less noise also buys accuracy), as the
  roadmap expected. Inflating in alternate rounds does not: the low-noise rounds leak and the noisy rounds hold
  accuracy back, so at matched accuracy metric privacy then leaks clearly more than global DP. A one-line change in
  the attacker's schedule turns metric privacy from "equivalent to global DP" into "worse".
- Both repairs remove the attack (attacked within 0.03 AUC of unattacked) and sit on global DP's curve at matched
  accuracy; both cost accuracy at a given `z` (mu 2: 0.688 and 0.736 against 0.830), i.e. they trade metric
  privacy's accuracy advantage away.
- Global DP is unaffected (+0.006, the attacker's own clipped update).

## EuroSAT stage (GPU)

P3's design (`design_seed = 2`, `R = 32`, every round logged), `lambda = 10`, attacker in slot 0, same seeds as the
committed unattacked runs (P3 `p3-mp-r2x`, Q1 `q1-mp-r4x`). Reproduced first: P3's metric privacy 1x AUC 0.706 and
v4 Z2's 1x gain +0.025 [-0.000, +0.051]. Vanilla (M2, same design): accuracy 0.803, AUC 0.723. Standard 11-checkpoint attacker,
pair jackknife at 97.5%. 96 runs; the drop rule for repair (a) was checked at 64 runs (828 minutes, limit 840), so
repair (a) ran.

| Config | Accuracy | AUC (11) [97.5%] | AUC (51) | TPR 1% | TPR 5% | Noise / unattacked | Attacked - vanilla |
|---|---|---|---|---|---|---|---|
| Metric privacy 2x, unattacked | 0.678 | 0.679 | | | | 1 | |
| Metric privacy 2x, attacked | 0.794 | 0.719 [0.670, 0.767] | 0.750 | 0.045 | 0.166 | 0.15 | -0.005 [-0.026, +0.016] |
| Metric privacy 4x, unattacked | 0.606 | 0.685 | | | | 1 | |
| Metric privacy 4x, attacked | 0.783 | 0.719 [0.669, 0.768] | 0.737 | 0.039 | 0.160 | 0.18 | -0.005 [-0.031, +0.022] |
| Repair (a) 4x, attacked | 0.676 | 0.671 [0.617, 0.726] | 0.711 | 0.033 | 0.195 | 0.58 | -0.052 [-0.086, -0.018] |

Global DP on the same design (11 checkpoints): 1x 0.785 / 0.720, 2x 0.741 / 0.700, 4x 0.662 / 0.670 (accuracy / AUC).

**Outcome rule** ("configured protection removed" if the interval of attacked - vanilla lies above -0.02): not met at
2x or 4x. Both point estimates are 0.005 from vanilla, but the lower bounds (-0.026, -0.031) fall below -0.02, so the
rule's interval is too wide to conclude removal at `R = 32`.

**Matched accuracy against global DP** at 0.740 and 0.660: not testable. The attacked runs reach 0.783-0.794, so
their curve (with vanilla) does not reach either target.

Reading:
- One participant cuts metric privacy's noise to 15-18% of its configured level (5.7-6.6x less) and the released
  model gains 0.12-0.18 accuracy. The AUC goes from 0.679-0.685 to 0.719, which is vanilla's level (0.723) and global
  DP 1x's at the same accuracy (0.785 / 0.720). On this design the protection that remains is about what global DP
  gives at that accuracy, and close to none against vanilla, but the pre-registered rule does not call it removed.
- The 51-round attacker sees more on the attacked runs (0.750 and 0.737 against 0.719).
- Repair (a) holds the AUC below unattacked metric privacy 4x (0.671 against 0.685; -0.052 [-0.086, -0.018] from
  vanilla), although the noise still falls to 58% of its configured level: with distances measured on clipped models,
  `d_t` is bounded by `2C` but the attacker can still push it to that bound.
- The EuroSAT design's attack curve is flat near vanilla (global DP 1x-4x spans 0.670-0.720), as STATE's caveat
  noted, which limits how far any attack can be told apart from "removed" at `R = 32`.
