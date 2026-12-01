# CIA roadmap v4, Q1: A-3 under the every-round attacker

Package Q1 of `research/cia_roadmap_v4/ROADMAP.md` (direction G1), Agent L, branch `feature/cia-v4-every-round`, on
the CUDA laptop (GPU at 50 W). Closed by the owner on 2026-12-01 (ROADMAP Section 10 decision 4). Not merged by Agent L.

All numbers come from committed artifacts in `results/cia_v4/every_round/`:
- `STATE.md` (design and log), `PROTOCOL.md` (fixed before any run);
- `analysis.json`, from `analyze.py`; `FINDINGS.md`; `monitor/SUMMARY.md`;
- the 160 new runs in `results/`, plus P3's committed metric-privacy runs (`results/cia_v3/robustness/results/`).

## 1. Question

A-3, the paper's claim that metric privacy leaks like global DP at matched accuracy, was measured with the
11-checkpoint attacker. Z2 (roadmap v4 diagnostics) showed that an attacker who sees all 51 rounds raises metric
privacy's AUC by +0.025 to +0.041. Does global DP gain as much, so that A-3 holds at every round?

## 2. Design

- EuroSAT in M2's regime (48 slots, label-Dirichlet 0.3, layout seed 42, 50 rounds, 5 local epochs, clip 5, equal
  weights); randomized inclusion with `R = 32`, `design_seed = 2` (32 candidates, 16 IN per replicate); shadow losses
  at every round.
- Global DP at `r` 0.001546, 0.003092, 0.006184 and, by the declared accuracy-only trigger, 0.012368 (32 runs each);
  metric privacy at 0.006184 (32 runs) next to P3's committed every-round runs at 0.001546 and 0.003092.
- No private randomness is shared between worlds: each replicate draws its own client and noise seeds; a candidate's
  IN and OUT trials come from different replicates.
- **Gated statistic:** A1's matched statistic (metric-privacy curve minus global-DP curve, both linear in mean final
  accuracy) at 0.740 and 0.660, with the 51-checkpoint calibrated attacker for both mechanisms; pair jackknife at
  97.5%, two-way bootstrap alongside. The 11-checkpoint attacker on the same runs is reported next to it.
- **Reproduction first:** P3's metric privacy 1x at 11 checkpoints, AUC 0.706, and Z2's gain +0.025 [-0.000, 0.051]:
  both reproduced to 3 decimals before any new number.

## 3. Gate

G-Q1 (verbatim): "At each bracketed target, metric privacy minus global DP inside +-0.03 by the pair jackknife at 97.5%
is "equivalent at every round". Outside it, the A-3 text changes. Either outcome goes into the paper; a target outside a
curve's range is "not testable"." Operational reading: the whole interval in [-0.03, +0.03].

## 4. Results

### G-Q1

| Target | MP AUC | GDP AUC | Difference [97.5%] | Two-way bootstrap | `d'` ratio | Outcome |
|---|---|---|---|---|---|---|
| 0.740 | 0.730 | 0.721 | +0.008 [-0.010, +0.027] | [-0.015, +0.030] | 1.04 | equivalent at every round |
| 0.660 | 0.714 | 0.698 | +0.015 [+0.000, +0.030] | [-0.010, +0.042] | 1.09 | different |

At 0.660 the interval's ends are +0.0003 and +0.0303: it excludes 0 and leaves [-0.03, +0.03], each by less than 0.001.
Both targets are testable (global DP spans 0.542-0.785 with the extension; metric privacy 0.606-0.752; every
leave-one-pair-out curve reaches both).

### Same runs, other attacker pairings

| View | 0.740 | 0.660 |
|---|---|---|
| 11 vs 11 checkpoints | +0.002 [-0.018, +0.022], equivalent | +0.010 [-0.023, +0.043], no detectable difference |
| MP 51 vs GDP 11 | +0.030 [-0.010, +0.070] | +0.044 [+0.004, +0.083] |
| MP 11 vs GDP 51 | -0.020 [-0.047, +0.008] | -0.018 [-0.044, +0.008] |
| Top decile, 51 vs 51 | -0.012 [-0.058, +0.034] | -0.001 [-0.037, +0.036] |

Published A-3 at 0.740: -0.000 [-0.019, 0.018]; Q1's own runs at 11 checkpoints: +0.002 [-0.018, 0.022].

### Per configuration (51 checkpoints, all candidates)

| Config | Accuracy | Lowest client | AUC [97.5%] | Gain 51 - 11 | TPR at 1% / 5% FPR |
|---|---|---|---|---|---|
| `q1-gdp-r1x` | 0.785 | 0.577 | 0.733 [0.687, 0.779] | +0.013 | 0.037 / 0.156 |
| `q1-gdp-r2x` | 0.741 | 0.512 | 0.721 [0.670, 0.772] | +0.021 | 0.037 / 0.164 |
| `q1-gdp-r4x` | 0.662 | 0.365 | 0.699 [0.644, 0.754] | +0.029 | 0.037 / 0.170 |
| `q1-gdp-r8x` | 0.542 | 0.175 | 0.679 [0.628, 0.729] | +0.007 | 0.047 / 0.195 |
| `p3-mp-r1x` | 0.752 | 0.517 | 0.731 [0.681, 0.782] | +0.025 | 0.051 / 0.139 |
| `p3-mp-r2x` | 0.678 | 0.393 | 0.720 [0.668, 0.771] | +0.041 | 0.043 / 0.168 |
| `q1-mp-r4x` | 0.606 | 0.261 | 0.696 [0.639, 0.753] | +0.011 | 0.041 / 0.186 |

Lowest-client accuracy at the targets: 0.497 (MP) and 0.510 (GDP) at 0.740; 0.360 and 0.362 at 0.660. No AUC exceeds
0.95.

## 5. Anomalies and deviations

- **Declared extension run.** After `q1-gdp-r4x` completed (mean accuracy 0.6616), 0.660 lay outside 13 of the 16
  leave-one-pair-out ranges, so PROTOCOL.md Section 3's accuracy-only trigger added `q1-gdp-r8x` (32 runs). Its cost
  condition no longer applied (decision 3).
- **Not bit-identical across GPUs.** Q1's global-DP runs on the laptop differ from M2's compute-server runs on the same
  seeds (largest shadow-loss difference at the 11 checkpoints 0.28-0.48), but the 11-checkpoint AUCs agree within 0.004
  and accuracies within 0.002. The runs are new draws of the same design.
- **Mixed machines in the metric-privacy curve.** At 0.660 the curve interpolates between `p3-mp-r2x` (compute server)
  and `q1-mp-r4x` (laptop). The machine effect on AUC is a few thousandths by the check above, below the gate's
  resolution, but not zero.
- **Power.** Rounds of the first runs ran at 65-80 W before the owner turned `nvidia-powerd` off for temperature; all
  later runs at 50 W. Speed only; results do not depend on it.

## 6. Conclusions

- A-3 holds at every round at 0.740: with all 51 rounds observed by both attackers, metric privacy and global DP are
  equivalent within +-0.03.
- At 0.660 the every-round attacker finds metric privacy at most about 0.03 AUC leakier (+0.015 [+0.000, +0.030]); the
  protocol's label is "different", on interval edges within 0.001 of both thresholds; the two-way bootstrap and the
  11-checkpoint attacker see no detectable difference.
- The every-round view raises both mechanisms by similar amounts; a 51-checkpoint attacker on one mechanism against an
  11-checkpoint attacker on the other overstates the gap (+0.044 at 0.660).
- **A-3 text (owner, decision 4):** "With every round observed, metric privacy matches global DP at 0.740 (+0.008
  [-0.010, +0.027]); at 0.660 it is at most about 0.03 AUC leakier (+0.015 [+0.000, +0.030]), a difference at the edge
  of the design's resolution; under the 11-checkpoint attacker there is no detectable difference at either target."
- Limits: one dataset, one design (`design_seed = 2`, `R = 32`), one attacker family (calibrated loss trajectory).

## 7. Cost

160 runs, all complete on the first try. About 34.3 GPU-h of occupancy at the 50 W limit (two runs at once, median
1,544 s each); 68.0 h summed run time. The roadmap's 21 GPU-h cap was waived by the owner (decision 3). GPU temperature
while busy: mean 64.5 C, max 77 C.
