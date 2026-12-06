# CIA roadmap v5, V1: release policy (how much would hiding intermediate models buy?)

Agent L, CUDA laptop, 2026-12-04. Branch `feature/cia-v5-release-policy`. Zero GPU: committed every-round runs
rescored. Code `results/cia_v5/release_policy/analyze.py`, numbers `analysis.json` and `tables/levels_by_view.csv`,
`tables/matched_by_view.csv` in the same folder, state in `STATE.md`. No gate (ROADMAP Section 3, V1).

## Reproduction

Before any new number: P3's metric privacy 1x AUC **0.706**, Z2's every-round gain **+0.025 [-0.000, 0.051]** and Q1's
metric privacy minus global DP at 0.740 **+0.008 [-0.010, +0.027]**, all to 3 decimals.

## Design

Committed EuroSAT runs (`design_seed = 2`, `R = 32` in complementary pairs, 51 checkpoints logged): Q1's global DP 1x,
2x, 4x, 8x and metric privacy 4x; P3's metric privacy 1x and 2x and the composite (subsampling at `q = 0.25` with
logit adjustment) at its two levels. The calibrated attacker sees one of four views:

| View | Checkpoints |
|---|---|
| final | round 50 only |
| every10 | rounds 0, 10, ..., 50 |
| every5_11 | the standard 11 (rounds 0, 5, ..., 50) |
| all51 | all 51 rounds |

The composite is scored under T-A (schedule secret) in every view, and under T-B (P3's known-schedule attacker) in the
all51 view. Matched statistic and pair jackknife at 97.5% as in v4. Targets 0.740 and 0.660. The composite's range
does not reach 0.660 (its accuracies are 0.776 and 0.724), so its rows at 0.660 are not testable.

## Results

**Each mechanism's view minus its own all51 view, at matched accuracy** (negative = the restricted view leaks less):

| Mechanism | Target | final | every10 | every5_11 |
|---|---|---|---|---|
| global DP | 0.740 | -0.095 [-0.138, -0.053] | -0.039 [-0.075, -0.002] | -0.022 [-0.065, +0.022] |
| global DP | 0.660 | -0.085 [-0.126, -0.044] | -0.048 [-0.074, -0.022] | -0.028 [-0.066, +0.010] |
| metric privacy | 0.740 | -0.105 [-0.142, -0.067] | -0.061 [-0.090, -0.032] | -0.028 [-0.053, -0.002] |
| metric privacy | 0.660 | -0.096 [-0.138, -0.054] | -0.066 [-0.087, -0.045] | -0.034 [-0.055, -0.012] |
| composite (T-A) | 0.740 | -0.022 [-0.065, +0.020] | +0.004 [-0.019, +0.027] | +0.010 [-0.014, +0.034] |

At 0.740, the matched AUCs fall from 0.721 (all51) to 0.626 (final) for global DP and from 0.730 to 0.625 for metric
privacy, with `d'` ratios 0.54 and 0.52. The composite is at 0.569 under all51 and 0.547 final-only.

**Metric privacy minus global DP in each view** (A-3 per view):

| View | 0.740 | 0.660 |
|---|---|---|
| final | -0.001 [-0.020, +0.019] | +0.005 [-0.036, +0.045] |
| every10 | -0.014 [-0.031, +0.003] | -0.003 [-0.033, +0.027] |
| every5_11 | +0.002 [-0.018, +0.022] | +0.010 [-0.023, +0.043] |
| all51 | +0.008 [-0.010, +0.027] | +0.015 [+0.000, +0.030] |

**Composite against metric privacy at 0.740:**
- T-A: -0.078 [-0.129, -0.027] (final), -0.095 (every10), -0.122 (every5_11), -0.160 [-0.213, -0.107] (all51).
- T-B (all51): +0.069 [+0.019, +0.118]. This equals v4 Z2's figure with metric privacy also scored at 51 rounds.

**Low FPR** (`tables/levels_by_view.csv`): TPR at 1% FPR is 0.016-0.049 in every view and mechanism under T-A, against
0.096-0.135 for the composite under T-B. As in v4, this rests on about 5 false positives per configuration.

## Reading

- **Rule: no proposal.** The final-only view cuts AUC by at least 0.05 at matched accuracy for global DP (-0.095,
  -0.085) and metric privacy (-0.105, -0.096), but not for the composite (-0.022 at its one testable target). The
  ROADMAP's condition ("for every mechanism") fails, so no hidden-model track is proposed.
- **What hiding would buy where training is full-participation:** about 0.09-0.10 AUC for both DP mechanisms, more
  than any defense screened in v2-v5 gives against global DP at matched accuracy. Most of the every-round signal sits
  between round 0 and the end: every10 keeps about half of it, every5_11 about two thirds.
- **A-3 holds in every view.** Metric privacy minus global DP stays within ±0.02 at 0.740 under every release policy.
- **The composite gains little from hiding,** because under T-A its leakage is already near the final-model level. Under
  T-B, hiding the schedule matters far more than hiding the models.
- **No deployment claim** (ROADMAP): in ordinary federated learning clients need each round's model to train. Hiding
  intermediate models needs trusted execution or a comparable mechanism.

## Caveats

- One EuroSAT design (`R = 32`) and the committed runs only; absolute AUC is conditional on the design.
- The final-only view uses one checkpoint, so the calibrated attacker fits a one-dimensional Gaussian per candidate.
- No vanilla run has 51 checkpoints. The attacker is validated by reproducing P3's 0.706 and Q1's +0.008.
- No rare-class rows: there is no LSMA here and the CNN designs are not class-stratified.
