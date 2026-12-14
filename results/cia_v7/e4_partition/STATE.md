# CIA v7 E4: the EuroSAT matched-accuracy comparison on a second partition

Pre-registration, written and committed 2026-12-14 before any E4 run. Package E4 of
`research/cia_paper_combined/STRENGTHENING.md` (cap 20 GPU-h; GPU after E1). Rules below do not change after data are
seen; anything added later goes to the Log, marked as such.

## Question

The paper's main EuroSAT result (Table `tab:a3`, "EuroSAT standard"): at matched accuracy, metric privacy minus global
DP is -0.000 [-0.019, +0.018] at accuracy 0.740 (equivalent) and +0.015 [-0.016, +0.045] at 0.660, on one label-Dirichlet
partition (layout seed 42). Does the comparison come out the same on a second partition drawn the same way?

## Design (as A1/M2, `results/cia_v2/frontier/a1/PROTOCOL.md`, except as stated)

- Runner `results/cia_v2/randomized_inclusion/runner.py` with a new `--layout-seed` flag (default 42; the default path
  must stay bit-identical, check 1). Layout seed **43** (fixed now; it sets the partition, the server test split and the
  shadow samples), Dirichlet alpha 0.3, 32 candidates (16 IN per replicate, 16 always in), 50 rounds, equal weights, WP2
  hyperparameters, `design_seed = 2`.
- **Reduced design** (cost, below): `R = 16` replicates (8 complementary pairs) per configuration instead of 32.
- Configurations: global DP at 1x, 2x, 4x, 8x and metric privacy at 1x, 2x, 4x (multiples of 0.001546 noise ratio,
  z = 32 x ratio), 7 configurations, 112 runs.
- Replacement rule (accuracy only, as A1): if a mechanism's mean accuracies do not bracket a target, its outermost level
  on the wrong side gets one extra level outward in 0.25x, 0.5x, 1x, 2x, 4x, 8x, 16x (R = 16), if the projected total
  stays under 19 GPU-h; otherwise that cell is reported "not bracketed".

## Analysis (unchanged code)

`results/cia_v2/frontier/a1/analyze.py` (`matched_difference`, `outcome`) on the new directory: targets 0.740 and 0.660
(the paper's), AUC of the calibrated attacker on all candidates, each curve linear in mean accuracy between its levels,
no extrapolation; difference metric privacy minus global DP with the pair jackknife at 97.5% (8 pairs here) and the
two-way bootstrap alongside. Labels as G-A1: better (interval below 0), equivalent (inside +/-0.03), worse (interval
above 0), "no detectable difference at this power" (inside +/-0.10, contains 0), otherwise inconclusive. Secondary: TPR at
5% FPR at matched accuracy (`results/cia_v4/paper/build_tables.py` `matched_metric`), and each mechanism's mean accuracy per
level. Also descriptive: the same targets re-defined as this partition's own global-DP accuracy at 2x and 4x (the
original protocol's definition), if bracketed.

Reading: the original finding is "reproduced on the second partition" at a target if the new label is equivalent (0.740)
or matches the original label (0.660: original "no detectable difference at this power"); "not reproduced" if the new
interval excludes 0; otherwise "inconclusive at R = 16". 

## Checks

1. Before the main runs, with the new runner and the default layout seed: rerun committed `gdp-r2x` replicate 0
   (`results/cia_v2/frontier/results/`) and compare final accuracy and the attacker's per-checkpoint losses: exact (as
   E1's reproduction check), else within 1e-4 with a note; a larger difference stops E4 with ESCALATION.md.
2. Unit test: `--layout-seed 42` and no flag give the same planned commands; 43 gives a different partition.

## Budget

Cap 20 GPU-h (wall-clock hours of the laptop GPU, one queue at a time, after E1 has finished or stopped), tracked in
`~/cia-laptop/v7/e4_gpu_hours`, check 1 included. Pilot: `gdp-r2x` and `mp-r2x` replicate 0 at layout seed 43, run
concurrently (2 processes); projection = pilot wall time per run pair x 112 / 2 + hours used. Concurrency 2 if the pilot
shows it faster per run than 1 (E1's pilot measures this as well), else 1. If the projection exceeds 19 GPU-h: drop
global DP 8x (96 runs); if still over: R = 12 (6 pairs) with the 6 remaining levels (72 runs). Six failed runs: stop and
escalate. STOP file `~/cia-laptop/v7/STOP_E4`.

## Output

Runs `results/cia_v7/e4_partition/results/`, analysis `results/cia_v7/e4_partition/analysis.json`, report
`reports/cia_v7_e4_partition.md`; the paper adds the second partition's cells to Section 4 (and Table `tab:a3` if they
fit).

## Log

- 2026-12-14: pre-registered.
