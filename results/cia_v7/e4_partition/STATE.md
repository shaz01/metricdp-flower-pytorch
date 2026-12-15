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

1. *(Amended 2026-12-15 by owner decision, before any layout-43 run; see Log.)* Before the main runs, with the new runner and the default layout seed: rerun committed `gdp-r2x` replicate 0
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
- 2026-12-14, design revised before any E4 run (no layout-43 run exists). Reason: on the committed layout-42 data, the
  analysis restricted to replicates 0-15 gives a 0.740 interval about 0.09 wide (+0.008 [-0.037, +0.054]; 0.660:
  +0.036 [-0.040, +0.112]), against 0.037 at R = 32, so at R = 16 the "equivalent" label (inside +/-0.03) and hence
  "reproduced" would be unreachable; the original design could only return "inconclusive" or "not reproduced". This
  uses only data that were already committed and analysed, not E4 data. Revised design, replacing "Design" and
  "Budget" above where they differ:
  - R = 32 (`design_seed = 2`, the original 16 complementary pairs, so the inclusion design equals A1/M2's).
  - Primary: target 0.740 only (STRENGTHENING.md's stated reduced design for E4). Configurations global DP 1x, 2x,
    4x and metric privacy 1x, 2x (160 runs; global DP 4x guards against global DP 2x landing above 0.740 on the new
    partition).
  - Secondary, only if the pilot projection for 192 runs is <= 19 GPU-h: metric privacy 4x is added (run last), which
    makes 0.660 testable; otherwise 0.660 is "not run".
  - If the projection for 160 runs exceeds 19 GPU-h: global DP 4x is dropped (128 runs; if global DP 2x then lands
    above 0.740 the cell is "not bracketed"); if 128 runs still exceed 19 GPU-h, E4 is not run and is escalated.
    Configurations are run one after another (all 32 replicates of one before the next, in the order global DP 2x,
    metric privacy 1x, metric privacy 2x, global DP 1x, global DP 4x, metric privacy 4x), so a cap stop leaves
    complete configurations only.
  - Replacement rule as above (one extra level outward if a mechanism does not bracket 0.740), only within the cap.
  - Reading at 0.740 unchanged (reproduced = equivalent; not reproduced = interval excludes 0; otherwise inconclusive).
  - Only the "all candidates" subset is analysed: the top-decile slots are fixed from the layout-42 partition's sizes
    and mean something else at layout 43.
  - Code: `--layout-seed` added (runner byte-identical at 42: same run names, arguments and manifests; tests pass),
    `analyze_e4.py` reproduces the committed A1 matched differences exactly on layout 42.
- 2026-12-15 04:26: check 1 FAILED (rerun of committed `gdp-r2x` rep 0 differs by up to 0.48 surrogate loss, final
  accuracy 0.724 committed vs 0.748). The committed run is from another GPU; see ESCALATION.md. E4 stopped by the rule
  above; no pilot, no layout-43 run.
- 2026-12-15 04:45: diagnostic (not an E4 run): `master`'s runner on the laptop GPU reproduces the E4 rerun exactly (max
  abs difference 0 on every logged series), so the failure is cross-machine, not the code change. Escalated to the
  owner (ESCALATION.md: amend check 1 to same-machine and run on the laptop, run on the compute server, or drop E4).
  GPU-hours used: 0.4431.
- 2026-12-15, **AMENDMENT (owner decision), written and committed before any layout-43 run; no E4 leakage or accuracy
  number at layout 43 exists.** The owner chose option 1 of ESCALATION.md.
  - **Check 1, replaced.** The original check compared a laptop rerun with a run trained on the compute server's GPU, with
    a same-machine threshold; runs are not bit-identical across GPUs (v6 Q1), so it could not pass on the laptop. New
    check 1, same machine: at the default layout seed (42), `master`'s unmodified runner and the E4 runner, both on the
    laptop GPU, must give `gdp-r2x` replicate 0 with max abs difference 0 on every logged series. This is the check
    whose result is already known: it was run as the diagnostic above and **passed** (difference 0). It tests only that
    the `--layout-seed` change leaves the default path unchanged, and it uses no E4 data.
  - **What E4 compares.** All layout-43 runs (global DP and metric privacy) are trained on the laptop GPU, so E4's
    matched difference is within one machine. The comparison with the layout-42 result (compute server) crosses machines;
    v6 Q1 found laptop and compute-server runs on the same seeds agree within 0.004 AUC and 0.002 accuracy. The report
    states this.
  - **Budget, replaced.** The owner's cap is the programme's 58 GPU-h. E1 used 13.89, so E4 may use at most
    58 - 13.89 = 44.11 GPU-h in total, including the 0.4431 already used by check 1 and the diagnostic. Every projection
    threshold written above as 19 GPU-h (1 h under the old 20 h cap) is now 43.1 GPU-h. All other budget rules are
    unchanged: pilot first, concurrency by the pilot, six failed runs stop and escalate, STOP file.
  - **Unchanged:** design (R = 32, configurations and their order, targets, replacement rule), analysis code, labels and
    readings, and the report's content. The primary reading stays: reproduced if 0.740 is equivalent, not reproduced if
    its interval excludes 0, otherwise inconclusive. (The paper's headline wording is chosen separately by the owner and
    does not change these labels.)
- 2026-12-15, first pilot attempt stopped: two processes with 8 client workers each ran out of memory on the laptop GPU
  (7.5 GB), in round 1 of both runs. No run completed and no metric was read; the partial folders (manifest and round-0
  model only) were removed. Every E4 run now uses 4 client workers per process, as the laptop's v6 EuroSAT runs did
  (R = 64 attack). This is an execution setting only and is the same for both mechanisms. 0.04 GPU-h charged (0.4831 used).
- 2026-12-15 18:07, pilot done (`gdp-r2x` and `mp-r2x` replicate 0, layout 43, 2 processes x 4 client workers): 1563 s wall
  for the pair (781 s per run; the one-process run of check 1's diagnostic took 797 s, with 8 workers and surrogates). No
  accuracy or leakage was read. 0.9173 GPU-h used so far. Projections: 160 runs 35.65 GPU-h, 192 runs 42.60 GPU-h, both
  under the 43.1 threshold, so by the rule metric privacy 4x is in the plan, run last. Concurrency 2.
- Same time, clarification before the main runs: there is not enough budget for both metric privacy 4x (secondary) and a replacement
  level for the primary target. After the first five configurations the mean accuracies alone are checked against 0.740.
  If a replacement level is needed, the primary target has priority: it takes the remaining budget and 0.660 is "not run".
  Otherwise metric privacy 4x runs. The queue starts nothing new that would pass 44.11 GPU-h.
