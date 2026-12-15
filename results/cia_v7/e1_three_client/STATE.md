Package: E1 (v7 paper strengthening, `research/cia_paper_combined/STRENGTHENING.md` tier 2): the 3-client setting with
the count hidden, matched comparison extended from 44 pairs toward about 140 pairs, same levels, same rule.
status: complete 2026-12-15 (pre-registered 2026-12-14); 84 pairs, inconclusive
cap: 15 GPU-h on the CUDA laptop (reduced design if over cap: stop at the largest pair count within the cap)
machine: CUDA laptop (one GPU), every new world; v6 item 16's worlds (pairs 0-43) were also all trained on the laptop
branch: `feature/cia-v7-e1-three-client` from `master`; never merged by the agent

## Question

v6 item 16 (`reports/cia_v6_a7_matched.md`, `results/cia_v6/a7_matched/`) compared metric privacy with global DP at
matched accuracy in the original 3-client setting with the participant count hidden, on 44 pairs: +0.031
[-0.057, +0.120] at accuracy 0.690, "inconclusive". E1 adds pairs to narrow the interval. Nothing else changes.

## Design (fixed before any run; copied from item 16 Amendments 1 and 2 except the pair count)

- **Setting:** Alzheimer MRI, 3 clients, target client 3, 20 rounds, fixed noise denominator `N = 3` in both worlds,
  `design_seed = 1`, per-(pair, world) seeds `SeedSequence([1, pair, world])`; calibrated attacker on the noisy shadow,
  calibrated AUC; the same code path (`results.cia_v3.infra.paper_runner`, `--noise-denominator 3
  --max-parallel-clients 3`), now from `master` (item 16's branch is merged).
- **Levels (unchanged):** global DP at `z` = 0.01 and 0.024 (`m-gdp-z0.01`, `m-gdp-z0.024`); metric privacy at `z` =
  0.024 and 0.050 (`m-mp-z0.024`, `m-mp-z0.05`). Metric privacy at 0.01 is not extended (secondary target only).
- **Pairs:** item 16's pairs 0-43 (committed worlds, reused unchanged) plus new pairs 44 onward, all four levels, both
  worlds. Target: pairs 0-139 (96 new pairs, 768 new worlds). New pairs run in blocks of 8 (pairs 44-51, 52-59, ...),
  each block running all four levels before the next starts, so a stop always leaves the four levels with equal pairs.
- **Statistic (unchanged):** item 16's `matched_metric` (from `results/cia_v4/paper/build_tables.py`, as called by
  `results/cia_v6/a7_matched/analyze_matched.py`): each mechanism's calibrated AUC interpolated linearly in accuracy at
  the common target, difference metric privacy minus global DP, pair jackknife over all pairs at 97.5%, accuracy
  included in the jackknife. Accuracy = the IN world's client-test accuracy over rounds 16-20, assigned to both worlds of
  the pair. Collapsed rounds (Amendment 2): a collapsed round's noise std counts as 0 for the noise-level-only attacker.
- **Primary target (unchanged rule):** max(global DP at 0.024, metric privacy at 0.050 IN accuracy) + 0.03, computed
  from accuracies over all pairs used. If a curve or a leave-one-out value does not bracket it, the target is "not
  testable". The secondary target (0.93, needs metric privacy 0.01, 20 pairs) is not rerun; E1 reports only the primary.
- **Reading (unchanged, copied from item 16's gate):** on metric privacy minus global DP in calibrated AUC with its
  97.5% interval: "metric privacy leaks more" if the interval lies above 0 and the estimate is at least 0.05;
  "equivalent" if the interval lies within +-0.05; otherwise "inconclusive".
- **Reported beside it:** the 44-pair value recomputed by the new script (must reproduce +0.031 [-0.057, +0.120] before
  anything new is reported), each mechanism's AUC and accuracy at each level, TPR at 5% FPR, the noise-level-only
  attacker, and the IN-and-OUT-accuracy sensitivity check, all as in item 16.
- **Power (stated before the runs):** item 16's 97.5% half-width at 44 pairs was about 0.089. Scaling as
  1/sqrt(pairs): about 0.050 at 140 pairs and about 0.063 at 88. So "equivalent" needs an estimate near 0 even at 140
  pairs; "leaks more" needs an estimate of at least 0.05 with the lower end above 0; "inconclusive" remains likely.

## Reproducibility check (before the pilot)

Retrain one committed world (pair 43, `m-gdp-z0.024`, OUT, the cheapest) from `master` into a scratch folder (not the
results folder) and compare its per-round losses with the committed run. Identical or within floating-point
nondeterminism (max abs loss difference below 1e-3) passes; otherwise stop and escalate (the new worlds would not share
item 16's law).

## Pilot and cost projection

- Pilot = block 1's first pair: pair 44, all four levels, both worlds (8 worlds), run first with one world at a time;
  then pair 45 (8 worlds) with two worlds at a time on the GPU. The faster mode, measured in wall-clock seconds per pair
  and level, is used for the rest. Pilot worlds are design worlds (pairs 44 and 45); no leakage number is read from them.
- GPU-hours are wall-clock hours during which the E1 queue holds the GPU, whatever the number of concurrent worlds.
- Projection: total = pilot + (remaining worlds x measured cost). The pair count is the largest 44 + 8k (k blocks,
  up to pairs 0-139) whose projected total is at most 14.0 GPU-h (1 h margin under the cap). Recorded in the Log
  before block 1's remaining pairs start.
- Stop rule: the queue finishes no new block once the measured total reaches 15 GPU-h; a block cut short is not
  analysed (its pairs are dropped from all four levels; that is a pre-registered rule, not a choice after data). A run
  failing 3 times is retried by a gap pass; 6 failures stop and escalate.

## Disclosure

The combined paper's Section 5 (Table `tab:a7m`), abstract and conclusion are changed to agree with the E1 reading,
whatever it is; the report is `reports/cia_v7_e1_three_client.md`.

## Log

- 2026-12-14 15:06: reproduction check PASS (max abs difference 0 on every logged series). Pilot (`~/cia-laptop/v7/logs/e1_queue.log`):
  pair 44 one world at a time 14:21:04-14:45:45 = 0.411 h; pair 45 two worlds at a time 14:45:45-15:06:29 = 0.346 h, so
  two at a time is used. Hours used (repro + pilots): 0.7984. Projection for 44 + 8k pairs: 0.7984 + (8k - 2) x 0.346;
  k = 5 gives 13.93 GPU-h (<= 14.0), k = 6 gives 16.70. Decision: 84 pairs (0-83); main runs pairs 46-83, two worlds at
  a time. E3 (CPU, 8 workers) runs at the same time, which may slow E1; the pre-registered stop rule (no new block after
  15 GPU-h; a cut block is not analysed) applies unchanged.
- 2026-12-15 04:12: main finished, rc 0. Five blocks (pairs 44-83), no failures, no stall, no gap pass. Queue total
  13.8887 GPU-h, including the repro and the pilots (0.7984), so it is under the 15 GPU-h cap. The P = 44 check
  reproduces item 16's analysis.json. Primary at P = 84, target 0.690: +0.013 [-0.040, +0.066] -> inconclusive. Pooled
  0.724: +0.016 [-0.035, +0.067] -> inconclusive. Collapsed-round counts are in collapsed.json. Report:
  reports/cia_v7_e1_three_client.md.
