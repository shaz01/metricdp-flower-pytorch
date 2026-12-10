Package: item 15, A-7 with a secret participant count (CIA roadmap v6 Section 5 item 15; Section 10 decision 4, 2026-12-10)
status: runs and analysis done 2026-12-10 (82 runs, about 3.3 h); report `reports/cia_v6_a7_fixed_denominator.md`; reading at z=0.024: no verdict; at z=0.01: stands
gate (report only, copied verbatim from ROADMAP Section 5 item 15): **Reading, fixed before the runs.** "A-7 stands without the count channel" if, for both mechanisms at the paper's accuracy, the calibrated AUC's 95% interval lies above 0.65; "A-7 is the count channel" if the interval includes 0.5; otherwise report the numbers without a verdict. Accuracy may move under the fixed denominator: report it, and do not claim a match that is not there.
cap: 12 GPU-h (stop and escalate above 15 GPU-h); order: after item 9 (R=64), before item 10 (FEMNIST)
machine: laptop (one GPU); branch `feature/cia-v6-a7-fixed-denominator` from master 29fc0e5aa (never merged by the agent)

## Question

In P1 the noise std is `z C / (n_t d_t)` with `n_t` = 3 in IN worlds and 2 in OUT worlds, so the participant count is
readable from the noise level under global DP as well as metric privacy (a noise-level-only attacker scores 1.000 for
both, `research/cia_roadmap_v6/cross_silo/DESIGN.md` Section 3). Is A-7's calibrated AUC (0.973-1.000) the count channel?

## Design (fixed before any run)

- **Setting:** P1's, unchanged (Alzheimer MRI, 3 clients by Table 9, target client 3, FedAvg weighted by examples, 20
  rounds, 5 local epochs, clipping 5, shadow 10% with 20% pixel noise, 20 pairs, `design_seed = 1`, one `client_seed`
  and `noise_seed` per (pair, world) from `SeedSequence([1, pair, world])`, as in P1).
- **Change:** a fixed denominator `N = 3` in the noise std, the same in both worlds (`--noise-denominator 3`, opt-in;
  `z C / N` for global DP, `z C / (N d_t)` for metric privacy). The aggregate (weights, clipping) is unchanged. OUT worlds
  still have 2 clients and the reply check still requires both.
- **Levels:** `z = 0.01` (the paper's) and `z = 0.024` (P1's `z_acc`, where P1's global DP matched the paper's accuracy
  0.637). A new accuracy pilot is not run: the IN world's noise law is unchanged by `N = 3`, so IN accuracy is
  unchanged; OUT accuracy is reported as measured.
- **Reuse (declared):** vanilla has no noise, so P1's vanilla runs stand. In an IN world `n_t = 3 = N`, so the noise
  and the whole run are the same law as P1's: P1's committed IN worlds are reused and only the 20 OUT worlds per
  configuration are trained (4 configurations: 80 runs). A determinism check reruns pair 0's IN world for `gdp-z0.01`
  and `mp-z0.01` with the new flag (2 runs) and compares the shadow losses with the committed ones; the result is
  reported whatever it shows.
- **Attackers and statistics:** as P1 (`results/cia_v3/paper_setting/analyze.py`): the calibrated attacker on the
  noisy shadow with the 95% pair jackknife, the same on the clean shadow, the paper's statistic per pair (median, 5th and
  95th percentile), TPR at 5% FPR, accuracy (last-5-round client-test mean, IN and OUT), and a noise-level-only attacker
  (score = the logged noise std; AUC with the pair jackknife; a round-level mean over rounds per world).
- **How the reading is applied (my interpretation, fixed now):** "at the paper's accuracy" = the `z = 0.024`
  configurations; "both mechanisms" = global DP and metric privacy. Stands: both calibrated lower bounds above 0.65.
  Count channel: both intervals include 0.5. Anything else (one of each, an interval straddling 0.65 but excluding
  0.5): numbers without a verdict, per mechanism. The `z = 0.01` configurations are reported alongside under the same rule.
- **Disclosure:** audit paper Section 5 and the attack paper state the count channel, that it applies to global DP, and
  the finding, whatever it is; A-3 leads the audit paper.
- **Cost:** P1's 0.064 run-hours per world on the compute server gives about 5.3 run-hours for 82 runs; the laptop's
  speed is measured on the first runs. Stop rule: projected total above 15 GPU-h.

## Reproduction first

`python -m results.cia_v3.paper_setting.analyze --main vanilla gdp-z0.01 mp-z0.01 --extension gdp-z0.024 mp-z0.024`
on the committed P1 runs gives M2's vanilla AUC 0.7235 (checked to 3 decimals, 0.723) and an `analysis.json` identical to
the committed one (2026-12-10).

## Log

- 2026-12-10 16:00-19:19: 2 determinism-check IN runs (not bitwise equal to P1's; differences in the report) and 80 OUT worlds; no failures. Analysis: `analyze_fd.py` -> `analysis.json`.
