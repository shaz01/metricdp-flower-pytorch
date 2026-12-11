Package: item 15, A-7 with a secret participant count (CIA roadmap v6 Section 5 item 15; Section 10 decision 4, 2026-12-10)
status: done 2026-12-11 after Amendment 1 (162 runs, about 8.4 h); report `reports/cia_v6_a7_fixed_denominator.md`; reading at z=0.024: no verdict; at z=0.01: stands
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

## Amendment 1 (2026-12-11): the IN worlds are retrained on the laptop (correction of a confound)

**What was wrong.** The design above reused P1's IN worlds, trained on the compute server (commit 63dbf021e, another GPU and Python build), against OUT worlds trained on the laptop, so machine and software differ systematically between IN
and OUT and the attacker can read them. The determinism check was the warning and was explained away as "ordinary GPU variation" without a test: pair 0's IN world already differs at round 1 (test loss 1.230 laptop against 1.206 server
for global DP, 1.246 against 1.219 for metric privacy, the same direction). The item 15 numbers reported on 2026-12-10 (0.762 and the others) are therefore **provisional**.
**Fix.** All 80 IN worlds (20 per configuration) are retrained on the laptop with the same seeds and flags, same output folder, `--worlds in`; the analysis takes IN and OUT from these runs only. The old reading with P1's IN worlds is kept in the analysis as a
labelled comparison, to measure the machine effect. Pair 0's IN world at `z = 0.01` run twice on the laptop (`fdcheck-*` and the new run) is the same-machine check. The reading rule is unchanged. Cost: about 4.7 h more (3.5 min per IN world), about 8 of the 12 GPU-h cap.
- 2026-12-11 11:43-16:47: Amendment 1's 80 IN worlds trained (one stalled run retrained); the laptop is deterministic (two runs of one world identical), so the first version's mixed-machine numbers were confounded. Reading unchanged: z=0.024 no verdict, z=0.01 stands.
