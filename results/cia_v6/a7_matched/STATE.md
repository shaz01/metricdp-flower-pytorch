Package: item 16, A-7 with a secret count at matched accuracy (CIA roadmap v6 Section 5 item 16; Section 10 decision 5, 2026-12-11)
status: design written 2026-12-11 before any run; no run started
gate (report only, copied verbatim from ROADMAP Section 5 item 16): **Reading, fixed before the runs**, on metric privacy minus global DP in calibrated AUC with its 97.5% interval: "metric privacy leaks more" if the interval lies above 0 and the estimate is at least 0.05; "equivalent" if the interval lies within +-0.05; otherwise "inconclusive". Whatever the result, the audit paper's title, abstract and Findings 1 and 3 must agree with it.
cap: 12 GPU-h (stop and escalate above 15 GPU-h); order: first (before the revised FEMNIST)
machine: laptop (one GPU); branch `feature/cia-v6-a7-matched` from `feature/cia-v6-a7-fixed-denominator` (item 15's code and runs); never merged by the agent

## Question

Item 15 hid the participant count but did not match accuracy: at `z = 0.024` metric privacy is at 0.945 and global DP at 0.762, with metric privacy at accuracy 0.915 and global DP at 0.672. Compare the two mechanisms at matched accuracy in the same setting.

## Design (fixed before any run)

- **Setting:** item 15's: Alzheimer MRI, 3 clients, target client 3, 20 rounds, fixed noise denominator `N = 3` in both worlds, `design_seed = 1`,
  per-(pair, world) seeds from `SeedSequence([1, pair, world])` (a pair's seeds are the same across mechanisms), calibrated attacker on the noisy shadow, calibrated AUC.
- **Matched accuracy (the paper's statistic, Table 13):** accuracy = the IN world's client-test accuracy averaged over rounds 16-20. Two targets, both set by global DP:
  - **Primary target (the paper's accuracy): global DP at `z = 0.024`**, IN accuracy 0.672 (P1's measured value; item 15's IN worlds are P1's).
  - **Secondary target: global DP at `z = 0.01`**, IN accuracy 0.947. Metric privacy at `z = 0.01` has IN accuracy 0.957, within the 0.03 matching tolerance, so the secondary comparison uses
    item 15's existing runs (20 pairs) and needs no new run; it is reported with the same rule.
- **Metric privacy's matched level (primary):** an accuracy-only pilot, IN worlds only, metric privacy with fixed denominator, `design_seed = 3`, pairs 0 and 1, `z` in {0.035, 0.045, 0.06}: 6 runs, output `results/cia_v6/a7_matched/pilot/`.
  `z_mp` = log-linear interpolation between the two grid points bracketing 0.672, rounded to two significant digits; if 0.672 is not bracketed the grid is extended by one point (0.09 or 0.025) at most twice, and if still not bracketed the primary comparison is dropped and the report says so. The pilot is never analysed for leakage. `z_mp` is recorded in the Log before any matched run.
  The matched run counts as matched if its IN accuracy (all pairs) is within 0.03 of global DP's 0.672; otherwise the report states the gap and does not claim a match.
- **Pairs (power estimate):** item 15's calibrated AUC at `z = 0.024` had 95% half-widths 0.159 (global DP, 0.762 [0.603, 0.922]) and 0.065 (metric privacy, 0.945 [0.880, 1.010]) with 20 pairs. If the two were
  independent, the half-width of their difference would be about 0.17 at 20 pairs, scaling as `1 / sqrt(pairs)` (97.5% is about 1.14 times wider than 95%): about 0.12 at 40 pairs and 0.10 at 60. To reach +-0.05 would need roughly 230+ pairs (above 800 new worlds, about 40 GPU-h), above the cap.
  So **"equivalent" cannot be expected at the primary target unless the AUCs are close to saturation; "leaks more" needs an estimate of at least 0.05 with an interval above 0 and is feasible; otherwise "inconclusive" is the expected outcome.** I use **60 pairs** (pairs 0-59) as the most the cap allows with margin:
  new worlds = 120 (metric privacy at `z_mp`, pairs 0-59) + 80 (global DP at `z = 0.024`, pairs 20-59, both worlds, since item 15's cover pairs 0-19) + 6 pilot = 206 worlds; at about 3 min a world (item 15 measured 2.4 min for OUT worlds, IN worlds are slower) about 10 GPU-h
  against the cap of 12. If the first 20 matched worlds project above 12 GPU-h, the pair count is cut and recorded (in a stated multiple of 10, from the end).
- **Reuse (declared):** global DP's pairs 0-19 are item 15's `fd-gdp-z0.024` OUT worlds and P1's `gdp-z0.024` IN worlds (same law, same seeds). Pairs 20-59 are new in both worlds.
- **Statistic:** calibrated AUC on the noisy shadow with the pair jackknife; metric privacy minus global DP with `pair_jackknife_difference` at 97.5% (pairs are the units; both mechanisms share each pair's seeds). Reported beside it: each mechanism's AUC, accuracy IN and OUT,
  the clean-shadow AUC, TPR at 5% FPR, the noise-level-only attacker (metric privacy's distance channel), and the paper's statistic. The reading is applied to the primary target; the secondary target is reported under the same rule with 20 pairs.
- **Reproduction first:** P1's analysis and item 15's reproduce (M2 vanilla AUC 0.723); the new analysis refuses to run unless it does, and reproduces item 15's four AUCs from the committed runs before reporting anything new.
- **Disclosure:** audit paper title, abstract and Findings 1 and 3, the Section 5 text and the attack paper's 3-client paragraph are changed to agree with the reading, whatever it is.
- **Stop rule:** a run failing 6 times, or a projection above 15 GPU-h, stops and escalates.

## Log
