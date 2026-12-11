# CIA roadmap v6, item 15: A-7 with a secret participant count (fixed noise denominator)

Roadmap v6 Section 5 item 15 (Section 10 decision 4). Agent L, CUDA laptop, branch `feature/cia-v6-a7-fixed-denominator`. Design and reading rule, fixed before any run, and Amendment 1:
`results/cia_v6/a7_fixed_denominator/STATE.md`. Numbers: `analysis.json` and `tables/a7_fixed_denominator.csv`, from `analyze_fd.py`.

**This version (2026-12-11) replaces the one of 2026-12-10, whose numbers must not be used** (Section 5).

## 1. Question

In P1's 3-client setting the noise std is `z C / (n_t d_t)` with `n_t` = 3 (IN) or 2 (OUT), so the participant count is readable from the noise level under global DP too. How much of A-7's calibrated AUC
(0.973-1.000) depends on that? The rerun uses a fixed denominator `N = 3` in both worlds: noise `z C / N` for global DP, `z C / (N d_t)` for metric privacy.

## 2. Design as run

P1's setting, 20 IN/OUT pairs, `design_seed = 1`, `z` = 0.01 and 0.024: 160 worlds, all trained on the laptop. P1's analysis reproduced first (M2 vanilla AUC 0.723; P1's `analysis.json` regenerated identically).
The fixed denominator hides the count and, as a side effect, also lowers the OUT worlds' noise (from `z C / 2` to `z C / 3`), so OUT accuracy changes with it.

## 3. Results (calibrated attacker on the noisy shadow, 95% pair jackknife, 20 pairs)

| Configuration | Calibrated AUC, count hidden | P1 (count readable) | Clean-shadow AUC | Noise-level-only attacker | Accuracy IN / OUT | P1 accuracy IN / OUT |
|---|---|---|---|---|---|---|
| Global DP, `z = 0.01` | 0.845 [0.705, 0.985] | 1.000 [1.000, 1.000] | 1.000 | 0.500 | 0.944 / 0.908 | 0.947 / 0.862 |
| Metric privacy, `z = 0.01` | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 | 0.910 [0.804, 1.016] | 0.955 / 0.915 | 0.957 / 0.911 |
| Global DP, `z = 0.024` | 0.780 [0.596, 0.964] | 0.973 [0.927, 1.018] | 0.988 | 0.500 | 0.656 / 0.723 | 0.672 / 0.617 |
| Metric privacy, `z = 0.024` | 0.912 [0.831, 0.994] | 0.985 [0.956, 1.014] | 1.000 | 0.900 [0.811, 0.989] | 0.919 / 0.878 | 0.915 / 0.773 |

TPR at 5% FPR: 0.65, 1.00, 0.05 and 0.70. The paper's own statistic, median over pairs: 0.724, 0.867, 0.663 and 0.739. Vanilla (P1, no noise, so no count channel): 0.637 on the noisy shadow and 1.000 on the clean one.

## 4. Reading (the rule in STATE.md)

- **At the paper's accuracy (`z = 0.024`): no verdict.** Metric privacy's lower bound (0.831) is above 0.65; global DP's (0.596) is not, and its interval excludes 0.5.
- **At `z = 0.01`: "A-7 stands without the count channel"** (lower bounds 0.705 and 1.000).
- **The target stays identifiable under both mechanisms**: every interval lies above 0.5, and the clean-shadow attacker is at 0.988-1.000.
- **Global DP's AUC is lower with the count hidden** (1.000 to 0.845 and 0.973 to 0.780), so part of A-7's figure for global DP depended on the count. With 20 pairs the size of that part is imprecise: at `z = 0.024` the two intervals overlap.
- **Metric privacy keeps a channel of its own**: its noise level, through `d_t`, still separates IN from OUT at 0.900-0.910. Global DP's noise is now constant, so its noise-level attacker is exactly 0.500.
- **No mechanism comparison**: at equal `z` the accuracies differ (0.656 against 0.919 at `z = 0.024`). Item 16 compares the two at matched accuracy.

## 5. Correction: the first version mixed two machines

The 2026-12-10 version reused P1's IN worlds, trained on the compute server, against OUT worlds trained on the laptop. It reported 0.965, 1.000, 0.762 and 0.945 in the table's order, and explained a failed determinism check as GPU randomness. Both were wrong:

- **Training on the laptop is deterministic.** Pair 0's IN world at `z = 0.01`, run twice on the laptop, gives identical losses at rounds 1, 5 and 20 for both mechanisms. The difference from P1's run is therefore the machine and software, not chance.
- **The difference is systematic.** Laptop minus server over the 20 IN worlds with the same seeds, round-1 test loss: +0.0105 (standard error 0.0034), +0.0106 (0.0033) and +0.0096 (0.0036) in three configurations; -0.0033 (0.0084) in the fourth (global DP, `z = 0.024`). Small, but IN and OUT worlds differed by it.
- **Effect on the AUCs:** global DP 0.965 to 0.845 and 0.762 to 0.780; metric privacy 1.000 to 1.000 and 0.945 to 0.912. These changes combine the machine shift with a different training draw per world; 20 pairs cannot separate them. The reading is the same in both versions.

P1 itself is not affected: its IN and OUT worlds were trained on the same server.

## 6. Cost and anomalies

About 8.4 h of GPU wall-clock in all (3.3 h on 2026-12-10, 5.1 h on 2026-12-11) against the 12 GPU-h cap. One run (pair 4's IN world, global DP `z = 0.01`) stalled, was killed after 30 minutes and was retrained; the runner exits without an error in that case, so completeness was
checked by counting finished runs (20 IN and 20 OUT per configuration). Interval ends above 1 are the unclipped pair jackknife's, as in P1.
