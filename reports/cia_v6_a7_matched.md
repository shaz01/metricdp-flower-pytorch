# CIA roadmap v6, item 16: A-7 with a secret participant count at matched accuracy

Roadmap v6 Section 5 item 16 (Section 10 decision 5). Agent L, CUDA laptop, branch `feature/cia-v6-a7-matched`. Design, reading rule (verbatim), Amendment 1 (v5 statistic, all worlds on one machine) and Amendment 2 (collapsed rounds), all written before any leakage number was read:
`results/cia_v6/a7_matched/STATE.md`. Numbers: `results/cia_v6/a7_matched/analysis.json`, from `analyze_matched.py`.

## 1. Question

Item 15 hid the participant count in the original paper's 3-client setting but compared the mechanisms at equal noise, where their accuracies differ (0.656 against 0.919 at `z = 0.024`). Item 16 asks: with the count hidden, does metric privacy leak more than global DP **at matched accuracy**?

**Reading rule (fixed before the runs)**, on metric privacy minus global DP in calibrated AUC with its 97.5% interval: "metric privacy leaks more" if the interval lies above 0 and the estimate is at least 0.05; "equivalent" if the interval lies within +-0.05; otherwise "inconclusive".

## 2. Design as run

- **Setting:** item 15's: Alzheimer MRI, 3 clients, target client 3, 20 rounds, fixed noise denominator `N = 3` in both worlds, `design_seed = 1`, seeds `SeedSequence([1, pair, world])` (shared across mechanisms within a pair), calibrated attacker on the noisy shadow. Every world was trained on the laptop.
- **Levels:** global DP at `z` = 0.01 and 0.024; metric privacy at `z` = 0.024 and 0.050 (0.050 chosen from an accuracy-only pilot, so the target is bracketed), all with 44 pairs (pairs 0-19 of the shared levels are item 15's runs); metric privacy at `z = 0.01` with item 15's 20 pairs, used only for the secondary target.
- **Statistic:** v5's matched-accuracy statistic (`results/cia_v4/paper/build_tables.py: matched_metric`): each mechanism's AUC interpolated linearly in accuracy at a common target, difference jackknifed over pairs at 97.5%. Accuracy is the paper's (Table 13): the IN world's client-test accuracy over rounds 16-20.
- **Targets (from accuracy only):** primary = max(global DP 0.024, metric privacy 0.050 IN accuracy) + 0.03 = **0.690**; secondary = 0.93 (20 pairs); a sensitivity check uses the mean accuracy over IN and OUT worlds (target 0.724).
- **Reproduction first:** M2's vanilla AUC 0.723 (in the analysis), and item 15's four calibrated AUCs from this branch's copy of its runs (0.845, 1.000, 0.780, 0.912).

## 3. Results

**Per level** (calibrated AUC with 97.5% pair jackknife; accuracy is the paper's statistic, IN world, and the OUT world beside it):

| Level | Pairs | Accuracy IN / OUT | Calibrated AUC | Clean-shadow AUC | Noise-level-only attacker | TPR at 5% FPR |
|---|---|---|---|---|---|---|
| Global DP, `z = 0.01` | 44 | 0.944 / 0.907 | 0.972 [0.940, 1.004] | 1.000 | 0.500 | 0.84 |
| Global DP, `z = 0.024` | 44 | 0.660 / 0.728 | 0.864 [0.779, 0.949] | 0.989 | 0.500 | 0.39 |
| Metric privacy, `z = 0.01` | 20 | 0.955 / 0.915 | 1.000 [1.000, 1.000] | 1.000 | 0.910 [0.786, 1.034] | 1.00 |
| Metric privacy, `z = 0.024` | 44 | 0.916 / 0.878 | 0.942 [0.880, 1.003] | 1.000 | 0.841 [0.747, 0.935] | 0.91 |
| Metric privacy, `z = 0.050` | 44 | 0.514 / 0.541 | 0.879 [0.799, 0.960] | 0.890 | 0.851 [0.756, 0.945] | 0.52 |

**Matched accuracy** (metric privacy minus global DP, 97.5%):

| Comparison | Target accuracy | Pairs | Metric privacy AUC | Global DP AUC | Difference | Reading |
|---|---|---|---|---|---|---|
| **Primary** | 0.690 | 44 | 0.907 | 0.875 | **+0.031 [-0.057, +0.120]** | **inconclusive** |
| Sensitivity: IN and OUT accuracy pooled | 0.724 | 44 | 0.912 | 0.878 | +0.035 [-0.051, +0.120] | inconclusive |
| Secondary | 0.93 | 20 | 0.940 | 0.842 | +0.098 [-0.038, +0.235] | inconclusive |

TPR at 5% FPR at the primary target: 0.69 for metric privacy, 0.43 for global DP.

## 4. Reading

- **Inconclusive at the paper's accuracy, by the pre-registered rule.** The estimate is small (+0.031) and its interval includes 0, so "leaks more" is not shown; the interval (half-width 0.09) is wider than +-0.05, so "equivalent" is not shown either. The secondary target and the pooled-accuracy check read the same way.
- **The direction is the same in every comparison** (metric privacy higher by 0.03-0.10), but no comparison excludes 0. The design expected this outcome (STATE.md: "inconclusive" was the likely result with 44 pairs).
- **Both mechanisms still identify the target at matched accuracy** (0.88-0.91 at the primary target), and metric privacy keeps its own distance channel with the count hidden (noise-level attacker 0.84-0.91). That channel did not translate into a measurable gain for the loss attacker here.
- **What this means for the original claim:** in its own setting, metric privacy does not protect the client better than global DP at the same accuracy; whether it leaks equally or somewhat more cannot be decided at this sample size.

## 5. Anomalies

- **Collapsed rounds at `z = 0.050`.** Metric privacy at its highest noise had rounds in which every update had zero norm (total divergence); the strategy skips aggregation and keeps the previous model. This happened in 14 of 44 OUT worlds and 2 of 44 IN worlds, within rounds 16-20, and at no other level.
  Following the owner's v2 A2 amendment, a collapsed round's noise std counts as 0 for the noise-level attacker (Amendment 2, written before any leakage number was read). The clean-shadow attacker is also lower at that level (0.890), probably because some models stopped training (not tested). The primary target (0.690) is interpolated between metric privacy's 0.024 and 0.050 levels, so this level enters the primary comparison with a weight of about 0.56 (0.942 x 0.44 + 0.879 x 0.56 = 0.907).
- **More pairs moved global DP at `z = 0.01`** from 0.845 (item 15, pairs 0-19) to 0.972 (pairs 0-43): the added pairs 20-43 must separate better than pairs 0-19 did. Same code, seeds law and machine, so it is most likely sampling variation at 20 pairs (not tested further).
- **Two runs stalled** (killed after 30 minutes by the runner's guard): item 15's pair 4 IN world and pair 30's IN world of metric privacy at `z = 0.024`; both were retrained, and completeness was checked by counting finished runs (232 of 232).

## 6. Cost

About 12.1 GPU-h: the pilot (0.35 h, 2026-12-11 11:14-11:35) and the matched runs (11.8 h, 2026-12-11 16:47 to 2026-12-12 04:35), including about 1 h lost to the two stalls. This is slightly **above the 12 GPU-h cap** and below the 15 GPU-h stop rule, so no escalation was needed; the overrun is reported here.
