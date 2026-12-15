# CIA v7, E1: the 3-client setting with the count hidden, matched comparison extended to 84 pairs

Package E1 of the combined paper's strengthening plan (`research/cia_paper_combined/STRENGTHENING.md`, tier 2). Agent P, CUDA laptop, branch `feature/cia-v7-e1-three-client`.
The design, the reading rule (copied unchanged from v6 item 16), the reproducibility check, the pilot and the cost projection were all committed before any run. They are in `results/cia_v7/e1_three_client/STATE.md`.
Numbers: `results/cia_v7/e1_three_client/analysis.json` (from `analyze_e1.py`) and `results/cia_v7/e1_three_client/collapsed.json` (from `count_collapsed.py`).

## 1. Question

v6 item 16 (`reports/cia_v6_a7_matched.md`) compared metric privacy with global DP at matched accuracy in the original 3-client setting, with the participant count hidden. With 44 pairs the difference was +0.031 [-0.057, +0.120] at accuracy 0.690, which reads as **inconclusive**. E1 adds pairs to narrow that interval. Nothing else changes.

**Reading rule (item 16's, unchanged).** It applies to metric privacy minus global DP in calibrated AUC, with its 97.5% interval:
- "metric privacy leaks more" if the interval lies above 0 and the estimate is at least 0.05;
- "equivalent" if the interval lies within +-0.05;
- otherwise "inconclusive".

## 2. Design as run

- **Setting, levels and statistic:** item 16's, unchanged.
  - Alzheimer MRI, 3 clients, target client 3, 20 rounds, noise denominator `N = 3` in both worlds.
  - Seeds `SeedSequence([1, pair, world])`.
  - Global DP at `z` = 0.01 and 0.024; metric privacy at `z` = 0.024 and 0.050.
  - The matched-accuracy statistic, with a pair jackknife at 97.5%.
- **Pairs:** item 16's committed pairs 0-43 were reused unchanged. New pairs 44-83 were run in five blocks of 8, with all four levels and both worlds: 320 new worlds, trained on the laptop from `master`'s code path.
- **Pair count:** the largest 44 + 8k whose projected cost stayed within 14.0 GPU-h. This rule was fixed before the pilot. The projection was 13.93 GPU-h for 84 pairs and 16.70 for 92 (STATE.md Log). The pre-registered target of 140 pairs did not fit the 15 GPU-h cap, so this is the reduced design the plan specifies ("stop at the largest pair count within cap").
- **Reproducibility check (before the pilot): PASS.** One committed world (pair 43, global DP `z = 0.024`, OUT) was retrained into a scratch folder. Every logged series matched the committed run exactly (max abs difference 0).
- **Reproduction of item 16 by the new script (before anything new was read): PASS.** On pairs 0-43, `analyze_e1.py` reproduces item 16's `analysis.json` (primary, pooled-accuracy and all four per-level results) to within 1e-9. It also reproduces M2's vanilla AUC of 0.723.

## 3. Results (84 pairs)

**Per level.** Calibrated AUC with its 97.5% pair jackknife. Accuracy is the IN world's client-test accuracy over rounds 16-20, with the OUT world's beside it.

| Level | Pairs | Accuracy IN / OUT | Calibrated AUC | Clean-shadow AUC | Noise-level-only attacker | TPR at 5% FPR |
|---|---|---|---|---|---|---|
| Global DP, `z = 0.01` | 84 | 0.944 / 0.908 | 0.984 [0.968, 1.001] | 1.000 | 0.500 | 0.93 |
| Global DP, `z = 0.024` | 84 | 0.660 / 0.727 | 0.908 [0.858, 0.957] | 0.995 | 0.500 | 0.49 |
| Metric privacy, `z = 0.024` | 84 | 0.913 / 0.881 | 0.966 [0.936, 0.996] | 1.000 | 0.789 [0.712, 0.866] | 0.89 |
| Metric privacy, `z = 0.050` | 84 | 0.511 / 0.550 | 0.899 [0.846, 0.951] | 0.880 | 0.823 [0.753, 0.893] | 0.55 |

**Matched accuracy** (metric privacy minus global DP, 97.5%):

| Comparison | Target accuracy | Pairs | Metric privacy AUC | Global DP AUC | Difference | Reading |
|---|---|---|---|---|---|---|
| **Primary** | 0.690 | 84 | 0.928 | 0.916 | **+0.013 [-0.040, +0.066]** | **inconclusive** |
| Sensitivity: IN and OUT accuracy pooled | 0.724 | 84 | 0.934 | 0.918 | +0.016 [-0.035, +0.067] | inconclusive |
| Item 16, primary (for comparison) | 0.690 | 44 | 0.907 | 0.875 | +0.031 [-0.057, +0.120] | inconclusive |

TPR at 5% FPR at the primary target: 0.70 for metric privacy and 0.53 for global DP (0.73 and 0.54 at the pooled target).

The primary target is the same as item 16's to three decimals: 0.690 from the IN accuracy of global DP at 0.024 (0.660), plus 0.03.

## 4. Reading

- **Inconclusive, by the pre-registered rule.**
  - The estimate is +0.013, below 0.05, and its interval includes 0, so "leaks more" is not shown.
  - The lower end (-0.040) lies inside -0.05, but the upper end (+0.066) lies above +0.05, so "equivalent" is not shown either.
  - The pooled-accuracy check reads the same way.
- **What moved.**
  - The interval narrowed from a half-width of about 0.089 to about 0.053. That is narrower than the 1/sqrt(pairs) projection in STATE.md (about 0.063 at 88 pairs).
  - The estimate moved toward 0 (+0.031 to +0.013).
  - Both mechanisms' AUCs at the primary target rose (metric privacy 0.907 to 0.928, global DP 0.875 to 0.916), so the added pairs separate better than pairs 0-43 did. Item 16 saw the same pattern going from 20 to 44 pairs.
- **Leaking more by 0.05 or more is now unlikely in this setting.** The upper end of the interval is +0.066, so a gap of 0.05 is near the edge of what the data still allow.
  - This is a reading of the interval, not a separate test. The pre-registered verdict stays "inconclusive".
- **Both mechanisms still identify the target at matched accuracy** (AUC 0.92-0.93).
  - Metric privacy keeps its own noise-level channel with the count hidden (0.79-0.82). Global DP has no such channel (0.500).
  - That channel did not produce a measurable loss-attacker gain at matched accuracy.
- **For the original claim this changes nothing qualitative.** In its own setting, metric privacy does not protect the client better than global DP at the same accuracy. Whether it leaks equally or slightly more is still not decided.
- **Rough projection (not a result).** Suppose the estimate stays at +0.013 and the half-width scales as 1/sqrt(pairs). Then "equivalent" would need about 170 pairs, about 86 more than now. At the measured 0.346 GPU-h per pair that is about 30 GPU-h. This is an open decision for the owner, not part of E1.

## 5. Anomalies

- **Collapsed rounds at metric privacy `z = 0.050`** (`collapsed.json`). These are rounds in which every update had zero norm, so the strategy skipped aggregation.
  - New pairs 44-83: 18 of 40 OUT worlds and 2 of 40 IN worlds had at least one such round.
  - All 84 pairs: 32 of 84 OUT worlds and 4 of 84 IN worlds. Item 16 had 14 of 44 and 2 of 44.
  - No other level had any.
  - As in item 16 (Amendment 2, written before any leakage number was read), a collapsed round's noise std counts as 0 for the noise-level attacker. The clean-shadow AUC at that level (0.880) is again lower than at the other levels.
  - The primary target (0.690) is interpolated between metric privacy's two levels (IN accuracy 0.913 and 0.511). The level at `z = 0.050` therefore enters the primary comparison with a weight of about 0.55 (0.966 x 0.45 + 0.899 x 0.55 = 0.928), so the asymmetric collapse may affect it.
- **No failed or stalled runs.** The queue log records no failure, retry or stall; all 320 new worlds completed, and no gap pass was needed.
- **E3 ran on the CPU (8 workers) during block 1** (2026-12-14 15:07-16:03).
  - Block 1 held 6 new pairs, because pairs 44-45 were the pilot. It took 2.13 h, about 0.36 h per pair.
  - The four later blocks held 8 pairs each and took 2.71-2.76 h, about 0.34 h per pair.
  - So the CPU job slowed the GPU queue by a few percent at most.

## 6. Cost

**13.89 GPU-h in total, under the 15 GPU-h cap.**
- The reproducibility check and the two pilot pairs took 0.80 h (2026-12-14 14:18-15:06).
- Five blocks took 13.09 h (2026-12-14 15:07 to 2026-12-15 04:12).
- GPU-hours are the wall-clock hours during which the E1 queue held the GPU, with two worlds at a time. The source is the queue log, `~/cia-laptop/v7/logs/e1_queue.log`, which is outside the repo; the hours are copied into STATE.md.
