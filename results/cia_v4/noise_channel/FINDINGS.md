# Q7-0 findings: metric privacy's noise level at 8 active clients

96 runs (`q7-mp-r1x`, `q7-gdp-r1x`, `q7-vanilla`; 8 active clients; replicates 0-31 of design seed 2), complete
2026-12-03 17:46, 0 failures; `analysis.json` from `analyze.py` (queued, ran 17:47). Reproduce-first holds: P3's 8-IN
configuration 0.694 [0.647, 0.742]. Intervals: leave-one-block-out jackknife, 8 blocks, 97.5% (reported, not gated).

## Gate

| Condition | Statistic | Value | Threshold | Holds |
|---|---|---|---|---|
| 1 | Metric privacy, blind noise attacker, top decile | **0.669** [0.461, 0.877] | at least 0.65 | yes |
| 2 | Global DP, loss attacker (51 checkpoints), all candidates | **0.780** [0.760, 0.800] | below 0.95 | yes |

**Reading: "pilot passes"** (PROTOCOL.md Section 3). Q7 needs a new owner decision.

## All attackers

AUC, all candidates and top decile (5 candidates); TPR at 1% / 5% FPR over all candidates.

| Config | Attacker | All [97.5%] | Top decile [97.5%] | TPR 1% / 5% |
|---|---|---|---|---|
| metric privacy | loss, 51 | 0.765 [0.738, 0.791] | 0.779 [0.665, 0.892] | 0.094 / 0.273 |
| metric privacy | loss, 11 | 0.734 [0.703, 0.764] | 0.850 [0.725, 0.975] | 0.035 / 0.195 |
| metric privacy | **blind noise (gated)** | 0.581 [0.517, 0.644] | **0.669 [0.461, 0.877]** | 0.023 / 0.121 |
| metric privacy | oracle noise | 0.582 [0.518, 0.646] | 0.668 [0.466, 0.870] | 0.020 / 0.109 |
| metric privacy | blind noise, 50-round vector | 0.522 [0.510, 0.534] | 0.501 [0.387, 0.616] | 0.008 / 0.059 |
| metric privacy | combined (loss + noise) | 0.767 [0.739, 0.795] | 0.800 [0.649, 0.950] | 0.094 / 0.320 |
| global DP | **loss, 51 (gated)** | **0.780 [0.760, 0.800]** | 0.805 [0.719, 0.891] | 0.090 / 0.250 |
| global DP | loss, 11 | 0.740 [0.715, 0.766] | 0.865 [0.763, 0.968] | 0.051 / 0.195 |
| global DP | blind update size | 0.609 [0.517, 0.701] | 0.589 [0.399, 0.780] | 0.020 / 0.125 |
| global DP | blind update size, 50-round vector | 0.516 [0.500, 0.532] | 0.460 [0.367, 0.553] | 0.012 / 0.047 |
| global DP | combined | 0.793 [0.761, 0.825] | 0.787 [0.680, 0.893] | 0.094 / 0.277 |
| vanilla | loss, 51 | 0.767 [0.740, 0.794] | 0.842 [0.754, 0.930] | 0.102 / 0.176 |
| vanilla | loss, 11 | 0.743 [0.705, 0.781] | 0.851 [0.705, 0.997] | 0.074 / 0.184 |

Accuracy (mean final, lowest client): metric privacy 0.706 / 0.527; global DP 0.736 / 0.565; vanilla 0.753 / 0.591.

Top-decile noise shift (mean `sigma_hat` IN over OUT, minus 1, %): metric privacy +0.71, -4.18, -3.37, +3.24, +0.93;
global DP +0.08, +0.40, +0.41, -0.03, +0.26.

## What the numbers say (reported, not part of the reading)

- **The gate passes on a point estimate 0.019 above its threshold, with an interval that contains chance**
  ([0.461, 0.877]; five candidates, eight blocks).
- **The channel is real at the level of single clients, but not in the direction the memo predicted.** Metric privacy
  moves the noise level by 3.2-4.2% for three of the five largest clients (one up, two down) and by under 1% for the
  other two; global DP's update size moves by at most 0.4%. The memo's mechanism (the largest client raises the maximum distance) predicted a consistent
  increase. A client can also lower the maximum distance by pulling the other clients' models together, or by
  displacing a more distant one.
- **It adds nothing to the loss attacker.** Combined minus loss: +0.002 (all) and +0.021 (top decile) on metric
  privacy; on global DP the update-size feature adds +0.013 and -0.018. At 8 clients the loss channel (0.765-0.780)
  dominates both DP mechanisms.
- **Over all candidates global DP's update size is at least as informative** (0.609 against metric privacy's 0.581):
  only the top decile separates them (0.669 against 0.589), within overlapping intervals.
- **The blind estimate equals the oracle** (0.581 / 0.669 against 0.582 / 0.668): a participant reads the noise level
  exactly from one update, as A2 found.
- **The 50-round vector is at chance** (0.522 / 0.501), as the tests predicted (PROTOCOL.md Section 2).
- **The loss attacker is not saturated at 8 clients** (0.765-0.780), unlike the paper's 3-client setting (A-7,
  0.973-1.000), so a matched-accuracy test has room.

# Q7 findings: matched accuracy at 8 active clients (decision 14)

160 new runs (metric privacy 2x, 4x; global DP 2x, 4x, 8x; 8 active, replicates 0-31) plus Q7-0's 1x runs, complete
2026-12-04 10:00, 0 failures; `interim_analysis.json` and `q7_analysis.json`. Reproduce-first holds: P3 8-IN 0.694
[0.647, 0.742]; Q7-0's gate statistics 0.669 / 0.780.

**Accuracy** (mean final; lowest client): metric privacy 1x 0.706 (0.527), 2x 0.646 (0.450), 4x 0.569 (0.371); global DP
1x 0.736 (0.565), 2x 0.702 (0.506), 4x 0.629 (0.427), 8x 0.515 (0.295). Targets (thirds of the overlap, accuracy only):
**0.614 and 0.660**, both testable.

**Interim check (Section 6.5):** after the 2x levels, target 0.704 (midpoint of the 1x-2x overlap) was **not testable**
(at the top of metric privacy's range, outside some leave-one-block-out curves), so by the rule phase 2 ran. Its point
estimate was -0.006 (metric privacy 0.767, global DP 0.772), below the +0.01 futility threshold.

**Gate (combined attacker, metric privacy minus global DP, block jackknife 97.5%):**

| Target | MP AUC | GDP AUC | Difference | Two-way | `d'` ratio |
|---|---|---|---|---|---|
| 0.614 | 0.738 | 0.727 | +0.012 [-0.029, +0.053] | [-0.032, +0.051] | 1.06 |
| 0.660 | 0.750 | 0.750 | +0.000 [-0.039, +0.039] | [-0.043, +0.039] | 1.00 |

**Reading: "no detectable difference"** (no target reaches +0.03 with its interval above 0; the intervals exceed +-0.03,
so not "equivalent").

**Reported, not gated:**

| View | 0.614 | 0.660 |
|---|---|---|
| Loss only, all | +0.009 [-0.004, +0.023] | +0.007 [-0.008, +0.022] |
| Noise only, all | +0.020 [-0.065, +0.106] | +0.002 [-0.093, +0.097] |
| Combined, top decile | -0.015 [-0.128, +0.099] | -0.002 [-0.129, +0.124] |
| Loss only, top decile | -0.049 [-0.130, +0.031] | -0.035 [-0.093, +0.024] |
| Noise only, top decile | +0.117 [-0.153, +0.387] (MP 0.661, GDP 0.544) | +0.096 [-0.199, +0.391] (MP 0.668, GDP 0.572) |

- **The loss-only view is equivalent within +-0.03 at both targets** (intervals [-0.004, +0.023] and [-0.008, +0.022]):
  A-3's result holds at 8 active clients for the loss attacker, with tighter intervals than at 32.
- **The noise channel is visible only on the largest clients and only on its own** (top decile 0.661-0.668 against
  global DP's update size 0.544-0.572, intervals spanning 0). Added to the loss attacker it changes nothing: on the
  largest clients the combined attacker is -0.015 / -0.002, because metric privacy's loss channel is weaker there
  (-0.049 / -0.035).
- Combined intervals are wider than loss-only (+-0.04 against +-0.015): the noise feature mostly adds variance.
