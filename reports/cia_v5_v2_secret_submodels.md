# CIA v5 V2: secret submodel assignment on the frozen head (closing report)

Agent L, CUDA laptop, 2026-12-04. Branch `feature/cia-v5-secret-submodels`. Protocol: `results/cia_v5/secret_submodels/STATE.md`.
Numbers: `results/cia_v5/secret_submodels/analysis.json`, runs in `results/runs/` (256), tuning in `tuning.json`.

## Protocol in brief

P5's frozen-head design (48 clients, 32 candidates, `R = 32` complementary pairs, P5's seeds and B4's hyperparameters).
Each round every client updates one of `d` blocks of a public random partition of the head (`d` = 2, 4), assigned
uniformly and secretly; the server clips the masked update and adds global DP noise at P5's `z` for mu 1, 2, 4, plus a
no-noise point. The server step multiplier (1 or `d`) was chosen per level on the tuning layout by accuracy alone,
before any screen run (`tuning.json`: 1 at every noisy level, `d` without noise). References are P5's committed global
DP and metric privacy runs.

Reproduction: P5 global DP mu 2 AUC 0.639 (published 0.639). Vanilla attacker check: 0.921 (>= 0.65, passed).

## Levels

| Config | Accuracy | Lowest client | AUC standard | AUC decoding (T-A) | AUC known (T-B) |
|---|---|---|---|---|---|
| d=2, mu 1 | 0.619 | 0.351 | 0.530 | 0.503 | 0.578 |
| d=2, mu 2 | 0.794 | 0.573 | 0.607 | 0.513 | 0.649 |
| d=2, mu 4 | 0.879 | 0.705 | 0.681 | 0.565 | 0.747 |
| d=2, no noise | 0.928 | 0.800 | 0.912 | 0.734 | 0.910 |
| d=4, mu 1 | 0.495 | 0.228 | 0.500 | 0.516 | 0.593 |
| d=4, mu 2 | 0.704 | 0.438 | 0.538 | 0.506 | 0.674 |
| d=4, mu 4 | 0.837 | 0.620 | 0.618 | 0.541 | 0.782 |
| d=4, no noise | 0.927 | 0.799 | 0.890 | 0.675 | 0.959 |

## Gate G-V2 (T-A, strongest attacker, matched accuracy, pair jackknife 97.5%)

| Target | d | Strongest | V2 AUC | V2 - global DP | V2 - metric privacy |
|---|---|---|---|---|---|
| 0.843 | 2 | standard | 0.649 | +0.009 [-0.010, +0.027] | +0.001 [-0.012, +0.014] |
| 0.714 | 2 | standard | 0.572 | -0.006 [-0.017, +0.005] | -0.001 [-0.010, +0.009] |
| 0.843 | 4 | standard | 0.637 | -0.004 [-0.034, +0.026] | -0.012 [-0.037, +0.013] |
| 0.714 | 4 | standard | 0.544 | -0.033 [-0.054, -0.013] | -0.028 [-0.047, -0.009] |

**G-V2 fails** (testable everywhere, no comparison reaches -0.05). Rare-class targets: none in this panel.

T-B (reported): V2 with the known assignment minus global DP: d=2 +0.065 [+0.030, +0.100] at 0.843 and +0.039
[-0.015, +0.092] at 0.714; d=4 +0.153 [+0.105, +0.201] and +0.105 [+0.043, +0.166].

## Reading

- The decoding attacker does not recover the assignment well enough to beat the standard attacker; secrecy holds in
  that narrow sense. But secrecy buys little: block masking costs accuracy at a given `z` about as much as it removes
  signal, so at matched accuracy V2 sits on global DP's curve (d = 2) or at most 0.03 below it (d = 4, low accuracy).
- If the assignment leaks, V2 is clearly worse than global DP: each record's influence is concentrated in a known
  block with noise spread over all.
- V2 closes. The GPU stage was never authorized and does not open.
