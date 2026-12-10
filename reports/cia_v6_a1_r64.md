# CIA roadmap v6, A1 item 9: the "configured protection removed" rule at R = 64 on EuroSAT

Roadmap v6 version 1.1, Section 5 item 9 (Section 10 decision 2). Agent L, CUDA laptop, branch `feature/cia-v6-attack-r64`.
Design, rule and stop rule: `results/cia_v6/attack_r64/STATE.md` (written 2026-12-08 before any run). Numbers: `results/cia_v6/attack_r64/r64_analysis.json`, from
`results/cia_v6/attack_r64/analyze_r64.py`.

## 1. Question and design

X1 at `R = 32` left the pre-registered rule unresolved: attacked minus vanilla was -0.005 [-0.026, +0.016] at 2x and -0.005 [-0.031, +0.022] at 4x. The rule
("configured protection removed") is met if the 97.5% pair-jackknife interval of (attacked - vanilla) lies above -0.02; it is reported, not a gate. P3/Q1's design
(`design_seed = 2`) is prefix-stable, so replicates 0-31 are the committed runs and replicates 32-63 are 192 new runs (six configurations, 32 each; one inflating
participant at `lambda` = 10). Private randomness is independent per replicate. The reproduction check passed first: the merged loader gives X1's `R = 32` readings.

## 2. Results (`R = 64`, 11-checkpoint calibrated attacker, 97.5% pair jackknife)

| Configuration | Accuracy | Calibrated AUC [97.5%] | Attacked minus vanilla at `R = 64` | The same at `R = 32` | Rule met | 51-round AUC | TPR at 1% / 5% FPR | Noise ratio |
|---|---|---|---|---|---|---|---|---|
| Attacked metric privacy 2x | 0.797 | 0.701 [0.666, 0.736] | -0.009 [-0.022, +0.005] | -0.005 [-0.026, +0.016] | no | 0.733 | 0.029 / 0.145 | 0.152 |
| Attacked metric privacy 4x | 0.783 | 0.696 [0.659, 0.734] | -0.013 [-0.030, +0.004] | -0.005 [-0.031, +0.022] | no | 0.727 | 0.030 / 0.161 | 0.176 |
| Attacked, repair (a), 4x | 0.679 | 0.663 [0.626, 0.700] | -0.047 [-0.067, -0.027] | -0.052 [-0.086, -0.018] | no | 0.694 | 0.029 / 0.143 | 0.581 |

Vanilla at `R = 64`: 0.709 (0.723 at `R = 32`). Unattacked metric privacy twins (11-checkpoint AUC): 0.671 (2x) and 0.657 (4x), so the attacked point estimates sit
0.030 and 0.039 above them (point estimates only; no interval was computed for that comparison).

## 3. Reading

- **The rule is still not met at `R = 64`.** At 2x the interval's lower end is -0.022, 0.002 below the -0.02 line; at 4x it is -0.030. The intervals narrowed (width 0.027 against
  0.042 at 2x; 0.034 against 0.053 at 4x) but the point estimates moved slightly below vanilla (-0.009, -0.013 from -0.005), so doubling the replicates did not resolve it.
- **What can be said:** the attack takes the noise down to 0.15-0.18 of the unattacked level, and the attacked AUC stays within about 0.03 of vanilla at 2x and 4x (upper ends
  +0.005 and +0.004, so no excess over vanilla); the data do not show the protection removed by the pre-registered rule, and do not show it intact either: the attacked AUC
  is not distinguishable from vanilla by more than the interval width. The paper's wording stays "the attack does not raise the AUC above vanilla; the pre-registered rule is
  not met at `R = 64`".
- **Repair (a)** lowers the attacked AUC below vanilla (-0.047 [-0.067, -0.027]) at accuracy 0.679, the cost of measuring the distance on clipped models.
- The 51-round attacker reads 0.733 and 0.727 for the two attacked configurations, above the 11-checkpoint readings, as in X1.

## 4. Cost and anomalies

Wall-clock 2026-12-08 23:05 to 2026-12-10 16:00 (about 41 h, two shards sharing the GPU) against the 45 GPU-h cap and the 56 GPU-h stop. No run failed. The run folders
are committed without the 11 MB `*.evaluation.json` and the prediction archives (`.gitignore`); the analysis reads only the manifests, measurements and run JSONs.
