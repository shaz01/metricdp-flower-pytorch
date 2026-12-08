# CIA v6 A1: dispersion inflation, cut-down set (in progress)

Agent L, CUDA laptop, 2026-12-07. Branch `feature/cia-v6-attack`. Design and gate: `results/cia_v6/attack/STATE.md`. Numbers from
`results/cia_v6/attack/analysis_set1.json`. **Sets 2 and 3 are still running; this report holds set 1 only.**

## Set 1: the original paper's 3-client Alzheimer setting (160 runs, lambda = 10)

P1's committed AUCs were reproduced first (vanilla 0.637; global DP and metric privacy at z = 0.01: 1.000; at z = 0.024: 0.973 and 0.985).
Calibrated AUC with 97.5% pair-jackknife interval, n = 20 pairs.

| Config | AUC [97.5% interval] | IN accuracy | TPR at 5% FPR | Noise std / unattacked | Attacked - vanilla [97.5%] |
|---|---|---|---|---|---|
| metric privacy z=0.01, unattacked | 1.000 | 0.957 | | 1 | |
| inflated z=0.01 | 0.968 [0.887, 1.048] | 0.891 | 0.95 | 0.118 | +0.330 [+0.110, +0.550] |
| clipped-distance repair, inflated z=0.01 | 0.995 [0.980, 1.010] | 0.888 | 0.95 | 0.903 | +0.358 [+0.164, +0.551] |
| metric privacy z=0.024, unattacked | 0.985 | 0.915 | | 1 | |
| inflated z=0.024 | 1.000 [1.000, 1.000] | 0.889 | 1.00 | 0.134 | +0.363 [+0.172, +0.553] |
| clipped-distance repair, inflated z=0.024 | 0.943 [0.869, 1.016] | 0.774 | 0.80 | 1.100 | +0.305 [+0.122, +0.488] |

**Reading.** The inflation works mechanically: noise falls to 0.118-0.134 of the unattacked level without the repair, while with
repair (a) it stays at 0.90-1.10 (the repair does what it is for). But the outcome rule ("configured protection removed") is
**vacuous here: unattacked metric privacy already leaks at or near the ceiling (1.000 and 0.985), above vanilla (0.637)**, so set 1 cannot show
that the attack adds leakage. It reports "ceiling: not informative", as fixed in STATE.md. The attacked AUCs are not meaningfully different from the
unattacked ones, and the repaired runs (noise unchanged) also sit at 0.94-0.995, so the 3-client setting is saturated for the loss attacker whatever the noise.
The only informative signals are the noise ratios and the lower accuracy of attacked runs (0.77-0.89 against 0.915-0.957).

## Set 2: stealth inflation on EuroSAT (128 runs, lambda = 2)

P3's design (`design_seed = 2`, `R = 32`, every round logged, standard 11-checkpoint attacker), numbers from `analysis_sets23.json`. Vanilla AUC 0.723; the loader
reproduces P3's metric-privacy 1x AUC 0.706. **Lambda choice (recorded deviation):** the pilot (replicate 0, 2x) gave a largest d_t / honest-median ratio of 2.88 at
lambda 2, 3.36 at 2.5, 3.84 at 3 and 4.34 at 3.5; only lambda 2 stays within decision 6's limit of 3 in every pilot round, and it misses my own 2.8 safety margin, so
the script escalated and I continued with lambda 2 (`ESCALATION.md`). Stealth was **not** met in every run: the share of rounds within 3x is 0.991-0.996 and 26-29 of 32 runs are fully inside (largest ratio 3.13).

| Config | AUC [97.5%] | vs unattacked twin | vs vanilla | Noise / twin | Accuracy (twin) | Runs fully within 3x |
|---|---|---|---|---|---|---|
| always, 2x | 0.702 [0.646, 0.759] | +0.024 [+0.003, +0.045] | -0.021 [-0.058, +0.016] | 0.556 | 0.752 (0.678) | 29 of 32 |
| always, 4x | 0.668 [0.616, 0.719] | -0.018 [-0.047, +0.011] | -0.056 [-0.086, -0.026] | 0.597 | 0.678 (0.606) | 28 of 32 |
| alternate, 2x | 0.705 [0.654, 0.757] | +0.027 [+0.005, +0.049] | -0.018 [-0.056, +0.020] | 0.783 | 0.698 (0.678) | 29 of 32 |
| alternate, 4x | 0.677 [0.629, 0.726] | -0.008 [-0.037, +0.021] | -0.046 [-0.090, -0.002] | 0.802 | 0.611 (0.606) | 26 of 32 |

**Reading.** The "configured protection removed" rule is not met in any of the four configs. Under the stealth limit the attack halves the noise (0.56-0.60 of the
twin; 0.78-0.80 alternating) and mostly buys accuracy (+0.074 at 2x always); the leakage gain over the unattacked twin is small at 2x (+0.024 and +0.027, intervals just above 0) and not
detectable at 4x. Because lambda 2 is the only lambda tested inside the stealth limit, this says nothing about an unconstrained attacker (lambda = 10, X1) and
the intermediate lambdas 1.5-2 were not run.

## Item 5: lambda dose-response on the frozen head (384 new runs, CPU)

P5's design exactly as X1's head stage (48 clients, 32 replicates). Metric privacy at mu 2 and 4; inflating every round (`mpinf`) or in alternate rounds (`mpalt`); lambda 2, 5, 20 new, lambda 10 is X1's committed
runs. Reproduction first: P5's global DP mu 2 AUC 0.639 (passes) and X1's lambda-10 head numbers (0.810 at mu 2, same loader). Unattacked metric privacy: AUC 0.631 (mu 2), 0.708 (mu 4). Tables:
`results/cia_v6/attack/tables/dose_response.csv`. Distance ratio = mean `d_t` against unattacked metric privacy (the proxy for the 3x stealth line on the head, where the honest median is not logged).

| Arm | mu | lambda | AUC [97.5%] | Noise / unattacked | `d_t` ratio |
|---|---|---|---|---|---|
| always | 2 | 2 | 0.677 [0.638, 0.716] | 0.721 | 1.41 |
| always | 2 | 5 | 0.753 [0.721, 0.784] | 0.397 | 2.62 |
| always | 2 | 10 | 0.810 [0.783, 0.836] | 0.215 | 4.89 |
| always | 2 | 20 | 0.864 [0.845, 0.883] | 0.110 | 9.60 |
| alternate | 2 | 2 | 0.655 [0.615, 0.696] | 0.862 | 1.24 |
| alternate | 2 | 5 | 0.710 [0.672, 0.749] | 0.718 | 1.97 |
| alternate | 2 | 10 | 0.747 [0.714, 0.780] | 0.641 | 3.33 |
| alternate | 2 | 20 | 0.767 [0.735, 0.799] | 0.598 | 6.12 |
| always | 4 | 2 | 0.753 [0.721, 0.784] | 0.700 | 1.47 |
| always | 4 | 5 | 0.814 [0.789, 0.840] | 0.363 | 2.87 |
| always | 4 | 10 | 0.865 [0.846, 0.884] | 0.192 | 5.46 |
| always | 4 | 20 | 0.894 [0.875, 0.913] | 0.097 | 10.78 |
| alternate | 4 | 2 | 0.740 [0.709, 0.772] | 0.853 | 1.25 |
| alternate | 4 | 5 | 0.784 [0.759, 0.810] | 0.697 | 2.01 |
| alternate | 4 | 10 | 0.802 [0.778, 0.826] | 0.617 | 3.39 |
| alternate | 4 | 20 | 0.806 [0.781, 0.830] | 0.573 | 6.23 |

**Reading.** The effect is monotone and saturating in lambda: the noise falls roughly as 1/lambda (0.72, 0.40, 0.22, 0.11 at mu 2) and the AUC rises from the unattacked 0.631 to 0.864 at lambda 20.
Inside the 3x line (distance ratio at most 3: lambda 5 or less always-on, lambda 5 alternate; alternate stays inside to lambda 5 at mu 2) the gain is already large on the head: lambda 5 always-on gives 0.753 at mu 2 (+0.122) with
the noise at 0.40. Alternate rounds are weaker here in AUC (0.747 against 0.810 at lambda 10) because half the rounds keep honest noise, but weaker also in noise cut (0.64).
