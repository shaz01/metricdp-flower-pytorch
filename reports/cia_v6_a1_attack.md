# CIA v6 A1: dispersion inflation, cut-down set

Agent L, CUDA laptop, 2026-12-07. Branch `feature/cia-v6-attack`. Design and gate: `results/cia_v6/attack/STATE.md`. Numbers from
`results/cia_v6/attack/analysis_set1.json`. The report holds sets 1-3 and items 5-7 and 11-14; item 9 (R = 64) is in `reports/cia_v6_a1_r64.md` on `feature/cia-v6-attack-r64`, item 10 (FEMNIST) was stopped and escalated (`results/cia_v6/femnist/ESCALATION.md` on `feature/cia-v6-femnist`), and item 15 is in `reports/cia_v6_a7_fixed_denominator.md` on `feature/cia-v6-a7-fixed-denominator`.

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

## Item 7: small-federation head screen (6 clients, 4,608 + 4,096 CPU runs)

Design and gate: `STATE.md` (item 7 and its amendment). EuroSAT frozen head, 5 candidates plus one always-active background client, fixed denominator `N` = 6, 512 replicates = 256 complementary pairs,
global DP and metric privacy at nominal `mu` 0.5 to 64, vanilla. Targets fixed from global DP's accuracy only (0.619 at `mu` 8, 0.807 at `mu` 16). Vanilla attacker AUC 0.939 [0.927, 0.951] (gate: at least 0.65, passes).
Global DP's accuracy collapses below `mu` 8 at this size (0.130, 0.172, 0.251, 0.428 at `mu` 0.5-4; 0.619 at 8; vanilla 0.912), which is why the levels were extended (recorded amendment).

| Target accuracy | Metric privacy AUC | Global DP AUC | Metric privacy - global DP [97.5%] | Two-way bootstrap | `d'` ratio | Within +-0.03 |
|---|---|---|---|---|---|---|
| 0.619 | 0.851 | 0.844 | +0.007 [+0.002, +0.012] | [-0.019, +0.039] | 1.03 | yes (jackknife); bootstrap reaches +0.039 |
| 0.807 | 0.894 | 0.907 | -0.013 [-0.017, -0.009] | [-0.042, +0.038] | 0.942 | yes (jackknife); bootstrap reaches +-0.04 |

**Reading.** At 6 clients, with 256 pairs, the matched-accuracy difference is within +-0.03 by the pair jackknife at both targets: metric privacy leaks like global DP (`d'` ratios 1.03 and 0.942).
This is A-3 at a small federation on a non-saturated instrument, the measurement C1-0 could not make. The more conservative two-way bootstrap interval is wider than +-0.03 at both targets, so the equivalence
statement is on the pair-jackknife interval, the project's primary statistic. At equal nominal `mu` metric privacy reaches higher accuracy than global DP at 6 clients (0.549 against 0.251 at `mu` 2): its distance-calibrated noise
is much smaller there (0.124 against 0.336 mean noise std), which is also why the matched-accuracy comparison, not the nominal level, is the fair one. Table: all per-level AUCs are in `small_head_analysis.json`.

### Item 7, attacked arms (amendment 2: 3,072 further runs)

The background client (client 5, present in both worlds, one of six) is the T-C attacker, inflating every round at lambda 2 (inside the stealth limit on the CNN) or 10, against metric privacy at nominal `mu` 4, 8, 16; same replicate seeds as the unattacked twins.
Vanilla AUC is 0.939 [0.927, 0.951].

| Arm | Accuracy (twin) | AUC [97.5%] | Attacked - unattacked [97.5%] | Attacked - vanilla [97.5%] | Noise / twin | "Removed" rule |
|---|---|---|---|---|---|---|
| lambda 2, mu 4 | 0.788 (0.684) | 0.939 [0.930, 0.948] | +0.072 [+0.065, +0.079] | -0.000 [-0.010, +0.010] | 0.539 | met |
| lambda 2, mu 8 | 0.876 (0.844) | 0.947 [0.938, 0.955] | +0.044 [+0.035, +0.054] | +0.008 [-0.001, +0.016] | 0.484 | met |
| lambda 2, mu 16 | 0.896 (0.880) | 0.947 [0.938, 0.955] | +0.041 [+0.033, +0.049] | +0.008 [-0.000, +0.016] | 0.442 | met |
| lambda 10, mu 4 | 0.861 (0.684) | 0.950 [0.942, 0.958] | +0.083 [+0.073, +0.093] | +0.011 [+0.001, +0.020] | 0.149 | met |
| lambda 10, mu 8 | 0.876 (0.844) | 0.950 [0.942, 0.958] | +0.047 [+0.036, +0.059] | +0.011 [+0.002, +0.019] | 0.107 | met |
| lambda 10, mu 16 | 0.877 (0.880) | 0.949 [0.941, 0.957] | +0.044 [+0.033, +0.054] | +0.010 [+0.002, +0.019] | 0.092 | met |

**Reading.** In a 6-client federation the attack raises leakage to vanilla's level even at lambda 2, with the pre-registered rule met in all six arms (the interval of attacked minus vanilla lies above -0.02), unlike the CNN at 32 active clients
(`R` = 32, not met; the stealth arms there add at most +0.027). The attacker is one sixth of the federation, so its inflation moves the noise of everyone (0.44-0.54 of the twin at lambda 2) and the
unattacked mechanism sits only 0.03-0.07 below vanilla at these levels, a small gap to close. Caveats: the attack also raises accuracy (0.788 against 0.684 at `mu` 4), so these are not matched-accuracy comparisons; the
head is a frozen-feature model; one attacker in a federation of six is a stronger position than one in 32 active clients.

## Set 3: repair (b), private median, CNN (EuroSAT, λ=10, always inflating)

Source: `results/cia_v6/attack/analysis_sets23.json` (configs `a1-pm-inf10-r2x`, `a1-pm-inf10-r4x`; 64 runs each).
Noise-ratio caveat: the analysis reports mean noise std 0.0 for these runs because the private-median runs do not record that key (the script defaults a missing key to 0). The noise ratio is therefore NOT measured here and must not be quoted.

| config | accuracy (twin) | AUC | attacked − unattacked [97.5%] | "removed" rule |
|---|---|---|---|---|
| private median, 2x | 0.612 (0.678) | 0.647 | −0.032 [−0.073, +0.009] | not met |
| private median, 4x | 0.462 (0.606) | 0.619 | −0.066 [−0.102, −0.030] | not met |

Reading: with the private median the inflating participant does not raise the attacker's AUC (it falls below the unattacked twin at 4x), so the pre-registered "removed" rule is not met. The cost is accuracy (−0.07 at 2x, −0.14 at 4x), so these are not matched-accuracy comparisons; the repair trades utility for robustness.

## Item 6: canary audit under attack (EuroSAT CNN, metric privacy, λ=10, always inflating, canaries outside d_t)

Source: `results/cia_v6/attack/canary_under_attack.json` (script `canary_under_attack.py`; 3 seeds per level; X2 design, k=100 observed, 200 unobserved canaries, delta 1e-5). Reference: X2's committed unattacked `x2-mp-*` numbers (the reference values 79.03 and 43.11 are read from the committed `analysis.json`). Reported, no gate.

| level | all-iterates mu_hat attacked (unattacked) | ratio | final-model mu_hat attacked (unattacked) | noise ratio | accuracy attacked (unattacked) |
|---|---|---|---|---|---|
| 1x | 297.8 (79.0) | 3.77 | 52.8 (43.9) | 0.140 | 0.765 (0.739) |
| 2x | 221.3 (43.1) | 5.13 | 52.2 (33.0) | 0.150 | 0.759 (0.691) |

Reading: the empirical privacy loss measured by the canary estimator rises 3.8x to 5.1x (all iterates) when one participant inflates d_t (mean d_t 4.09 against 0.57-0.61 unattacked), tracking the cut in the deployed noise to 14-15% of the unattacked level. The final-model estimate rises less (1.2x, 1.6x). The estimator sees the attack, so the audit is not blind to it; epsilon values at delta 1e-5 are in the JSON. Attacked runs also reach higher accuracy, so these are not matched-accuracy comparisons.

## Items 11, 13, 14: federation-size sweep, best stealth attacker, filter and private-median breakdown (frozen head, CPU)

Source: `results/cia_v6/attack/fed_size_analysis.json` (mu = 8) and `fed_size_analysis_mu2.json` (mu = 2, amendment 1), tables `tables/fed_size_mu8.csv`, `tables/fed_size_mu2.csv`; runs in `fed_size/` and `fed_size_mu2/`; code `fed_size.py`; protocol and amendment in `STATE.md`. 512 replicates in complementary pairs per cell, pair jackknife at 97.5%. Design: 5 candidates, n - 6 honest clients always active, the last client is the (possibly inflating) participant, fixed denominator n. Reproduction first: at n = 6 and mu = 8 the new runner reproduces item 7's run `mpinf10-mu8_r000` bit for bit (same accuracy 0.8859 and shadow losses). "Removed" = interval of (attacked - vanilla) above -0.02.

**Item 11: attack strength against federation size.** Metric privacy, one inflating participant (always on). Noise ratio is against unattacked metric privacy; AUC gain is attacked minus unattacked metric privacy.

| mu | n | vanilla AUC | unattacked mp AUC | lambda 2: noise ratio, AUC gain | lambda 10: noise ratio, AUC gain | "removed" (lambda 10) |
|---|---|---|---|---|---|---|
| 8 | 6 | 0.940 | 0.902 | 0.484, +0.044 | 0.107, +0.047 | met (+0.009 [0.003, 0.015]) |
| 8 | 12 | 1.000 | 0.985 | 0.745, +0.006 | 0.200, +0.014 | met (saturated) |
| 8 | 24 | 1.000 | 0.983 | 0.487, +0.016 | 0.115, +0.017 | met (saturated) |
| 8 | 48 | 0.999 | 0.974 | 0.671, +0.016 | 0.188, +0.023 | met (saturated) |
| 2 | 12 | 0.999 | 0.794 | 0.719, +0.050 | 0.263, +0.159 | not met (-0.046 [-0.056, -0.036]) |
| 2 | 24 | 1.000 | 0.711 | 0.686, +0.077 | 0.207, +0.271 | not met (-0.018 [-0.023, -0.013]) |
| 2 | 48 | 1.000 | 0.674 | 0.625, +0.111 | 0.164, +0.313 | met (-0.012 [-0.016, -0.009]) |

Reading: (a) the noise cut does not shrink with federation size (lambda 10 cuts noise to 0.11-0.26 at every n; lambda 2 to 0.48-0.75). (b) At mu = 8 the attacker is saturated for n >= 12 (vanilla AUC about 1.0), so AUC gains and the "removed" rule are uninformative there; the "removed" rule being met at mu = 8 is a ceiling effect. (c) Where the attacker is not saturated (mu = 2), the AUC gain grows with n (lambda 10: +0.16, +0.27, +0.31 at n = 12, 24, 48), because the unattacked mechanism leaves more to remove as n grows (unattacked AUC 0.79, 0.71, 0.67); the rule "removed" is met only at n = 48. So the prediction that small federations are the exposed case is not supported by this design; if anything larger federations lose more AUC to the attack at a fixed noise multiplier. n = 6 is excluded at mu = 2 (item 7 amendment 1: accuracy collapses). The attack also raises accuracy (for example 0.744 to 0.903 at n = 12, lambda 10, mu 2), so these are not matched-accuracy comparisons.

**Item 13: best stealth attacker (oracle upper bound).** The inflating participant sees all honest models each round and sets `lambda_t` by bisection so that the largest pairwise distance equals 0.95 x 3 x the median honest pairwise distance (an explicit oracle upper bound; no real attacker knows the honest models).

| mu | n | noise ratio | AUC gain over unattacked mp | lambda 2 (fixed) noise ratio, AUC gain |
|---|---|---|---|---|
| 8 | 6 | 0.551 | -0.014 | 0.484, +0.044 |
| 8 | 12 | 0.477 | +0.010 | 0.745, +0.006 |
| 8 | 24 | 0.569 | +0.016 | 0.487, +0.016 |
| 8 | 48 | 0.644 | +0.016 | 0.671, +0.016 |

Reading: the oracle stealth attacker cuts noise to 0.48-0.64 of the unattacked level, about the same as a fixed lambda = 2, not the 0.33 the 3x limit allows; the honest median it is compared against moves with the attacker's own contribution, and the 0.95 safety margin and the layer-mean metric lose the rest. Its AUC gain is within a few hundredths of lambda = 2's. The EuroSAT 2x check was not run: its pre-registered trigger (noise ratio below 0.6 at n = 48) was not met (0.644).

**Item 14(a): the filter as a defense.** *EuroSAT, committed diagnostics* (`filter_detection.json`; rule: flag the round if `d_t` exceeds k times the median of all pairwise distances, k in 2-5; server-side, no knowledge of who is honest): lambda = 10 runs (X1) have median ratio 9.9 and are flagged in every round at every k from 2 to 5; lambda = 2 runs (A1 set 2, always on) have median ratio 2.6-2.7, flagged in every round at k = 2 and in 0.0-0.3% of rounds at k >= 3; alternate lambda = 2 is flagged in 50% of rounds at k = 2 (every attacked round). False alarms on the unattacked twins `p3-mp-r2x` and `q1-mp-r4x`: 0.000 at every k (maximum ratio 1.67). A filter at k = 2 therefore detects both the full and the stealth-sized attack on EuroSAT with no false alarms, at the cost of nothing in the clean runs observed. *Head, attack after filtering* (lambda = 10 always on, rejected rounds leave the head unchanged): at n = 12, 24 and 48 every round is rejected at every k (accuracy stays at the public-only head's 0.713, no model is released): the filter stops the attack and also the service (a denial of service by one participant). At n = 6 the filter is blind when the attacker is in half or more of the pairs (2-4 active clients: 0 rounds rejected) and rejects every round when 5 are active; the pooled n = 6 AUC (0.743) mixes released and non-released replicates and is not an attack result. The all-pairs median is weak exactly in the tiny federations.

**Item 14(b): private-median breakdown against colluders** (lambda = 10, always on, private median; noise ratio against unattacked metric privacy at the same n; AUC gain against unattacked private median).

| n | colluders | noise ratio | AUC | AUC gain over unattacked private median |
|---|---|---|---|---|
| 6 | 0 (pmed) / 1 | 1.062 / 0.933 | 0.926 / 0.956 | +0.030 |
| 12 | 0 / 1 / 2 / 3 / 4 / 6 | 1.368 / 1.306 / 1.227 / 1.151 / 1.090 / 0.998 | 0.973 / 0.970 / 0.964 / 0.953 / 0.958 / 0.986 | -0.003 / -0.009 / -0.020 / -0.015 / +0.013 |
| 24 | 0 / 1 | 1.502 / 1.460 | 0.939 / 0.942 | +0.003 |
| 48 | 0 / 1 / 2 / 4 / 8 / 16 / 24 | 1.854 / 1.822 / 1.792 / 1.729 / 1.616 / 1.442 / 1.255 | 0.913 / 0.913 / 0.916 / 0.922 / 0.932 / 0.953 / 0.968 | 0.000 / +0.003 / +0.009 / +0.019 / +0.040 / +0.055 |

Reading: one colluder does nothing to the private median at n >= 12 (noise ratio and AUC within 0.01 of the unattacked median); the repair degrades steadily as colluders grow, and at n/2 colluders (6 of 12; 24 of 48) the extra noise it adds over metric privacy is gone (noise ratio 1.00 at n = 12) and the AUC gain is +0.013 (n = 12) and +0.055 (n = 48). At n = 12 the AUC is saturated near 0.97-0.99, so the AUC column is a weak instrument there; the noise ratio is the clean measure. At n = 6 only one colluder is possible in this design (a single non-candidate client). This tests private-median breakdown at a fixed lambda = 10 only; colluders each submit independent random directions.

**Item 12: formal statement.** See `mu_eff.py`: under the unrepaired calibration `mu_eff(lambda) >= sqrt(T)(sqrt(2) lambda s - s - s_max)/z` grows linearly without bound; with repair (a) `mu_eff <= 2 C sqrt(T)/z` for every lambda. Overlay (`tables/mu_eff_overlay.csv`): the distance ratio predicts the measured noise ratio to within 5% (head dose-response: implied 0.204 vs measured 0.215 at lambda 10, mu 2; EuroSAT canary audit 0.140 vs 0.140 at 1x and 0.149 vs 0.150 at 2x); the canary audit's empirical all-iterates `mu` rises by 3.8x and 5.1x against the formal ratio 7.1 and 6.7 (the final-model estimate by 1.2x and 1.6x), so the formal worst case overstates the one-shot empirical estimate.
