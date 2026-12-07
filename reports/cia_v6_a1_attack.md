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
