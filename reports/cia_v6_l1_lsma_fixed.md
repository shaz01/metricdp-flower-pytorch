# CIA v6 L1: LSMA on fixed features, CIFAR-10 and a rare-class panel

Agent L, CUDA laptop (CPU jobs), 2026-12-06. Branch `feature/cia-v6-lsma-fixed`. Protocol: `results/cia_v6/lsma_fixed/PROTOCOL.md`;
design and gate rule: `results/cia_v6/lsma_fixed/STATE.md`. Numbers below are from `analysis_cifar10.json` and
`analysis_eurosat_rare.json` (gate comparisons: attacked LSMA minus the comparison arm, calibrated AUC, 97.5% pair jackknife).

Reproduction first: the refactored pipeline reproduces S1's EuroSAT numbers (P5 0.639; Q4 PN row; 24 fresh runs with identical
shadow losses and accuracy gap 0).

## Outcome

**Gate G-L1: pass on CIFAR-10, fail on the rare-class panel. LSMA stays a result on fixed features with one failing panel; it is not a general defense.**
Per the outcome rule ("fail on either: the report says which"), the failure is the rare-class panel.

| Panel | Vanilla attacker AUC (>= 0.65 required) | Target accuracy | LSMA - GDP | LSMA - MP | LSMA - PN | LSMA - control | Gate |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 0.992 | 0.743 | -0.123 [-0.168, -0.077] | -0.143 [-0.187, -0.099] | -0.065 [-0.103, -0.027] | -0.040 [-0.077, -0.002] | **pass** |
| CIFAR-10 | | 0.572 | -0.074 [-0.115, -0.034] | -0.076 [-0.116, -0.036] | -0.045 [-0.080, -0.011] | -0.015 [-0.050, +0.019] | fail (control) |
| Rare-class (EuroSAT, classes 8 and 9 held by 2 and 3 clients) | 0.733 | 0.707 | -0.039 [-0.069, -0.008] | -0.046 [-0.074, -0.018] | -0.065 [-0.096, -0.034] | -0.024 [-0.048, +0.001] | fail (needs 0.05 below GDP and MP) |
| Rare-class | | 0.612 | +0.018 [-0.020, +0.056] | +0.004 [-0.030, +0.039] | -0.046 [-0.077, -0.015] | +0.031 [-0.000, +0.063] | fail |

The strongest attacker against LSMA on CIFAR-10 is the class-resolved loss attacker (AUC 0.533 at 0.743), near chance.
On the rare-class panel LSMA leaks more (0.580 at 0.707), and at the 0.612 target it is not below GDP or the control.
Both readings of the gate (R = 32 block and the full set) agree on each panel.

## Rare-class rows (reported apart, as pre-specified)

Rare-class candidates are the five candidates holding records of the rare classes. LSMA minus GDP on those rows:
+0.057 [-0.011, +0.124] at 0.707 and +0.111 [+0.019, +0.203] at 0.612 (class-resolved); the standard attacker +0.061 and
+0.117. LSMA is not better than global DP on rare-class candidates and, at 0.612, is worse. This is the mechanism
the panel was built to probe: when only 2-3 clients hold a class, per-class sums over noisy holder counts cannot hide who holds it.

## Formal accounting

LSMA's worst-case mu (via `lsma.lsma_mu`, K = 48, T = 10) at z = 1.58 is 6.34 against 2.0 for global DP at the same z; at z = 0.79 it is 12.66 against 4.0.
The formal cost is about 3x the global-DP mu at equal z, so the empirical gains above are not paid for by a stronger guarantee.

## What this means

- CIFAR-10 is a second fixed-feature panel where LSMA beats every comparison arm at one target; with S1 (EuroSAT, 0.843) that is two panels, with a low-accuracy failure on each.
- LSMA's advantage shrinks as the target falls toward the noise-dominated region, and vanishes against the control there.
- The rare-class failure is a structural limit, not noise: labels held by few clients are identifying.
- Nothing here extends to the CNN (S2: chance accuracy).
