# CIA roadmap v5, S1: label-stratified mean aggregation (LSMA) on the frozen head

Agent L, CUDA laptop (CPU only), 2026-12-04. Branch `feature/cia-v5-lsma`. Protocol fixed before any run:
`results/cia_v5/lsma/PROTOCOL.md` (Section 1 amended by owner decision 2(b) after the runs, before the analysis). Code
`results/cia_v5/lsma/screen.py`, gate and levels `analysis.json`, post-gate diagnostics `diagnostics.json`
(`diagnostics.py`), runs `results/runs/` (2,496 screen runs and 320 diagnostic runs), tuning `tuning.json` (544 runs).
Mechanism and design: `research/cia_roadmap_v5/lsma/DESIGN.md`.

## Outcome

**G-S1 passes at 0.843** (read at `R = 64`; the `R = 32` reading on block 1 also passes). The vanilla check passed:
the standard attacker on vanilla reaches AUC 0.926 (threshold 0.65). Under the protocol's strongest attacker (2d,
standard), LSMA minus each reference at matched accuracy 0.843 (pair jackknife, 97.5%):

| Comparison | LSMA AUC | Reference AUC | Difference [97.5%] | Two-way 95% | `d'` ratio | Condition | Holds |
|---|---|---|---|---|---|---|---|
| LSMA - global DP | 0.537 | 0.638 | **-0.101 [-0.136, -0.065]** | [-0.158, -0.042] | 0.26 | <= -0.05, interval < 0 | yes |
| LSMA - metric privacy | 0.537 | 0.644 | **-0.107 [-0.141, -0.072]** | [-0.164, -0.048] | 0.25 | <= -0.05, interval < 0 | yes |
| LSMA - PN | 0.537 | 0.607 | **-0.069 [-0.106, -0.033]** | [-0.138, +0.002] | 0.35 | <= -0.03 | yes |
| LSMA - control (fixed denominator) | 0.537 | 0.625 | **-0.088 [-0.122, -0.053]** | [-0.142, -0.035] | 0.29 | <= -0.03 | yes |

- **R = 32 reading** (block 1 = P5's design; strongest attacker there 2a): -0.112 [-0.165, -0.059] against global
  DP, -0.120 against metric privacy, -0.077 against PN, -0.076 against the control. The two readings agree.
- **0.714: does not pass.** The strongest attacker on LSMA there is 2c (sample size, 0.527), which sits at chance on
  global DP (0.512), so the difference is +0.015 [-0.030, +0.059]. Under 2d, LSMA minus global DP is
  -0.064 [-0.097, -0.032]. All arms are near chance at 0.714 (global DP 0.587 under 2d).
- **0.900: not testable.** PN and LSMA do not reach 0.900 (PN's top 0.866, LSMA's 0.895).
- **Kill rules.** "LSMA within 0.03 of PN" does not hold (-0.069). Rare-class targets: **none in this panel**. The
  fewest holders of any class is 22 of 48 clients, so the clause "gain only on targets with no rare class held" cannot
  be evaluated. This is stated for the owner in `ESCALATION.md` (informational; it does not stop S2 or S4).

## Reproduction (before any new number)

- Block-1 runs of global DP, metric privacy, PN, LA and LDPM recompute P5's and Q4's committed runs: 0 of 800 runs
  outside tolerance; largest shadow-loss difference 4.8e-5.
- Q4's PN row: -0.032 [-0.079, +0.015] at 0.843 and +0.007 [-0.028, +0.043] at 0.714, both exact.
- P5's global DP mu 2 AUC: 0.639, exact.

## Levels (all 64 replicates)

Mean final server-test accuracy and AUC by attacker (2a class-resolved, 2b label-mix surrogate, 2c sample size, 2d
standard):

| Config | Accuracy | Lowest client | 2a | 2b | 2c | 2d | TPR at 5% FPR (2d) |
|---|---|---|---|---|---|---|---|
| gdp-mu2 | 0.843 | 0.650 | 0.636 | 0.569 | 0.511 | 0.638 | 0.102 |
| gdp-mu4 | 0.901 | 0.746 | 0.720 | 0.621 | 0.510 | 0.720 | 0.180 |
| gdp-free (vanilla) | 0.928 | 0.799 | 0.928 | 0.690 | 0.618 | 0.926 | 0.644 |
| pn-free | 0.866 | 0.650 | 0.613 | 0.606 | 0.554 | 0.612 | 0.115 |
| lsma-mu2 | 0.695 | 0.397 | 0.525 | 0.499 | 0.526 | 0.519 | 0.058 |
| lsma-mu4 | 0.804 | 0.569 | 0.535 | 0.508 | 0.530 | 0.535 | 0.061 |
| lsma-free | 0.895 | 0.684 | 0.539 | 0.489 | 0.510 | 0.540 | 0.065 |
| ctrl-mu4 | 0.845 | 0.637 | 0.625 | 0.578 | 0.479 | 0.627 | 0.108 |
| ctrl-free | 0.919 | 0.785 | 0.899 | 0.676 | 0.574 | 0.898 | 0.497 |

Every level is in `analysis.json` (`levels`), including mp, la, ldpm, ig and the TPR at 1% FPR. At `R = 64`, 1% FPR
rests on about 10 false positives.

**Cost in accuracy and fairness.** LSMA's accuracy range is lower: 0.895 without server noise against vanilla 0.928.
At 0.843 the lowest-client accuracy is 0.618 for LSMA against 0.649 for global DP. The per-class accuracy of
`lsma-free` (0.73-0.96) is close to `gdp-mu4`'s (0.74-0.98).

**Reported comparisons at 0.843 (2d):**
- logit adjustment - global DP: -0.037 [-0.048, -0.027];
- PN - global DP: -0.031 [-0.066, +0.004];
- control - global DP: -0.013 [-0.046, +0.020];
- InferGuard-style filter - global DP: +0.006 [-0.006, +0.019];
- metric privacy - global DP: +0.006 [+0.001, +0.011];
- LSMA - logit adjustment: -0.063 [-0.096, -0.030];
- top-5 candidates, LSMA - global DP: -0.084 [-0.182, +0.013];
- LDPM: not testable (its range ends at 0.592).

**Formal accounting (reported, not gated).** LSMA's worst-case GDP `mu` (all 10 classes held, `T = 10`) is
`sqrt(K) sqrt(T/z^2 + 1/s_n^2)`: 6.34 at the `z` of global DP's mu 2, and 12.66 at mu 4. The empirical gain therefore
comes with a weaker worst-case guarantee than global DP at the same `z`. Because the gate compares at matched
accuracy, this does not affect it, but the paper must state it.

## Post-gate diagnostics (reported, never gated)

Why is LSMA without server noise near chance (0.540) while the control is at 0.898?
- **Exact counts** (`lsmax`, LSMA with the true holder counts, 320 runs). At matched 0.843, exact-count LSMA is
  0.555 under 2d: -0.082 [-0.120, -0.045] against global DP, -0.070 against the control and +0.018 [-0.018, +0.054]
  against LSMA. So the gain at the gate target comes from the across-client normalization. Without server noise the
  count noise does matter: `lsmax-free` 0.718 against `lsma-free` 0.540. Released counts deviate a lot from the true
  ones (true/released 1.19 on average, sd 0.63, with 32 active clients).
- **Class-relative attacker** (shadow loss minus label-mix surrogate loss, cancelling run-level class movement). It is
  weaker than the standard attacker on every arm (global DP at 0.843: 0.537). It finds no residual LSMA leakage:
  LSMA - global DP -0.020 [-0.052, +0.011].
- Reading: on this label-skewed partition most of the client-inference signal is the label mix, and LSMA's
  per-class averaging over holders removes it. S4 (feature skew) tests whether that premise survives once clients
  also differ within classes.

## Consequences

- Under owner decisions 1 and 2(b), **G-S1 passing opens S2** (EuroSAT CNN, `R = 64`, cap 65 GPU-h) **and S4** (premise
  test, cap 30 GPU-h). Both are pre-authorized.
- Caveats for any claim: one frozen-head regime and one layout; no rare-class targets; the worst-case formal `mu` is
  above global DP's at equal `z`; and LSMA's tuning chose class-sliced local steps (`k = 2`), unlike FedAvg's local
  epochs.
