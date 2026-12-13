# Research findings: client inference against metric privacy in federated learning (v2 to v6)

Results handoff for CIA roadmap v6 (package R4), written 2026-12-10 by Agent L. Cumulative: Part A adds every v6
result; Part B carries forward the v5 handoff (`research/cia_roadmap_v5/RESULTS_HANDOFF.md`, itself cumulative over v2
to v4) verbatim. Every number in Part A is quoted from a committed report or analysis file on a package branch; the
decimals are checked against those reports by `handoff_v6/check_numbers.py` (`tables/handoff_v6_number_check.csv`),
which reads each package branch with `git show origin/<branch>:<path>`.

**Where the v6 work lives.** Agent L never merges into `master`. Package branches: `feature/cia-v6-lsma-fixed` (L1),
`feature/cia-v6-cross-silo` (C1-0), `feature/cia-v6-attack` (A1: sets 1-3, items 5-8, 11-14), `feature/cia-v6-attack-r64`
(item 9), `feature/cia-v6-femnist` (item 10), `feature/cia-v6-a7-fixed-denominator` (item 15), `feature/cia-v6-a7-matched` (item 16),
`docs/cia-paper-finish` (W2, the audit paper), `docs/cia-attack-paper-draft` (the attack paper draft),
`docs/cia-v6-handoff` (this file and STATUS.md).

# Part A: v6

## A0. Summary of v6

1. **The audit paper is finished as a draft and leads with A-3** (metric privacy equals global DP at matched accuracy). Its
   Section 5 states the participant-count channel in the original paper's 3-client setting (item 15, A5 below).
2. **Item 15 (fixed denominator, a secret participant count): the count channel is real and applies to global DP.** At the
   paper's accuracy (`z = 0.024`) global DP's calibrated AUC is 0.780 [0.596, 0.964] instead of 0.973; metric privacy's is
   0.912 [0.831, 0.994] instead of 0.985. The pre-registered reading gives no verdict there, and "A-7 stands" at the paper's noise (`z = 0.01`).
2b. **Item 16 (secret count, matched accuracy): inconclusive.** Metric privacy minus global DP at the paper's accuracy (0.690)
   is +0.031 [-0.057, +0.120] (44 pairs, 97.5%); the audit paper's title, abstract and Findings 1 and 3 now say the 3-client setting is unresolved (A5b).
3. **The attack's pre-registered "configured protection removed" rule is still not met at `R = 64`** on EuroSAT: attacked minus
   vanilla is -0.009 [-0.022, +0.005] at 2x and -0.013 [-0.030, +0.004] at 4x. No excess over vanilla; noise 0.152 and 0.176
   of the unattacked level.
4. **LSMA on fixed features passes on CIFAR-10 and fails on a rare-class panel** (L1); it remains a fixed-feature result, not a general defense.
5. **Cross-silo (3-5 clients) is not measurable with the attackers built** (C1-0); a 6-client frozen-head screen made the
   measurement instead: metric privacy minus global DP is +0.007 [+0.002, +0.012] and -0.013 [-0.017, -0.009] at accuracies 0.619 and 0.807.
6. **The attack on the head is monotone in `lambda`, grows with federation size where the attacker is not saturated, and is
   defeated only by repairs that cost accuracy** (A1 items 5, 11, set 3). A formal statement and a server-side filter are in A3.
7. **FEMNIST by writer (item 10), full design, done:** attacker valid (0.838 [0.804, 0.873]); feature skew carries signal beyond the label mix (surrogate minus real -0.191 [-0.272, -0.110]);
   with metric privacy at 0.5x added (decision 7), **A-3 holds at the useful accuracy**: -0.003 [-0.016, +0.011] at 0.318, "equivalent within 0.03"; at the near-chance target (0.063) metric privacy is lower, -0.033 [-0.064, -0.002] (A6).

## A1. Audit paper (W2) and attack-paper draft

`docs/cia-paper-finish`: `research/cia_paper_draft/PAPER.md` with items 1-4 of roadmap v1.1 (audit-paper additions), the
count channel (Section 5, Table 2b) and the R = 64 reading; `OWNER_REVIEW.md` lists the decisions that are the owner's.
`docs/cia-attack-paper-draft`: `research/cia_attack_paper_draft/PAPER.md`, titled "One Participant Can Shrink Metric
Privacy's Noise" (kept as "Shrink": the "removed" rule is not met at R = 64), with a drafted, unsent disclosure paragraph
(Section 10). Both papers have a `check_numbers.py` (0 decimals missing). FEMNIST remains "not run" in the attack paper.

## A2. L1: LSMA on fixed features (`reports/cia_v6_l1_lsma_fixed.md`)

Gate G-L1 passes on CIFAR-10 and fails on the rare-class panel. At target accuracy 0.743 on CIFAR-10 (vanilla attacker AUC 0.992),
LSMA minus global DP is -0.123 [-0.168, -0.077] and minus metric privacy -0.143 [-0.187, -0.099], and minus the control arm
-0.040 [-0.077, -0.002]; at 0.572 it fails against the control (-0.015 [-0.050, +0.019]). On the rare-class panel (EuroSAT, classes 8 and 9 held by
2 and 3 clients; vanilla AUC 0.733) LSMA minus global DP is -0.039 [-0.069, -0.008] at 0.707 and +0.018 [-0.020, +0.056] at 0.612: it
is not 0.05 below global DP. LSMA's worst-case `mu` at `z = 1.58` is 6.34 against 2.0 for global DP.

## A3. A1: dispersion inflation, cut-down set (`reports/cia_v6_a1_attack.md`)

- **Set 1, original 3-client setting (`lambda` = 10):** the noise falls to 0.118 and 0.134 of its unattacked level at
  `z` = 0.01 and 0.024; unattacked metric privacy already sits at the ceiling (1.000, 0.985), so the setting cannot show added leakage.
- **Set 2, stealth `lambda` = 2 on EuroSAT:** noise 0.556 to 0.783 of the unattacked twin, AUC gain over the twin +0.024 and +0.027 at 2x and not detectable at 4x; "removed" not met.
- **Item 5, dose-response on the head:** at `mu` 2 always-on, AUC 0.677, 0.753, 0.810 and 0.864 at `lambda` 2, 5, 10, 20 (unattacked 0.631), noise 0.721, 0.397, 0.215, 0.110 of the unattacked level.
- **Item 7, 6-client head:** vanilla AUC 0.939 [0.927, 0.951]; attacked at `lambda` 2 reaches vanilla (+0.008 [-0.001, +0.016] at `mu` 8), "removed" met in all six arms.
- **Set 3, repair (b) on the CNN (private median):** AUC 0.647 and 0.619 (attacked minus unattacked -0.032 [-0.073, +0.009] and -0.066 [-0.102, -0.030]) at accuracy 0.612 and 0.462 (twins 0.678, 0.606).
- **Item 6, canary audit under attack:** the all-iterates empirical privacy loss rises 3.77x and 5.13x (297.8 against 79.0; 221.3 against 43.1) at noise 0.140 and 0.150 of the unattacked level.
- **Items 11, 13, 14, 12 (head, CPU):** the noise cut does not shrink with federation size (`lambda` 10: 0.11-0.26 at n = 6 to 48). At `mu` = 2 the AUC gain at `lambda` 10 is +0.159, +0.271 and +0.313 at n = 12, 24, 48.
  The oracle stealth attacker cuts noise only to 0.477-0.644. The server filter flags every attacked round at k = 2 on EuroSAT but rejects all rounds of the head at n >= 12 (denial of service). The private median
  loses its extra noise against n/2 colluders (noise ratio 0.998 at n = 12). Formal statement: unrepaired `mu_eff` is unbounded in `lambda`; repair (a) gives `mu_eff <= 2 C sqrt(T)/z`.

## A4. Item 9: R = 64 on EuroSAT (`reports/cia_v6_a1_r64.md`)

192 new runs, about 41 h wall-clock (cap 45 GPU-h). Attacked minus vanilla at `R = 64`: -0.009 [-0.022, +0.005] (2x, accuracy 0.797), -0.013 [-0.030, +0.004] (4x, 0.783);
at `R = 32` they were -0.005 [-0.026, +0.016] and -0.005 [-0.031, +0.022]. Repair (a) at 4x: -0.047 [-0.067, -0.027] at accuracy 0.679. Vanilla AUC 0.709 (0.723 at `R = 32`).
The 51-round attacker reads 0.733 and 0.727. The rule is not met.

## A5. Item 15: A-7 with a secret participant count (`reports/cia_v6_a7_fixed_denominator.md`)

P1's setting with noise `z C / N` (global DP) or `z C / (N d_t)` (metric privacy), `N` = 3 in both worlds; 160 worlds, all on the laptop, about 8.4 h. (The first version, of 2026-12-10, mixed P1's server-trained IN worlds with laptop OUT worlds; its numbers are replaced.)

| Configuration | Fixed denominator | P1 (count readable) | Noise-level-only attacker |
|---|---|---|---|
| global DP, `z = 0.01` | 0.845 [0.705, 0.985] | 1.000 | 0.500 |
| metric privacy, `z = 0.01` | 1.000 | 1.000 | 0.910 [0.804, 1.016] |
| global DP, `z = 0.024` | 0.780 [0.596, 0.964] | 0.973 | 0.500 |
| metric privacy, `z = 0.024` | 0.912 [0.831, 0.994] | 0.985 | 0.900 [0.811, 0.989] |

Metric privacy keeps its own channel through the distance factor. Accuracy moved (global DP at `z = 0.024`, OUT: 0.723 against 0.617).
Training on the laptop is deterministic (one IN world run twice is identical), so the laptop-server difference is systematic; P1 itself used one machine throughout.

## A5b. Item 16: A-7 with a secret count at matched accuracy (`reports/cia_v6_a7_matched.md`)

Item 15's setting; levels global DP at `z` = 0.01 and 0.024, metric privacy at `z` = 0.024 and 0.050 (44 pairs each; metric privacy at `z = 0.01` with 20); v5's matched-accuracy statistic at 97.5%; all worlds on the laptop; about 12.1 GPU-h (cap 12, stop 15).

| Target accuracy | Pairs | Metric privacy | Global DP | Difference | Reading |
|---|---|---|---|---|---|
| 0.690 (primary) | 44 | 0.907 | 0.875 | +0.031 [-0.057, +0.120] | inconclusive |
| 0.724 (IN and OUT pooled) | 44 | 0.912 | 0.878 | +0.035 [-0.051, +0.120] | inconclusive |
| 0.93 | 20 | 0.940 | 0.842 | +0.098 [-0.038, +0.235] | inconclusive |

Metric privacy at `z = 0.050` had collapsed rounds in 16 of 88 worlds (noise std counted as 0 for the noise-level attacker, as in v2 A2). Two runs stalled and were retrained.

## A6. Item 10: FEMNIST (`results/cia_v6/femnist/ESCALATION.md`, branch `feature/cia-v6-femnist`)

Measured 1.5 min per round and about 76 min per run with two runs at once (about 38 min of GPU wall-clock per run), so 224 runs project to about 142 GPU-h (cap 30, stop 37.5). Stopped after about 0.7 GPU-h;
no result. Options in the escalation: shrink the design (16 clients, 25 rounds), raise the cap, or drop the item.
Owner decisions 5 and 6 (2026-12-11): the smaller design, unless the faster loader makes the full design affordable. Timing (2026-12-12, `STATE.md`): 505 s for two full-design runs in parallel, 252.5 s per run, 24.7 GPU-h for 352 runs: **full design chosen** (cap 80, stop 87.5).

**Result** (`reports/cia_v6_a1_femnist.md`; 288 runs with the 2x fill-in by M2's rule, about 17.6 GPU-h, plus metric privacy at 0.5x by decision 7):

| Mechanism | 1x | 2x | 4x | 16x |
|---|---|---|---|---|
| Global DP, accuracy / AUC | 0.477 / 0.707 | 0.318 / 0.637 | 0.063 / 0.615 | 0.043 / 0.529 |
| Metric privacy, accuracy / AUC | 0.311 / 0.631 | 0.074 / 0.615 | 0.049 / 0.539 | 0.040 / 0.539 |

Metric privacy at 0.5x (decision 7, 32 runs, about 1.8 GPU-h): accuracy 0.467, AUC 0.700.

Matched: at 0.318, -0.003 [-0.016, +0.011], "equivalent within 0.03" (two-way bootstrap [-0.024, +0.017]; `d'` ratio 0.98; testable only with the 0.5x level); at 0.063, -0.033 [-0.064, -0.002] ("metric privacy leaks less" by the words; two-way bootstrap [-0.061, +0.006]; `d'` ratio 0.71; near-chance models).

## A7. Decisions, queue and cost

Owner decisions are in `research/cia_roadmap_v6/ROADMAP.md` Section 10 (1: approval; 2: v1.1 items 1-10; 3: items 11-14; 4: item 15; 5: item 16 and a smaller FEMNIST; 6: full FEMNIST if affordable; 7: FEMNIST metric privacy at 0.5x). GPU use in v6: set 3, item 6, item 9 (about 41 h), item 15 (about 8.4 h), item 16 (about 12.1 h) and FEMNIST (about 19.4 h in all, 1.8 of them for decision 7's 0.5x level).
Not authorized and not run: a second data-dependent mechanism (adaptive clipping), a record-level harm, a larger-model or longer-training study, LSMA beyond L1. The remaining cost of the full attack-paper set is in
`~/cia-laptop/v5/attack_paper_needs.md` (about 165-210 GPU-h).

# Part B: v2 to v5 (carried forward verbatim from `research/cia_roadmap_v5/RESULTS_HANDOFF.md`)


Results handoff for CIA roadmap v5 (package R3), written 2026-12-04 by Agent L. Cumulative: Part A adds every v5
result; Part B carries forward the v4 handoff (`research/cia_roadmap_v4/RESULTS_HANDOFF.md`, itself cumulative over
v2 and v3) verbatim. Every number is quoted from a committed report or analysis file; the headline numbers are checked
against their sources by `handoff/check_numbers.py` (`tables/handoff_v5_number_check.csv`: 323 of 323 match in this draft), which reads each v5
package branch with `git show` and re-runs v4's checks against `master`, where v4 is merged.

**Where the v5 work lives.** Agent L never merges into `master`. Package branches: `feature/cia-v5-lsma` (S0, S1; also
STATUS), `feature/cia-v5-attackers` (A0), `feature/cia-v5-gossip-screen` (V0), `feature/cia-v5-release-policy` (V1),
`feature/cia-v5-secret-submodels` (V2), `feature/cia-v5-dispersion-inflation` (X1), `feature/cia-v5-canary-audit`
(X2; based on X1's branch), `feature/cia-v5-lsma-cnn` (S2), `feature/cia-v5-premise` (S4), `feature/cia-v5-q3t`
(Q3-T), `docs/cia-paper-draft` (W1), `docs/cia-v5-handoff` (this file).

# Part A: v5

## A0. Summary of v5

1. **LSMA passes its head screen at one of two targets.** Label-stratified mean aggregation (per-class sums over noisy
   holder counts) leaks less than global DP at matched accuracy on the frozen head at 0.843: -0.101 [-0.136, -0.065]
   against global DP, -0.107 [-0.141, -0.072] against metric privacy, -0.069 [-0.106, -0.033] against the prior-neutral
   update and -0.088 [-0.122, -0.053] against the fixed-denominator control (`R = 64`, strongest of four attackers).
   At 0.714 it does not (+0.015 [-0.030, +0.059] against global DP); 0.900 is outside its curve. The `R = 32` reading
   agrees at 0.843 and disagrees at 0.714 (reported, not escalated; decision 2(b)).
2. **LSMA does not train the EuroSAT CNN (S2)**: both client variants stay near chance accuracy (mean final 0.114
   and 0.113 at `r` = 0.003092, 0.151 and 0.139 with no server noise; no run above 0.281 at any round), so G-S2 is
   not testable. Decision 4 closes S2 as a negative result: LSMA's claim is limited to fixed features
   (S1); S3 and S4 part (ii) do not run. The warm-start pilot (accuracy only; global DP for 10 rounds, then LSMA) also
   fails: final accuracy 0.136 (`r` = 0) and 0.144 (`r` = 0.003092), after 0.589 and 0.535 at the switch; LSMA does
   not keep learning.
3. **Release policy (V1): hiding intermediate models helps global DP and metric privacy equally**, so it changes no
   comparison: the final-only view cuts matched AUC by -0.095 [-0.138, -0.053] (global DP) and -0.105 [-0.142,
   -0.067] (metric privacy) at 0.740, the composite only -0.022 [-0.065, +0.020]. A-3 holds in every view.
4. **Secret submodels (V2) fail** their gate: at most -0.033 [-0.054, -0.013] below global DP (d = 4 at 0.714), and
   more leakage than global DP when the assignment is known.
5. **Dispersion inflation (X1)** is a working active attack on metric privacy's calibration: on the head one inflating
   participant cuts the noise 4-5x and lifts AUC from 0.631 to 0.810 at mu 2, though at matched accuracy it only moves
   metric privacy along global DP's curve; inflating in alternate rounds is worse than global DP at matched accuracy
   (+0.099 [+0.051, +0.148] at 0.843). Both repairs neutralize it. On the EuroSAT CNN (Section A6) it cuts the noise to 15-18% and lifts AUC to 0.719,
   vanilla's level (0.723), although the pre-registered "removed" rule is not met at `R = 32`; repair (a) holds.
6. **Attackers (A0)**: no new attacker changes A-3; two label-channel attackers from the literature do not beat the
   label-matched surrogate under noise.
7. **Canary audit (X2)**: the canary estimator recovers global DP's formal `mu` within 9%; metric privacy's empirical
   `mu` is close to global DP's at matched accuracy (33.6 against 37.5 at 0.660, within resolution). Both are far
   from a meaningful guarantee on this design.
8. **Gossip (V0)** exposes clients more than central DP at matched accuracy under heterogeneous data (closed as a
   discussion point, decision 2(c)).
9. **Feature skew moves part of the signal outside the label mix (S4 part (i))**: on vanilla EuroSAT with a fixed
   per-client feature transform, the label-matched surrogate attacker falls -0.051 [-0.078, -0.025] below the
   real-shadow attacker (0.699 against 0.750), against -0.009 [-0.028, +0.009] without the transform. LSMA's claim is
   limited to label-skew-dominated settings.
10. **Q3-T: the Gaussian model's 100-round blind prediction holds (G-Q3 confirmed).** On the composite at 100 rounds
   the best blind attacker reaches 0.537 [0.492, 0.581] and 0.534 [0.501, 0.567] (model 0.562 and 0.549; v4's
   prediction 0.571 and 0.547), both inside; the known-schedule attacker reaches 0.885 and 0.852. Accuracy at 100
   rounds is 0.841 and 0.798.

## A1. Measurement in v5

ROADMAP Section 2 (binding): matched-accuracy differences with the pair jackknife at 97.5%; TPR at 1% and 5% FPR;
`d'` ratios only where the reference AUC is at least 0.55; a vanilla attacker check (AUC at least 0.65) before any
gate; rare-class targets as their own row (none in the head panel: fewest holders of a class 22); a published number
reproduced to 3 decimals before new analysis (P5 global DP mu 2: 0.639; P3 metric privacy 1x: 0.706; Q1 +0.008
[-0.010, +0.027] at 0.740). T-C (active participant) numbers stand apart from every passive gate.

## A2. LSMA (S0, S1; `reports/cia_v5_s1_lsma_head.md`)

Frozen head, P5's design extended to `R = 64` (two balanced complementary-pair blocks). Vanilla check 0.926.

| Target | Comparison | `R = 64` | `R = 32` (block 1) |
|---|---|---|---|
| 0.843 | LSMA - global DP | -0.101 [-0.136, -0.065] | -0.112 [-0.165, -0.059] |
| 0.843 | LSMA - metric privacy | -0.107 [-0.141, -0.072] | -0.120 [-0.172, -0.068] |
| 0.843 | LSMA - prior-neutral | -0.069 [-0.106, -0.033] | -0.077 [-0.135, -0.018] |
| 0.843 | LSMA - control | -0.088 [-0.122, -0.053] | -0.076 [-0.134, -0.019] |
| 0.714 | LSMA - global DP | +0.015 [-0.030, +0.059] | -0.055 [-0.109, -0.001] |
| 0.714 | LSMA - control | +0.042 [+0.013, +0.072] | -0.012 [-0.075, +0.052] |

G-S1 passes at 0.843 (strongest attacker: the standard 2d; LSMA AUC 0.537 against global DP's 0.638) and fails at
0.714 (strongest: the sample-size attacker 2c). Diagnostics (reported, not gated): exact counts leak about as much as
noisy counts at 0.843, so the protection is the per-class normalization, not the count noise; a class-relative attacker
finds no residual leakage. LSMA's formal guarantee is weak (worst-case mu 6.34 at the `z` for mu 2).

## A3. Release policy (V1; `reports/cia_v5_v1_release_policy.md`)

Rescoring committed every-round EuroSAT runs with the attacker restricted to a release view:

| Comparison at 0.740 | Final only | All 51 checkpoints |
|---|---|---|
| Metric privacy - global DP | -0.001 [-0.020, +0.019] | +0.008 [-0.010, +0.027] |
| Composite (T-A) - metric privacy | -0.078 [-0.129, -0.027] | -0.160 [-0.213, -0.107] |
| Composite (T-B) - metric privacy | | +0.069 [+0.019, +0.118] |

Final-only minus all 51, per mechanism: global DP -0.095 [-0.138, -0.053], metric privacy -0.105 [-0.142, -0.067],
composite -0.022 [-0.065, +0.020]. The no-gate rule (a cut of at least 0.05 for every mechanism) fails on the
composite, so no hidden-model track is proposed.

## A4. Secret submodels (V2; `reports/cia_v5_v2_secret_submodels.md`)

Frozen head, P5's design, `d` in {2, 4} blocks of a public partition, each client updating one secret block per round.

| Target | d | V2 - global DP | V2 - metric privacy | T-B: V2 known - global DP |
|---|---|---|---|---|
| 0.843 | 2 | +0.009 [-0.010, +0.027] | +0.001 [-0.012, +0.014] | +0.065 [+0.030, +0.100] |
| 0.714 | 2 | -0.006 [-0.017, +0.005] | -0.001 [-0.010, +0.009] | +0.039 [-0.015, +0.092] |
| 0.843 | 4 | -0.004 [-0.034, +0.026] | -0.012 [-0.037, +0.013] | +0.153 [+0.105, +0.201] |
| 0.714 | 4 | -0.033 [-0.054, -0.013] | -0.028 [-0.047, -0.009] | +0.105 [+0.043, +0.166] |

G-V2 fails (testable at every target; the standard attacker is strongest, the decoding attacker weaker). Closed.

## A5. Dispersion inflation, frozen head (X1; `results/cia_v5/dispersion_inflation/head_analysis.json`)

P5's design; one non-candidate participant inflates its update by `lambda = 10` (T-C).

| mu | Metric privacy: AUC, accuracy | Inflating every round | Alternate rounds | Repair (a), attacked | Repair (b), attacked |
|---|---|---|---|---|---|
| 2 | 0.631, 0.830 | 0.810, 0.916 | 0.747, 0.854 | 0.592, 0.740 | 0.560, 0.736 |
| 4 | 0.708, 0.888 | 0.865, 0.920 | 0.802, 0.899 | 0.665, 0.864 | 0.633, 0.839 |

Outcome rule ("configured protection removed": attacked AUC within 0.02 of vanilla, 0.921): not met at any level. At
matched accuracy against global DP: inflating every round +0.024 [-0.001, +0.050] at 0.843; alternate rounds +0.099
[+0.051, +0.148] at 0.843 and +0.083 [+0.038, +0.128] at 0.714; repair (a) attacked +0.012 [+0.001, +0.023]; repair
(b) attacked +0.004 [-0.046, +0.054]. X1-0's first-order prediction reproduced unattacked metric privacy on EuroSAT
(predicted AUC 0.703 and 0.678 against observed 0.706 and 0.679).

## A6. Dispersion inflation, EuroSAT (X1) and canary audit (X2)

**X1, EuroSAT stage** (`reports/cia_v5_x1_dispersion_inflation.md`, `eurosat_analysis.json`). P3's design, `lambda =
10`, one attacker, same seeds as the committed unattacked runs; 11 checkpoints, 97.5%. Vanilla 0.803 / 0.723
(accuracy / AUC).

| Config | Accuracy | AUC | Noise / unattacked | Attacked - vanilla |
|---|---|---|---|---|
| Metric privacy 2x (unattacked 0.678 / 0.679) | 0.794 | 0.719 | 0.15 | -0.005 [-0.026, +0.016] |
| Metric privacy 4x (unattacked 0.606 / 0.685) | 0.783 | 0.719 | 0.18 | -0.005 [-0.031, +0.022] |
| Repair (a) 4x | 0.676 | 0.671 | 0.58 | -0.052 [-0.086, -0.018] |

The outcome rule (interval above -0.02) is not met: the estimates sit at vanilla but the intervals are too wide at
`R = 32`. The matched comparison with global DP at 0.740 and 0.660 is not testable (attacked accuracy 0.783-0.794).
Global DP 1x on the same design gives 0.785 / 0.720, so the attacked runs land on global DP's curve near vanilla.

**X2, canary audit** (`reports/cia_v5_x2_canary_audit.md`, `analysis.json`). P3's design, three seeds, `k = 100`
observed and 200 unobserved canaries, epsilon at `delta = 1e-5`. Validation: the all-iterates estimate on global DP is
0.91, 0.97 and 0.99 of the formal `mu` (142.9, 71.5, 35.7) at 1x, 2x and 4x, so the estimator is not blind.

| At matched accuracy (all-iterates `mu_hat`) | Global DP | Metric privacy | Canaries in `d_t` |
|---|---|---|---|
| 0.740 | 90.8 | not testable | 83.0 |
| 0.660 | 37.5 | 33.6 | 33.4 |

At a fixed noise ratio, counting the canaries in `d_t` raises the estimate (1x: 79.0 to 91.0) by lowering the noise;
at matched accuracy it does not change it. No gate.

## A7. Attackers (A0; `reports/cia_v5_a0_attackers.md`)

- Alignment plus loss: +0.015 [-0.021, +0.050] over loss alone; not added.
- Class-resolved loss attacker: equal to the standard one on both mechanisms (A-3 stands); joins the suite.
- Power: `R = 32` is not readable for a true 0.05 effect (power 0.72 head, 0.44 CNN); `R = 64` is (0.98, 0.83).
- Item 5, literature attackers on the head (adapted; papers not read in full): the weight-norm attacker reaches 0.747
  on vanilla and beats the label-matched surrogate there (+0.052 [+0.016, +0.088]) but falls below it under noise
  (global DP mu 2: -0.105 [-0.172, -0.039]); the virtual-client attacker reaches 0.709 and never beats it. Neither
  joins.

## A8. Gossip (V0; `reports/cia_v5_v0_gossip.md`)

Analytic linear-Gaussian screen. In the primary (heterogeneous) setting the only graph that reaches central DP's
accuracy (exponential) raises the median distant target's AUC from 0.721 to 1.000; neighbours are exposed in every
testable case. With homogeneous data the ring would pass (0.507). Closed as a paper discussion point (decision 2(c)).

## A9. Decisions and queue

Owner decision 3 (2026-12-04 evening) answered the escalations: S2 runs at `R = 32` on P3's design with the committed
references (cap 65), with a fixed extension to `R = 64` if G-S2 does not pass but LSMA is at least 0.03 below both
references at a gated target; S4 part (i) runs on EuroSAT (cap 10), part (ii) only if G-S2 passes; Q3-T runs the
composite only (cap 25); V2's close is acknowledged. GPU order: X1's EuroSAT stage, X2, S2, S4 part (i), Q3-T
(chained on the laptop). Their results are added here as they land.

**S2 (2026-12-05 evening): escalated, G-S2 not testable.** The pilot showed both LSMA variants at chance accuracy on
the EuroSAT CNN (class-sliced 0.116 and one-step 0.111-0.116 at round 50, at `r` = 0.003092), against 0.75 for global
DP at the same noise. A one-round CPU check traces it to the class-sliced release: single-class local training gives
updates without contrastive signal that cancel when averaged over classes. Details and options:
`results/cia_v5/lsma_cnn/ESCALATION.md` (branch `feature/cia-v5-lsma-cnn`).

**Decision 4 (2026-12-05 evening).** (a) S2 closes as a negative result for the paper's defenses section; S3 and S4
part (ii) do not run. (b) A warm-start pilot is pre-authorized (cap 4 GPU-h, accuracy only, 4 replicates, `r` = 0 and
0.003092): global DP for the first 10 rounds, then LSMA to round 50; reading: final accuracy at least 0.70 and whether
LSMA keeps learning after the switch. Any follow-up screen is a new owner decision. (c) It runs after S4 part (i) and
Q3-T. Protocol: `results/cia_v5/lsma_cnn/warm_start/STATE.md` (branch `feature/cia-v5-lsma-cnn`).

**S2 closed (2026-12-05).** The pilot completed (16 of 16 runs); closing report `reports/cia_v5_s2_lsma_cnn.md`
(branch `feature/cia-v5-lsma-cnn`). The warm-start pilot ran 2026-12-06 (8 runs, about 1.75 GPU-h, cap 4): final
accuracy 0.136 and 0.144, below the 0.70 reading, and no learning after the switch (section "Warm-start pilot" of the
report). No follow-up screen was run.

**S4 part (i) done (2026-12-06).** 32 vanilla runs on the feature-skewed EuroSAT partition (about 7 GPU-h, cap 10),
vanilla validation 0.750; results in summary item 9. Report `reports/cia_v5_s4_premise.md` (branch
`feature/cia-v5-premise`). Part (ii) not run (decision 4(a)).

**Q3-T done (2026-12-06).** 64 composite runs at 100 rounds (about 11.5 GPU-h, cap 25); G-Q3 confirmed (summary item
10). Report `reports/cia_v5_q3t.md` (branch `feature/cia-v5-q3t`).

**Decision 5 (2026-12-05 evening).** (a) X1 and X2 enter the audit paper draft now: Section 8 of
`research/cia_paper_draft/PAPER.md` (branch `docs/cia-paper-draft`), the active attacker under T-C kept apart from the
passive results, its two repairs and the canary audit; done 2026-12-05, number checker passing. (b) A standalone attack
paper is deferred until the queue and the warm-start pilot finish; what it would still need, with GPU-h estimates, is
listed in Agent L's closing summary. Nothing runs for it.

# Part B: v2 to v4 (carried forward verbatim from `research/cia_roadmap_v4/RESULTS_HANDOFF.md`)

# Research findings: client inference against metric privacy in federated learning (v2 to v4)

Results handoff for CIA roadmap v4 (package R2), written 2026-12-03 by Agent L. Every package of the v4 roadmap has
reached its gate and been closed by the owner (ROADMAP Section 10 decisions 4, 6, 7, 12, 13, 15), including the later
noise-channel packages Q7-0 and Q7 (decisions 13-15; updated 2026-12-04). It is cumulative: it carries forward the v3 handoff (`research/cia_roadmap_v3/RESULTS_HANDOFF.md`, itself cumulative over
v2) and adds every v4 result.

**Purpose.** A self-contained input for planning what comes after v4. Every number is quoted from a committed report or
analysis file (Section 10); the headline numbers are checked against their sources by `handoff/check_numbers.py`
(`tables/handoff_v4_number_check.csv`: 114 of 114 match at the quoted precision, read from each package branch
with `git show`). Nothing here is new; where this document goes beyond the reports (Section 9),
it says so.

**Where the v4 work lives.** Agent L never merges into `master` (ROADMAP Section 7). Each package's code, data and
report are on its branch: `feature/cia-v4-every-round` (Q1; also STATUS and the ROADMAP decisions),
`feature/cia-v4-paper` (Q2), `feature/cia-v4-sampling` (Q3), `feature/cia-v4-label-channel` (Q4),
`feature/cia-v4-personalization` (Q5), `feature/cia-v4-cohort` (Q6a-0); the noise-channel memo is on
`docs/cia-v4-proposals` and its pilot on `feature/cia-v4-noise-channel` (Q7-0).

## 0. Summary

A published federated-learning (FL) defense, "metric privacy" (Sáinz-Pardo Díaz et al., *Knowledge-Based Systems*
343:115993, 2026), scales server-side Gaussian noise by the maximum pairwise distance between client models. It
reports better accuracy than global differential privacy (DP) and protection against client inference attacks (CIA)
comparable to it. This project audited both claims, then searched for attacks and defenses that change the picture.

**What holds (the audit), now including v4:**
1. **At matched accuracy, metric privacy leaks like global DP, in three settings and with every round observed.**
   EuroSAT at 0.740: -0.000 [-0.019, 0.018] with the standard attacker, +0.008 [-0.010, +0.027] with an every-round
   attacker on both mechanisms (Q1). At 0.660 the every-round attacker finds it at most about 0.03 AUC leakier (+0.015
   [+0.000, +0.030]), at the edge of the design's resolution. CIFAR-10 and the frozen-feature head are equivalent
   (v3). `d'` ratios over all testable cells: 0.93-1.09.
2. **The paper's protection claim fails in its own setting** (v3, A-7): calibrated AUC 0.973-1.000 under both
   mechanisms; the paper's statistic is a single draw.

**What does not hold (defenses), now including v4:**
3. **Client subsampling protects only while the schedule is secret.** Under T-A (secret schedule) the composite leaks
   about 0.10-0.13 AUC less than metric privacy on EuroSAT, against every schedule-blind attacker tried, including one
   that decodes each round's cohort label mix (Q6a-0, bounded). Under T-B (schedule known) it leaks more (+0.097
   [+0.042, +0.151]). It does not replicate on CIFAR-10 and gives nothing in the formal regime.
4. **Hiding the label mix does not beat global DP** (Q4): the prior-neutral update is -0.032 [-0.079, +0.015] at 0.843
   and +0.007 [-0.028, +0.043] at 0.714 on the frozen head; which classes a client has stays visible.
5. **Personalization (body-only release) could not be evaluated** (Q5): no attacker built here reaches a client through
   a released body without the client's head (body update alignment 0.521 on vanilla runs where the full-model
   attacker reaches 0.703).

6. **A-3 extends to 8-client federations** (Q7): at matched accuracy metric privacy is no different from global DP
   (+0.012 [-0.029, +0.053] at 0.614, +0.000 [-0.039, +0.039] at 0.660, combined loss and noise attacker); the loss
   attacker alone is equivalent within +-0.03. Its noise level is readable for the largest clients but adds nothing.

**New attacks tried in v4:** the every-round attacker raises every mechanism by about 0.01-0.04 AUC but not the
difference between them (Q1); the cohort-decoding attack is bounded (realized per-round `d'` 0.495 against 0.8
needed; adds nothing over a blind attacker, Q6a-0); update alignment matches the loss attacker on full models (0.703
against 0.702) but fails through a public probe head (Q5).

**Paper form** (v4 decision 1, approved 2026-11-28): an audit paper with a "what does and does not beat it" section;
no new-mechanism claim. v4's results support that form and add no positive defense.

## 1. Setting

Sections 1.1-1.4 of the v3 handoff are unchanged (mechanisms, threat model, measurement standard v2/v3, data and
models). v4 adds:

### 1.1 Threat models for sampling mechanisms (v4 decision 2)

- **T-A, curious participant, secret schedule.** Sees every released global model and holds the target's shadow
  sample (10% of its records); the server samples privately.
- **T-B, schedule-knowing.** As T-A, plus the target's participation schedule (server, colluder, or a protocol that
  reveals participation). v3 decision 8 stays true for T-B.

### 1.2 Measurement standard v4 (ROADMAP Section 2)

- A1's matched statistic, pair jackknife at 97.5% (gated), two-way bootstrap alongside; "beats" unchanged (at least
  0.05 lower, interval below 0, `R = 32`).
- **`d'` ratio** `d'(mechanism) / d'(reference)` with `d' = sqrt(2) Phi^-1(AUC)`, quoted only where the reference AUC
  is at least 0.55.
- **TPR at 1% and 5% FPR** as matched differences; with about 512 OUT trials per configuration, 1% FPR rests on about
  5 false positives: reported, not interpreted.
- Intervals near AUC 1 by a clipped pair bootstrap (A-7).
- Every claim names its attacker and threat model; personalized mechanisms are compared in personalized-accuracy space.

### 1.3 Programme history

| Stage | Dates | Content |
|---|---|---|
| Reproduction | 2026-08 | Flower/PyTorch reproduction of the paper's mechanism |
| Earlier CIA programme | to 2026-10-16 | Side channel, local-training defenses, theory (`research/cia_review_2026-10/SYNTHESIS.md`) |
| Client-specific noise direction | closed 2026-10-09 | Noise shapes, densities, influence-directed noise: no gain |
| Roadmap v2 | 2026-10-17 to 2026-10-30 | Measurement rebuilt (M0-M2), audit (A1, A2), defenses (B1, B4, B5, C1), Alzheimer |
| Roadmap v3 | 2026-10-30 to 2026-11-09 | Paper's setting (P1), CIFAR-10 (P2), robustness (P3), formal regime (P5), label-channel memo (P6) |
| Roadmap v4 | 2026-11-28 to 2026-12-03 | Zero-GPU diagnostics (Z1-Z3), every-round A-3 (Q1), paper tables (Q2), sampling write-up (Q3), label-channel screen (Q4), personalization (Q5), cohort decoding (Q6a-0) |

## 2. Audit findings

A-1, A-2, A-5, A-6 and A-7 are unchanged from the v3 handoff (Section 2 there); A-2 and A-7 are rebuilt under
measurement standard v4 in `reports/cia_v4_paper_tables.md` (Sections 5-6) with no change of conclusion (the clipped
bootstrap only removes A-7's upper bounds above 1).

### A-3. At matched accuracy, metric privacy leaks like global DP (central result; updated)

Metric privacy minus global DP, pair jackknife 97.5% (`reports/cia_v4_paper_tables.md` Section 3):

| Setting | Attacker | Target | Difference [97.5%] | `d'` ratio | Outcome | Source |
|---|---|---|---|---|---|---|
| EuroSAT | standard, 11 checkpoints | 0.740 | -0.000 [-0.019, +0.018] | 1.00 | equivalent | v2 A1 |
| EuroSAT | standard, 11 checkpoints | 0.660 | +0.015 [-0.016, +0.045] | 1.09 | no detectable difference | v2 A1 |
| **EuroSAT** | **every round, 51, both** | **0.740** | **+0.008 [-0.010, +0.027]** | 1.04 | **equivalent** | v4 Q1 |
| **EuroSAT** | **every round, 51, both** | **0.660** | **+0.015 [+0.000, +0.030]** | 1.09 | **"different" (edges within 0.001)** | v4 Q1 |
| EuroSAT, Q1 runs | standard, 11 checkpoints | 0.740 / 0.660 | +0.002 [-0.018, +0.022] / +0.010 [-0.023, +0.043] | 1.01 / 1.06 | equivalent / no detectable difference | v4 Q1 |
| CIFAR-10 | standard | 0.547 | -0.002 [-0.008, +0.005] | 0.98 | equivalent | v3 P2 |
| CIFAR-10 | standard | 0.319 | -0.004 | - | not testable | v3 P2 |
| Frozen head, 48 clients | standard | 0.843 / 0.714 | +0.008 [-0.001, +0.017] / -0.005 [-0.015, +0.004] | 1.06 / 0.93 | equivalent | v3 P5 |
| Frozen head, 480 pseudo-clients | standard | 0.910 | -0.004 [-0.043, +0.035] | - | no detectable difference | v3 P5 |

- **A-3 text for the paper (owner, v4 decision 4):** "With every round observed, metric privacy matches global DP at
  0.740 (+0.008 [-0.010, +0.027]); at 0.660 it is at most about 0.03 AUC leakier (+0.015 [+0.000, +0.030]), a
  difference at the edge of the design's resolution; under the 11-checkpoint attacker there is no detectable difference
  at either target."
- At 0.660 Q1's interval ends are +0.0003 and +0.0303: it excludes 0 and leaves [-0.03, +0.03] by less than 0.001
  each. The two-way bootstrap ([-0.010, +0.042]) and the 11-checkpoint attacker contain 0.
- Every round raises both mechanisms by similar amounts (gain 51 minus 11 per configuration: +0.007 to +0.041).
  Pairing a 51-checkpoint attacker on one mechanism with an 11-checkpoint attacker on the other overstates the gap
  (+0.044 [+0.004, +0.083] at 0.660).
- Frozen head at 480 clients, 0.921: +0.239 [-0.137, +0.615] with global DP at chance (0.505): uninformative.
- Private median on EuroSAT: no detectable difference (v3).

### A-4. Metric privacy's noise level is a side channel in small federations (updated)

Unchanged from v3 (3-8 clients: blind noise-level attacker 0.838 [0.779, 0.902]; two small Alzheimer federations 1.000
and 0.875; the strong claim failed its gate). **v4, exploratory:** on Q1's committed metric-privacy runs (32 active
clients), an attacker given the true per-round noise level is at chance (0.46-0.52), and adding it to the loss
attacker changes nothing (`reports/cia_v4_paper_tables.md` Section 7). The channel is a small-cohort effect.

**v4 Q7-0 and Q7, 8 active clients (EuroSAT, M2's regime, `R = 32`; `reports/cia_v4_q7_0_noise_channel.md`).** A
participant reads metric privacy's noise level exactly from the released updates (blind 0.669 against oracle 0.668,
top decile). Alone it separates the largest clients' worlds (top decile 0.669 at 1x; against global DP's update size
0.544-0.572 at matched accuracy), but the shifts go both ways (+3.2% to -4.2%), and combined with the loss attacker it
adds nothing at matched accuracy:

| Target | Combined (gated) | Loss only | Noise only, top decile |
|---|---|---|---|
| 0.614 | +0.012 [-0.029, +0.053] | +0.009 [-0.004, +0.023] | +0.117 [-0.153, +0.387] |
| 0.660 | +0.000 [-0.039, +0.039] | +0.007 [-0.008, +0.022] | +0.096 [-0.199, +0.391] |

Reading "no detectable difference" (decision 15 closed the direction). Metric privacy minus global DP, block
jackknife 97.5% (the 8-IN design has no complementary pairs). The memo's counterfactual estimate (0.72-0.76 at 6-8
clients) was close for the noise channel alone but did not carry to leakage at matched accuracy.

## 3. Defense findings

D-1, D-2, D-5 and D-6 are unchanged from the v3 handoff.

### D-3 and D-4. Client subsampling and the composite, per threat model (v4 Q3, Z1, Q6a-0)

Composite (subsampling at `q = 0.25` with logit adjustment) minus metric privacy on EuroSAT at 0.740 (Q3 write-up
Section 3; `ANALYSIS.md` Z1):

| Attacker on the composite | Threat | Composite AUC (two levels) | Difference [97.5%] |
|---|---|---|---|
| Standard, 11 checkpoints | T-A | 0.582 / 0.578 | -0.122 [-0.158, -0.086] |
| All 51 rounds, no schedule | T-A | 0.600 / 0.556 | -0.132 [-0.186, -0.079] |
| Best blind (mixture LR at the true shift) + 11 | T-A | 0.583 / 0.591 | -0.113 [-0.151, -0.075] |
| Sampling-aware, 5-round windows | T-B | 0.630 / 0.640 | -0.065 [-0.120, -0.009] |
| **Every round, schedule known** | **T-B** | **0.820 / 0.788** | **+0.097 [+0.042, +0.151]** |

(This table re-scores P3's every-round runs; C1's published standard-attacker contrast on its own runs is -0.095
[-0.137, -0.053] at 0.740 and -0.108 [-0.163, -0.053] at 0.660, `d'` ratios 0.51 and 0.39.)

- **Why blind attackers fail (Z1).** In a sampled round the target's centred shadow-loss drop is +0.329 SD (+0.267 at
  the higher noise); in an unsampled IN round -0.109 (-0.088); OUT rounds -0.001. A known schedule adds about `Tq`
  aligned contrasts; without it only a mixture's extra variance is visible. A two-parameter Gaussian model predicts
  0.828 / 0.779 with the schedule (observed 0.820 / 0.788) and 0.551 / 0.533 blind (observed 0.52-0.55), and that blind
  inference grows with training length (0.571 at 100 rounds, 0.656 at 500, 0.715 at 1,000 at `r` 0.000773): an
  extrapolation; v5's Q3-T tested the 100-round value and it holds (summary item 10), the 500- and 1,000-round values
  remain untested.
- **Cohort decoding is bounded (Q6a-0, frozen head, `ss-mu4`).** Decoding the cohort's label mix from per-class probe
  losses gives a median realized per-round `d'` of 0.495 (gate 0.8; 0.605 without noise; 1.20 if the histogram were
  observed). The decoded schedule adds nothing: 0.594 [0.557, 0.630] against the blind attacker's 0.592 [0.558,
  0.627]; the known schedule gives 0.693 [0.661, 0.726].
- **CIFAR-10 (v3 P2): does not replicate.** Every interval is below 0 but the 0.05 bar is met once (standard attacker
  at 0.319, -0.055 [-0.086, -0.025]); at 0.547 -0.017 [-0.027, -0.007]; sampling-aware -0.007 and -0.040. Not only a
  ceiling effect: `d'` ratios 0.86 and 0.77 against 0.51 and 0.39 on EuroSAT (Z3).
- **Frozen head, 48 clients (v3 P5, v4 columns):** subsampling minus metric privacy +0.073 [+0.043, +0.102] at 0.843
  and -0.001 [-0.042, +0.039] at 0.714 (T-A); +0.134 and +0.096 under T-B.
- **Statement for the paper (Q3 write-up Section 5):** "Client subsampling's protection is conditional on a secret
  sampling schedule. On EuroSAT, against loss-trajectory attackers that do not know the schedule, including attackers
  that watch every round and one that decodes each round's cohort label mix, the composite leaks 0.11-0.13 AUC less
  than metric privacy at matched accuracy. An attacker who knows the schedule reverses this (+0.097 [0.042, 0.151]).
  The advantage does not replicate on CIFAR-10 at the 0.05 bar (-0.017 [-0.027, -0.007] at 0.547 under the standard
  attacker), and on a frozen-feature head with a meaningful guarantee subsampling is no better than global DP (-0.007
  [-0.050, 0.036] at 0.714) and worse with the schedule (+0.090 [0.040, 0.140])."

### D-7. The prior-neutral update does not beat global DP (v4 Q4; frozen head)

P6's label-channel defense (each client trains on a fixed class-balanced subset of the classes whose once-noised count
passes a threshold) against global DP, LDPM, a data-minimization arm (DM), RR-Label and logit adjustment (LA), at P5's
targets; 992 runs (`reports/cia_v4_q4_label_channel.md`).

| Target | PN - GDP | PN - DM | Presence-only - shadow attacker on PN |
|---|---|---|---|
| 0.843 | -0.032 [-0.079, +0.015] | -0.049 [-0.113, +0.015] | -0.026 [-0.077, +0.025]: **presence channel open** |
| 0.714 | +0.007 [-0.028, +0.043] | -0.003 [-0.045, +0.039] | -0.067 [-0.122, -0.012] |

- **Gate: not testable**, because LDPM at the matched label guarantee reaches only 0.129-0.338 accuracy at the DP
  levels (0.597 noise-free); condition 1 fails at both targets anyway.
- The label-mix surrogate equals the shadow attacker on PN: what remains is label-set and label-mix information.
- Data minimization alone does not reduce leakage (DM - GDP +0.017 / +0.011).
- **Logit adjustment** is the only arm with an interval below 0 at both targets: -0.038 [-0.055, -0.022] at 0.843 and
  -0.038 [-0.059, -0.017] at 0.714, short of the 0.05 bar.
- Decision 7: the label-channel direction closes; the CNN stage does not open.

### D-8. Personalization (FedRep, body-only release): not measurable with the attackers built (v4 Q5)

EuroSAT in M2's regime; the head (last linear layer) stays local, only the body is released
(`reports/cia_v4_q5_personalization.md`).

| Runs | Attacker on the released body | AUC [97.5%] |
|---|---|---|
| Personalized, 8 replicates | body probe, 51 checkpoints (pilot gate) | 0.470 [0.396, 0.544] |
| Vanilla, same 8 replicates (control) | body probe / full-model standard | 0.505 [0.320, 0.689] / 0.663 [0.580, 0.747] |
| Vanilla, 16 replicates (Section 7) | body update alignment (V) / full-model loss / full-model alignment | 0.521 [0.489, 0.554] / 0.702 [0.655, 0.750] / 0.703 [0.626, 0.780] |
| Personalized, 16 replicates | body update alignment / label-mix alignment | 0.507 [0.449, 0.565] / 0.558 [0.515, 0.601] |

- Readings in order: "no leakage to defend", "probe attacker too weak", "body attacker still too weak". Paired effect of
  personalization on body alignment: -0.014 [-0.098, +0.070].
- On the full model, update alignment over all 50 rounds is as strong as the loss attacker (0.703 against 0.702); every
  5th round alone it is at chance (0.501). Through a public probe head on the body it is at chance: a participant
  without the clients' heads has, so far, no attacker on a released body.
- Personalized accuracy 0.894 (lowest client 0.738) against vanilla's 0.802 (lowest client 0.596).
- Whether body-only release is a defense stays unmeasured; decision 12 closed Q5.

## 4. Formal regime (v2 B4, v3 P5, v4 Q4 and Q6a-0)

Unchanged from v3: the full CNN allows no non-vacuous client-level guarantee; on the frozen-feature head global DP at
`mu = 2` still lets the attacker reach 0.639 [0.598, 0.680] at the real 48 clients and is at chance at 480
pseudo-clients; metric privacy equals global DP there; subsampling gives no advantage. v4 adds two negative results in
this regime: the prior-neutral update (D-7) and the bounded cohort decoder (D-3/D-4). P5's numbers reproduce on the
laptop (shadow losses within 7.3e-5 and 4.8e-5; one run per package one test record off, accepted as a tolerance in Q6a-0
Amendment 1).

## 5. Measurement findings (v3 P3, v4)

Carried from v3: the IN count barely matters at a fixed active count; absolute AUC depends on `R` (about +0.035 at
`R = 64`); randomized inclusion is a relative instrument (v3 decision 9). v4 adds:

- **The `d'` scale (Z3).** A-3's equivalence holds on it (ratios 0.93-1.09); the composite's effect on CIFAR-10 is
  genuinely weaker (0.86, 0.77 against 0.51, 0.39 on EuroSAT).
- **Every round adds leakage under full participation too.** Metric privacy at 51 against 11 checkpoints on the same
  runs: +0.025 [-0.000, +0.051] at 1x and +0.041 [+0.014, +0.068] at 2x (Z2); global DP +0.007 to +0.029 (Q1).
- **Low FPR agrees with AUC** where it can be read (known-schedule composite TPR at 1% FPR 0.135 / 0.096; metric
  privacy 0.033-0.059; blind composite 0.020-0.031), but rests on about 5 false positives.
- **Fewer replicates lower the absolute AUC.** M2's vanilla runs restricted to 8 replicates give 0.647 [0.516, 0.778]
  against 0.723 at `R = 32` (Q5). At 4 replicates the calibrated attacker's pooled covariance has no degrees of freedom.
- **Runs are not bit-identical across GPUs.** Q1's laptop runs differ from M2's compute-server runs on the same seeds
  (shadow-loss differences up to 0.28-0.48 at the 11 checkpoints) but agree within 0.004 AUC and 0.002 accuracy;
  Q1's metric-privacy curve mixes machines.
- **Correlated noise is not a candidate (Z3, analytic).** Under full participation DP-FTRL factorizations need
  1.01-1.59x DP-FedAvg's noise to match model error at 50 rounds, and the measured client signal persists across
  rounds (lag-1 autocorrelation of the drop gap -0.50 / -0.52, level offset built early), the case where correlated
  noise leaks more at matched accuracy.

## 6. Novelty status (`NOVELTY_REFRESH.md`, 2026-11-28)

| # | Question | Verdict |
|---|---|---|
| N1 | Metric privacy audited since 2026-10-30? | **Not found** (3 citing works, none evaluates it) |
| N2 | Single-draw problem of a pooled-checkpoint AUC (A-7) | Partial (Aerni 2024, Carlini 2022 set the principle) |
| N3 | Schedule-aware reversal of subsampling and its dependence on secrecy | Partial: the principle is known; the matched-accuracy reversal and the measured blind/known gap were not found |
| N4 | Correlated-noise mechanisms against CIA at matched accuracy | Mechanism published; evaluation not found |
| N5 | Personalization as a CIA defense | Partial (Bietti 2022; Ma 2026 infers label distributions from the shared part) |
| N6 | Client-level knowledge transfer (FL-PATE) against CIA | Mechanism published; evaluation not found |
| N7 | New label-distribution defenses | Baselines unchanged (LDPM, RR-Label) |
| N8 | New FL membership defenses a reviewer would cite | Related, record-level (CoFedMID 2026; Kokin 2026) |

Not re-run after 2026-11-28. The cohort-decoding attack's literature hits are in `tables/cohort_novelty_hits.csv`.

## 7. Threats to validity

- **Attacker class:** loss- and gradient-alignment attackers on released global models, plus one label-mix decoder.
  Update-level attackers are out of scope; side channels outside the released models are T-B by definition.
- **Scale and data:** 48 slots (32 active), 50 rounds, one small CNN per dataset, one layout (42); v4's new runs use
  one EuroSAT design (`design_seed = 2`, `R = 32`) or the frozen head (P5's design).
- **Formal privacy:** every useful CNN setting has a vacuous guarantee; the frozen head is the exception.
- **Power:** paired differences below about 0.03-0.04 cannot be resolved at `R = 32`; Q1's 0.660 outcome sits on this
  limit. Q5's 8-replicate pilot and control are wide (e.g. 0.505 [0.320, 0.689]).
- **Design dependence:** absolute AUC depends on the active count, `R` and the replicate subset (Section 5).
- **Exploratory parts:** Z1's blind statistics were chosen in a session; the A-4 32-client check and Q5's 8-replicate
  M2 comparison were computed after the gates.
- **Training length:** blind schedule inference may grow with rounds (model prediction, untested).
- **Personalization:** the attackers built could not validate on vanilla, so Q5 says nothing about whether body-only
  release protects.

## 8. Open decisions and roadmap state

| Item | State |
|---|---|
| Paper form (v4 decision 1) | **Approved:** audit paper with a "what does and does not beat it" section |
| Q1 every-round A-3 | Closed (decision 4) |
| Q2 paper tables and figures | Closed (decision 13): report `reports/cia_v4_paper_tables.md` (42 matched rows, 41 reproduced, 1 not testable) and two figures |
| Q3 sampling write-up | Closed (decision 13): `results/cia_v4/sampling/WRITEUP.md`; Q3-T (100 rounds) not opened (decision 7) |
| Q4 label channel | Closed, not testable (decision 7); direction closed |
| Q5 personalization | Closed (decision 12) after pilot, control and the stronger body attacker |
| Q6 cohort decoding | Q6a-0 bounded, accepted (decision 6); Q6a and Q6b closed |
| Merges | None by Agent L; every v4 branch waits for the owner |
| Q7-0 and Q7 noise channel | Closed (decision 15): pilot passes; Q7 "no detectable difference"; direction closed (`results/cia_v4/noise_channel/PROTOCOL.md`; 96 + 160 runs) |

## 9. Questions for future direction planning

This section goes beyond the reports: it lists questions the results raise, not results.

1. **Is the defense search over for this attacker class?** Every candidate so far rescales noise (metric privacy,
   private median), dilutes participation (subsampling: T-A only), adds accuracy without measurable privacy (logit
   adjustment: -0.038, short of 0.05) or leaves the label set visible (PN). The open levers are mechanisms that change
   what a release carries about a client, not how it is noised (Z3).
2. **Body-only release needs an attacker before it can be judged.** Candidates: an attacker that also sees the
   personalized heads' outputs (a stronger threat model), or one that fits the head from the target's shadow sample
   rather than public data. Both change the threat model and would need an owner decision.
3. **Metric privacy's noise level in cross-silo FL.** A-4's side channel is strong at 3-8 clients and gone at 32. A
   cross-silo design (few large clients, the paper's own regime) is where metric privacy is most likely deployed; the
   design memo `research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md` (`docs/cia-v4-proposals`) estimates, from committed
   runs, that the noise level alone identifies the largest clients at AUC 0.72-0.76 at 6-8 clients; the pilot and the
   matched-accuracy test (Q7-0, Q7) found the channel readable but no leakier than global DP at matched accuracy
   (A-4). Open only at 3-5 clients, where the loss attacker already saturates (A-7).
4. **Blind schedule inference with longer training (Q3-T).** The model predicts 0.57 at 100 rounds and 0.66 at 500; a
   100-round test would check the extrapolation out of sample.
5. **Update alignment as a general every-round attacker.** It equals the loss attacker on full models (0.703 against
   0.702) using a different signal (consecutive-round updates); whether the two combine was not tested.
6. **Many small owners.** The only regime where client-level DP both has a meaningful guarantee and protects (480
   pseudo-clients on the frozen head) is untested on a full network.
7. **A relative metric for randomized-inclusion audits**, since absolute AUC depends on the active count, `R` and the
   replicate subset (Section 5); the `d'` ratio is one candidate but fails near 0.5.

## 10. Artifact index

v2 and v3 artifacts: Section 10 of the v3 handoff. v4:

| Result | Report | Data and analysis | Branch |
|---|---|---|---|
| Z1-Z3 diagnostics, v3 number check | `research/cia_roadmap_v4/ANALYSIS.md` | `research/cia_roadmap_v4/diagnostics/`, `tables/` | `master` |
| Novelty refresh | `research/cia_roadmap_v4/NOVELTY_REFRESH.md` | `tables/novelty_v4.csv`, `references_v4.bib` | `master` |
| Cohort-decoding proposal | `research/cia_roadmap_v4/PROPOSAL.md` | `diagnostics/cohort_decoding.py` | `master` |
| A-3 every round (Q1) | `reports/cia_v4_q1_every_round.md` | `results/cia_v4/every_round/` | `feature/cia-v4-every-round` |
| Paper tables and figures (Q2) | `reports/cia_v4_paper_tables.md` | `results/cia_v4/paper/` | `feature/cia-v4-paper` |
| D-3/D-4 per threat model (Q3) | `results/cia_v4/sampling/WRITEUP.md` | (quotes Z1, P2, P5, Q6a-0) | `feature/cia-v4-sampling` |
| D-7 label channel (Q4) | `reports/cia_v4_q4_label_channel.md` | `results/cia_v4/label_channel/` | `feature/cia-v4-label-channel` |
| D-8 personalization (Q5) | `reports/cia_v4_q5_personalization.md` | `results/cia_v4/personalization/` | `feature/cia-v4-personalization` |
| Cohort decoding (Q6a-0) | `reports/cia_v4_q6a0_cohort_decoding.md` | `results/cia_v4/cohort/head/` | `feature/cia-v4-cohort` |
| Noise channel at 8 clients (Q7-0, Q7) | `reports/cia_v4_q7_0_noise_channel.md`; memo `research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md` (`docs/cia-v4-proposals`) | `results/cia_v4/noise_channel/` | `feature/cia-v4-noise-channel` |
| Owner decisions | `research/cia_roadmap_v4/ROADMAP.md` Section 10 | | `feature/cia-v4-every-round` |
| This handoff's number check | | `handoff/check_numbers.py`, `tables/handoff_v4_number_check.csv` | `docs/cia-v4-handoff` |

**Compute (v4):** Q1 about 34.3 GPU-h of occupancy (68.0 h summed run time) at the 50 W limit; Q5 pilot about 1.8 h,
control about 1.8 h and Section 7 about 7.7 h of wall clock, two runs at once; Q4 about 13 CPU-minutes (992 runs);
Q6a-0 about 1.5 CPU-minutes (160 runs); Q7-0 96 runs (about 6.5 h wall clock, 13.0 h summed) and Q7 160 runs (about
11 h wall clock, 21.7 h summed) at 50 W; Q2, Q3 and the diagnostics CPU only.

**Code (v4):** runner options `--personalization fedrep` and `--scoring {probe, alignment}` in
`results/cia_v2/randomized_inclusion/runner.py` (`feature/cia-v4-personalization`, default off); table builder
`results/cia_v4/paper/build_tables.py` and `figures.py`; frozen-head screens `results/cia_v4/label_channel/screen.py`
and `results/cia_v4/cohort/head/cda_head.py`.
