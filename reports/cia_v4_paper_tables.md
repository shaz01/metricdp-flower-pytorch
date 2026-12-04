# CIA roadmap v4, Q2: the paper's tables under measurement standard v4

Package Q2 of `research/cia_roadmap_v4/ROADMAP.md` (direction G1, R1 part 2), Agent L, branch `feature/cia-v4-paper`,
CPU only. Written 2026-12-02 at the owner's request (ROADMAP Section 10 decision 10). Q2 has no gate. Figures added 2026-12-03
(Section 8). **Closed by the owner on 2026-12-03** (decision 13). Not merged by Agent L.

Every number below is read from committed artifacts in `results/cia_v4/paper/`: `tables/matched_v4.csv`,
`tables/a7_clipped.csv`, `tables/a2_levels_v4.csv` and `analysis.json`, all written by `build_tables.py` from committed
scores. No training was run for this report.

## 1. What the tables are

The paper's form (ROADMAP decision 1): an audit of metric privacy against client inference, with a "what does and does
not beat it" section. Its spine is A-3 (metric privacy leaks like global DP at matched accuracy, in three settings and
at every round) and A-7 (the published protection claim fails in the paper's own setting). This report rebuilds every
gated matched-accuracy number from committed scores and adds measurement standard v4's columns.

**Measurement standard v4** (ROADMAP Section 2):
- **Matched statistic:** A1's. Each mechanism's curve of attack AUC against mean final accuracy, linear between its
  levels, read at a target accuracy; mechanism minus reference. Interval: the pair jackknife at 97.5% (leave one
  complementary pair of replicates out); the two-way bootstrap (candidates and replicates, 2,000 resamples) alongside.
- **`d'` ratio:** `d'(mechanism) / d'(reference)` at the target, `d' = sqrt(2) Phi^-1(AUC)`. 1 means equal
  separability; below 1, the mechanism leaks less. **Quoted only where the reference AUC is at least 0.55**; near 0.5
  the ratio is unstable (frozen head at 480 clients: references 0.505-0.515, ratios up to 51).
- **TPR at 1% and 5% FPR** per mechanism at the target, as matched differences with the pair jackknife. Each
  configuration has about 512 OUT trials, so TPR at 1% FPR rests on about 5 false positives: reported, not interpreted.
- **Intervals near AUC 1** (A-7): a pair bootstrap clipped to [0, 1] instead of a normal approximation.
- **Threat models** for sampling mechanisms: **T-A**, the attacker does not know the sampling schedule; **T-B**, it
  does (the server, a colluder, or a protocol that reveals participation).
- Absolute AUC is conditional on the design and on `R` (v3 decision 9); differences within one design stand.

**No private randomness is shared between worlds** in any of the designs (each package's STATE states it): a
candidate's IN and OUT trials come from different replicates with independent seeds.

## 2. Reproduction

`build_tables.py` stops unless every recomputed matched difference equals its committed estimate and 97.5% interval to
3 decimals. All rows that were testable when committed reproduce:

| Table | Rows | Reproduced | Not testable as committed |
|---|---|---|---|
| Matched comparisons (`matched_v4.csv`) | 42 | 41 | 1 (CIFAR-10 A-3 at 0.319) |
| A-7, calibrated AUC per configuration (P1) | 5 | 5 | - |
| A-2, M2's levels | 6 | 6 | - |

Sources: EuroSAT A1, B1, C1 (`results/cia_v2/`), P3 and the Z1 blind attacker (`results/cia_v3/robustness/`,
`research/cia_roadmap_v4/diagnostics/`), Q1 (`results/cia_v4/every_round/`); CIFAR-10 P2
(`results/cia_v3/cifar10/`); frozen head P5 (`results/cia_v3/formal_cia/`); A-7 P1 (`results/cia_v3/paper_setting/`);
A-2 M2 (`results/cia_v2/frontier/`).

## 3. A-3: metric privacy against global DP at matched accuracy

Metric privacy minus global DP. Negative means metric privacy leaks less.

| Setting | Attacker | Target | MP AUC | GDP AUC | Difference [97.5%] | Two-way | `d'` ratio | TPR at 5% FPR diff. |
|---|---|---|---|---|---|---|---|---|
| EuroSAT | standard, 11 checkpoints | 0.740 | 0.702 | 0.702 | -0.000 [-0.019, +0.018] | [-0.028, +0.031] | 1.00 | -0.018 [-0.119, +0.083] |
| EuroSAT | standard, 11 checkpoints | 0.660 | 0.681 | 0.666 | +0.015 [-0.016, +0.045] | [-0.017, +0.046] | 1.09 | +0.006 [-0.040, +0.051] |
| EuroSAT (Q1) | **every round, 51, both** | 0.740 | 0.730 | 0.721 | **+0.008 [-0.010, +0.027]** | [-0.015, +0.030] | 1.04 | -0.021 [-0.167, +0.126] |
| EuroSAT (Q1) | **every round, 51, both** | 0.660 | 0.714 | 0.698 | **+0.015 [+0.000, +0.030]** | [-0.010, +0.042] | 1.09 | +0.002 [-0.066, +0.070] |
| EuroSAT (Q1 runs) | standard, 11 checkpoints | 0.740 | 0.702 | 0.700 | +0.002 [-0.018, +0.022] | [-0.022, +0.032] | 1.01 | -0.001 [-0.123, +0.121] |
| EuroSAT (Q1 runs) | standard, 11 checkpoints | 0.660 | 0.680 | 0.670 | +0.010 [-0.023, +0.043] | [-0.022, +0.042] | 1.06 | +0.008 [-0.060, +0.076] |
| CIFAR-10 | standard, 11 checkpoints | 0.547 | 0.984 | 0.985 | -0.002 [-0.008, +0.005] | [-0.010, +0.007] | 0.98 | -0.015 [-0.040, +0.011] |
| CIFAR-10 | standard, 11 checkpoints | 0.319 | 0.765 | 0.770 | not testable (-0.004) | [-0.041, +0.026] | - | - |
| Frozen head, 48 clients | standard | 0.843 | 0.648 | 0.641 | +0.008 [-0.001, +0.017] | [-0.004, +0.020] | 1.06 | +0.002 [-0.054, +0.058] |
| Frozen head, 48 clients | standard | 0.714 | 0.572 | 0.578 | -0.005 [-0.015, +0.004] | [-0.027, +0.012] | 0.93 | -0.003 [-0.027, +0.022] |
| Frozen head, 480 clients | standard | 0.921 | 0.744 | 0.505 | +0.239 [-0.137, +0.615] | [+0.108, +0.303] | - | +0.257 [-0.453, +0.967] |
| Frozen head, 480 clients | standard | 0.910 | 0.511 | 0.515 | -0.004 [-0.043, +0.035] | [-0.067, +0.059] | - | +0.010 [-0.054, +0.074] |

Reading:
- In every testable cell except one, metric privacy is within a few hundredths of global DP, and its `d'` ratio is
  0.93-1.09. Metric privacy's data-dependent noise buys no protection over global DP's fixed noise at equal accuracy.
- **Every round (Q1, owner decision 4):** equivalent within +-0.03 at 0.740. At 0.660 the protocol's label is
  "different": the interval excludes 0 and leaves +-0.03, each by under 0.001; the two-way bootstrap and the
  11-checkpoint attacker contain 0. Paper text (decision 4): "With every round observed, metric privacy matches global
  DP at 0.740 (+0.008 [-0.010, +0.027]); at 0.660 it is at most about 0.03 AUC leakier (+0.015 [+0.000, +0.030]), a
  difference at the edge of the design's resolution; under the 11-checkpoint attacker there is no detectable difference
  at either target."
- **Frozen head at 480 clients, 0.921:** the one large point estimate (+0.239). Global DP's AUC there is 0.505
  (chance), and the jackknife interval [-0.137, +0.615] spans everything, so the cell gives no evidence either way. The
  two-way bootstrap excludes 0, but the pair jackknife is the gated interval.

## 4. D-3 and D-4: what client subsampling does

### D-3, subsampling against global DP (EuroSAT, B1; T-A)

| Rate | Target | Subsampling AUC | GDP AUC | Difference [97.5%] | `d'` ratio | TPR at 5% FPR diff. |
|---|---|---|---|---|---|---|
| `q = 0.25` | 0.740 | 0.600 | 0.702 | -0.102 [-0.164, -0.040] | 0.48 | -0.083 [-0.184, +0.019] |
| `q = 0.25` | 0.660 | 0.607 | 0.666 | -0.059 [-0.096, -0.022] | 0.63 | -0.076 [-0.149, -0.003] |
| `q = 0.5` | 0.740 | 0.666 | 0.702 | -0.036 [-0.064, -0.008] | 0.81 | -0.060 [-0.134, +0.014] |
| `q = 0.5` | 0.660 | 0.644 | 0.666 | -0.023 [-0.054, +0.009] | 0.86 | -0.048 [-0.098, +0.001] |

### D-4, the composite (subsampling at `q = 0.25` with logit adjustment) against metric privacy

| Setting | Attacker | Threat | Target | Composite AUC | MP AUC | Difference [97.5%] | `d'` ratio | TPR at 5% FPR diff. |
|---|---|---|---|---|---|---|---|---|
| EuroSAT (C1) | standard, 11 | T-A | 0.740 | 0.606 | 0.702 | -0.095 [-0.137, -0.053] | 0.51 | -0.073 [-0.227, +0.081] |
| EuroSAT (C1) | standard, 11 | T-A | 0.660 | 0.573 | 0.681 | -0.108 [-0.163, -0.053] | 0.39 | -0.065 [-0.129, -0.000] |
| EuroSAT (P3) | Z1 best blind (mixture LR, true shift) + 11 | T-A | 0.740 | 0.588 | 0.702 | -0.113 [-0.151, -0.075] | 0.42 | -0.057 [-0.182, +0.068] |
| EuroSAT (P3) | every round, schedule known | **T-B** | 0.740 | 0.798 | 0.702 | **+0.097 [+0.042, +0.151]** | 1.58 | +0.148 [-0.000, +0.295] |
| CIFAR-10 (P2) | standard, 11 | T-A | 0.547 | 0.967 | 0.984 | -0.017 [-0.027, -0.007] | 0.86 | -0.076 [-0.152, +0.001] |
| CIFAR-10 (P2) | sampling-aware, 5-round | T-B | 0.547 | 0.977 | 0.984 | -0.007 [-0.013, -0.001] | 0.93 | -0.046 [-0.145, +0.053] |
| CIFAR-10 (P2) | standard, 11 | T-A | 0.319 | 0.710 | 0.765 | -0.055 [-0.086, -0.025] | 0.77 | -0.137 [-0.243, -0.030] |
| CIFAR-10 (P2) | sampling-aware, 5-round | T-B | 0.319 | 0.726 | 0.765 | -0.040 [-0.076, -0.003] | 0.83 | -0.138 [-0.215, -0.061] |

### D-4, frozen head (P5): subsampling against global DP and metric privacy

| Clients | Reference | Attacker | Threat | Target | Subsampling AUC | Ref. AUC | Difference [97.5%] | `d'` ratio |
|---|---|---|---|---|---|---|---|---|
| 48 | global DP | standard | T-A | 0.843 | 0.721 | 0.641 | +0.081 [+0.049, +0.112] | 1.63 |
| 48 | global DP | standard | T-A | 0.714 | 0.571 | 0.578 | -0.007 [-0.050, +0.036] | 0.91 |
| 48 | global DP | schedule-aware | T-B | 0.843 | 0.783 | 0.641 | +0.142 [+0.104, +0.180] | 2.17 |
| 48 | global DP | schedule-aware | T-B | 0.714 | 0.668 | 0.578 | +0.090 [+0.040, +0.140] | 2.21 |
| 48 | metric privacy | standard | T-A | 0.843 | 0.721 | 0.648 | +0.073 [+0.043, +0.102] | 1.54 |
| 48 | metric privacy | standard | T-A | 0.714 | 0.571 | 0.572 | -0.001 [-0.042, +0.039] | 0.98 |
| 48 | metric privacy | schedule-aware | T-B | 0.843 | 0.783 | 0.648 | +0.134 [+0.101, +0.168] | 2.05 |
| 48 | metric privacy | schedule-aware | T-B | 0.714 | 0.668 | 0.572 | +0.096 [+0.052, +0.139] | 2.38 |
| 480 | global DP | standard | T-A | 0.921 | 0.723 | 0.505 | +0.218 [+0.172, +0.264] | - |
| 480 | global DP | standard | T-A | 0.910 | 0.522 | 0.515 | +0.007 [-0.042, +0.055] | - |
| 480 | global DP | schedule-aware | T-B | 0.921 | 0.725 | 0.505 | +0.220 [+0.172, +0.269] | - |
| 480 | global DP | schedule-aware | T-B | 0.910 | 0.530 | 0.515 | +0.015 [-0.042, +0.071] | - |
| 480 | metric privacy | standard | T-A | 0.921 | 0.723 | 0.744 | -0.021 [-0.387, +0.345] | 0.90 |
| 480 | metric privacy | standard | T-A | 0.910 | 0.522 | 0.511 | +0.010 [-0.042, +0.063] | - |
| 480 | metric privacy | schedule-aware | T-B | 0.921 | 0.725 | 0.744 | -0.019 [-0.384, +0.346] | 0.91 |
| 480 | metric privacy | schedule-aware | T-B | 0.910 | 0.530 | 0.511 | +0.019 [-0.051, +0.088] | - |

Reading:
- **On EuroSAT, against an attacker without the schedule (T-A),** subsampling at `q = 0.25` and the composite leak
  about 0.10-0.11 AUC less than global DP or metric privacy (`d'` ratio 0.39-0.51), including against the best
  schedule-blind every-round attacker tried (-0.113).
- **With the schedule (T-B), the sign reverses on EuroSAT:** +0.097 [+0.042, +0.151], `d'` ratio 1.58.
- **On CIFAR-10, D-4 does not replicate** (P2, `reports/cia_v3_p2_cifar10.md`): every interval is below 0, but the
  reduction reaches the 0.05 bar only once (standard attacker at 0.319, -0.055 [-0.086, -0.025]); the
  sampling-aware attacker fails it at both targets (-0.007 and -0.040), and at 0.547 the standard attacker gives
  -0.017.
- **On the frozen head with a meaningful guarantee** (48 clients), subsampling is no better than either reference at
  0.714 and leaks more at 0.843, and more again with the schedule. At 480 clients the references are at chance at both
  targets and the cells are uninformative.
- The full argument, with the Gaussian model and the cohort-decoding bound, is in the Q3 write-up
  (`results/cia_v4/sampling/WRITEUP.md` on `feature/cia-v4-sampling`).

## 5. A-7: the paper's own setting (P1, 3 clients)

Calibrated attacker per configuration; 95% intervals.

| Configuration | AUC | Published normal interval | Clipped pair bootstrap | TPR at 1% / 5% FPR | Paper's statistic (median) |
|---|---|---|---|---|---|
| vanilla | 0.638 | [0.474, 0.801] | [0.488, 0.795] | 0.200 / 0.250 | 0.749 |
| global DP, `z = 0.01` | 1.000 | [1.000, 1.000] | [1.000, 1.000] | 1.000 / 1.000 | 0.853 |
| metric privacy, `z = 0.01` | 1.000 | [1.000, 1.000] | [1.000, 1.000] | 1.000 / 1.000 | 0.888 |
| global DP, `z = 0.024` | 0.973 | [0.927, 1.018] | [0.930, 1.000] | 0.600 / 0.850 | 0.498 |
| metric privacy, `z = 0.024` | 0.985 | [0.956, 1.014] | [0.955, 1.000] | 0.900 / 0.950 | 0.813 |

Reading: in the paper's setting the target client is identifiable under both mechanisms (calibrated AUC 0.97-1.00).
The clipped bootstrap removes the published upper bounds above 1 (1.018, 1.014) and changes no conclusion. The paper's
own statistic can fall near or below 0.5 (global DP at `z = 0.024`: 0.498) while the calibrated attacker identifies the
target; an AUC below 0.5 from a high-variance, fixed-direction statistic is not evidence of protection (P1).

## 6. A-2: M2's global-DP levels (EuroSAT, standard attacker)

| Configuration | Accuracy | AUC [97.5%] | TPR at 1% FPR [97.5%] | TPR at 5% FPR [97.5%] |
|---|---|---|---|---|
| vanilla | 0.803 | 0.723 [0.674, 0.773] | 0.031 [-0.004, 0.066] | 0.234 [0.163, 0.305] |
| global DP 1x | 0.786 | 0.720 [0.663, 0.778] | 0.041 [0.003, 0.079] | 0.170 [0.089, 0.251] |
| global DP 2x | 0.740 | 0.702 [0.643, 0.761] | 0.066 [-0.031, 0.163] | 0.174 [0.093, 0.254] |
| global DP 4x | 0.660 | 0.666 [0.602, 0.731] | 0.039 [0.011, 0.067] | 0.186 [0.119, 0.252] |
| global DP 8x | 0.543 | 0.671 [0.622, 0.721] | 0.043 [0.002, 0.083] | 0.193 [0.089, 0.298] |
| global DP 16x | 0.199 | 0.593 [0.545, 0.642] | 0.018 [-0.019, 0.054] | 0.094 [0.050, 0.138] |

Reading: global DP removes client inference on EuroSAT only where it removes the model: at 16x the AUC is still 0.593
while accuracy is 0.199 (chance is 0.1). From 1x to 8x the AUC falls by about 0.05 while accuracy falls from 0.786 to
0.543.

## 7. Notes and anomalies

- **Row count.** Q2's STATE first said 44 matched comparisons; the table had 38 rows (37 reproduced, 1 not testable).
  Corrected in STATE on 2026-12-01; with Q1's four rows it has 42.
- **TPR at 1% FPR** intervals are very wide near the AUC ceiling (CIFAR-10 A-3: [-1.03, +0.96]) and at 480 clients;
  they are in the CSV and not interpreted here.
- **Mixed machines.** Q1's every-round metric-privacy curve uses P3's compute-server runs at 1x and 2x and a laptop run
  at 4x. Global DP's runs on the two machines agree within 0.004 AUC (`reports/cia_v4_q1_every_round.md`).
- **Exploratory, not in the tables:** on Q1's committed metric-privacy runs (32 clients), an attacker given the true
  per-round noise level is at chance (0.46-0.52), and adding it to the loss attacker changes nothing. A2's noise-level
  side channel (3-5 clients, AUC 0.88-1.00) is a small-cohort effect.

## 8. Figures

Made by `figures.py` (`results/cia_v4/paper/figures/`, PNG and PDF) from the committed tables only: Figure 1 from Q1's
`analysis.json`, Figure 2 from `tables/matched_v4.csv`. No number is recomputed.

**Figure 1** (`a3_every_round`): EuroSAT, attack AUC against mean final accuracy for metric privacy and global DP, the
standard 11-checkpoint attacker (left) and the every-round 51-checkpoint attacker (right), pair-jackknife 97.5% bars,
with the matched difference at 0.740 and 0.660. The right panel is decision 4's statement: +0.008 [-0.010, +0.027] at
0.740 and +0.015 [+0.000, +0.030] at 0.660.

![A-3](../results/cia_v4/paper/figures/a3_every_round.png)

**Figure 2** (`d4_threat_models`): subsampling minus metric privacy at matched accuracy, by threat model (T-A, schedule
secret; T-B, schedule known), on EuroSAT (composite, 0.740), CIFAR-10 (composite, 0.547) and the frozen head (48
clients, 0.843 and 0.714). On EuroSAT (0.740) and the frozen head at 0.714, knowing the schedule turns subsampling
from less leaky (EuroSAT, -0.095) or equal (frozen head, -0.001) into leakier (+0.097, +0.096); on the frozen head at
0.843 it is leakier under both (+0.073, +0.134); on CIFAR-10 both estimates stay within 0.02 of 0 (-0.017, -0.007).

![D-4](../results/cia_v4/paper/figures/d4_threat_models.png)

## 9. Not done

- The CSVs carry every column above plus TPR at 1% FPR; `analysis.json` holds the same rows with full precision.
