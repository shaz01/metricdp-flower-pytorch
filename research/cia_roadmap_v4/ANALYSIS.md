# What roadmap v3 established, and three zero-GPU diagnostics

Written 2026-11-28 for `research/cia_roadmap_v4/`. Input: the v3 results handoff
(`research/cia_roadmap_v3/RESULTS_HANDOFF.md`), checked number by number against the committed analysis files
(`tables/handoff_v3_number_check.csv`, 38 of 38 match to 3 decimals). New numbers come from
`diagnostics/diagnostics.py` on committed P3 runs (`diagnostics/analysis.json`). The script first reproduces C1's
-0.095 [-0.137, -0.053] and P3's three published gates to 3 decimals. No training was run.

**Two claims in plain words.**

1. **Metric privacy gives no protection that global DP does not give at the same accuracy.** This holds in all three
   settings tested, and the published small-federation evidence is a single draw of a high-variance statistic.

   ![Matched-accuracy evidence](figures/matched_accuracy_evidence.png)

2. **Client subsampling helps only while the sampling schedule stays secret.** An attacker without the schedule, even
   one who watches every round, does no better than the standard attacker (composite AUC 0.58-0.60). The same runs,
   scored with the schedule known, give 0.82 / 0.79, more than metric privacy.

   ![Attacker knowledge ladder](figures/schedule_knowledge_ladder.png)

## 1. The v3 evidence, verified

Every number below is quoted from `tables/handoff_v3_number_check.csv` (handoff value and committed source value agree
to 3 decimals) or from the handoff section named.

**What holds.**
- **A-3, the central audit result.** Metric privacy minus global DP at matched accuracy: EuroSAT -0.000
  [-0.019, 0.018] at 0.740; CIFAR-10 -0.002 [-0.008, 0.005] at 0.547; frozen head (48 clients) +0.008 [-0.001, 0.017]
  at 0.843 and -0.005 [-0.015, 0.004] at 0.714. All three settings are equivalent within +-0.03. The private-median
  repair is no different either (-0.006, -0.011).
- **A-7, the paper's own claim.** In the paper's 3-client Alzheimer setting, a calibrated attacker identifies the
  target at AUC 1.000 under both mechanisms at the paper's noise, and 0.973 / 0.985 at the noise that reproduces its
  accuracy. The paper's pooled-checkpoint statistic ranges 0.366-0.646 over 20 replays at that accuracy.

**What does not hold.**
- **D-4, the composite.** -0.095 / -0.108 against metric privacy on EuroSAT under the standard attacker, but +0.097
  [0.042, 0.151] under the every-round schedule-aware attacker. On CIFAR-10 it misses the 0.05 bar at 0.547 (-0.017
  [-0.027, -0.007]) and with the sampling-aware attacker at both targets. In the formal regime it is no different
  under the standard attacker and worse under the schedule-aware one (+0.090 [0.040, 0.140]).

**Methodological points the paper must carry.**
- A-7's calibrated intervals are normal approximations over 20 pairs and two upper bounds exceed 1 (1.018, 1.014).
  The paper should use a pair bootstrap clipped to [0, 1].
- Absolute AUC depends on the design and on `R` (+0.035 from `R = 32` to `R = 64`). Only within-design comparisons
  are reported as results (decision 9).

## 2. Reading the evidence: noise side against signal side

Sorting every mechanism measured so far by *what it changes* gives a clear pattern (`DIRECTIONS.md` Section 0).

**Noise side.** Mechanisms that change only the noise (how much noise, calibrated to what, in which shape):
- metric privacy, the private median, client-specific noise shapes, non-Gaussian densities, influence-directed noise;
- all are equivalent to global DP at matched accuracy, or gave no gain.

**Signal side.** Mechanisms that change what the release carries about a client:
- subsampling dilutes a client across rounds;
- logit adjustment removes the label prior from the loss;
- the local-training variants damp client drift.

Only these produced effects, and none has yet survived every test.

This is an empirical regularity, not a theorem; Z3 below shows where noise *structure* could in principle matter. It
is the main design constraint for v4: a defense must change the client's footprint in the release.

## 3. Z1: can an attacker infer the schedule?

**Question.** Owner decision 8 put in scope an attacker who "knows, or can infer" when the target is sampled. P3
measured only the *knows* branch. Can an attacker who watches every round, but has no schedule, infer it from the
released models?

**Design.** P3's EuroSAT runs (composite at `r` 0.000773 and 0.003092, metric privacy at 1x and 2x; `design_seed = 2`,
`R = 32`, every round logged). Blind statistics are computed from the target's per-round shadow-loss drops, centred
and scaled per candidate and round over all replicates, without labels or schedule:
- the top-k drop sum (`k = qT`);
- the positive drop mass;
- the drop variance;
- a Bernoulli(q) mixture likelihood ratio at shifts of 1, 2 and 3 SD, and at the true per-round shift (an oracle
  parameter, which gives the best blind test under the Gaussian model).

Each statistic is appended to the 11 standard checkpoints and scored with the v2 calibrated attacker; A1's matched
statistic at 0.740 against metric privacy follows. The reading was declared in the session plan before the run: if the
best blind attacker leaves composite minus metric privacy above -0.05, hiding the schedule would not restore
subsampling's protection. The set of blind statistics was chosen in the session, so Z1 is exploratory, not
pre-registered.

**Results** (`tables/z1_schedule_blind.csv`, `tables/z1_attacker_levels.csv`):

| Attacker on the composite | Schedule | Composite AUC (two levels) | Composite minus metric privacy at 0.740 [97.5%] |
|---|---|---|---|
| Standard, 11 checkpoints | no | 0.582 / 0.578 | -0.122 [-0.158, -0.086] |
| All 51 rounds | no | 0.600 / 0.556 | -0.132 [-0.186, -0.079] |
| Blind top-k drops + 11 | no | 0.594 / 0.583 | -0.115 [-0.159, -0.071] |
| Blind drop variance + 11 | no | 0.588 / 0.584 | -0.116 [-0.156, -0.076] |
| Blind mixture LR (3 SD) + 11 | no | 0.586 / 0.585 | -0.117 [-0.158, -0.075] |
| Blind mixture LR at the true shift + 11 | no | 0.583 / 0.591 | -0.113 [-0.151, -0.075] |
| Sampling-aware, 5-round windows | yes | 0.630 / 0.640 | -0.065 [-0.120, -0.009] |
| Every round (P3's gated attacker) | yes | 0.820 / 0.788 | +0.097 [0.042, 0.151] |

Metric privacy scores 0.706 and 0.679 under the standard attacker. Every blind attacker leaves the composite at least
0.113 below metric privacy: **the "can infer" branch is empty for this attacker family at 50 rounds.**

**Why.** The per-round signal is small (`tables/z1_per_round_signal.csv`):
- in a round where the target is sampled, its centred shadow-loss drop is +0.329 SD (+0.267 at the higher noise);
- in an unsampled IN round it is -0.109 (-0.088), so the loss creeps back up (forgetting) and the IN trajectory is a
  sawtooth;
- the OUT world averages -0.001.

With the schedule, an attacker adds about `Tq` aligned contrasts coherently. Without it, only the extra variance of a
mixture is visible, which is a second-order effect. A two-parameter Gaussian model (`diagnostics.analytic_model`,
checked against simulation in `tests/`) predicts:

| | Predicted | Observed |
|---|---|---|
| Known schedule, two levels | 0.828 / 0.779 | 0.820 / 0.788 |
| Blind (variance test) | 0.551 / 0.533 | 0.52-0.55 (blind statistics alone) |

The model also predicts that blind inference improves with training length: about 0.57 at 100 rounds, 0.66 at 500 and
0.72 at 1,000, if the per-round contrast stays fixed (`tables/z1_analytic_model.csv`). That is an extrapolation, which
v4's optional G2-T tests.

**Consequence.** D-4 has to be stated per threat model:
- under a curious participant with a secret schedule it holds on EuroSAT (about -0.11);
- under a schedule-knowing attacker (server, colluder or leaking protocol) it reverses (+0.097);
- it does not replicate on CIFAR-10 either way.

The principle that amplification needs a secret sample is known (`NOVELTY_REFRESH.md` N3); the measured gap between
blind and schedule-known attackers is not.

## 4. Z2: the every-round view under full participation, and low FPR

![Every-round view and low-FPR operating points](figures/every_round_full_participation.png)

- **Metric privacy at 51 against 11 checkpoints, same runs** (`tables/z2_every_round_full_participation.csv`): +0.025
  [-0.000, 0.051] at 1x (AUC 0.706 to 0.731) and +0.041 [0.014, 0.068] at 2x (0.679 to 0.720). Watching every round
  adds leakage under full participation too.
- **Global DP cannot be checked from committed runs**: P3's global DP configurations logged 11 checkpoints only. A-3 at
  every round is therefore open, and v4's G1 closes it (about 15 GPU-h).
- **The reversal survives a stronger reference.** With metric privacy also scored at 51 rounds, the every-round
  composite is still worse: +0.069 [0.019, 0.118]. The best blind attacker gives -0.141 [-0.182, -0.100].
- **Low FPR agrees with AUC.** TPR at 1% FPR:
  - known-schedule composite: 0.135 / 0.096;
  - metric privacy: 0.033-0.059;
  - blind composite: 0.020-0.031, near the 0.01 of chance.

  With about 512 OUT trials per configuration, 1% FPR rests on about 5 false positives, so these values are coarse.

## 5. Z3: scale and structure checks

**The CIFAR-10 failure is not only a ceiling effect.** On the separability scale `d' = sqrt(2) Phi^-1(AUC)`
(`tables/z3_dprime_scale_check.csv`):

| Comparison | Share of the reference's `d'` that remains |
|---|---|
| Composite against metric privacy, EuroSAT (0.740, 0.660) | 0.51, 0.39 |
| Composite against metric privacy, CIFAR-10 (0.547, 0.319) | 0.86, 0.77 |
| Metric privacy against global DP, all four targets | 0.98-1.09 |

So the composite's effect is genuinely weaker on CIFAR-10, and A-3's equivalence holds on this scale too.

**Correlated noise does not help under full participation** (`tables/z3_correlated_noise_screen.csv`). For DP-FTRL
style factorizations `A = BC` of the prefix-sum workload, with every client in every round:
- at equal `mu`, the square-root factorization needs 1.59x DP-FedAvg's noise to match model error at 50 rounds;
  banded versions need 1.01-1.30x;
- at matched accuracy, the realized leakage SNR is 1.03-2.53x DP-FedAvg's for a client signal that persists across
  rounds, and 0.16-0.58x for one that decorrelates.

**The measured signal persists.** Metric privacy's per-round IN-minus-OUT drop gap averages 0.010 / 0.012 SD, with
lag-1 autocorrelation -0.50 / -0.52 (`tables/z3_signal_persistence.csv`). The signal lives in a level offset built up
early (0.07 / 0.06 SD in rounds 1-10), not in round-by-round drops: the persistent case, where correlated noise does
worse. This is a one-dimensional projection of the signal, so it is suggestive rather than decisive. Correlated noise
is not recommended (`DIRECTIONS.md` G6).

## 6. Limitations of these diagnostics

- Z1 covers loss-trajectory attackers on the target's shadow sample. Side channels outside the released models
  (timing, traffic, server collusion) belong to threat model T-B by definition.
- Z1 and Z2 use one EuroSAT design (`design_seed = 2`, `R = 32`); P3's runs are the only every-round runs.
- The Z1 model and the Z3 screen are analytic. The model is validated against Z1's two levels and against simulation;
  the screen assumes non-negative factorizations and a worst case aligned with all-ones contributions.
- Nothing here changes a v3 gate. All new numbers are diagnostics that inform v4's design.
