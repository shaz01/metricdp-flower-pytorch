# Future directions after roadmap v3, ranked

Written 2026-11-28 for `research/cia_roadmap_v4/`, from the v3 results handoff
(`research/cia_roadmap_v3/RESULTS_HANDOFF.md`), the zero-GPU diagnostics in `ANALYSIS.md` (Z1, Z2, Z3) and the
novelty refresh (`NOVELTY_REFRESH.md`). Scores use v3's four criteria (goal fit, novelty, feasibility, low risk, each
1-3); the table is `tables/direction_scores_v4.csv`.

**In plain words.**
1. The audit is done except for one leg. Metric privacy leaks like global DP at matched accuracy in three settings.
   The only open point is whether that also holds for an attacker who sees every round (Z2 shows that this attacker
   gains 0.03-0.04 AUC against metric privacy). About 15 GPU-h closes it.
2. Every mechanism tried so far that only changes the *noise* (how much, how it is calibrated, its shape) has been
   equivalent to global DP at matched accuracy. The only effects came from mechanisms that change *what the release
   carries about a client* (subsampling, logit adjustment). The two untested signal-side ideas worth a screen are the
   label-channel update (P6) and personalization with a private shared part.

![Ranked v4 directions](figures/direction_scores_v4.png)

## 0. The organizing observation: noise side against signal side

| Side | Mechanism | Result at matched accuracy | Source |
|---|---|---|---|
| Noise | Metric privacy (noise / max distance) | Equivalent to global DP in 3 settings | A-3 |
| Noise | Private median (repaired metric privacy) | No detectable difference | A-3 |
| Noise | Noise shapes, densities, influence-directed noise | No gain (direction closed 2026-10-09) | D-6 |
| Noise | Correlated noise (DP-FTRL, banded MF) | Analytic screen: needs 1.01-1.59x more noise at equal `mu` under full participation; leaks more for persistent client signals (Z3) | `tables/z3_correlated_noise_screen.csv` |
| Signal | Client subsampling (dilutes rounds) | -0.10 vs global DP on EuroSAT if the schedule is secret; +0.097 vs metric privacy if it is known; does not replicate on CIFAR-10 | D-3, D-4, Z1 |
| Signal | Logit adjustment (removes the label prior from the loss) | Adds 2.5-6.0 pp accuracy at the same noise, no measurable privacy at matched accuracy | D-2 |
| Signal | Local-training variants (FedProx, consensus KL, fewer steps) | None cut leakage by 0.05 within 1 pp | D-6 |
| Signal | Prior-neutral update (P6) | Not run | G3 |
| Signal | Personalization (release only a shared part) | Not run | G4 |

This is an empirical regularity, not a theorem. Z3 shows that noise *structure* can matter in principle: correlated
noise would leak less for a client signal that decorrelates across rounds. Under full participation, though, the
measured signal is a persistent level offset in the target's loss, the case where correlated noise does worse. A new
defense therefore has to change the client's footprint in the release, not the noise.

## Required for the paper

### G1. Every-round global DP leg and measurement upgrades (score 11; 12-17 GPU-h)

**Why.** A-3 was measured at 11 checkpoints. Z2 shows that the full 51-round view raises metric privacy's AUC by
+0.025 [-0.000, 0.051] and +0.041 [0.014, 0.068]. Global DP's P3 runs logged only 11 checkpoints, so whether the
equivalence holds at every round is untested. A reviewer will ask, because the paper's P3 result rests on exactly this
attacker.

**Design.** EuroSAT, M2's regime, P3's `design_seed = 2`, `R = 32`, every-round shadow-loss logging. Global DP at 1x,
2x, 4x (`r` 0.001546, 0.003092, 0.006184) and metric privacy at 4x (P3 has metric privacy at 1x and 2x with every-round
logs; 4x is needed to bracket 0.660). 128 runs. The statistic is A1's at 0.740 and 0.660 with the 51-checkpoint
calibrated attacker for both mechanisms.

**Measurement upgrades (zero GPU), for every gated number in the paper:**
- the AUC difference on the separability scale `d' = sqrt(2) Phi^-1(AUC)`, next to raw AUC (Z3's check: the CIFAR-10
  composite keeps 77-86% of metric privacy's `d'`, EuroSAT 39-51%);
- TPR at 1% and 5% FPR with pair-jackknife intervals;
- A-7's calibrated intervals by pair bootstrap and clipped to [0, 1] (two published upper bounds are 1.018 and 1.014);
- absolute AUC stated as conditional on design and `R` (decision 9).

**Gate (G-G1).** At each bracketed target: metric privacy minus global DP, 51-checkpoint attacker, inside +-0.03 by the
pair jackknife at 97.5% ("equivalent"), or outside it (reported as a change to A-3). No pass or fail: any outcome goes
into the paper.

**Cost.** 128 runs at about 0.1 GPU-h plus about 30% for every-round scoring: 12-17 GPU-h.

### G2. Sampling secrecy as a stated condition (score 9; 0 GPU-h core, 15-25 GPU-h optional test)

**Why.** Z1 shows that the composite's advantage depends entirely on whether the attacker has the schedule:
- no schedule (standard, all 51 rounds, or four blind every-round statistics): composite minus metric privacy at 0.740
  is -0.113 to -0.132;
- known schedule, every round: +0.097 [0.042, 0.151].

A two-parameter Gaussian model reproduces both levels of the ladder: known-schedule AUC 0.828 / 0.779 predicted against
0.820 / 0.788 observed; blind 0.551 / 0.533 predicted against 0.54-0.55 observed. It also predicts that blind inference
improves with the number of rounds (about 0.57 at 100, 0.66 at 500, at the same per-round contrast).

**Proposal for the paper (zero GPU).** Report D-4 under two named threat models instead of one:
- **T-A, curious participant:** the server samples privately and no participant learns another's schedule;
- **T-B, schedule-knowing:** the server, a colluder, or a protocol that leaks participation.

Owner decision 8 put "knows or can infer" in scope. Z1 finds the "infer" branch empty at 50 rounds for the attacker
family tested; the reversal is a "knows" result. The decision stays the owner's (Section 9 of `ROADMAP.md`).

**Optional test (G2-T).** The composite and metric privacy at 100 rounds, every-round logging, two levels each (about
128 runs). This also answers v3's open P4 accuracy-ceiling question. Gate: the best pre-registered blind attacker on
the composite at 100 rounds reaches the model's prediction within its interval; if blind inference rises as predicted,
the paper states that sampling secrecy erodes with training length. The analytic model is fixed now, so this is a
genuine out-of-sample test.

## Defense screens (second paper; open only by owner decision)

### G3. The label channel: P6's prior-neutral update, CPU screen first (score 8; CPU, then 15 GPU-h if it passes)

**Why.** D-1 says client inference on label-skewed data is mostly label-mix inference, and P6's PN mechanism is designed
for that channel with a formal statement. The design and baselines (LDPM, RR-Label, logit adjustment) are fixed in
`research/cia_roadmap_v3/label_channel/DESIGN.md` and v3 decisions 2-3.

**Three risks this review adds, each with a control arm:**
1. **The presence channel stays open.** With no fill-in (decision 2b), the set of classes a client trains on, `A_k`, is
   visible in its update. At Dirichlet 0.3 a client's class set carries much of its label mix, and PN equalizes only
   *how much* each class contributes. **Control:** score PN also with a presence-only surrogate attacker (binary class
   set, no proportions). If that attacker is within 0.03 of the full attacker, PN cannot pass, and the owner may
   reconsider fill-in with the 20 public images.
2. **The reduction may be data minimization.** PN trains on `s` records per class, far fewer than the client holds.
   **Control:** a fixed random subset of the same total size, without class balancing, under the same global DP.
   PN's gate is computed against this arm as well as against global DP.
3. **The guarantee is about label histograms, not membership.** The paper must not present it as a client-level
   membership guarantee.

**Gate (G-G3, head stage).** As in DESIGN.md Section 5: at one of P5's targets, at least 0.05 below global DP and no
worse than LDPM by more than 0.03, *and* at least 0.03 below the data-minimization control. The CNN stage (15 GPU-h,
G-P6 as written) opens only if the head stage passes.

### G4. Personalization with a private shared part (score 9; 25-40 GPU-h screen)

**Why.** If the released model contains only a shared feature extractor and each client's classifier head stays
local, much of the label-mix channel may never be released. Bietti et al. 2022 prove a better privacy-accuracy
tradeoff in this setting; no client-inference evaluation at matched accuracy was found (N5). Ma et al. 2026 show that
the shared part still encodes label distributions, so the outcome is genuinely open.

**Design sketch.** EuroSAT CNN, FedRep-style: convolutional body trained with DP-FedAvg (client-level clipping and
noise on the body update only), head trained locally and never released. Randomized inclusion as in v2.
- **Utility:** personalized accuracy (each client's local head on its own held-out split). **Every baseline is
  personalized the same way**: global DP and metric privacy get a local head fine-tuned on their final released body,
  so personalization is not credited with accuracy it did not cause. Global accuracy is reported alongside.
- **Attackers:** (a) the calibrated shadow-loss attacker on a linear probe fitted per checkpoint on the attacker's own
  data; (b) a label-mix surrogate attacker (D-1); (c) a shared-part distribution attacker in the spirit of Ma 2026.
- **Statistic:** A1's matched statistic in personalized-accuracy space.

**Gate (G-G4).** At least 0.05 below personalized global DP (and personalized metric privacy) at one matched
personalized-accuracy target, interval below 0, under the strongest of attackers (a)-(c), with lowest-client
personalized accuracy reported. A 4-replicate pilot first checks that personalized vanilla leaks (AUC at least 0.65),
otherwise the screen stops.

**Cost.** PFL at 3 levels plus personalized baselines (global DP 3, metric privacy 2), about 256 runs: 25-40 GPU-h
including scoring.

### G8. Cohort decoding: a threat to subsampling's protection, and a matching defense (score 9; CPU first, then up to 20 GPU-h)

**Why.** Z1 leaves the paper's subsampling section on one question: can a participant learn the schedule? Shadow
losses cannot reveal it, but each round's cohort label histogram could. Its single-round decodability bound has median
`d'` 1.20, and 2.4-3.2 for the largest clients, which would bring the composite to about 0.68-0.80 AUC against metric
privacy's 0.706. The matching defense balances each cohort's noised label mix.

**Design, gates, cost:** `PROPOSAL.md`. A CPU step on the frozen head (Q6a-0) decides whether any GPU is spent.

## Not recommended now

### G6. Correlated noise (DP-FTRL, BLT, banded MF) (score 6)

Z3: under full participation, the factorizations tested need 1.01-1.59x more noise than DP-FedAvg at equal `mu` (T=50).
At matched accuracy they leak more for a persistent client signal (SNR ratio 1.03-2.53) and less only for a signal
that decorrelates across rounds (0.16-0.58). The measured signal is persistent (Z3 persistence check). These
mechanisms help when clients participate rarely, the cross-device regime this project does not study. Keep the
analysis as a discussion point that bounds noise-side defenses.

### G5. Many small owners on the full CNN (score 6)

P5 showed protection at 480 pseudo-clients on the head. On the CNN the guarantee stays vacuous at useful noise, so this
would characterize a regime rather than test a defense. Revisit if the paper needs a "where DP protects" section.

### G7. Client-level knowledge transfer (FL-PATE) (score 6)

It needs an unused public pool (EuroSAT has none) and consensus thresholds that suppress rare classes, with a fairness
cost that a label-skew paper must report. The mechanism is published (Pan 2021) and the label channel is better
targeted by G3.

## Order

Everything runs on the owner's single Ubuntu Legion laptop (ROADMAP.md Section 10 decision 1).

1. **Laptop CPU, now:** G1's measurement upgrades and G2's threat-model write-up; R1 part 2 figures; G8's CPU step and
   G3's head screen (with its two control arms).
2. **Laptop GPU:** G1's 128 runs (about 15 GPU-h). The paper draft follows.
3. **Laptop GPU, gated:** G8's attack test, then its defense, as their gates allow.
4. **Laptop GPU, after G1, gated:** G4's pilot, then its screen if the owner opens it.
5. **Optional:** G2-T (100 rounds), which also settles P4's accuracy ceiling.
