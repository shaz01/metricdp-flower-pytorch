# Metric Privacy Does Not Protect Clients Better Than Global DP: An Audit Against Client Inference in Federated Learning

*Draft 1, written 2026-12-04 by Agent L (roadmap v5, package W1). It uses only committed v4 inputs and contains no new
numbers. Every number is quoted from `reports/cia_v4_paper_tables.md` (Q2), `results/cia_v4/sampling/WRITEUP.md`
(Q3), `research/cia_roadmap_v4/SUMMARY.md` or `research/cia_roadmap_v4/RESULTS_HANDOFF.md`. `NUMBERS.md` lists the
source of each, and `check_numbers.py` verifies that each one appears in those sources. Author list, venue, related work
citations and the reference list are left for the owner.*

## Abstract

Metric privacy calibrates the server's Gaussian noise in differentially private federated learning to the observed
maximum distance between client models. It has been proposed as a way to protect individual clients at lower cost than
global differential privacy (DP). We audit this claim against client inference, where an attacker decides from the
released global models whether a given client took part in training. We use randomized-inclusion audits with
complementary replicate pairs, a calibrated likelihood-ratio attacker, and a matched-accuracy statistic. That statistic
compares mechanisms at equal model accuracy rather than at equal nominal privacy.

**Finding 1.** At matched accuracy, metric privacy leaks like global DP. This holds:
- on EuroSAT with a CNN, including an attacker that watches all 51 rounds (+0.008 [-0.010, +0.027] AUC at accuracy
  0.740);
- on CIFAR-10;
- on a frozen-feature head with a meaningful guarantee;
- in an 8-client federation.

Across all testable comparisons the ratio of separabilities (`d'`) is 0.93-1.09.

**Finding 2.** The original paper's protection claim fails in its own 3-client setting. The target client is
identifiable under both mechanisms (calibrated AUC 0.973-1.000).

**Finding 3.** Metric privacy's data-dependent noise level is readable in small federations. It still adds nothing to
the attack at matched accuracy.

**Finding 4.** We then ask what does beat global DP. Client subsampling protects only while the sampling schedule is
secret: about 0.11 AUC less leakage on EuroSAT against schedule-blind attackers, but +0.097 [+0.042, +0.151] more when
the schedule is known. It does not replicate on CIFAR-10. Noise-shaping, label-channel and local-training defenses fail
or fall short.

## 1. Introduction

**Setting.** Federated learning lets clients train a shared model without pooling their data. The released models
still carry information about who took part. Client-level DP bounds that information by clipping each client's update
and adding Gaussian noise at the server. Its cost in accuracy is a long-standing obstacle.

**Metric privacy.** It scales the noise to the observed spread of the client models, the maximum pairwise distance. It
promises comparable protection at less noise when clients are similar.

**What we test.** We ask a practical question: *at the same model accuracy, does metric privacy leak less about client
participation than global DP?* Comparing at equal accuracy is the comparison a practitioner faces, since the noise level
is chosen to reach a usable model. It also removes the trivial way of "protecting" clients, which is to destroy the
model.

**Contributions.**
1. **A matched-accuracy audit protocol for client inference** (Section 3). It combines:
   - randomized inclusion with complementary replicate pairs, so that no private randomness is shared between the IN
     and OUT worlds;
   - a calibrated likelihood-ratio attacker;
   - a matched statistic: the difference in attack AUC read off each mechanism's accuracy-leakage curve, with a pair
     jackknife interval;
   - a separability ratio `d'`, and true-positive rates at low false-positive rates.
2. **The audit result (A-3).** Metric privacy is equivalent to global DP at matched accuracy across three learning
   settings, an every-round attacker and a small federation (Section 4).
3. **A re-examination of the original claim (A-7).** In the paper's own 3-client setting, a calibrated attacker
   identifies the target client under both mechanisms. The published statistic is a single draw of a high-variance
   quantity (Section 5).
4. **Metric privacy's specific side channel, its noise level (A-4)** (Section 6). It is readable with few clients but
   adds no leakage at matched accuracy.
5. **What does and does not beat global DP** (Section 7). Client subsampling helps only under a secret schedule, and
   the gap between schedule-blind and schedule-knowing attackers is measured at matched accuracy. Noise-side,
   label-channel and local-training defenses fail or fall short.

## 2. Background and threat model

**Client-level DP in federated averaging.** Each round, every sampled client sends a clipped update (norm at most
`C`). The server releases the average plus Gaussian noise with standard deviation `z C / N`.

**Metric privacy.** It replaces the fixed sensitivity `C` with a data-dependent distance between client models. The
noise therefore shrinks when clients agree.

**Client inference.** The attacker holds a shadow sample of the target client's data (10% of its records) and sees the
released global models. It decides whether the target was IN or OUT of training.

**Threat models for mechanisms with client sampling** (Section 7):
- **T-A:** a curious participant who sees every released model but not the sampling schedule. This is the default
  under secure aggregation.
- **T-B:** additionally knows the target's participation schedule. The server, a colluding party, or a protocol that
  reveals participation fall here.

[Owner: related work on client inference, membership inference in federated learning, auditing DP and amplification
by subsampling. The principle that amplification needs a secret sample is known; cite it here.]

## 3. Audit methodology

**Randomized inclusion.** In each replicate, each of 32 candidate clients is IN or OUT. Replicates come in
complementary pairs `(2p, 2p + 1)`, so every candidate is IN in exactly one replicate of each pair. Each replicate has
its own client, noise and sampling seeds. **No private randomness is shared between worlds**: a candidate's IN and OUT
trials come from different replicates with independent seeds.

**Attacker.** A LiRA-style calibrated attacker:
- per candidate, it summarizes the shadow-sample loss at the released checkpoints;
- it fits Gaussian IN and OUT models leave-one-replicate-out;
- it scores the held-out replicate by its log-likelihood ratio.

The standard attacker uses 11 checkpoints. The every-round attacker uses all 51.

**Matched-accuracy statistic.**
- For each mechanism, we run several noise levels and form the curve of attack AUC against mean final accuracy, linear
  between levels and never extrapolated.
- The two curves are read at a target accuracy, and the difference is mechanism minus reference.
- The interval is the pair jackknife at 97.5% (leave one complementary pair out). A two-way bootstrap over candidates
  and replicates is reported alongside.
- A target outside either curve's range is "not testable".

**Separability and low false-positive rates.**
- `d' = sqrt(2) Phi^-1(AUC)`. We report the ratio `d'(mechanism) / d'(reference)` only where the reference AUC is at
  least 0.55, because the ratio is unstable near chance.
- TPR at 1% and 5% FPR. With about 512 OUT trials per configuration, 1% FPR rests on about 5 false positives, so we
  report it without interpreting it.

**What absolute AUC means.** Absolute AUC depends on the design, the number of active clients and the number of
replicates `R`. Differences within one design are the quantities we interpret.

**Settings.**
- EuroSAT with a CNN, 32 active clients, label-skewed partition.
- CIFAR-10.
- A frozen-feature head: EuroSAT ResNet-18 features with a linear head. It has 48 and 480 clients, so that the DP
  guarantee is meaningful at 48.
- The original paper's 3-client setting.

[Owner: insert the full settings table and hyperparameters from the v2/v3 reports.]

## 4. Result A-3: metric privacy leaks like global DP at matched accuracy

**Figure 1** (`results/cia_v4/paper/figures/a3_every_round.png`). *Claim: an attacker that watches every round finds
metric privacy no less leaky than global DP at equal accuracy.* The figure shows EuroSAT attack AUC against mean final
accuracy for both mechanisms, with the standard 11-checkpoint attacker on the left and the every-round attacker on the
right.

**Table 1.** Metric privacy minus global DP at matched accuracy (negative = metric privacy leaks less).

| Setting | Attacker | Target accuracy | Difference [97.5%] | `d'` ratio |
|---|---|---|---|---|
| EuroSAT | standard, 11 checkpoints | 0.740 | -0.000 [-0.019, +0.018] | 1.00 |
| EuroSAT | standard, 11 checkpoints | 0.660 | +0.015 [-0.016, +0.045] | 1.09 |
| EuroSAT | every round, 51 | 0.740 | +0.008 [-0.010, +0.027] | 1.04 |
| EuroSAT | every round, 51 | 0.660 | +0.015 [+0.000, +0.030] | 1.09 |
| CIFAR-10 | standard, 11 checkpoints | 0.547 | -0.002 [-0.008, +0.005] | 0.98 |
| Frozen head, 48 clients | standard | 0.843 | +0.008 [-0.001, +0.017] | 1.06 |
| Frozen head, 48 clients | standard | 0.714 | -0.005 [-0.015, +0.004] | 0.93 |

**Reading.**
- In every testable cell metric privacy is within a few hundredths of global DP. Its `d'` ratio is 0.93-1.09.
- **Every round.** With every round observed, metric privacy matches global DP at 0.740. At 0.660 it is at most about
  0.03 AUC leakier, a difference at the edge of the design's resolution. Under the 11-checkpoint attacker there is no
  detectable difference at either target.
- **Small federation.** In an 8-client federation the matched difference is +0.012 [-0.029, +0.053] and
  +0.000 [-0.039, +0.039] (Section 6).
- **Uninformative cells.**
  - CIFAR-10 at 0.319 is not testable.
  - On the frozen head with 480 clients, global DP is at chance (AUC 0.505 and 0.515). The one large point estimate
    there (+0.239) has an interval spanning [-0.137, +0.615].

**Why.** At equal accuracy the released models carry the same information about a client. How the noise was calibrated
does not change what the release contains.

**Global DP's own frontier on EuroSAT.**
- From 1x to 8x noise, the attack AUC falls by about 0.05 while accuracy falls from 0.786 to 0.543.
- At 16x the AUC is still 0.593 at accuracy 0.199.

Global DP removes client inference only where it removes the model.

## 5. Result A-7: the original claim in its own setting

**Table 2.** The paper's 3-client setting with a calibrated attacker (95% intervals).

| Configuration | AUC | Clipped pair bootstrap | Paper's statistic (median) |
|---|---|---|---|
| vanilla | 0.638 | [0.488, 0.795] | 0.749 |
| global DP, `z = 0.01` | 1.000 | [1.000, 1.000] | 0.853 |
| metric privacy, `z = 0.01` | 1.000 | [1.000, 1.000] | 0.888 |
| global DP, `z = 0.024` | 0.973 | [0.930, 1.000] | 0.498 |
| metric privacy, `z = 0.024` | 0.985 | [0.955, 1.000] | 0.813 |

**Reading.**
- The target client is identifiable under both mechanisms.
- The paper's own statistic can fall near or below 0.5 while the calibrated attacker succeeds (global DP at
  `z = 0.024`: 0.498 against 0.973).
- An AUC below 0.5 from a high-variance, fixed-direction statistic is not evidence of protection.
- Clipping the bootstrap to [0, 1] removes the published upper bounds above 1 (1.018, 1.014) and changes no
  conclusion.

## 6. Result A-4: the noise level is a side channel that adds nothing

Metric privacy's noise depends on the clients' models, so its realized level could reveal who took part.

| Federation size | What the noise-level attacker achieves |
|---|---|
| 3-5 clients | Strong: AUC 0.88-1.00 |
| 8 clients | Blind noise attacker reaches 0.669 on the largest clients |
| 32 clients | At chance (0.46-0.52) |

**Matched accuracy.** At 8 clients, metric privacy minus global DP is +0.012 [-0.029, +0.053] and
+0.000 [-0.039, +0.039], and the loss-only comparison is equivalent within 0.03. The channel is readable, but it does
not make metric privacy leakier than global DP at equal accuracy.

## 7. What does and does not beat global DP

### 7.1 Client subsampling: only under a secret schedule

**Figure 2** (`results/cia_v4/paper/figures/d4_threat_models.png`). *Claim: knowing the sampling schedule turns
subsampling from a defense into a liability.*

**EuroSAT, schedule secret (T-A).**
- Subsampling at `q = 0.25` leaks -0.102 [-0.164, -0.040] less than global DP at 0.740 (`d'` ratio 0.48).
- The composite (subsampling with logit adjustment) leaks -0.095 [-0.137, -0.053] less than metric privacy.
- Every schedule-blind attacker we tried leaves the composite at least 0.113 below metric privacy. That includes
  attackers that watch all 51 rounds and a mixture likelihood ratio given the true shift.

**EuroSAT, schedule known (T-B).** The same runs leak more than metric privacy: +0.097 [+0.042, +0.151], `d'` ratio
1.58.

**Can the schedule be inferred?**
- From the target's own loss trajectory: a two-parameter Gaussian model predicts the observed known-schedule AUCs
  (0.828 / 0.779 predicted, 0.820 / 0.788 observed). It puts blind inference at 0.551 / 0.533, against 0.52-0.55
  observed.
- From each round's cohort label mix: a decoder's per-round `d'` is 0.495, short of the 0.8 the pre-registered gate
  needed. The decoded schedule adds nothing (0.594 against the blind attacker's 0.592).

The model predicts that blind inference grows with training length (about 0.57 at 100 rounds, 0.66 at 500). This is an
extrapolation that remains untested.

**Other settings.**
- **CIFAR-10.** The advantage does not replicate at the 0.05 bar: -0.017 [-0.027, -0.007] at 0.547 under the standard
  attacker.
- **Frozen head with a meaningful guarantee (48 clients).** Subsampling is no better than global DP at 0.714
  (-0.007 [-0.050, +0.036]). It is worse with the schedule (+0.090 [+0.040, +0.140]).

### 7.2 Defenses that fail or fall short

- **Noise-side defenses** (calibration rules, noise shapes, correlated noise): leakage at matched accuracy depends on
  what the release carries, not how it is noised.
- **Hiding the label mix** with a prior-neutral update does not beat global DP on the frozen head: -0.032
  [-0.079, +0.015] at 0.843 and +0.007 at 0.714. Which classes a client holds stays visible.
- **Logit adjustment:** -0.038, short of 0.05.
- **Contribution caps and local-training variants:** no gain at matched accuracy.
- **Label-stratified aggregation (LSMA; v5):** averaging clipped per-class contributions over each class's holders
  hides the label mix on a model with fixed features, but it does not train a CNN from scratch: single-class local
  updates carry no contrastive signal, and the model stays at chance accuracy. Its benefit is limited to fixed
  features. [Numbers from the v5 reports once merged; a warm-start pilot is pending.]
- **Body-only personalization:** not measurable. No attacker reached a client through a released body without its head
  (update alignment 0.521, against 0.703 on the full model).

## 8. Discussion and limitations

**Attacker class.** Loss-trajectory attackers on released global models, plus a label-mix decoder. Side channels outside
the released models belong to T-B.

**Designs.**
- Absolute AUCs are conditional on the design and `R`; only within-design differences are interpreted.
- Runs are not bit-identical across GPUs (AUC within 0.004).

**Resolution.**
- The pair jackknife at 32 replicates resolves differences of about 0.03 AUC.
- The every-round difference at 0.660 (+0.015 [+0.000, +0.030]) sits at that edge.

**Scope of the negative defense results.** They bound the defense space for this attacker class and these settings.
They are not impossibility results.

**Practical message.** A practitioner who wants client-level protection at a given accuracy gains nothing from metric
privacy over global DP. Subsampling helps only if the sampling schedule is kept from every party the threat model
includes.

## 9. Conclusion

Metric privacy's data-dependent noise does not buy client-level protection beyond global DP at equal accuracy. This
holds:
- in three learning settings;
- against an attacker that watches every round;
- in small federations, where its noise level is itself readable.

Its original protection claim does not hold in its own setting. Among the defenses we tested, only client subsampling
reduces leakage at matched accuracy, and only while its schedule stays secret.

## Appendix: open items for the owner

- Related work and citations; author list; venue format.
- Settings table (Section 3) from the v2/v3 reports.
- Whether to include the analytic Gaussian model of schedule inference as a figure (`tables/z1_analytic_model.csv`).
- v5 results are not in this draft; they belong in a revision once the owner merges their branches. Summary and
  verified numbers: `research/cia_roadmap_v5/RESULTS_HANDOFF.md` (branch `docs/cia-v5-handoff`). Candidates:
  - A0 (`reports/cia_v5_a0_attackers.md`): A-3 holds under a class-resolved attacker on the head.
  - S1 (`reports/cia_v5_s1_lsma_head.md`): LSMA passes its gate on the head at one target.
  - S2 (`reports/cia_v5_s2_lsma_cnn.md`): LSMA does not train the EuroSAT CNN from scratch (decision 4: closed as a
    negative result, Section 7); a warm-start pilot is pending.
  - X2 (`reports/cia_v5_x2_canary_audit.md`): a canary audit gives metric privacy an empirical privacy level close to
    global DP's at matched accuracy (Section 8, or an appendix).
  - X1 (`reports/cia_v5_x1_dispersion_inflation.md`): an active participant can inflate metric privacy's distance and
    cut its noise several-fold (threat model T-C). This would add a threat model to Section 2 and a paragraph to
    Section 8: metric privacy's noise level is set by its participants.
  - V2 (`reports/cia_v5_v2_secret_submodels.md`) for the defenses that fall short (Section 7, second part).
