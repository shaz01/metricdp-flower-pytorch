# Metric Privacy Does Not Protect Clients Better Than Global DP: Auditing Client Inference in Federated Learning

*Working title; the owner picks the final title. Changed on 2026-12-12 to agree with item 16 (Section 5): in the original 3-client setting the matched comparison is inconclusive, so "Equal Accuracy, Equal Leakage", the previous working title, claims more than that setting shows. Checked again on 2026-12-13 against FEMNIST with metric privacy at 0.5x (decision 7): it agrees.*

*Draft 2 (roadmap v6, package W2, 2026-12-06): draft 1 of 2026-12-04 (roadmap v5, package W1; Section 8 added
2026-12-05) with the claim map of Section 1, Figures 3-5 and the v5 defense results (Section 7, defenses). It is not
final: `OWNER_REVIEW.md` lists what needs the owner. It contains no new numbers. Sections 1-7 quote `reports/cia_v4_paper_tables.md` (Q2), `results/cia_v4/sampling/WRITEUP.md` (Q3),
`research/cia_roadmap_v4/SUMMARY.md` or `research/cia_roadmap_v4/RESULTS_HANDOFF.md`; Section 8 quotes the committed v5
reports `reports/cia_v5_x1_dispersion_inflation.md` and `reports/cia_v5_x2_canary_audit.md`. `check_numbers.py` verifies
that every number appears in those sources. Author list, venue, related work citations and the reference list are left
for the owner.*

## Abstract

Metric privacy calibrates the server's Gaussian noise in differentially private federated learning to the observed
maximum distance between client models, and has been proposed as a way to protect individual clients at lower cost than
global differential privacy (DP). We audit that claim against client inference, where an attacker decides from the
released global models whether a given client took part. Three claims:

1. **At matched accuracy metric privacy is equivalent to global DP.** Randomized-inclusion audits with complementary
   replicate pairs, a calibrated likelihood-ratio attacker and a matched-accuracy statistic find differences within
   +-0.03 AUC in the cells the design can resolve, on EuroSAT, CIFAR-10, a frozen-feature head, an 8-client federation
   and FEMNIST with writers as clients (-0.003 [-0.016, +0.011] at accuracy 0.318).
   In the original paper's 3-client setting, with the participant count hidden, the comparison is inconclusive
   (+0.031 [-0.057, +0.120] at the paper's accuracy): neither equal nor greater leakage is shown there. No setting shows
   metric privacy leaking less at a useful accuracy; only at FEMNIST's near-chance target (accuracy 0.063) is metric
   privacy lower, by -0.033 [-0.064, -0.002].
2. **The original paper's 3-client setting is not evidence of protection, but it also leaks the participant count.**
   There a calibrated attacker identifies the target client under both mechanisms (calibrated AUC 0.973-1.000). The
   noise level in that setting reveals the number of participants (3 with the target, 2 without) under global DP as well
   as metric privacy, so part of that AUC may be the count and not the client's data. With the count hidden (a fixed noise denominator) the
   target stays identifiable under both, less surely under global DP: 0.845 [0.705, 0.985] against metric privacy's
   1.000 at the paper's noise, and 0.780 [0.596, 0.964] against 0.912 [0.831, 0.994] at the paper's accuracy, where our
   pre-registered reading gives no verdict.
3. **An active participant can cut the noise.** One participant that inflates the spread of its model shrinks the noise
   several-fold; measuring the spread on clipped models or with a private median repairs it at a cost in accuracy.

The details follow as findings.

**Finding 1.** At matched accuracy, metric privacy leaks like global DP. This holds:
- on EuroSAT with a CNN, including an attacker that watches all 51 rounds (+0.008 [-0.010, +0.027] AUC at accuracy
  0.740);
- on CIFAR-10;
- on a frozen-feature head with a meaningful guarantee;
- in an 8-client federation;
- on FEMNIST by writer, with natural feature skew (-0.003 [-0.016, +0.011] at accuracy 0.318).

At FEMNIST's second target, accuracy 0.063, both mechanisms' models are near chance; there metric privacy is lower by
-0.033 [-0.064, -0.002] (two-way bootstrap [-0.061, +0.006]), which we do not read as protection.

It is not resolved in the original paper's 3-client setting with the count hidden: +0.031 [-0.057, +0.120] at accuracy
0.690, "inconclusive" by our pre-registered rule (Section 5). In no setting does metric privacy leak less at a useful accuracy.

Across all testable comparisons the ratio of separabilities (`d'`) is 0.93-1.09.

**Finding 2.** The original paper's protection claim fails in its own 3-client setting. The target client is
identifiable under both mechanisms (calibrated AUC 0.973-1.000).

**Finding 3.** Metric privacy's data-dependent noise level is readable in small federations. At 8 clients it adds nothing
to the attack at matched accuracy. At 3 clients with the count hidden it stays readable (noise-level attacker
0.841-0.910), and whether it adds leakage at matched accuracy is undecided (Finding 1).

**Finding 4.** We then ask what does beat global DP. Client subsampling protects only while the sampling schedule is
secret: about 0.11 AUC less leakage on EuroSAT against schedule-blind attackers, but +0.097 [+0.042, +0.151] more when
the schedule is known. It does not replicate on CIFAR-10. Noise-shaping, label-channel and local-training defenses fail
or fall short.

**Finding 5 (active attacker, kept apart).** Metric privacy's noise is set by what participants submit. One
participant that inflates the model spread cuts the noise several-fold: on EuroSAT, the attack AUC rises to vanilla's
level (0.719 against 0.723). Measuring the spread on clipped models, or with a private median, repairs it at a cost in
accuracy. A canary audit gives metric privacy the empirical privacy level it never had: close to global DP's at
matched accuracy.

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
2. **The audit result (A-3).** Metric privacy is equivalent to global DP at matched accuracy across four learning
   settings, an every-round attacker and a small federation (Section 4).
3. **A re-examination of the original claim (A-7), with its count channel.** In the paper's own 3-client setting, a
   calibrated attacker identifies the target client under both mechanisms and the published statistic is a single draw of
   a high-variance quantity; but the noise level there also reveals the participant count under global DP as well as
   metric privacy, so the setting cannot by itself separate leakage of the client's data from the count (Section 5).
4. **Metric privacy's specific side channel, its noise level (A-4)** (Section 6). It is readable with few clients; at 8
   clients it adds no leakage at matched accuracy, and at 3 clients the matched comparison is inconclusive (Section 5).
5. **What does and does not beat global DP** (Section 7). Client subsampling helps only under a secret schedule, and
   the gap between schedule-blind and schedule-knowing attackers is measured at matched accuracy. Noise-side,
   label-channel and local-training defenses fail or fall short.
6. **An active attack on the calibration and its repairs** (Section 8, threat model T-C, reported apart from every
   passive result), and a canary-based empirical privacy level for both mechanisms.

**Claim map.** The paper's spine, with the threat model of each claim (T-A, T-B and T-C are defined in Section 2):

| # | Claim | Evidence (setting, key number) | Section | Threat model |
|---|---|---|---|---|
| A-3 | At matched accuracy metric privacy leaks like global DP | EuroSAT, every round: +0.008 [-0.010, +0.027] at 0.740; CIFAR-10, frozen head, 8 clients and FEMNIST (-0.003 [-0.016, +0.011] at 0.318) agree; `d'` ratios 0.93-1.09 | 4 | passive |
| A-7 | The original paper's 3-client protection claim fails in its own setting | calibrated AUC 0.973-1.000 under both mechanisms; the paper's statistic is a single draw | 5 | passive |
| A-7m | With the count hidden, the 3-client setting cannot decide between equal and more leakage at matched accuracy | +0.031 [-0.057, +0.120] at 0.690, inconclusive | 5 | passive |
| A-4, Q7 | Metric privacy's noise level is readable in small federations; at 8 clients it adds nothing at matched accuracy | 8 clients, combined attacker +0.012 [-0.029, +0.053] at 0.614 | 6 | passive |
| D-3, D-4 | Subsampling protects only while the schedule is secret | composite -0.122 [-0.158, -0.086] (T-A) against +0.097 [+0.042, +0.151] (T-B) | 7 (subsampling) | T-A and T-B |
| D-bound | The defense space for this attacker class is bounded; LSMA works on fixed features only | LSMA on the frozen head -0.101 [-0.136, -0.065] against global DP at 0.843, not at 0.714; at chance accuracy on a CNN | 7 (defenses) | passive |
| X1, X2 | An active participant removes most of metric privacy's noise; a canary audit gives both mechanisms an empirical level | noise cut to 15-18%, AUC 0.719 against vanilla 0.723; empirical `mu` 33.6 against 37.5 at 0.660 | 8 | **T-C, apart** |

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

**Active participant (T-C; Section 8 only).** One participant, not the target, follows the protocol except for what it
submits. T-C results are kept apart from the passive results above and never enter a passive comparison.

[Owner: related work on client inference, membership inference in federated learning, auditing DP (including one-shot
canary audits) and amplification by subsampling. The principle that amplification needs a secret sample is known; cite
it here.]

## 3. Audit methodology

**A measurement pitfall that shaped the design.** In the repository's earlier measurements the IN and OUT trajectories
of one seed ran the *same* server-side random sequence, so they drew the same DP noise: the realized-noise correlation between
IN and OUT of one seed was 0.925 to 0.997 at 48 clients (median 0.984), against about 0 for different seeds
(`research/cia_roadmap_v2/REVIEW.md`, Finding 1). Paired scores then cancel the noise, and the apparent finding that "leakage barely
responds to noise" was partly an artifact of the pairing. Every comparison in this paper therefore uses independent seeds for the two
worlds, which is what randomized inclusion with complementary pairs below provides. We believe this pitfall applies to any
audit that compares a trajectory with and without a client under one seed.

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

| Setting | Attacker | Target accuracy | Difference [97.5%] | `d'` ratio | Within +-0.03? |
|---|---|---|---|---|---|
| EuroSAT | standard, 11 checkpoints | 0.740 | -0.000 [-0.019, +0.018] | 1.00 | yes |
| EuroSAT | standard, 11 checkpoints | 0.660 | +0.015 [-0.016, +0.045] | 1.09 | no: inconclusive (upper bound +0.045) |
| EuroSAT | every round, 51 | 0.740 | +0.008 [-0.010, +0.027] | 1.04 | yes |
| EuroSAT | every round, 51 | 0.660 | +0.015 [+0.000, +0.030] | 1.09 | at the edge (upper bound +0.030) |
| CIFAR-10 | standard, 11 checkpoints | 0.547 | -0.002 [-0.008, +0.005] | 0.98 | yes |
| Frozen head, 48 clients | standard | 0.843 | +0.008 [-0.001, +0.017] | 1.06 | yes |
| Frozen head, 48 clients | standard | 0.714 | -0.005 [-0.015, +0.004] | 0.93 | yes |
| Frozen head, 6 clients | standard | 0.619 | +0.007 [+0.002, +0.012] | 1.03 | yes |
| Frozen head, 6 clients | standard | 0.807 | -0.013 [-0.017, -0.009] | 0.942 | yes |
| FEMNIST by writer | standard, 11 checkpoints | 0.318 | -0.003 [-0.016, +0.011] | 0.98 | yes |
| FEMNIST by writer | standard, 11 checkpoints | 0.063 | -0.033 [-0.064, -0.002] | 0.71 | no: metric privacy lower, near-chance models |

*The FEMNIST rows (`reports/cia_v6_a1_femnist.md`; 48 writers, 32 candidates, `R = 32`, 50 rounds, the P3 design)
have a valid attacker (vanilla 0.838 [0.804, 0.873]) but a narrow testable range: global DP's accuracy falls from 0.477
at 1x to 0.063 at 4x, and metric privacy's from 0.467 at 0.5x to 0.049 at 4x (metric privacy's 0.5x level was added so
that the 0.318 target is bracketed). At 0.318 the two-way bootstrap interval [-0.024, +0.017] also lies inside +-0.03.
The 0.063 cell compares barely trained models, and its two-way bootstrap interval [-0.061, +0.006] includes 0.*

*The 6-client rows come from the v6 small-federation screen (256 complementary pairs, fixed denominator 6;
`reports/cia_v6_a1_attack.md`, item 7): the pair-jackknife interval lies inside +-0.03, while the two-way bootstrap
interval ([-0.019, +0.039] and [-0.042, +0.038]) does not, so the equivalence statement rests on the jackknife.*

**Equivalence reading.** The 0.03 AUC margin is the margin the v2-v4 gates fixed in advance (roadmap v6, Section 5); we state it here as the margin of an equivalence test: two mechanisms are *equivalent* in a
cell if the 97.5% interval of their difference lies inside +-0.03. Eight of the eleven cells are equivalent. The
0.660 cell under the standard attacker is inconclusive (its interval reaches +0.045), and the 0.660 every-round cell sits
exactly at the edge (+0.015 [+0.000, +0.030]); both point towards metric privacy leaking slightly *more*, never less.
No cell at a useful accuracy shows metric privacy better by more than the margin; the one cell that does is FEMNIST at
accuracy 0.063, with near-chance models. The 8-client cells (+0.012 [-0.029, +0.053] and
+0.000 [-0.039, +0.039]) are inconclusive, not equivalent.

**Reading.**
- In every testable cell at a useful accuracy metric privacy is within a few hundredths of global DP. Its `d'` ratio is
  0.93-1.09 there (0.71 in the near-chance FEMNIST cell).
- **Every round.** With every round observed, metric privacy matches global DP at 0.740. At 0.660 it is at most about
  0.03 AUC leakier, a difference at the edge of the design's resolution. Under the 11-checkpoint attacker there is no
  detectable difference at either target.
- **Small federation.** In an 8-client federation the matched difference is +0.012 [-0.029, +0.053] and
  +0.000 [-0.039, +0.039] (Section 6).
- **Uninformative cells.**
  - CIFAR-10 at 0.319 is not testable.
  - FEMNIST at 0.063: metric privacy lower by -0.033 [-0.064, -0.002], at an accuracy where neither mechanism's model is
    useful; we do not read it as protection.
  - On the frozen head with 480 clients, global DP is at chance (AUC 0.505 and 0.515). The one large point estimate
    there (+0.239) has an interval spanning [-0.137, +0.615].

**Why.** At equal accuracy the released models carry the same information about a client. How the noise was calibrated
does not change what the release contains.

**An analytic reading (Gaussian model, `research/cia_roadmap_v4/ANALYSIS.md`).** Model one round's release as the clean
aggregate plus Gaussian noise of standard deviation `sigma_t`, and a client as shifting the clean aggregate by at most its
clipped contribution `Delta` (the same for both mechanisms). The Neyman-Pearson test between the worlds then has
separability `d'_t = Delta / sigma_t` per round, and rounds add: `d'^2 = sum_t Delta^2 / sigma_t^2`. Accuracy, to first order, falls with the total
noise energy `sum_t sigma_t^2`. For a fixed total noise energy `sum_t 1/sigma_t^2` is smallest when every `sigma_t` is equal
(Cauchy-Schwarz: `sum 1/sigma_t^2 >= T^2 / sum sigma_t^2`). So a noise level that varies with the data, as metric privacy's does, can
only match or exceed the leakage of constant noise (global DP) at equal noise energy, never fall below it; if the noise level is
the *only* thing that differs, the matched difference is non-negative, and it is zero when the level barely varies. This is
what the data show: metric privacy's `d'` ratio against global DP is 0.93-1.09, within the sampling error of the design. **Assumptions:**
accuracy depends on the noise only through its energy; the clipped contribution `Delta` is equal in both mechanisms; the
attacker's test is the optimal one, so a weaker attacker (ours) sees less. Where they fail (a mechanism that changes `Delta`,
or the noise's direction, not just its level) the argument says nothing, which is why the subsampling and label-channel
defenses of Section 7 are tested empirically.

**Global DP's own frontier on EuroSAT.**
- From 1x to 8x noise, the attack AUC falls by about 0.05 while accuracy falls from 0.786 to 0.543.
- At 16x the AUC is still 0.593 at accuracy 0.199.

Global DP removes client inference only where it removes the model.

## 5. Result A-7: the original claim in its own setting

**Figure 3** (`research/cia_paper_draft/figures/a7_three_client.png`). *Claim: the paper's statistic can sit at or
below 0.5 while a calibrated attacker identifies the client.* Calibrated AUC with its 95% interval beside the paper's
statistic (median and 5th-95th percentile over the 20 pairs), for the five configurations of Table 2.

**Table 2.** The paper's 3-client setting with a calibrated attacker (95% intervals).

| Configuration | AUC | Clipped pair bootstrap | Paper's statistic (median) |
|---|---|---|---|
| vanilla | 0.638 | [0.488, 0.795] | 0.749 |
| global DP, `z = 0.01` | 1.000 | [1.000, 1.000] | 0.853 |
| metric privacy, `z = 0.01` | 1.000 | [1.000, 1.000] | 0.888 |
| global DP, `z = 0.024` | 0.973 | [0.930, 1.000] | 0.498 |
| metric privacy, `z = 0.024` | 0.985 | [0.955, 1.000] | 0.813 |

**The count channel (applies to global DP as well).** In this setting the noise standard deviation is `z C / (n_t d_t)`
with `n_t` the number of participants: 3 in the IN worlds and 2 in the OUT worlds. A noise-level-only attacker therefore
separates IN from OUT perfectly under both global DP and metric privacy, so the calibrated AUCs in Table 2 may include the
participant count read from the noise level, not only the client's data. The original paper does not discuss this. Item 15
reruns the setting with a fixed denominator (a secret participant count, the same noise law in both worlds; 20 pairs per
configuration, all worlds trained on one machine).

**Table 2b.** The same setting with the count hidden (calibrated AUC, 95% intervals; the noise-level-only attacker is at
0.500 for global DP, because its noise no longer depends on the count).

| Configuration | Fixed denominator | Count readable (Table 2) | Noise-level-only attacker |
|---|---|---|---|
| global DP, `z = 0.01` | 0.845 [0.705, 0.985] | 1.000 | 0.500 |
| metric privacy, `z = 0.01` | 1.000 [1.000, 1.000] | 1.000 | 0.910 [0.804, 1.016] |
| global DP, `z = 0.024` | 0.780 [0.596, 0.964] | 0.973 | 0.500 |
| metric privacy, `z = 0.024` | 0.912 [0.831, 0.994] | 0.985 | 0.900 [0.811, 0.989] |

Our pre-registered reading gives **no verdict at the paper's accuracy** (`z = 0.024`: metric privacy's lower bound is
above 0.65, global DP's, 0.596, is not) and "A-7 stands without the count channel" at the paper's noise (`z = 0.01`). Every
interval lies above 0.5, and the clean-shadow attacker still identifies the target (0.988-1.000). Global DP's AUC is lower
with the count hidden, so part of its figure in Table 2 depended on the count; 20 pairs do not measure that part precisely.
Metric privacy keeps a channel of its own: its noise level still separates IN from OUT (0.900-0.910) through the distance
factor. Hiding the count also lowers the OUT worlds' noise, so accuracy moves (global DP at `z = 0.024`, OUT: 0.723 against
0.617), and the accuracies differ between mechanisms, so this table makes no mechanism comparison.

**At matched accuracy (item 16).** We then compare the mechanisms with the count hidden at equal accuracy, with the
statistic of Section 4: each mechanism's calibrated AUC interpolated in accuracy (the paper's statistic, rounds 16-20)
at a common target, the difference jackknifed over 44 pairs at 97.5%. The levels are global DP at `z` = 0.01 and 0.024
and metric privacy at `z` = 0.024 and 0.050; every world is trained on one machine. The pre-registered reading is "leaks
more" if the interval lies above 0 and the estimate is at least 0.05, "equivalent" if it lies within +-0.05, otherwise
"inconclusive".

**Table 2c.** Metric privacy minus global DP at matched accuracy, count hidden (97.5% intervals).

| Target accuracy | Pairs | Metric privacy | Global DP | Difference | Reading |
|---|---|---|---|---|---|
| 0.690 (paper's accuracy) | 44 | 0.907 | 0.875 | +0.031 [-0.057, +0.120] | inconclusive |
| 0.724 (IN and OUT accuracy pooled) | 44 | 0.912 | 0.878 | +0.035 [-0.051, +0.120] | inconclusive |
| 0.93 | 20 | 0.940 | 0.842 | +0.098 [-0.038, +0.235] | inconclusive |

At equal accuracy both mechanisms still identify the target (0.875-0.912). Metric privacy is higher in every comparison,
but no interval excludes 0, and every interval is wider than +-0.05, so this setting cannot show equivalence either. Its
noise level stays readable (0.841-0.910) without a measurable gain for the loss attacker. At metric privacy's highest
noise some models diverged (collapsed rounds in 16 of 88 worlds, all in the last five rounds); the report gives the
details (`reports/cia_v6_a7_matched.md`).

**Reading.**
- The target client is identifiable under both mechanisms, with the count channel open (above).
- The paper's own statistic can fall near or below 0.5 while the calibrated attacker succeeds (global DP at
  `z = 0.024`: 0.498 against 0.973).
- An AUC below 0.5 from a high-variance, fixed-direction statistic is not evidence of protection.
- Clipping the bootstrap to [0, 1] removes the published upper bounds above 1 (1.018, 1.014) and changes no
  conclusion.

## 6. Result A-4: the noise level is a side channel that adds nothing at 8 clients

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

The model predicts that blind inference grows with training length (about 0.57 at 100 rounds, 0.66 at 500). We tested
the 100-round prediction in v5 (64 runs): the best blind attacker reaches 0.537 [0.492, 0.581] and 0.534 [0.501, 0.567]
against the model's 0.562 and 0.549, so the prediction holds at both noise levels, while a known-schedule attacker
reaches 0.885 and 0.852. The 500-round value remains an untested extrapolation.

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
  updates carry no contrastive signal, and the model stays near chance accuracy (mean final 0.114 at the noise where
  global DP reaches 0.728, and 0.151 with no server noise). Its benefit is limited to fixed features, and to
  label-skew-dominated data: once clients also differ within classes (a fixed per-client feature transform on
  EuroSAT), an attacker that knows only the label mix falls -0.051 [-0.078, -0.025] below one with real shadow records
  (0.699 against 0.750), against -0.009 [-0.028, +0.009] without the transform. On FEMNIST, where clients are writers,
  the label-mix attacker falls -0.191 [-0.272, -0.110] below the real-record attacker (0.647 against 0.838). **On the frozen head** (Figure 5;
  48 clients, `R = 64`, strongest of four attackers) LSMA leaks less than global DP at matched accuracy 0.843:
  -0.101 [-0.136, -0.065] against global DP, -0.107 [-0.141, -0.072] against metric privacy, -0.069 [-0.106, -0.033]
  against the prior-neutral update and -0.088 [-0.122, -0.053] against a fixed-denominator control. At 0.714 it does
  not: +0.015 [-0.030, +0.059] against global DP. Exact counts leak about as much as noisy counts at 0.843, so the
  protection comes from the per-class normalization, not the count noise. Its formal guarantee is weak (worst-case
  `mu` 6.34 at the noise where global DP has `mu` 2), and no rare-class holders exist in that panel (fewest holders of
  a class: 22). Starting LSMA from a model already trained to 0.535-0.589 by ten rounds of global DP does not
  help: the accuracy falls to chance within a few rounds of the switch (0.136 and 0.144 at round 50).
- **Secret submodels** (each client updates one secret block of the head per round; v5 V2): at most -0.033
  [-0.054, -0.013] below global DP (4 blocks at 0.714), and leakier than global DP once the assignment is known.
- **Body-only personalization:** not measurable. No attacker reached a client through a released body without its head
  (update alignment 0.521, against 0.703 on the full model).

**Figure 5** (`research/cia_paper_draft/figures/lsma_head.png`). *Claim: on a frozen head LSMA leaks less than global
DP at accuracy 0.843, and the gain disappears at 0.714.* Attack AUC (standard attacker) against mean final accuracy for
global DP, metric privacy, the prior-neutral update and LSMA.

### 7.3 Two checks that change no comparison

- **Release policy (v5 V1).** Hiding intermediate models helps global DP and metric privacy equally: the final-only view
  cuts matched AUC by -0.095 [-0.138, -0.053] (global DP) and -0.105 [-0.142, -0.067] (metric privacy) at 0.740, the
  composite only -0.022 [-0.065, +0.020]. A-3 holds in every view.
- **Other attackers (v5 A0).** A class-resolved loss attacker equals the standard one on both mechanisms; two attackers
  adapted from the literature do not beat the label-matched surrogate under noise.

## 8. Active attacker: dispersion inflation (T-C)

This section is the only one with an active participant. Its numbers stand apart from Sections 4-7.

**Attack.** Metric privacy's noise is `z C / (N d_t)`, with `d_t` the largest pairwise distance between submitted
models. One participant (not the target) adds a large vector to its submission, of size `lambda sqrt(2) s_t` in the
mechanism's metric, with `s_t` its own update size and a random direction per layer. The server clips its update like
any other, so its own influence on the model stays bounded, but `d_t` grows and the noise shrinks for every client.
The attacker needs no knowledge of the other clients. We use `lambda = 10`.

**Frozen head** (48 clients, `R = 32`; vanilla 0.921). At global DP's `mu = 2`, inflating every round cuts metric
privacy's noise standard deviation from 0.0331 to 0.0071 and lifts the attack AUC from 0.631 to 0.810 (`mu = 4`: 0.708
to 0.865). At matched accuracy this mostly moves metric privacy along global DP's curve (+0.024 [-0.001, +0.050] at
0.843), because less noise also buys accuracy. Inflating in alternate rounds does not: the low-noise rounds leak and the
noisy rounds hold accuracy back, so metric privacy then leaks clearly more than global DP at matched accuracy (+0.099
[+0.051, +0.148] at 0.843, +0.083 [+0.038, +0.128] at 0.714). A change in the attacker's schedule turns "equivalent to
global DP" into "worse".

**EuroSAT CNN** (P3's design, `R = 32`; vanilla accuracy 0.803, AUC 0.723).

| Metric privacy | Accuracy | AUC | Noise / unattacked | Attacked - vanilla |
|---|---|---|---|---|
| 2x, unattacked | 0.678 | 0.679 | | |
| 2x, attacked | 0.794 | 0.719 | 0.15 | -0.005 [-0.026, +0.016] |
| 4x, unattacked | 0.606 | 0.685 | | |
| 4x, attacked | 0.783 | 0.719 | 0.18 | -0.005 [-0.031, +0.022] |
| 4x, repair (a), attacked | 0.676 | 0.671 | 0.58 | -0.052 [-0.086, -0.018] |

One participant reduces the noise to 15-18% of its configured level; the attack AUC reaches vanilla's level and global
DP 1x's at the same accuracy (0.785 / 0.720). Our pre-registered rule for "protection removed" (the interval of
attacked minus vanilla above -0.02) is not met at `R = 32` or at `R = 64` (-0.009 [-0.022, +0.005] at 2x, -0.013 [-0.030, +0.004]
at 4x): the estimates sit at vanilla, with no excess over it, but the intervals still reach below -0.02. On this design global DP's own curve is flat near vanilla, which limits how far any attack can be told
apart from "removed".

**Figure 4** (`research/cia_paper_draft/figures/x1_eurosat.png`). *Claim: one participant cuts metric privacy's noise
to 15-18% of its configured level and lifts the AUC to vanilla's level.* Attacked against unattacked AUC at 2x and 4x,
and the noise as a share of the unattacked level, with repair (a) at 4x.

**Repairs.** (a) Measure `d_t` on clipped models, so `d_t <= 2C`. (b) Replace the maximum with a differentially private
median of the distances. Both neutralize the attack on the head (attacked within 0.03 AUC of unattacked) and sit on
or just above global DP's curve at matched accuracy (+0.012 [+0.001, +0.023] and +0.004 [-0.046, +0.054] at 0.843).
Both cost
accuracy at a given `z` (head, `mu = 2`: 0.688 and 0.736 against 0.830 for metric privacy), giving up the accuracy
advantage that motivated metric privacy. On the CNN, repair (a) holds (table), although the attacker can still push
`d_t` up to its bound (noise at 58% of the configured level).

**Canary audit: an empirical privacy level.** Metric privacy has no formal privacy parameter. We insert 100 canary
clients server-side (each returning a fixed random direction of a real client's size every round; 200 unobserved
canaries as the reference) and estimate `mu` from all 50 iterates (Andrew et al., one-shot audit), on EuroSAT with three
seeds. On global DP the estimate recovers the formal `mu` (ratios 0.91, 0.97, 0.99 at 1x, 2x, 4x). At matched
accuracy 0.660, metric privacy's estimate is 33.6 against global DP's 37.5, within the comparison's resolution, in
line with Section 4. Both are far from a meaningful guarantee on this design. Letting the canaries enter metric
privacy's distance raises the estimate at a fixed noise ratio (79.0 to 91.0 at 1x) by lowering the noise, but not at
matched accuracy (33.4 at 0.660). An audit of metric privacy must therefore keep its canaries out of `d_t`, or it
measures a different noise level from the one deployed.

**Reading.** Metric privacy hands the noise level to its participants. Under T-C its protection holds only with a
repair, and the repairs make it a variant of global DP. The passive result of Section 4 (equivalence at matched
accuracy) is the best case.

## 9. Discussion and limitations

**Attacker class.** Loss-trajectory attackers on released global models, plus a label-mix decoder. Side channels outside
the released models belong to T-B.

**Designs.**
- Absolute AUCs are conditional on the design and `R`; only within-design differences are interpreted.
- Runs are not bit-identical across GPUs (AUC within 0.004).

**Resolution.**
- The pair jackknife at 32 replicates resolves differences of about 0.03 AUC.
- The every-round difference at 0.660 (+0.015 [+0.000, +0.030]) sits at that edge.

**Objections a reviewer will raise, and what answers them.**
- *One small CNN per dataset, 50 rounds, 48 slots.* The frozen head and CIFAR-10 agree with EuroSAT; larger models
  and longer training are untested (blind schedule inference at 500 rounds is a model extrapolation).
- *The attacker class is loss and gradient-alignment on released models.* A stronger attacker could separate the
  mechanisms; A0's additions did not.
- *No formal guarantee anywhere useful.* Stated: the guarantee is vacuous on the CNN, and meaningful only on the frozen head.
- *The active attack's "removed" rule is not met at `R = 32` or `R = 64`.* Reported as such; the estimates sit at vanilla and the
  intervals still reach just below -0.02.
- *Cross-silo.* In the original paper's 3-client regime the loss attacker saturates for both mechanisms, so the A-3
  instrument cannot compare them there (Section 5).

**Scope of the negative defense results.** They bound the defense space for this attacker class and these settings.
They are not impossibility results.

**Practical message.** A practitioner who wants client-level protection at a given accuracy gains nothing from metric
privacy over global DP, and against an active participant metric privacy needs a repair (Section 8). Subsampling helps
only if the sampling schedule is kept from every party the threat model includes.

## 10. Conclusion

Metric privacy's data-dependent noise does not buy client-level protection beyond global DP at equal accuracy. This
holds:
- in four learning settings, including natural feature skew (FEMNIST by writer);
- against an attacker that watches every round;
- in an 8-client federation, where its noise level is itself readable.

In the original 3-client setting, with the participant count hidden, we cannot decide between equal and somewhat greater
leakage at matched accuracy (Section 5).

Its original protection claim does not hold in its own setting. Among the defenses we tested, only client subsampling
reduces leakage at matched accuracy, and only while its schedule stays secret.

## Appendix: open items for the owner

- Related work and citations; author list; venue format.
- Settings table (Section 3) from the v2/v3 reports.
- Whether to include the analytic Gaussian model of schedule inference as a figure (`tables/z1_analytic_model.csv`).
- v5 results are in Section 7 (defenses) and Section 8 (draft 2). Open decisions and review points: `OWNER_REVIEW.md`.
- v6 results (L1: LSMA on CIFAR-10 and a rare-class panel; A1: the attack in the 3-client setting, stealth, repair (b))
  enter this draft when their reports are committed. The standalone attack paper is a separate draft
  (`research/cia_attack_paper_draft/`).
