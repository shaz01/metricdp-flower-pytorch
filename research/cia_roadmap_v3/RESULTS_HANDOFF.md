# Research findings: client inference against metric privacy in federated learning

Results handoff for CIA roadmap v3 (R1, part 1), written 2026-11-28 after the last v3 package closed. It is
cumulative: it carries forward the corrected v2 handoff (`research/cia_roadmap_v2/RESULTS_HANDOFF.md`) and adds every
v3 result.

**Purpose.** A self-contained input for planning future research directions. Every number is quoted from a committed
report or analysis file (Section 10). Nothing here is new; where this document goes beyond the reports (Section 9), it
says so.

## 0. Summary

A published federated-learning (FL) defense, "metric privacy" (Sáinz-Pardo Díaz et al., *Knowledge-Based Systems*
343:115993, 2026), scales server-side Gaussian noise by the maximum pairwise distance between client models. It
reports better accuracy than global differential privacy (DP) and protection against client inference attacks (CIA)
comparable to it. This project audited both claims and tested defenses against client inference.

**What holds (the audit):**
1. **At matched accuracy, metric privacy leaks like global DP, in three settings.** EuroSAT (equivalent within ±0.03
   at 0.740 accuracy), CIFAR-10 (-0.002 [-0.008, 0.005] at 0.547) and a frozen-feature head where global DP has a
   meaningful guarantee (equivalent at both targets). Its accuracy advantage is a rescaling of the noise.
2. **The paper's protection claim fails in its own setting.** Replayed 20 times with independent randomness, the
   paper's 3-client setting lets a calibrated attacker identify the target client: AUC 1.000 under both DP mechanisms
   at the paper's noise, and 0.973 / 0.985 at the noise that reproduces its accuracy. The paper's AUCs (0.397, 0.493)
   are single draws of a high-variance statistic; at the paper's accuracy that statistic ranges 0.366-0.646 over the
   20 replays.
3. **Supporting results:** this project's earlier measurement shared private randomness between the compared worlds,
   which made DP leakage look insensitive to noise; metric privacy's noise level is a side channel in small
   federations; its formal repair is never better than global DP at a matched guarantee.

**What does not hold (the defense):**
4. **Client subsampling with logit adjustment ("the composite") does not robustly beat metric privacy.** It passed on
   EuroSAT under the standard attacker (about -0.10 AUC at matched accuracy). But it fails to replicate on CIFAR-10,
   gives no advantage in the formal regime, and reverses on EuroSAT once the attacker knows the sampling schedule and
   sees every round (+0.097 [0.042, 0.151]: the composite leaks *more*). The owner put that attacker in scope.

**What was learned about measurement:**
5. The randomized-inclusion audit measures an absolute AUC that depends on the number of active clients and on the
   number of replicates `R`; comparisons within one design and one `R` are valid. Uncalibrated, fixed-direction
   attack statistics can fall below 0.5 while the worlds are almost perfectly separable.

**Open decision:** the paper form. The roadmap's own rule for this outcome asks the owner to reconsider the hybrid
paper (audit spine plus a positive defense section); with D-4 failing, the evidence supports an audit-only paper.

## 1. Setting

### 1.1 The audited mechanism and its competitors

- **Metric privacy.** Server noise per round `sigma_t = z C / (n_t d_t)`, with `d_t` the maximum pairwise distance
  between client models, `C` the clipping norm, `n_t` the number of participants. It has no formal guarantee (the
  journal version says it uses metric privacy only to guide calibration).
- **Global DP.** Client-level DP-FedAvg (McMahan et al. 2018), noise `z C / n`.
- **Private median.** A repaired variant from this project's earlier programme: a privately released median distance
  instead of the maximum, with a proven GDP guarantee.
- **Client subsampling (B1).** Poisson sampling with rate `q` per round; release denominator `q N`; noise `r C` on the
  average.
- **The composite (C1).** Subsampling at `q = 0.25` with logit adjustment in the local loss
  (`CE(softmax(f(x) + tau log pi_client))`, `tau = 1`).
- **The paper's evidence:** Table 13, 3-client Alzheimer MRI: AUC vanilla 0.890, global DP 0.397, metric privacy 0.493,
  from one IN and one OUT trajectory each, pooling 20 checkpoint scores.

### 1.2 Threat model

A curious participant holds a shadow sample of a target client's data (10% of its records), sees the released global
models and decides whether the target's dataset took part in training (client-level membership). Since owner decision
8 (2026-11-08), an attacker who knows or can infer the rounds in which the target would be sampled is in scope.
Attackers that observe individual client updates are out of scope.

### 1.3 Measurement standard (v2, with v3 additions)

1. **Independent private randomness between the IN and OUT worlds** (server noise, client seeds, inclusion of other
   clients). Public randomness (initial model, partition, evaluation sets) may be shared.
2. **Randomized inclusion** (after Steinke et al. 2023 and Andrew et al. 2023): 48 client slots, 32 fixed candidate
   clients (top decile by exposure plus 27 by size quantile), 16 of them IN per replicate, each IN in half the
   replicates; 16 other clients always take part, so 32 are active. `R = 32` replicates give 1,024 trials per
   configuration.
3. **Primary attacker:** a per-candidate Gaussian likelihood ratio on the shadow-loss trajectory at 11 checkpoints
   (rounds 0, 5, ..., 50), LiRA-style with difficulty calibration, fitted leave-one-replicate-out with balanced
   references.
4. **Matched-accuracy statistic:** each mechanism's AUC is a curve in mean final accuracy, linear between noise levels;
   the comparison is `AUC_X(a*) - AUC_Y(a*)` at target accuracies; gate interval a pair jackknife at 97.5%, two-way
   bootstrap alongside. **"Beats"** means at least 0.05 lower with the interval below 0. Paired differences are
   detectable at about 0.03-0.04 (all candidates) and 0.09-0.10 (top decile); unpaired at about 0.09.
5. **v3 additions:** the design statement is copied from run manifests; every subsampled mechanism is also scored by a
   sampling-aware attacker; subsampled runs log shadow losses at every round; a target outside a curve's range is "not
   testable" and never counts as a pass; fairness (lowest-client accuracy at the targets) is reported; every new
   analysis first reproduces a published number to 3 decimals.

### 1.4 Data and models

- **EuroSAT** (main): 10-class satellite images, 48 slots, label-Dirichlet alpha 0.3, layout seed 42; a small CNN
  (289,194 parameters); 50 rounds, 5 local epochs, clip 5, equal weights.
- **CIFAR-10** (v3 replication): the same design and regime, 10 classes, alpha 0.3, 50 rounds.
- **Alzheimer MRI:** 48 slots at alpha 1.0 and 100 rounds (v2 replication); 3 clients in the paper's own setting (v3).
- **Frozen-feature head** (formal regime): a linear head (5,130 parameters) on frozen public ResNet-18 features of
  EuroSAT, 20 public images, 10 rounds, 48 real clients or 480 pseudo-clients.

### 1.5 Programme history

| Stage | Dates | Content |
|---|---|---|
| Reproduction | 2026-08 | Flower/PyTorch reproduction of the paper's mechanism |
| Earlier CIA programme | to 2026-10-16 | Side channel, local-training defenses, theory (`research/cia_review_2026-10/SYNTHESIS.md`) |
| Client-specific noise direction | closed 2026-10-09 | Noise shapes, densities, influence-directed noise: no gain |
| Roadmap v2 | 2026-10-17 to 2026-10-30 | Measurement rebuilt (M0-M2), audit (A1, A2), defenses (B1, B4, B5, C1), Alzheimer (AZ) |
| Roadmap v3 | 2026-10-30 to 2026-11-09 | Paper's setting (P1), CIFAR-10 (P2), robustness (P3), formal regime (P5), label-channel memo (P6) |

## 2. Audit findings

### A-1. Shared randomness made DP leakage look insensitive to noise (v2, M1)

In the earlier programme's evaluation, the IN and OUT worlds drew the same server noise and client seeds. Global DP at
1x, 2x and 4x the frontier noise gave flat paired scores (0.788, 0.808, 0.792). Decoupled at 4x: **0.516 (0.468-0.548)
against 0.792 coupled.** This is a finding about this project's own earlier measurement, not about the paper.

### A-2. Global DP has no useful regime on EuroSAT (v2, M2)

| Noise | `mu_total` | AUC, all (97.5%) | Top decile | Accuracy | Lowest client |
|---|---|---|---|---|---|
| Vanilla | none | 0.723 (0.674-0.773) | 0.738 | 0.803 | 0.589 |
| 1x (`r` 0.001546) | 142.9 | 0.720 (0.663-0.778) | 0.741 | 0.786 | 0.573 |
| 2x | 71.5 | 0.702 (0.643-0.761) | 0.746 | 0.740 | 0.512 |
| 4x | 35.7 | 0.666 (0.602-0.731) | 0.741 | 0.660 | 0.366 |
| 8x | 17.9 | 0.671 (0.622-0.721) | 0.724 | 0.543 | 0.177 |
| 16x | 8.9 | 0.593 (0.545-0.642) | 0.603 | 0.199 | 0.003 |

The attacker stays near 0.70 wherever accuracy is at least 0.70; every useful level has a vacuous guarantee.

### A-3. At matched accuracy, metric privacy leaks like global DP (the central result; three settings)

| Setting | Target accuracy | Metric privacy minus global DP | Outcome | Source |
|---|---|---|---|---|
| EuroSAT CNN | 0.740 | -0.000 [-0.019, 0.018] | equivalent | v2 A1 |
| EuroSAT CNN | 0.660 | +0.015 [-0.016, 0.045] | no detectable difference | v2 A1 |
| CIFAR-10 CNN | 0.547 | -0.002 [-0.008, 0.005] | equivalent | v3 P2 |
| CIFAR-10 CNN | 0.319 | -0.004 | not testable | v3 P2 |
| Frozen head, 48 clients | 0.843 | +0.008 [-0.001, 0.017] | equivalent | v3 P5 |
| Frozen head, 48 clients | 0.714 | -0.005 [-0.015, 0.004] | equivalent | v3 P5 |
| Frozen head, 480 pseudo-clients | 0.910 | -0.004 [-0.043, 0.035] | no detectable difference | v3 P5 |

- Private median on EuroSAT: -0.006 [-0.042, 0.031] and -0.011 [-0.051, 0.029], no detectable difference.
- On CIFAR-10 at 0.319, global DP's noisiest level defines the target, so the jackknife curves cannot reach it; the
  two-way bootstrap there is [-0.041, 0.026].
- In the frozen-head regime, metric privacy's distance `d_t` sits near 1 at 48 clients, so its noise is 0.91-1.26 times
  global DP's. At 480 pseudo-clients `d_t` rises to about 5.9, it adds about 6 times less noise and leaks almost like
  vanilla (0.734 against 0.852) with no guarantee.

### A-4. Metric privacy's noise level is a side channel in small federations (earlier programme; v2 A2)

- 3-8 clients: a blind attacker that estimates each round's noise level separates the worlds with and without the
  largest client at AUC 0.838 [0.779, 0.902] (oracle 0.839). Part of this is generic (global DP's update-size change
  gives 0.763). It fades with size (per-target noise shift below 1.1% at 48 clients).
- v2 A2, two small Alzheimer federations: noise-level AUC 1.000 and 0.875. The strong claim failed its gate (one of
  two qualifying cells). Status: real but secondary; the principle (instance-dependent noise leaks) is long published.

### A-5. The formal repair is never better than global DP (earlier programme, proof)

Replacing the maximum distance by a privately tracked median gives a proven `sqrt(T (q_max^2/z^2 + 1/sigma_b^2))`-GDP
guarantee and closes the side channel, but because it rests on a public noise floor, at a matched guarantee it never
adds less noise than global DP. The journal version makes no formal claim, so this is context, not a refutation.

### A-6. Low-leakage data cannot discriminate (v2, Alzheimer at 48 slots)

Vanilla AUC 0.564; no mechanism is measurably better. Whether a useful regime exists depends on how skewed the
clients' data are.

### A-7. The paper's protection claim fails in its own setting (v3, P1)

The paper's 3-client Alzheimer setting (its aggregation, rounds and noise), 20 independent IN/OUT pairs per mechanism,
220 runs:

| Configuration | IN accuracy | Calibrated AUC [95%] | Paper's statistic: median (p05-p95) | Pairs below 0.5 |
|---|---|---|---|---|
| Vanilla | 0.970 | 0.637 [0.474, 0.801] | 0.749 (0.213-0.913) | 3 |
| Global DP, `z = 0.01` (paper's noise) | 0.947 | **1.000 [1.000, 1.000]** | 0.853 (0.732-0.988) | 0 |
| Metric privacy, `z = 0.01` | 0.957 | **1.000 [1.000, 1.000]** | 0.887 (0.822-0.955) | 0 |
| Global DP, `z = 0.024` (paper's accuracy, 0.637) | 0.672 | **0.973 [0.927, 1.018]** | **0.497 (0.366-0.646)** | **10** |
| Metric privacy, `z = 0.024` | 0.915 | **0.985 [0.956, 1.014]** | 0.812 (0.673-0.928) | 0 |

- G-P1: "the published protection claim fails in its own setting" (both lower bounds above 0.5), and at the paper's
  accuracy also "Table 13 is a single draw from a wide distribution".
- The target's records are memorized: at `z = 0.01` the IN model's mean final loss on them is 0.008-0.043 against
  1.08-1.65 in the OUT world.
- Why an uncalibrated statistic goes below 0.5: on global DP at `z = 0.024`, the IN world's loss on the paper's noisy
  shadow sample is higher than the OUT world's in 19 of 20 pairs (12.6 against 4.3), although on the clean records it
  is lower (2.25 against 3.59). The final-round threshold attacker scores 0.113 [-0.019, 0.244]: near-perfect
  separation with the sign reversed. An AUC below 0.5 is not evidence of protection.

## 3. Defense findings

### D-1. On label-skewed data, client inference is mostly label-mix inference (v2, B5)

An attacker holding only label-matched public surrogates (the candidate's label mix, no records) gets within
0.009-0.025 AUC of the attacker with the true shadow sample.

### D-2. Logit adjustment (v2, B5)

At 2x noise, -0.100 [-0.152, -0.049] AUC at the same noise with +1.1 pp accuracy (passes); fails at 4x. Contribution
caps for large clients fail. At matched accuracy (inside the composite) it adds accuracy (+2.5 to +6.0 pp at the same
noise), not measurable privacy.

### D-3. Client subsampling (v2, B1)

| `q` | `a*` = 0.740 | `a*` = 0.660 | Verdict |
|---|---|---|---|
| 0.25 | -0.102 [-0.164, -0.040] | -0.059 [-0.096, -0.022] | passes against global DP |
| 0.5 | -0.036 [-0.064, -0.008] | -0.023 [-0.054, 0.009] | fails |

The reduction comes from sampling, not noise (AUC 0.585-0.617 over a 60-fold range of `r`); it caps accuracy at 0.746;
the amplified guarantee is vacuous or not computable at these noise levels.

### D-4. The composite: a positive result that did not survive

| Test | Attacker | Composite minus metric privacy | Verdict | Source |
|---|---|---|---|---|
| EuroSAT, 0.740 / 0.660 | standard | -0.095 [-0.137, -0.053] / -0.108 [-0.163, -0.053] | passes | v2 C1 |
| EuroSAT, 0.740 / 0.660 | defense-aware (logit-adjusted loss) | -0.096 [-0.136, -0.057] / -0.094 [-0.143, -0.044] | holds | v2 C1 |
| EuroSAT, 0.740 / 0.660 | sampling-aware, 5-round windows | -0.071 [-0.113, -0.030] / -0.082 [-0.135, -0.030] | survives | v3 re-analysis |
| EuroSAT, 0.740 (fresh runs, same seeds) | sampling-aware, 5-round windows | -0.065 [-0.120, -0.009] | passes narrowly | v3 P3 |
| **EuroSAT, 0.740** | **sampling-aware, every round** | **+0.097 [0.042, 0.151]** | **reverses** | v3 P3 |
| **CIFAR-10, 0.547 / 0.319** | standard | -0.017 [-0.027, -0.007] / -0.055 [-0.086, -0.025] | **fail / pass: does not replicate** | v3 P2 |
| **CIFAR-10, 0.547 / 0.319** | sampling-aware | -0.007 [-0.013, -0.001] / -0.040 [-0.076, -0.003] | **fail: does not replicate** | v3 P2 |
| Frozen head, 48 clients, 0.714 (subsampling alone vs global DP) | standard / sampling-aware | -0.007 [-0.050, 0.036] / +0.090 [0.040, 0.140] | no difference / worse | v3 P5 |

**Why it reverses.** In a round where the target is sampled, the loss on its records drops. The every-round schedule
statistic alone scores the composite at 0.807 and 0.779 at its two levels, more than metric privacy's 0.706 and 0.679
under the standard attacker. Averaged over 5-round windows the signal mostly disappears, which is why the earlier
sampling-aware attacker under-stated it. Subsampling hides a client among rounds, but the rounds it trains in give it
away; with about 8 participants per round, each sampled round is a large share of a client's contribution.

**Status:** D-4 holds on EuroSAT only against attackers without the sampling schedule; the owner put the schedule-aware
attacker in scope. The composite's advantage is not a robust result.

### D-5. Training fewer rounds is not what made subsampling work (v3 re-analysis)

Global DP stopped after 10, 15 or 20 rounds leaks more (AUC 0.68-0.72) than subsampling (0.60-0.62) at every accuracy
both reach, and early stopping does not lower leakage at matched accuracy. The pre-registered decision was
"inconclusive" only because no target is reachable at 10 rounds.

### D-6. Negative results that bound the defense space

- Earlier programme: none of ten local-training variants (FedProx, consensus KL, fixed local steps, weight decay, one
  local epoch) cut leakage by 0.05 within 1 pp accuracy; residual clipping lowered leakage only through 1.41-1.70x more
  noise; client-specific noise shapes, non-Gaussian densities and influence-directed noise gave nothing.
- v2: contribution caps and subsampling at `q = 0.5` fail.
- v3: the composite (D-4).
- Excluded on evidence: further noise-shape or calibration rules (A-3 and the closed noise direction rule them out).

## 4. Formal regime (v2 B4, v3 P5)

- The full CNN allows no non-vacuous client-level guarantee: at 48 clients and 50 rounds, `mu_total = 1` needs a noise
  norm of about 396 against a signal norm of at most 5.
- On the frozen-feature head, with 20 public images, the DP head at `mu <= 2` beats the best public-only head by
  14-26 pp (50 images: 10-14 pp). This confirms known behaviour (Tramèr and Boneh 2020; Tobaben et al. 2023).
- **Client inference there (P5):** global DP at `mu = 2` (epsilon 10 at delta 1e-5) still lets the attacker reach
  **0.639 [0.598, 0.680] at the real 48 clients** (accuracy 0.842); at 480 pseudo-clients it is at chance, 0.480
  [0.438, 0.523]. The regime is protective only when there are many small data owners.
- Metric privacy equals global DP there at matched accuracy (A-3); subsampling gives no advantage and loses to the
  schedule-aware attacker (D-4 table).

## 5. Measurement findings (v3, P3)

- **The IN count barely matters at a fixed active count.** Global DP 2x on EuroSAT: 8 IN against 24 IN differs by
  +0.040 [0.009, 0.072] when the active count also differs (24 against 40). At a fixed 24 active clients the IN-count
  effect is +0.014 [-0.016, 0.044] at `R = 64` (+0.012 [-0.025, 0.050] at `R = 32`); the active-count effect at a fixed
  IN count is +0.028 [-0.008, 0.064]. Owner decision 9: no correction.
- **Absolute AUC depends on `R`.** The same configurations scored about 0.035 higher at `R = 64` than at `R = 32`,
  because the calibrated attacker gets twice the reference trajectories.
- **Consequence:** randomized inclusion is a relative instrument. Every matched-accuracy comparison holds the design
  and `R` fixed and stands; absolute AUC levels are conditional on the design (16 of 32 candidates IN, 32 active) and
  on `R`.
- **Design pitfalls met on the way:**
  - when a reference curve's lowest level defines a target, leave-one-pair-out curves cannot reach it ("not
    testable"); a level below the lowest target is needed;
  - near-ceiling leakage (CIFAR-10, AUC 0.97-0.99) makes a fixed 0.05 reduction demanding;
  - a fixed-direction statistic can fall below 0.5 while the worlds are separable (A-7).

## 6. Novelty status (from `NOVELTY_CHECK.md`, 2026-10-30, OpenAlex and targeted lookups)

| Question | Verdict | Closest prior work |
|---|---|---|
| Has metric privacy in FL been audited? | **Not found** | No citing work for either version; Faustini 2022/2025 compare metric-DP and Gaussian mechanisms for DP-SGD |
| Coupled-worlds pitfall (A-1) | Partial | Aerni 2024; Kong 2023; the noise-insensitivity effect itself was not found |
| Matched-accuracy comparison; "better-utility" variants as rescaling | Partial (principle published) | Jayaraman 2019; Aerni 2024; Liu 2021 |
| Client inference on label skew is label-mix inference (D-1) | Partial | Gao 2021; Zheng 2023 (CMI, RR-Label); Suri 2022 |
| Subsampling as a CIA defense at matched accuracy (D-3, D-4) | Not found | Andrew 2023 (canary clients); amplification is formal (Balle 2018) |
| Logit adjustment as a privacy defense | Not found | No positive effect to claim |
| Data-dependent noise as a side channel (A-4) | Published (principle) | Nissim 2007; Andrew 2019 |
| DP heads with scarce public data | Published | Tramèr 2020; Tobaben 2023; Pinto 2024 |
| Randomized-inclusion auditing for client inference | Partial | Steinke 2023; Andrew 2023; Keinan 2025 on interference |

Not re-run since 2026-10-30. A refresh should add P1's single-draw result and the every-round reversal of subsampling
(Section 9, question 6).

## 7. Threats to validity

- **Attacker class:** loss-based attackers on released global models only; update-level attackers are out of scope.
- **Scale and data:** 48 slots (32 active), 50 rounds, one small CNN per dataset, one layout (42) for the CIA results;
  EuroSAT and CIFAR-10 carry the leakage results; Alzheimer at 48 slots leaks too little to discriminate.
- **Formal privacy:** every useful setting on the CNNs has a vacuous guarantee (`mu` 36-143, or not computable);
  claims are empirical protection against the stated attacker. The frozen head is the exception.
- **Power:** paired differences below about 0.03-0.04 (all candidates) cannot be resolved at `R = 32`; top-decile
  results are mostly underpowered.
- **Design dependence:** absolute AUC depends on the active count and on `R` (Section 5).
- **Single targets:** several gates rest on one testable target (A-3 on CIFAR-10; G-P3(a) at 0.740 only).
- **Earlier numbers:** earlier-programme numbers involving DP leakage were measured with shared noise and should not
  be cited for leakage under DP.

## 8. Open decisions and roadmap state

| Item | State |
|---|---|
| Paper form (decision 1) | **Open.** The roadmap asks the owner to reconsider the hybrid; with D-4 failing, audit-only is the evidence-backed option |
| P4, composite at 100 rounds | Off by its own rule (P2 did not pass); the 0.772 accuracy ceiling is a limitation |
| R1, part 2: the paper's figure set | Waits for decision 1 |
| P6 screen, label-channel defense | Design memo done; the screen needs a new owner decision now that the paper packages are closed |

**The P6 design (memo only, not run).** The "prior-neutral update" (PN): each client trains every round on a
class-balanced batch with a fixed number of records per class, using its own records for a class only if a
once-released, Gaussian-noised label histogram says it has enough. Under a Pufferfish model (records iid within class)
the transcript depends on the label histogram only through the noised histogram, giving a GDP statement for label-mix
secrets with no composition over rounds, on top of DP-FedAvg. Competitors to beat: LDPM (Jiang et al., S&P 2024) and
RR-Label (Zheng and Li, TDSC 2023). Planned order: a CPU screen on the frozen head first (gate: at least 0.05 below
global DP at one of P5's targets, and no worse than LDPM by more than 0.03), the EuroSAT CNN (cap 15 GPU-h) only if it
passes.

## 9. Questions for future direction planning

This section goes beyond the reports: it lists questions the results raise, not results.

1. **Is there any defense that beats global DP at matched accuracy against a schedule-aware, every-round attacker?**
   Every candidate so far either rescales noise (metric privacy, private median), dilutes participation (subsampling,
   reversed by the schedule-aware attacker) or adds accuracy without privacy (logit adjustment). The label channel
   (D-1) is the remaining lever; P6's PN mechanism targets it directly with a guarantee.
2. **Can sampling's protection be restored by hiding the schedule?** The reversal needs the attacker to know when the
   target trains. Mechanisms that keep the schedule secret from participants (the server's sampling stays private,
   secure aggregation of sampled updates) would make the 5-round or standard rows the relevant ones. Whether that
   threat model is realistic is a deployment question.
3. **Does every-round leakage hurt full-participation mechanisms too?** The every-round attacker was fitted only to
   subsampled runs; metric privacy and global DP were scored at 11 checkpoints. An every-round loss attacker on full
   participation could raise every curve.
4. **Where does a meaningful guarantee protect?** In the frozen-head regime, global DP at `mu = 2` protects only at 480
   pseudo-clients, not at 48 real clients. Many small owners (cross-device FL) may be the regime where client-level DP
   is both useful and protective; it is untested on a full network.
5. **Datasets between Alzheimer and CIFAR-10.** Alzheimer at 48 slots barely leaks (vanilla 0.564); CIFAR-10 leaks
   almost perfectly (0.998). Decisive comparisons need intermediate leakage, as EuroSAT has (0.723).
6. **A refreshed novelty check** for P1's single-draw finding and the every-round reversal of subsampling, both new
   since `NOVELTY_CHECK.md`.
7. **A standardized relative metric for randomized-inclusion audits**, since absolute AUC depends on the active count
   and on `R` (Section 5).

## 10. Artifact index

| Result | Report | Data and analysis |
|---|---|---|
| A-1 shared noise | `reports/cia_v2_m1_shared_noise.md` | `results/cia_v2/measurement/m1/` |
| A-2 global-DP frontier | `reports/cia_v2_m2_frontier.md` | `results/cia_v2/frontier/` |
| A-3 matched accuracy (EuroSAT) | `reports/cia_v2_a1_matched_accuracy.md` | `results/cia_v2/frontier/a1/` |
| A-3, D-4 on CIFAR-10 | `reports/cia_v3_p2_cifar10.md` | `results/cia_v3/cifar10/` |
| A-3, D-4 in the formal regime | `reports/cia_v3_p5_formal_cia.md` | `results/cia_v3/formal_cia/` |
| A-4 side channel | `reports/cia_v2_a2_side_channel.md` | `results/cia_v2/side_channel/` |
| A-5 formal repair | `research/cia_review_2026-10/theory/FINDINGS.md` | same folder |
| A-6 Alzheimer | `reports/cia_v2_alzheimer_replication.md` | `results/cia_v2/alzheimer/` |
| A-7 the paper's setting | `reports/cia_v3_p1_paper_setting.md` | `results/cia_v3/paper_setting/` |
| D-1, D-2 | `reports/cia_v2_b5_large_clients.md` | `results/cia_v2/mechanisms/b5_large_clients/` |
| D-3 subsampling | `reports/cia_v2_b1_subsampling.md` | `results/cia_v2/mechanisms/b1_subsampling/` |
| D-4 composite | `reports/cia_v2_composite.md`; `reports/cia_v3_p3_robustness.md` | `results/cia_v2/composite/`; `results/cia_v3/robustness/` |
| D-5, sampling-aware re-analysis | `research/cia_roadmap_v3/reanalysis/FINDINGS.md` | same folder |
| Section 5 measurement | `reports/cia_v3_p3_robustness.md` | `results/cia_v3/robustness/` |
| Formal regime | `reports/cia_v2_formal_regime.md`, `reports/cia_v2_formal_confirm.md` | `results/cia_v2/formal_regime/` |
| Novelty check | `research/cia_roadmap_v3/NOVELTY_CHECK.md` | `research/cia_roadmap_v3/tables/novelty_evidence.csv` |
| P6 design memo | `research/cia_roadmap_v3/label_channel/DESIGN.md` | |
| Owner decisions | `research/cia_roadmap_v2/ROADMAP.md` and `research/cia_roadmap_v3/ROADMAP.md`, Section 10 | |

**Compute:** earlier programme about 156 trajectory-hours; roadmap v2 about 190 GPU-h; roadmap v3: P0 1.3 GPU-h, P1
about 15 GPU-h, P2 247.7 run-hours, P3 75.6 run-hours (summed run time on shared GPUs; occupancy lower), P5 0.32
CPU-hours.

**Code:** mechanisms in `metricdp_pytorch/`; runner and attackers in `results/cia_v2/randomized_inclusion/`;
matched-accuracy statistic in `results/cia_v2/frontier/a1/analyze.py`; sampling-aware attacker in
`research/cia_roadmap_v3/reanalysis/reanalyze.py`; paper-protocol runner in `results/cia_v3/infra/paper_runner.py`.
