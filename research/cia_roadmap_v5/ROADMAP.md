# Research roadmap v5: label-stratified aggregation, attacks on metric privacy's calibration, and the paper in parallel

Version 2, 2026-12-04 (version 1 plus the packages from `DEFENSES_AND_ATTACKS_REVIEW.md`: X1, X2, V1, V2 and A0 item 5).
Status: **version 1 approved 2026-12-04 (Section 10 decision 1: one agent, Agent L, gated training runs
pre-authorized). Version 2 approved 2026-12-04 (Section 10 decision 2).** Target folder in the repository: `research/cia_roadmap_v5/`.

Built on:
- `research/cia_roadmap_v4/SUMMARY.md` (v4 closed 2026-12-04, decision 16) and the cumulative
  `research/cia_roadmap_v4/RESULTS_HANDOFF.md` (114 of 114 headline numbers checked);
- the v2-v4 negative results that bound the defense space (handoff D-1 to D-6, v4 Q4-Q7);
- a literature scan for defenses beyond noise calibration, done for this roadmap (Section 9);
- `DEFENSES_AND_ATTACKS_REVIEW.md`: a second literature pass on further defenses and on attacks aimed at metric
  privacy, written the same day;
- a toy, zero-GPU simulation of the proposed mechanism (Section 4.3; `tables/toy_lsma_sweep.csv`). It is design
  evidence only: it tells us the mechanism behaves as the argument predicts in an idealized setting, not that it will
  pass on EuroSAT.

Process rules from v2-v4 carry over unless changed here:
- a protocol before any run, with gates fixed before results;
- one declared extension, then `ESCALATION.md` to stop;
- agents never merge into `master`; no `Co-Authored-By`;
- the owner closes packages and authorizes every training run.

## 0. Why a v5, in plain words

1. **v4 finished the audit.** At matched accuracy metric privacy leaks like global DP, in every setting tested. The
   audit paper is ready to write and does not need more experiments (`research/cia_roadmap_v4/SUMMARY.md` Section 6, item 1).
2. **Every mechanism that changed only the noise has been equivalent to global DP.** The few effects ever seen came
   from mechanisms that change what the release carries about a client: subsampling (only while the schedule is
   secret), logit adjustment (-0.038, short of 0.05) and the prior-neutral update PN (-0.032 [-0.079, +0.015], Q4).
3. **Client inference here is label-mix inference.** An attacker holding only public images with the target's label
   mix comes within 0.009-0.025 AUC of the attacker with the target's real shadow data (D-1). In all three benchmarks
   the clients are built by a label-Dirichlet split, so within a class every client's images come from the same
   distribution. The only thing that tells the target's data apart from anyone else's is how many images of each
   class it holds.
4. **Why PN and logit adjustment stopped short.** Both rebalance classes *inside* each client. The server still *adds*
   the clients' contributions, so a client that holds class c adds class-c mass to the global update and one that
   does not adds none. Q4 named this the presence channel: "which classes a client has stays visible".
5. **The step nobody has taken is to normalize *across* clients.** If the server averages, separately for each class,
   the per-class contributions of the clients that hold that class, and then combines the classes with fixed public
   weights, then adding or removing a client changes each class's average only through its specific records, which
   are exchangeable with everyone else's records of that class. The class mass no longer depends on who participates.
   We call this **label-stratified mean aggregation (LSMA)**. It is the federation-level version of the re-sampling
   defense that Suri et al. found effective against distribution inference when the protected property is known,
   while noise-based defenses failed ([Suri 2023](https://doi.org/10.1109/satml54575.2023.00019)). Here the property
   (the label mix) is known.
6. **A toy simulation supports the mechanism only in part** (Section 4.3). Without noise, LSMA cuts the toy attacker
   from 0.939 (FedAvg) and 0.760 (within-client balancing) to 0.615 at the same accuracy. Once noise costs accuracy,
   LSMA and within-client balancing are indistinguishable. And the toy over-states what balancing achieved on real
   data (D-2, Q4). So the expected place for a gain is the high-accuracy, low-noise end, where global DP has never
   helped (A-2), and the cheap CPU screen S1 decides whether the direction lives.
7. **The bet has a second failure mode, and v5 tests it.** Where clients also differ *within* classes (feature skew),
   LSMA leaves that signal untouched. A premise test on a feature-skewed partition (package S4) measures how much of the
   signal LSMA can reach outside label-Dirichlet benchmarks.
8. **Metric privacy has a second, independent weakness: one participant can switch its noise off.** The round's noise
   is `sigma_t = z C / (n d_t)`, and this repository computes `d_t`, the maximum pairwise distance between client
   models, on the *raw* models before clipping (`metricdp_pytorch/metricdp_strategy.py`, `aggregate_train`; its
   docstring says it follows the paper). A participant that submits a model far from everyone else's makes `d_t` as
   large as it likes and the noise as small as it likes, while clipping keeps its effect on the model to one ordinary
   update. We call this **dispersion inflation** (`DEFENSES_AND_ATTACKS_REVIEW.md`). No published audit or attack on
   metric privacy was found; its three citing works are a review, a platform paper and the first author's thesis.
   Package X1 measures it and tests two repairs; it extends the audit, not the defense search.

**Feasibility: medium-low.** The mechanism targets the one channel the evidence points to, and S1 costs about a CPU
hour. But the toy shows no advantage over within-client balancing once noise costs accuracy, and within-client
balancing itself failed on real data. If S1 fails, v5 still delivers the audit paper (W1), a stronger attacker suite
(A0), the dispersion-inflation attack and its repairs (X1), an empirical-epsilon audit (X2), the screens of what
participants observe (V0-V2) and optionally Q3-T. X1's mechanism follows directly from the code, so its feasibility is
high; how much AUC it adds depends on the noise level (Section 3, X1).

v5 therefore:
- writes the audit paper in parallel (W1, no compute);
- strengthens and validates the attacker suite before any defense screen (A0, CPU), as v4's main methods lesson asks;
- screens LSMA in gated stages: proof and unit tests (S0), the frozen head on CPU (S1), the EuroSAT CNN (S2), CIFAR-10
  (S3) and a feature-skew premise test (S4);
- extends the audit with an active-participant attack on metric privacy's calibration (X1) and a canary-based
  empirical epsilon for metric privacy and global DP (X2);
- screens defenses that change what a participant observes: decentralized (gossip) training, analytic only (V0); a
  release policy scored on committed runs, zero GPU (V1); and secret submodel assignment on the frozen head, CPU (V2);
- keeps v4's open blind-schedule test at 100 rounds (Q3-T, optional).

## 1. Owner decisions (proposed defaults, to approve or change)

| # | Decision | Proposed default | Alternatives |
|---|---|---|---|
| 1 | Paper | **Write the audit paper now (W1), in parallel, from v4's inputs.** v5 defense results go to a second paper if a gate passes | Wait for S1 before writing |
| 2 | Primary direction | **LSMA, in the gated order S0, S1, S2, then S3 and S4 in parallel** | Open S2 directly without the head screen |
| 3 | Attacker validation | **A0 before any defense run:** every defense screen carries the same attacker on vanilla, and LSMA gets three adaptive attackers (Section 2, item 2) | v4 attacker suite only |
| 4 | Comparison space | **Matched mean final accuracy on the balanced test set, as in v2-v4.** LSMA trains a class-balanced objective, so S1/S2 also compare with the class-balanced baselines (logit adjustment, PN) at matched accuracy. That separates "balanced objective" from "across-client normalization" | Balanced accuracy only |
| 5 | "Beats" | **Unchanged:** all-candidate AUC at least 0.05 lower at matched accuracy, 97.5% pair-jackknife interval below 0, `R = 32`, against global DP *and* metric privacy; the claim names its attacker and threat model | — |
| 6 | Premise test (S4) | **Required before any claim beyond label-skew partitions.** Default data: CIFAR-10 with a per-client feature shift (fixed client-specific colour and blur transform) on top of the label-Dirichlet split; FEMNIST by writer as the alternative if the owner prefers natural feature skew | FEMNIST (needs a one-time download on the laptop); skip S4 |
| 7 | Compute | **About 95 GPU-h expected, cap 150,** escalation above 1.25x a package cap (Section 6). The owner said compute is not the constraint; caps stay so that every GPU-h follows a gate | Larger caps for S3/S4 |
| 8 | Agents | **One research agent (Agent L) on the laptop, as in v4. Paper writing (W1) by the owner, or by a second, CPU-only agent (Agent W)** | One agent does everything |
| 9 | Q3-T (blind schedule inference at 100 rounds) | **Optional, after S1 closes, cap 25 GPU-h** | Run now; do not run |
| 10 | Decentralized training (V0) | **Analytic screen only (zero GPU).** Simulation work opens only if the screen predicts at least a 0.05 AUC reduction at matched accuracy | Close without a screen |
| 11 | Carried over | All v2-v4 decisions, including v3 decision 9 (no IN-count correction; absolute AUC conditional on design and `R`) and v4 decision 2 (T-A/T-B for subsampled mechanisms) | — |
| 12 | Active participant (threat model T-C) | **In scope as a separately labelled threat model for the audit (X1).** T-C is one participant, not the target, that follows the protocol except for what it submits. Passive results (T-A, T-B) and every defense gate stay as they are; T-C numbers are never mixed into them | Out of scope (passive only); report X1 as a discussion point without runs |
| 13 | X1 dispersion inflation | **Open X1-0 (zero GPU) and X1's frozen-head stage (CPU) now. The EuroSAT stage (cap 20 GPU-h) needs a decision after X1-0** | Zero-GPU analysis only |
| 14 | X2, V1, V2 | **V1 now (zero GPU). X2 after A0's power check (cap 5 GPU-h, needs a decision). V2's head screen (CPU) after S1, since it shares S1's regime; its GPU stage needs a new decision** | Open only V1 |

## 2. Measurement standard v5

Standard v4 (`research/cia_roadmap_v4/ROADMAP.md` Section 2) stays binding, with these additions.

1. **Validate the attacker first.** Every defense screen includes the same attacker on vanilla (no DP, plain FedAvg),
   which must reach AUC at least 0.65. Otherwise the screen reports "attacker blind" and stops (v4 Q5 lesson).
2. **Adaptive attackers for LSMA** (all fitted like the v2 calibrated attacker, leave-one-replicate-out):
   - (a) *class-resolved loss attacker:* the vector of per-class shadow losses at every checkpoint, collapsed to one
     dimension per candidate (v4 Q7-0 rule: run-level features need a one-dimensional summary);
   - (b) *label-mix surrogate attacker* (D-1): public records with the target's label mix;
   - (c) *sample-size attacker:* LSMA leaves the class means unbiased but makes them noisier when a holder leaves.
     This attacker uses the round-to-round variance of class-wise logits on the attacker's own probe set;
   - (d) the strongest v4 attacker (51 checkpoints, calibrated), and the update-alignment score if A0 shows it adds
     leakage on full models.
   The gate uses the strongest of (a)-(d) at the matched target.
3. **Rare-class targets are reported separately.** LSMA predicts a residual channel exactly where a target is one of
   very few holders of a class (removing it changes that class's average a lot, or empties it). Report candidates
   that hold a class with at most 3 holders as their own row, never folded silently into the mean.
4. **Formal accounting is reported, not gated.** LSMA's sensitivity is per class (Section 4.2); report its GDP `mu`
   next to global DP's at matched accuracy on the frozen head, where guarantees are meaningful.
5. **Fairness:** lowest-client accuracy and per-class accuracy at the targets (LSMA reweights classes).
6. **Reproduce first** stays: every new analysis reproduces a published v4 number to 3 decimals before it reports.
7. **Active-participant results (T-C) stand apart.** They are reported in their own tables, at the deployer's
   configured noise level as well as at matched accuracy, and never enter a passive gate.
8. **Canaries and metric privacy.** Canary clients (X2) are clients, so they enter `d_t` and change the noise they
   measure. By default they are excluded from the distance statistic; the variant with canaries included is reported
   alongside.
9. **Subsampled-style secrecy, wherever it appears** (V2's secret submodel assignment, as for v4's schedules): report
   T-A (assignment secret) and T-B (assignment known), with a decoding attacker for T-A.

## 3. Work packages

| Package | What | Machine | Branch | Cost (cap) | Depends on |
|---|---|---|---|---|---|
| W1 Audit paper draft | Write the paper from v4's tables and figures | owner / Agent W, CPU | `docs/cia-paper-draft` | none | approval |
| A0 Attacker suite | Adaptive attackers, alignment+loss combination, validation on committed runs | L, CPU | `feature/cia-v5-attackers` | CPU | approval |
| S0 LSMA design | Mechanism, proof sketch, accountant, unit tests, runner option | L, CPU | `feature/cia-v5-lsma` | CPU | approval |
| S1 LSMA head screen | Frozen head, P5 design, baselines and controls | L, CPU | `feature/cia-v5-lsma` | CPU (about 1 h) | S0, A0 |
| S2 LSMA on EuroSAT CNN | Pilot of the local-training variant, then the screen | L, GPU | `feature/cia-v5-lsma-cnn` | 25-33 GPU-h (40) | S1 passes; decision |
| S3 CIFAR-10 replication | S2's design on CIFAR-10 | L, GPU | `feature/cia-v5-lsma-cifar` | 15-20 GPU-h (30) | S2 passes |
| S4 Premise test | Feature-skewed partition: how much signal LSMA cannot reach | L, GPU | `feature/cia-v5-premise` | 15-20 GPU-h (30) | S1 passes |
| V0 Decentralized analytic screen | Gossip with local noise against a curious non-neighbor, at matched accuracy | L, CPU | `feature/cia-v5-gossip-screen` | zero GPU | approval |
| V1 Release policy | Final-model-only and every-k-th release, scored on committed every-round runs | L, CPU | `feature/cia-v5-release-policy` | zero GPU | approval |
| V2 Secret submodel assignment | Random secret submodel per client per round, frozen head, with a decoding attacker | L, CPU | `feature/cia-v5-secret-submodels` | CPU (GPU stage by decision) | S1 closed; decision 14 |
| X1 Dispersion inflation | One participant inflates `d_t` and switches metric privacy's noise off; two repairs | L, CPU then GPU | `feature/cia-v5-dispersion-inflation` | X1-0 and head: CPU; EuroSAT 10-15 GPU-h (20) | decisions 12-13 |
| X2 Canary audit | One-shot empirical epsilon for metric privacy and global DP at matched accuracy | L, GPU | `feature/cia-v5-canary-audit` | 2-4 GPU-h (5) | A0's power check; decision 14 |
| Q3-T Blind schedule at 100 rounds | v4's open prediction (0.57 at 100 rounds) | L, GPU | `feature/cia-v5-q3t` | 15-25 GPU-h (25) | decision 9 |
| R3 Results handoff | Cumulative handoff v2-v5 | L | `docs/cia-v5-handoff` | none | last package |

### W1 Audit paper draft

- Inputs (all on `master`): `reports/cia_v4_paper_tables.md`, `results/cia_v4/sampling/WRITEUP.md`, the v4 figures and
  `research/cia_roadmap_v4/RESULTS_HANDOFF.md`.
- Spine: A-3 (metric privacy leaks like global DP at matched accuracy, `d'` ratios 0.93-1.09), A-7 (the paper's own
  3-client claim fails), A-4 with Q7 (the noise level is readable but adds nothing at matched accuracy), D-3/D-4 under
  T-A and T-B, and the bounded defense space (`SUMMARY.md` Section 3, item 5).
- Each figure carries one plain-language claim (supervisor's rule, 2026-08). No new numbers.

### A0 Attacker suite (zero GPU)

1. **Alignment plus loss** (v4 open item 4): on the committed Q5 vanilla runs, combine the update-alignment score
   (0.703 alone) with the shadow-loss attacker as a one-dimensional summary. Report whether the combination beats the
   loss attacker alone on full models.
2. **Class-resolved loss attacker** (Section 2, item 2a) on committed P3/Q1 every-round runs. Reproduce Q1's
   +0.008 at 0.740 first, then report the new attacker's AUC on global DP and metric privacy at matched accuracy.
   If it raises both curves equally, the A-3 conclusion stands and the attacker joins the suite.
3. **Sample-size attacker** (item 2c) implemented and unit-tested on synthetic data with a planted variance effect.
4. **Power check** (v4 lesson): simulate a planted 0.05 effect on S1's and S2's designs at `R = 32`. If the gate is not
   readable, raise `R` before any run. Also size X2's canary count (Section 3, X2).
5. **Label-channel attackers from the literature** (review, X5): a virtual-client label-distribution attacker
   ([Ma 2025](https://doi.org/10.48550/arXiv.2504.21436), preprint, not read in full) and a classifier-weight-norm
   attacker (WLIA, NeurIPS 2026, not read in full), both adapted to the client-inference statistic and validated on
   vanilla. They join the suite if they beat the D-1 surrogate attacker on committed runs.
- Output: `reports/cia_v5_a0_attackers.md`, attackers in `experiments/cia/audit_attacks.py` behind new options.

### S0 LSMA design (zero GPU)

Write `research/cia_roadmap_v5/lsma/DESIGN.md` with:
1. **The mechanism** (Section 4.1), including the one-time noised holder counts and the minimum-holder floor `m`.
2. **The argument.** Under the Pufferfish model already used for PN (records iid within a class, label mix secret;
   [Kifer 2014](https://doi.org/10.1145/2514689)), each class's average is an unbiased estimate of the same population
   quantity whether or not the target takes part. The IN and OUT worlds then differ only in sample size: the variance
   of each class average, and the noised holder count. Derive the attacker's best achievable `d'` from this variance
   difference as a function of the target's share of each class. This predicts which targets stay exposed
   (Section 2, item 3) before any run.
3. **The formal statement** for the frozen head: per-class clipping at `C`, Gaussian noise on each class sum, the
   holder counts released once with Gaussian noise; client-level GDP by composition, with the floor `m` bounding the
   sensitivity of each class average.
4. **The CNN variant** (needed because clients train 5 local epochs, not one gradient step). Default: *class-sliced
   local updates*. Each client runs the same number of local steps for every class it holds, on batches of that class
   only, from the current global model, and returns one clipped delta per class. The server averages per class and
   combines the classes with fixed weights. Alternative: one local step per round with more rounds (closer to the
   proof, slower). S2's pilot chooses between them on accuracy.
5. **Implementation:** a new strategy `lsma` in `metricdp_pytorch/strategy_factory.py`, default off, so committed
   manifests rebuild unchanged; unit tests that (i) a client holding only class c moves only class c's average,
   (ii) with all clients' data iid within class, removing a client leaves the expected update unchanged, (iii) the
   noise and count release match the accountant.

### S1 LSMA head screen (CPU)

- **Design.** P5's frozen-head regime (B4's head, 20 public images, `T = 10`, `n = 48`, randomized inclusion,
  `R = 32`, P5's design seed), exactly as Q4.
- **Arms**, all under the same server-side global DP at three noise levels:
  1. LSMA (Section 4.1), plus **LSMA without server noise** (holder counts still noised once), which the toy points to
     as the regime where LSMA differs most from within-client balancing (Section 4.3);
  2. global DP (FedAvg) and metric privacy (committed from P5);
  3. PN (committed from Q4) and logit adjustment: the within-client class-balanced baselines;
  4. LDPM's local Algorithm 1 ([Jiang 2024](https://doi.org/10.1109/sp54263.2024.00113)), the published label-channel
     baseline;
  5. control: LSMA without the across-client normalization (per-class clipping, but class sums divided by the fixed
     slot count). This isolates the normalization;
  6. reported, not gated: a median-filtered aggregation in the style of InferGuard
     ([Xu 2024](https://doi.org/10.1145/3589335.3651555)).
- **Gate G-S1** (fixed in the protocol before any run), at one of P5's targets (0.843 or 0.714) or at a
  high-accuracy target set in the protocol before any run (the accuracy of global DP's lowest-noise level), under the
  strongest attacker of Section 2, item 2:
  - LSMA at least 0.05 below global DP and below metric privacy, intervals below 0;
  - at least 0.03 below PN and below the arm-5 control (otherwise the across-client step adds nothing, and the
    direction closes);
  - vanilla attacker check passed; rare-class targets reported as their own row.
- **Kill:** LSMA within 0.03 of PN, or the gain only on targets with no rare class held: close LSMA with a report.

### S2 LSMA on the EuroSAT CNN (GPU, only if S1 passes and the owner opens it)

- **Pilot** (about 3 GPU-h): class-sliced local updates against one-step LSMA at 0 noise and one noise level, 4
  replicates each. Choose the variant with the higher accuracy at 50 rounds; the vanilla attacker must reach 0.65 on
  plain FedAvg in the same design.
- **Screen:** P3's design (`design_seed = 2`, `R = 32`, every-round logging), LSMA at four levels including no server
  noise (128 runs), logit adjustment at full participation at three levels (96 runs). Global DP and metric privacy come
  from committed Q1/P3 runs (same design and seed). About 22-30 GPU-h with every-round scoring.
- **Gate G-S2** as G-S1, at 0.740 and 0.660 and at a high-accuracy target (global DP 1x reached 0.786 at AUC 0.720,
  A-2), with lowest-client accuracy reported; a target outside a curve is "not testable".

### S3 CIFAR-10 replication (GPU, only if S2 passes)

P2's design on CIFAR-10, LSMA at three or four levels. Note the near-ceiling problem (vanilla AUC 0.97-0.99): report the
`d'` ratio next to the AUC difference. Gate as G-S2.

### S4 Premise test: feature skew (GPU, after S1 passes, in parallel with S2)

- **Question:** how much of the client-inference signal lies outside the label mix once clients also differ within
  classes, and how much of it LSMA removes.
- **Default data** (decision 6): CIFAR-10, label-Dirichlet 0.3 plus a fixed per-client transform (colour jitter and
  blur strength drawn once per client). Alternative: FEMNIST by writer.
- **Measurements:** (i) the D-1 test (label-matched surrogate attacker against the real-shadow attacker) on vanilla;
  (ii) LSMA against global DP at matched accuracy.
- **No pass or fail:** the result bounds the paper's claim. If the surrogate attacker falls far below the real one,
  LSMA's claim is restricted to label-skew-dominated settings, and the paper says so.

### X1 Dispersion inflation: an active participant switches the noise off (decisions 12-13)

- **Attacker (T-C).** One participant, not the target, submits `theta_t + v_t` each round with `||v_t||` set to a
  multiple `lambda` of the median honest pairwise distance and a random direction; the server clips its update to
  `C` as for anyone. Variants: always on; and selective (inflate in alternate rounds, read the target's signal in the
  low-noise rounds). The same participant runs the standard calibrated attacker.
- **X1-0 (zero GPU).**
  1. Unit test on the strategy: one inflated model scales the computed noise standard deviation by
     `d_honest / d_inflated`, and the clipped aggregate is unchanged except for that client's clipped update.
  2. Prediction from committed curves: inflation turns metric privacy at a configured noise level into metric privacy
     at a lower effective level, whose AUC and accuracy the committed A1/P3/Q1 curves (and v2 M2's global DP curve for
     the 8x-16x range) already give. Reproduce P3's metric privacy 1x AUC 0.706 first.
- **Frozen-head stage (CPU).** P5's design: metric privacy at its levels with and without the attacker; the two
  repairs, (a) the distance computed on clipped updates (which caps `d_t` near `2C`) and (b) the repository's
  private-median variant (A-5); global DP alongside, whose noise no participant can move.
- **EuroSAT stage (GPU, decision 13).** P3's design, `R = 32`, every round logged: metric privacy at 2x and 4x with the
  attacker (64 runs), and repair (a) at 4x with the attacker (32 runs). About 10-15 GPU-h, cap 20.
- **Reported, not gated:** AUC and accuracy at the configured level with and without the attacker; the effective
  noise; TPR at low FPR; the same at matched accuracy (where attacked metric privacy is expected to move along the
  global DP curve, since lower noise also buys accuracy). **Outcome rule, fixed now:** "configured protection
  removed" if, at a configured level, attacked metric privacy's AUC is within 0.02 of the vanilla AUC of the same
  design, by the pair jackknife at 97.5%.
- **Why it matters for the paper:** it is a failure of the published mechanism under a one-participant attacker,
  independent of A-3, and the private-median repair (A-5) is the natural fix.

### X2 Canary audit: an empirical epsilon at matched accuracy (decision 14)

- **Method** ([Andrew 2024](https://doi.org/10.48550/arXiv.2302.03098)): canary clients take part like real clients
  and return a random unit vector scaled to the clipping norm; the cosine between each canary and the final model,
  fitted as a Gaussian, gives an epsilon estimate from one run. A second estimate uses all iterates.
- **Design.** EuroSAT, full participation, metric privacy and global DP at 1x, 2x and 4x, 3 seeds; metric privacy with
  canaries excluded from `d_t` (default) and included (Section 2, item 8). With only 48 real clients the canaries
  perturb training, so canary runs are separate from the matched-accuracy runs, their accuracy is reported, and the
  canary count comes from A0's power check. The frozen head is excluded: the estimator needs a dimension much larger
  than the canary count (the head has 5,130 parameters).
- **Output:** empirical epsilon for both mechanisms at matched accuracy, the number metric privacy never had. About
  2-4 GPU-h, cap 5.

### V0 Decentralized analytic screen (zero GPU)

- **Why.** In gossip training a participant sees only its neighbours' models, and pairwise network DP shows privacy
  loss that falls with graph distance ([Cyffers 2022](https://doi.org/10.48550/arXiv.2206.05091), not read in full;
  [Cyffers 2022b](https://doi.org/10.48550/arXiv.2012.05326), not read in full). Empirical work finds that better
  graph mixing lowers record-level membership inference
  ([Touat 2025](https://doi.org/10.48550/arXiv.2412.12837)), while another study finds decentralized learning no safer
  than FL without noise ([Pasquini 2023](https://doi.org/10.1109/sp46215.2023.10179291), not read in full).
- **Screen.** A Gaussian model in the style of Z3: the target's persistent level offset (the measured CIA signal is a
  level offset built up early) propagated through a gossip matrix with local noise, read by a curious non-neighbour,
  at matched *consensus* accuracy against central DP. Expectation stated now: once nodes approach consensus, the
  attacker's view approaches the central model, so the advantage may vanish for a whole-trajectory attacker. The
  screen decides whether that holds in our regime.
- **Gate G-V0:** a predicted reduction of at least 0.05 AUC at matched accuracy, for the median candidate, under
  the 51-checkpoint attacker. Otherwise close with the analysis as a discussion point.

### V1 Release policy (zero GPU)

- **Why.** The every-round view adds about 0.03-0.04 AUC against metric privacy (v4 Z2). Training inside trusted
  execution environments hides intermediate models from participants, who then see only converged layers
  ([Mo 2021](https://doi.org/10.1145/3458864.3466628)). V1 asks how much hiding intermediate models could buy at best.
- **Design.** Rescore committed every-round runs (Q1: global DP 1x/2x/4x and metric privacy 4x; P3: metric privacy
  1x/2x and the composite) with the calibrated attacker restricted to (a) the final checkpoint, (b) every 10th round,
  (c) all 51 checkpoints. Report the matched-accuracy differences for each view.
- **No gate.** If the final-only view cuts AUC by at least 0.05 at matched accuracy for every mechanism, a hidden-model
  track (TEE emulation) may be proposed through `proposals/`. V1 itself makes no deployment claim: in ordinary FL,
  clients need each round's model to train.

### V2 Secret submodel assignment (CPU head screen; decision 14)

- **Mechanism** ([Dong 2025](https://doi.org/10.48550/arXiv.2503.03043), preprint): the head's parameters are split
  into `d` blocks by a public random partition; each round every client is assigned one block uniformly at random,
  and the assignment is kept secret. The client's clipped update is nonzero only on its block; the amplified accountant
  is reported, and the comparison is empirical at matched accuracy.
- **Design.** S1's frozen-head regime, `d` in {2, 4}, three noise levels; global DP and metric privacy from committed P5
  runs.
- **Attackers.** The standard calibrated attacker; a *decoding attacker* that infers which block the target moved from
  the block-wise change of the released model, by analogy with Q6a-0's cohort decoding; and the assignment-known case
  (T-B, Section 2, item 9).
- **Gate G-V2** as G-S1 against global DP and metric privacy under T-A with the decoding attacker; T-B reported. The
  GPU stage needs a new decision.

### Q3-T Blind schedule inference at 100 rounds (optional)

As specified in `research/cia_roadmap_v4/ROADMAP.md` (Q3 optional test): the composite and metric privacy at 100
rounds, every round logged; the Gaussian model predicts blind AUC about 0.57 at 100 rounds. The only open item with a
sharp out-of-sample prediction.

### R3 Results handoff

Cumulative handoff v2-v5 in the format of v4's, every headline number checked by `handoff/check_numbers.py`.

## 4. The LSMA mechanism and the evidence behind it

### 4.1 Mechanism (frozen head; one step per round)

Notation: client `i`, class `c`, `A_i` the classes client `i` holds, `g_{i,c}` the mean gradient over client `i`'s
class-`c` records at the current model.

1. **Once, before training:** each client releases its holder indicator vector (which classes it holds with at least
   `s` records); the server sums them and adds Gaussian noise: `n~_c = n_c + N(0, s_n^2)`, floored at `m`.
2. **Each round:** client `i` sends `clip(g_{i,c}, C)` for each `c` in `A_i` (zero elsewhere).
3. **Server:** for each class, `G_c = (sum_i clip(g_{i,c}, C) + N(0, (z C)^2 I)) / n~_c`; the update is
   `sum_c pi_c G_c` with fixed public weights `pi` (uniform by default).

The contrast with what failed:
- FedAvg sums each client's record-weighted gradient: a client's label counts set how much each class moves.
- PN and logit adjustment balance classes inside a client, then *sum* over clients: holding class c still adds mass
  to class c (the presence channel).
- LSMA *averages* over the clients holding class c: holding class c adds one more estimate of the same average, not
  more mass.

### 4.2 Sensitivity and side channels to watch

- Each client touches at most `|A_i|` class sums, each by at most `C`; with the floor, each class average moves by at
  most `C / m`, and the combined update by at most `C * sum_{c in A_i} pi_c / m`. With `m` below `n`, the formal
  noise needed for a fixed `mu` is larger than FedAvg's `C / n`. This is reported (Section 2, item 4); the gate is
  empirical, as for every mechanism since v2.
- The holder counts are a release: they are noised once and never change, so they cannot leak round by round. A
  data-dependent denominator is exactly what made metric privacy's noise level a side channel (A-4), which is why the
  count is released once, with noise, and accounted.
- Rare classes: when `n_c` is small, removing the target changes `G_c`'s variance a lot, and at `n_c = 1` empties the
  class. Section 2, item 3 keeps these targets visible.

### 4.3 Toy evidence (zero GPU)

Script `scripts/toy_lsma.py`; tables `tables/toy_lsma_sweep.csv` and `tables/toy_lsma_matched.csv`. Softmax
regression on synthetic class-conditional Gaussians, 48 clients from a label-Dirichlet(0.3) split, records iid within
class (the LSMA premise holds exactly), FedSGD with a 50% minibatch, 50 rounds, removal adjacency, 8 targets, 24 IN and
24 OUT runs each. Three rules: plain FedAvg; **within-client balancing** (`cbal`: each client weights its classes
equally, then the server sums, the family of logit adjustment and PN); and LSMA. The attacker is the mean
shadow-sample loss over 10 checkpoints. Intervals bootstrap the 8 targets, so they are rough.

| Matched accuracy | FedAvg | Within-client balancing | LSMA | LSMA minus within-client [95%] |
|---|---|---|---|---|
| No noise (accuracy 0.658-0.661) | 0.939 | 0.760 | 0.615 | — |
| 0.655 (near the no-noise ceiling) | 0.800 | 0.706 | 0.596 | **-0.110 [-0.164, -0.054]** |
| 0.64 | 0.734 | 0.555 | 0.605 | +0.050 [-0.015, +0.110] |
| 0.60 | 0.631 | 0.534 | 0.530 | -0.004 [-0.040, +0.030] |

What it says, and what it does not:
1. **Across-client normalization closes the presence channel where noise is small.** Without noise, LSMA cuts the
   attacker from 0.939 (FedAvg) and 0.760 (within-client balancing) to 0.615 at the same accuracy, and the advantage
   over within-client balancing holds at the near-ceiling target (-0.110). The residual 0.615 is the predicted
   sample-size channel (Section 4.2).
2. **Once noise is large enough to cost accuracy, the two balanced rules are indistinguishable** (0.64 and 0.60
   rows). In this toy, most of the gain over FedAvg at lower accuracy comes from balancing at all.
3. **The toy is optimistic about balancing in general.** Here within-client balancing beats FedAvg by about 0.1 at
   matched accuracy; on real data, logit adjustment gave no measurable privacy at matched accuracy (D-2) and PN gave
   -0.032 (Q4). So the toy cannot predict S1; it only says where to look. LSMA's distinct value, if any, is expected in
   the **high-accuracy, low-noise regime**, which is also where global DP stays near the vanilla attacker (A-2: 0.720
   at 0.786 accuracy). The gates therefore include a high-accuracy target and a no-noise LSMA arm (Section 3, S1-S2).

## 5. Directions considered and their status

| Direction | Status in v5 | Reason |
|---|---|---|
| LSMA (across-client, per-class averaging) | **Primary (S0-S4)** | Targets the measured channel (D-1) at the point where PN and logit adjustment stopped (Q4's presence channel); no published evaluation as a client-inference defense found (Section 9) |
| Decentralized / gossip training with local noise | Analytic screen (V0) | Changes what a participant observes; formal gains published, client-level evaluation at matched accuracy not found; likely to fade near consensus |
| Fill-in of missing classes with public or synthetic images (closing the presence channel inside PN) | Not opened | LSMA closes the same channel without public data; EuroSAT has 20 public images; client-side generators exist for accuracy ([Yao 2024](https://doi.org/10.48550/arXiv.2409.14063), not read in full) |
| Dispersion inflation (attack on metric privacy's calibration) | **Audit extension (X1)** | Follows from computing `d_t` on unclipped models; related attacks use sybils against distributed DP ([Boenisch 2023](https://doi.org/10.1109/eurosp57164.2023.00023)) and poisoning to amplify inference ([Mo 2025](https://doi.org/10.48550/arXiv.2507.00423)); not found for metric privacy |
| Canary-based empirical epsilon | Audit measurement (X2) | Method published ([Andrew 2024](https://doi.org/10.48550/arXiv.2302.03098)); not applied to metric privacy |
| Hidden intermediate models / release policy | Zero-GPU bound (V1) | TEE-based FL hides the training model from participants ([Mo 2021](https://doi.org/10.1145/3458864.3466628)); V1 measures the most it could buy |
| Secret submodel assignment | CPU screen (V2) | Amplification from secret per-client randomness ([Dong 2025](https://doi.org/10.48550/arXiv.2503.03043)); inherits subsampling's T-A dependence |
| Sharing averaged data (mean-augmented FL) | Not recommended | Averaged batches reveal the label mix, the channel D-1 identifies ([Yoon 2021](https://doi.org/10.48550/arXiv.2107.00233), not read in full) |
| Robust aggregation (median-filtered, InferGuard-style) | Reported arm in S1; repair arm in X1 against active participants | Mitigates client-side distribution inference, but evaluated without matched accuracy, at 10 clients ([Xu 2024](https://doi.org/10.1145/3589335.3651555)); contribution caps already failed here (D-6) |
| Property unlearning / adversarial regularization against a label-mix attacker | Not recommended | Effective against the specific adversary trained against, does not generalize to a class of attackers ([Stock 2023](https://doi.org/10.5220/0012049200003555), not read in full) |
| Federated distillation on public data | Not recommended | Needs a public pool; label distribution and membership still leak through shared logits ([Shi 2025](https://doi.org/10.56553/popets-2025-0127), not read in full) |
| Personalization with a stronger attacker | Deferred | Changes the threat model (`SUMMARY.md` Section 6, item 3); clustered personalization can raise risk for minority clients ([Jung 2025](https://doi.org/10.48550/arXiv.2503.09414), not read in full) |
| Noise-side rules, correlated noise, label-channel PN, cohort decoding, body-only personalization, metric privacy's noise channel | Closed by v4 | `SUMMARY.md` Section 4 |
| Many small owners on the full CNN | Deferred | Characterizes a regime, no defense claim |

## 6. Compute

| Package | Expected | Cap | Gate before it |
|---|---|---|---|
| W1, A0, S0, S1, V0, V1, X1-0, X1 head stage, V2 head screen | CPU only | — | approval; V2 after S1 |
| S2 (pilot + screen) | 25-33 GPU-h | 40 | G-S1 and owner decision |
| S3 | 15-20 GPU-h | 30 | G-S2 |
| S4 | 15-20 GPU-h | 30 | G-S1 |
| X1 EuroSAT stage | 10-15 GPU-h | 20 | X1-0 and decision 13 |
| X2 canary audit | 2-4 GPU-h | 5 | A0's power check and decision 14 |
| Q3-T (optional) | 15-25 GPU-h | 25 | decision 9 |
| **Total** | **about 95** | **150** | |

Laptop GPU at its 50 W limit; measured v4 cost about 0.1 GPU-h per randomized-inclusion EuroSAT run plus about 30% for
every-round scoring (v4 Q1: 34.3 GPU-h of occupancy).

## 7. Decision flow

1. Owner approves Section 1 (Section 10).
2. In parallel: W1 (paper), A0 and S0 (CPU), V0, V1 and X1-0 (zero GPU), then X1's frozen-head stage (CPU).
   X1-0's prediction decides whether the owner opens X1's EuroSAT stage; X1 can enter the audit paper if it closes in
   time.
3. S1 on CPU once S0 and A0 close. **If G-S1 fails, LSMA closes**, and v5 reduces to the paper, V0 and the optional
   Q3-T.
4. If G-S1 passes: the owner opens S2; S4 can start at the same time.
5. If G-S2 passes: S3. A passing S2 and S3 make the second paper; S4 sets its scope.
6. After S1 closes: V2's head screen (CPU). After A0's power check: X2 if decision 14 allows.
7. Q3-T if decision 9 allows. R3 after the last package.

## 8. Agent prompt (Agent L)

**Shared opening (paste first in every session)**

```
You are an autonomous research agent on this repository. Follow AGENTS.md. Then read, in order:
HANDOFF.md; research/cia_roadmap_v4/SUMMARY.md; research/cia_roadmap_v4/RESULTS_HANDOFF.md;
research/cia_roadmap_v5/ROADMAP.md (Sections 0-4 and 6-7, and your packages in Section 3).
The owner decisions in ROADMAP.md Section 1 (as approved in Section 10) and the measurement standard in Section 2
(v4's plus the v5 additions) are binding. Work through your packages in order, obey gates, caps, file ownership and
escalation rules, and never merge into master. Open your own sparse worktree for each branch
(.agents/skills/worktrees/SKILL.md). Training runs need the owner's authorization recorded in Section 10.
Before your first code change, write your package's STATE.md and reply with five bullets: hypothesis; design (worlds,
replicates, and a statement that no private randomness is shared between worlds); attackers (including the vanilla
validation and, for LSMA, attackers 2a-2d; for X1, the T-C attacker) and metrics (AUC, TPR at 1% and 5% FPR, d' ratio); the gate rule copied
verbatim, including what happens to untestable targets and rare-class targets; files you will touch.
```

**Agent L**

```
You are Agent L on the owner's Ubuntu laptop (one GPU; Ray needs TPU_VISIBLE_CHIPS= as in results/cia_v4/MACHINE.md).
Packages, in order: A0 and S0 (CPU); V0, V1 and X1-0 (zero GPU); X1's frozen-head stage (CPU); then S1 (CPU) once
A0 and S0 are closed by the owner, and V2's head screen after S1. Then, only if ROADMAP.md Section 10 records the owner
opening them: S2, S4, S3, X1's EuroSAT stage, X2, V2's GPU stage and Q3-T. Before any new analysis reports a number,
reproduce a published v4 number to 3 decimals (A0: Q1's +0.008 at 0.740; S1: Q4's PN row; X1: P3's metric privacy 1x
AUC 0.706). T-C results never enter a passive gate (Section 2, item 7). Log every round in every
run. Derived tables go in tables/, not data/ (repo-wide .gitignore rule).
```

## 9. Literature scan for this roadmap (2026-12-04)

Question: which defense families against client (user-level) inference exist beyond noise calibration, and has
across-client, per-class averaging been evaluated as one? Sources: web search and arXiv/Crossref lookups; the
earlier corpus is in `research/cia_review_2026-10/` and `research/cia_roadmap_v4/NOVELTY_REFRESH.md`.

| # | Question | Verdict | Closest work and the difference |
|---|---|---|---|
| L1 | Do noise-based defenses fail against distribution inference elsewhere too? | **Published** | DP-SGD at epsilon 1.0 and 0.12 cut attack accuracy on Census19 only to 69-73%, and back to 86-92% when the attacker also trains with DP; task accuracy and leakage correlate (r > 0.55); under-sampling or over-sampling the training data to another ratio of the protected property brings attacks to 52-59% at about 1 pp accuracy cost ([Suri 2023](https://doi.org/10.1109/satml54575.2023.00019); framework in [Suri 2022](https://doi.org/10.56553/popets-2022-0121)). Centralized, one trainer, property known to the trainer |
| L2 | Class-wise (per-class) aggregation in FL | **Published for accuracy** | Class-wise federated averaging for personalization ([Lee 2024](https://doi.org/10.48550/arXiv.2406.07800), not read in full); gradient re-balancing for long-tailed FL ([Xiao 2023](https://doi.org/10.48550/arXiv.2310.07587), not read in full). Neither evaluates privacy |
| L3 | Across-client per-class averaging as a client-inference defense at matched accuracy | **Not found** | Label-distribution defenses act inside clients: LDPM ([Jiang 2024](https://doi.org/10.1109/sp54263.2024.00113)), RR-Label in CMI ([Zheng 2024](https://doi.org/10.1109/tdsc.2023.3346692)). A search result, not proof of absence |
| L4 | Aggregation rules against client-side distribution inference | **Published, not at matched accuracy** | InferGuard keeps updates within a multiple of the coordinate-wise median's norm; evaluated against GAN reconstruction at 10 clients, with accuracy reported in one table only ([Xu 2024](https://doi.org/10.1145/3589335.3651555)) |
| L5 | Decentralization as a privacy amplifier against curious participants | **Formal results published; client-level evaluation at matched accuracy not found** | Network DP and pairwise network DP (Cyffers 2022, 2022b, not read in full); record-level MIA falls with better graph mixing, attacker an omniscient observer, partial accuracy matching ([Touat 2025](https://doi.org/10.48550/arXiv.2412.12837)); decentralized no safer without noise (Pasquini 2023, not read in full) |
| L6 | User-level inference defenses | **Partial** | Limiting a user's contribution reduces user inference against fine-tuned LLMs at a cost in data ([Kandpal 2024](https://doi.org/10.18653/v1/2024.emnlp-main.1014), not read in full); contribution caps failed here (D-6) |
| L7 | Property-inference-specific defenses | **Published, limited** | Property unlearning does not generalize across attackers (Stock 2023, not read in full) |
| L8 | Collaborative FL membership defenses | **Related, record-level** | CoFedMID ([Bai 2026](https://doi.org/10.48550/arXiv.2601.06866), not read in full) targets trajectory-based record MIAs |

A second pass the same day, on further defenses and on attacks aimed at metric privacy, is in
`DEFENSES_AND_ATTACKS_REVIEW.md`; it is the source of packages X1, X2, V1, V2 and A0 item 5.

What this means for v5: L1 is the strongest outside support for the project's own A-3 result and for a
re-sampling-type defense when the protected property is known. L2 shows per-class aggregation is a normal FL tool, so
LSMA's accuracy is not exotic; L3 is the gap v5 tests.

## 10. Owner decisions after approval

Decisions taken during v5 are recorded here, dated and numbered from 1.

| # | Decision |
|---|---|
| 1 | **2026-12-04: Section 1 approved, with decision 8 changed and training runs pre-authorized** (owner, in a Claude Code session on the laptop). Decisions 1-7 and 9-11 are binding as written. **Decision 8 becomes: one agent, Agent L, on the owner's Ubuntu Legion laptop, does every package including W1 (the audit paper draft, branch `docs/cia-paper-draft`).** Agent L runs autonomously in a tmux session. **Pre-authorization:** when a gate result is recorded under its frozen protocol, Agent L may treat that gate as decided and open the packages it unlocks without waiting for the owner: G-S1 passes, then S2 (pilot and screen) and S4; G-S2 passes, then S3, each within its Section 6 cap. This records the owner's authorization of those training runs. Agent L stops the affected package, writes `ESCALATION.md` and waits for the owner if a gate fails or is not testable (it then writes the closing report the kill rule asks for and moves on to its other open packages), if a package projects above 1.25x its cap, if the attacker is blind (Section 2, item 1), or if a protocol question is ambiguous. Q3-T is not pre-authorized (decision 9 stays: an owner decision). The owner still merges into `master`; Agent L never does, apart from this one setup fast-forward to `docs/cia-roadmap-v5`, done by the owner's session |
| 2 | **2026-12-04: version 2 approved, with escalation answers** (owner, in a Claude Code session on the laptop). (a) **Decisions 12-14 approved as written, and their GPU stages pre-authorized** under decision 1's rules: Agent L may open X1's EuroSAT stage (cap 20 GPU-h) once X1-0 closes, and X2 (cap 5 GPU-h) once A0's power check has sized the canary count. V2's GPU stage still needs a new decision. (b) **A0 escalation item 2 (S2 power):** S2 runs at `R = 64` and its cap rises from 40 to **65 GPU-h**; pre-authorized as before if G-S1 passes. Decision 5 changes accordingly for the LSMA gates (G-S1, G-S2, G-S3): the gate is read at `R = 64` wherever the design runs it, and the `R = 32` reading (first 32 replicates) is reported alongside; a disagreement between the two readings is reported, not escalated. (c) **V0 closed** as a discussion point for the paper (G-V0 fails in the heterogeneous primary setting; neighbours always exposed); no `h` calibration. (d) **Decision 9 (Q3-T): authorized** after S1 closes, cap 25 GPU-h, when the GPU is free. Programme cap: about 175 GPU-h (150 plus S2's 25) |
| 3 | **2026-12-04 evening: answers to the S2, S4 and Q3-T escalations, and V2's close acknowledged** (owner, in a Claude Code session on the laptop). (a) **S2 runs at `R = 32`** on P3's design with the committed global DP and metric privacy references (LSMA 128, logit adjustment 96, the pilot; about 50 GPU-h, cap 65). This changes decision 2(b) for S2: its gate is read at `R = 32`. **Pre-authorized extension, rule fixed now before any S2 result:** if G-S2 does not pass at `R = 32` but, at a gated target, LSMA's point estimate is at least 0.03 below both global DP and metric privacy, Agent L extends to `R = 64` for LSMA, global DP and metric privacy only (logit adjustment and the control stay `R = 32` reported rows; about 50 GPU-h more, extension cap 60) and reads the gate at `R = 64`. If G-S2 passes at `R = 32`, or LSMA is less than 0.03 below either reference at every gated target, no extension. (b) **S4: part (i) on EuroSAT** (the D-1 premise test on vanilla with the feature-skewed EuroSAT partition, 32 runs, about 7 GPU-h, cap 10). Part (ii) (LSMA against global DP at matched accuracy on the same partition) runs only if G-S2 passes, cap 15. (c) **Q3-T: the composite only** (64 runs, about 17 GPU-h, cap 25); the matched statement against metric privacy at 100 rounds is dropped. (d) **V2 closed** per its kill rule; acknowledged. (e) **GPU order** after X1's EuroSAT stage and X2: S2, then S4 part (i), then Q3-T |
| 4 | **2026-12-05 evening: answer to S2 escalation 2 (LSMA does not train the EuroSAT CNN from scratch)** (owner, in a Claude Code session on the laptop). (a) **S2 closes as a negative result**: G-S2 is not testable (LSMA at chance accuracy); the finding goes to the paper's defenses section, and LSMA's claim is limited to fixed features (S1). S3 and S4 part (ii) do not run. (b) **Warm-start pilot, pre-authorized, cap 4 GPU-h, accuracy only:** LSMA on all layers starting from a warm-started model, 4 replicates, 50 rounds in total, at no server noise and at r = 0.003092. Default warm start: the first `k` rounds (default 10) of global DP at the same noise on the same design, then LSMA for the remaining rounds, so the warm start stays inside the same privacy accounting; Agent L may choose another warm start if it states why in `STATE.md` before the runs. The pilot reports accuracy per round and whether LSMA continues to learn after the switch (final accuracy at least 0.70, the level needed to reach the 0.740/0.660 targets' neighbourhood, recorded as the pilot's reading). No privacy gate and no screen: any follow-up screen is a new owner decision. (c) **GPU order:** finish the current queue (S2 pilot completion, S4 part (i), Q3-T), then the warm-start pilot |
| 5 | **2026-12-05 evening: X1 and X2 go into the audit paper now; a standalone attack paper is deferred** (owner, in a Claude Code session on the laptop). (a) W1 gains an active-attacker section from committed X1 and X2 results: dispersion inflation under T-C (kept apart from the passive results, Section 2 item 7), its two repairs, and the canary-based empirical epsilon; no new GPU. (b) The owner wants a **standalone attack paper** later; its scope and extra experiments (e.g. the paper's 3-client Alzheimer setting, `R = 64` on EuroSAT, a `lambda` sweep, the selective and stealth variants, repair (b) on the CNN, CIFAR-10) are decided after the current queue and the warm-start pilot finish. Agent L lists in `OWNER_SUMMARY.md` what such a paper would still need, with GPU-h estimates, but runs nothing for it |
