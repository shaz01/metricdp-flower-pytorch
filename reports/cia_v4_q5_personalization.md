# CIA roadmap v4, Q5: personalization pilot (FedRep, body-only release)

Package Q5 of `research/cia_roadmap_v4/ROADMAP.md` (direction G4), Agent L, branch `feature/cia-v4-personalization`,
on the CUDA laptop (GPU at 50 W). Pilot gate "no leakage to defend"; closed by the owner on 2026-12-02 (ROADMAP Section
10 decision 9, recorded on `feature/cia-v4-every-round`): the screen does not open. Reopened for one control (decision
10); its reading, "probe attacker too weak", is in Section 8. A stronger body attacker followed (decision 11, Section 9):
"body attacker still too weak"; closed by the owner on 2026-12-03 (decision 12). Not merged by Agent L.

All numbers come from committed artifacts in `results/cia_v4/personalization/`: `STATE.md` (design and log),
`PROTOCOL.md` (fixed before any code or run), `analysis.json` (from `analyze.py`), `FINDINGS.md`, and the 8 runs in
`results/`.

## 1. Question

If only the convolutional body is released and each client's classifier head stays local, much of the label-mix
channel (D-1) is never released. Before screening DP variants of this defense, the pilot checks the precondition:
does personalized training without noise leak enough to be worth defending (AUC at least 0.65 for an attacker on the
released bodies)?

## 2. Design

- EuroSAT in M2's regime (48 slots, label-Dirichlet 0.3, layout 42, 50 rounds, equal weights), randomized inclusion
  with `design_seed = 2`, replicates 0-7 of the `R = 32` design (four complementary pairs; each candidate IN in 4 of 8),
  every round logged. One configuration, `q5-pfl-vanilla`, 8 runs.
- **Mechanism (FedRep-style):** the head is the last linear layer. Each client keeps its head in a local file across
  rounds, trains it for 1 epoch with the body frozen, then the body for 5 epochs with the head frozen, and returns the
  model with the head reset to the received one, so the released head never changes. Client evaluation uses the
  client's own head. Heads are deleted after scoring and never committed.
- **Attacker:** at every checkpoint, a multinomial logistic-regression probe (standardized features, `C = 1`) fitted on
  the released body's features of one stratified half of the public test split; its cross-entropy on each candidate's
  shadow sample is the shadow loss. The calibrated attacker on the 51-checkpoint trajectory is gated; the
  11-checkpoint attacker is reported.
- **No private randomness is shared between worlds:** each replicate draws its own client and noise seeds; a
  candidate's IN and OUT trials come from different replicates.
- **Deviation (stated before any run, approved in decision 5):** 8 replicates instead of the roadmap's 4; at 4 the
  calibrated attacker's pooled covariance has zero degrees of freedom and every score is undefined.
- **Code:** default-off options in `experiments/reproduce/{runner,client}.py` and
  `results/cia_v2/randomized_inclusion/runner.py` (`--personalization fedrep`); with the option off every path is
  unchanged (160 tests pass, including committed P3 manifests rebuilding unchanged).
- **Reproduction first:** M2's vanilla AUC 0.723 from the committed runs, to 3 decimals.

## 3. Gate

"The calibrated attacker on a per-checkpoint linear probe reaches AUC at least 0.65 on personalized vanilla. Otherwise
the screen stops ("no leakage to defend")." Operational reading: the point estimate of the 51-checkpoint attacker's
all-candidate AUC over the 8 runs.

## 4. Results

| Attacker on the released body | AUC, all candidates [97.5%] | Top decile | TPR at 1% / 5% FPR |
|---|---|---|---|
| **51 checkpoints (gated)** | **0.470 [0.396, 0.544]** | 0.533 [0.015, 1.050] | 0.000 / 0.023 |
| 11 checkpoints | 0.491 [0.401, 0.581] | 0.598 [-0.076, 1.271] | 0.008 / 0.016 |

**Gate: no leakage to defend.** Both attackers are at chance. With four complementary pairs the top-decile intervals
are uninformative (reported only).

Accuracy at round 50: personalized 0.893 (mean over clients; the lowest client averages 0.726); global (the probe on
the probe-evaluation half) 0.838.

**Exploratory, computed after the gate:** M2's committed vanilla runs restricted to the same 8 replicates (identical
membership matrix; full model released; standard 11-checkpoint attacker) give 0.647 [0.516, 0.778], against 0.723 at
`R = 32`. The 8-replicate design lowers the AUC and widens the interval but still sees a leaking release.

## 5. Anomalies and deviations

- 8 replicates instead of 4 (Section 2). With 8, the gate threshold 0.65 sits at the AUC a non-personalized vanilla
  release reaches on the same replicates (0.647), so a borderline pilot would have been hard to read; the observed
  0.470 is not borderline.
- No run failed; median 1,620 s per run with two at once.

## 6. Conclusions

- Against a participant who probes every released body with a linear classifier fitted on public data, personalized
  training with local heads leaks nothing measurable on EuroSAT (0.470 [0.396, 0.544]); the screen of DP variants has
  nothing to improve on for this attacker, and stops.
- The pilot cannot separate two explanations: personalization removes the client's footprint from the released body,
  or the probe attacker is weaker than the standard attacker even on a non-personalized release (the probe is refitted
  at every checkpoint, adding noise to the trajectory). The control that would separate them (the probe attacker on
  non-personalized vanilla, 8 runs) was not run (decision 9).
- The label-mix surrogate and the shared-part distribution attacker (after Ma et al. 2026, who infer label
  distributions from shared parts) belonged to the screen and were not run. The result is therefore "no leakage for the
  probe attacker", not "personalization hides clients".

## 7. Cost

8 runs, about 1.8 h wall clock (22:19 to 00:07, two at once) at the 50 W limit, plus CPU scoring inside each run.

## 8. Control: the probe attacker on non-personalized vanilla (decision 10)

Fixed before any code or run (`PROTOCOL.md` Section 6): `q5-vanilla-probe`, 8 runs on the pilot's replicates and seeds
(paired with the pilot), ordinary FedAvg training, every checkpoint scored by the pilot's body probe and, on the same
runs, by the standard attacker on the full released model (new default-off runner option `--scoring probe`; training
unchanged; 162 tests pass). Source: `control_analysis.json`.

| Runs | Attacker | 51 checkpoints [97.5%] | 11 checkpoints [97.5%] |
|---|---|---|---|
| Control (vanilla) | body probe | 0.505 [0.320, 0.689] | 0.478 [0.413, 0.542] |
| Control (same runs) | standard, full model | 0.663 [0.580, 0.747] | 0.649 [0.598, 0.699] |
| Pilot (personalized) | body probe | 0.470 [0.396, 0.544] | 0.491 [0.401, 0.581] |

Paired at 51 checkpoints: pilot minus control (probe) -0.034 [-0.222, +0.153]; control probe minus control full model
-0.158 [-0.329, +0.013].

**Reading: "probe attacker too weak".** On a release that leaks to the standard attacker (0.663), the probe attacker
is at chance (0.505). The pilot's "no leakage to defend" is therefore a property of the attacker, not evidence that
personalization hides clients. Whether body-only release is a defense remains open; testing it needs a stronger
attacker on the released body. Cost: 8 runs, 16:57 to 18:43 with two at once.

## 9. Stronger body attacker: update alignment (decision 11)

Fixed before any code or run (`PROTOCOL.md` Section 7). At every round the attacker fits the probe on the previous
released body, takes the gradient of the target's shadow loss through the probe head with respect to the body, and
measures its cosine with the released body's change; the 50-round trajectory goes into the calibrated attacker.
Validated first on vanilla (V at least 0.65), then the paired effect of personalization. 32 runs (vanilla and
personalized, replicates 0-15), new default-off runner option `--scoring alignment` (training unchanged; 167 tests
pass). Source: `alignment_analysis.json`.

| Runs | Attacker | AUC, all rounds [97.5%] |
|---|---|---|
| vanilla | body alignment (V) | 0.521 [0.489, 0.554] |
| vanilla | full-model loss (standard) | 0.702 [0.655, 0.750] |
| vanilla | full-model alignment | 0.703 [0.626, 0.780] |
| personalized | body alignment | 0.507 [0.449, 0.565] |
| personalized | label-mix alignment | 0.558 [0.515, 0.601] |

E (personalized - vanilla, body alignment): -0.014 [-0.098, +0.070].

**Reading: "body attacker still too weak"; Q5 closes by its own rule.** Update alignment is as strong as the standard
attacker on the full model (0.703 against 0.702) but at chance through a public probe head on the body (0.521). The
attackers built here cannot reach a client's footprint in a released body without the clients' heads, so whether
body-only release is a defense stays unmeasured. Cost: 32 runs, 21:11 to 04:51 (about 7.7 h) with two at once.
