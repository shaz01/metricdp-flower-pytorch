# S2 LSMA on the EuroSAT CNN: state

Package S2 of `research/cia_roadmap_v5/ROADMAP.md` (Section 3), opened 2026-12-04 by G-S1 passing (decision 2(b):
`R = 64`, cap 65 GPU-h, pre-authorized). Agent L, CUDA laptop. Branch `feature/cia-v5-lsma-cnn` (from
`feature/cia-v5-lsma`).

## Five bullets (written before the first code change)

- **Hypothesis.** LSMA's head result (G-S1: -0.101 against global DP at 0.843) carries over to the EuroSAT CNN with 5
  local epochs. Class-sliced local updates (each client trains a copy of the model on each held class separately)
  keep the label mix out of the release, so at matched accuracy LSMA's attack AUC is at least 0.05 below global DP and
  metric privacy.
- **Design.** P3's design (`design_seed = 2`, 32 candidates, 16 IN plus 16 always-in non-candidates, every round
  logged), extended to `R = 64` by decision 2(b): replicates 32-63 come from a second balanced complementary-pair
  block, as in S1. Pilot: class-sliced against one-step LSMA at no server noise and one noise level, 4 replicates each.
  Screen: LSMA at four levels including no server noise, and logit adjustment at three levels. Global DP and metric
  privacy reuse the committed Q1/P3 runs for replicates 0-31 and need new runs for 32-63. **No private randomness is
  shared between worlds**: each replicate has its own client, noise, count-release and sampling streams, and a
  candidate's IN and OUT trials come from different replicates.
- **Attackers and metrics.** Vanilla validation: M2's vanilla runs of this design (11 checkpoints, AUC 0.723 >= 0.65).
  Attackers 2a-2d (class-resolved per-class shadow losses, label-mix surrogate, sample size on probe class logits,
  standard 51-checkpoint calibrated); the gate uses the strongest on LSMA at each target. AUC with the pair jackknife at
  97.5%, TPR at 1% and 5% FPR, `d'` ratio (reference AUC >= 0.55), lowest-client and per-class accuracy, formal `mu`.
- **Gate rule (ROADMAP S2, verbatim).** "Gate G-S2 as G-S1, at 0.740 and 0.660 and at a high-accuracy target (global
  DP 1x reached 0.786 at AUC 0.720, A-2), with lowest-client accuracy reported; a target outside a curve is "not
  testable"." G-S1's conditions: LSMA at least 0.05 below global DP and below metric privacy, intervals below 0; at
  least 0.03 below the within-client baseline and the arm-5 control; vanilla attacker check passed; rare-class targets
  reported as their own row. Read at `R = 64` with the `R = 32` reading reported alongside (decision 2(b)).
- **Files.** `experiments/reproduce/client.py` (opt-in class-sliced LSMA client), `experiments/reproduce/server.py`
  and `runner.py` (opt-in `lsma` privacy mode using `metricdp_pytorch/lsma_strategy.py`),
  `results/cia_v2/randomized_inclusion/runner.py` (opt-in LSMA option, per-class shadow logging, block-2 design),
  `results/cia_v5/lsma_cnn/` (this file, PROTOCOL.md, analysis, tests), `reports/cia_v5_s2_lsma_cnn.md`.

## Cost projection and stop (2026-12-04)

Measured cost of an every-round EuroSAT run on this laptop: v4 Q1 used 34.3 GPU-h of occupancy for 160 runs, about
0.21 GPU-h per run. Counts at `R = 64`:

| Item | Runs | GPU-h at 0.21 |
|---|---|---|
| LSMA, 4 levels x 64 | 256 | 54 |
| Global DP 1x/2x/4x and metric privacy 1x/2x/4x, replicates 32-63 (committed runs stop at 31) | 192 | 40 |
| Logit adjustment, 3 levels x 64 | 192 | 40 |
| Arm-5 control, if G-S2 repeats G-S1's control condition (4 levels x 64) | 256 | 54 |
| Pilot | 16 | 3 |

The minimum (LSMA, references and pilot) is about 97 GPU-h; with LA about 137; with LA and the control about 191.
All are above 1.25 x 65 = 81. The A0 estimate behind the 65 GPU-h cap (44-60) counted the LSMA and LA runs at the
roadmap's 0.10-0.13 GPU-h per run and missed the reference runs for replicates 32-63. **S2 stops before any GPU run;
`ESCALATION.md`.** Zero-GPU preparation continues (the CNN LSMA client and its tests), so that S2 can start as soon
as the owner decides.

## Log

- 2026-12-04: opened by G-S1; projection above 1.25x the cap; escalated; implementation (zero GPU) continues.
- 2026-12-04: zero-GPU preparation done while waiting: class-sliced LSMA client (`experiments/reproduce/client.py`,
  `privacy = lsma`), server path (`experiments/reproduce/server.py`: holder matrix from the partition, counts released
  once from the noise seed with purpose 6, as on the head), `client-ids` logged by `LSMAStrategy` (the randomized-
  inclusion runner's completeness check), `lsma` accepted by the runner. 2-round smoke run (replicate 0, `r` 0.001546):
  32 clients and 173 class contributions per round, 230 s including setup (metric privacy with canaries: 163 s).
  Open for the pilot: the `--noise-ratio` mapping (LSMA divides by the noisy holder count, about 17 per class here,
  not 32, so the same ratio gives about 2x the per-class noise) and the server step (S1's `lsma1`/`lsmak` choice).
  No GPU run beyond the smoke test until the owner decides (`ESCALATION.md`).
- 2026-12-04: full test suite on this branch (LSMA client code): 1,042 passed, 2 skipped.

## Decision 3 (owner, 2026-12-04 evening): S2 at `R = 32`; escalation resolved

ROADMAP Section 10 decision 3(a): S2 runs at `R = 32` on P3's design with the committed global DP and metric privacy
references (LSMA 128 runs, logit adjustment 96, the pilot; cap 65 GPU-h, stop line 81). The gate is read at `R = 32`.
**Extension rule (verbatim):** "if G-S2 does not pass at `R = 32` but, at a gated target, LSMA's point estimate is at
least 0.03 below both global DP and metric privacy, Agent L extends to `R = 64` for LSMA, global DP and metric privacy
only (logit adjustment and the control stay `R = 32` reported rows; about 50 GPU-h more, extension cap 60) and reads
the gate at `R = 64`. If G-S2 passes at `R = 32`, or LSMA is less than 0.03 below either reference at every gated
target, no extension." GPU order (3(e)): after X1's EuroSAT stage and X2, S2 first. `ESCALATION.md` is resolved.

## Decision 4 (owner, 2026-12-05 evening): S2 closed as a negative result

- (a) G-S2 is not testable (LSMA at chance accuracy on the EuroSAT CNN); S2 closes as a negative result for the
  paper's defenses section, and LSMA's claim is limited to fixed features (S1). S3 and S4 part (ii) do not run.
  Closing report: `reports/cia_v5_s2_lsma_cnn.md`.
- (b) Warm-start pilot pre-authorized (cap 4 GPU-h, accuracy only, no gate, no screen):
  `results/cia_v5/lsma_cnn/warm_start/STATE.md`.
- (c) GPU order: the current queue (S2 pilot completion, S4 part (i), Q3-T), then the warm-start pilot.

## Protocol (fixed 2026-12-04, before any S2 training run)

- **Runs.** All on P3's design (`design_seed = 2`, replicates 0-31, 50 rounds, every round logged:
  `--checkpoint-every 1`), with `--surrogates --class-logging`.
  - Pilot (16 runs, replicates 0-3): class-sliced LSMA (5 local epochs per held class) and one-step LSMA
    (`--local-steps 1` per class), each at no server noise (`r = 0`; counts still noised) and at `r = 0.003092`.
    **Selection by accuracy only:** the variant with the higher mean final accuracy at `r = 0.003092` (tie:
    class-sliced). **Level rule:** LSMA levels are `r` in {0, 0.001546, 0.003092, 0.006184}; if the chosen variant's
    pilot accuracy at 0.003092 is below 0.66, they become {0, 0.000773, 0.001546, 0.003092}. Recorded in `pilot.json`.
  - Screen: LSMA at its four levels (128 runs) and logit adjustment (global DP with `tau = 1`, C1's value) at
    `r` 0.001546, 0.003092, 0.006184 (96 runs).
  - References: committed Q1/P3 global DP (1x, 2x, 4x, 8x) and metric privacy (1x, 2x, 4x) with M2's vanilla.
- **Attackers.** On LSMA and logit adjustment: 2a class-resolved (per-class shadow losses at every checkpoint, A0's
  share weights, one-dimensional summary), 2b label-mix surrogate, 2c sample-size (round-to-round change of the
  per-class mean test log-probabilities, A0's feature), 2d the standard calibrated attacker over 51 checkpoints. The
  committed references log only pooled shadow losses, so global DP and metric privacy are scored with 2d (A0 showed
  2a equal to 2d on both). LSMA's gate value is its strongest attacker at the target.
- **Gate G-S2** at 0.740, 0.660 and 0.786: LSMA at least 0.05 below global DP and below metric privacy, 97.5%
  intervals below 0; at least 0.03 below logit adjustment (the within-client baseline). The arm-5 control is not in
  decision 3(a)'s run list, so its condition is not applied (reported as such). Vanilla check: M2's vanilla 0.723
  (>= 0.65). Rare-class targets (a class with at most 3 holders) reported as their own row. A target outside a curve
  is not testable.
- **Cost check.** Measured on the pilot; if the pilot projects the screen above 81 GPU-h the stage stops.
- 2026-12-05 17:44-18:35: pilot started; noise-free configs failed at launch (runner rejected r = 0 for LSMA; fixed). Noisy pilot runs stay at chance (6 complete, 0.111-0.116 at round 50); CPU one-round check confirms the stall. G-S2 not testable; ESCALATION.md (second escalation). Pilot being completed as pre-registered; S2 screen not started; queue continues with S4 part (i) and Q3-T.
- 2026-12-05 19:40: decision 4 recorded; escalation 2 resolved. Warm-start switch implemented (opt-in `--lsma-warm-rounds`), smoke-tested (rounds 1-2 global DP reproduce Q1 replicate 0: 0.095, 0.187), tests pass; stage queued after Q3-T.
- 2026-12-05 22:50: pilot complete (16/16, committed without evaluation JSONs); closing report reports/cia_v5_s2_lsma_cnn.md written (warm-start section pending).
- 2026-12-05 23:10: uv run pytest on this branch: 1040 passed, 2 skipped (noise-independence module deselected while the GPU is busy; to run alone when it is free).
