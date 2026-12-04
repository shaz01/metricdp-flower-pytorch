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
