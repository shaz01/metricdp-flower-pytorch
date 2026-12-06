# CIA roadmap v5, S2: LSMA on the EuroSAT CNN (closed as a negative result)

Agent L, CUDA laptop, 2026-12-05. Package S2 of `research/cia_roadmap_v5/ROADMAP.md`; protocol in
`results/cia_v5/lsma_cnn/STATE.md`, escalations in `results/cia_v5/lsma_cnn/ESCALATION.md`. Closed by the owner in
ROADMAP Section 10 decision 4(a): **G-S2 is not testable because LSMA does not train the CNN from scratch**. This is
reported as a negative result for the paper's defenses section. S3 and S4 part (ii) do not run.

## Question and gate

S1 found that label-share-masked aggregation (LSMA) lowers the label channel on the frozen head at matched accuracy
(`reports/cia_v5_s1_lsma_head.md`). S2 asked whether the same holds on the EuroSAT CNN trained from scratch, on P3's
design (`design_seed = 2`, 32 of 48 slots, `R = 32`, decision 3(a)). Gate G-S2 compares LSMA at matched accuracy
(0.740, 0.660, 0.786) against global DP and metric privacy (committed Q1/P3 references) and against logit adjustment.
The screen (LSMA 128 runs, LA 96 runs) was to follow an accuracy-only pilot that chose the LSMA client variant.

## Pilot (accuracy only, pre-registered)

Two client variants × two server-noise levels × replicates 0-3, 50 rounds, P3's design:

- **Class-sliced:** each client trains one copy of the global model per held class, 5 local epochs on that class's
  records, and releases the per-class clipped updates.
- **One-step:** the same with one local step per held class (`--local-steps 1`).
- **Levels:** no server noise (`free`; holder counts are still noised) and `r = 0.003092` (`nm = 0.098944`).

Server accuracy (from each run's `server_evaluate_metrics`, `results/cia_v5/lsma_cnn/results/`):

| Variant, level | Replicate 0 | 1 | 2 | 3 | Mean final | Highest any round |
|---|---|---|---|---|---|---|
| Class-sliced, free | 0.116 | 0.116 | 0.219 | 0.155 | 0.151 | 0.219 |
| Class-sliced, r = 0.003092 | 0.116 | 0.116 | 0.116 | 0.111 | 0.114 | 0.281 |
| One-step, free | 0.116 | 0.116 | 0.214 | 0.111 | 0.139 | 0.216 |
| One-step, r = 0.003092 | 0.116 | 0.116 | 0.111 | 0.111 | 0.113 | 0.221 |

Every run starts at 0.120 (round 0) and is at 0.111-0.119 at round 10. No run exceeds 0.281 at any round. For
comparison, on the same design global DP at `r = 0.003092` (Q1 `q1-gdp-r2x`, replicates 0-3) reaches 0.535 at
round 10 and 0.728 at round 50, and vanilla (M2) reaches 0.798. The selection rule (`pilot.py`, fixed before any
run) chose class-sliced (0.114 against 0.113 at `r = 0.003092`) and the low level set, since both variants are far
below 0.66 (`pilot.json`).

Noise does not explain the failure: the noise-free runs are as flat as the noisy ones.

## Why LSMA stalls here (CPU check of one round)

`results/cia_v5/lsma_cnn/one_round_check.py`: same initial model, 3-4 clients, no noise.

- **One-step.** Adam's first step moves every weight by about the learning rate, so each per-class contribution has
  norm 0.54 whatever its gradient. The combined LSMA update is about half FedAvg's size, at cosine 0.21 to it.
- **Class-sliced.** A model trained on one class quickly learns "predict class c", and its gradient vanishes. The
  per-class updates (norm about 1.6-3.2) partly cancel when averaged over classes: the combined update has norm 0.51
  against FedAvg's 2.08, at cosine 0.34.
- **Why the head works.** On the frozen head (S1) the features are fixed and each class mainly moves its own
  classifier row, so per-class averaging is close to FedAvg. A CNN trained from scratch needs contrastive signal
  inside each local update, which single-class training does not have.

The code path is the one S1 validated, and the contribution and holder counts match the design (173 per round), so
this is a property of the method, not an implementation bug.

## Outcome

- **G-S2: not testable.** An LSMA curve at chance accuracy reaches none of the matched-accuracy targets, so the screen
  was not started (stop condition; escalation 2).
- **Decision 4(a):** S2 closes as a negative result. LSMA's S1 gain holds only where the features are fixed. S3 and
  S4 part (ii) do not run.
- **Fix found on the way:** the runner rejected `--noise-ratio 0` for LSMA, so the noise-free pilot runs failed at
  launch. LSMA now accepts `r >= 0` (the DP modes still need `r > 0`).
- **GPU used:** about 3 GPU-h for the pilot, against the 65 GPU-h cap.

## Warm-start pilot (decision 4(b))

Pre-authorized, cap 4 GPU-h, accuracy only (`results/cia_v5/lsma_cnn/warm_start/STATE.md`). Rounds 1-10 are global DP
at the same noise multiplier (clipped FedAvg at `r` = 0), rounds 11-50 are class-sliced LSMA on all layers, P3's
design, replicates 0-3, 8 runs. Numbers from `results/cia_v5/lsma_cnn/warm_start/analysis.json`.

Mean server accuracy over the 4 replicates:

| Level | Round 5 | Round 10 (switch) | Round 11 | Round 12 | Round 15 | Round 50 | Final per replicate |
|---|---|---|---|---|---|---|---|
| `r` = 0 | 0.377 | 0.589 | 0.281 | 0.384 | 0.133 | **0.136** | 0.171 / 0.116 / 0.099 / 0.159 |
| `r` = 0.003092 | 0.356 | 0.535 | 0.301 | 0.407 | 0.139 | **0.144** | 0.116 / 0.116 / 0.217 / 0.130 |

References on the same design: global DP at `r` = 0.003092 (Q1, replicates 0-3) reaches 0.535 at round 10 and 0.728
at round 50; vanilla (M2) 0.798.

**Reading (decision 4(b), as fixed in the STATE):**
- Final accuracy at least 0.70: **no** at either level (0.136 and 0.144).
- LSMA continues to learn after the switch: **no**. Accuracy falls from 0.589 / 0.535 at the switch to about 0.28-0.30
  in the first LSMA round, oscillates for a few rounds (a high of 0.384 / 0.407 at round 12, never above it) and settles near chance
  by round 15, then stays there to round 50.

So starting LSMA from a model that already reaches 0.54-0.59 does not rescue it: the class-sliced update destroys the
warm-started model within a few rounds. This agrees with the CPU diagnosis above (the per-class updates cancel and the
combined update points away from FedAvg's). The warm-start variant tried is only the one decision 4(b) names (global DP for
10 rounds, then all-layer LSMA); the options of last-layer-only LSMA over a shared body or more local steps per class remain
untried. Any follow-up screen is a new owner decision, and none was run.

GPU: about 1.75 GPU-h (2026-12-06 14:45 to 16:30), within the 4 GPU-h cap.
