# Q3-T blind schedule inference at 100 rounds: state

Optional package Q3-T of `research/cia_roadmap_v5/ROADMAP.md` (Section 3; spec in `research/cia_roadmap_v4/ROADMAP.md`
Q3), authorized by decision 2(d) after S1 closes (S1 closed 2026-12-04), cap 25 GPU-h. Agent L, CUDA laptop. Branch
`feature/cia-v5-q3t`.

## Five bullets (written before the first code change)

- **Hypothesis.** The two-parameter Gaussian model (v4 Z1) predicts that a schedule-blind attacker on the composite
  (subsampling at `q = 0.25` with logit adjustment) gains with training length: blind AUC about 0.571 at 100 rounds
  for `r` 0.000773 and 0.547 for `r` 0.003092, against 0.551 / 0.533 at 50.
- **Design.** As P3 (`design_seed = 2`, `R = 32` in complementary pairs, every round logged), at 100 rounds: the
  composite at its two levels and metric privacy at two levels (about 128 runs). **No private randomness is shared
  between worlds**: each replicate has its own client, noise and sampling seeds; a candidate's IN and OUT trials come
  from different replicates; the sampling schedule is private randomness of the replicate.
- **Attackers and metrics.** Vanilla validation: M2's vanilla runs of the design (AUC 0.723). Z1's blind attackers (top-k
  drops, drop variance, mixture likelihood ratio) plus the standard attacker, and the known-schedule attacker (T-B),
  calibrated as in v4. AUC with the pair jackknife at 97.5%, TPR at 1% and 5% FPR, `d'` ratio, and the matched
  composite minus metric privacy difference at 100 rounds.
- **Gate rule (v4 ROADMAP Q3, verbatim).** "Gate G-Q3: the best of Z1's blind attackers on the composite at 100 rounds,
  compared with the Gaussian model's prediction using the contrast measured in the same runs. "Confirmed" if the
  prediction lies inside the attacker's level interval at both levels; otherwise "model rejected", with the measured
  values reported." A level whose attacker interval cannot be computed is not testable. Rare-class targets: not
  applicable.
- **Files.** `results/cia_v5/q3t/` (protocol, analysis, tests), `reports/cia_v5_q3t.md`; the runner as committed
  (`--rounds 100`).

## Cost projection and stop (2026-12-04)

Measured on this laptop (v4 Q1): 0.21 GPU-h per 50-round every-round run with full participation. At 100 rounds:
metric privacy about 0.42 GPU-h per run; the composite trains a quarter of the clients per round but still scores
every round, about 0.27 GPU-h per run (P2's composite-to-full ratio, 35 against 55 min).

| Item | Runs | GPU-h |
|---|---|---|
| Composite, 2 levels x 32 | 64 | 17 |
| Metric privacy, 2 levels x 32 | 64 | 27 |
| Total | 128 | 44 |

That is above 1.25 x 25 = 31.25. **Q3-T stops before any GPU run; `ESCALATION.md`.**

## Log

- 2026-12-04: opened after S1 closed (decision 2(d)); projection above 1.25x the cap; escalated.

## Decision 3 (owner, 2026-12-04 evening): composite only; escalation resolved

ROADMAP Section 10 decision 3(c): the composite only (64 runs, about 17 GPU-h, cap 25, stop line 31.25); the matched
statement against metric privacy at 100 rounds is dropped. GPU order (3(e)): after S2 and S4 part (i).

## Protocol (fixed 2026-12-04, before any run)

- Runs: P3's composite (`--privacy subsampled-global-dp --sampling-rate 0.25 --logit-adjustment-tau 1.0
  --surrogates`) at `r` 0.000773 and 0.003092, `design_seed = 2`, `R = 32`, `--rounds 100 --checkpoint-every 1`.
- Gate G-Q3 (as in the five bullets): Z1's best blind attacker on the composite at 100 rounds against the Gaussian
  model's prediction using the contrast measured in the same runs; "confirmed" if the prediction lies inside the
  attacker's level interval at both levels, otherwise "model rejected" with the values. Reported alongside: the
  known-schedule (T-B) attacker and accuracy at 100 rounds (v3's P4 accuracy-ceiling question).
- The metric privacy rows of the five bullets are dropped (no runs).
- 2026-12-06 03:38: first two runs done in about 20 min (two in parallel); projection 32 pairs x 20 min = about 11 GPU-h, within the 25 GPU-h cap. Expected end about 14:00.
- 2026-12-06 04:41: 6 of 64 runs in 84 min (about 28 min per parallel pair; GPU idle during the per-round CPU evaluation). Revised projection about 15 GPU-h, within the 25 GPU-h cap; expected end about 18:00.
- 2026-12-06 14:44: all 64 runs done (about 11.5 GPU-h). Analysis: C1 reproduced (-0.095 [-0.137, -0.053]); G-Q3 confirmed at both levels (blind top-k 0.537 [0.492, 0.581] vs model 0.562; 0.534 [0.501, 0.567] vs 0.549). Report reports/cia_v5_q3t.md. Q3-T done.
- 2026-12-06: uv run pytest: 1021 passed, 2 skipped, (noise-independence module deselected while the GPU is busy).
