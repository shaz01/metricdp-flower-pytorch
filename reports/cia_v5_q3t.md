# CIA roadmap v5, Q3-T: schedule-blind inference on the composite at 100 rounds

Agent L, CUDA laptop, 2026-12-06. Optional package Q3-T of `research/cia_roadmap_v5/ROADMAP.md` (spec: v4 ROADMAP Q3),
authorized by decision 2(d) and narrowed to the composite only by decision 3(c). Protocol and log:
`results/cia_v5/q3t/STATE.md`. Numbers below are from `results/cia_v5/q3t/analysis.json`.

## Question and gate

v4's two-parameter Gaussian model (Z1) predicted that a schedule-blind attacker on the composite (client subsampling at
`q = 0.25` plus logit adjustment) gains with training length, to a blind AUC of about 0.571 and 0.547 at 100 rounds for
`r` = 0.000773 and 0.003092 (0.551 / 0.533 at 50). Gate G-Q3 (v4 ROADMAP Q3, as fixed in the STATE five bullets): the
best blind attacker on the composite at 100 rounds against the model's prediction, using the contrast measured in
the same runs; "confirmed" if the prediction lies inside the attacker's 97.5% level interval at both levels,
otherwise "model rejected".

## Design

P3's design (`design_seed = 2`, 32 of 48 slots, `R = 32` in complementary pairs), the composite (`--privacy
subsampled-global-dp --sampling-rate 0.25 --logit-adjustment-tau 1.0`) at the two noise levels, 100 rounds, every
round logged, 32 replicates per level: 64 runs. No private randomness is shared between worlds (own client, noise and
sampling seeds per replicate; IN and OUT trials of a candidate come from different replicates; the schedule is
private to the replicate).

Reproduced first: v4's C1 gate, -0.095 [-0.137, -0.053].

## Result

| Level (`r`) | Accuracy at 100 rounds | Best blind attacker (top-k drops, alone) AUC | Model's blind AUC (measured contrast) | v4's prediction | Inside interval |
|---|---|---|---|---|---|
| 0.000773 | 0.841 | 0.537 [0.492, 0.581] | 0.562 (contrast 0.409) | 0.571 | yes |
| 0.003092 | 0.798 | 0.534 [0.501, 0.567] | 0.549 (contrast 0.361) | 0.547 | yes |

**G-Q3: confirmed.** Both the model's value and v4's out-of-sample prediction lie inside the best blind attacker's
interval at both levels. The measured point estimates sit slightly below the model (0.537 against 0.562, 0.534
against 0.549); at the lower noise the interval reaches down to 0.492, so the blind attacker is not distinguishable
from chance there. The model predicts only a small increase from 50 rounds (0.551 and 0.533) to 100; this package did not
re-measure the 50-round blind attacker, so the gain itself is not tested here, only the 100-round level.

Other attackers on the same runs (AUC with 97.5% intervals):

| Attacker | `r` = 0.000773 | `r` = 0.003092 |
|---|---|---|
| Known schedule (T-B), every round | 0.885 [0.865, 0.904] | 0.852 [0.828, 0.877] |
| Standard, every 5th round | 0.632 [0.575, 0.689] | 0.571 [0.531, 0.611] |
| Standard, all 101 checkpoints | 0.613 [0.560, 0.667] | 0.558 [0.511, 0.604] |

TPR at 1% / 5% FPR for the known-schedule attacker: 0.270 / 0.557 and 0.160 / 0.408.

## Reading

- The composite's protection depends on the schedule staying secret (threat model T-A): a blind attacker stays near
  0.54, while one who knows the schedule reaches 0.85-0.89 (T-B), as in v3/v4.
- Doubling the length to 100 rounds does not break the blind result: the model that predicted it holds, so v4's
  statement for the secret-schedule composite extends to 100 rounds on this design.
- Accuracy at 100 rounds is 0.841 and 0.798, the figures for the 100-round accuracy question (v3's P4).
- Not done (decision 3(c)): the matched comparison against metric privacy at 100 rounds.

GPU: about 11.5 GPU-h (2026-12-06 03:16 to 14:44, two runs in parallel), within the 25 GPU-h cap.
