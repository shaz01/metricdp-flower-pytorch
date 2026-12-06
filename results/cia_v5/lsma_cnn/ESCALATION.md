# S2 escalation (Agent L, 2026-12-04): projection above 1.25x the cap

G-S1 passed (`reports/cia_v5_s1_lsma_head.md`), so S2 opened under decision 2(b) (`R = 64`, cap 65 GPU-h). Counted
properly, S2 at `R = 64` needs at least about **97 GPU-h**, above the 81 GPU-h stop line, so no GPU run has started.
The committed global DP and metric privacy references stop at replicate 31, so `R = 64` also needs 192 reference
runs, which the earlier 44-60 GPU-h estimate missed. Measured cost is 0.21 GPU-h per every-round run (v4 Q1). Details
are in `STATE.md`.

Options for the owner:
1. **`R = 64`, LSMA against global DP and metric privacy only** (LSMA 256, references 192, pilot): about 97 GPU-h.
   LA and the control would be dropped from the gate or run at `R = 32` as reported rows.
2. **`R = 64` as written, with LA** (about 137 GPU-h), and with the arm-5 control too (about 191 GPU-h).
3. **`R = 32` on P3's design** with the committed references (LSMA 128, LA 96, pilot): about 50 GPU-h, within the cap.
   Power for a true 0.05 difference is about 0.44 (A0 item 4), but S1's effect on the head was -0.101; at -0.10 the
   `R = 32` gate is likely readable.
4. **Fewer LSMA levels at `R = 64`** (3 instead of 4): saves about 13 GPU-h on options 1 and 2.

Agent L's recommendation: option 3 (within the cap, pre-registered as `R = 32`, with the R = 64 extension decided
from its result), or option 1 if the owner wants `R = 64`. Meanwhile Agent L implements the CNN LSMA client
(zero GPU) and measures one LSMA run's cost on the GPU (about 0.2 GPU-h), so the decision rests on a measured number.

**Resolved 2026-12-04 evening by decision 3(a):** `R = 32` with the committed references, cap 65; fixed extension rule
to `R = 64` (`STATE.md`).

# S2 escalation 2 (Agent L, 2026-12-05 evening): LSMA does not train the EuroSAT CNN; G-S2 not testable

**What happened.** The pilot started at 17:44 (after X1 and X2). Both LSMA variants stay at chance accuracy:

| Variant (r = 0.003092) | Runs complete | Accuracy at round 0 / 10 / 25 / 50 |
|---|---|---|
| Class-sliced (5 local epochs per held class) | 2 of 4 | 0.120 / 0.116 / 0.116 / 0.116 (both) |
| One-step (`--local-steps 1` per held class) | 4 of 4 | 0.120 / 0.111-0.116 / 0.111-0.116 / 0.111-0.116 |

The model predicts one class for every input from round 1 on. Global DP at r = 0.003092 on the same design (Q1, replicate 0) learns
(0.12, 0.10, 0.19, 0.10, 0.31 at rounds 0-3 and 5, 0.50 at 10, 0.75 at 50); vanilla reaches 0.803. A noise-free
2-round smoke run behaves the same (0.120, 0.116, 0.116), so server noise is not the cause.

**Why (CPU check of one round, same initial model, 3-4 clients, no noise).**
- One-step: Adam's first step moves every weight by about the learning rate, so each class contribution has norm 0.54
  whatever its gradient. The combined LSMA update is half FedAvg's size with cosine 0.21 to it: the model hardly moves.
- Class-sliced: each class-only model quickly learns "predict class c" and its gradient vanishes; the per-class
  updates (norm about 1.6-3.2) partly cancel when averaged over classes. The combined update has norm 0.51 against
  FedAvg's 2.08, cosine 0.34.
- On the frozen head (S1) the same aggregation works because the features are fixed and each class mainly moves its
  own classifier row. A CNN trained from scratch needs contrastive signal inside each local update, which
  single-class training does not provide.

This is a property of LSMA's class-sliced release, not an implementation bug: the code path is the one S1 validated,
the contribution counts (173 per round) and holder counts match, and the CPU check reproduces the stall.

**Gate status.** An LSMA curve at chance accuracy reaches none of 0.740, 0.660 or 0.786, so G-S2 is **not testable**
(stop condition). The screen (LSMA 128, LA 96) was not started. The pilot is being completed as pre-registered (8
noise-free runs and one unfinished noisy run, about 2.5 h) so `pilot.json` records the selection rule's inputs; this
file is updated with those numbers. GPU used by S2 so far: about 3 GPU-h.

Also found: the runner rejected `--noise-ratio 0` for LSMA (it treated it like the DP modes), so the noise-free pilot
runs failed at launch. Fixed: LSMA accepts r >= 0.

**Options for the owner.**
1. **Close S2 as a negative result** (recommended): LSMA, as specified, cannot train a CNN from scratch; its S1 gain
   holds only where features are fixed. This is a finding for the paper's defenses section.
2. **Warm-start S2** from a model pretrained with FedAvg or on public data, then run LSMA on all layers. This changes
   the setting (and the references would need the same warm start).
3. **LSMA on the last layer only** over a shared FedAvg-trained body: close to S1 on a learned feature extractor;
   needs new references.
4. **More local steps per class** (e.g. 10-50): untested; the class-sliced result suggests saturation, so a gain is
   unlikely.

Per decision 3(b), S4 part (ii) runs only if G-S2 passes, so it does not run. The GPU moves on to S4 part (i) and then
Q3-T.

**Resolved 2026-12-05 evening by decision 4:** (a) S2 closes as a negative result (G-S2 not testable; LSMA's claim is
limited to fixed features, S1); S3 and S4 part (ii) do not run. (b) A warm-start pilot (cap 4 GPU-h, accuracy only)
is pre-authorized: `results/cia_v5/lsma_cnn/warm_start/STATE.md`. (c) It runs after S4 part (i) and Q3-T.

**Pilot completed 2026-12-05 20:18** (16 of 16 runs): mean final accuracy 0.151 / 0.114 (class-sliced, free /
r = 0.003092) and 0.139 / 0.113 (one-step); no run above 0.281 at any round. `pilot.json` chose class-sliced.
Closing report: `reports/cia_v5_s2_lsma_cnn.md`.

**Warm-start pilot done 2026-12-06 16:30** (decision 4(b); 8 runs, about 1.75 GPU-h): final accuracy 0.136 (r = 0) and
0.144 (r = 0.003092), against 0.589 and 0.535 at the switch; below the 0.70 reading and no learning after the switch.
Report section in `reports/cia_v5_s2_lsma_cnn.md`. No follow-up screen was run (a new owner decision).
