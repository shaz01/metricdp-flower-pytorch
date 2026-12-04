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
