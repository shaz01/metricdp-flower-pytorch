# A0 escalation (information for the owner; A0 itself is complete)

Written 2026-12-04 by Agent L. Nothing here blocks A0 or S1; two items affect later packages.

1. **Item 2 ran on the frozen head, not the CNN** (STATE.md deviation 1). The committed P3/Q1 CNN runs log only the
   pooled shadow loss and kept no models, so the class-resolved attacker cannot be computed on them without GPU
   re-runs, which A0 does not have. On the head it equals the standard attacker for both global DP and metric privacy,
   so A-3 stands there. The CNN version would come with S2's runs (per-class losses logged), if S2 opens.
2. **S2 needs `R = 64` to read its gate, which breaks its cap.** The power check (`power.json`,
   `reports/cia_v5_a0_attackers.md` Section 5) gives power 0.44 at `R = 32` and 0.83 at `R = 64` for a true 0.05
   difference on S2's design. ROADMAP A0 says to raise `R` before any run; at `R = 64` the S2 screen projects to about
   44-60 GPU-h against a 40 GPU-h cap (more than 1.25x). Under decision 1's escalation rule Agent L will not open S2
   at `R = 64` on the pre-authorization alone: if G-S1 passes, S2 waits for the owner to choose between (a) a larger
   cap at `R = 64`, (b) `R = 32` with a gate that cannot reliably read 0.05, or (c) fewer levels at `R = 64`.
   S1 runs at `R = 64` (CPU, cheap); decision 5's "beats" mentions `R = 32`, so S1 also reports the gate on P5's first
   32 replicates and escalates rather than act if the two readings differ.
