# V0 escalation (Agent L, 2026-12-04)

**Gate G-V0: fail under the primary setting; outcome ambiguous because it hinges on one uncalibrated parameter.**

- Primary (`a = 0.2`, `h = 1`): only the exponential graph can match central DP's accuracy, and it raises the median
  far target's AUC from 0.721 to 1.000. Rings and the random 4-regular graph are not testable (they cannot reach the
  accuracy at any noise level).
- Homogeneous data (`h = 0`): the ring (0.507) and the ring lattice (0.621) pass the 0.05 reduction. Neighbours are
  exposed (AUC about 1.0) in every case.
- Protocol issue: `h` (the spread of client optima relative to the target's signal) was added after a first run that
  had no heterogeneity term (that run equals the `h = 0` rows). I judged that heterogeneity belongs in the accuracy
  match (`STATE.md` names it); the owner may disagree.
- **Owner decision needed:** close V0 as a paper discussion point (my recommendation: our regime is strongly
  heterogeneous, and neighbours are always exposed), or calibrate `h` from the EuroSAT layout (a CPU-only follow-up).
- Report: `reports/cia_v5_v0_gossip.md`. No training or GPU was used.

**Answered 2026-12-04 (decision 2(c)):** V0 closed as a paper discussion point; no `h` calibration.
