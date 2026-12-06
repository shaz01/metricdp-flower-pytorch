# V2 secret submodel assignment (frozen-head screen): state

Package V2 of `research/cia_roadmap_v5/ROADMAP.md` (version 2, Section 3; decision 14), head screen opened after S1
closed (2026-12-04). CPU only; the GPU stage needs a new decision. Agent L, CUDA laptop. Branch
`feature/cia-v5-secret-submodels`.

## Five bullets (written before the first code change)

- **Hypothesis.** The head's parameters are split into `d` blocks by a public random partition. Each round, every
  client updates only one block, assigned uniformly at random and kept secret (Dong 2025). A participant who does not
  know the assignment (T-A) sees each client's influence spread over blocks it cannot attribute. At matched accuracy
  this may leak less than global DP, like subsampling under a secret schedule, unless the attacker can decode which
  block the target moved.
- **Design.** S1's frozen-head regime with P5's design: 48 clients, 32 candidates, `R = 32` complementary pairs, P5's
  seeds and B4's hyperparameters. `d` in {2, 4}. Global DP noise at three levels (P5's `z` for mu 1, 2, 4), plus a
  no-noise point so the curve reaches the high-accuracy target (deviation, reported). The server step is FedAvg/global
  DP: clip the block-masked update to `C`, release `theta + eta_s (sum / N + N(0, (z C / N)^2))`. Server step
  multiplier in {1, `d`} chosen on the tuning layout (2 seeds, accuracy only) before any screen run. Global DP and
  metric privacy reuse P5's committed runs. **No private randomness is shared between worlds**: every replicate has
  its own client, noise and assignment streams (`SeedSequence([client_seed, 8])`), and a candidate's IN and OUT trials
  come from different replicates.
- **Attackers and metrics.** Vanilla validation: P5's vanilla with the standard attacker (0.921 >= 0.65). Attackers:
  (i) the standard calibrated attacker (shadow losses at every checkpoint); (ii) T-A decoding: per round, the
  shadow-loss drop from applying each block of the released change separately; the block with the largest drop is
  the decoded assignment, and its drop is the round's feature (calibrated over the `T` rounds); (iii) T-B: the same
  per-round feature at the true assigned block. AUC with the pair jackknife at 97.5%, TPR at 1% and 5% FPR, `d'`
  ratio (reference >= 0.55), lowest-client accuracy, and the amplified accountant reported (not gated).
- **Gate rule (ROADMAP V2, verbatim).** "Gate G-V2 as G-S1 against global DP and metric privacy under T-A with the
  decoding attacker; T-B reported." Read here as: at 0.843 or 0.714 (P5's targets), V2's AUC under the stronger of
  the standard and decoding attackers is at least 0.05 below global DP and below metric privacy (each under the
  standard attacker), with the 97.5% interval below 0, and the vanilla check passes. PN and control conditions do not
  apply (no such arms for V2). A target outside a curve is "not testable"; G-V2 is not testable if no target is.
  Rare-class targets: none in this panel (S1), reported as such.
- **Files.** New: `results/cia_v5/secret_submodels/` (this file, `screen.py`, `tuning.json`, `analysis.json`,
  `tests/`), `reports/cia_v5_v2_secret_submodels.md`. No library change.

## Log

- 2026-12-04: worktree opened, STATE written; tuning recorded; 256 screen runs; **G-V2 fails** (best -0.033 [-0.054,
  -0.013], d = 4 at 0.714; T-B leaks more than global DP). Closed: `ESCALATION.md`, `reports/cia_v5_v2_secret_submodels.md`.
- 2026-12-04: full test suite on this branch: 1,026 passed, 5 skipped.
- 2026-12-04 evening: close acknowledged by the owner (ROADMAP Section 10 decision 3(d)).
