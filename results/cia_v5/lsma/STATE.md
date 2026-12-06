# S0-S1 label-stratified mean aggregation (LSMA): state

Packages S0 (design) and S1 (frozen-head screen) of `research/cia_roadmap_v5/ROADMAP.md` (Section 3), Agent L, CUDA
laptop, CPU only. Branch `feature/cia-v5-lsma`. Started 2026-12-04. Design: `research/cia_roadmap_v5/lsma/DESIGN.md`;
S1 protocol: `results/cia_v5/lsma/PROTOCOL.md` (fixed before any S1 run).

## Five bullets (written before the first code change)

- **Hypothesis.** Averaging each class's contributions over the clients that hold that class, then combining classes
  with fixed public weights (LSMA), closes the presence channel that within-client balancing (PN, logit adjustment)
  leaves open: at matched accuracy on the frozen head, LSMA's client-inference AUC is at least 0.05 below global DP and
  metric privacy and at least 0.03 below PN and below the no-normalization control (arm 5). The toy (ROADMAP 4.3)
  predicts the gain, if any, at the high-accuracy, low-noise end.
- **Design.** P5's frozen-head regime exactly as Q4: EuroSAT ResNet-18 features, 48 clients (label-Dirichlet 0.3,
  evaluation layout 42), 20 public images, `T = 10`, 32 candidates, randomized inclusion with P5's design seed, `R = 32`
  replicates (16 complementary pairs). Arms: LSMA at P5's global-DP noise multipliers plus LSMA without server noise
  (counts still noised), global DP and metric privacy (re-run with extra logging, must reproduce P5's committed shadow
  losses within 1e-4), PN and logit adjustment (re-run likewise against Q4's committed runs), LDPM (re-run), arm-5
  control, InferGuard-style median filter (reported only). **No private randomness is shared between worlds:** every
  replicate draws its client, noise, count-release and mechanism seeds from `SeedSequence([P5 design seed, replicate,
  ...])`; IN and OUT trials of a candidate come from different replicates, and complementary pairs differ only in which
  candidates take part.
- **Attackers and metrics.** Vanilla validation: the calibrated loss attacker on plain FedAvg without noise must reach
  AUC >= 0.65 (P5: 0.921), else "attacker blind" and stop. Gate attackers (Section 2 item 2 of the roadmap, as built in
  A0): (2a) class-resolved loss attacker (per-class shadow losses at every checkpoint, collapsed per candidate with the
  candidate's class-share weights to one dimension); (2b) label-mix surrogate (public records with the target's shadow
  label mix); (2c) sample-size attacker (round-to-round variance of class-wise mean logits on the public probe set,
  collapsed with the same weights); (2d) the v4 calibrated attacker on all 11 checkpoints (A0 item 1 found that update
  alignment adds nothing on full models: +0.015 [-0.021, +0.050], so it is not added). The gate uses the strongest of
  (2a)-(2d) on LSMA at the matched target, with the same attacker on every comparison arm. Metrics: AUC (pair jackknife
  97.5%, gated; two-way bootstrap alongside), TPR at 1% and 5% FPR, `d'` ratio (reference AUC >= 0.55), lowest-client
  and per-class accuracy, LSMA's formal GDP `mu` next to global DP's (reported, not gated).
- **Gate rule (copied from ROADMAP Section 3, S1).** "Gate G-S1 (fixed in the protocol before any run), at one of P5's
  targets (0.843 or 0.714) or at a high-accuracy target set in the protocol before any run (the accuracy of global DP's
  lowest-noise level), under the strongest attacker of Section 2, item 2: LSMA at least 0.05 below global DP and below
  metric privacy, intervals below 0; at least 0.03 below PN and below the arm-5 control (otherwise the across-client
  step adds nothing, and the direction closes); vanilla attacker check passed; rare-class targets reported as their own
  row. Kill: LSMA within 0.03 of PN, or the gain only on targets with no rare class held: close LSMA with a report."
  Untestable targets: a target outside any compared arm's accuracy curve (or whose leave-one-pair-out interval cannot be
  formed) is "not testable" and cannot pass; G-S1 passes if it passes at any testable target; if no target is testable
  the gate is "not testable" (ESCALATION.md, stop). Rare-class targets (candidates holding, with at least `s` records, a
  class held by at most 3 clients) are reported as their own row and never folded silently into the mean; the
  "gain only on targets with no rare class held" kill clause is evaluated as written in PROTOCOL.md.
- **Files.** New: `research/cia_roadmap_v5/lsma/DESIGN.md`; `metricdp_pytorch/lsma.py` (aggregation and accountant,
  pure NumPy) and an `lsma` strategy in `metricdp_pytorch/strategy_factory.py` (default off); tests
  `tests/test_lsma.py`; `results/cia_v5/lsma/` (PROTOCOL.md, `screen.py`, `tests/`, `analysis.json`, runs under
  `results/runs/`, tuning under `results/tune/`); `reports/cia_v5_s1_lsma_head.md`. Changed: `STATUS.md` (Active work),
  `research/cia_roadmap_v5/ROADMAP.md` Section 10 only if the owner records a decision (Agent L does not write
  decisions).

## Log

- 2026-12-04: worktree opened, STATE written.

## Owner decisions recorded (ROADMAP Section 10)

- Decision 2(b), 2026-12-04: LSMA gates are read at `R = 64` with the `R = 32` reading reported alongside; a
  disagreement is reported, not escalated (PROTOCOL.md Section 1 amended before the analysis ran). S2 runs at `R = 64`,
  cap 65 GPU-h, pre-authorized if G-S1 passes.
- Decision 2(d): Q3-T authorized after S1 closes (cap 25 GPU-h).

## Log (continued)

- 2026-12-04: tuning 544/544 done, `lsmak` chosen (`tuning.json`); screen 2,496/2,496 runs done; paused by the owner,
  resumed after decision 2; analysis started.

## S1 outcome (2026-12-04)

**G-S1 passes at 0.843** at `R = 64` and at `R = 32`: LSMA minus global DP -0.101 [-0.136, -0.065], minus metric
privacy -0.107, minus PN -0.069, minus the control -0.088 (2d, the strongest on LSMA there). The vanilla check passed
(0.926). Reproduction exact (Q4's PN row, P5's 0.639). 0.714 fails, 0.900 is not testable. Rare-class clause
untestable (`ESCALATION.md`, informational). Post-gate diagnostics: the gain at 0.843 survives exact counts (-0.082
against global DP); a class-relative attacker finds no residual leakage. Report `reports/cia_v5_s1_lsma_head.md`.
S1 closed. Under decision 2(b), S2 (`feature/cia-v5-lsma-cnn`) and S4 (`feature/cia-v5-premise`) open.

