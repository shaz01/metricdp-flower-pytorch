# V1 release policy: state

Package V1 of `research/cia_roadmap_v5/ROADMAP.md` (version 2, Section 3; approved by decision 2(a)), Agent L, CUDA
laptop, zero GPU. Branch `feature/cia-v5-release-policy`. Started 2026-12-04.

## Five bullets (written before the first code change)

- **Hypothesis.** The every-round view adds about 0.03-0.04 AUC against metric privacy (v4 Z2). If participants saw
  only the final model (as with training inside a trusted execution environment), client inference would fall, and
  V1 measures by how much at matched accuracy. Stated expectation: the final-only view cuts AUC for every mechanism,
  but probably by less than 0.05 at matched accuracy, because the CIA signal is a level offset built up early that
  persists to the final model (v4 Z3).
- **Design.** Rescore committed every-round runs only (no training): Q1's global DP 1x, 2x, 4x (and 8x, committed) and
  metric privacy 4x; P3's metric privacy 1x and 2x and the composite (subsampling at `q = 0.25` with logit
  adjustment) at its two levels. EuroSAT, `design_seed = 2`, `R = 32` in complementary pairs, 51 checkpoints logged.
  Views: (a) final checkpoint only (round 50); (b) every 10th round (rounds 0, 10, ..., 50); (c) the standard 11
  (every 5th, reported for reference); (d) all 51. **No private randomness is shared between worlds**: each replicate
  has its own client, noise and sampling seeds, and a candidate's IN and OUT trials come from different replicates (the
  committed designs; nothing is re-run).
- **Attackers and metrics.** The calibrated attacker (`calibrated_scores`, leave-one-replicate-out) on the shadow-loss
  vector of each view; the composite under T-A (schedule secret) with the same attacker, and under T-B (P3's
  every-round known-schedule attacker) for view (d) only, since its statistic uses one-round drops. Vanilla
  validation: no vanilla run exists in these designs; the attacker is validated on these runs by reproducing P3's
  metric privacy 1x AUC 0.706 and Z2's +0.025 [-0.000, 0.051] (Q1's `reproduce()`), and Q1's +0.008 at 0.740.
  Metrics: per configuration and view, AUC with the pair jackknife at 97.5%, TPR at 1% and 5% FPR; matched-accuracy
  differences (A1's statistic, pair jackknife at 97.5%, `d'` ratio where the reference AUC is at least 0.55) for:
  each mechanism's view minus its own all-51 view; metric privacy minus global DP in each view; composite minus
  metric privacy in each view. Targets 0.740 and 0.660.
- **Gate rule (copied from ROADMAP Section 3, V1).** "No gate. If the final-only view cuts AUC by at least 0.05 at
  matched accuracy for every mechanism, a hidden-model track (TEE emulation) may be proposed through `proposals/`. V1
  itself makes no deployment claim: in ordinary FL, clients need each round's model to train." Untestable targets (a
  target outside a curve's range) are reported as "not testable" and do not count for "every mechanism". Rare-class
  targets: not applicable (no LSMA; the CNN designs are not class-stratified), stated in the report.
- **Files.** New: `results/cia_v5/release_policy/` (this file, `analyze.py`, `analysis.json`, `tables/*.csv`,
  `tests/`), `reports/cia_v5_v1_release_policy.md`. Nothing else changes.

## Outcome (2026-12-04)

Reproduced 0.706, +0.025 [-0.000, 0.051] and +0.008 [-0.010, +0.027]. The final-only view cuts matched AUC by
0.085-0.105 for global DP and metric privacy, and by 0.022 for the composite (T-A, 0.740). The "every mechanism" rule
fails, so no hidden-model proposal. A-3 holds in every view. Report `reports/cia_v5_v1_release_policy.md`. Package
complete; waits for the owner.

## Log

- 2026-12-04: worktree opened (sparse: Q1, P3, M2 run folders), STATE written.
- 2026-12-04: analysis run; report written.
- 2026-12-04: full test suite on this branch: 1,027 passed, 3 skipped.
