# A0 attacker suite: state

Package A0 of `research/cia_roadmap_v5/ROADMAP.md` (Section 3), Agent L, CUDA laptop, CPU only. Branch
`feature/cia-v5-attackers`. Started 2026-12-04.

## Five bullets (written before the first code change)

- **Hypothesis.** The v4 attacker suite is not the strongest available on committed runs: (1) adding the
  update-alignment score to the shadow-loss attacker raises AUC on full models (alignment alone 0.703, loss alone 0.702,
  Q5 vanilla); (2) a class-resolved loss attacker raises global DP's and metric privacy's AUC by similar amounts, so
  A-3 stands; (3) a sample-size (variance) attacker detects a planted variance effect, as LSMA's residual channel
  predicts. (4) S1's and S2's designs at `R = 32` can read a planted 0.05 AUC difference.
- **Design.** No new training. Item 1 re-scores Q5's 16 vanilla replicates (`q5b-vanilla`, design seed 2, R = 32
  prefix 0-15). Item 2 needs per-class shadow losses, which no committed CNN run stores (only the pooled
  `shadow_loss`, and no checkpoints were kept), so it is run on the frozen head (P5's design: 48 clients, 32
  candidates, R = 32, design seed of P5, 10 rounds) by re-running P5's global DP and metric privacy arms with per-class
  shadow losses logged; the runs must reproduce P5's committed shadow losses within 1e-4 (deviation 1, below). Items 3-4
  are simulations on synthetic data. Worlds: every replicate draws its own client, noise and sampling seeds
  (`replicate_seeds`, SeedSequence over design seed and replicate), so **no private randomness is shared between the
  IN and OUT worlds**; complementary replicate pairs differ only in which candidates take part.
- **Attackers and metrics.** Vanilla validation: the calibrated loss attacker on vanilla must reach AUC >= 0.65
  (Q5 vanilla 0.702; P5 head vanilla 0.921). Attackers: (d) the v4 calibrated attacker on every checkpoint; the
  update-alignment score and the alignment-plus-loss combination (item 1); (a) the class-resolved loss attacker;
  (b) the label-mix surrogate (committed for the head); (c) the sample-size attacker. Metrics: AUC with the pair
  jackknife at 97.5% (R = 32; at R = 16 reported without a gate), TPR at 1% and 5% FPR (reported, not interpreted at
  1%), `d'` ratio `d'(mech) / d'(ref)` where the reference AUC is at least 0.55; paired differences by
  `reanalyze.paired_auc_difference` / A1's matched statistic.
- **Gate rule (copied from ROADMAP Section 3, A0, and Section 2).** "Reproduce Q1's +0.008 at 0.740 first, then report
  the new attacker's AUC on global DP and metric privacy at matched accuracy. If it raises both curves equally, the
  A-3 conclusion stands and the attacker joins the suite." Power: "simulate a planted 0.05 effect on S1's and S2's
  designs at `R = 32`. If the gate is not readable, raise `R` before any run." Vanilla: "Every defense screen includes
  the same attacker on vanilla (no DP, plain FedAvg), which must reach AUC at least 0.65. Otherwise the screen reports
  'attacker blind' and stops." Untestable targets (outside a curve's accuracy range) are reported "not testable", never
  extrapolated. Rare-class targets (candidates holding a class with at most 3 holders) are reported as their own row.
- **Files.** New: `results/cia_v5/attackers/` (this file, `analyze.py`, `head_runs.py`, `power.py`, `tests/`,
  `analysis.json`, run records under `results/runs/`), `reports/cia_v5_a0_attackers.md`. Changed:
  `experiments/cia/audit_attacks.py` (new functions only: `combined_scores`, `class_resolved_summary`,
  `sample_size_feature`; existing functions unchanged).

## Deviations

1. **Item 2 on the frozen head, not on P3/Q1 CNN runs.** The committed CNN runs log only the pooled shadow loss per
   candidate and round; per-class losses need the models, which were not kept. Re-running Q1/P3 would be GPU work that
   A0 does not have. The head is where S1 uses the attacker, so the check is run there; the CNN version is computed in
   S2, whose runs log per-class losses. Recorded for the owner in `ESCALATION.md` (information only, not blocking).

2. **Power check by committed interval widths, not synthetic trajectories.** The first `power.py` (Gaussian
   trajectories) planted -0.05 but realized -0.024 on average (biased calibration); it was stopped after one design and
   replaced by the empirical-width method (report Section 5). Its one usable number (mean half-width 0.042 at 0.843)
   agrees with the committed widths.
3. **No feature-fingerprint check on the head re-runs.** The laptop's feature cache has other fingerprints than P5's
   compute server (as in Q4); the pooled-shadow-loss check against P5 (max difference 4.8e-5) replaces it.

## Outcome (2026-12-04)

- Reproduced Q1 +0.008 [-0.010, +0.027] at 0.740 and P5's 0.639 before any new number.
- Item 1: alignment plus loss +0.015 [-0.021, +0.050] over loss alone (R = 16): not added.
- Item 2 (head): class-resolved attacker equals the standard one on both mechanisms; A-3 stands (equivalent at both
  targets); it joins the suite.
- Item 3: sample-size attacker unit-tested; near chance on the head's DP runs, 0.598 on vanilla.
- Item 4: R = 32 not readable (power 0.72 head, 0.44 CNN); R = 64 readable (0.98, 0.83). S1 runs at R = 64; S2 at
  R = 64 exceeds its cap (ESCALATION.md).
- Report: `reports/cia_v5_a0_attackers.md`. Package complete; the owner closes it.

## Log

- 2026-12-04: worktree opened, STATE written.
- 2026-12-04: 288 head re-runs (about 10 CPU-minutes, 16 workers), analysis, power check, report.
- 2026-12-04 (item 5): 288 re-runs with heads kept (equal to A0's losses, max difference 0.0); WLIA validated (0.747)
  and beats D-1 on vanilla (+0.052 [+0.016, +0.088]) but not under noise; virtual-client validated (0.709), never
  beats D-1. Neither joins (`item5.json`, report section).

## Item 5 (roadmap version 2, decision 12; written before its first code change, 2026-12-04)

- **Hypothesis.** Two label-channel attackers from the literature, adapted to the client-inference statistic, may
  extract more of the label-mix signal than the D-1 surrogate attacker (label-matched public records, `2b`):
  (i) a virtual-client label-distribution attacker (after Ma 2025): each round, single-class virtual clients trained
  on public records from the previous head give per-class update directions; the released update is regressed on them
  (non-negative least squares) to estimate the round's aggregate label distribution; the feature is its projection on
  the target's centered label share. (ii) A classifier-weight-norm attacker (after WLIA): the per-class change of the
  classifier rows' norms (and of the biases) each round, projected on the target's centered label share. Both papers
  were not read in full; the adaptations are ours and are labelled as such.
- **Design.** P5's frozen-head design (48 clients, 32 candidates, `R = 32` complementary pairs, P5's seeds): global DP
  and metric privacy at mu 0.5, 1, 2, 4 and vanilla, re-run on CPU with the heads recorded (the committed A0 re-runs
  did not keep heads). Reproduction: pooled shadow losses equal the committed A0 re-runs to 1e-4, and P5's 0.639
  first. **No private randomness is shared between worlds** (P5's per-replicate seeds; candidates' IN and OUT trials
  from different replicates); the virtual clients use public records only.
- **Attackers and metrics.** Validation on vanilla (each new attacker must reach 0.65 to count as validated). Each
  feature set calibrated over the 10 rounds with `calibrated_scores`. AUC with the pair jackknife at 97.5%, TPR at 1%
  and 5% FPR, and the paired difference (new attacker minus the D-1 surrogate) per configuration by
  `pair_jackknife_difference`.
- **Rule (ROADMAP A0 item 5, verbatim).** "They join the suite if they beat the D-1 surrogate attacker on committed
  runs." Read as: a validated attacker joins if its AUC exceeds the surrogate's with the 97.5% interval above 0 on
  vanilla and on at least one noisy configuration of each mechanism. Not testable: an attacker that is not validated
  on vanilla is reported as blind and does not join. Rare-class targets: none in this panel (S1).
- **Files.** `results/cia_v5/attackers/item5.py`, `results/cia_v5/attackers/item5.json`,
  `results/cia_v5/attackers/results/item5_runs/`, `experiments/cia/audit_attacks.py` (the two feature functions,
  opt-in), tests, and a section in `reports/cia_v5_a0_attackers.md`.
- 2026-12-04: full test suite on this branch: 1,033 passed, 3 skipped (after item 5).
