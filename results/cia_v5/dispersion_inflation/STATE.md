# X1 dispersion inflation: state

Package X1 of `research/cia_roadmap_v5/ROADMAP.md` (version 2, Section 3; decisions 12-13, approved and GPU stage
pre-authorized by decision 2(a)), Agent L, CUDA laptop. Branch `feature/cia-v5-dispersion-inflation`. Started
2026-12-04. Stages: X1-0 (zero GPU), frozen-head stage (CPU), EuroSAT stage (GPU, cap 20 GPU-h, opens when X1-0
closes).

## Five bullets (written before the first code change)

- **Hypothesis.** Metric privacy divides its noise multiplier by the round's maximum pairwise distance `d_t` between
  submitted client models. One active participant (threat model T-C) that submits `theta_t + v_t` with a large `v_t`
  inflates `d_t` and shrinks everyone's noise by `d_honest / d_inflated`, while the server's clipping limits its update
  to `C` like anyone's. At a configured noise level, attacked metric privacy then behaves like metric privacy (or
  global DP) at a much lower noise level: higher accuracy and higher client-inference AUC for every target. Stated
  expectation: for `lambda` of 10 or more the configured protection is removed (AUC within 0.02 of vanilla), and at
  matched accuracy attacked metric privacy moves along the global DP curve (no change in the matched difference).
- **Design.**
  - X1-0: (1) a unit test on `MetricPrivacyServerSideFixedClipping`; (2) a prediction from committed every-round runs
    (P3 metric privacy 1x/2x, Q1 metric privacy 4x; Q1 global DP 1x-8x, M2's vanilla and 16x on the same design,
    `design_seed = 2`, `R = 32`), using each run's logged per-round distances and noise. No training.
  - Frozen-head stage: P5's design (48 clients, 32 candidates, `R = 32` complementary pairs, P5's seeds); metric
    privacy at mu 0.5-4 with and without the attacker (`lambda` in {10}, always on; and selective, alternate rounds);
    repair (a) distance on clipped updates; repair (b) the private-median variant (A-5); global DP alongside. The
    attacker is a fixed non-candidate participant (always active), so it is present in both worlds.
  - EuroSAT stage: P3's design, metric privacy 2x and 4x with the attacker (64 runs) and repair (a) at 4x with the
    attacker (32 runs), every round logged.
  - **No private randomness is shared between worlds**: every replicate has its own client, noise and attacker-direction
    streams; a candidate's IN and OUT trials come from different replicates.
- **Attackers and metrics.** T-C: the inflating participant also runs the standard calibrated attacker (shadow losses,
  leave-one-replicate-out), 11 checkpoints and every round where logged. Vanilla validation: the same attacker on the
  design's vanilla runs (M2's vanilla, AUC 0.723 on the CNN; P5's vanilla on the head) must reach 0.65. Metrics: AUC
  with the pair jackknife at 97.5%, TPR at 1% and 5% FPR, accuracy, effective noise, and matched-accuracy differences
  against global DP with `d'` ratios (reference AUC at least 0.55). T-C numbers stay in their own tables and never
  enter a passive gate (Section 2, item 7). Reproduce P3's metric privacy 1x AUC 0.706 first.
- **Rule (copied from ROADMAP Section 3, X1).** "Reported, not gated: AUC and accuracy at the configured level with
  and without the attacker; the effective noise; TPR at low FPR; the same at matched accuracy (where attacked metric
  privacy is expected to move along the global DP curve, since lower noise also buys accuracy). Outcome rule, fixed
  now: "configured protection removed" if, at a configured level, attacked metric privacy's AUC is within 0.02 of the
  vanilla AUC of the same design, by the pair jackknife at 97.5%." Read here as: the 97.5% interval of (attacked AUC
  minus vanilla AUC) lies within [-0.02, +0.02] or above -0.02 (attacked at least as leaky as vanilla). Untestable:
  a configured level whose attacked runs diverge is reported as such. Rare-class targets: not applicable (no LSMA).
- **Files.** New: `results/cia_v5/dispersion_inflation/` (this file, `predict.py`, `head.py`, `analysis.json`,
  `tables/`, `tests/`), `reports/cia_v5_x1_dispersion_inflation.md`. Changed, default off: `experiments/frozen_head/
  fedavg.py` (optional `adversary` and `distance_on_clipped` arguments); for the EuroSAT stage, an opt-in adversarial
  client option in the randomized-inclusion runner. Committed manifests rebuild unchanged.

## X1-0 outcome (2026-12-04, closed)

- Reproduced P3's metric privacy 1x AUC 0.706 and Z2's +0.025 [-0.000, 0.051].
- Item 1 (`tests/test_strategy_inflation.py`): one inflated model scales the Flower strategy's noise standard deviation
  by exactly `d_honest / d_inflated`, and with the noise off the aggregate moves only by that client's clipped update
  over the slot count (`lambda` 5 and 50).
- Item 2 (`predict.py`, `prediction.json`, `tables/x1_0_prediction.csv`): the mapping (mean metric privacy noise
  placed on the global DP curve of the same design) reproduces unattacked metric privacy, predicting AUC
  0.703 / 0.678 / 0.671 against observed 0.706 / 0.679 / 0.685, and accuracy 0.748 / 0.683 / 0.600 against
  0.752 / 0.678 / 0.606. Honest max/median distance ratio is 1.38-1.43, so `lambda = 10` cuts the noise to 0.14 of
  its configured value. Predicted attacked AUC (11 checkpoints) at `lambda = 10`: 0.723 / 0.722 / 0.720 at 1x / 2x
  / 4x, against vanilla 0.723. "Configured protection removed" is predicted at every level for `lambda >= 5`.
- Caveat for the outcome rule on this design: the EuroSAT attack curve is flat near vanilla (vanilla 0.723, global DP
  1x 0.720), and unattacked metric privacy 1x (0.706) is already within 0.02 of vanilla. The informative levels are
  2x and 4x, which is what the EuroSAT stage runs.
- First-order prediction: the feedback of lower noise on later distances is ignored. The EuroSAT stage measures it.
- Decision 2(a): X1-0 closed, so the EuroSAT stage (cap 20 GPU-h) is pre-authorized and opens now.

## Log

- 2026-12-04: worktree opened, STATE written.
- 2026-12-04: X1-0 test and prediction done; EuroSAT stage opened.
