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

## EuroSAT stage protocol (fixed 2026-12-04, before any run)

- Runs (P3/Q1 design: `--replicates 32 --design-seed 2 --checkpoint-every 1`, every round logged, same seeds as the
  committed unattacked runs, so attacked and unattacked runs are paired):
  - `x1-mp-r2x-inf10`: `--privacy metric-privacy --noise-ratio 0.003092 --inflation-lambda 10` (32 runs);
  - `x1-mp-r4x-inf10`: `--privacy metric-privacy --noise-ratio 0.006184 --inflation-lambda 10` (32 runs);
  - `x1-mpclip-r4x-inf10`: as `x1-mp-r4x-inf10` plus `--distance-on-clipped` (repair (a), 32 runs).
  Output `results/cia_v5/dispersion_inflation/results/`.
- Attacker (T-C): the lowest-numbered non-candidate slot (slot 0, active in every replicate) returns `theta + u + v`.
  `v` has a random Gaussian direction per floating-point array and size `lambda sqrt(2) s` in the strategy's mean
  layer-wise metric, where `s` is its own update size. **Deviation from the ROADMAP's wording** ("a multiple of the
  median honest pairwise distance"): a participant cannot see the others' models, so `sqrt(2) s` is its estimate of
  that distance. The smoke run (2 rounds, replicate 0, 4x) gave a max distance of 5.5-5.8 against a median of
  0.50-0.55. `lambda = 10` because X1-0 predicts removal for `lambda >= 5`. Its direction stream is
  `default_rng([client_seed, slot, round, 7])`, private per replicate.
- Unattacked references: committed P3 `p3-mp-r2x` and Q1 `q1-mp-r4x` (same seeds); vanilla M2 `vanilla` (11
  checkpoints, same design); global DP Q1 1x-8x and M2 16x for matched accuracy.
- Outcome rule as above, at 2x and 4x, standard 11-checkpoint attacker (the vanilla runs have 11), with the 51-round
  attacker reported for the attacked runs.
- Cost projection from v4 Q1's occupancy (34.3 GPU-h for 160 every-round runs, 0.21 GPU-h per run): 96 runs, about
  20.6 GPU-h. This is above the 10-15 estimate but within 1.25x the cap of 20, so the stage proceeds. It is
  monitored, and repair (a) is dropped if the first 64 runs exceed 14 GPU-h.

## Log

- 2026-12-04: worktree opened, STATE written.
- 2026-12-04: X1-0 test and prediction done; EuroSAT stage opened.
- 2026-12-04: frozen-head stage done (896 runs, `head.py`, `head_analysis.json`; P5's 0.639 reproduced first).
  Outcome rule: "configured protection removed" at no level (vanilla 0.921; strongest attacked arm, `mpinf` mu 4,
  0.865). The attack still works on the configured level: inflating every round cuts metric privacy's noise about
  4-5x and lifts AUC from 0.631 to 0.810 at mu 2 (accuracy 0.830 to 0.916). At matched accuracy, inflating every
  round moves metric privacy along global DP's curve (+0.024 [-0.001, +0.050] at 0.843; not testable at 0.714).
  Alternate-round inflation leaks more than global DP at matched accuracy: +0.099 [+0.051, +0.148] at 0.843 and
  +0.083 [+0.038, +0.128] at 0.714 (the low-noise rounds leak, the others buy no accuracy). Repair (a) cuts the
  attack's effect (mu 2: AUC 0.592 attacked against 0.565 unattacked) and repair (b) removes it (0.560 against 0.558);
  both cost accuracy unattacked at a given `z` (mu 2: 0.688 and 0.736 against 0.830) but sit on global DP's curve at
  matched accuracy. Global DP is unaffected by the attacker (+0.006 [+0.003, +0.010], the attacker's own update).
- 2026-12-04: EuroSAT stage at 12/96 runs after about 2.9 h (about 0.24 GPU-h per run; projection about 23 GPU-h,
  within 1.25x the cap). Drop rule for repair (a) checked at 64 runs.
- 2026-12-04: full test suite on this branch: 1,023 passed, 3 skipped; the 5 tests of `results/cia_v2/measurement/tests/test_noise_independence.py` errored after their shared Flower simulation hung for an hour beside the two X1 GPU workers and was stopped by hand; rerun alone they pass (5 passed in 96 s).
- 2026-12-05 04:17: drop rule checked at 64 runs: 828 min elapsed (limit 840), so repair (a) at 4x is kept; the last 32 runs end about 11:45.
- 2026-12-05 11:30: EuroSAT stage complete (96 runs) and analysed (eurosat_analysis.json); outcome rule not met at 2x or 4x (-0.005 [-0.026, +0.016], -0.005 [-0.031, +0.022]); repair (a) -0.052 [-0.086, -0.018]; matched comparison not testable. Report updated. X1 done.
