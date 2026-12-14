# E2 (v7): repair (b), the private median, at matched accuracy

Pre-registration, written and committed 2026-12-14 before any E2 run. Plan: `research/cia_paper_combined/STRENGTHENING.md`
(tier 2, E2; cap 15 GPU-hours; reduced design "frozen head only"). Branch `feature/cia-v7-e2-repair-b`.

## Question

At equal accuracy, does repair (b) (a differentially private median of the client distances in place of the maximum)
leak like global DP, unattacked and under dispersion inflation (lambda = 10, every round)? The committed head
analysis (`results/cia_v5/dispersion_inflation/head_analysis.json`, `matched_vs_gdp`) already gives
`pmed - gdp` +0.003 [-0.044, +0.050] at 0.843 and -0.023 [-0.072, +0.026] at 0.714, with `pmedinf` similar. Those
intervals are wider than the 0.03 margin, and the private median's accuracy curve has wide gaps at both targets:
mu 1 gives 0.462 and mu 2 0.736 around 0.714; mu 4 gives 0.838, below 0.843, so the upper target is reached only by
interpolating towards the no-DP point. E2 fills these gaps.

## Design choice: frozen head only (the stated reduced design)

Cost projection from committed cost, before any E2 run: the EuroSAT CNN costs about 0.24 GPU-h per run on the CUDA
laptop (`results/cia_v5/dispersion_inflation/STATE.md`, entry 2026-12-04). Private-median runs on the CNN exist only
attacked, at 2x and 4x, with accuracy 0.612 and 0.462 (`reports/cia_v6_a1_attack.md`), below both EuroSAT targets
(0.740, 0.660). Bracketing even one target needs at least two new noise levels for each of two arms (unattacked,
attacked) at R = 32: 128 runs, about 31 GPU-h, above the 15 GPU-h cap. So E2 runs the reduced design, the 48-client
frozen head, on CPU. It does not use the GPU, which E1 holds.

## Setting (unchanged from the committed head stage)

`results/cia_v5/dispersion_inflation/head.py`: 48 clients, 32 replicates (complementary pairs), the same tuning,
panel, attacker client, `LAMBDA = 10`, the same per-level public median parameters (`median_parameters(level)`),
the standard calibrated attacker and `formal_cia.matched` with `TARGETS = (0.843, 0.714)`. Arms: `pmed` (repair (b),
unattacked) and `pmedinf` (repair (b), attacked every round). The committed runs of every arm and level are reused;
new runs go to `results/cia_v7/e2_repair_b/results/head_runs` with the same naming and seeds as `head.py`.

New levels for `pmed` and `pmedinf` (mu as in `head.py`): **1.5, 6 and 8**; 32 replicates each, 192 runs.
Hyperparameters: if `formal_cia.selection(48, "mp", level)` has no entry for a new level, the selection of the
nearest committed level in log mu is used (1.5 -> 2, 6 -> 4, 8 -> 4), and this is recorded in the Log. The public
median parameters are computed by `median_parameters(level)` as in `head.py`.

## Statistic and decision rule (the paper's)

Matched-accuracy difference by `formal_cia.matched` (interpolation in accuracy on each arm's level curve, as for every
head cell in the paper), 97.5% pair jackknife. Margin 0.03.
- **equivalent**: the interval lies inside [-0.03, +0.03];
- otherwise **leaks more** if the interval lies above 0, **leaks less** if it lies below 0;
- otherwise **inconclusive**.
Untestable targets (not bracketed) are reported as not testable.

Primary (four cells): `pmed - gdp` and `pmedinf - gdp` at 0.843 and at 0.714.
Secondary (reported, no verdict claimed beyond the same rule): `pmedinf - pmed` and `pmed - mp` at both targets, and
TPR at 5% FPR differences for the primary cells by the same code path as P3 (`results/cia_v4/paper/build_tables.py`).

## Checks before results

1. Reproducibility: rerun `pmed-mu2` replicate 0 and `pmedinf-mu2` replicate 0 into scratch (`~/cia-laptop/v7/e2_repro`)
   and compare with the committed run files: final accuracy and every shadow-loss score must agree within 1e-6 (CPU);
   otherwise stop and write ESCALATION.md.
2. The E2 analysis, restricted to committed levels, must reproduce `head_analysis.json`'s `matched_vs_gdp` entries for
   `pmed` and `pmedinf` (estimate, low, high) to 1e-9; otherwise no E2 result is reported.

## Pilot, cost and stop rules

Budget: E2 holds no GPU. Its CPU queue is capped at 15 wall-clock hours (the cap's number, applied to the CPU queue),
logged in `~/cia-laptop/v7/e2_cpu_hours`. Pilot: the 8 runs `pmed-mu1.5` replicates 0-7 with 8 workers, timed.
Projection: total wall-clock = pilot time x 192 / 8 (with the same workers). If it exceeds 14 h, drop mu 8 (128 runs);
if still over, drop mu 6 as well and record that the 0.843 target then rests on interpolation towards no DP. No level
is added or dropped after any E2 AUC is seen. Six failed runs stop the queue (ESCALATION.md).

## Disclosure

Paper: the repair (b) paragraph of Section 8 (Repairs) reports the four primary cells and their verdicts, whatever
they are; inconclusive cells are reported as inconclusive. Report: `reports/cia_v7_e2_repair_b.md`.

## Log

- 2026-12-14: pre-registered (this file). No E2 run yet.
- 2026-12-14 (before any E2 run): hyperparameter clarification. `formal_cia.selection(48, "mp", level)` has entries for
  mu 0, 1, 2, 4 and 8 (keys of `audit._chosen(20)`); 1.5 and 6 raise KeyError. By the rule above ("if ... has no
  entry"), mu 8 uses its own tuned entry, and the parenthetical "8 -> 4" does not apply; 1.5 uses level 2's entry and
  6 level 4's (the nearest level run in `head.py`), as listed. Implemented in `run_e2.py` as a wrapper that falls back
  only on KeyError; shared code is unchanged. Code: `run_e2.py` (repro, run, analyze) and its tests (3 passed); with
  committed levels only, the analysis reproduces `head_analysis.json`'s four `matched_vs_gdp` cells for `pmed` and
  `pmedinf` exactly (max abs difference 0).
- 2026-12-14 14:32: reproduction check PASS (pmed-mu2 r0 and pmedinf-mu2 r0 rerun into a scratch directory, within
  1e-6 of the committed files). Pilot pmed-mu1.5 r0-7, 8 workers: elapsed 29 s, mean 27.1 s per run; projection for 192
  runs 0.19 h, under 14 h, so all three levels (1.5, 6, 8) run. CPU hours used 0.0123 of 15.
- 2026-12-14 14:34: main runs done (192 runs, 0 failures; 0.0331 CPU hours in all). Analysis: reproduction check exact;
  all four primary cells inconclusive (intervals about 0.1 wide); `pmedinf - pmed` equivalent at both targets;
  `pmed - mp` inconclusive. Report `reports/cia_v7_e2_repair_b.md`. E2 closed.
