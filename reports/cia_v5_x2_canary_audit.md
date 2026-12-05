# CIA v5 X2: canary audit of global DP and metric privacy (EuroSAT CNN)

Agent L, CUDA laptop, 2026-12-05. Branch `feature/cia-v5-canary-audit`. Protocol: `results/cia_v5/canary_audit/STATE.md`
(including amendment 1, fixed before any GPU run). Numbers: `results/cia_v5/canary_audit/analysis.json`, from the 27
runs in `results/cia_v5/canary_audit/results/`. No gate (ROADMAP X2: "empirical epsilon for both mechanisms at matched
accuracy, the number metric privacy never had").

## Design

- P3's EuroSAT design (`design_seed = 2`, 32 active clients, full participation), replicates 0, 1 and 2 as three
  seeds; noise ratios 1x, 2x and 4x (`r` = 0.001546, 0.003092, 0.006184).
- Arms: global DP; metric privacy (canaries excluded from the distance `d_t`, the default); metric privacy with the
  canaries included in `d_t`.
- Canaries (Andrew et al. 2024, one-shot audit): `k = 100` observed canaries, inserted server-side every round as
  clients returning `C u_j` (`u_j` a fixed random unit vector over all float arrays, so each canary has a real
  client's sensitivity), and 200 unobserved canaries that are never inserted. The canary seed is separate from the
  noise seed.
- Estimates: `mu_hat = (mean cos_observed - mean cos_unobserved) / sd(cos_unobserved)`, from the final model change
  (one-shot) and from all 50 iterates (per-round increments, composed). Epsilon at `delta = 1e-5`.
- Validation (amendment 1): on global DP, where `mu` is known (`sqrt(50) / z`), the all-iterates estimate must lie
  within 30% of it, or the estimator is "blind" and X2 escalates.

## Validation

| Global DP | Formal `mu` | All-iterates `mu_hat` | Ratio |
|---|---|---|---|
| 1x | 142.9 | 130.2 | 0.91 |
| 2x | 71.5 | 69.0 | 0.97 |
| 4x | 35.7 | 35.3 | 0.99 |

The estimator is not blind: it recovers global DP's formal `mu` within 9%.

## Results (mean of three seeds)

| Config | Accuracy | One-shot `mu_hat` (epsilon) | All-iterates `mu_hat` (epsilon) | Mean noise std | Mean `d_t` |
|---|---|---|---|---|---|
| Global DP 1x | 0.763 | 49.4 (1427) | 130.2 (9032) | 0.008 | |
| Global DP 2x | 0.727 | 42.0 (1060) | 69.0 (2677) | 0.015 | |
| Global DP 4x | 0.655 | 29.3 (555) | 35.3 (774) | 0.031 | |
| Metric privacy 1x | 0.739 | 43.9 (1150) | 79.0 (3459) | 0.014 | 0.574 |
| Metric privacy 2x | 0.691 | 33.0 (683) | 43.1 (1112) | 0.025 | 0.612 |
| Metric privacy 4x | 0.631 | 22.6 (351) | 24.9 (416) | 0.044 | 0.701 |
| Metric privacy, canaries in `d_t`, 1x | 0.748 | 46.1 (1257) | 91.0 (4524) | 0.012 | 0.670 |
| Metric privacy, canaries in `d_t`, 2x | 0.703 | 34.8 (754) | 47.1 (1310) | 0.023 | 0.672 |
| Metric privacy, canaries in `d_t`, 4x | 0.634 | 22.9 (358) | 25.3 (428) | 0.043 | 0.712 |

Across seeds the all-iterates estimate varies by less than 3%; accuracy varies by up to 0.085 within a config
(metric privacy 2x: 0.656-0.739; seed 1 is the most accurate in 8 of 9 configs).

## At matched accuracy (linear interpolation of the mean curves)

| Target | Global DP: one-shot / all-iterates | Metric privacy | Canaries in `d_t` |
|---|---|---|---|
| 0.740 | 44.6 / 90.8 | not testable (curve ends at 0.739) | 44.0 / 83.0 |
| 0.660 | 30.2 / 37.5 | 27.6 / 33.6 | 27.3 / 33.4 |

## Reading

- **The number metric privacy never had.** Metric privacy has no formal `mu`. Its empirical `mu` on this design is
  25-79 (all iterates) at 1x-4x: epsilon in the hundreds to thousands at `delta = 1e-5`. Global DP's is the same
  order. On this design neither mechanism gives a meaningful formal or empirical guarantee at the accuracies studied.
  The client-inference AUC on the same design tells the same story: 0.670-0.720 for global DP 1x-4x and
  0.679-0.706 for metric privacy (v4 Q1 and P3, 11 checkpoints).
- **At matched accuracy the two are close.** At 0.660, metric privacy's estimates are about 9-10% below global DP's
  (33.6 against 37.5 all-iterates). With three seeds and accuracy varying by up to 0.085 between seeds, this is within
  the comparison's resolution: global DP's curve rises by about 10 in `mu` per 0.02 of accuracy near 0.660. It agrees
  with A-3 (equal leakage at matched accuracy), measured here with a different, worst-case instrument.
- **Canaries in the distance** (Section 2, item 8). Counting the canaries as clients raises `d_t` (0.574 to 0.670 at
  1x), lowers the noise and raises the estimate at a fixed noise ratio (79.0 to 91.0 at 1x, +15%). At matched accuracy
  the two metric-privacy arms agree (33.6 and 33.4 at 0.660): the canaries move metric privacy along its curve. An
  audit that lets canaries enter the distance measures a different noise level from the one deployed.
- **One-shot against all iterates.** The one-shot estimate is a lower bound (training movement adds to the final
  model change) and stays well below the all-iterates one at low noise (49.4 against 130.2 for global DP 1x).
