# CIA roadmap v6, item 10: FEMNIST by writer (natural feature skew)

Roadmap v6 Section 5 item 10 (Section 10 decisions 2, 5, 6 and 7). Agent L, CUDA laptop, branch `feature/cia-v6-femnist`. Design, rule and amendments, written before any gated run: `results/cia_v6/femnist/STATE.md`
(five bullets, Amendment 2: full design chosen by timing; Amendment 3: targets, verdict words, stops; Amendment 4: metric privacy at 0.5x, decision 7). Numbers: `results/cia_v6/femnist/analysis_gate.json`, `analysis_fill.json`, `analysis_full.json`, from `analyze.py`.

## 1. Question

With clients that differ in features as well as labels (writers as clients), does A-3 hold: is metric privacy minus global DP within +-0.03 AUC at matched accuracy, as on EuroSAT and CIFAR-10? And does feature skew carry client-inference signal beyond the label mix (the D-1 surrogate test of v5 S4 part (i))?

## 2. Design as run

`flwrlabs/femnist`, 62 classes; 48 writers in 48 slots (seed-42 layout), 150 further writers as the server's test set. P3's design: `design_seed = 2`, 32 candidates of which 16 are IN per replicate, 16 always-in writers, `R = 32` replicates in complementary pairs, 50 rounds, 5 local epochs, clip 5, shadow fraction 0.10,
a 62-class GroupNorm CNN, 11 checkpoints. Calibrated shadow-loss attacker; pair jackknife at 97.5%. Configurations: vanilla (with label-matched surrogates), global DP and metric privacy at noise ratios 1x, 4x, 16x (EuroSAT's units), and 2x added for both by M2's accuracy-only fill-in rule; metric privacy at 0.5x added by owner decision 7 (2026-12-13) so that target (b) can be bracketed.
320 runs. EuroSAT is reproduced through the same loader first (M2 vanilla 0.723, P3 metric privacy 1x 0.706).

## 3. Results

**Gate and D-1 test (vanilla, accuracy 0.563).** The calibrated shadow-loss attacker reaches **0.838 [0.804, 0.873]** (TPR 0.195 at 1% FPR), above the 0.65 gate. The label-matched surrogate attacker reaches 0.647 [0.590, 0.704]; surrogate minus real is **-0.191 [-0.272, -0.110]**.

**Per level** (mean final server accuracy; calibrated AUC with 97.5% pair jackknife; TPR at 1% and 5% FPR):

| Mechanism | Noise ratio | Accuracy | AUC | TPR 1% | TPR 5% |
|---|---|---|---|---|---|
| Global DP | 1x | 0.477 | 0.707 [0.665, 0.750] | 0.066 | 0.189 |
| Global DP | 2x | 0.318 | 0.637 [0.574, 0.699] | 0.047 | 0.115 |
| Global DP | 4x | 0.063 | 0.615 [0.557, 0.673] | 0.031 | 0.113 |
| Global DP | 16x | 0.043 | 0.529 [0.476, 0.582] | 0.023 | 0.066 |
| Metric privacy | 0.5x | 0.467 | 0.700 [0.658, 0.742] | 0.068 | 0.164 |
| Metric privacy | 1x | 0.311 | 0.631 [0.567, 0.695] | 0.043 | 0.111 |
| Metric privacy | 2x | 0.074 | 0.615 [0.559, 0.672] | 0.033 | 0.104 |
| Metric privacy | 4x | 0.049 | 0.539 [0.487, 0.592] | 0.035 | 0.086 |
| Metric privacy | 16x | 0.040 | 0.539 [0.485, 0.592] | 0.021 | 0.068 |

**Matched accuracy** (metric privacy minus global DP; targets from global DP's accuracy only, Amendment 3):

| Target | Accuracy | Metric privacy | Global DP | Difference, pair jackknife 97.5% | Two-way bootstrap 95% | `d'` ratio | Words |
|---|---|---|---|---|---|---|---|
| (a) global DP at 4x | 0.063 | 0.582 | 0.615 | -0.033 [-0.064, -0.002] | [-0.061, +0.006] | 0.71 | "metric privacy leaks less" |
| (b) global DP at 2x | 0.318 | 0.634 | 0.637 | -0.003 [-0.016, +0.011] | [-0.024, +0.017] | 0.98 | "equivalent within 0.03" |

## 4. Reading

- **The attacker is not blind and the design transfers** (gate 0.838; global DP 1x accuracy 0.477, at least 0.40).
- **Feature skew carries signal beyond the label mix.** The surrogate that only matches the candidate's labels loses 0.191 AUC against the candidate's real data, so on FEMNIST most of the attack's signal is not in the label mix (on EuroSAT's unskewed partition v5 S4 found the two close).
- **At the useful accuracy, A-3 holds on FEMNIST.** At target (b), accuracy 0.318, metric privacy minus global DP is -0.003 [-0.016, +0.011], "equivalent within 0.03"; the two-way bootstrap ([-0.024, +0.017]) also lies inside +-0.03, and the `d'` ratio is 0.98. This target became testable only with the 0.5x level (decision 7; first analysis: "not testable", metric privacy's best accuracy 0.311).
- **At the near-chance target the words read "metric privacy leaks less"** (target (a), accuracy 0.063: -0.033 [-0.064, -0.002]), with two caveats:
  1. The upper end of the interval is -0.002, and the two-way bootstrap, which also resamples candidates, includes 0 ([-0.061, +0.006]).
  2. The target accuracy is 0.063 on a 62-class task: both mechanisms' models are near chance there, so this compares leakage from barely trained models, not at a useful accuracy.
- **The accuracy cost differs by mechanism.** At the same noise ratio metric privacy's accuracy is much lower (0.311 against 0.477 at 1x, 0.074 against 0.318 at 2x), so its curve needed a level below 1x (0.5x: accuracy 0.467) to reach global DP's 2x accuracy.
- **Smaller than EuroSAT in effect, not in design:** the design is EuroSAT's (32 clients, 50 rounds), but FEMNIST's accuracy collapses between 1x and 4x, so the testable range is narrow.

## 5. Cost and anomalies

About 17.6 GPU-h in all against the 80 GPU-h cap: the stopped first attempt (about 0.7 h), the timing (0.14 h), stage A (224 runs, 13.1 h, 2026-12-12 04:45-17:53) and the fill-in (64 runs, 3.6 h, until 21:30). Decision 7's 0.5x level: 32 runs, about 1.8 h (2026-12-13 02:07-03:56; cap 4, stop 5). Total for item 10: about 19.4 GPU-h. No run stalled or failed; completeness was checked by counting finished runs (320). Adding 0.5x left every other number unchanged (target (a) uses the same two neighbours). The two timing runs are not analysed. The cached data loader returns batches identical to the uncached one (STATE.md Amendment 1).
