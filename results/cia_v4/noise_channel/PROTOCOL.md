# Q7-0 protocol: metric privacy's noise level at 8 active clients (pilot)

Fixed 2026-12-03, before any code ran on new data and before any run. Owner decision 13 (ROADMAP Section 10, on
`feature/cia-v4-every-round`) opened this pilot with the gate of the design memo
(`research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md` Section 4, on `docs/cia-v4-proposals`). `STATE.md` holds the
same design in more detail; where they differ, this file governs.

## 1. Runs

- Runner: `results/cia_v2/randomized_inclusion/runner.py` on `master`, unchanged.
- Common flags: `--in-count 8 --always-in-count 0 --checkpoint-every 1 --replicates 32 --design-seed 2`, replicates
  0-31 (`--replicate-subset j`), EuroSAT defaults (M2's regime). Each candidate is IN in 8 replicates and OUT in 24.
- Configurations, 32 runs each (96 in all):

| Config | Flags |
|---|---|
| `q7-vanilla` | `--privacy vanilla` |
| `q7-mp-r1x` | `--privacy metric-privacy --noise-ratio 0.001546` |
| `q7-gdp-r1x` | `--privacy global-dp --noise-ratio 0.001546` |

- Order: `q7-mp-r1x`, `q7-gdp-r1x`, `q7-vanilla` (the gated configurations first). A failed run is retried up to 6
  times; a run that fails 6 times is reported, and the gate is computed only on complete configurations.

**Deviation 1 (stated before any run): all 32 replicates instead of the memo's 16.** In this design a candidate's
run-level noise feature is confounded by which other large clients take part, and with 4 IN replicates the calibrated
attacker keeps 3 references per world. Simulation with the analysis code on the design itself (`tests/`, 20 seeds, a
planted effect of 5% per top-decile client and 0.5% run noise, top-decile AUC): 16 replicates recover 0.606 (sd
0.014) of the planted channel and give 0.522 (sd 0.087) with no effect; 32 replicates give 0.719 (sd 0.005) and 0.498
(sd 0.071). At 16 replicates the gate's 0.65 would fail a real channel and pass a null one about one time in ten; at 32
it separates them. The gate is unchanged; the cost doubles (GPU-hour caps are waived, decision 3).

## 2. Attackers

All scored by `experiments.cia.audit_attacks.calibrated_scores` (leave-one-replicate-out, balanced references).
1. **Loss, 51 checkpoints** (gated for global DP): shadow-loss trajectory at rounds 0-50.
2. **Loss, 11 checkpoints** (reported): rounds 0, 5, ..., 50.
3. **Blind noise level** (gated for metric privacy): `sigma_hat_t = dp-released-update-norm_t / sqrt(dp-parameter-count)`
   for rounds 1-50; a round flagged `*-aggregation-collapsed` counts as 0. The feature is the run's mean of
   `sigma_hat_t` over rounds 1-50 (A2's primary feature), given to every candidate in that run.
4. **Oracle noise level** (reported, metric privacy only): the run's mean of the logged `metric-dp-noise-stdv`, rounds
   1-50.
5. **Combined** (reported): the sum of attacker 1's and attacker 3's calibrated scores.
6. **Blind noise level, 50-round vector** (reported, sensitivity, as in A2): the `sigma_hat_t` vector itself.

Why a one-dimensional noise feature: the calibrated attacker fits one projection direction pooled over candidates. At
a fixed active count a large client's presence raises the noise level and a small client's lowers it slightly, so the
candidates' IN-minus-OUT differences of a run-level feature have opposite signs and cancel in the pooled direction;
on a 50-dimensional vector the projection then follows noise (a planted 5%-per-large-client effect scored 0.43 in
`tests/`). On one dimension the attacker is invariant to the direction's sign and scale. Found by the unit test
before any run.

Metrics: AUC over all 32 candidates and over the 5 top-decile candidates; TPR at 1% and 5% FPR (all candidates);
mean final accuracy and mean lowest-client accuracy. Intervals: leave-one-block-out jackknife over the design's 8
blocks of 4 replicates, 97.5%, t with 7 degrees of freedom (P3's `block_jackknife`); reported, not gated.

## 3. Gate

"Metric privacy's blind noise-level attacker reaches top-decile AUC at least 0.65 at 8 active clients, and global
DP's loss attacker (all candidates) is below 0.95."

Operational reading: attacker 3 on `q7-mp-r1x`, top decile, point estimate at least 0.65; attacker 1 on `q7-gdp-r1x`,
all candidates, point estimate below 0.95.

| Condition 1 | Condition 2 | Reading |
|---|---|---|
| holds | holds | **pilot passes**: Q7 (matched accuracy) needs a new owner decision |
| fails | any | **no channel at 8 clients**: the direction closes |
| holds | fails | **saturated**: only a 16-client pilot remains, by a new decision |

No matched-accuracy statistic is computed, so no target can be untestable.

## 4. Reproduce first

`analyze.py` first recomputes P3's 8-IN follow-up configuration `p3-gdp-r2x-in8` with P3's `in_count_summary`:
all-candidate AUC 0.694 [0.647, 0.742] (`results/cia_v3/robustness/analysis_follow_up.json`), and stops unless the
estimate and both ends match to 3 decimals.

## 5. Reported after the gate

Global DP's blind update-size attacker (attacker 3 on `q7-gdp-r1x`); vanilla's loss attacker; the combined attacker
on both DP configurations; per-round noise shift of the top-decile candidates (IN minus OUT mean of `sigma_hat`, in
percent of the OUT mean). None of these changes the reading.

## 6. Q7: matched accuracy at 8 active clients (decision 14)

Fixed 2026-12-03, after Q7-0's gate and before any Q7 run. Q7-0's runs are reused unchanged (same design).

### 6.1 Runs

Same flags as Section 1 (8 active, replicates 0-31, every round). New configurations, 32 runs each (160 in all), in this
order:

| Order | Config | Flags |
|---|---|---|
| 1 | `q7-mp-r2x` | `--privacy metric-privacy --noise-ratio 0.003092` |
| 2 | `q7-gdp-r2x` | `--privacy global-dp --noise-ratio 0.003092` |
| 3 | `q7-mp-r4x` | `--privacy metric-privacy --noise-ratio 0.006184` |
| 4 | `q7-gdp-r4x` | `--privacy global-dp --noise-ratio 0.006184` |
| 5 | `q7-gdp-r8x` | `--privacy global-dp --noise-ratio 0.012368` |

Curves: metric privacy {1x, 2x, 4x}; global DP {1x, 2x, 4x, 8x} (A1's convention: DP levels only, no vanilla point).

### 6.2 Targets (accuracy only)

From mean final accuracies over all 32 replicates, before any attack score of a new run is read: the overlap of the
two curves' accuracy ranges `[lo, hi]`; targets `t1 = lo + (hi - lo) / 3` and `t2 = lo + 2 (hi - lo) / 3`, rounded to
3 decimals. A target outside any leave-one-block-out curve is **not testable** (A1's rule).

### 6.3 Statistic and attackers

A1's matched statistic, metric privacy minus global DP, all candidates. Interval: leave-one-block-out jackknife (8
blocks of 4 replicates; the 8-IN design has no complementary pairs), 97.5%, t with 7 df; the two-way bootstrap
alongside. **Gated attacker: combined**, the sum of the calibrated loss score (51 checkpoints) and the calibrated blind
noise score (round mean of `sigma_hat`; for global DP its update size), identical for both mechanisms. Reported:
loss-only, noise-only, top decile, `d'` ratio (reference AUC at least 0.55), lowest-client accuracy at the targets.

### 6.4 Gate (memo Section 4, verbatim)

- **"metric privacy leaks more than global DP in small federations":** at one testable target, the all-candidate
  difference is at least +0.03 with its interval above 0;
- **"equivalent":** the interval lies within +-0.03 at both targets;
- otherwise **"no detectable difference"**.

### 6.5 Interim futility check (owner, 2026-12-03: "if we dont have good results in mid training we can stop")

After orders 1 and 2 complete (64 runs), the workers stop at their next run boundary (STOP file) and `analyze.py
interim` computes the gated statistic on the 1x-2x curves only, at one interim target: the midpoint of their accuracy
overlap (accuracy only, rounded to 3 decimals).
- If the interim estimate is **below +0.01**, Q7 **stops for futility**: reading "stopped: no sign that metric privacy
  leaks more" (no "equivalent" claim, since the full curves were not run).
- Otherwise, or if the interim target is not testable, orders 3-5 run and the gate of 6.4 is read on the full curves.
- Stopping can only end the "leaks more" question; it never yields a positive claim, so it does not raise the false
  positive rate of 6.4. The interim number is reported either way.
