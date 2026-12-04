# Q1 protocol: every-round global DP leg

Fixed 2026-11-30, before any Q1 run. Hypothesis, design summary and gate: `STATE.md`. Roadmap:
`research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q1), measurement standard v4 (Section 2).

## 1. Runs

Runner: `results/cia_v2/randomized_inclusion/runner.py`, unchanged (EuroSAT, M2's regime). Common arguments:
`--replicates 32 --design-seed 2 --checkpoint-every 1 --execute`, one replicate per call (`--replicate-subset j`).
Output `results/cia_v4/every_round/results/`. A run counts only if it writes `complete.json` and passes the runner's
every-client check; a failed run is retrained from scratch with the same seeds, at most 6 tries.

| Config | Arguments | Runs |
|---|---|---|
| `q1-gdp-r4x` | `--privacy global-dp --noise-ratio 0.006184` | 32 |
| `q1-mp-r4x` | `--privacy metric-privacy --noise-ratio 0.006184` | 32 |
| `q1-gdp-r2x` | `--privacy global-dp --noise-ratio 0.003092` | 32 |
| `q1-gdp-r1x` | `--privacy global-dp --noise-ratio 0.001546` | 32 |

Run order is the table's (the 4x levels first, so Section 3's trigger can be evaluated early). The committed P3 runs
`p3-mp-r1x` and `p3-mp-r2x` (`results/cia_v3/robustness/results/`, same design and seeds, every round logged) complete
the metric-privacy curve.

**Cost run.** `q1-gdp-r1x` replicate 0 runs first, alone on the GPU, and is a regular run of the design. Its training
and evaluation time, peak VRAM and GPU utilization give the projection (Section 5). As a determinism check (reported,
not gated) its final accuracy and its shadow losses at rounds 0, 5, ..., 50 are compared with M2's committed
`gdp-r1x` replicate 0 (`results/cia_v2/frontier/results/`), which used the same seeds; A1 and P3 reproduced each other
bit for bit on the compute server.

## 2. Reproduce first

Before any new number, `analyze.py` reproduces from the committed P3 runs, to 3 decimals:
- P3's metric privacy 1x AUC at 11 checkpoints, 0.706;
- Z2's metric privacy 1x every-round gain, +0.025 [-0.000, 0.051] (`research/cia_roadmap_v4/diagnostics/analysis.json`).

Otherwise it stops.

## 3. Declared extension (the one allowed; conditional)

Both targets are M2's global-DP accuracies: 0.740 at 2x (0.7401) and 0.660 at 4x (0.6600). If global DP's lowest level
defines 0.660, leave-one-pair-out curves cannot reach it and 0.660 is not testable (v3 design pitfall,
`research/cia_roadmap_v3/RESULTS_HANDOFF.md` Section 5).

**Trigger, on accuracies only (no attack score is read):** once `q1-gdp-r4x` is complete, compute the global-DP
curve's range in mean final accuracy over the full design and over every leave-one-complementary-pair-out subset,
using the completed global-DP levels. If 0.660 lies outside any of these ranges, add:

| Config | Arguments | Runs |
|---|---|---|
| `q1-gdp-r8x` | `--privacy global-dp --noise-ratio 0.012368` | 32 |

provided the measured cost projection for all runs, including these 32, stays at or below 26.25 GPU-h (1.25 x the cap).
If it does not, 0.660 is reported "not testable" and no extension runs. No other extension: anything further goes to
`ESCALATION.md`.

## 4. Analysis (`analyze.py`)

1. Reproduction check (Section 2).
2. **Scores.** For every configuration, the calibrated attacker (`experiments.cia.audit_attacks.calibrated_scores`,
   the v2 attacker) on the 51-checkpoint shadow-loss trajectory, and on its 11 standard checkpoints
   (`results.cia_v3.robustness.analyze.standard_checkpoints`).
3. **G-Q1 statistic.** `research.cia_roadmap_v3.reanalysis.reanalyze.matched`: metric-privacy curve
   (`p3-mp-r1x`, `p3-mp-r2x`, `q1-mp-r4x`) minus global-DP curve (`q1-gdp-r1x`, `q1-gdp-r2x`, `q1-gdp-r4x`, plus
   `q1-gdp-r8x` if run), both from the 51-checkpoint attacker, curves linear in mean final accuracy, at 0.740 and 0.660;
   pair jackknife at 97.5%; two-way bootstrap (2,000 resamples, seed 2026) alongside.
4. **Alongside, same runs:** the same statistic with the 11-checkpoint attacker for both mechanisms; the 51-checkpoint
   metric-privacy curve against the 11-checkpoint global-DP curve and the reverse (to show which mechanism the
   every-round view moves).
5. **Per configuration:** all-candidate and top-decile AUC with pair-jackknife intervals at 11 and 51 checkpoints;
   the paired gain (51 minus 11) with the complementary-pair jackknife; TPR at 1% and 5% FPR; mean final accuracy;
   mean lowest-client accuracy.
6. **Standard v4 items:** each matched difference also as the `d'` ratio `d'(MP) / d'(GDP)` at the target;
   lowest-client accuracy of each mechanism at the targets (linear interpolation in mean accuracy, as in P3);
   any AUC above 0.95 gets a pair bootstrap interval clipped to [0, 1].
7. **Reported, not gated:** M2's committed 11-checkpoint `gdp-r1x/2x/4x` AUCs against Q1's 11-checkpoint AUCs on the
   same seeds (determinism across GPUs); A-3's published -0.000 [-0.019, 0.018] at 0.740 against Q1's 11-checkpoint
   statistic.

## 5. Decisions

- **G-Q1 at each target** (0.740, 0.660):
  - "equivalent at every round": the whole 97.5% pair-jackknife interval lies in [-0.03, +0.03];
  - otherwise "no detectable difference" (interval contains 0) or "different" (interval excludes 0); in both cases
    the A-3 text changes at that target;
  - "not testable": the target lies outside a curve's range or a leave-one-pair-out curve cannot reach it. It counts
    as neither outcome.
- Either outcome goes into the paper. The 11-checkpoint statistic on the same runs is reported next to it.

## 6. Cost and machine

Cap 21 GPU-h (ROADMAP decision 3), escalation above 26.25 GPU-h. GPU-h here is wall-clock time with at least one Q1 run
on the laptop's single GPU (occupancy), summed run time reported alongside. Projection after the cost run:
`runs x (single-run wall time) / (throughput gain of k concurrent workers)`, with the gain measured on the first
concurrent batch; the projection is re-checked once 16 runs are complete, and `ESCALATION.md` is written and Q1 stops
if it exceeds 26.25 GPU-h at either point.

Workers: as many as VRAM allows with at least 1 GiB headroom (v3 runs used 3-4 GB each), each waiting before a run for
free GPU memory and host RAM; laptop on AC with sleep disabled; a monitor logs GPU temperature, utilization, memory and
power every 60 s (`results/cia_v4/every_round/monitor/`; raw logs stay local, a summary is committed).
