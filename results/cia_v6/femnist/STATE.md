# FEMNIST by writer (item 10 of roadmap v6 version 1.1): state

Agent L, CUDA laptop. Branch `feature/cia-v6-femnist` from master. Cap 30 GPU-h (about 15-25 expected); stop rule: a run failing 6 times, or a projection above 1.25x the cap (37.5 GPU-h). **Revised 2026-12-11 (decision 5): cap 35 GPU-h, stop 43.75; smaller design, see Amendment 1. Replaced 2026-12-12 (decision 6, measured 24.7 GPU-h projected): full design, cap 80, stop 87.5.**

## Five bullets (written 2026-12-08 before any gated run; the data module and a 3-round smoke test came first)

- **Hypothesis.** With a natural feature skew (writers as clients, 48 slots, 32 active), A-3 holds as on EuroSAT and CIFAR-10: metric privacy minus global DP at matched accuracy is within +-0.03 AUC. The vanilla
  attacker (calibrated shadow-loss) reaches at least 0.65, and the D-1 surrogate test of S4 part (i) (a label-mix surrogate against the real data) shows a gap that is not zero because feature skew carries signal beyond the label mix.
- **Design.** `flwrlabs/femnist` (62 classes, 28x28, writer ids; one-time download). Layout (`results/cia_v6/femnist/data.py`, committed `layout_seed42_clients48.json`): among writers with at least 60 images, a seeded
  permutation (seed 42) puts 48 writers in the 48 slots and 150 further writers aside as the server's validation and final test (35,043 images, never seen by a client); client train/test split stratified by
  character, 80/20. Slot sizes 136 to 405 records. Candidates fixed before any run by the EuroSAT rule (`select_candidates`): top decile 30, 15, 46, 21, 10, then 27 by size quantile. The P3 design as far as it transfers:
  `design_seed = 2`, 48 slots, 32 active (16 candidates IN per replicate, complementary pairs), `R = 32`, 50 rounds, EuroSAT's hyperparameters (5 local epochs, clip 5) and shadow fraction 0.10, a 62-class GroupNorm CNN
  (`experiments/reproduce/femnist_cnn.py`), 11 checkpoints (`--checkpoint-every 5`). **No private randomness is shared between worlds** (independent client/noise seeds per replicate, complementary pairs).
  Configs: vanilla (with `--surrogates`), global DP and metric privacy at noise ratios 1x, 4x, 16x (EuroSAT's units: 1x = 0.001546), with accuracy-only fill-in levels 2x and 8x added for both mechanisms on M2's rule (add 2x if the mean final accuracy at 1x
  exceeds that at 4x by more than 0.05; add 8x on the same rule for 4x against 16x), read from global DP's accuracy only, before any attack score.
- **Attackers and metrics.** Calibrated shadow-loss attacker, standard 11 checkpoints; AUC with pair jackknife 97.5%; matched-accuracy differences (metric privacy minus global DP) at two targets from global DP's accuracy
  curve; equivalence at +-0.03; `d'` ratio where the reference AUC is at least 0.55; the S4 part (i) surrogate comparison on the vanilla runs. Reproduce first: the runner and analysis reproduce P3's EuroSAT numbers through the same loader (the committed EuroSAT runs are
  unchanged by the profile).
- **Rule (fixed before any gated run).** Gate for the matched comparison as v4 A-3: the vanilla attacker at least 0.65, else "attacker blind" and stop; a target outside either curve is "not testable"; reported, no pass/fail gate. If the dataset
  cannot be obtained or the design does not transfer (accuracy at the lowest noise below 0.40, or the attacker blind), write `ESCALATION.md` and close with the reason.
- **Files.** `experiments/reproduce/femnist_cnn.py`, `results/cia_v6/femnist/` (data module, layout, analysis, runs), `results/cia_v2/randomized_inclusion/{data.py,runner.py}` (opt-in dataset `femnist`), `reports/cia_v6_a1_femnist.md`.

## Log

- 2026-12-08: dataset downloaded (814,277 images, 3,597 writers' worth). Smoke test (vanilla, 3 rounds, replicate 0) completes through the runner (train loss 3.75 -> 3.59; accuracy 0.004 -> 0.048 after round 1 and 3).

- 2026-12-10: stopped and escalated (`ESCALATION.md`): about 38 GPU-min per run (50 rounds, 32 active clients), 224 runs project to about 142 GPU-h.
- 2026-12-11: owner decision 5 approves ESCALATION option 1 (about 16 active clients, 25 rounds), cap 35 GPU-h, stop 43.75; first measure one run; speeding up data loading or per-client work is allowed if results are unchanged (verify).
- 2026-12-12 04:36-04:44 (decision 6 timing, Amendment 2): full-design vanilla replicates 0 and 16 together, alone on the GPU, cached loader: **505 s wall for the pair, 252.5 s per run** (replicate 0: 261.7 s; both complete, 50 rounds; replicate 0's final accuracy 0.549). The first attempt's 38 GPU-min per run fell about 9-fold.
  Projection: 352 runs x 252.5 s = **24.7 GPU-h** (stage A, 224 runs: 15.7 GPU-h), at most 70 -> **choice: the full design** (cap 80 GPU-h, stop 87.5); Amendment 1's smaller design is not used. Noisy runs may be slower than vanilla; even at twice the time the projection (49 GPU-h) stays under 70. The two timing runs (`results_timing/`) are not analysed.
  Launched as `~/cia-laptop/v6/gpu_queue11.sh full` (Amendment 3's order and stops; the queue stops at 85.5 h of wall-clock, 87.5 less 2 h for the first attempt and the timing).
- 2026-12-12 06:59: vanilla done (32 of 32, about 4.2 min per run). **Gate passed:** calibrated shadow-loss attacker 0.838 [0.804, 0.873] (at least 0.65), accuracy 0.563; D-1 label-matched surrogate 0.647 [0.590, 0.704], surrogate minus real -0.191 [-0.272, -0.110] (`analysis_gate.json`).
- 2026-12-12 08:49: global DP 1x done (32 of 32); mean final accuracy 0.477, at least 0.40: the design transfers. Stage A continues.
- 2026-12-12 17:53: stage A done (224 of 224 runs, no stall, about 13.1 h since 04:45). Fill-in rule on global DP's accuracy only (`analysis_fill.json`): 1x 0.477, 4x 0.063, 16x 0.043; 1x - 4x > 0.05 adds **2x**, 4x - 16x does not add 8x. Fill-in: global DP and metric privacy at 2x (64 runs, about 3.7 h).
  Note before any attack score: Amendment 3's first target (global DP's 4x accuracy, 0.063) lies where both mechanisms' models are near chance; it is kept as fixed and reported with that caveat.
- 2026-12-12 21:30: fill-in done (288 runs, no stall). Analysis (`analysis_full.json`): target (a) 0.063: -0.033 [-0.064, -0.002], "metric privacy leaks less" by the words (two-way bootstrap [-0.061, +0.006]); target (b) 0.318: not testable (metric privacy's best accuracy 0.311). Report `reports/cia_v6_a1_femnist.md`. About 17.6 GPU-h in all.

## Amendment 1 (2026-12-11, before any run of the revised design): the smaller FEMNIST design

Gate rule and hypothesis: unchanged (the five bullets above), except for the design lines below. This is a **smaller setting than EuroSAT's** and the paper must say so.

- **Active clients:** 16 (the included candidates only): `--always-in-count 0` removes the 16 always-in non-candidate slots, so each replicate trains the 16 included candidates of the 32 candidates (complementary pairs kept: half the candidates IN).
  The slots (48), writers, layout and candidates are unchanged. Noise std stays `r C` independent of the active count, so the noise-ratio units are unchanged.
- **Rounds:** 25 (`--rounds 25`), checkpoints every 5 (`--checkpoint-every 5`): rounds 0, 5, ..., 25, **6 checkpoints** for the attacker instead of EuroSAT's 11. The attacker is the calibrated shadow-loss attacker on those checkpoints; the difference is stated.
- **Everything else as written:** `design_seed = 2`, `R = 32` replicates in complementary pairs (16 pairs), EuroSAT's hyperparameters (5 local epochs, clip 5), shadow fraction 0.10, the CNN, configurations vanilla (with `--surrogates`) and global DP and metric privacy at noise ratios 1x, 4x, 16x,
  the accuracy-only fill-in rule (2x, 8x) on global DP's accuracy, the pair jackknife at 97.5%, matched-accuracy differences at two targets, equivalence at +-0.03, `d'` ratio, the S4 surrogate test, and the gate (vanilla attacker at least 0.65 else "attacker blind" and stop; accuracy at the lowest noise below 0.40 means the design does not transfer: escalate).
- **Speed-up (results unchanged, verified):** `results/cia_v6/femnist/data.py` caches the loaded dataset, its character labels and the layout once per process; the loaders returned for client 30 and client 5 and the server's loaders are identical batch by batch before and after
  (checked 2026-12-11 against the committed version), and a client's loader call falls from about 7 s to 0.05 s after the first. The first attempt measured 1.5 min per round with the GPU at 0-3%; most of that was this reloading.
- **Cost measurement first:** one vanilla replicate (replicate 0) of the revised design, alone on the GPU, timed per round. Projection = measured time per run x the number of runs (224 for stage A, up to 128 more for fill-in; the 192-run subset of stage A without
  vanilla if the vanilla gate fails). If the projection is above 43.75 GPU-h, write `ESCALATION.md` and stop; if between 35 and 43.75, run and report the overrun.
- **Order:** after item 16 (A-7 matched), as the owner decided.

## Amendment 2 (2026-12-11, owner decision 6, before the timing): full design if the faster loader makes it affordable

Decision 6 replaces the choice in Amendment 1: after item 16, time one **full-design** run (32 clients: 16 always-in plus 16 included candidates; 50 rounds; checkpoints every 5) with the cached loader, as planned in two shards, alone on the GPU.
Measurement: vanilla replicates 0 and 16 started together (`--max-parallel-clients 4` each), `results/cia_v6/femnist/results_timing/` (timing runs only, not analysed). Per-run cost = wall-clock of the pair / 2.
**Projection** = per-run cost x runs: stage A is 224 runs (vanilla plus global DP and metric privacy at 1x, 4x, 16x, 32 replicates each) and fill-in is up to 128 more (2x and 8x for both mechanisms); the decision uses stage A plus the full fill-in (352 runs, the conservative count).
- Projection **at most 70 GPU-h**: run the **full design** (cap 80 GPU-h, stop 87.5); Amendment 1's smaller design is not used.
- Otherwise (the old estimate of about 142 GPU-h essentially holds): run **Amendment 1's smaller design** (cap 35, stop 43.75).
The measured time and the choice are recorded in the Log below before any stage-A run.

## Amendment 3 (2026-12-11, before the timing and before any stage-A run): what the five bullets leave open

Applies to whichever design decision 6 selects. No attack score of any FEMNIST run exists at this point.
- **The two targets** are read from global DP's mean final accuracy only: (a) its accuracy at 4x; (b) its accuracy at 2x if that fill-in level was run, else the midpoint of its 1x and 4x accuracies. A target outside metric privacy's curve is "not testable".
- **Words for a testable difference** (metric privacy minus global DP, 97.5%): "equivalent within 0.03" if the interval lies within +-0.03; otherwise "metric privacy leaks more" / "leaks less" if it excludes 0; otherwise "inconclusive".
- **Order and stops:** vanilla first, then the 0.65 gate; then global DP at 1x, then the 0.40 accuracy check; then the rest of stage A; then the fill-in rule. The queue stops at the stop rule's GPU-h.
- **Completeness:** the runner exits 0 after killing a stalled run, so the queue counts `complete.json` files and repeats a configuration up to 6 times until it has 32.
- The two unfinished run folders of the stopped 2026-12-10 attempt (no `complete.json`) were moved out of `results/`, so no partial run can enter the analysis.
- `analyze.py` written; it reproduces EuroSAT (0.723, 0.706) before reading FEMNIST.

## Amendment 4 (2026-12-13, owner decision 7, before the run): metric privacy at 0.5x

Decision 7 (ROADMAP Section 10, row 7) adds one level so that target (b) can be bracketed. Written before the run; no run of this level exists.
- **Design:** metric privacy at noise ratio **0.5x** (0.000773 = 0.001546 / 2), config `femnist-mp-0.5x`, 32 replicates, item 10's full design and seeds law unchanged (`design_seed = 2`, 48 slots, 32 active, 50 rounds, checkpoints every 5, `--max-parallel-clients 4`, two shards of 16).
  Global DP gets no new level (decision 7 runs metric privacy only; global DP already covers target (b) with 1x and 2x).
- **Cap 4 GPU-h, stop 5:** 32 runs at about 4.2 min of GPU wall-clock each (stage A) is about 2.3 h. The queue stops at 5 h of wall-clock; a run that fails 6 times stops it.
- **Reading, fixed before the run:** Amendment 3's targets and words are unchanged. The targets come from global DP's accuracy only, so they do not move: (a) 0.063, (b) 0.318. The 0.5x level joins metric privacy's curve; the matched statistic sorts each curve by accuracy and interpolates linearly, so (a) uses the same two neighbours as before.
  If 0.318 is still outside metric privacy's curve (or any leave-one-out value is), (b) stays "not testable" and no further level is run without the owner.
- **Analysis change:** `analyze.py` accepts levels that only metric privacy has (here 0.5x); every global DP level must still have a metric privacy counterpart.
- **Papers:** the audit paper's title, abstract and Finding 1 must agree with the result, whatever it is (decision 7).
- 2026-12-13 02:07-03:56 (Amendment 4): metric privacy 0.5x, 32 of 32, about 1.8 h; accuracy 0.467, AUC 0.700. Target (b) 0.318 is now bracketed: -0.003 [-0.016, +0.011], "equivalent within 0.03" (two-way [-0.024, +0.017]); target (a) unchanged. Report updated.
