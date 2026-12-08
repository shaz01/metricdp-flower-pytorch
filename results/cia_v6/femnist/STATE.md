# FEMNIST by writer (item 10 of roadmap v6 version 1.1): state

Agent L, CUDA laptop. Branch `feature/cia-v6-femnist` from master. Cap 30 GPU-h (about 15-25 expected); stop rule: a run failing 6 times, or a projection above 1.25x the cap (37.5 GPU-h).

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
