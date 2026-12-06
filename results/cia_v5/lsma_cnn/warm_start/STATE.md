# S2 warm-start pilot (ROADMAP Section 10 decision 4(b)); Agent L, 2026-12-05

Pre-authorized, cap 4 GPU-h, accuracy only. No privacy gate and no screen: any follow-up is a new owner decision.

## Five bullets (written before any code change or run)

- **Hypothesis.** LSMA failed on the EuroSAT CNN from scratch because single-class local training has no contrastive
  signal (S2 escalation 2). Started from a model whose features are already partly trained, LSMA's per-class updates
  may keep improving it, as on the frozen head (S1).
- **Design.** P3's design (`design_seed = 2`, 32 active of 48 slots), replicates 0-3, 50 rounds in total, at no server
  noise (`r = 0`) and at `r = 0.003092`: 8 runs, configs `s2-warm-free` and `s2-warm-r0.003092`. The default warm
  start of decision 4(b): rounds 1-10 are global DP at the same noise multiplier (`nm = r x 32`, clip 5; at `r = 0`
  clipped FedAvg), ordinary local training; rounds 11-50 are LSMA on all layers, with the client variant chosen by the
  S2 pilot's selection rule (`pilot.json`; class-sliced unless one-step was more accurate), holder counts released
  once as in S2. One run, one model: the switch happens inside the run, so the warm start stays inside the same
  accounting. **No private randomness is shared between worlds** (no membership comparison is made here); within a
  run the global DP phase draws its noise from the run's noise seed and the LSMA phase from an independent stream
  derived from `[noise seed, 8]`, so the two phases never reuse noise. Client seeds as in every RI run.
- **Attackers and metrics.** None (accuracy only). Reported: server accuracy per round (mean of 4 replicates and per
  replicate) for both levels, against global DP on the same design at `r = 0.003092` (Q1 `q1-gdp-r2x`, replicates
  0-3) and vanilla (M2) as references.
- **Rule (decision 4(b), verbatim).** "The pilot reports accuracy per round and whether LSMA continues to learn after
  the switch (final accuracy at least 0.70, the level needed to reach the 0.740/0.660 targets' neighbourhood,
  recorded as the pilot's reading)." Reading per level: mean final accuracy (round 50) at least 0.70, and whether
  the mean accuracy at round 50 exceeds the mean at round 10 (the switch). Not testable: not applicable (no gate);
  rare-class targets: not applicable.
- **Files.** `experiments/reproduce/server.py` (opt-in `lsma-warm-rounds`: global DP strategy for rounds up to `k`,
  LSMA after), `experiments/reproduce/client.py` (class-sliced training only after round `k`),
  `experiments/reproduce/runner.py` and `results/cia_v2/randomized_inclusion/runner.py` (`--lsma-warm-rounds`),
  a test, `results/cia_v5/lsma_cnn/warm_start/analyze.py`, results in `results/cia_v5/lsma_cnn/warm_start/results/`,
  a section in `reports/cia_v5_s2_lsma_cnn.md`.

Cost: 8 runs at about 0.25 GPU-h each (S2 pilot occupancy), about 2 GPU-h; stop line 5 GPU-h (1.25 x 4).

## Log

- 2026-12-05: STATE written. Queued after Q3-T (decision 4(c)).
- 2026-12-06 16:30: warm-start pilot done (8 runs, about 1.75 GPU-h). Final accuracy 0.136 (r = 0) and 0.144 (r = 0.003092); below 0.70, no learning after the switch (0.589 / 0.535 at round 10 fall to chance by round 15). Reported in reports/cia_v5_s2_lsma_cnn.md; no follow-up run.
