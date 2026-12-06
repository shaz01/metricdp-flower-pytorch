# X2 canary audit: state

Package X2 of `research/cia_roadmap_v5/ROADMAP.md` (version 2, Section 3; decision 14). GPU stage pre-authorized after
A0's power check (cap 5 GPU-h). Agent L, CUDA laptop. Branch `feature/cia-v5-canary-audit`, based on
`feature/cia-v5-dispersion-inflation` (both change `metricdp_strategy.py`; merge X1 first).

## Five bullets (written before the first code change, 2026-12-04)

- **Hypothesis.** The one-shot canary estimator (Andrew 2024) gives an empirical privacy level for global DP and
  metric privacy on the EuroSAT CNN. At matched accuracy the two are expected to be equal (A-3); with canaries included
  in metric privacy's distance `d_t` (Section 2, item 8), the noise shrinks and the empirical level rises.
- **Design.** P3's EuroSAT design (`design_seed = 2`, 48 slots, 32 active, full participation, every client every
  round), replicates 0, 1, 2 as the three seeds; global DP and metric privacy at 1x, 2x, 4x (Q1/P3's noise ratios);
  metric privacy with canaries excluded from `d_t` (default) and included: 27 runs. `k = 100` observed canaries,
  inserted server-side as clients that return `C u_j` every round (`u_j` a fixed random unit vector over all float
  arrays; contribution `C u_j / N` with `N` the noise denominator, so each canary has a real client's sensitivity),
  and 200 unobserved canaries (never inserted). Canary seed fixed and public to the auditor, separate from the noise
  seed. **No private randomness is shared between worlds**: here the "worlds" are observed against unobserved canaries
  in the same run; the canaries' directions are independent of the training and noise streams.
  Sizing (A0's power check, item 4): the formal noise is small on this design (global DP 1x `z` = 0.049 at 32
  active, `mu` about 143), so canary cosines separate widely and the estimate's precision is set by `k`: the relative
  standard error of `mu_hat` is about `1/sqrt(2k)`, 7% at `k = 100`. The canary sum per round has norm `sqrt(k) C / N`
  = 1.56, below the 1x noise norm (about 4.2), so training is perturbed but not dominated; accuracy is reported.
- **Attackers and metrics.** The canary estimator: cosine between each canary and the final model change
  (final minus initial), observed against unobserved, fitted as Gaussians: `mu_hat = (m_obs - m_unobs) / s_unobs`
  and epsilon at `delta = 1e-5`; a second estimate from all 50 iterates (per-round cosine increments, `mu` composed
  over rounds). Vanilla validation: the shadow-loss attacker on these runs' final checkpoint is not computed (no
  membership design); instead the estimator is validated on global DP, where `mu` is known: `mu_hat` must lie within
  30% of the formal `mu` (otherwise the estimator is "blind" on this model and X2 escalates). Reported: accuracy,
  empirical epsilon by level, at matched accuracy by interpolation, and the included-in-`d_t` ratio.
- **Rule (ROADMAP X2, verbatim).** "Output: empirical epsilon for both mechanisms at matched accuracy, the number
  metric privacy never had." No gate. Not testable: a matched target outside both curves.
- **Files.** `metricdp_pytorch/seeded_noise.py` (opt-in canaries), `metricdp_pytorch/metricdp_strategy.py`
  (canaries in `d_t`, opt-in), `experiments/reproduce/server.py`, `experiments/reproduce/runner.py`,
  `results/cia_v2/randomized_inclusion/runner.py` (opt-in flags), `results/cia_v5/canary_audit/` (driver, analysis,
  tests), `reports/cia_v5_x2_canary_audit.md`.

## Log

- 2026-12-04: worktree opened, STATE written. The GPU is busy with X1's EuroSAT stage; X2's runs queue behind it.
- 2026-12-04, amendment 1 (before any GPU run, after a 2-round smoke test only): the validation uses the
  **all-iterates** estimate. The final-model estimate is `T C sqrt(D) / (N ||Delta||)` and is a lower bound whenever
  real training movement adds to `||Delta||`, so it cannot be expected to match the formal `mu`; per-round increments
  are noise-dominated on this design (noise norm about 4.2 per round at 1x), so the all-iterates estimate should
  recover `sqrt(T) / z` on global DP. Rule: the all-iterates `mu_hat` on global DP within 30% of the formal `mu` at
  each level, else "estimator blind" and escalation. The final-model estimate is reported as the one-shot number.
  Smoke test (metric privacy 1x, canaries in `d_t`, 2 rounds): 132 models in `d_t` (32 clients, 100 canaries),
  observed mean cosine 0.027 and 0.035 against unobserved sd 0.0017.
- Cost: a full run without per-round shadow scoring is projected at about 0.12-0.16 GPU-h (committed every-round
  runs: 0.24), so 27 runs at about 3.2-4.3 GPU-h. Measured on the first three runs; if they project above 6.25 GPU-h
  the stage stops and escalates.
- 2026-12-04: full test suite on this branch (code complete, before the GPU runs): 1,033 passed, 2 skipped.
- 2026-12-05: 27 runs complete (11:12-17:44); analysis.json; validation passes (all-iterates within 9% of formal mu on global DP); report reports/cia_v5_x2_canary_audit.md. X2 done.
