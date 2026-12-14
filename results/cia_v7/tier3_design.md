# Tier 3 design (not started): the comparison at a meaningful guarantee on a non-trivial model

Status: one-page design for the supervisor, per `research/cia_paper_combined/STRENGTHENING.md` ("Tier 3 is not started").
Nothing here has been run. Numbers are from `results/cia_v7/tier3/noise_options.json` (computed by
`results/cia_v7/tier3/noise_options.py` with `metricdp_pytorch/accounting.py`, PLD, delta 1e-5, add/remove-one-client), from
`reports/cia_v6_a1_femnist.md`, `reports/cia_v2_m2_frontier.md` and `research/cia_roadmap_v6/RESULTS_HANDOFF.md`. Cost figures are projections, not measurements.

## Gap

On the CNNs, global DP's guarantee in our settings is vacuous (EuroSAT mu 8.9 at 16x, where mean accuracy was 0.182 in the frontier's stage 1), and the
only meaningful guarantee is on the linear frozen head (5,130 parameters). The open question is whether "metric privacy
leaks the same as global DP at matched accuracy" also holds where global DP gives epsilon of about 4-8 on a model that
is trained, not just a linear probe.

## Why the current settings cannot reach it

Noise std per coordinate is z C / (q N). With 32 clients in full participation over 50 rounds, epsilon 8 needs z = 4.2455,
a noise std of 0.13267 C, 85.82 times the 1x level; EuroSAT's accuracy is 0.182 already at 16x. More rounds or more noise do
not help; a larger cohort per round does.

| option | N | q | T | z at epsilon 4 / 8 | noise std / C at epsilon 4 / 8 | in units of 1x |
|---|---|---|---|---|---|---|
| EuroSAT CNN, current | 32 | 1.0 | 50 | 7.6453 / 4.2455 | 0.23892 / 0.13267 | 154.54 / 85.82 |
| EuroSAT CNN, 1000 clients | 1000 | 0.05 | 300 | 1.2243 / 0.8564 | 0.02449 / 0.01713 | 15.84 / 11.08 |
| FEMNIST, all writers | 3550 | 0.1 | 100 | 1.3867 / 0.9364 | 0.00391 / 0.00264 | 2.53 / 1.71 |

EuroSAT has 27,000 images, so 1000 clients would hold 27 each and the noise would still be 11-16 times the 1x level. FEMNIST
by writer (N = 3550 assumed; the exact writer count is to be read from the dataset) reaches 1.71-2.53 times the 1x level:
the range where our 48-writer FEMNIST design trained to 0.477 (1x) and 0.318 (2x) accuracy, though those runs used full
participation and are not directly comparable.

## Proposed design (FEMNIST, cross-device)

- Federation: all FEMNIST writers as clients, Poisson sampling q = 0.1 (secret sample), T = 100, 1 local epoch, clip 5,
  the 62-class GroupNorm CNN of v6 item 10; global DP at epsilon 8 and 4 (z = 0.9364, 1.3867); metric privacy tuned to
  match global DP's accuracy at each level (two to three z values each, bracketing as in A-3).
- Attack: v6's calibrated shadow-loss attacker on 32 candidate writers, 16 IN per replicate, complementary pairs, R = 32;
  each candidate takes part in about 10% of rounds, so the attacker is weaker; a vanilla gate (AUC at least 0.65) decides
  whether the comparison is informative.
- Rule: metric privacy minus global DP at matched accuracy, pair jackknife 97.5%, margin 0.03, the paper's verdicts.

## Cost (projection, to be replaced by a pilot)

The 48-writer FEMNIST runs took 252.5 s each with two at once (`research/cia_roadmap_v6/RESULTS_HANDOFF.md`, FEMNIST timing). The
proposed run has about 22 times as many client updates (355 x 100 against 32 x 50) at one fifth of the local epochs, so
about 4.4 times as long: roughly 18-19 min per run. Pilot (cap 4 GPU-h): 4 vanilla runs for the gate and accuracy, and 2
global-DP runs at epsilon 8. Main: 2 global-DP levels plus about 4 metric-privacy levels, R = 32, about 192 runs, roughly
60 GPU-h on the laptop GPU; a reduced design (epsilon 8 only, about 96 runs) is roughly 30 GPU-h.

## Risks

The vanilla attacker may fail the gate at q = 0.1 (then the setting cannot show a difference); the client-loading cost of
thousands of writers is unmeasured; metric privacy's d_t over a random cohort of 355 may behave differently from the
full-participation runs. These would be settled by the pilot before any main run.
