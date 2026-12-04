Package: Q7-0 noise-channel pilot, then Q7 matched accuracy (CIA roadmap v4, Agent L; design memo `research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md` on `docs/cia-v4-proposals`)
status: **closed by the owner 2026-12-04** (ROADMAP Section 10 decision 15, recorded on `feature/cia-v4-every-round`); Q7-0 "pilot passes", Q7 "no detectable difference"; not merged by Agent L
gate: "Metric privacy's blind noise-level attacker reaches top-decile AUC at least 0.65 at 8 active clients, and global DP's loss attacker (all candidates) is below 0.95." (memo Section 4, verbatim)
machine: CUDA laptop (GPU at 50 W)
cost: 96 runs (deviation 1); memo estimate 3-6 GPU-h for 48, so about 6-12 GPU-h; re-measured on the first runs
next: none
needs from others: none

## Hypothesis

In a federation of 8 active clients, metric privacy's noise level (set by the maximum pairwise client distance) moves
by several percent with the largest clients, so a blind observer of the released updates can tell whether a large
client took part (memo Section 2: top-decile oracle AUC 0.715-0.756 at 8 clients, estimated from 32-client runs).
If the pilot confirms the channel while the loss attacker is not saturated, a matched-accuracy test (Q7) can ask
whether metric privacy leaks more than global DP in small federations.

## Design

- EuroSAT, M2's regime (48 slots, label-Dirichlet 0.3, layout 42, 50 rounds, 5 local epochs, clip 5, equal weights),
  randomized inclusion, `design_seed = 2`, `R = 32` design, all replicates 0-31 (deviation 1, PROTOCOL.md Section 1:
  the memo's 16 cannot read the gate), every round logged
  (`--checkpoint-every 1`).
- **8 active clients:** `--in-count 8 --always-in-count 0`. The runner's block design puts 8 of the 32 candidates IN
  per replicate; each block of 4 replicates includes every candidate once, so each candidate is IN in 8 and OUT in 24
  (256 IN and 768 OUT trials).
- Configurations (96 runs): `q7-vanilla` (no noise), `q7-mp-r1x` (metric privacy, noise ratio 0.001546) and
  `q7-gdp-r1x` (global DP, noise ratio 0.001546), the 1x level of M2 and P3.
- **No private randomness is shared between worlds:** each replicate draws its own client and noise seeds from
  `(design_seed, j)`; a candidate's IN and OUT trials come from different replicates. Public randomness (layout,
  initial model, evaluation sets) is shared.
- No training code changes: the runner on `master` already has `--in-count`, `--always-in-count` and
  `--checkpoint-every`, and logs the released update norm, the parameter count and metric privacy's noise std.

## Attackers and metrics

- **Loss attacker:** the v2 calibrated attacker on the target's shadow-loss trajectory at all 51 checkpoints (gated)
  and at the standard 11 (reported).
- **Blind noise-level attacker (gated):** per round `sigma_hat_t = ||Delta_t|| / sqrt(D)` from the logged released
  update norm and parameter count; the feature is its mean over rounds 1-50 (A2's primary feature), given to every
  candidate in the run and scored by the same calibrated attacker. A collapsed round counts as norm 0 (A2's
  amendment). One dimension, because the attacker's pooled direction cancels on a 50-round run-level vector
  (PROTOCOL.md Section 2; the vector is reported as a sensitivity check).
- **Reported, not gated:** oracle noise attacker on metric privacy's logged noise std (round mean); combined attacker
  (sum of the loss and blind-noise calibrated scores); the same blind feature on
  global DP (its update-size effect); accuracy and lowest-client accuracy.
- AUC over all candidates and over the 5 top-decile candidates; TPR at 1% and 5% FPR; intervals by P3's
  leave-one-block-out jackknife (8 blocks of 4 replicates, 97.5%, t with 7 df), wide at this size and reported only.
  The gate reads point estimates.

## Gate (verbatim, memo Section 4)

"Metric privacy's blind noise-level attacker reaches top-decile AUC at least 0.65 at 8 active clients, and global
DP's loss attacker (all candidates) is below 0.95."
- First condition fails: "no channel at 8 clients"; the direction closes.
- Second condition fails: "saturated"; a 16-client pilot would be the only alternative and needs a new decision.
- Both hold: "pilot passes"; Q7 (matched accuracy) needs a new owner decision.
- Operational reading (fixed here, before any run): "global DP's loss attacker" is the 51-checkpoint calibrated
  attacker, all candidates, point estimate; both conditions read on point estimates. No target is untestable in the
  pilot (no matched-accuracy statistic).

## Reproduce first

Before any new number, `analyze.py` recomputes P3's 8-IN follow-up (`p3-gdp-r2x-in8`, 24 active) with P3's own
`in_count_summary`: all-candidate AUC 0.694 [0.647, 0.742] (`results/cia_v3/robustness/analysis_follow_up.json`), to 3
decimals, and stops otherwise.

## Files

| Path | Content |
|---|---|
| `results/cia_v4/noise_channel/` | STATE, PROTOCOL, `analyze.py`, `tests/`, `analysis.json`, FINDINGS, run folders in `results/` (complete, manifest, measurements, provenance, run JSON) |
| `reports/cia_v4_q7_0_noise_channel.md` | report, after the gate |
| Local only (`~/cia-laptop/`) | worker script, unit list, logs |

## Q7 (decision 14; PROTOCOL.md Section 6)

- **Hypothesis:** at 8 active clients metric privacy leaks more than global DP at matched accuracy, because its noise
  level adds a channel global DP lacks.
- **Design:** the pilot's design (8 active, design seed 2, `R = 32`, every round), global DP at 1x/2x/4x/8x and metric
  privacy at 1x/2x/4x; the pilot's 1x runs are reused; 160 new runs. Targets from accuracies only (thirds of the
  curves' overlap). **No private randomness is shared between worlds** (seeds per replicate; IN and OUT trials from
  different replicates).
- **Attackers and metrics:** gated attacker combined (calibrated loss at 51 checkpoints plus calibrated blind noise or
  update size), the same for both mechanisms; loss-only, noise-only and top decile reported; A1's matched statistic with
  the leave-one-block-out jackknife at 97.5% and the two-way bootstrap; `d'` ratio; lowest-client accuracy.
- **Gate (verbatim):** "at one testable target, the all-candidate difference is at least +0.03 with its interval
  above 0" ("metric privacy leaks more than global DP in small federations"); "the interval lies within +-0.03 at both
  targets" ("equivalent"); otherwise "no detectable difference". A target outside a leave-one-block-out curve is not
  testable. **Interim futility check** (owner's request, fixed before any run): after the 2x levels, stop if the
  1x-2x estimate is below +0.01.
- **Files:** as above, plus `interim_analysis.json`, `q7_analysis.json`; report Section 8.

## Log

| Time | Entry |
|---|---|
| 2026-12-03 11:12 | Opened (decision 13). PROTOCOL.md, `analyze.py`, tests. Reproduce-first holds: P3's `p3-gdp-r2x-in8` 0.694 [0.647, 0.742] to 3 decimals. **Before any run, two design fixes found by the unit tests:** (1) the gated noise feature is the round mean of `sigma_hat` (the pooled direction cancels on the 50-round vector: planted channel 0.43); (2) deviation 1, all 32 replicates (96 runs): at 16 the attacker recovers 0.606 of a planted channel with a null spread of 0.522 +- 0.087; at 32, 0.719 and 0.498 +- 0.071. Gate unchanged. |
| 2026-12-03 11:14 | Smoke run (2 rounds, metric privacy, replicate 2, outside the results folder): 8 active, all logged fields present (released norm, parameter count, noise std, collapse flag, per-client accuracy). 96 runs launched in tmux `q7` (local `~/cia-laptop/q7-worker.sh`, `units-q7.txt`; order metric privacy, global DP, vanilla), two at once (GPU at 100% and 50 W with two); `q7-after.sh` runs `analyze.py` after the 96th. |
| 2026-12-03 11:20 | First run complete in 389 s (two at once): 96 runs take about 5.2 h, done about 16:30. Replicate 0 of `q7-mp-r1x`: 50 rounds, no collapsed round, blind `sigma_hat` within 1.2% of the logged noise std on average (noise-to-signal ratio at least 3.25), final accuracy 0.664. |
| 2026-12-03 11:45 | 6 of 96 complete, 0 failures. Steady state about 500 s per run with two at once (the first run, 389 s, was alone for its first 75 s); GPU at 100%, 50 W, 64 C. New estimate: done about 18:00. |
| 2026-12-03 17:47 | 96 runs complete (17:46; 0 failures; median 488 s per run, two at once; 13.0 h summed run time). Queued analysis ran; reproduce-first holds (0.694). **Gate: pilot passes.** Metric privacy blind noise, top decile 0.669 [0.461, 0.877] (at least 0.65); global DP loss (51), all candidates 0.780 [0.760, 0.800] (below 0.95). Reported: blind equals oracle (0.581 / 0.669 against 0.582 / 0.668); global DP update size 0.609 / 0.589; combined minus loss on metric privacy +0.002 / +0.021; top-decile noise shifts +0.71, -4.18, -3.37, +3.24, +0.93%. FINDINGS.md; report `reports/cia_v4_q7_0_noise_channel.md`. |
| 2026-12-03 23:20 | **Q7 opened** (decision 14). PROTOCOL.md Section 6 (levels, accuracy-only target rule, block-jackknife matched statistic, gate) and Section 6.5 (interim futility check, at the owner's request in chat: "if we dont have good results in mid training we can stop") fixed before any Q7 run. `analyze.py interim` / `q7`; 15 tests pass. Reproduce-first holds: P3 8-IN 0.694 and Q7-0's gate statistics 0.669 / 0.780 to 3 decimals. |
| 2026-12-04 03:26 | Phase 1 complete (64 runs). Interim target 0.704 **not testable** (top of metric privacy's range, outside some leave-one-block-out curves): continue, by Section 6.5. Point estimate -0.006. Phase 2 workers started by `q7b-after.sh`. |
| 2026-12-04 10:01 | Phase 2 complete (10:00; 160 Q7 runs, 0 failures; median 491 s per run with two at once; 21.7 h summed run time). Reproduce-first holds. Targets 0.614 and 0.660, both testable. **Gate: no detectable difference** (combined +0.012 [-0.029, +0.053] and +0.000 [-0.039, +0.039]). Loss-only equivalent within +-0.03 at both targets (+0.009 [-0.004, +0.023], +0.007 [-0.008, +0.022]). Noise-only top decile +0.117 / +0.096 with intervals spanning 0. FINDINGS.md; report Section 8. |
| 2026-12-04 12:15 | **Closed by the owner** (decision 15); the noise-channel direction closes. |
