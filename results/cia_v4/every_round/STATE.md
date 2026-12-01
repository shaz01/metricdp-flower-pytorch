Package: Q1, every-round global DP leg (CIA roadmap v4, Agent L; direction G1)
status: **closed by the owner 2026-12-01** (ROADMAP Section 10 decision 4); not merged by Agent L
gate: G-Q1 0.740 **equivalent at every round** (+0.008 [-0.010, +0.027]); 0.660 **different** (+0.015 [+0.000, +0.030]); FINDINGS.md
protocol: results/cia_v4/every_round/PROTOCOL.md (fixed before any run)
machine: CUDA laptop (owner's Legion, `results/cia_v4/MACHINE.md`)
cost: about 34.3 GPU-h occupancy at 50 W (cap waived by the owner, ROADMAP Section 10 decision 3); `monitor/SUMMARY.md`
next: none in Q1; the every-round A-3 row goes into Q2 (`feature/cia-v4-paper`)
needs from others: none

Roadmap: `research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q1), Sections 1, 2 and 10. Branch `feature/cia-v4-every-round`
from `master` 5c09e843. Sparse worktree `../metricdp-pytorch-feature-cia-v4-every-round`.

## Hypothesis

A-3 (metric privacy leaks like global DP at matched accuracy) was measured with the 11-checkpoint attacker. Z2 showed
that the 51-checkpoint attacker raises metric privacy's AUC by +0.025 / +0.041. Hypothesis: global DP gains about as
much from the every-round view, so metric privacy minus global DP at 0.740 and 0.660 stays inside +-0.03 with the
51-checkpoint attacker. The alternative (the difference leaves +-0.03) would mean metric privacy's data-dependent noise
leaves a per-round trace that global DP's fixed noise does not, and the A-3 text changes.

## Design

EuroSAT in M2's regime (48 slots, label-Dirichlet 0.3, layout seed 42, 50 rounds, 5 local epochs, clip 5, equal
weights), randomized inclusion with `R = 32`, `design_seed = 2`: 32 fixed candidates, 16 IN per replicate, each IN in
half of the replicates, 16 non-candidate slots always in (32 active). Shadow losses at every round
(`--checkpoint-every 1`).

| Config | Mechanism | `r` | Runs | Source |
|---|---|---|---|---|
| `q1-gdp-r1x` | global DP | 0.001546 | 32 | new |
| `q1-gdp-r2x` | global DP | 0.003092 | 32 | new |
| `q1-gdp-r4x` | global DP | 0.006184 | 32 | new |
| `q1-mp-r4x` | metric privacy | 0.006184 | 32 | new |
| `p3-mp-r1x`, `p3-mp-r2x` | metric privacy | 0.001546, 0.003092 | 64 | committed (P3, every round) |
| `q1-gdp-r8x` (declared extension, conditional) | global DP | 0.012368 | 32 | only if PROTOCOL.md Section 3 triggers it |

**No private randomness is shared between worlds.** Each replicate draws its own `client_seed` and `noise_seed` from
`(design_seed, replicate)`, so a candidate's IN trials and OUT trials come from different replicates with independent
server noise, client seeds and inclusion of the other candidates. Only public randomness (layout, initial model, test
split, shadow samples) is shared. The same replicate of two configurations shares seeds, which is allowed across
configurations and makes the differences paired (as in M2, A1 and P3).

## Attackers and metrics

- **Gated attacker:** the v2 calibrated attacker (per-candidate Gaussian likelihood ratio, leave-one-replicate-out,
  balanced references) on the 51-checkpoint shadow-loss trajectory, for both mechanisms.
- **Alongside, same runs:** the 11-checkpoint calibrated attacker (rounds 0, 5, ..., 50) for both mechanisms.
- Blind and schedule-aware attackers do not apply: both mechanisms use full participation, so there is no schedule.
- **Metrics:** all-candidate AUC with pair-jackknife 97.5% intervals; top-decile AUC; TPR at 1% and 5% FPR (reported,
  not gated; about 512 OUT trials per configuration); A1's matched statistic at 0.740 and 0.660 (pair jackknife at
  97.5%, two-way bootstrap alongside); the matched difference also as a `d'` ratio, `d' = sqrt(2) Phi^-1(AUC)`;
  intervals near AUC 1 by a pair bootstrap clipped to [0, 1] if any AUC exceeds 0.95; lowest-client accuracy at the
  targets; per-mechanism every-round gain (51 minus 11 checkpoints, paired).
- **Reproduce first:** P3's metric privacy 1x at 11 checkpoints, AUC 0.706, and Z2's +0.025 [-0.000, 0.051] at 51
  checkpoints, both to 3 decimals, before any new number.

## Gate

**G-Q1** (ROADMAP v4 Section 3, verbatim): "At each bracketed target, metric privacy minus global DP inside +-0.03 by
the pair jackknife at 97.5% is "equivalent at every round". Outside it, the A-3 text changes. Either outcome goes into
the paper; a target outside a curve's range is "not testable"."

Operational reading (PROTOCOL.md Section 4): "inside +-0.03" means the whole 97.5% interval lies in [-0.03, +0.03].
Otherwise the target is reported as "no detectable difference" (interval contains 0) or "different" (interval excludes
0), and either way the A-3 text changes at that target. **Untestable targets:** a target outside either curve's range,
or one that a leave-one-pair-out curve cannot reach, is "not testable"; it is reported as such, counts as neither
equivalent nor different, and never as a pass.

## Files

| File | Change |
|---|---|
| `results/cia_v4/MACHINE.md` | setup record |
| `results/cia_v4/every_round/` | STATE, PROTOCOL, `analyze.py` with `tests/`, `results/` (run folders), `analysis.json`, `monitor/` logs summary, FINDINGS after the gate |
| `STATUS.md` | Active work and Currently running rows |

The runner (`results/cia_v2/randomized_inclusion/runner.py`) is used unchanged; Q1 needs no shared-code change.

## Log

| When | What |
|---|---|
| 2026-11-30 | Setup checks pass (`results/cia_v4/MACHINE.md`). STATE and PROTOCOL written before any Q1 run. |
| 2026-11-30 01:49 | First cost-run attempt failed before training: Ray 2.55 read the Intel NPU (`/dev/accel0`) as a TPU and reported no GPU ("ActorPool is empty"). Fix, environment only: `TPU_VISIBLE_CHIPS=` (empty) for every GPU run (`results/cia_v4/MACHINE.md`). A 1-round smoke run outside `results/` passed. |
| 2026-11-30 02:10 | **Cost run** `q1-gdp-r1x` replicate 0 complete (a regular run of the design): 854 s training + 34 s evaluation, 14.9 min wall; peak VRAM 3.1 GB, peak RSS 1.9 GB, GPU 100% busy, peak 75 C. Rounds 1-36 ran at the 50 W power cap (platform profile `balanced`), the rest after the owner enabled `nvidia-powerd` (limit 80-108 W depending on the profile), so the time is mixed. Single-run projection: 128 x 0.248 h = **31.7 GPU-h, above the 26.25 escalation line**. Q1 continues only if the measured throughput of concurrent workers at the raised power limit brings it to at most 26.25 (PROTOCOL.md Section 6). **Determinism check (reported):** not bit-identical to M2's `gdp-r1x` replicate 0 on this GPU (largest shadow-loss difference at the 11 checkpoints 0.118; final accuracy 0.8007 against 0.7993); A1/P3's bit-identical reproduction held on the compute server only, so Q1's global-DP runs are new draws, as the design assumes. Q1 reproduce-first holds: P3 metric privacy 1x AUC 0.706, Z2 +0.025 [-0.000, 0.051]. |
| 2026-11-30 10:48 | Session resumed. Two workers started (`~/cia-laptop/q1-worker.sh`, local; GPU limit 65-80 W, profile `balanced`). First pair (`q1-gdp-r4x` replicates 0 and 1): 1,311 s and 1,344 s with both running at once, i.e. about 11 min of GPU occupancy per run (projection about 23.5 GPU-h at that power); peak 77 C. |
| 2026-11-30 11:11 | The owner disabled `nvidia-powerd` for laptop temperature (limit back to 50 W) and asked for long runs in tmux. Workers stopped cleanly after their runs (STOP file) and were relaunched in tmux session `q1` (windows `monitor`, `w1`, `w2`) at 50 W. 3 of 128 runs complete. The projection is re-measured on the first pair at 50 W; above 26.25 GPU-h, Q1 stops with ESCALATION.md. |
| 2026-11-30 11:25 | **Owner decision (ROADMAP Section 10 decision 3):** GPU-hour caps do not stop Q1; run every job to completion. PROTOCOL.md Section 3's cost condition on the extension and Section 6's escalation on cost no longer apply; the accuracy-only trigger for `q1-gdp-r8x` still decides whether it runs. |
| 2026-11-30 18:45 | **Extension trigger (PROTOCOL.md Section 3, accuracies only; no attack score read).** All 32 `q1-gdp-r4x` runs complete (37 of 128 runs overall). `analyze.py trigger`: `q1-gdp-r4x` mean final accuracy 0.6616 over the full design; over the 16 leave-one-pair-out subsets 0.6595-0.6663, above 0.660 in 13 of 16. The lower global-DP levels (1x, 2x; higher accuracy, still running) can only raise each range's upper end, so 0.660 lies outside at least 13 subset ranges whatever they give. `extension_needed: true`. The cost condition no longer applies (decision 3), so **`q1-gdp-r8x` (32 runs, noise ratio 0.012368) is added**: the workers stopped at their next run boundary (STOP file) and were relaunched with the extended unit list (local `~/cia-laptop/units-r8x.txt`; `q1-gdp-r8x` last). Total 160 runs. |
| 2026-12-01 21:50 | **All 160 runs complete** (20:52; 0 failures; `monitor/SUMMARY.md`). `analyze.py`: reproduce-first holds (0.706; +0.025 [-0.000, 0.051]). **G-Q1, 51-checkpoint attacker, MP minus GDP:** at 0.740 +0.008 [-0.010, +0.027], **equivalent at every round**; at 0.660 +0.015 [+0.0003, +0.0303], **different** (interval excludes 0 and leaves +-0.03 at its upper end, both by under 0.001; two-way bootstrap [-0.010, +0.042]; 11-checkpoint statistic on the same runs +0.010 [-0.023, +0.043]). Both targets testable (GDP curve 0.542-0.785 with `q1-gdp-r8x`). `FINDINGS.md` written. Q1 stops and waits for the owner. |
| 2026-12-01 22:30 | **Closed by the owner** (decision 4) with the A-3 text in the report; no further replicates. Report `reports/cia_v4_q1_every_round.md`. |
