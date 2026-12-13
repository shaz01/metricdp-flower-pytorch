# ESCALATION (item 10, FEMNIST by writer): projected cost far above the stop rule

Written 2026-12-10 by Agent L. The queue was stopped by the agent under STATE.md's stop rule ("a projection above 1.25x the cap (37.5 GPU-h)"). Nothing else is blocked.

## Measurement

Vanilla replicates 0 and 16 (two shards in parallel, the planned layout) started 2026-12-10 19:21. Checkpoints for rounds 5, 10, 15, 20 and 25 of replicate 0 were written at 19:29, 19:36, 19:44, 19:51 and 19:59:
about 1.5 min per round, **about 76 min per run with two runs at a time, so about 38 min of GPU wall-clock per run**. GPU utilisation was 0-3% when checked: the run is bound by data loading and per-client Python work across 32 clients, not by the GPU.

## Projection

Stage A is 7 configurations x 32 replicates = 224 runs (vanilla, then global DP and metric privacy at 1x, 4x and 16x), plus up to 128 fill-in runs: 224 x 38 min = **about 142 GPU-h**
against a cap of 30 and a stop at 37.5. The v1.1 estimate (15-25 GPU-h) assumed per-run cost near EuroSAT's (0.26 GPU-h); FEMNIST measures about 0.63 GPU-h per run (2.4x) over a larger run count.

## What I did

Stopped the queue and killed the two unfinished vanilla runs after about 40 minutes of GPU time (about 0.7 GPU-h). Nothing from them is committed or analysed; no FEMNIST number appears in any paper, and
the attack paper keeps FEMNIST as not run (its limitations text).

## Options for the owner (each is a design change, so I did not start one)

1. **Shrink the design to fit 30 GPU-h:** the cap buys about 47 runs at the measured cost. For example 16 active clients and 25 rounds instead of 32 and 50 should be roughly 4-5x cheaper per run (unmeasured), which brings the full 224 runs to about 30-35 GPU-h; the experiment would then be a smaller FEMNIST setting than EuroSAT's, stated as such.
2. **Raise the cap** to about 145-150 GPU-h (more than all of the v6 GPU work so far; not recommended without a reason).
3. **Drop item 10** and keep "a natural feature-skew dataset is untested" as the papers' stated limitation.
4. **Try more parallel shards:** the GPU is idle during these runs, so more shards may cut wall-clock. The cap counts wall-clock GPU-h, so this changes the accounting, not the work per run. Not tried.

Recommendation: option 3 for the papers as they stand, and option 1 as an owner-approved follow-up if a natural-skew dataset is wanted.
