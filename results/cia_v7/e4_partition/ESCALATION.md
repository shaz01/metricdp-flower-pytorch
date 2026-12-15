# E4 escalation: check 1 failed, E4 stopped before the pilot (2026-12-15)

**Status: stopped by the pre-registered rule; owner decision needed. No layout-43 run exists.**

## What happened

Check 1 (STATE.md "Checks", written before any run) reran committed M2 run `gdp-r2x` replicate 0 with the new runner and
the default layout seed, then compared it with the committed run: "exact, else within 1e-4 with a note; a larger
difference stops E4 with ESCALATION.md". The rerun (laptop GPU, 2026-12-15 04:13-04:26) differs by up to 0.48 (surrogate
loss), 0.35 (shadow loss) and 0.024 (final accuracy: committed 0.724, rerun 0.748). By that rule E4 is stopped. Nothing
of E4's design was run, and no E4 leakage number exists.

## Why it most likely failed: the committed run is from another GPU, not the code change

- The committed run's metadata names another GPU (the compute server's), another Python patch version and the earlier
  code commit; the rerun is on the laptop GPU. Manifests (every run argument) are identical.
- Client membership and per-client example counts are identical in all 50 rounds, so the partition, the inclusion design
  and the sampling are the same. The difference is numerical from round 1 (training loss 4e-4 apart) and grows over 50
  rounds (9e-3 by round 50).
- This size of difference is a known, committed result: v6 Q1 found laptop runs differ from M2's compute-server runs on
  the same seeds by shadow-loss differences of 0.28-0.48 at the 11 checkpoints, while agreeing within 0.004 AUC and 0.002
  accuracy (`research/cia_roadmap_v6/RESULTS_HANDOFF.md`; the paper's Limitations, "Variation across hardware").
- So check 1 as written compared across machines with a same-machine threshold; it could not pass on the laptop. That is
  a design error in the pre-registration (mine), found by the check, not by E4 data.

## Diagnostic run after the failure (not an E4 run; GPU time counted in E4's hours)

`master`'s unmodified runner (detached worktree at the `master` commit of 2026-12-15) retrained the same run, `gdp-r2x`
replicate 0 with the default layout, on the laptop GPU (2026-12-15 04:31-04:45, 797 s). `compare_repro.py` against the
E4 branch's rerun: every logged series (test, shadow and surrogate loss and accuracy, final accuracy, training losses,
update norms before clipping and released update norms) has max abs difference 0. **PASS.**

So on one machine the E4 runner reproduces `master`'s runner exactly with the default layout: E4's code change does not
alter the default path. The difference to the committed run comes from the machine alone, as above.

GPU-hours: check 1 0.2217, diagnostic 0.2214, total 0.4431 (`~/cia-laptop/v7/e4_gpu_hours`).

## Options for the owner

1. **Amend check 1 to a same-machine check** (the diagnostic above is that check) and run E4 on the laptop as
   pre-registered (revised design: R = 32, target 0.740; pilot and cost projection first, cap 20 GPU-h). The
   comparison with the original partition then mixes machines, as the paper's every-round metric-privacy curve already
   does; the paper would say so.
2. **Run E4 on the compute server**, where M2 was trained, with check 1 unchanged.
3. **Drop E4**; the paper keeps "All EuroSAT designs share one label partition" in Limitations.

E4 GPU-hours used so far: 0.4431 (check 1 and the diagnostic), recorded in STATE.md.
