# Agent P state log (paper strengthening, v7)

Plan: `STRENGTHENING.md`. Branch for paper edits: `docs/cia-paper-supervisor`. Experiments: `feature/cia-v7-<name>` from
`master`, pre-registered in `results/cia_v7/<name>/STATE.md` before any run. Background logs: `~/cia-laptop/v7/logs`.

## Package status

| Package | Status | Notes |
|---|---|---|
| P1 original code, d_t on unclipped models? | done 2026-12-14 | yes: `aggregate_fit` measures d_t before clipping (commit 90cda03); Section 8.1 |
| P2 attacker specification | done 2026-12-14 | Section 3 Attacker paragraph from `audit_attacks.py` 20-94 |
| P3 TPR at 5% FPR | done 2026-12-14 | Table 2 column (11 cells; 4 new in `reports/cia_v7_p3_tpr.md`), EuroSAT attack table column; 1% FPR stated as uninterpreted. Finding: 6-client head at 0.619 TPR diff +0.052 [+0.026, +0.077] (MP leaks more) |
| P4 Gaussian equal-leakage proposition | done 2026-12-14 | Proposition `prop:equal` + proof in Section 4 (assumptions A1-A3; exact ratio and second-order expansion) |
| P5 read Zheng 2023, Aerni 2024, Andrew 2023 | done 2026-12-14 | Zheng is record-level (corrected); Aerni "propose"; Andrew: our audit is a variant; bib fixed |
| P6 formal mu/epsilon table | done | reports/cia_v7_p6_formal_privacy.md (148 rows, 77 with a formal number; cross-check reproduces Appendix A); appendix Table tab:formal; subsampled CNN rows z<0.2 not computed (PLD infeasible), marked |
| E1 3-client count hidden, ~140 pairs (cap 15 GPU-h) | pre-registered (967b89bb0), code e212df24d; repro+pilots running | |
| E2 repair (b) at matched accuracy (cap 15) | done (reduced design: head only) | 192 CPU runs, 0.033 CPU-h; primary cells inconclusive, attack effect on median equivalent to 0; reports/cia_v7_e2_repair_b.md; branch feature/cia-v7-e2-repair-b |
| E3 per-client exclusion filter (cap 8) | not started | |
| E4 second EuroSAT partition (cap 20) | not started | |
| P7 restructure | not started | after tier 2 |
| Final Gemini reading, OWNER_SUMMARY | not started | |

## GPU-hours used (laptop GPU)

| Experiment | Pilot | Main | Total | Cap |
|---|---|---|---|---|
| E1 | 0 | 0 | 0 | 15 |
| E2 | 0 | 0 | 0 | 15 |
| E3 | 0 | 0 | 0 | 8 |
| E4 | 0 | 0 | 0 | 20 |

## Running now

E1 repro check (pair 43 gDP 0.024 OUT) then pilot1 (pair 44, sequential) and pilot2 (pair 45, 2 concurrent), started 2026-12-14 14:18 via `~/cia-laptop/v7/e1_chain_pilot.sh`; log `~/cia-laptop/v7/logs/e1_queue.log`.

## Decisions and log

- 2026-12-14: session start. Gemini quota at start: weekly 48%, five-hour 33%; use Gemini sparingly until the five-hour
  window resets. GPU idle. Order: tier 1 text work runs on CPU while tier-2 GPU jobs run in the background, so E1 is
  pre-registered and launched early; tier-2 experiments still start in the order E1-E4.
- AGENTS.md overrides the harness's commit-trailer reminder: no Co-Authored-By trailer on any commit.
- 2026-12-14: E1 reproduction check passed (pair 43 gDP 0.024 OUT retrained: max abs difference 0 on every logged
  quantity); pilot1 started 14:21.
- 2026-12-14: E2 takes its stated reduced design (frozen head only) because the CNN arm is projected over the cap from
  committed cost, before any E2 run; it runs on CPU alongside E1 (GPU), which respects one GPU job at a time.
- 2026-12-14: P3 finding: the 6-client head at 0.619 has TPR at 5% FPR difference +0.052 [+0.026, +0.077] (metric
  privacy leaks more), reported in Section 4; on the EuroSAT CNN the attack does not raise TPR at 5% FPR.
- 2026-12-14: E2 done; paper repair (b) paragraph reports the four primary cells and the pmedinf-pmed cells.
- 2026-12-14: P6 done. Spot-checked: sqrt(50)/0.049472 = 142.93; GDP mu 2 at delta 1e-5 gives epsilon 10.0. Effective mu of metric privacy (descriptive) is below global DP's on EuroSAT/FEMNIST, above on CIFAR-10 and on the 480-pseudo-client head.
