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
| E1 3-client count hidden, ~140 pairs (cap 15 GPU-h) | done: 84 pairs (reduced design, largest within cap), +0.013 [-0.040, +0.066] inconclusive; branch commit 0db3d5ee6; report `reports/cia_v7_e1_three_client.md`; paper Section 5, abstract, contribution, limitations, conclusion updated | |
| E2 repair (b) at matched accuracy (cap 15) | done (reduced design: head only) | 192 CPU runs, 0.033 CPU-h; primary cells inconclusive, attack effect on median equivalent to 0; reports/cia_v7_e2_repair_b.md; branch feature/cia-v7-e2-repair-b |
| E3 per-client exclusion filter (cap 8, CPU) | done (9503d055c on its branch): stops lambda 10 at n >= 12, not n = 6; sub-threshold oracle leaks more at mu 2 (+0.082 to +0.138); paper Sec. stealth + App. E + Limitations updated; CNN follow-up not run (owner decision 2026-12-15; in Limitations) | |
| T3 tier 3 one-page design | written: `results/cia_v7/tier3_design.md` (FEMNIST cross-device, epsilon 4-8; projection about 60 GPU-h, reduced about 30) | |
| E4 second EuroSAT partition (cap: 58 GPU-h programme budget, 44.11 for E4) | **running since 2026-12-15 18:07** | Owner amended check 1 to a same-machine check (already passed, difference 0); amendment committed before any layout-43 run (09eadf821). Pilot 1563 s per pair; projection 35.65 GPU-h (160 runs), 42.60 (192 runs, with metric privacy 4x last). No result read yet |
| P7 restructure | moves, summary figure, canary and 3-client appendices done (main text ends p. 16); E-results added as they come | after tier 2 |
| Final Gemini reading, OWNER_SUMMARY | final reading (xhigh, after E1) done 2026-12-15: 23 findings checked, 17 applied, 6 partly (NOTES.md); main text now ends p. 17 | OWNER_SUMMARY after E4 escalation is filed |

## GPU-hours used (laptop GPU)

| Experiment | Pilot | Main | Total | Cap |
|---|---|---|---|---|
| E1 | 0.80 | 13.09 | 13.89 | 15 |
| E2 | 0 (CPU 0.003) | 0 (CPU 0.033) | 0 | 15 |
| E3 | 0 (CPU 0.004) | 0 (CPU 0.52) | 0 | 8 (CPU) |
| E4 | 0.92 (check 1 0.22, diagnostic 0.22, failed attempt 0.04, pilot 0.43) | running | 0.92 before the main runs | 44.11 |

## Running now

- E4 main queue on the CUDA laptop, 2 processes x 4 client workers, from 2026-12-15 18:07: global DP 2x, metric privacy 1x,
  metric privacy 2x, global DP 1x, global DP 4x (158 runs left, about 34 h). Log `~/cia-laptop/v7/logs/e4_queue.log`; stop with
  `touch ~/cia-laptop/v7/STOP_E4`; a restart of the same command skips finished runs.
- When it ends: check from accuracy alone that 0.740 is bracketed; then a replacement level if needed, else metric privacy
  4x; then `analyze_e4.py`, commit the runs on the E4 branch. No final report (owner decision).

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
- 2026-12-14: E3 code committed (default path bit-identical; committed mp/mpinf10 reproduced exactly); clarifications fixed before data in its STATE.md; pilot projects 2.77 h, so the full design runs.
- 2026-12-14: E4 pre-registered: layout seed 43, global DP 1x/2x/4x/8x and metric privacy 1x/2x/4x, R = 16 (reduced from 32 for the 20 GPU-h cap), A1's analysis unchanged.
- 2026-12-14: P7 part 1 (started while E1 holds the GPU; experiment results are added to the restructured text as they
  arrive): the defense survey (incl. LSMA, label-mix share, the two checks), dose-response/federation size/3-client,
  stealth and the filter, the two proofs and the schedule-inference paragraph moved verbatim to Appendices B-E; main text
  keeps short summaries with pointers. Main text now ends on page 16 (was 19). No result dropped.
- 2026-12-14: check_numbers.py now also strips `p{<n>cm}` column widths (layout, like `width=`). The P6 table's widths
  2.9 and 6.2 were matched as decimals; the P6 commit's check had run before the column change. Control still exits 1.
- 2026-12-14: P7 summary figure (`make_summary_figure.py`, values read from the committed JSONs and asserted against Table tab:a3; 9 rows) added to Section 4.
- 2026-12-14 15:07: E1 main and E3 main launched. E3 uses 8 workers (not 10 as its log said) to leave CPU for E1.
- 2026-12-14 16:03: E3 done (0.52 CPU-h, 0 failures). Report `reports/cia_v7_e3_exclusion.md` added to SOURCES; paper updated (main-text stealth summary, Appendix E paragraph "Excluding only the flagged client", Limitations). Number check 411 decimals, 0 missing, 31 sources; control rc 1; latexmk rc 0 (26 pages).
- 2026-12-14: P7 continued: canary audit details moved to Appendix F (main text keeps a 5-line summary); main text still ends on p. 17 (Conclusion), appendices from p. 20. Section 5's 3-client detail (Fig. a7, Table a7, two paragraphs) is the next candidate to move, after E1 updates that section. Checks: 411 decimals, 0 missing; control rc 1; latexmk rc 0.
- 2026-12-14: Interim Gemini reading (gemini-4-neon-high, in-project AI reading, not peer review) of main.tex: 24 findings checked against the sources; 19 accepted, 4 partly accepted, 1 not applied (NOTES.md). Number check 413 decimals, 0 missing; control exit 1; latexmk clean; 27 pages. STATUS.md running table: E3 row removed (done 16:03).
- 2026-12-14: P7: Section 5's 3-client detail (Fig. a7, Table a7, 'Why DP raises the AUC' and 'The paper's statistic') moved to new Appendix D (app:threeclient); main text keeps a 6-line summary. Main text now ends p. 16 (Conclusion), appendices from p. 20. Checks: 413 decimals, 0 missing; control exit 1; latexmk clean.
- 2026-12-15 04:12: E1 done, 13.89 GPU-h (cap 15), 84 pairs, no failures; P = 44 reproduces item 16. Primary +0.013 [-0.040, +0.066], inconclusive (pooled +0.016 [-0.035, +0.067]). Report added to SOURCES. Paper: tab:a7m, the a7fd paragraph's 84-pair AUCs, abstract, contribution 2, limitations, conclusion. Number check 415 decimals, 0 missing, 32 sources; control exit 1; latexmk clean (pre-existing 2.6pt overfull); 27 pages. The E4 chain's GPU-free check matched its own launching shell; it was fixed and relaunched at 04:13, so E4 started right after E1.
- 2026-12-15: final Gemini reading (gemini-4-neon-xhigh, plan mode; paper plus E1-E3 reports) checked finding by finding and applied (NOTES.md): proposition precision, E1 noise-level AUCs in Section 5 and Table 5, private-median CNN levels in Table 9, oracle results marked fixed-multiplier and outside T-C, verdict wording made consistent. check_numbers 426/0 missing, control rc 1, latexmk clean, 27 pages.
- 2026-12-15: E4 check 1 failed (cross-machine: committed run from the compute server's GPU); stopped by its rule. Diagnostic with master's unmodified runner on the laptop reproduced the E4 rerun exactly, so the code is not the cause. Escalated (ESCALATION.md, commit 4673d67a0); temporary master worktree removed. Remaining step: OWNER_SUMMARY.md, then stop.
- 2026-12-15, owner decisions: amend E4's check 1 and run E4 on the laptop within the 58 GPU-h budget; do not extend E1; do
  not run E3's CNN follow-up; headline "no detectable advantage" with the interval; close the final reading's three gaps. No merge, no
  final report. Paper part done (2bce7ce2f, details in NOTES.md): the 97.5% level has a rationale (v2 simulation); the
  19-of-20 sentence in Appendix D was wrong as a general statement and is corrected.
- 2026-12-16 ~23:20, owner request (laptop needed): E4 paused. Stopped tmux `cia-paper` (Agent P), the queue scripts and both runners; GPU idle, no restart hook (no watchdog or cron). 139 of 160 units finished: gdp-r2x, mp-r1x, mp-r2x, gdp-r1x at 32 replicates, gdp-r4x replicates 0-10; replicates 11 and 12 were cut off and will rerun from scratch. E4 GPU-hours used 29.71 of the 44.11 cap; no failures. No E4 result analysed; the paper is unchanged. Resume: `e4_queue.sh main 2 gdp-r2x mp-r1x mp-r2x gdp-r1x gdp-r4x` skips finished runs (about 21 units, 4-5 h wall), then the metric privacy 4x or replacement level, then restart Agent P (`start-agent-P.sh`).
