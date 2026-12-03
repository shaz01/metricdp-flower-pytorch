Package: Q2, paper tables and figures (CIA roadmap v4, Agent L in Agent F's role; direction G1; R1 part 2)
status: tables built, report written (`reports/cia_v4_paper_tables.md`, decision 10), figures made 2026-12-03 (`figures.py`, report Section 8); the owner closes Q2
gate: none (ROADMAP Section 3: Q2 produces `reports/cia_v4_paper_tables.md` and the figures; the owner closes it)
machine: CUDA laptop, CPU only
cost: CPU minutes
next: the owner's review of the report and figures
needs from others: none

Roadmap: `research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q2), measurement standard v4 (Section 2) items 2-4 and 7.
Branch `feature/cia-v4-paper` from `master` 5c09e843. Sparse worktree `../metricdp-pytorch-feature-cia-v4-paper`.

## Scope

Rebuild every gated matched-accuracy number of the paper from committed scores only, and add standard v4's items:
- TPR at 1% and 5% FPR with pair-jackknife intervals, per configuration and as matched differences at the targets
  (1% FPR reported, not gated: about 512 OUT trials per configuration);
- the `d'` ratio `d'(mechanism) / d'(reference)` at each target, `d' = sqrt(2) Phi^-1(AUC)`;
- intervals near AUC = 1 by a pair bootstrap clipped to [0, 1] (A-7; any configuration above 0.95).

Comparisons (each with the attacker and threat model named):
- A-3: metric privacy - global DP on EuroSAT (A1; 11 checkpoints), CIFAR-10 (P2), frozen head at 48 and 480 clients
  (P5); private median - global DP (A1); EuroSAT every round (Q1: 51 checkpoints for both, gated, and 11 on Q1's runs).
- D-3: subsampling `q` 0.25 and 0.5 - global DP (B1).
- D-4: composite - metric privacy on EuroSAT (C1 standard; P3 every-round schedule-aware, T-B; Z1's best blind, T-A),
  on CIFAR-10 (P2 standard and sampling-aware); frozen-head subsampling - global DP and metric privacy (P5, standard
  and schedule-aware).
- A-7: the paper's 3-client setting (P1), calibrated AUC per configuration with the clipped pair bootstrap next to the
  published normal intervals.
- A-2: M2's global-DP levels with TPR intervals.

**Reproduce first:** every recomputed matched difference must equal its committed estimate and 97.5% interval to 3
decimals (the published values in each package's `analysis.json`) before any new column is reported; a mismatch stops
the builder.

No private randomness is shared between worlds in any of these designs (each package's STATE states it); Q2 runs no
training.

## Files

| File | Change |
|---|---|
| `results/cia_v4/paper/` | STATE, `build_tables.py`, `tests/`, `tables/*.csv`, `analysis.json`, figures |
| `reports/cia_v4_paper_tables.md` | the tables report (when the owner asks; final after Q1) |

## Log

| When | What |
|---|---|
| 2026-11-30 | STATE written before any code. |
| 2026-11-30 12:00 | `build_tables.py` and 2 tests (the generalized statistic equals `rz.matched` on AUC; clipped bootstrap in [0, 1]). Run in tmux `q2`: **all 44 matched comparisons reproduce their committed estimate and 97.5% interval to 3 decimals** (EuroSAT A1, B1, C1, P3 every-round and Z1 blind; CIFAR-10 P2, 0.319 not testable as committed; frozen head P5 at 48 and 480 clients); A-7's five calibrated AUCs and A-2's six M2 AUCs reproduce too. Outputs `tables/matched_v4.csv` (with `d'` ratios and matched TPR at 1%/5% FPR, pair jackknife), `tables/a7_clipped.csv`, `tables/a2_levels_v4.csv`. A-7 clipped pair bootstrap (95%): global DP `z = 0.024` [0.930, 1.000] (published normal [0.927, 1.018]), metric privacy [0.955, 1.000] ([0.956, 1.014]). **Reading rule for the report:** the `d'` ratio is unstable when the reference AUC is near 0.5 (frozen head at 480 clients: reference 0.50-0.53, ratios up to 51); it is quoted only where the reference AUC is at least 0.55. TPR-at-1%-FPR jackknife intervals are very wide near the AUC ceiling (CIFAR-10 A-3: [-1.03, +0.96]); reported, not interpreted. |
| 2026-12-01 22:30 | Q1 closed (ROADMAP decision 4); `feature/cia-v4-every-round` merged into this branch for its runs. `every_round_a3()` adds 4 A-3 rows (EuroSAT, metric privacy - global DP at 0.740 and 0.660; 51 checkpoints for both mechanisms, and 11 on Q1's runs), each reproducing Q1's committed `analysis.json` to 3 decimals: +0.008 [-0.010, +0.027] and +0.015 [+0.000, +0.030] (51), +0.002 [-0.018, +0.022] and +0.010 [-0.023, +0.043] (11). The 38 earlier rows are unchanged. **Correction to the 12:00 entry:** the matched table had 38 rows (37 reproduced, 1 not testable as committed), not 44; it now has 42 (41 reproduced, 1 not testable). 2 tests pass. |
| 2026-12-02 17:03 | Report `reports/cia_v4_paper_tables.md` written at the owner's request (decision 10): measurement standard v4, reproduction status, A-3 (EuroSAT 11 and every round, CIFAR-10, frozen head at 48 and 480 clients), D-3, D-4 (EuroSAT T-A/T-B, CIFAR-10, frozen head), A-7 with clipped intervals, A-2 levels; every number from the committed tables. Figures still to do. |
| 2026-12-03 10:48 | Figures made (`figures.py`; matplotlib via `uv run --with`, not added to the project): A-3 curves at 11 and 51 checkpoints from Q1's `analysis.json`, D-4 T-A/T-B contrast from `tables/matched_v4.csv` (EuroSAT 0.740, CIFAR-10 0.547, frozen head 0.843 and 0.714). Report Section 8. |
