# Agent P state log (paper strengthening, v7)

Plan: `STRENGTHENING.md`. Branch for paper edits: `docs/cia-paper-supervisor`. Experiments: `feature/cia-v7-<name>` from
`master`, pre-registered in `results/cia_v7/<name>/STATE.md` before any run. Background logs: `~/cia-laptop/v7/logs`.

## Package status

| Package | Status | Notes |
|---|---|---|
| P1 original code, d_t on unclipped models? | started 2026-12-14 | |
| P2 attacker specification | not started | |
| P3 TPR at 5% FPR | not started | |
| P4 Gaussian equal-leakage proposition | not started | |
| P5 read Zheng 2023, Aerni 2024, Andrew 2023 | not started | |
| P6 formal mu / epsilon table | not started | |
| E1 3-client count hidden, ~140 pairs (cap 15 GPU-h) | scouting | |
| E2 repair (b) at matched accuracy (cap 15) | not started | |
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

Nothing.

## Decisions and log

- 2026-12-14: session start. Gemini quota at start: weekly 48%, five-hour 33%; use Gemini sparingly until the five-hour
  window resets. GPU idle. Order: tier 1 text work runs on CPU while tier-2 GPU jobs run in the background, so E1 is
  pre-registered and launched early; tier-2 experiments still start in the order E1-E4.
- AGENTS.md overrides the harness's commit-trailer reminder: no Co-Authored-By trailer on any commit.
