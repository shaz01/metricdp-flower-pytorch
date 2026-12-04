# CIA roadmap v4 (approved 2026-11-28, complete 2026-12-04)

Follow-up to roadmap v3 (`research/cia_roadmap_v3/`, all packages closed 2026-11-09; results in
`research/cia_roadmap_v3/RESULTS_HANDOFF.md`). Status: **approved by the owner on 2026-11-28** (`ROADMAP.md` Section 10
decisions 1-2). Agent L, on the owner's Ubuntu Legion laptop, follows `ROADMAP.md`; its prompt is in Section 7.

**Complete 2026-12-04 (decision 16); everything is on `master`. For future planning start with `SUMMARY.md`.**

Read in this order:

| File | What it is |
|---|---|
| `SUMMARY.md` | **Closing summary for future planning:** package ledger, what the evidence supports, closed directions, methods lessons, open questions ranked for v5 |
| `ANALYSIS.md` | What v3 established (verified: 38 of 38 headline handoff numbers match their committed sources), and three zero-GPU diagnostics. Z1: without the sampling schedule, every-round attackers cannot recover the composite's leakage. Z2: watching every round adds 0.03-0.04 AUC against metric privacy, and global DP was never scored that way. Z3: the `d'` scale, correlated noise under full participation, signal persistence |
| `NOVELTY_REFRESH.md` | Questions N1-N8 against the literature to 2026-11-28. Metric privacy is still unaudited (3 citing works, none evaluates it); the schedule-secrecy principle is known, the measured gap is not; personalization, correlated noise and FL-PATE have no client-inference evaluation at matched accuracy. Evidence in `tables/novelty_v4.csv`, BibTeX in `references_v4.bib` |
| `DIRECTIONS.md` | Eight directions (G1-G8), scored, with the noise-side/signal-side observation that organizes them (`tables/direction_scores_v4.csv`) |
| `PROPOSAL.md` | A new threat (cohort decoding: reading each round's cohort label mix from the released models to recover the sampling schedule) and a matching defense (histogram-balanced secret cohorts), with zero-GPU evidence (`diagnostics/cohort_decoding.py`) and gated tests (package Q6) |
| `RESULTS_HANDOFF.md` | **R2, the cumulative v2-v4 results handoff** (final 2026-12-03, decision 13; Q7 added 2026-12-04, decision 15; branch `docs/cia-v4-handoff`). Headline numbers checked against each package branch by `handoff/check_numbers.py` (`tables/handoff_v4_number_check.csv`, 114 of 114) |
| `ROADMAP.md` | The v4 programme: owner decisions (proposed defaults), measurement standard v4, packages Q1-Q5 and R2 with gates and caps, agent prompts |

Figures (`figures/`):
- `matched_accuracy_evidence.png`: every matched-accuracy difference of v2 and v3, by setting and attacker;
- `schedule_knowledge_ladder.png`: Z1;
- `every_round_full_participation.png`: Z2;
- `direction_scores_v4.png`.

Reproduce everything from the repo root. The diagnostics take about 10 s on CPU and need the committed run folders
`results/cia_v3/robustness/results/`, `results/cia_v2/composite/results/` and `results/cia_v2/frontier/a1/results/`
in the worktree.

```
PYTHONPATH="$PWD" uv run --no-sync python research/cia_roadmap_v4/diagnostics/diagnostics.py
PYTHONPATH="$PWD" uv run --no-sync python research/cia_roadmap_v4/diagnostics/build_tables.py
PYTHONPATH="$PWD" uv run --no-sync python research/cia_roadmap_v4/diagnostics/cohort_decoding.py
uv run --with matplotlib --with numpy python research/cia_roadmap_v4/diagnostics/make_figures.py
PYTHONPATH="$PWD" uv run --no-sync python -m pytest research/cia_roadmap_v4/diagnostics/tests/
```

`diagnostics.py` stops unless it first reproduces C1's -0.095 [-0.137, -0.053] and P3's three published gates to 3
decimals. `build_tables.py` rebuilds every table in `tables/` except `direction_scores_v4.csv` and `novelty_v4.csv`,
which are judgements and literature records, not computations.
