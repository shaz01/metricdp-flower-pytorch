# Audit paper draft (roadmap v5, W1)

- `PAPER.md`: draft 1 (Agent L, 2026-12-04). Reports no new numbers: Sections 1-7 use committed v4 inputs; Section 8
  (active attacker, T-C; added 2026-12-05 under decision 5) uses the committed v5 X1 and X2 reports.
- `check_numbers.py`: verifies that every decimal in `PAPER.md` appears in a committed v4 source or in the X1/X2 reports (read from
  their branches on origin until merged) (`reports/cia_v4_paper_tables.md`,
  `results/cia_v4/sampling/WRITEUP.md`, `research/cia_roadmap_v4/{SUMMARY,RESULTS_HANDOFF,ANALYSIS}.md`). Run it
  after every edit: `uv run python research/cia_paper_draft/check_numbers.py`.
- Figures are v4's committed `results/cia_v4/paper/figures/` (Figure 1 `a3_every_round`, Figure 2 `d4_threat_models`).
  Each carries one plain-language claim.
- The appendix of `PAPER.md` lists what the owner still has to add: related work, authors, venue and the settings table.

Full test suite on this branch (2026-12-04): 1,026 passed, 2 skipped.
