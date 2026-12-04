# CIA roadmap v5 (approved 2026-12-04; version 2 approved the same day)

Follow-up to roadmap v4 (`research/cia_roadmap_v4/`, complete 2026-12-04, decision 16; start there with
`SUMMARY.md`). Status: **approved 2026-12-04** (`ROADMAP.md` Section 10 decision 1: one agent, Agent L, does every package including
the paper draft W1; gated training runs pre-authorized). Version 2's additions (X1, X2, V1, V2, A0 item 5; Section 1
decisions 12-14) approved in Section 10 decision 2.

Read in this order:

| File | What it is |
|---|---|
| `ROADMAP.md` | The v5 programme: why a v5 (Section 0), owner decisions with proposed defaults (Section 1), measurement standard v5, packages W1, A0, S0-S4, V0-V2, X1-X2, Q3-T and R3 with gates and caps (version 2 adds the review's X1, X2, V1, V2), the LSMA mechanism and its toy evidence (Section 4), directions considered (Section 5), compute, agent prompt, literature scan (Section 9) |
| `DEFENSES_AND_ATTACKS_REVIEW.md` | Literature review (2026-12-04): defenses beyond noise calibration (hidden intermediate models, secret per-client randomness, robust aggregation) and attacks aimed at metric privacy, led by **dispersion inflation** (one participant inflates the distance statistic computed on raw, unclipped models and drives the noise towards zero); candidate packages X1-X5 |
| `scripts/toy_lsma.py` | Zero-GPU toy simulation behind `ROADMAP.md` Section 4.3: FedAvg, within-client class balancing and label-stratified mean aggregation (LSMA) on synthetic label-skewed data. Design evidence only |
| `tables/toy_lsma_sweep.csv` | Toy noise sweep: accuracy and attack AUC per rule and noise level (per-target AUCs included) |
| `tables/toy_lsma_matched.csv` | Toy AUC at matched accuracy (0.60, 0.64, 0.655) and paired differences with target-bootstrap intervals |

Reproduce the toy tables (NumPy and pandas only, about 7 minutes on one CPU core), from this folder:

```
cd research/cia_roadmap_v5
uv run --with numpy --with pandas python scripts/toy_lsma.py
```
