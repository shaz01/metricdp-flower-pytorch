# P3: matched TPR at 5% FPR for the missing Table 2 cells

Source of every number: `results/cia_v7/p3_tpr/tpr.json`, written by `results/cia_v7/p3_tpr/compute_tpr.py`
(run on CPU: `PYTHONPATH="$PWD" uv run --no-sync python results/cia_v7/p3_tpr/compute_tpr.py`).

## Protocol

The script calls `matched_metric` and `tpr` from `results/cia_v4/paper/build_tables.py`, the code path behind the
"TPR at 5% FPR diff." column of `reports/cia_v4_paper_tables.md`: the metric (AUC, or TPR at a fixed FPR on the pooled
scores of each configuration) is interpolated on each mechanism's accuracy curve at the target accuracy, the
difference is metric privacy (MP) minus global DP (GDP), and the interval is the 97.5% pair jackknife. Scores and
curves are loaded exactly as the producing analyses did (`results/cia_v6/attack/small_head.py`,
`results/cia_v6/femnist/analyze.py`). Each cell's AUC difference was reproduced first and compared as a printed
string with the committed value; the TPR figure is only computed if it matches. Frozen-head targets are read from
`results/cia_v6/attack/small_head_targets.json`; FEMNIST targets are computed as in `analyze.py` from GDP's accuracy.

## Reproduction of the committed AUC differences

| Setting | Target | Committed (report) | Reproduced | Match |
|---|---|---|---|---|
| Frozen head, 6 clients | 0.619 | +0.007 [+0.002, +0.012] | +0.007 [+0.002, +0.012] | yes |
| Frozen head, 6 clients | 0.807 | -0.013 [-0.017, -0.009] | -0.013 [-0.017, -0.009] | yes |
| FEMNIST by writer | 0.318 | -0.003 [-0.016, +0.011] | -0.003 [-0.016, +0.011] | yes |
| FEMNIST by writer | 0.063 | -0.033 [-0.064, -0.002] | -0.033 [-0.064, -0.002] | yes |

Committed sources: `reports/cia_v6_a1_attack.md` and `reports/cia_v6_a1_femnist.md`.

## New matched TPR at 5% FPR differences (MP - GDP, 97.5% pair jackknife)

| Setting | Target | AUC diff. | TPR at 5% FPR diff. | TPR at 1% FPR diff. (see note) |
|---|---|---|---|---|
| Frozen head, 6 clients | 0.619 | +0.007 [+0.002, +0.012] | +0.052 [+0.026, +0.077] | -0.011 [-0.127, +0.106] |
| Frozen head, 6 clients | 0.807 | -0.013 [-0.017, -0.009] | -0.119 [-0.290, +0.052] | -0.012 [-0.049, +0.024] |
| FEMNIST by writer | 0.318 | -0.003 [-0.016, +0.011] | -0.002 [-0.027, +0.023] | -0.003 [-0.020, +0.014] |
| FEMNIST by writer | 0.063 | -0.033 [-0.064, -0.002] | -0.017 [-0.055, +0.020] | +0.003 [-0.019, +0.025] |

Levels at the matched point (TPR at 5% FPR, interpolated as above; `tpr5_mp`, `tpr5_gdp` in `tpr.json`): frozen head,
6 clients, 0.619: MP 0.451, GDP 0.400; 0.807: MP 0.492, GDP 0.611. FEMNIST 0.318: MP 0.114, GDP 0.115; 0.063: MP 0.096,
GDP 0.113.

Note that the frozen-head cell at 0.619 has a TPR-at-5% interval that excludes zero (in MP's disfavour), while the
cell at 0.807 does not exclude zero even though its AUC interval lies wholly below zero.

## EuroSAT dispersion inflation, unattacked rows (TPR at 5% FPR, 11 checkpoints)

The per-replicate scores of the unattacked runs (P3 `p3-mp-r2x`, Q1 `q1-mp-r4x`) are committed. The attacked rows
were recomputed first with the same `tpr_at_fpr` call: 0.166 (2x) and 0.160 (4x), equal to the report.

| Config | AUC | TPR 1% | TPR 5% |
|---|---|---|---|
| Metric privacy 2x, unattacked | 0.679 | 0.033 | 0.184 |
| Metric privacy 4x, unattacked | 0.685 | 0.051 | 0.193 |

(Attacked: 2x 0.045 / 0.166, 4x 0.039 / 0.160.) Values are in `tpr.json` under `eurosat`.

## TPR at 1% FPR: how many negatives

TPR at 1% FPR rests on very few false positives. Pooled over candidates and replicates, each configuration has
(`tpr.json`, `negatives`): frozen head, 6 clients, 1280 OUT scores, so 1% is 12.8 false positives (5%: 64);
FEMNIST by writer, 512 OUT scores, so 1% is 5.12 false positives (5%: 25.6); EuroSAT 512 OUT scores per
configuration (same 5.12 and 25.6). The 1% column is therefore coarse, especially for FEMNIST and EuroSAT, and the
5% FPR figure is the one to report. The 1% differences are listed above for completeness, not as a headline.
