# CIA v7 E3: a filter that excludes only the flagged client, and an attacker that stays under it

Package E3 of `research/cia_paper_combined/STRENGTHENING.md`. Pre-registration, rules and log:
`results/cia_v7/e3_exclusion/STATE.md` (branch `feature/cia-v7-e3-exclusion`). Every number below is from
`results/cia_v7/e3_exclusion/analysis.json`, produced by `python -m results.cia_v7.e3_exclusion.run_e3 analyze` from the
10,752 new run files in `results/cia_v7/e3_exclusion/runs_mu{2,8}/` and the committed `mp`, `mpinf10` and `mpadapt` runs of
`results/cia_v6/attack/fed_size{,_mu2}/`.

## Question

The paper's round filter (reject a round when d_t exceeds k times the median pairwise distance) either stops training
(n >= 12) or is blind (n = 6). Q1: does a filter that excludes only the flagged client stop the lambda = 10 attack, without
denial of service and without excluding honest clients? Q2: how much can an attacker that keeps itself just under that
filter's threshold still cut the noise and raise the attacker's AUC?

## Protocol (as pre-registered)

- Setting: the frozen-head federation of `results/cia_v6/attack/fed_size.py`, unchanged: clients 0-4 are candidates
  (complementary pair design, 512 replicates), clients 5..n-2 honest, client n-1 the attacker; metric calibration with the
  unclipped d_t; each new arm uses the same seeds per replicate as the committed `mp` (unattacked, no filter) and
  `mpinf10` (lambda = 10, no filter) runs, so the comparisons are paired. Cells: mu 8 at n = 6, 12, 24, 48 and mu 2 at
  n = 12, 24, 48.
- Filter (k = 3): per round, over the active clients' submitted models, D = pairwise mean-layer distances, m = median of D's
  upper triangle, s_i = median over j != i of D_ij; client i is excluded when s_i > 3 m; d_t is recomputed over the kept
  clients, the kept clients are aggregated (denominator n) and noise z C / (n d_t) added; fewer than 2 kept rejects the
  round. With 2 active clients the filter cannot flag anyone.
- Arms: `mpexcl3` (no attacker), `mpinf10excl3` (lambda = 10 every round), `mpsubexcl3` (an oracle attacker that sees the
  honest submissions and, each round, picks by bisection the largest lambda_t with s_attacker <= 0.95 x 3 x m).
- Statistics: AUC with the pair jackknife at 97.5%; verdict for a difference: equivalent if the interval lies inside
  +/-0.03, leaks more / less if it excludes 0 on that side, otherwise inconclusive (checked in that order). Noise ratio =
  mean per-run noise std over that of `mp`. Q1 holds in a cell if `mpinf10excl3 - mp` is equivalent (or leaks less) and its
  noise ratio is at least 0.9. At mu 8 the committed `mp` AUC is near saturation (0.902 at n = 6, 0.974-0.985 at n >= 12),
  so AUC verdicts there are reported but not interpreted; the noise ratio is the measure at mu 8.
- Checks: the E3 code reproduces committed `mp` and `mpinf10` runs (n = 12, replicate 0, both levels) exactly, and the
  analysis reproduces the committed fed_size analysis in all 7 cells (largest difference 0). Unit tests pass.
- Cost: 0.52 CPU-hours of the 8-hour cap (8 workers), 0 failed runs. No GPU.

## Results

### Q1: the lambda = 10 attacker against the exclusion filter

| cell | attacker excluded (share of rounds) | `mpinf10excl3 - mp` AUC | noise ratio | filter stops the attack | unfiltered `mpinf10` noise ratio |
|---|---|---|---|---|---|
| mu 8, n = 6 | 0.152 | +0.007 [-0.007, +0.020]* | 0.233 | no | 0.107 |
| mu 8, n = 12 | 1.000 | -0.007 [-0.010, -0.005]* | 1.000 | yes | 0.200 |
| mu 8, n = 24 | 1.000 | +0.001 [-0.001, +0.003]* | 1.002 | yes | 0.115 |
| mu 8, n = 48 | 1.000 | -0.001 [-0.001, +0.000]* | 1.010 | yes | 0.188 |
| mu 2, n = 12 | 1.000 | -0.001 [-0.005, +0.003] equivalent | 0.993 | yes | 0.263 |
| mu 2, n = 24 | 1.000 | +0.001 [-0.002, +0.003] equivalent | 0.996 | yes | 0.207 |
| mu 2, n = 48 | 1.000 | +0.002 [+0.000, +0.003] equivalent | 0.997 | yes | 0.164 |

\* mu 8: verdict "equivalent" by the rule, not interpreted (saturation).

At n >= 12 the filter excludes the lambda = 10 attacker in every round, no round is rejected, and the noise returns to the
unattacked level (ratio 0.993-1.010); the attacker's AUC is equivalent to `mp`. At n = 6 (2-4 active clients) it excludes the
attacker in only 15.2% of rounds and the noise stays at 0.233 of `mp`: the filter does not stop the attack there, as the
round filter did not.

### Q2: an attacker that stays under the threshold

| cell | attacker excluded | `mpsubexcl3 - mp` AUC | verdict | noise ratio | `mpsubexcl3` accuracy (`mp`) |
|---|---|---|---|---|---|
| mu 2, n = 12 | 0.000 | +0.082 [+0.073, +0.091] | leaks more | 0.549 | 0.850 (0.744) |
| mu 2, n = 24 | 0.000 | +0.126 [+0.115, +0.138] | leaks more | 0.551 | 0.890 (0.826) |
| mu 2, n = 48 | 0.000 | +0.138 [+0.129, +0.148] | leaks more | 0.537 | 0.907 (0.875) |
| mu 8, n = 6 | 0.000 | +0.047 [+0.035, +0.059]* | | 0.058 | 0.866 (0.844) |
| mu 8, n = 12 | 0.000 | +0.011 [+0.008, +0.014]* | | 0.434 | 0.925 (0.915) |
| mu 8, n = 24 | 0.000 | +0.016 [+0.011, +0.021]* | | 0.507 | 0.934 (0.930) |
| mu 8, n = 48 | 0.000 | +0.018 [+0.014, +0.022]* | | 0.556 | 0.926 (0.926) |

\* mu 8: not interpreted (saturation); by the rule the n = 6 difference is "leaks more" and the others "equivalent".

The sub-threshold attacker is never excluded. It still cuts the noise to about 0.54-0.55 of the unattacked level at mu 2
(0.43-0.56 at mu 8, n >= 12), and at mu 2 the attacker's AUC rises from 0.794, 0.711, 0.674 (`mp`) to 0.876, 0.837, 0.813 at
n = 12, 24, 48: it leaks more in every mu 2 cell. The comparison against `mpexcl3` gives the same intervals (the filter
excludes no honest client at mu 2). The rise is smaller than without a filter (`mpinf10` AUC 0.954, 0.982, 0.988), so the
filter limits the attack but does not stop it. At n = 6 the attacker's lambda goes to the 4096 cap whenever only 2 clients
are active (the filter cannot flag anyone then), which is why its noise ratio there is 0.058.

For comparison (descriptive): the committed round-filter oracle `mpadapt` at mu 8 reached noise ratios 0.551, 0.477, 0.569,
0.644 at n = 6, 12, 24, 48 against the round filter; the sub-threshold attacker reaches 0.058, 0.434, 0.507, 0.556 against
the exclusion filter.

### Cost of the filter without an attacker

`mpexcl3 - mp` is at most 0.001 in AUC (largest: -0.001 [-0.001, -0.000] at mu 8, n = 48) and at most 0.0001 in mean
accuracy in every cell (equivalent); at mu 2 the two arms are identical. No honest client is excluded
at mu 2 and none at mu 8, n <= 12; at mu 8 at least one honest client is excluded in 0.7% (n = 24) and 2.6% (n = 48) of
rounds. No round is rejected in any arm or cell.

## Reading

- Q1: excluding only the flagged client stops the lambda = 10 attack at n >= 12 without denial of service, without
  rejected rounds and with no measurable cost; at n = 6 it is blind in most rounds and does not stop it.
- Q2: an attacker that knows the honest submissions and keeps itself just under the threshold is never excluded, still
  halves the noise, and leaks more than `mp` at mu 2 by +0.082 to +0.138 AUC. So per-client exclusion narrows the attack but
  does not repair the calibration: the noise still follows the largest pairwise distance, which one client can raise up to
  the filter's threshold.
- Limits: frozen head only (not the EuroSAT CNN); one threshold (k = 3); the sub-threshold attacker is an oracle that sees
  the honest submissions (a weaker attacker would have to estimate them, so this is an upper bound on what staying under
  the threshold allows at this k); filters other than this median-distance rule (for example Krum or trimmed mean) were not
  tested.
- CNN follow-up: the pre-registered trigger (M3 "leaks more" at mu 2 in some cell) is met in all three mu 2 cells. As
  pre-registered, the CNN follow-up is not run here; it is listed as an open decision for the owner (it would need its own
  pre-registration and GPU time).
