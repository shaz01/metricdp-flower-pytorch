# CIA v7 E3: excluding the flagged client, and an attacker that stays under the exclusion threshold

Pre-registration, written and committed 2026-12-14 before any E3 run. Package E3 of
`research/cia_paper_combined/STRENGTHENING.md` (cap 8 h; "frozen head on CPU first, EuroSAT CNN only if the head shows an
effect"). Rules below do not change after data are seen; anything added later goes to the Log, marked as such.

## Question

The paper's round filter (reject the round when d_t > k x median pairwise distance) either stops training (n >= 12) or is
blind (n = 6, 2-4 active). Does a filter that excludes only the flagged client (as robust aggregation does) (Q1) stop the
lambda = 10 attack without denial of service and without excluding honest clients, and (Q2) how much can an attacker that
keeps itself just under that filter's threshold still cut the noise and raise the attacker's AUC?

## Setting (reused, unchanged)

The frozen-head federation of `results/cia_v6/attack/fed_size.py`: clients 0-4 are the candidates (complementary pair
design, 512 replicates, DESIGN_SEED 20261208), clients 5..n-2 honest and always active, client n-1 the attacker;
denominator num_slots = n; metric calibration (unclipped d_t, as the committed `mp`); same seeds per replicate, so every new
arm is paired with the committed `mp` (unattacked, no filter) and `mpinf10` (lambda 10, no filter) runs.
Cells: mu 8 at n = 6, 12, 24, 48 (`results/cia_v6/attack/fed_size/`) and mu 2 at n = 12, 24, 48
(`results/cia_v6/attack/fed_size_mu2/`; no n = 6 is committed at mu 2).

## The exclusion filter (k = 3)

Each round, over the submitted models of the active clients (the same models d_t is computed from): D = matrix of
pairwise mean-layer distances (`pairwise_layer_matrix`), m = median of its upper-triangle entries, and for each client i
s_i = median over j != i of D_ij. Client i is excluded when s_i > 3 m. The server then recomputes d_t over the kept
clients, aggregates only them (denominator still num_slots = n) and adds noise with std z C / (n d_t). If fewer than 2
clients are kept, the round is rejected (head unchanged). With 2 active clients s_1 = s_2 = m, so no one is excluded
(the filter is blind there by construction). k = 3 is the paper's stealth limit.

## Arms (new; all metric calibration, exclusion filter on)

- `mpexcl3`: no attacker. Measures false exclusions and the filter's cost.
- `mpinf10excl3`: the lambda = 10 attacker (`mode: always`, as `mpinf10`).
- `mpsubexcl3`: oracle sub-threshold attacker. Each round it knows the honest submitted models and sets lambda_t by
  bisection (as `adaptive_inflation`: one random direction v1 per round, doubling then 30 halving steps, lambda <= 4096)
  to the largest value with s_attacker <= 0.95 x 3 x m, where s_attacker and m are computed over all submitted models
  including its own; lambda_t = 0 if even 0 exceeds the limit.

Implementation: a new `exclusion_filter` option of `experiments/frozen_head/fedavg.run` and a new adversary mode
`adaptive-exclusion`, both off by default; the default path must stay bit-identical (check 1).

## Checks before the main runs

1. With the E3 code, rerun committed `mp` and `mpinf10` at n = 12, replicate 0, mu 8 and mu 2, into a scratch directory:
   final accuracy and every shadow loss within 1e-12 of the committed files. On failure: stop, ESCALATION.md.
2. Unit tests: the filter excludes a planted far client, excludes no one among identical clients, rejects the round if
   fewer than 2 are kept; the sub-threshold attacker's s/m ratio is at most 0.95 x 3 when lambda_t > 0.

## Measures and decision rules

Statistics as `fed_size.analyze`: AUC with `pair_jackknife`, differences with `pair_jackknife_difference` (97.5%,
GATE_LEVEL), noise ratio = mean over runs of the per-run mean noise std (rejected rounds excluded) over the same for `mp`.
Margin 0.03. Verdict for an AUC difference: equivalent if the interval lies inside +/-0.03; leaks more / less if it
excludes 0 on that side; otherwise inconclusive. At mu 8 the attacker is near saturation (committed `mp` AUC above 0.95
at n >= 12), so AUC differences there are reported but not interpreted; the noise ratio is the measure at mu 8.

- M1 detection (descriptive): share of rounds in which the attacker is excluded (`mpinf10excl3`, `mpsubexcl3`); share of
  rounds in which at least one honest client is excluded (all three arms); share of rejected rounds.
- M2 (Q1, primary): `mpinf10excl3 - mp` AUC difference with verdict, and its noise ratio, per cell. Q1 is answered "the
  filter stops the attack" in a cell if the difference is equivalent (or leaks less) and the noise ratio is at least 0.9.
- M3 (Q2, primary): `mpsubexcl3 - mp` AUC difference with verdict, and its noise ratio, per cell; also
  `mpsubexcl3 - mpexcl3`. Primary reading at mu 2.
- M4 cost (secondary): `mpexcl3 - mp` AUC difference and accuracy difference (mean final server test accuracy).
- Descriptive comparison with the committed round-filter oracle (`mpadapt`, mu 8 noise ratios).

CNN follow-up: only if the head shows that the sub-threshold attacker leaks more than `mp` (M3 "leaks more") at mu 2 in
some cell. It would need its own pre-registration and GPU time after E1 and E4; if the head shows that effect, the
report proposes it and the follow-up is listed as an open decision rather than run here.

## Budget

Cap 8 h of CPU wall-clock (head only; no GPU), tracked in `~/cia-laptop/v7/e3_cpu_hours`. Pilot: `mpsubexcl3` at n = 48,
mu 2, replicates 0-13 with 14 workers (the slowest arm); projection = pilot wall time x (total runs / 14), with per-n
scaling taken from the pilot at n = 48 (conservative). Total runs 3 arms x 7 cells x 512 = 10752. If the projection is
over 7.5 h: drop mu 8 first (reduced design), then n = 24. Six failed runs: stop and escalate. STOP file
`~/cia-laptop/v7/STOP_E3`.

## Output

Runs: `results/cia_v7/e3_exclusion/runs_mu{8,2}/n{n}_{arm}_r{NNN}.json` (fed_size naming). Analysis:
`results/cia_v7/e3_exclusion/analysis.json`. Report: `reports/cia_v7_e3_exclusion.md`. Paper: the filter paragraph in
Section "Stealth and the outlier filter" replaces "Excluding only the flagged client ... was not tested" with the result.

## Log

- 2026-12-14: pre-registered.
- 2026-12-14 (before any E3 run): code written (`fedavg.run(exclusion_filter=...)`, adversary mode
  `adaptive-exclusion`, `run_e3.py`, tests: 51 passed incl. the existing frozen-head tests). Check 1 PASS: committed `mp`
  and `mpinf10`, n = 12, r000, at mu 8 and mu 2 reproduced exactly (difference 0). The analysis reproduces the committed
  `mpinf10` AUC and `minus_mp` in all 7 cells exactly. Clarifications of the rules above, fixed now, before data:
  (a) verdicts are checked in the order equivalent, leaks more, leaks less, inconclusive (as E2); the CNN-follow-up trigger
  uses this verdict. (b) A round with a single active client is rejected ("fewer than 2 kept" applied literally; possible
  only at n = 6). (c) With 2 submitted models the filter cannot flag anyone, so the oracle attacker's lambda_t reaches the
  4096 cap (the rule applied literally). (d) `distance_by_round` stores d_t over the kept clients. (e) One edit outside
  the E3 folder: `fed_size.execute` stores `excluded_by_round` when `run` returns it (committed runs unaffected).
- 2026-12-14 14:43: pilot (mpsubexcl3, mu 2, n = 48, replicates 0-13, 14 workers): 13 s wall, 11.5 s mean per run, 0
  failures; projection 2.77 h (elapsed x 10752 / 14) < 7.5 h, so the full design runs (all 7 cells, 512 replicates).
  Order: mu 2 (n 12, 24, 48), then mu 8 (n 6, 12, 24, 48). It runs with 10 workers, starting after E1's GPU pilot, so as
  not to disturb E1's timing measurement (projection at 10 workers about 3.9 h, within the cap).
- 2026-12-14 15:07: main launched with 8 workers (instead of 10) to leave CPU for E1 on the GPU; order mu 2 then mu 8.
- 2026-12-14 16:03: main done, 10,752 runs, 0 failures, 0.52 CPU-h. Analysis (`analysis.json`): reproduction check passes in
  all 7 cells. Q1: the filter stops lambda = 10 at n >= 12 (both levels), not at n = 6. Q2: the sub-threshold attacker is never
  excluded and leaks more at mu 2 in all three cells (+0.082, +0.126, +0.138). CNN follow-up trigger met: listed as an open
  owner decision, not run (as pre-registered). Report `reports/cia_v7_e3_exclusion.md`.
