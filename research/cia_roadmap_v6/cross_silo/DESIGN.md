# C1-0: what can be measured at 3-5 clients

Agent L, 2026-12-06 (roadmap v6, package C1-0). No training: every number comes from the committed P1 runs
(`results/cia_v3/paper_setting/results/`, 20 IN/OUT pairs per configuration) through
`results/cia_v6/cross_silo/c1_0.py` -> `c1_0_analysis.json` and `tables/c1_0_by_rounds.csv` (branch
`feature/cia-v6-cross-silo`). State: `results/cia_v6/cross_silo/STATE.md`.

## 1. Outcome

**(b) Not measurable with the attackers built, within the 20 GPU-h cap.** C1's GPU screen does not open. Reasons in
Sections 3-5; a CPU-only follow-up that would test the same question on fixed features is costed in Section 6 and left to
the owner.

## 2. Reproduction first (A-7)

The five calibrated AUCs of P1 (pair jackknife, 95%) and the paper's statistic reproduce to three decimals from the
committed runs (`reproduction_ok: true`):

| Configuration | Calibrated AUC [95%] | Paper's statistic, median |
|---|---|---|
| vanilla | 0.637 [0.474, 0.801] | 0.749 |
| global DP, `z = 0.01` | 1.000 [1.000, 1.000] | 0.853 |
| metric privacy, `z = 0.01` | 1.000 [1.000, 1.000] | 0.888 |
| global DP, `z = 0.024` | 0.973 [0.927, 1.018] | 0.497 |
| metric privacy, `z = 0.024` | 0.985 [0.956, 1.014] | 0.812 |

## 3. Candidate measurements

| Candidate | Evidence at 3 clients | Verdict |
|---|---|---|
| Matched-accuracy AUC difference (the A-3 instrument) | Both mechanisms sit at 0.973-1.000 at the paper's accuracy; the interval of any difference is bounded by the ceiling (at most 0.027 below 1) and by the 20-pair resolution | Saturated: cannot resolve the 0.05 bar either way |
| TPR at low FPR | With AUC 1.000 the TPR at any FPR is 1; at 0.973-0.985 the 1% FPR cell rests on fewer than 1 false positive among 20 OUT trajectories | Not interpretable (a 1% FPR needs at least 100 OUT trials) |
| Noise-level side channel (A-4), paper's law | The noise standard deviation is `z C / (n_t d_t)`, so it changes by `n_t`: IN (3 clients) 0.0167 against OUT (2 clients) 0.0250 for global DP, a ratio of 1.5; a noise-level-only attacker has AUC 1.000 for **both** mechanisms (also 1.000 for metric privacy at both `z`) | The paper's law reveals the participant count for global DP as well: the channel is not specific to metric privacy |
| Noise-level channel, secret participant count (fixed denominator, v1 decision 1) | Metric privacy's own distance factor (std times `n_t`, i.e. 1 / `d_t`) separates IN from OUT at 0.488 [0.258, 0.717] (`z = 0.01`) and 0.620 [0.386, 0.854] (`z = 0.024`); global DP has none | At chance with 20 pairs; the interval is too wide to see an effect below about 0.2 |
| Observation-limited attacker (first `k` rounds) | The calibrated AUC rises with `k` but the intervals are wide and the order of the mechanisms flips: at `k = 1`, metric privacy 0.860 against global DP 0.430 at `z = 0.01`, but 0.685 against 0.922 at `z = 0.024` (`tables/c1_0_by_rounds.csv`) | A dynamic range exists (0.43-1.00), but no stable difference is measurable at 20 pairs |
| Attacker with a smaller shadow sample | The committed runs store the mean shadow loss only, not per-record losses, so a smaller sample cannot be emulated; a new run set would be needed | Needs new runs |

## 4. Replicate and pair design, and the power check

A 3-client run is one candidate (the target) per trajectory. P1's calibrated attacker at AUC 0.637 has a 95%
half-width of 0.164 with 20 pairs; interval width scales as `1 / sqrt(pairs)`, so a half-width of 0.03 needs about 597
pairs (1,194 worlds) **per configuration**. At P1's cost (about 0.064 run-hours per world on the compute server, a
laptop world is slower) one configuration costs about 76 GPU-h at the optimistic rate, and a matched-accuracy
comparison needs at least four configurations (two mechanisms, two noise levels each, plus vanilla): about 300 GPU-h,
15 times the cap. Using all three clients as targets from one IN world and three OUT worlds (4 trainings for 3 trials)
reduces this by a third at most and correlates the trials. The EuroSAT design reaches the same resolution with 1,024
candidate-replicate trials from 32 replicates because it audits 32 candidates in each.

## 5. Why the instrument fails here

At 3 clients every client contributes a third of the aggregate, and clipping at `C` bounds that contribution only to
`C / 3`, so the noise that the paper uses (`z` up to 0.024) is far below one client's signal. The attacker's ceiling is
reached before accuracy is lost; the accuracy-matched noise of global DP (0.672, against vanilla 0.970) still leaves
AUC 0.973. Any mechanism comparison at matched accuracy is therefore a comparison of two saturated attackers.

## 6. What would make it measurable (not run; owner decision)

- **CPU-only fixed-feature screen at 5 clients** (the EuroSAT frozen head, the repository's cheapest instrument: about 2
  s per run). Many replicates would be affordable (512 replicates, 256 complementary pairs, 5 candidates: 2,560 trials
  per configuration, half-width about 0.03), with a fixed denominator `N = 5` (secret participant count) so that the
  noise-level channel is metric privacy's own. Cost: 10 configurations x 512 runs, about 2 CPU-hours; engineering about
  a day (a 5-candidate panel and design: `experiments/frozen_head/audit.py` is built for 32 candidates). Gate to fix
  before any run: vanilla attacker at least 0.65; reference AUC at the target at most 0.95, else "saturated, not
  testable"; metric privacy minus global DP at matched accuracy with the 97.5% pair jackknife. It would not use the GPU.
- **A weaker or budget-limited attacker** is a threat-model change (the roadmap lists it as a candidate), not a new
  measurement of the same attacker; it needs an owner decision on which shadow budget is the deployer's assumption.

## 7. Limits of this memo

One setting (P1's, one target, 20 pairs, two noise levels). The fixed-denominator reading of the noise channel uses the
realized `d_t` of the committed runs. No claim is made about 4-5 clients on a CNN beyond what A-4 already reports
(3-8 clients, blind noise-level attacker 0.838 [0.779, 0.902]).
