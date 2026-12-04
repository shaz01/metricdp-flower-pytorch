# Q4 protocol: label-channel head screen

Fixed 2026-11-30, before any Q4 code or run. Hypothesis, design summary and gate: `STATE.md`. Sources:
`research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q4); `research/cia_roadmap_v3/label_channel/DESIGN.md` (PN, Section 2;
parameter guidance; v3 decisions 2-3: no fill-in, one fixed per-class subset, LDPM/PN/RR-Label on the head, logit
adjustment reported); LDPM (Jiang et al., S&P 2024), Algorithm 1, Theorem 1, Proposition 1. Code:
`results/cia_v4/label_channel/screen.py`.

## 1. Regime and configurations

Common to every run (P5's `formal_cia.execute` path, reused through its functions): federation
`runner.federation(48, EVALUATION_LAYOUT, 20, PUBLIC_SUBSET)`, panel `audit.panel(48)`, design `formal_cia.design()`,
seeds `formal_cia.replicate_seeds(j)`, `T = 10`, batch 32, the server step of `experiments/frozen_head/fedavg.py`
(clip each update to `C`, release `theta + eta_s (sum / N + N(0, (z C / N)^2 I))`, `N` = 32 active).

| Level | Hyperparameters (`formal_cia.selection`) | `z` |
|---|---|---|
| `mu` 0.5, 1, 2, 4 | global DP's at that level (`mu` 0.5 takes `mu` 1's) | P5's global-DP `z` (6.325, 3.162, 1.581, 0.791) |
| `free` | vanilla's | 0 |

`C = clip_multiplier x runner.base_clip(...)` as in P5 (a public quantity, the same for every mechanism).

| Mechanism | Key | Levels | Runs |
|---|---|---|---|
| Global DP (reference; reruns of P5's `gdp-mu*` and `vanilla`) | `gdp` | 4 + free | 160 |
| Prior-neutral update | `pn` | 4 + free | 160 |
| Data minimization (control arm 1) | `dm` | 4 + free | 160 |
| LDPM, local Algorithm 1 | `ldpm` | 4 + free | 160 |
| RR-Label, reading (a) | `rr` | 4 + free | 160 |
| Logit adjustment, `tau = 1` (reported, not gated) | `la` | 4 + free | 160 |
| RR-Label reading (b) pilot (accuracy only, never scored) | `rrb` | `mu` 2 and free, replicates 0-15 | 32 |

Run names `<key>-mu<level>_n48_r<jj>` and `<key>-free_n48_r<jj>`. Mechanism randomness (histogram noise, subset draws,
RR-Label flips, LDPM sampling, row choice and noise) comes from `default_rng([s4, client, purpose])` with
`s4 = SeedSequence([2026103001, j, 4]).generate_state(1)[0]`, so it is private and independent per replicate.

## 2. Mechanisms (local training only)

All except LDPM use `fedavg.local_update` (minibatch SGD, `local_epochs`, `local_lr`, batch order from P5's
`default_rng([client_seed, client, round])`) on a per-client training set fixed once before round 1:

- **`gdp`:** the client's records (P5's path).
- **`pn`** (DESIGN.md Section 2 with v3 decisions 2b-2c): noised histogram `h~ = n_k + N(0, sigma_h^2 I_10)` with
  `sigma_h = 10 sqrt 2` (`m = 10` label changes cost `mu_h = 1`); `A_k = {c : h~_c >= s + tau}` with `tau = 2 sigma_h`
  and `s = 4`, the 25th percentile of the nonzero class counts of the 48 clients' training sets (computed from the
  layout: 4.0). For each `c` in `A_k`, one subset of `min(s, n_c)` class-`c` records drawn once without replacement
  (`n_c < s` is the failure event `F`, recorded). No fill-in. A client with empty `A_k` sends a zero update.
  Label-channel guarantee: `mu_h = ||n - n'||_2 / sigma_h`, `delta_F <= 2 x 10 x Phi(-2)`.
- **`dm`** (control arm 1): the same `h~` draw gives PN's training-set size `M_k = sum_{c in A_k} min(s, n_c)`; the
  client trains on a uniformly random size-`M_k` subset of its records (separate stream), with no class balancing.
- **`rr`**: `Y_K1` = the client's 5 most frequent classes (ties by class index), the minority group the other 5. Each
  record whose label is in `Y_K1` is relabelled, once, with probability `q_RR = 0.3` (reading (a), the upper end of the
  paper's 0.15-0.3) to a uniform minority label. Pilot `rrb`: reading (b), probability `1 - q_RR`, accuracy only.
  RR-Label was designed against a malicious server reading local models; here it faces its weakest attacker (stated in
  the report).
- **`la`**: local loss `CE(softmax(x W^T + b + tau log pi_k))`, `tau = 1`, `pi_k` the client's add-one-smoothed label
  proportions (B5's construction on the head).
- **`ldpm`**: LDPM's Algorithm 1 replaces minibatch SGD. Per round, `I = ceil(E / q_L)` iterations with `q_L = 0.1`
  and `E` = the level's `local_epochs`; each iteration Poisson-samples records with probability `q_L`, takes each
  record's gradient, keeps one uniformly random class row (`W_r` and `b_r`), clips it to `C_L`, sums, adds
  `N(0, (2 C_L sigma_L)^2 I)` to all 5,130 coordinates, scales by `c / (q_L N_k)` (`c = 10`) and steps with
  `local_lr`. `C_L` = the median, over the 20 public records and their 10 class rows, of the row norm of the
  per-record gradient at the public-only head (public). `sigma_L` = the smallest value on a 0.05 grid such that
  Theorem 1 with Proposition 1 gives `gamma <= gamma*` at `m = 10`, `xi = 1e-5`, over all `10 I` iterations, with
  `gamma* = 4.38`, the epsilon of 1-GDP at `delta = 1e-5` (`accounting.epsilon`): the same label-channel strength as PN's
  `mu_h = 1` for 10 label changes. `alpha` ranges over the integers 2-256. LDPM's local noise stays in its `free`
  configuration (only the server noise is off).

## 3. What each run records

P5's fields (shadow losses after rounds `0..T`, accuracy, per-client local-test accuracy, seeds, membership, active
set, config) plus: `mechanism`; per-client mechanism statistics (PN: `|A_k|`, `M_k`, `F` count; LDPM: `C_L`, `sigma_L`,
`I`, `gamma`; RR: flip count); and, per candidate and round `0..T`, the mean loss on two public surrogate sets:
- **presence-only:** `|shadow|` records spread as evenly as possible over the classes present in the candidate's
  shadow sample (remainder to the lowest class indices);
- **label-mix:** the shadow sample's class counts;

both drawn once per candidate from the EuroSAT test split minus the 20 public images (`default_rng([20261130,
candidate, kind])`, without replacement) and standardized like every feature; identical in all runs. For `la`, also
C1's defense-aware shadow loss `CE(softmax(logits + log pi_shadow))` (`pi_shadow` add-one-smoothed from the shadow
sample).

## 4. Analysis (`screen.py analyze`)

1. **Reproduction checks first** (Section 6); otherwise stop.
2. Per configuration: P5's calibrated attacker on the losses after rounds `1..T` (shadow, presence-only, label-mix;
   LA also defense-aware); all-candidate and top-5 AUC with pair jackknife at 97.5% and two-way bootstrap; TPR at 1%
   and 5% FPR; mean accuracy; mean lowest-client accuracy.
3. Curves: each mechanism's 4 levels plus its `free` configuration, linear in mean final accuracy, no extrapolation
   (`formal_cia.matched`, with its testability labels). Targets 0.843 and 0.714.
4. Comparisons at each target, shadow attacker, all candidates (top 5 reported): PN - GDP, PN - LDPM, PN - DM (gate);
   DM - GDP, LDPM - GDP, RR - GDP, LA - GDP (reported); PN with the presence-only attacker against PN with the shadow
   attacker (presence channel); every difference also as a `d'` ratio; lowest-client accuracy at the target.
5. Accuracy of the `rrb` pilot against `rr` at the same levels (reported).

## 5. Decisions

- **G-Q4 at a target** (0.843 or 0.714), all three on the shadow attacker, all candidates:
  1. PN - GDP at most -0.05 with the 97.5% pair-jackknife interval below 0;
  2. PN - LDPM at most +0.03 (point estimate; interval reported);
  3. PN - DM at most -0.03 (point estimate; interval reported).
- **Pass** if all three hold at one target. A target at which any of the four curves is not testable (outside its
  range, or unreachable by a leave-one-pair-out curve) is "not testable" there; if no target is testable, G-Q4 is "not
  testable", which is not a pass.
- **Presence channel:** on PN's curves, "presence channel open" if the presence-only attacker's matched AUC is within
  0.03 of the shadow attacker's (point estimate) at any testable target; reported either way.
- Pass: the owner decides on the CNN stage (15 GPU-h). Fail or not testable: the label-channel direction closes with a
  report (ROADMAP Section 4 item 4). Either way Q4 stops and reports.

## 6. Reproduction checks

1. The new `gdp-mu*` and `vanilla` runs (named `gdp-*` and `gdp-free` here) against P5's committed runs: shadow losses
   within 1e-4, final accuracy within one test record of 1,350 (Q6a-0's Amendment 1 tolerance; this laptop's feature
   cache is B4's, P5's was the owner PC's).
2. P5's `gdp-mu2` calibrated AUC 0.639 recomputed from the new runs, to 3 decimals.
3. The LDPM accountant: at `sigma = 15`, `q = 0.05`, `c = 10`, `m = 64`, `xi = 1e-5`, `gamma` is at most 16 at
   `T = 1200` and above 16 at `T = 2000` (LDPM Section 5.2: "(64, 16, 1e-5) ... LDPM allows more than T = 1200
   iterations"; Figure 2(a)).

Any failure: `ESCALATION.md`, no gate.

## 7. Cost

992 head runs on CPU, up to 8 single-thread workers at low priority (Q1 uses the GPU); LDPM's per-record gradients
make its runs the slowest (estimated well under a CPU-hour in total).
