# S1 protocol: LSMA frozen-head screen

Fixed 2026-12-04 by Agent L, before any S1 run (tuning or screen). Sources: `research/cia_roadmap_v5/ROADMAP.md`
Sections 2-4 (S1) and 10 (decision 1); the S0 design `research/cia_roadmap_v5/lsma/DESIGN.md`; A0's report
`reports/cia_v5_a0_attackers.md` (attackers, power); v4 Q4's protocol `results/cia_v4/label_channel/PROTOCOL.md`
(the regime, PN, LA, LDPM, surrogates), reused unless changed here. Code: `results/cia_v5/lsma/screen.py`. State and
the five bullets: `STATE.md`.

## 1. Regime and design

P5's frozen-head regime as in Q4: EuroSAT ResNet-18 features, `runner.federation(48, EVALUATION_LAYOUT=42, 20,
PUBLIC_SUBSET)`, panel `audit.panel(48)` (32 candidates, top 5), `T = 10` rounds, batch 32, 32 active clients per run
(16 non-candidates always, 16 candidates IN).

**Replicates `R = 64`** (A0 item 4: at `R = 32` the gate cannot read a 0.05 difference between differently trained
arms, power 0.72; at `R = 64` 0.98): block 1 is P5's design (`formal_cia.design()`, replicates 0-31, seeds
`formal_cia.replicate_seeds(j)`, mechanism streams as Q4's `mechanism_rng`), so block-1 runs of existing arms
reproduce P5's and Q4's committed runs; block 2 is a second balanced complementary-pair design
(`balanced_design(32, 32, seed=2026120402)`, replicates 32-63) with seeds `SeedSequence([2026120402, j - 32])
.generate_state(3)` and mechanism streams `default_rng([SeedSequence([2026120402, j - 32, 4]).generate_state(1)[0],
client, purpose])`. Pairs are `(2p, 2p + 1)` over all 64 replicates (32 pairs; the pair jackknife uses `t_31`).
**No private randomness is shared between worlds**: every replicate has its own client, noise, count-release and
mechanism streams; a candidate's IN and OUT trials come from different replicates.

**Reading at `R = 32` too.** Roadmap decision 5 states "beats" at `R = 32`. The gate is read on all 64 replicates; the
same gate on block 1 alone (P5's design) is reported. ~~If the two readings disagree on pass/fail, S1 records
"ambiguous", writes `ESCALATION.md` and does not open S2 or S4.~~ **Amended 2026-12-04 by owner decision 2(b) (ROADMAP
Section 10), after the runs and before any analysis:** the gate is read at `R = 64`; the `R = 32` reading (block 1) is
reported alongside, and a disagreement is reported, not escalated.

## 2. Arms

Server step for FedAvg-type arms: `experiments/frozen_head/fedavg.py` (clip each client update to `C`, release `theta
+ eta_s (sum / N + N(0, (z C / N)^2 I))`, `N = 32`). `z` at level `mu` is P5's global-DP multiplier
(`formal_cia.noise_multiplier("gdp", mu)`: 6.325, 3.162, 1.581, 0.791 for `mu` 0.5, 1, 2, 4); `free` is `z = 0`.

| Key | Arm | Levels | Hyperparameters | Role |
|---|---|---|---|---|
| `gdp` | global DP (FedAvg), `free` = vanilla | 0.5, 1, 2, 4, free | `formal_cia.selection` (P5) | reference; vanilla check |
| `mp` | metric privacy (P5's `calibration="metric"`) | 0.5, 1, 2, 4 | P5 | reference |
| `pn` | prior-neutral update (Q4) | 0.5, 1, 2, 4, free | P5 (as Q4) | within-client baseline (gate) |
| `la` | logit adjustment `tau = 1` (Q4) | 0.5, 1, 2, 4, free | P5 (as Q4) | within-client baseline (reported) |
| `ldpm` | LDPM Algorithm 1 (Q4, same `sigma_L` rule) | 0.5, 1, 2, 4, free | P5 (as Q4) | published label-channel baseline (reported) |
| `lsma` | LSMA (DESIGN.md Section 1), counts noised once | 0.5, 1, 2, 4, free (no server noise) | tuned, Section 3 | the defense |
| `ctrl` | LSMA with class sums divided by `N = 32` instead of `n~_c` | 0.5, 1, 2, 4, free | tuned, Section 3 | arm-5 control (gate) |
| `ig` | InferGuard-style filter: each clipped update scaled to at most 1.5x the norm of the coordinate-wise median update, then the FedAvg/global-DP server step | 0.5, 1, 2, 4, free | P5 | reported only (no formal guarantee: the median is data-dependent) |

`lsma` and `ctrl`: per-class clipping at `C_lsma`, Gaussian noise `N(0, (z C_lsma)^2 I)` on every class sum (drawn in
class order every round from the run's noise stream, whether or not the class has holders), uniform class weights,
holder threshold `s = 4`, count noise `s_n = 2 sqrt(10)`, floor `m = 4`; counts over the run's active clients, drawn
once from the mechanism stream (purpose 6). A client with no held class sends nothing. Formal `mu` reported per level
(DESIGN.md Section 3, `lsma.lsma_mu(10, z, 10)`); for `ctrl` the same sensitivity holds with fixed denominator.

Run counts: 8 arms, 39 configurations x 64 replicates = 2,496 screen runs (block-1 `gdp`, `mp`, `pn`, `la`, `ldpm` runs
recompute committed P5/Q4 runs with the extra logging).

**Declared extension (accuracy only, before any attack score).** If a gate target (Section 5) lies outside the
accuracy range of `lsma` or `ctrl` (the full design or any leave-one-pair-out subset), the arm gets one more level
outside its range (`mu = 8`, `z = 0.395`, if the target is above the range; `mu = 0.25`, `z = 12.65`, if below),
decided from accuracies alone; one extension per arm, then "not testable".

## 3. LSMA tuning (tuning layout, accuracy only)

As B4/P5 selected FedAvg's hyperparameters: tuning layout 43, `runner.federation(48, 43, 20, TUNING_SUBSET)`, all 48
clients active (`N = 48`), tuning seeds 0 and 1 (client seed `1000 + r`, noise seed `2000 + r`, count stream
`default_rng([3000 + r, 6])`), selection by the best mean final pooled local-test accuracy over the two seeds
(`runner.select`'s criterion and tie order), per setting `free`, `mu` 1, 2, 4 (`mu` 0.5 takes `mu` 1's), separately for
`lsma` and `ctrl`.

Grids (`C_lsma = clip_multiplier x` the median round-0 norm of the per-class contributions on the tuning layout from
the public-only head, at the variant's local parameters):
- `lsma1` (one step, `u = -mean class-c gradient`): `server_lr` in {1, 3, 10, 30, 100}; `clip_multiplier` in {0.5, 1}.
- `lsmak` (class-sliced, `k` SGD steps on class-`c` batches): `k` in {2, 8}; `local_lr` in {0.05, 0.2}; `server_lr` in
  {1, 3, 10}; `clip_multiplier` in {0.5, 1}.

**Variant choice** (DESIGN.md Section 5): for `lsma`, the variant whose per-setting best tuned accuracies have the
higher mean over the four settings; `ctrl` uses the same variant (its own grid point per setting). Recorded in
`results/cia_v5/lsma/tuning.json` before any screen run.

## 4. What each run records

Q4's fields (pooled shadow losses rounds `0..T`, server-test accuracy per round, per-client local-test min/p10/median,
seeds, membership, active set, config, mechanism statistics, presence-only and label-mix surrogate losses) plus A0's
per-class observables (`results/cia_v5/attackers/head_runs.observe`): per-class shadow losses per candidate and round,
public-probe class-mean logits per round, final per-class server-test accuracy; and the shadow class counts. `lsma` and
`ctrl` also record the released counts `n~`, the true holder counts and the clipped fraction per round.

## 5. Analysis and gate

1. **Reproduction first** (Section 6); otherwise stop with `ESCALATION.md`.
2. **Vanilla check:** the standard attacker (2d) on `gdp-free` (all 64 replicates) must reach AUC >= 0.65, else
   "attacker blind": stop.
3. **Attackers** (A0 suite, each one-dimensional per candidate, calibrated, leave-one-replicate-out): (2a)
   class-resolved, (2b) label-mix surrogate (losses after rounds 1..T on the label-mix public surrogate), (2c)
   sample-size, (2d) standard on all checkpoints 1..T. Update alignment is not used (A0 item 1).
4. **Curves:** each arm's levels (with `free`), linear in mean final server-test accuracy, no extrapolation
   (`formal_cia.matched`, its testability labels; pair jackknife at 97.5% over 32 pairs).
5. **Targets:** 0.843 and 0.714 (P5's) and the high-accuracy target **0.900** (global DP's lowest-noise level, `mu = 4`,
   in P5's committed runs: 0.900).
6. **Strongest attacker at a target:** the one of (2a)-(2d) with the highest matched AUC on `lsma` at that target; every
   gate comparison at that target uses it on both arms. All four are reported.
7. **G-S1 at a target** (all with the strongest attacker, all 32 candidates):
   1. `lsma - gdp` at most -0.05 with the 97.5% interval below 0;
   2. `lsma - mp` at most -0.05 with the interval below 0;
   3. `lsma - pn` at most -0.03 (point estimate; interval reported);
   4. `lsma - ctrl` at most -0.03 (point estimate; interval reported).
   A target where any of the five curves is not testable is "not testable" there (PN's committed range ends at 0.866,
   so 0.900 is expected to be not testable). **G-S1 passes** if all four hold at one testable target and the vanilla
   check passed; it is "not testable" if no target is testable; otherwise it fails.
8. **Kill (ROADMAP S1):** "LSMA within 0.03 of PN" (condition 3 fails at every testable target) closes LSMA with a
   report. "The gain only on targets with no rare class held": rare-class targets are candidates holding (at least
   `s = 4` records) a class with at most 3 holders among the 48 clients; computed from the layout before any run,
   **this panel has none** (fewest holders of any class: 22). The rare-class row is reported as empty and the clause
   cannot be evaluated here; if G-S1 otherwise passes, this is stated in `ESCALATION.md` for the owner (S4 may still
   open; S2 waits on A0's cap escalation in any case).
9. **Reported:** top-5 rows; TPR at 1% and 5% FPR (1% rests on about 10 false positives at `R = 64`); `d'` ratios
   (reference AUC >= 0.55); lowest-client and per-class accuracy at each target; formal `mu` of LSMA against global DP
   at matched accuracy; `la - gdp`, `ldpm - gdp`, `ig - gdp`, `ctrl - gdp`, `lsma - la`; the block-1 (`R = 32`) gate.

## 6. Reproduction checks

1. Block-1 `gdp`, `mp` runs against P5's committed runs, and block-1 `pn`, `la`, `ldpm` against Q4's: pooled shadow
   losses within 1e-4; final accuracy within one test record of 1,350.
2. **Q4's PN row** recomputed from the block-1 `pn` and `gdp` runs with Q4's attacker and statistic, to 3 decimals:
   PN - GDP -0.032 [-0.079, +0.015] at 0.843 and +0.007 [-0.028, +0.043] at 0.714 (ROADMAP Section 8: "S1: Q4's PN
   row").
3. P5's `gdp-mu2` AUC 0.639 from block 1.

Any failure: `ESCALATION.md`, no gate.

## 7. Cost

About 2,500 screen runs plus about 340 tuning runs on CPU, 16 single-thread workers; A0's head runs took about 2 s each,
so about 1-2 CPU-hours in total. No GPU.
