# L1 protocol: LSMA on fixed features, two further panels

Fixed 2026-12-06 by Agent L, before any L1 tuning or screen run. Sources: `research/cia_roadmap_v6/ROADMAP.md`
Section 2 (L1) and Section 10 decision 1; S1's protocol `results/cia_v5/lsma/PROTOCOL.md` (reused unless changed here);
the LSMA design `research/cia_roadmap_v5/lsma/DESIGN.md`; the v5 measurement standard (`research/cia_roadmap_v5/ROADMAP.md`
Section 2). Code: `results/cia_v5/lsma/screen.py` with `FROZEN_HEAD_DATASET` set (`cifar10` or `eurosat_rare`). State and
the five bullets: `STATE.md`.

## 1. Panels

Both panels use S1's regime: 48 slots, label-Dirichlet alpha 0.3, evaluation layout 42, tuning layout 43, 32
candidates (top 5 by size plus 27 by size quantile, `select_candidates`), 32 active clients per run (16 non-candidates
always in, 16 candidates IN), `T = 10` rounds, batch 32, 20 public images (2 per class), shadow = 10% of the
candidate's training records, `R = 64` replicates (P5's block 1, S1's block 2).

**Panel C, CIFAR-10 head.** Extractor: torchvision ResNet-18 with ImageNet-1k weights (`IMAGENET1K_V1`), frozen, eval
mode, 32 x 32 images upsampled to 224 x 224, ImageNet normalization, 512-dimensional pooled output: **the same public
extractor as S1.** Reason: only the dataset changes between S1 and L1, so a difference cannot be attributed to the
feature extractor; the weights are public and were trained on records unrelated to any client's data. Clients draw
from the 50,000 training records; the 10,000 test records are halved (stratified, seed 42) into the public set and
the server test set, as for EuroSAT. The partition is the EuroSAT frontier's label-Dirichlet allocation with at least
10 records per client (the same function as v3 P2's CIFAR-10 module); the candidate panel is checked against P2's fixed
`CIFAR10_CANDIDATES` at run time.

**Panel R, rare-class head (EuroSAT features).** The base partition is S1's (label-Dirichlet 0.3, layout 42). Two
classes are then made rare: class 8 has 2 holders and class 9 has 3 holders. The holders of class `c` are the clients
with the most class-`c` records in the base partition (ties by index); every other client's class-`c` records go to
one of the holders, drawn by `default_rng([42, c])`. Other classes and records are untouched. (`experiments/
frozen_head/dataset.py`, `rare_partitions`; unit-tested.) The holders then own the whole class, so they are among the
largest clients and enter the candidate panel. A candidate is a **rare-class target** if it holds at least `s = 4`
records of a class with at most 3 holders (the roadmap's v5 Section 2 item 3); its row is reported apart in every
table. Every target of the S1 panel was non-rare (fewest holders 22).

## 2. Arms, levels, tuning

Arms: `gdp`, `mp`, `pn`, `la`, `lsma`, `ctrl` (S1's definitions; LDPM and the median filter were reported-only in S1
and are left out) at `mu` 0.5, 1, 2, 4 and `free` (no server noise; `lsma-free` and `ctrl-free` still release noisy
counts), `mp` without `free`. Run count per panel: 29 configurations x 64 replicates = 1,856 runs.

**Baseline tuning (public hyperparameters, as P5's Part A).** On each panel's tuning layout (43), at 20 public images,
all 48 clients active, settings `free`, `mu` 1, 2, 4 (`mu` 0.5 takes `mu` 1's): grid local epochs {1, 5}, local lr
{0.05, 0.2, 0.5}, server lr {1, 3, 10}, clip multiplier {0.5, 1.0}, tuning seeds {0, 1}; best mean final pooled
local-test accuracy; ties as `runner.select` (288 runs). `mp` and `pn` and `la` take `gdp`'s choice at the same
setting, as in P5 and Q4. **LSMA tuning** is S1's (`PROTOCOL.md` Section 3, 544 runs; both variants, both arms, the
variant chosen by mean best accuracy), on the same tuning layout. So LSMA and its baselines are tuned alike.

**Targets** (replacing S1's three fixed targets): the mean final server-test accuracy of `gdp` at `mu` 2 and at
`mu` 1 over the panel's 64 replicates, rounded to three decimals, written to `targets_<panel>.json` from accuracy
fields only, before any attack score is computed. (On S1's panel these are 0.843 and 0.714, the same rule.)

## 3. Attackers, metrics, vanilla check

S1's Section 5: the four attackers (2a class-resolved, 2b label-mix surrogate, 2c sample-size, 2d standard on all
checkpoints), each one-dimensional per candidate and calibrated leave-one-replicate-out; the strongest on LSMA at the
target is used on every arm of the comparison. **Vanilla check:** 2d on `gdp-free` (all 64 replicates) at least 0.65,
else "attacker blind" for that panel: stop it, write its `ESCALATION.md`. Metrics: AUC with the pair jackknife at 97.5%
(32 pairs), TPR at 1% and 5% FPR, `d'` ratio (reference AUC at least 0.55), lowest-client and per-class accuracy at the
targets, the top-5 row and the rare-class row.

## 4. Gate G-L1 (as G-S1)

Copied from the roadmap: "Gate G-L1 (as G-S1, fixed in the protocol before any run): LSMA at least 0.05 below global
DP and metric privacy and at least 0.03 below PN and the control at one accuracy target per panel, intervals below 0;
rare-class row reported apart. Untestable targets are named, not folded."

Reading (S1's Section 5, item 7): at a testable target of a panel, with the strongest attacker, all 32 candidates:
1. `lsma - gdp` at most -0.05 with the 97.5% interval below 0;
2. `lsma - mp` at most -0.05 with the 97.5% interval below 0;
3. `lsma - pn` at most -0.03 (point estimate; interval reported);
4. `lsma - ctrl` at most -0.03 (point estimate; interval reported).
A target where any of the five curves (`lsma`, `gdp`, `mp`, `pn`, `ctrl`) is not testable (outside a curve, or
a leave-one-pair-out interval cannot be formed) is **named "not testable" there and cannot pass**. The gate passes for
a panel if it passes at any testable target and the vanilla check passed; it is "not testable" if no target is
testable; otherwise it fails. The **rare-class row** (candidates holding a class with at most 3 holders) is reported
with the same four comparisons; it is not folded into the all-candidate gate. **Outcome rule (roadmap):** pass on
CIFAR-10 and on the rare-class panel: LSMA is a fixed-feature defense with a stated formal cost, and a second paper is
possible; fail on either: the report says which, and LSMA stays a single-panel result. The rare-class panel's pass is
read on all 32 candidates, and the rare-class row decides the sentence the report may write about rare classes
(supported if its `lsma - gdp` interval is below 0 as well; "a residual channel for rare-class holders" if it is not).
The `R = 32` (block 1) reading is reported alongside; a disagreement is reported, not escalated (v5 decision 2(b)).

**Declared extension (accuracy only, before any attack score)** as S1 PROTOCOL Section 2: if a target lies outside
the accuracy range of `lsma` or `ctrl`, that arm gets one more level (`mu = 8` above, `mu = 0.25` below).

## 5. Formal accounting (reported, not gated)

Per panel and level: LSMA's worst-case GDP `mu` = `lsma.lsma_mu(K = 10, z, T = 10)` (all classes held, count release
`s_n = 2 sqrt(10)` included) next to global DP's `sqrt(T) / z` at the same `z`, and at matched accuracy (the `z` of
each arm's curve interpolated at the target). The **floor's effect**: with `m = 4` and holder counts of 2-3, the
released count is `max(m, n_c + N(0, s_n^2))`; report, for the rare-class panel, the fraction of releases at the floor
and the mean ratio `n_c / n~_c` for the rare classes (the bias the floor introduces), and the per-client `mu` of the
rare-class holders (`|A_i|` classes held, `lsma_mu(|A_i|, z, 10)`).

## 6. Reproduction checks (before any L1 number is reported)

`screen.py reproduce` (EuroSAT, S1's panel): (1) S1's committed runs, read through this dataset-aware code, give P5's
global DP `mu = 2` AUC 0.639 and Q4's PN row to three decimals; (2) fresh runs of the refactored pipeline (`gdp`, `mp`,
`pn`, `la`, `lsma`, `ctrl` at `mu = 2`, replicates 0-3) match S1's committed block-1 runs: shadow losses within 1e-4
and final accuracy within one test record. Result `reproduction_eurosat.json`; `analyze` refuses to run on any panel
until it has passed.

## 7. Cost

CPU only (about 2 s per run): two panels x (288 + 544 tuning + 1,856 screen runs), about 3 CPU-hours at 6 workers.
Feature extraction for CIFAR-10 (60,000 images) and EuroSAT train (21,600) once, on CPU.
