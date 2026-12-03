# CIA roadmap v4, Q7-0: metric privacy's noise level at 8 active clients (pilot)

Package Q7-0 (ROADMAP Section 10 decision 13, recorded on `feature/cia-v4-every-round`; design memo
`research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md` on `docs/cia-v4-proposals`), Agent L, branch
`feature/cia-v4-noise-channel`, on the CUDA laptop (GPU at 50 W). Gate reading "pilot passes"; Q7 (matched accuracy)
needs a new owner decision. Not merged by Agent L.

All numbers come from committed artifacts in `results/cia_v4/noise_channel/`: `STATE.md` (design and log),
`PROTOCOL.md` (fixed before any run), `analysis.json` (from `analyze.py`), `FINDINGS.md`, and the 96 runs in
`results/`.

## 1. Question

Metric privacy's noise std is `z C / (n d_t)`, with `d_t` the maximum pairwise distance between the round's client
models. At 32 active clients no single client moves `d_t`, and the noise level reveals nothing (Q2's exploratory check,
0.46-0.52). The memo estimated from committed 32-client runs that at 6-8 clients the noise level alone identifies the
largest clients at about 0.72-0.76. The pilot asks whether that holds in a real 8-client federation, and whether the
loss attacker leaves room for a matched-accuracy comparison.

## 2. Design

- EuroSAT, M2's regime (48 slots, label-Dirichlet 0.3, layout 42, 50 rounds, 5 local epochs, clip 5, equal weights),
  randomized inclusion with `design_seed = 2`, **8 active clients** (`--in-count 8 --always-in-count 0`): 8 of the 32
  candidates IN per replicate, each candidate IN in 8 of the 32 replicates. Every round logged.
- Three configurations, 32 runs each: metric privacy and global DP at noise ratio 0.001546 (M2's 1x), and vanilla.
- **No private randomness is shared between worlds:** each replicate draws its own client and noise seeds; a
  candidate's IN and OUT trials come from different replicates.
- **Attackers** (all the v2 calibrated attacker): loss trajectory at 51 and 11 checkpoints; **blind noise level**, the
  run's mean over rounds of `||Delta_t|| / sqrt(D)` (A2's feature); oracle (logged noise std); the 50-round vector;
  combined (sum of loss and noise scores).
- **Two design changes, both before any run** (PROTOCOL.md Sections 1-2), found by the unit tests:
  1. the gated feature is the round mean, because the attacker's pooled direction cancels on a run-level 50-round
     vector (a planted channel scored 0.43);
  2. all 32 replicates instead of the memo's 16: at 16 the attacker recovered a planted channel at 0.606 and a null at
     0.522 +- 0.087, so the 0.65 threshold could not separate them; at 32, 0.719 against 0.498 +- 0.071.
- **Reproduction first:** P3's 8-IN configuration 0.694 [0.647, 0.742] to 3 decimals.

## 3. Gate

"Metric privacy's blind noise-level attacker reaches top-decile AUC at least 0.65 at 8 active clients, and global
DP's loss attacker (all candidates) is below 0.95." Read on point estimates.

## 4. Results

| Condition | Value [97.5%] | Threshold |
|---|---|---|
| Metric privacy, blind noise, top decile | **0.669** [0.461, 0.877] | at least 0.65 |
| Global DP, loss (51), all candidates | **0.780** [0.760, 0.800] | below 0.95 |

**Gate: pilot passes.**

| Attacker | Metric privacy: all / top decile | Global DP: all / top decile | Vanilla: all / top decile |
|---|---|---|---|
| Loss, 51 checkpoints | 0.765 / 0.779 | 0.780 / 0.805 | 0.767 / 0.842 |
| Blind noise level (update size for global DP) | 0.581 / 0.669 | 0.609 / 0.589 | - |
| Oracle noise level | 0.582 / 0.668 | - | - |
| Combined | 0.767 / 0.800 | 0.793 / 0.787 | - |

Accuracy: metric privacy 0.706 (lowest client 0.527), global DP 0.736 (0.565), vanilla 0.753 (0.591).

## 5. Anomalies and deviations

- The two design changes of Section 2, both before any run and recorded in PROTOCOL.md.
- The memo predicted that the largest clients raise the noise level. Measured, three of the five top-decile clients
  move it by 3.2-4.2%, one up and two down; global DP's update size moves by at most 0.4%.
- No run failed; median 488 s per run with two at once.

## 6. Conclusions

- **At 8 clients, metric privacy's noise level is a channel a participant can read** (blind estimate equal to the
  oracle), and it reaches the gate for the largest clients (0.669), against 0.589 for global DP's update size.
- **The evidence is thin.** The gate passes by 0.019 on five candidates with an interval that contains chance, and
  over all candidates global DP's update size is at least as informative (0.609 against 0.581).
- **It does not add to the loss attacker:** combined minus loss is +0.002 (all) and +0.021 (top decile) on metric
  privacy. At 8 clients the loss channel (0.765-0.780) dominates. A matched-accuracy test (Q7) would therefore compare
  mechanisms whose leakage comes almost entirely from the loss, as at 32 clients.
- **Room for Q7 exists** (the loss attacker is far from saturation, unlike the paper's 3-client setting), but the
  pilot gives no sign that the noise channel makes metric privacy leakier than global DP at matched accuracy.

## 7. Cost

96 runs, 11:14 to 17:46 (about 6.5 h wall clock, two at once, 13.0 h summed run time) at the 50 W limit.
