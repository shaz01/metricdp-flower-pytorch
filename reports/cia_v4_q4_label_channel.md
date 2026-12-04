# CIA roadmap v4, Q4: label-channel head screen (prior-neutral update)

Package Q4 of `research/cia_roadmap_v4/ROADMAP.md` (direction G3; P6 stage 1), Agent L, branch
`feature/cia-v4-label-channel`, on the CUDA laptop's CPU. Gate "not testable"; closed by the owner on 2026-12-01
(ROADMAP Section 10 decision 7): the label-channel direction closes with this report and the CNN stage does not open.
Not merged by Agent L.

All numbers come from committed artifacts in `results/cia_v4/label_channel/`: `STATE.md` (design and log),
`PROTOCOL.md` (fixed before any code or run), `analysis.json` (from `screen.py`), and the 992 runs in `results/`.

## 1. Question

D-1 (roadmap v3): on label-skewed data, client inference is mostly label-mix inference. Can a client-side defense
that hides the label mix, the prior-neutral update (PN), beat global DP at matched accuracy by at least 0.05 AUC,
stay within 0.03 of LDPM (the label-distribution-privacy baseline), and beat a data-minimization arm by 0.03 (so that
the effect is the label channel, not training on less data)?

## 2. Design

- **Regime:** P5's frozen-feature head (ResNet-18 features of EuroSAT, linear head, 20 public images, `T = 10`,
  `n = 48`, 32 active), randomized inclusion with P5's design seed 2026103001, `R = 32`, server-side client-level
  DP-FedAvg at P5's levels `mu` 0.5, 1, 2, 4 and noise-free.
- **Arms** (local training only; the server step is global DP's in every arm): global DP (reference); PN (each
  client trains on a fixed class-balanced subset, `s = 4` per class, of the classes whose once-noised count passes
  `tau = 2 sigma_h`, `sigma_h = 10 sqrt 2`); data minimization (DM, a random subset of the same size); LDPM's local
  Algorithm 1 at the matched label guarantee (`gamma* = 4.38` at `m = 10`, `sigma_L = 12.2`); RR-Label; logit
  adjustment (LA). 30 configurations, 960 runs, plus a 32-run RR-Label reading pilot.
- **No private randomness is shared between worlds:** each replicate draws its seeds from `(design seed, j)` and the
  mechanisms' client-side randomness from `(design seed, j, 4)`; a candidate's IN and OUT trials come from different
  replicates.
- **Attackers:** P5's calibrated attacker on the shadow-loss trajectory (gated); a presence-only surrogate (public
  records matching only the candidate's class set) and a label-mix surrogate (public records with its class counts);
  C1's defense-aware attacker on LA.
- **Reproduction first:** new global-DP and vanilla runs match P5's committed runs (shadow losses within 4.8e-5; one
  run one test record off, inside the stated tolerance); P5's `gdp-mu2` AUC 0.639 to 3 decimals; the LDPM accountant
  reproduces LDPM's Section 5.2 (`gamma` 13.37 at `T = 1200`, 19.08 at `T = 2000`, around the paper's 16).

## 3. Gate

G-Q4 (verbatim): "at one of P5's targets: at least 0.05 below global DP; no worse than LDPM by more than 0.03; at least
0.03 below the data-minimization arm. If the presence-only attacker is within 0.03 of the full attacker on PN, the
protocol reports "presence channel open"." Targets 0.843 and 0.714. A target outside any of the four curves (PN, global
DP, LDPM, DM) is not testable and never a pass.

## 4. Results

**G-Q4: not testable.** LDPM at the matched label guarantee reaches accuracy 0.129-0.338 at the DP levels and 0.597
noise-free, so neither target lies on its curve and condition 2 cannot be evaluated.

**Condition 1 fails at both targets regardless** (PN minus global DP, pair jackknife 97.5%):

| Target | PN - GDP | `d'` ratio | PN - DM | DM - GDP | Presence-only - shadow attacker on PN |
|---|---|---|---|---|---|
| 0.843 | -0.032 [-0.079, +0.015] | 0.77 | -0.049 [-0.113, +0.015] | +0.017 | -0.026 [-0.077, +0.025]: **presence channel open** |
| 0.714 | +0.007 [-0.028, +0.043] | - | -0.003 [-0.045, +0.039] | +0.011 | -0.067 [-0.122, -0.012] |

- The label-mix surrogate equals the shadow attacker on PN (+0.002 at 0.843, -0.008 at 0.714): what remains of PN's
  leakage is label-set and label-mix information, as D-1 predicts, and PN does not remove it.
- PN keeps 2.9 classes and 11.5 records per client on average (2.8% of clients empty; 42 failure events over all
  runs). PN's label guarantee: `mu_h = 1.0` for 10 count changes (`delta_F` bound 0.455).
- Training on about 12 records per client (DM) does not by itself reduce leakage at matched accuracy (+0.017 / +0.011
  against global DP).
- Lowest-client accuracy at 0.843: PN 0.614, global DP 0.653.

**Reported, not gated:**
- LA minus global DP: -0.038 [-0.055, -0.022] at 0.843 and -0.038 [-0.059, -0.017] at 0.714; the interval is below 0
  but short of 0.05. C1's defense-aware attacker on LA at `mu` 2 gives 0.626 against the shadow attacker's 0.603.
- RR-Label minus global DP: +0.004 / -0.007.
- RR-Label reading (b) pilot: accuracy 0.385 (`mu` 2) and 0.782 (noise-free), against reading (a)'s 0.604 and 0.884
  on the same replicates.

## 5. Anomalies and deviations

- One reproduction run (`gdp-mu0.5_n48_r07`) differs from P5 by one test record in accuracy (0.00074), inside the
  tolerance fixed for Q6a-0 (Amendment 1) and reused here.
- LDPM at the matched label guarantee is far below both targets: a guarantee as strong as PN's costs LDPM most of the
  model's accuracy in this regime, so the "no worse than LDPM" condition has no matched point.

## 6. Conclusions

- **The prior-neutral update does not beat global DP at matched accuracy** in the frozen-head regime: -0.032 at 0.843
  (interval contains 0) and +0.007 at 0.714. The gate is "not testable" because LDPM cannot reach the targets, but
  condition 1 fails at both targets, so no outcome of condition 2 would have produced a pass.
- **Presence channel open at 0.843:** which classes a client trains on stays visible, and the presence-only attacker
  recovers most of the leakage. Hiding counts without hiding the class set leaves the label channel open; fill-in
  (decision 2b) would be the only remaining variant and is not opened.
- Logit adjustment is the only arm with an interval below 0 at both targets (-0.038), short of the 0.05 bar.
- **Decision 7:** the label-channel direction closes; the CNN stage does not open.

## 7. Cost

992 frozen-head runs on the CPU (6 workers at nice 19), about 13 minutes wall clock. No GPU.
