# CIA roadmap v4, Q6a-0: cohort-decoding screen on the frozen head

Package Q6a-0 of `research/cia_roadmap_v4/ROADMAP.md` (direction G8; design `research/cia_roadmap_v4/PROPOSAL.md`),
Agent L, branch `feature/cia-v4-cohort`, on the CUDA laptop's CPU. Gate "bounded"; accepted by the owner on 2026-12-01
(ROADMAP Section 10 decision 6, recorded on `feature/cia-v4-every-round`): Q6a (CNN) and Q6b stay closed. Not merged by
Agent L.

All numbers come from committed artifacts in `results/cia_v4/cohort/head/`: `STATE.md` (design and log), `PROTOCOL.md`
(fixed before any run, with Amendment 1), `ESCALATION.md`, `analysis.json` (from `cda_head.py`), and the 160 runs in
`results/`.

## 1. Question

Z1 found that a participant without the sampling schedule cannot recover client subsampling's every-round leakage from
shadow losses. On label-skewed data each round's update carries the sampled cohort's aggregate label mix. Can a
participant decode from the released models' per-class losses on a public labeled probe set when the target was
sampled (the cohort-decoding attack, CDA), and so turn a secret schedule into a known one?

## 2. Design

- P5's frozen-head regime (ResNet-18 features of EuroSAT, linear head, 20 public images, `T = 10`, `n = 48`, 32
  active), randomized inclusion with P5's design seed 2026103001, `R = 32`, Poisson client sampling at `q = 0.25` with
  P5's `ss` noise at `mu` 0.5, 1, 2, 4, plus sampling without noise (`ss-free`). 160 runs. Every run also records each
  released head's per-class cross-entropy on the probe set (the public server-test split) at rounds 0-10.
- **CDA:** per round, a decoder fitted leave-one-replicate-out on the attacker's reference replicates (cohorts known)
  maps per-class probe-loss drops to the log-likelihood ratio that the target was in the cohort.
- **Gate metric:** per candidate, the realized per-round `d' = sqrt(2) Phi^-1(AUC)` of the CDA statistic between
  sampled and unsampled rounds over its IN replicates; median over the 32 candidates, at `ss-mu4` (fixed before any
  run).
- **No private randomness is shared between worlds:** each replicate draws its seeds from `(design seed, j)`; a
  candidate's IN and OUT trials come from different replicates.
- **Reproduction first:** the diagnostics regenerate their committed outputs (to 4.5e-13); the new runs match P5's
  committed `ss` runs (shadow losses within 7.3e-5, schedules identical, P5's `ss-mu2` AUCs 0.554 and 0.648 to 3
  decimals).

## 3. Gate

"The median realized per-round `d'` of the cohort-decoding attack (CDA) is at least 0.8." Otherwise "the threat is
reported as "bounded" (C2's channel is not measurable through probe losses), and the paper's T-A statement stands with
that bound."

## 4. Results

**Gate: bounded.** Median realized per-round `d'` at `ss-mu4`: **0.495** (10th-90th percentile 0.244-0.784; top-5
median 0.472; mean-difference `d'` 0.426), below 0.8.

| Level | Accuracy | Median realized `d'` |
|---|---|---|
| `ss-mu0.5` | 0.353 | 0.195 |
| `ss-mu1` | 0.515 | 0.299 |
| `ss-mu2` | 0.657 | 0.393 |
| `ss-mu4` | 0.788 | 0.495 |
| `ss-free` (no noise) | 0.918 | 0.605 |

Even without noise the realized `d'` is about half of PROPOSAL.md C2's bound for an observed histogram (median 1.20).

**The decoded schedule adds nothing to the attack** (`ss-mu4`, all candidates, pair jackknife 97.5%):

| Attacker | AUC | TPR at 1% FPR |
|---|---|---|
| Blind (standard calibrated, all rounds) | 0.592 [0.558, 0.627] | 0.025 |
| Decoded schedule (CDA posterior) | 0.594 [0.557, 0.630] | 0.025 |
| Known schedule | 0.693 [0.661, 0.726] | 0.045 |

C3's Gaussian model predicts 0.545 at the realized `d'` and 0.703 with the known schedule (observed 0.693).

## 5. Anomalies and deviations

- One reproduction run (`ss-mu0.5_n48_r11`) was one test record off in accuracy (0.48074 against P5's 0.48148).
  `ESCALATION.md` was written; the owner accepted a one-record tolerance (PROTOCOL.md Amendment 1), committed before
  the gate.
- The feature cache extracted on the laptop is bit-identical to B4's (fingerprints `30ee5d8828e2339c`,
  `cdd8f364245a012b`).

## 6. Conclusions

- The cohort label mix is only weakly visible through released models' per-class probe losses: realized per-round
  `d'` 0.495 at `ss-mu4` and 0.605 without noise, against 0.8 needed and 1.20 if the histogram were observed.
- A participant who decodes the schedule this way gains nothing over a blind attacker (0.594 against 0.592); the
  known schedule's 0.693 stays out of reach.
- The paper's T-A statement on subsampling stands with this bound (Q3 write-up, Section 4(b)). Limit: measured on the
  frozen head only; the CNN (Q6a) was not run, by the gate.

## 7. Cost

160 frozen-head runs on the CPU, about 1.5 CPU-minutes (6 workers), plus feature extraction. No GPU.
