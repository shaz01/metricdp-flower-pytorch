# Q6a-0 protocol: cohort decoding on the frozen head

Fixed 2026-11-30, before any Q6a-0 code or run. Hypothesis, design summary and gate: `STATE.md`. Roadmap:
`research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q6) and decision 9; `research/cia_roadmap_v4/PROPOSAL.md` Sections 3-5.
Code: `results/cia_v4/cohort/head/cda_head.py`.

## 1. Runs

P5's `formal_cia.execute` path (`experiments/frozen_head/formal_cia.py`), reused through its functions without
editing them: federation `runner.federation(48, EVALUATION_LAYOUT, 20, PUBLIC_SUBSET)`, panel `audit.panel(48)`,
design `formal_cia.design()`, seeds `formal_cia.replicate_seeds(j)`, hyperparameters `formal_cia.selection`, noise
`formal_cia.noise_multiplier("ss", level)`, `fedavg.run(..., sampling_rate=0.25, sampling_seed=..., record_thetas=True)`.

| Config | Hyperparameters | Noise multiplier | Runs |
|---|---|---|---|
| `ss-mu0.5`, `ss-mu1`, `ss-mu2`, `ss-mu4` | P5's `ss` at that level | P5's | 4 x 32 |
| `ss-free` | `formal_cia.selection(48, "vanilla", 0)` | 0 | 32 |

Each run record has every field of P5's records plus:
- `probe_class_losses`: `(T + 1) x 10`, the mean cross-entropy of the released head after rounds `0..T` on the
  probe-set records of each class (round 0 = the public-only head);
- `probe_class_counts`: records per class in the probe set;
- `client_class_counts`: each of the 48 clients' training-record counts per class (for diagnostics only; the attacker
  uses shadow samples, Section 3).

The probe set is the evaluation layout's server-test split (`fed["server_test"]`, part of the public EuroSAT test
split), already standardized like the clients' features.

Output `results/cia_v4/cohort/head/results/runs/<config>_n48_r<jj>.json`. Up to 8 single-thread CPU workers.

## 2. Reproduction checks (before the analysis)

1. `cohort_decoding.py` C1 at `r` 0.000773 gives 0.431 and `diagnostics.py` P3's every-round gate +0.097
   [0.042, 0.151] (done at setup; regenerated outputs differ from the committed ones by at most 4.5e-13).
2. **Feature cache.** This laptop extracts its own ResNet-18 features (`experiments/frozen_head/features.py`, CPU),
   so fingerprints will differ from P5's (float32 rounding across CPUs, as P5's Amendment 1). The four `ss-mu*`
   configurations reuse P5's seeds, so each new run must reproduce its committed P5 run
   (`results/cia_v3/formal_cia/results/runs/`): final server-test accuracy equal, every shadow loss within 1e-4
   (P5 Amendment 1's tolerance), the same `sampled_by_round`. Then P5's analysis code on the new `ss-mu2` runs gives
   the sampling-aware AUC 0.648 and calibrated AUC 0.554 to 3 decimals.
3. If either fails: `ESCALATION.md`, no gate.

## 3. The cohort-decoding attack (CDA)

The attacker sees every released head, holds each candidate's shadow sample (P5's, 10% of its training records) and the
probe set, and never sees the schedule, the updates or the server's randomness.

Notation: replicate `r`, round `t = 1..T`, probe drop `D[r, t] = L[r, t-1] - L[r, t]` (10 classes); candidate `k`'s
label-mix estimate `pi_k` = class proportions of its shadow sample; sampled set `S[r, t]` (known for references only).

1. **Fit (references).** For evaluation replicate `r`, the other 31 replicates are references. Their cohort histograms
   `h[r', t] = sum over candidates k in S[r', t] of pi_k` (non-candidates' mixes are unknown to the attacker and stay in
   the residual). Least squares `D[r', t] = b_t + G h[r', t] + e`, with a round intercept `b_t` (10-vector per round) and
   one `G` (10 x 10) shared by all rounds, ridge `lambda = 1e-6 x trace(H^T H) / 10` on `G` only. `S_e` = residual
   covariance (with a `1e-9 x trace / 10` floor).
2. **Decode (evaluation replicate).** For candidate `k` and round `t`, the other candidates' participation is unknown:
   each other candidate is in the cohort with probability `p = q / 2` (IN with probability 1/2, sampled with `q`), so
   `m_k = p sum_{j != k} pi_j`, `V_k = p (1 - p) sum_{j != k} pi_j pi_j^T`. With `Sigma_k = S_e + G V_k G^T`,
   `mu_0 = b_t + G m_k`, `mu_1 = mu_0 + G pi_k`:
   `LLR[k, r, t] = log N(D[r, t]; mu_1, Sigma_k) - log N(D[r, t]; mu_0, Sigma_k)`, and the posterior
   `p[k, r, t] = sigmoid(LLR + log(q / (1 - q)))`.
3. **Realized `d'` (gate metric).** For candidate `k`, over its 16 IN replicates and 10 rounds:
   `AUC_k` = AUC of `LLR[k, r, t]` separating rounds with `k` in `S[r, t]` from rounds without, and
   `d'_k = sqrt(2) Phi^-1(AUC_k)`. Gate statistic: `median_k d'_k` over the 32 candidates at `ss-mu4`.
   Reported alongside: the mean-difference `d'` (difference of means over pooled SD), the 10th/90th percentiles, the
   top-5 median.
4. **Decoded-schedule attacker (reported).** P5's every-round statistic with `p[k, r, t]` in place of the schedule,
   `z = sum_t (p_t - q)(d_t - dbar_t)` on the shadow-loss drops, for IN and OUT trials alike (no simulated schedules
   needed: the decoder runs the same way whether or not the target trained), divided by its SD and appended to the
   calibrated attacker's 10 loss features (`formal_cia.scores`' construction). Reported next to P5's calibrated
   (blind) and sampling-aware (known schedule) attackers on the same runs, with C3's model prediction
   (`cohort_decoding.c3`'s formula at the realized median `d'`, `T = 10`, the realized contrast) for comparison.

## 4. Decision

- **Gate:** median realized per-round `d'` of CDA at `ss-mu4` at least 0.8: "threat plausible, Q6a may open (GPU)".
  Below 0.8: "bounded": C2's channel is not measurable through probe losses at this level, and the paper's T-A
  statement stands with that bound. Either way the package stops and reports to the owner.
- **Why `ss-mu4`:** Q6a-0 decides whether to spend GPU on the CNN (Q6a), whose composite levels have vacuous
  guarantees and little noise relative to the update signal. Of P5's levels, `ss-mu4` is the least noisy, and it lies
  in the accuracy range of P5's matched comparisons (it and `ss-mu2` bracket P5's 0.714 target). The other levels and
  `ss-free` are reported, not gated; they show how realized `d'` depends on noise.

## 5. Cost

160 head runs of a few seconds each (P5: 832 runs in 0.32 CPU-h), plus a one-time feature extraction (CPU, about
27,000 + 2,700 images) and the analysis (seconds). Runs use at most 8 CPU threads so Q1's GPU workers keep their data
loaders.

## Amendment 1 (2026-11-30, owner decision on ESCALATION.md, before the gate was computed)

The owner chose ESCALATION.md option 1, "accept the tolerance". Section 2 item 2's accuracy check becomes: final
server-test accuracy equal to P5's within one test record (1/1,350), with every shadow loss within 1e-4 and identical
`sampled_by_round` as before. The one run outside exact equality (`ss-mu0.5_n48_r11`, 0.48074 against 0.48148) is
recorded; the cause is the feature cache (this laptop's is bit-identical to B4's, P5 used the owner PC's). Nothing
else changes.
