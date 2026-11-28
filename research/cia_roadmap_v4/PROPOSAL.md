# Proposal: a cohort-decoding threat and a histogram-balanced cohort defense

Written 2026-11-28 for roadmap v4 (package Q6 in `ROADMAP.md`). Design only: no training was run. The zero-GPU
evidence is `diagnostics/cohort_decoding.py`, with output in `diagnostics/cohort_decoding.json`.

**In plain words.**
1. **Threat.** A participant who evaluates each released model on a small public labeled set could read off *which
   label mix* was trained in that round. From that it could infer *which clients* were sampled. That would hand it the
   schedule that, by Z1, it otherwise lacks, and turn subsampling's protection (threat model T-A) into its reversal
   (T-B).
2. **Defense.** If the server picks each round's cohort so that the cohort's total label mix is nearly the same every
   round, there is nothing to read off. This reuses the noised label histogram of P6's design. It is known to help
   accuracy under label skew; its use against client inference is new.

## 1. Why this pair

- Z1 (`ANALYSIS.md` Section 3) shows that, without the schedule, every attacker tried stays at the standard attacker's
  level. Composite minus metric privacy is about -0.11 at 0.740, against +0.097 with the schedule. The paper's
  subsampling section therefore rests on one question: **can a participant learn the schedule from the released
  models?**
- Shadow losses alone cannot do it (C1 below). A stronger channel exists, though: D-1 says client inference on label
  skew is mostly label-mix inference, and each round's update carries the cohort's aggregate label mix.
- Neither idea is a noise rule. Both act on the signal, as `DIRECTIONS.md` Section 0 requires.

## 2. Zero-GPU evidence

**C1. Shadow-loss contrastive variants do not help** (P3 composite runs; contrast between sampled and unsampled IN
rounds, in OUT SD units, at `r` 0.000773 / 0.003092):

| Variant | Contrast |
|---|---|
| Own centering (Z1) | 0.431 / 0.354 |
| Minus the cross-candidate common mode in each run and round | 0.456 / 0.389 |
| Pooled drops of label-similar candidates, alone (best weighting) | 0.224 / 0.201 |
| Own plus half the pooled drops (best weighting) | 0.380 / 0.319 |

The shared component is only 13-20% of the per-round drop variance. The median candidate has about one label-similar
neighbour, whose drops mostly reflect its own sampling. A participant with shadow losses only stays near Z1's blind
level.

**C2. The cohort label histogram is a much stronger channel, if it can be measured.** Suppose a round's aggregate label
histogram were observed, with every other client participating at random (seed-42 layout, `q = 0.25`, 32 of 48 active).
The single-round detectability of one candidate's participation is then:

| Relative measurement noise | 10th percentile | Median | 90th percentile | Max |
|---|---|---|---|---|
| 0 | 0.45 | 1.20 | 2.72 | 3.17 |
| 5% | 0.45 | 1.19 | 2.70 | 3.15 |
| 20% | 0.41 | 1.12 | 2.44 | 2.86 |

The largest clients, the worst-case targets under v2's rules, are the most decodable.

**C3. What a decoded schedule would be worth.** Using Z1's Gaussian model, a schedule decoded at per-round quality
`d'` gives the every-round attacker:

| Schedule | AUC on the composite |
|---|---|
| Known | 0.829 |
| Decoded, `d'` 0.45 | 0.573 |
| Decoded, `d'` 1.2 | 0.677 |
| Decoded, `d'` 2.0 | 0.751 |
| Decoded, `d'` 2.7 | 0.789 |
| Decoded, `d'` 3.1 | 0.802 |

For reference: the standard attacker scores 0.582 on the composite and metric privacy scores 0.706 at 1x. At C2's
median the composite's T-A advantage would mostly vanish; for the largest clients it would reverse.

**The caveat that decides the threat.** C2 assumes the histogram is *observed*. The attacker actually observes
per-class loss changes on a probe set, which depend on the histogram nonlinearly and carry DP noise and optimizer
noise. The committed runs log only the aggregate test loss, so this mapping is untested. Q6a measures it.

## 3. The threat: cohort-decoding attack (CDA)

**Attacker (T-A, curious participant).** It sees every released global model and holds:
- the target's shadow sample, as in every v2/v3 attack;
- a public labeled probe set (we use the EuroSAT test split, which every run already evaluates);
- label-mix estimates for the candidates (from shadow samples, or label-matched surrogates as in D-1).

It never sees the schedule, updates, or the server's randomness.

**Steps.**
1. Each round `t`, compute the per-class probe-loss drop `Delta_t` (10 numbers).
2. Fit a linear map `Delta_t ~ G h_t + b` from cohort label histograms `h_t` to probe drops on reference runs. These
   are the attacker's own LiRA-style references, with known cohorts; in our audit, the other replicates.
3. Decode the per-round posterior `p_t` that the target was in the cohort, under a Bernoulli(`q`) prior over the
   candidates' label mixes: a 10-dimensional linear-Gaussian model, solved per candidate.
4. Score the target with P3's every-round statistic, using `p_t` in place of the true schedule:
   `z = sum_t (p_t - q)(d_t - dbar_t)`.

**Novelty** (`tables/cohort_novelty_hits.csv`, OpenAlex 2026-11-28). The pieces are known separately:
- label leakage from aggregated gradients (INFOCOM 2024; a 2026 Neural Networks paper on label distributions);
- server-side reconstruction of the participant matrix (Lam et al. 2021).

A participant decoding cohorts from *released global models* and feeding them into a client-inference attack was not
found.

## 4. The defense: histogram-balanced secret cohorts (HBSC)

**Mechanism.**
1. Once, before round 1, each client releases a Gaussian-noised label histogram, exactly as in P6's prior-neutral
   update (`research/cia_roadmap_v3/label_channel/DESIGN.md` Section 2; `sigma_h` from its parameter guidance).
2. Each round, the server draws the cohort from Poisson(`q`) sampling conditioned on the cohort's aggregate noised
   histogram lying within a tolerance of the population's expected histogram (rejection sampling; the tolerance is a
   protocol parameter).
3. The server keeps the schedule secret. Aggregation is the composite's: logit adjustment, noise `r C` on the average.

**Why it should work.** If every round's cohort carries the same label mix, `h_t` is nearly constant and C2's channel
closes. A target's inclusion is compensated by excluding label-similar clients. It should also help accuracy, which
is why class-balanced client selection exists (Fed-CBS 2023; Yang et al. 2021).

**What it costs or breaks.**
- **Formal accounting.** Conditioned sampling is not Poisson, so the standard amplification theorem does not apply.
  The schedule depends on the noised histograms only, so it is post-processing of a DP release, but the amplified
  client-level bound must be re-derived or stated as unamplified. In the CNN regime the guarantee is vacuous anyway.
- **T-B is untouched.** A schedule-knowing attacker sees the same per-round contribution as before.
- **Rare classes.** Balancing can under-sample clients that hold rare classes, so lowest-client accuracy must be
  reported.

**Novelty.** Class-balanced selection is published for accuracy. Its use as a defense against cohort decoding or
client inference was not found.

## 5. Tests and gates (package Q6)

| Step | Where | Design | Gate (fixed before runs) | Cost |
|---|---|---|---|---|
| Q6a-0 | owner PC, CPU | P5's frozen-head regime with subsampling (`q = 0.25`), every round, per-class probe losses logged; fit `G`, measure the realized per-round `d'` of CDA | Proceed if the median realized `d'` is at least 0.8, the level where C3 predicts AUC 0.625 or more | minutes of CPU |
| Q6a | compute server | EuroSAT: the composite at P3's two levels (`design_seed = 2`, `R = 32`), every round, per-class probe losses | **Threat confirmed** if CDA brings composite minus metric privacy at 0.740 to above -0.05 (the T-A advantage gone). Reported for all candidates and the top decile | 64 runs, 3-7 GPU-h |
| Q6b | compute server, only if Q6a confirms | HBSC composite at 2-3 levels, same design | **Defense passes** if, under CDA and the best Z1 blind attacker, HBSC minus metric privacy at 0.740 is at most -0.05 with the interval below 0, at no more than 1 pp lower lowest-client accuracy than the composite. T-B reported, not gated | 64-96 runs, 5-10 GPU-h |

Total cap: 20 GPU-h. If Q6a-0 fails, the threat is reported as "bounded" (C2's channel is not measurable through probe
losses), and the paper's T-A statement stands with that bound.

## 6. How this relates to the other defenses

- HBSC defends only under T-A. Under T-B, the candidates remain Q4 (the label-channel update) and Q5 (personalization),
  which reduce a client's footprint whatever the attacker knows about the schedule.
- For the paper, Q6a alone matters most. Either outcome settles whether subsampling's T-A protection survives a
  realistic participant.
