# CIA roadmap v5, A0: attacker suite

Package A0 of `research/cia_roadmap_v5/ROADMAP.md` (Section 3), Agent L, CUDA laptop, CPU only, 2026-12-04. Branch
`feature/cia-v5-attackers`. State and pre-stated rules: `results/cia_v5/attackers/STATE.md`. Code:
`experiments/cia/audit_attacks.py` (new functions `class_share_weights`, `class_resolved_summary`,
`sample_size_feature`, `combined_scores`; nothing existing changed), `results/cia_v5/attackers/` (`head_runs.py`,
`analyze.py`, `power.py`, tests). Numbers: `results/cia_v5/attackers/analysis.json` and `power.json`.

## Summary

- **Reproduced first:** Q1's every-round metric privacy minus global DP at 0.740, **+0.008 [-0.010, +0.027]**, to 3
  decimals from the committed run files; P5's global DP `mu = 2` AUC 0.639 from the head re-runs.
- **Item 1, alignment plus loss (Q5 vanilla, 16 replicates):** the combination does not beat the loss attacker
  (+0.015 [-0.021, +0.050]); update alignment does not join the gate suite.
- **Item 2, class-resolved loss attacker (2a), on the frozen head** (deviation 1: the committed CNN runs have no
  per-class losses): it equals the standard attacker on global DP and on metric privacy (gain at matched accuracy
  -0.006 to -0.001, every interval within +-0.015), so **A-3 stands under it** (metric privacy minus global DP +0.008
  [-0.000, +0.016] at 0.843, -0.004 [-0.018, +0.010] at 0.714, both equivalent). It joins the suite.
- **Item 3, sample-size attacker (2c):** implemented and unit-tested on a planted variance effect (AUC above 0.7 with
  the effect, 0.4-0.6 without). On the head's DP runs it is near chance (0.50-0.53); on vanilla 0.598.
- **Item 4, power:** at `R = 32` neither S1's nor S2's gate is readable for a 0.05 difference between arms that train
  differently (power 0.72 and 0.44). At `R = 64` both are (0.98 and 0.83). **S1 therefore runs at `R = 64`** (CPU,
  cheap). S2 at `R = 64` would double its screen's GPU cost (about 44-60 GPU-h against a 40 GPU-h cap, above 1.25x):
  if G-S1 passes, S2 needs the owner (`ESCALATION.md`).

## 1. Reproduction

| Number | Published | Reproduced |
|---|---|---|
| Q1, metric privacy minus global DP, 51 checkpoints, 0.740 | +0.008 [-0.010, +0.027] | +0.008 [-0.010, +0.027] |
| P5, global DP `mu = 2`, calibrated AUC (head re-runs) | 0.639 | 0.639 |
| P5, metric privacy minus global DP at 0.843 (head re-runs) | +0.008 [-0.001, +0.017] | +0.008 [-0.001, +0.017] |

The 288 head re-runs (`head_runs.py`: P5's global DP and metric privacy at `mu` 0.5-4 and vanilla, 32 replicates,
P5's design and seeds) match P5's committed pooled shadow losses within 4.8e-5 (tolerance 1e-4). The laptop's feature
cache has other fingerprints than the compute server's, as in Q4; the loss check replaces the fingerprint check.

## 2. Item 1: update alignment plus the loss attacker

Q5's 16 vanilla replicates (`q5b-vanilla`, EuroSAT, M2's regime, design seed 2), full model, every round. The
combination is the sum of the two calibrated log-likelihood-ratio scores (one dimension per trial); a joint calibrated
attacker on both trajectories is reported alongside. `R = 16`: intervals without a gate.

| Attacker | AUC [97.5% jackknife] | TPR at 1% / 5% FPR |
|---|---|---|
| Shadow loss, 51 rounds | 0.702 [0.655, 0.750] | 0.031 / 0.164 |
| Update alignment, 50 rounds | 0.703 [0.626, 0.780] | 0.062 / 0.191 |
| Sum of both | 0.717 [0.657, 0.777] | 0.059 / 0.203 |
| Joint calibrated | 0.706 [0.638, 0.774] | 0.039 / 0.184 |
| **Sum minus loss** (paired) | **+0.015 [-0.021, +0.050]** | - |
| Joint minus loss (paired) | +0.004 [-0.055, +0.063] | - |

The two scores correlate at 0.54 across trials, so they partly read the same signal. Reading: no detectable gain over
the loss attacker. Update alignment is not added to attacker (2d).

## 3. Item 2: class-resolved loss attacker on the frozen head

Attacker 2a: per candidate and checkpoint, the mean loss of its class-`c` shadow records, combined over classes with
weights proportional to the candidate's share of each class (`n_shadow,c / N_c`, `N_c` the federation's class totals),
then the calibrated attacker on the resulting one-dimensional trajectory (v4 Q7-0 rule). Weights proportional to the
shadow counts would reproduce the pooled loss; the share weights emphasise the classes where the candidate is a large
part of the class, where removing it changes the class most.

AUC per configuration (all 32 candidates):

| Configuration | Accuracy | Standard (2d) | Class-resolved (2a) | Sample-size (2c) | 2a + 2d | 2a + 2d + 2c |
|---|---|---|---|---|---|---|
| vanilla | 0.929 | 0.921 | 0.922 | 0.598 | 0.922 | 0.911 |
| global DP `mu` 4 | 0.900 | 0.726 | 0.724 | 0.533 | 0.726 | 0.722 |
| global DP `mu` 2 | 0.842 | 0.639 | 0.638 | 0.533 | 0.638 | 0.638 |
| global DP `mu` 1 | 0.711 | 0.576 | 0.571 | 0.532 | 0.574 | 0.578 |
| global DP `mu` 0.5 | 0.460 | 0.505 | 0.502 | 0.532 | 0.503 | 0.530 |
| metric privacy `mu` 4 | 0.888 | 0.708 | 0.705 | 0.522 | 0.707 | 0.701 |
| metric privacy `mu` 2 | 0.830 | 0.631 | 0.630 | 0.517 | 0.631 | 0.624 |
| metric privacy `mu` 1 | 0.635 | 0.532 | 0.525 | 0.518 | 0.529 | 0.535 |
| metric privacy `mu` 0.5 | 0.477 | 0.513 | 0.511 | 0.498 | 0.511 | 0.520 |

Metric privacy minus global DP at matched accuracy, per attacker (pair jackknife 97.5%):

| Attacker | 0.843 | `d'` ratio | 0.714 | `d'` ratio |
|---|---|---|---|---|
| Standard (2d) | +0.008 [-0.001, +0.017], equivalent | 1.06 | -0.005 [-0.015, +0.004], equivalent | 0.93 |
| Class-resolved (2a) | +0.008 [-0.000, +0.016], equivalent | 1.06 | -0.004 [-0.018, +0.010], equivalent | 0.94 |
| 2a + 2d | +0.008 [-0.000, +0.017], equivalent | 1.06 | -0.005 [-0.016, +0.007], equivalent | 0.94 |
| 2a + 2d + 2c | +0.002 [-0.006, +0.010], equivalent | 1.01 | -0.009 [-0.019, +0.002], equivalent | 0.89 |
| Sample-size (2c) | -0.015 [-0.031, +0.001] | - (reference below 0.55) | -0.015 [-0.024, -0.005] | - |

Gain of the new attacker over the standard one at matched accuracy, same mechanism:

| Attacker | Global DP 0.843 | Metric privacy 0.843 | Global DP 0.714 | Metric privacy 0.714 |
|---|---|---|---|---|
| Class-resolved (2a) | -0.001 [-0.005, +0.002] | -0.001 [-0.005, +0.003] | -0.006 [-0.014, +0.003] | -0.004 [-0.010, +0.001] |
| 2a + 2d | -0.001 [-0.003, +0.001] | -0.000 [-0.002, +0.002] | -0.003 [-0.007, +0.002] | -0.002 [-0.005, +0.001] |

**Reading (pre-stated rule: "If it raises both curves equally, the A-3 conclusion stands and the attacker joins the
suite").** The class-resolved attacker raises neither curve: on FedAvg-type mechanisms the pooled shadow loss already
carries the class information (the target's records pull the model towards its whole label mix, and the pooled loss
sums that over the classes). A-3 stands; attacker 2a joins the suite for S1, where LSMA removes the pooled mass shift
and the class-resolved view may matter. The sample-size attacker is near chance on both DP mechanisms (their
noise dominates the round-to-round variance and does not depend on who takes part) and reaches 0.598 on vanilla, where
without noise the variance comes from the clients' own updates and so moves with who takes part. 1% FPR rests on about
5 false positives (512 OUT trials): reported, not interpreted.

## 4. Item 3: sample-size attacker

`sample_size_feature`: per replicate and class, the log variance over rounds of the change in the class's mean logit
on the attacker's probe set (the 20 public images on the head), combined over classes with the candidate's share
weights; one dimension per candidate, scored by the calibrated attacker. Unit test
(`results/cia_v5/attackers/tests/test_attackers.py`): with a planted effect (variance falls with the number of IN
holders of a class) the calibrated attacker exceeds AUC 0.7; without it, 0.4-0.6.

## 5. Item 4: power of the S1 and S2 gates

Method (`power.py`): the gate interval's half-width depends mainly on how differently the two compared arms train.
For each committed comparison in S1's design (head, P5's design, `R = 32`: Q4's PN, RR-Label, data minimization and
logit adjustment against global DP, PN against DM) and S2's design (EuroSAT, design seed 2: P3/Q3's composite against
metric privacy), the half-width `h` gives the jackknife standard error `h / t_{15}`, and the power to put the interval
below 0 when the true difference is -0.05 is `Phi((0.05 - t SE) / SE)`; `R = 64` assumes the error scales as
`1 / sqrt(R)` (`t_{31}`).

| Design | Comparisons (different training) | Median half-width at `R = 32` | Power `R = 32` | `R = 64` | `R = 96` |
|---|---|---|---|---|---|
| S1 head | 10 | 0.040 | 0.72 | 0.98 | 1.00 |
| S2 CNN | 3 | 0.054 | 0.44 | 0.83 | 0.96 |

Arms that train almost identically (metric privacy against global DP) have half-widths 0.009-0.018 and full power at
`R = 32`; that is why the audit's equivalence results were readable and a defense screen's are not. Per-comparison rows
are in `power.json` (range 0.017-0.078 at S1's design).

A first, synthetic version of the check (Gaussian trajectories, independent arms) was stopped after one design: its
planted -0.05 came out at -0.024 on average (the AUC-to-effect calibration was biased), so its power numbers are not
used; its mean half-width at S1's 0.843 target, 0.042, agrees with the committed comparisons.

**Consequences (pre-stated rule: "If the gate is not readable, raise `R` before any run").**
- **S1 runs at `R = 64`**: P5's 32 replicates plus 32 from a second balanced block (its own design seed, complementary
  pairs), every arm. Decision 5 of the roadmap defines "beats" at `R = 32`; the S1 protocol therefore also reports the
  gate on P5's first 32 replicates and escalates instead of acting if the two readings disagree.
- **S2 at `R = 64`** would need about twice the screen's 22-30 GPU-h, above its 40 GPU-h cap by more than 1.25x. If
  G-S1 passes, S2 does not open without the owner (`results/cia_v5/attackers/ESCALATION.md`).

## 6. Deviations and limits

1. Item 2 ran on the frozen head, not on P3/Q1's CNN runs, which store no per-class losses or models. The CNN version
   is computed in S2, if it opens (its runs would log per-class losses).
2. Item 1 rests on 16 replicates (the committed Q5 design); its interval is not gated.
3. The power check assumes LSMA's intervals against global DP behave like the committed different-training
   comparisons, and `1/sqrt(R)` scaling.

## 7. Conclusion

The attacker suite for v5 is: the v4 calibrated attacker on every checkpoint (2d), the class-resolved loss attacker
(2a), the label-mix surrogate (2b, as committed for Q4), and the sample-size attacker (2c); update alignment is not
added. None of the new attackers changes A-3. Defense screens need `R = 64` to read a 0.05 difference.

## Item 5: label-channel attackers from the literature (roadmap version 2, 2026-12-04)

Protocol: `results/cia_v5/attackers/STATE.md` (item 5). Data: `results/cia_v5/attackers/item5.json`, runs in
`results/item5_runs/` (288 head re-runs of P5's design with the heads kept). The re-runs equal the committed A0 re-runs'
pooled shadow losses exactly (maximum difference 0.0), and P5's global DP mu 2 AUC is 0.639 as published.

Both attackers are our adaptations of papers not read in full: the virtual-client attacker (after Ma 2025) regresses
each released update on single-class virtual-client updates from public records (non-negative least squares) and
projects the estimated label distribution on the target's centered label share; the weight-norm attacker (after WLIA)
projects each round's per-class change in classifier row norms and biases on that share. Each feature set is
calibrated over the 10 rounds.

| Config | Accuracy | Standard | D-1 surrogate | WLIA | Virtual client | WLIA - D-1 | Virtual - D-1 |
|---|---|---|---|---|---|---|---|
| vanilla | 0.929 | 0.921 | 0.695 | 0.747 | 0.709 | +0.052 [+0.016, +0.088] | +0.014 [-0.033, +0.061] |
| gdp mu 0.5 | 0.460 | 0.505 | 0.544 | 0.475 | 0.485 | -0.069 [-0.129, -0.009] | -0.059 [-0.134, +0.016] |
| gdp mu 1 | 0.711 | 0.576 | 0.578 | 0.476 | 0.498 | -0.102 [-0.159, -0.044] | -0.080 [-0.150, -0.010] |
| gdp mu 2 | 0.842 | 0.639 | 0.591 | 0.485 | 0.519 | -0.105 [-0.172, -0.039] | -0.071 [-0.117, -0.025] |
| gdp mu 4 | 0.900 | 0.726 | 0.627 | 0.595 | 0.580 | -0.032 [-0.085, +0.021] | -0.047 [-0.095, +0.000] |
| mp mu 0.5 | 0.477 | 0.513 | 0.545 | 0.475 | 0.470 | -0.070 [-0.137, -0.003] | -0.075 [-0.153, +0.004] |
| mp mu 1 | 0.635 | 0.532 | 0.556 | 0.477 | 0.480 | -0.079 [-0.139, -0.018] | -0.076 [-0.148, -0.003] |
| mp mu 2 | 0.830 | 0.631 | 0.588 | 0.486 | 0.517 | -0.102 [-0.165, -0.039] | -0.071 [-0.115, -0.027] |
| mp mu 4 | 0.888 | 0.708 | 0.618 | 0.578 | 0.574 | -0.040 [-0.093, +0.014] | -0.044 [-0.089, +0.002] |

AUC point estimates; differences with the pair jackknife at 97.5%. Rule: an attacker joins if it is validated on
vanilla (>= 0.65) and beats the D-1 surrogate with the interval above 0 on vanilla and on at least one noisy
configuration of each mechanism.

**Outcome: neither joins.** Both are validated on vanilla (0.747, 0.709). WLIA beats the surrogate on vanilla only;
under noise both fall below it, mostly to chance, because the per-class summaries they use are dominated by server
noise spread over the whole head, whereas the surrogate's losses average over the noise. The suite is unchanged, and
the label-channel reading of A-3 is not affected.
