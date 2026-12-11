# One Participant Can Shrink Metric Privacy's Noise: A Manipulation Attack on Data-Dependent DP Calibration in Federated Learning

**[PROVISIONAL, 2026-12-11: every fixed-denominator number from item 15 (Table 2b, and 0.762, 0.945, 0.965 wherever quoted) mixes IN and OUT worlds trained on different machines and is being rerun. Do not quote.]**

*Title changed from "Switch Off" to "Shrink" (roadmap v6 version 1.1, item 8) and kept after the R = 64 result: the pre-registered "removed" rule is still not met (Section 4), so the title does not claim the protection is switched off.*

*Draft 1 (roadmap v6, package A1, 2026-12-08; draft 0 of 2026-12-06), Agent L. Not final. Sections 1-4 quote committed v5 results
(`reports/cia_v5_x1_dispersion_inflation.md`, `research/cia_roadmap_v5/RESULTS_HANDOFF.md`); Sections 5-7 take the v6 A1
results when their report is committed and are marked **[pending]** until then. `check_numbers.py` verifies that every
decimal appears in a committed source. Author list, venue and related work are left for the owner. All results here
are threat model T-C (an active participant); none enters a passive comparison.*

## Abstract

Metric privacy sets the server's Gaussian noise in federated learning from the largest pairwise distance between the
clients' submitted models. That statistic is computed from client submissions, so a client can choose it. One
participant that adds a large random vector to its model shrinks every client's noise; the server's clipping still
bounds that participant's own influence, so the attack costs it nothing in standing. The noise shrinks roughly as 1/lambda in the attacker's inflation factor. On a frozen-feature head the
attack cuts the noise standard deviation about 4-5 times and raises the client-inference AUC from 0.631 to 0.810 at
global-DP level `mu` = 2; on an EuroSAT CNN it cuts the noise to 15-18% of its configured level and lifts the AUC to
0.719, vanilla federated averaging's level (0.723). Two repairs, measuring the distance on clipped models and
replacing the maximum with a private median, neutralize the attack at a cost in accuracy. The original paper's 3-client setting cannot show added leakage (the unattacked mechanism is already at the ceiling); under a stealth limit (`lambda` = 2) the attack is mild. **[pending: the repair on the CNN.]** At `R = 64` the pre-registered "removed" rule is still not met. The general lesson: a differential-privacy
mechanism whose noise is set from client data is manipulable by a client unless the statistic is bounded or privatized.

## 1. Introduction

Metric privacy (Sáinz-Pardo Díaz et al., Knowledge-Based Systems 343:115993, 2026) divides the noise multiplier of
client-level DP by the round's maximum pairwise distance between client models, so noise falls when clients agree. A
companion audit (`research/cia_paper_draft/PAPER.md`) finds that, against passive client inference, it leaks like
global DP at equal accuracy. This paper asks the adversarial question: *what if a client chooses the statistic?*

**Contributions.** (1) The attack: dispersion inflation, derived from the mechanism's code, needing no knowledge of other
clients (Section 3). (2) Its measured effect on a frozen head, a CNN and **[pending]** the original paper's own
3-client setting (Sections 4-5). (3) A stealth limit on the attacker and what it costs the attack (Section 6). (4) Two repairs, and the general rule for calibrations that depend on client data (Section 7).

## 2. Mechanism and threat model

Each round the server clips every client's update to norm `C`, averages over the public slot count `N`, and adds
Gaussian noise of standard deviation `z C / (N d_t)`, where `d_t` is the largest pairwise mean layer-wise Euclidean
distance between the submitted models. Global DP uses `d_t = 1`.

**Threat model T-C.** One participant (not the target) follows the protocol except for what it submits. It has no
access to other clients' models, holds a shadow sample of the target's data, and runs a standard client-inference
attack on the released global models. It is present in both worlds (target IN and OUT).

## 3. The attack

The participant returns `theta + u + v`, with `u` its honest local update and `v` a vector whose size is `lambda
sqrt(2) s` in the mechanism's metric, `s` the size of `u`, with a random direction per layer. `sqrt(2) s` estimates the
honest pairwise distance without seeing other models. The server's clipping bounds the participant's contribution to
the aggregate by `C / N`, as for any client, but `d_t` grows to about `lambda` times the honest distance, and every
client's noise falls by that factor. A unit test fixes this on the Flower strategy: one inflated model scales the noise
standard deviation by exactly the ratio of honest to inflated distance. A first-order prediction from committed
unattacked runs (placing the mean noise on global DP's own accuracy-leakage curve) reproduces unattacked metric privacy
(AUC 0.703 and 0.678 predicted against 0.706 and 0.679 observed at 1x and 2x on EuroSAT).

## 4. Results on a frozen head and on EuroSAT

**Frozen head** (48 clients, 32 replicates, `lambda = 10`; vanilla AUC 0.921). At global DP's `mu` = 2, inflating every
round cuts the noise standard deviation from 0.0331 to 0.0071 and lifts the AUC from 0.631 to 0.810 (`mu` = 4: 0.708
to 0.865); TPR at 5% FPR rises from 0.088 to 0.361. Inflating in alternate rounds is the attacker's best schedule at
matched accuracy: metric privacy then leaks more than global DP at the same accuracy (+0.099 [+0.051, +0.148] at 0.843;
+0.083 [+0.038, +0.128] at 0.714), because the low-noise rounds leak while the noisy rounds hold accuracy back.

**EuroSAT CNN** (`R = 32`, vanilla accuracy 0.803, AUC 0.723).

| Metric privacy | Accuracy | AUC | Noise / unattacked | Attacked - vanilla |
|---|---|---|---|---|
| 2x, unattacked | 0.678 | 0.679 | | |
| 2x, attacked | 0.794 | 0.719 | 0.15 | -0.005 [-0.026, +0.016] |
| 4x, unattacked | 0.606 | 0.685 | | |
| 4x, attacked | 0.783 | 0.719 | 0.18 | -0.005 [-0.031, +0.022] |
| 4x, repair (a), attacked | 0.676 | 0.671 | 0.58 | -0.052 [-0.086, -0.018] |

One participant raises accuracy by 0.12-0.18 and the AUC to vanilla's level. The pre-registered rule for "configured
protection removed" (the interval of attacked minus vanilla above -0.02) is **not met** at `R = 32`: the estimates sit
at vanilla, the lower bounds (-0.026, -0.031) fall just under -0.02. Doubling to `R = 64` (192 new runs) narrows the intervals but does not resolve it:
attacked minus vanilla is -0.009 [-0.022, +0.005] at 2x and -0.013 [-0.030, +0.004] at 4x, so the lower ends stay under -0.02 and the upper ends stay below +0.005 (no excess over vanilla).
The attack leaves the noise at 0.152 and 0.176 of the unattacked level and the AUC within about 0.03 of vanilla (0.701 and 0.696 against 0.709). The design's curve is flat near vanilla (global DP
at 1x to 4x spans AUC 0.670-0.720), which limits how far any attack can be told apart from "removed".

## 5. Dose-response and the original paper's 3-client setting

**Dose-response on the frozen head** (48 clients, 32 replicates; 384 new runs). The noise falls roughly as `1/lambda`: at global DP `mu` = 2 level, inflating
every round gives noise at 0.721, 0.397, 0.215 and 0.110 of its unattacked level at `lambda` = 2, 5, 10 and 20, and the AUC rises from the unattacked 0.631
to 0.677, 0.753, 0.810 and 0.864. At `mu` = 4 the AUC goes from 0.708 to 0.753, 0.814, 0.865 and 0.894. Inflating in alternate rounds is weaker: 0.747 at `lambda` = 10 (`mu` = 2, noise at 0.641).
The mean `d_t` ratio against unattacked metric privacy is 1.41, 2.62, 4.89 and 9.60 at `mu` = 2, so `lambda` = 5 stays inside a 3x outlier filter and already
gives 0.753 at noise 0.397; `lambda` = 10 and above would be filtered.

**The original paper's 3-client Alzheimer setting** (160 runs, `lambda` = 10). The inflation works mechanically: the noise falls to 0.118 and 0.134 of its unattacked level at `z` = 0.01 and 0.024.
It cannot show added leakage, because unattacked metric privacy already leaks at the ceiling there (calibrated AUC 1.000 and 0.985, against vanilla 0.637), and even the repaired runs (noise 0.903 and 1.100)
sit at 0.995 and 0.943. The setting also carries a participant-count channel: the noise std is `z C / (n_t d_t)` with 3 participants in the IN worlds and 2 in the OUT worlds, so the noise level reveals the count under global DP as well as metric privacy, and part of those AUCs may be the count. A fixed-denominator rerun (item 15, audit paper Section 5) shows the count channel is real: with the count hidden, global DP's calibrated AUC at the paper's accuracy falls from 0.973 to 0.762 [0.603, 0.922] and metric privacy's is 0.945 [0.880, 1.010], so these AUCs are partly the count and the attack's leakage cannot be read from this setting. We report it as a mechanical demonstration and not as evidence about leakage; the small-federation evidence is the 6-client head screen below.

**A small federation on the head** (6 clients: 5 candidates and one always-active client, fixed denominator 6, 256 complementary pairs, 8,704 runs). Where the original paper's setting saturates, this one does not: the vanilla attacker reaches
0.939 [0.927, 0.951] and global DP's AUC at the matched accuracies is 0.844 and 0.907. Metric privacy minus global DP at matched accuracy is +0.007 [+0.002, +0.012] (accuracy 0.619) and -0.013 [-0.017, -0.009]
(0.807), `d'` ratios 1.03 and 0.942. This is the passive baseline for the attack: metric privacy at 6 clients leaks like global DP, so any excess leakage under attack is the attack's. **With one participant of the six inflating**, the AUC rises to vanilla's level even at `lambda` = 2: attacked minus vanilla +0.008 [-0.001, +0.016] at `mu` 8 and +0.008 [-0.000, +0.016] at `mu` 16
(0.947 against vanilla 0.939), +0.011 [+0.002, +0.019] at `lambda` = 10 (`mu` 8), with the noise at 0.484 (`lambda` = 2) and 0.107 (`lambda` = 10) of the unattacked level; the pre-registered "removed" rule is met in all six arms. The attack also raises accuracy
(0.788 against 0.684 at `mu` 4, `lambda` = 2), so these are not matched-accuracy comparisons. In a federation this small the stealth-sized attacker is enough.

## 5a. Federation size

We repeat the head experiment at n = 6, 12, 24 and 48 clients (five candidates, the other clients honest, one inflating participant, 512 replicates in complementary pairs; runs in `results/cia_v6/attack/fed_size*`). The noise cut does
not shrink with federation size: `lambda` = 10 cuts the noise to 0.107, 0.200, 0.115 and 0.188 of the unattacked level at n = 6, 12, 24 and 48 at `mu` = 8, and `lambda` = 2 to 0.484, 0.745, 0.487 and 0.671. At `mu` = 8 the attacker is saturated from n = 12 on (vanilla AUC 1.000), so
AUC gains there are small (+0.014 to +0.023 at `lambda` = 10) and the "removed" rule is met trivially. At `mu` = 2, where the attacker is not saturated, one inflating participant lifts the AUC over unattacked metric privacy by +0.159, +0.271 and +0.313 at n = 12, 24 and 48
(unattacked AUC 0.794, 0.711, 0.674; vanilla 0.999, 1.000, 1.000), and the "removed" rule is met at n = 48 (-0.012 [-0.016, -0.009]). **Small federations are not the exposed case in this design; at a fixed noise multiplier the larger federation has more to lose.** The attack also raises accuracy, so these are not matched-accuracy comparisons.

## 5b. A formal statement

Let round `t` release the clipped sum over `n` plus Gaussian noise with `sigma_t = z C / (n d_t)`, `d_t` the largest pairwise model distance. One participant changes the sum by at most `C/n`, so round `t` is a Gaussian mechanism with `mu_t = d_t / z`,
and `T` rounds compose to `mu = sqrt(T) d_rms / z`. **Proposition.** (i) A participant that submits `theta + u + v` with `||v|| = lambda sqrt(2) s` forces `d_t >= lambda sqrt(2) s - s - s_max`, so the effective privacy loss grows linearly in `lambda` without bound. (ii) If `d_t` is measured on clipped
models (repair (a)), `d_t <= 2C` and `mu_eff <= 2 C sqrt(T) / z` for every `lambda`. The distance ratio predicts the measured noise ratio to within 5% (head, `lambda` = 10, `mu` = 2: implied 0.204, measured 0.215; EuroSAT canary audit: implied 0.140 and 0.149, measured 0.140 and 0.150). The canary audit's one-shot empirical `mu` rises by
3.8x and 5.1x against the formal ratio of 7.1 and 6.7, so the formal worst case overstates the empirical estimate.

## 6. A stealth limit

A distance outlier filter (reject a round when `d_t` exceeds 3x the honest median) is the obvious server-side defense. The pilot (replicate 0, EuroSAT, 2x) gives a largest `d_t` ratio of 2.88 at `lambda` = 2, 3.36 at
2.5, 3.84 at 3 and 4.34 at 3.5, so only `lambda` = 2 stays inside the limit; we used `lambda` = 2 (a deviation from the pre-set 2.8 safety margin, recorded in `ESCALATION.md`). Even then
the attack is not stealthy in every run: the share of rounds within 3x is 0.991-0.996 and 26-29 of 32 runs are fully inside.

| Config (`lambda` = 2) | AUC [97.5%] | vs unattacked twin | Noise / twin | Accuracy (twin) |
|---|---|---|---|---|
| always, 2x | 0.702 [0.646, 0.759] | +0.024 [+0.003, +0.045] | 0.556 | 0.752 (0.678) |
| always, 4x | 0.668 [0.616, 0.719] | -0.018 [-0.047, +0.011] | 0.597 | 0.678 (0.606) |
| alternate, 2x | 0.705 [0.654, 0.757] | +0.027 [+0.005, +0.049] | 0.783 | 0.698 (0.678) |
| alternate, 4x | 0.677 [0.629, 0.726] | -0.008 [-0.037, +0.021] | 0.802 | 0.611 (0.606) |

Under the stealth limit the attack roughly halves the noise and mostly buys accuracy (up to +0.074); the leakage gain is small at 2x and not detectable at 4x. The "removed" rule is not met in any of the four.
**The stealth-constrained attack is therefore mild on the CNN; the unconstrained attack (Section 4) is the strong one**, and a server that filters outlier distances forces the attacker to the weaker regime.

**The best stealth attacker.** As an upper bound we give the attacker oracle knowledge of the honest models and let it set `lambda_t` each round so that `d_t` sits at 0.95 x 3 x the honest median. On the head at `mu` = 8 it cuts the noise to 0.551, 0.477, 0.569 and 0.644 of the unattacked level at n = 6, 12, 24 and 48, about what a fixed `lambda` = 2 achieves (0.484, 0.745, 0.487, 0.671), with an AUC gain of -0.014, +0.010, +0.016 and +0.016. The 3x filter caps the noise cut well above its nominal factor of 3.

**The filter as a defense.** A server that flags a round when `d_t` exceeds k times the median of all pairwise distances detects the attack on EuroSAT: `lambda` = 10 is flagged in every round at k = 2 to 5, `lambda` = 2 in every round at k = 2 (and in 0.0-0.3% of rounds at k >= 3), with zero false alarms on the unattacked twins (maximum ratio 1.67). On the head the filter at n = 12, 24 and 48 rejects every round: the attack is stopped, and so is training (accuracy stays at the public-only head's 0.713), so one participant can deny service. In a 6-client federation the filter is blind when the attacker is in half or more of the pairs (it rejected no round with 2 to 4 active clients).

## 7. Repairs and the general lesson

(a) Measure `d_t` on clipped models, so `d_t <= 2C`: on the CNN it holds the AUC under unattacked metric privacy 4x
(0.671 against 0.685) although the noise still falls to 58% of its configured level, since the attacker can push `d_t`
to its bound. (b) Replace the maximum by a differentially private median of the distances: on the head it removes the
attack (AUC 0.560 attacked against 0.558 unattacked at `mu` = 2). Both give up part of metric privacy's accuracy
advantage (head, `mu` = 2: 0.688 and 0.736 against 0.830). **[pending: repair (b) on the CNN.]**
**Collusion breaks the private median gradually.** With the private median on the head, one colluder changes nothing at n >= 12 (noise ratio 1.306 against 1.368 with none at n = 12); the extra noise it adds over metric privacy disappears as colluders approach half the federation (n = 12: 1.368, 1.227, 1.151, 1.090 and 0.998 with 0, 2, 3, 4 and 6 colluders; n = 48: 1.854 with none, 1.616 with 8, 1.255 with 24), and the AUC gain over the unattacked median reaches +0.013 at n = 12 (saturated) and +0.055 at n = 48.

**General lesson.** A DP mechanism whose noise scale is a function of client submissions is manipulable by a client.
The calibration statistic must have bounded sensitivity to one client (a clipped or privatized statistic) or be computed
from public information. A canary audit (Section 8 of the companion paper) shows how to measure the noise that is
actually deployed, with canaries kept out of the statistic.

## 8. Beyond metric privacy: other data-dependent calibrations, secure aggregation, and the repair frontier

*This section is analysis only; no experiment in this paper tests it.*

**Other data-dependent calibrations.** Any DP mechanism whose noise scale is computed from client submissions has the same structure: a statistic `f` of the submissions sets `sigma`, and
a participant who can move `f` moves `sigma`. Adaptive clipping (the clipping bound follows a quantile of client update norms, as in quantile-based adaptive clipping for DP federated learning) is the closest
case: a participant that reports a large norm moves the bound, and with it both the clipped signal and the noise scaled to the bound. The difference from metric privacy is the sensitivity of the statistic: a quantile of norms moves
by a bounded amount per participant (one rank), while a maximum moves arbitrarily. That is the content of the repair of Section 7: replace a statistic of unbounded sensitivity with one of bounded sensitivity (a clipped distance, a private
median), or compute it from public information. We do not test adaptive clipping.

**Secure aggregation.** The attack needs the server to compute `d_t` from individual models, which secure aggregation hides. A server that wants metric privacy's noise level therefore cannot use plain secure aggregation: the
distances are pairwise functionals of individual submissions, and computing them securely adds a protocol that itself reveals a statistic about each client. Where `d_t` is computed inside such a protocol the attack changes form (the
participant must inflate what the protocol measures) and the repairs become protocol design questions (a clipped distance inside the protocol). We state this incompatibility as a deployment constraint, not a measured result.

**The repair trade-off as a frontier.** The repairs are not free. Repair (a), distance on clipped models, bounds `d_t` by `2C` but leaves the attacker able to push `d_t` to the bound (noise 0.58 of its configured level on the CNN at 4x); repair (b), the private median,
bounds the effect of one participant but costs accuracy (head, `mu` = 2: 0.688 and 0.736 against 0.830 for the unrepaired mechanism). Read as a frontier in (accuracy, worst-case noise cut), the unrepaired mechanism sits at best accuracy and
unbounded noise cut, global DP at the corner with no cut and the accuracy of its fixed noise, and the repairs between them. **[pending: the CNN private-median result places repair (b) on this frontier.]**

## 9. Limitations and what is still missing

The cut-down experiment set is the one in `research/cia_roadmap_v6/ROADMAP.md`. **Not run:** CIFAR-10; the second data-dependent mechanism (adaptive clipping) and a record-level harm are deferred. The EuroSAT attack curve is flat near vanilla, so the
"removed" rule is not resolved even at `R = 64`; one CNN and one head; the attacker's estimate of the honest distance is
`sqrt(2) s`, not an oracle.

## 10. Disclosure (draft paragraph; nothing has been sent)

*Draft for the owner. Responsible disclosure to the authors of metric privacy, and a check of their reference implementation if one exists, are owner actions before submission.* "We reported the manipulation described in this paper to the authors of the metric-privacy mechanism before submitting, giving them the attack, the two repairs and the experimental code, and [days] days to respond. [Their response, if any.]" The paper reports no exploit beyond the experiments run here, on public datasets, against a research implementation.
