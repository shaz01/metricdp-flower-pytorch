# One Participant Can Switch Off Metric Privacy's Noise: A Manipulation Attack on Data-Dependent DP Calibration in Federated Learning

*Draft 0 (roadmap v6, package A1, 2026-12-06), Agent L. Not final. Sections 1-4 quote committed v5 results
(`reports/cia_v5_x1_dispersion_inflation.md`, `research/cia_roadmap_v5/RESULTS_HANDOFF.md`); Sections 5-7 take the v6 A1
results when their report is committed and are marked **[pending]** until then. `check_numbers.py` verifies that every
decimal appears in a committed source. Author list, venue and related work are left for the owner. All results here
are threat model T-C (an active participant); none enters a passive comparison.*

## Abstract

Metric privacy sets the server's Gaussian noise in federated learning from the largest pairwise distance between the
clients' submitted models. That statistic is computed from client submissions, so a client can choose it. One
participant that adds a large random vector to its model shrinks every client's noise; the server's clipping still
bounds that participant's own influence, so the attack costs it nothing in standing. On a frozen-feature head the
attack cuts the noise standard deviation about 4-5 times and raises the client-inference AUC from 0.631 to 0.810 at
global-DP level `mu` = 2; on an EuroSAT CNN it cuts the noise to 15-18% of its configured level and lifts the AUC to
0.719, vanilla federated averaging's level (0.723). Two repairs, measuring the distance on clipped models and
replacing the maximum with a private median, neutralize the attack at a cost in accuracy. **[pending: the original
paper's 3-client setting, a stealth variant, the repair on the CNN.]** The general lesson: a differential-privacy
mechanism whose noise is set from client data is manipulable by a client unless the statistic is bounded or privatized.

## 1. Introduction

Metric privacy (Sáinz-Pardo Díaz et al., Knowledge-Based Systems 343:115993, 2026) divides the noise multiplier of
client-level DP by the round's maximum pairwise distance between client models, so noise falls when clients agree. A
companion audit (`research/cia_paper_draft/PAPER.md`) finds that, against passive client inference, it leaks like
global DP at equal accuracy. This paper asks the adversarial question: *what if a client chooses the statistic?*

**Contributions.** (1) The attack: dispersion inflation, derived from the mechanism's code, needing no knowledge of other
clients (Section 3). (2) Its measured effect on a frozen head, a CNN and **[pending]** the original paper's own
3-client setting (Sections 4-5). (3) A stealth limit on the attacker and what it costs the attack **[pending]**
(Section 6). (4) Two repairs, and the general rule for calibrations that depend on client data (Section 7).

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
at vanilla, the lower bounds (-0.026, -0.031) fall just under -0.02. The design's curve is flat near vanilla (global DP
at 1x to 4x spans AUC 0.670-0.720), which limits how far any attack can be told apart from "removed".

## 5. The original paper's 3-client setting **[pending A1 set 1]**

## 6. A stealth limit **[pending A1 set 2]**

## 7. Repairs and the general lesson

(a) Measure `d_t` on clipped models, so `d_t <= 2C`: on the CNN it holds the AUC under unattacked metric privacy 4x
(0.671 against 0.685) although the noise still falls to 58% of its configured level, since the attacker can push `d_t`
to its bound. (b) Replace the maximum by a differentially private median of the distances: on the head it removes the
attack (AUC 0.560 attacked against 0.558 unattacked at `mu` = 2). Both give up part of metric privacy's accuracy
advantage (head, `mu` = 2: 0.688 and 0.736 against 0.830). **[pending: repair (b) on the CNN.]**

**General lesson.** A DP mechanism whose noise scale is a function of client submissions is manipulable by a client.
The calibration statistic must have bounded sensitivity to one client (a clipped or privatized statistic) or be computed
from public information. A canary audit (Section 8 of the companion paper) shows how to measure the noise that is
actually deployed, with canaries kept out of the statistic.

## 8. Limitations and what is still missing

The cut-down experiment set is the one in `research/cia_roadmap_v6/ROADMAP.md`. **Not run:** `R = 64` on EuroSAT (which
would resolve the "removed" rule), a `lambda` sweep, CIFAR-10. The EuroSAT attack curve is flat near vanilla, so the
"removed" rule is hard to resolve at `R = 32`; one CNN and one head; the attacker's estimate of the honest distance is
`sqrt(2) s`, not an oracle.
