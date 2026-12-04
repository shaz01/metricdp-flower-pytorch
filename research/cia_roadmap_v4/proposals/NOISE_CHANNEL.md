# Proposal: metric privacy's noise level as a client-inference channel in small federations

Written 2026-12-03 by Agent L for roadmap v4 (design memo under ROADMAP Section 10 decision 2; listed in decision 12).
Design only: no training was run. The zero-GPU evidence is `noise_channel/diagnostic.py`, with output in
`noise_channel/diagnostic.json`, computed from committed runs. **Any run needs an owner decision first.**

This is an attack memo. Decision 2's "signal-side only" rule governs new *defenses* (`DIRECTIONS.md` Section 0: a new
defense has to change the client's footprint, not the noise). This memo proposes no defense; it asks whether metric
privacy's own noise rule is an attack surface that global DP does not have.

**In plain words.**
1. Everywhere this project compared them at equal accuracy, metric privacy leaked like global DP (A-3). Those
   federations had 32 active clients. At that size no single client moves the maximum client distance that sets
   metric privacy's noise, so the noise level reveals nothing.
2. Metric privacy was proposed for small, cross-silo federations (the paper's own setting has 3 clients). Committed
   runs show that when only a few clients enter the maximum, the largest clients move it by 5-15%. The noise level
   alone then points to them: AUC 0.72-0.76 at 6-8 clients and 0.78-0.82 at 3-4, by an estimate from the 32-client
   runs.
3. The test asks whether this makes metric privacy **leakier than global DP at matched accuracy** in a small
   federation. If it does, that is the first result where metric privacy is worse than global DP, and the reason is
   specific to its design.

## 1. Why now

- **A-3 holds at 32 active clients in every view** (standard and every-round attackers; `d'` ratios 0.93-1.09).
- **A-4, the earlier evidence, was at equal noise, not equal accuracy.**
  - Earlier programme, 3-8 clients: a blind noise-level attacker reaches 0.838 [0.779, 0.902].
  - v2 A2, two small Alzheimer federations at 4x: 1.000 and 0.875.
  - In A2, metric privacy also kept far more accuracy (IN 0.755 / 0.665 against global DP's 0.476 / 0.427), so it
    leaked through the loss as well (0.984 and 1.000). The side channel could not be separated from "less noise".
  - Its status since v2: "real but secondary".
- **There is no room at 3 clients.** In the paper's own 3-client setting the loss attacker already identifies the
  target under both mechanisms (A-7: calibrated AUC 0.973-1.000). A channel can only add leakage where the loss
  attacker is not saturated.
- **The channel is gone at 32 clients.** On Q1's metric-privacy runs an attacker given the true noise level is at
  chance (0.46-0.52; `reports/cia_v4_paper_tables.md` Section 7).
- **The window is therefore in between.** The question is whether, at some size between 3 and 32 clients, the noise
  channel is strong and the loss channel not yet saturated. A matched-accuracy test there is the measurement A-4 never
  made.
- **Novelty.**
  - That instance-dependent noise leaks is long published (smooth sensitivity, Nissim et al. 2007; A-4's v3 status).
  - What is new is metric privacy's own rule, which has no published audit (`NOVELTY_REFRESH.md` N1).
  - Also new: a matched-accuracy comparison in the federation sizes the mechanism was proposed for.

## 2. Zero-GPU evidence

**Data.** The committed EuroSAT metric-privacy runs: P3 at 1x and 2x, Q1 at 4x (`design_seed = 2`, `R = 32`, 32 active
clients, 50 rounds). They log every pairwise client-model distance, with client ids, in every round.

**Method.**
- At a fixed, public active count `n`, the noise std `z C / (n d_t)` tells an observer `d_t`, the maximum pairwise
  distance.
- For a sub-federation size `k`, `diagnostic.py` recomputes `d_t` over random `k`-client subsets of a run's active
  clients:
  - an IN trial takes a candidate plus `k - 1` other active clients from a replicate where the candidate is IN;
  - an OUT trial takes `k` active clients from a replicate where it is OUT.
- The feature is the mean over 50 rounds of `log d_t`.
- Per candidate, the direction and scale are fitted on one half of the replicates and applied to the other half
  (two-fold cross-fitting), with 20 subsets per candidate and replicate.
- This is an oracle on the noise level. A blind observer estimates it from one released update to about
  `1/sqrt(2D)`, which is 0.13% for this CNN, far below the shifts below.

**Results.** AUC is pooled over the 32 candidates, or over the 5 top-decile candidates (the largest clients). Ranges
are over the three noise levels.

| Clients `k` | AUC, all candidates | AUC, top decile | Median noise shift, all (%) | Median noise shift, top decile (%) |
|---|---|---|---|---|
| 3 | 0.643-0.651 | 0.813-0.818 | 5.2-6.1 | 11.8-14.9 |
| 4 | 0.621-0.633 | 0.777-0.802 | 4.0-4.1 | 8.8-11.6 |
| 6 | 0.589-0.596 | 0.728-0.759 | 2.0-2.5 | 6.3-7.9 |
| 8 | 0.572-0.575 | 0.715-0.756 | 1.3-1.7 | 5.2-6.1 |
| 12 | 0.533-0.545 | 0.669-0.724 | 0.6-0.7 | 2.4-3.3 |
| 16 | 0.519-0.529 | 0.644-0.688 | 0.6-0.8 | 1.6-2.6 |
| 24 | 0.503-0.518 | 0.550-0.656 | 0.4-0.7 | 0.7-1.1 |
| 32 | 0.467-0.486 | 0.489-0.597 | 0.5-0.7 | 0.3-0.9 |

- **Reproduction:** at `k = 32` the statistic is the end-to-end oracle on the real runs, and it is at chance for all
  candidates (0.467-0.486), as Q2's exploratory check found (0.46-0.52).
- **The channel grows as the federation shrinks, and it is concentrated on the largest clients.** At 6-8 clients the
  noise level alone separates a top-decile client's IN and OUT worlds at about 0.72-0.76.
- **The noise level does not change this.** The three noise levels give the same curve: `d_t` measures client
  divergence, which the noise barely affects at these levels.

**Limits of the diagnostic.**
- **It is a counterfactual.** The client models were trained in a 32-client federation. A real 8-client federation
  trains different global models, and clients may diverge differently.
- **There are no intervals.** Subsets drawn from the same run are correlated, so the table gives point estimates only.
- **It is an oracle on the noise level, not on the update norm.** At small noise the update norm also carries the
  aggregate signal (Section 3).

## 3. The attack

- **Blind noise-level feature.** Per round, `sigma_hat_t = ||Delta_t|| / sqrt(D)` from the released update `Delta_t`,
  as in A2. In the committed 32-client runs, the logged noise-to-signal ratio is at least 3.5 in every round (medians
  9.8, 14.1 and 18.0 at 1x, 2x and 4x), so it tracks the noise std. With 8 clients each client's share of the signal
  is larger, so the pilot checks this again.
- **Combined attacker.** The 50-round `sigma_hat` trajectory is appended to the loss-trajectory features of the
  standard calibrated attacker, as Z1 appended its blind statistics. A noise-only attacker and the loss-only attacker
  are reported alongside.
- **Fairness to global DP.** Global DP gets the same blind feature. Its noise is fixed, but its update norm still
  varies with the participants (A-4: a generic update-size effect, 0.763 at 3-8 clients). The comparison credits
  metric privacy only with what its noise rule adds.

## 4. Tests and gates (proposed package Q7)

**Design.**
- EuroSAT, M2's regime (48 slots, label-Dirichlet 0.3, layout 42, 50 rounds, equal weights, clip 5), `design_seed = 2`,
  every round logged.
- **Small active count from the existing runner:** `--in-count 8 --always-in-count 0` gives 8 active clients. Each
  replicate puts 8 of the 32 candidates IN, so each candidate is IN in 8 of `R = 32` replicates (256 IN trials). No
  training code changes.
- **No private randomness is shared between worlds:** each replicate draws its own client and noise seeds, and a
  candidate's IN and OUT trials come from different replicates.
- **Reproduce first:** the analysis must regenerate this memo's `k = 32` oracle (0.467-0.486) and P3's every-round
  gate before any new number.

**Q7-0, pilot (about 48 runs; GPU-h to be measured, see Cost).**
- Runs: vanilla, metric privacy 1x and global DP 1x at 8 active clients, replicates 0-15.
- Gate: "Metric privacy's blind noise-level attacker reaches top-decile AUC at least 0.65 at 8 active clients, and
  global DP's loss attacker (all candidates) is below 0.95."
  - If the first condition fails, the counterfactual does not transfer to a real 8-client federation, and the
    direction closes ("no channel at 8 clients").
  - If the second fails, the loss channel is saturated and there is no room ("saturated"); a 16-client pilot would be
    the only alternative, and needs a new decision.

**Q7, matched accuracy (only if Q7-0 passes and the owner opens it).**
- Runs: metric privacy at 3 levels and global DP at 4 levels, levels chosen from the pilot's accuracies so that two
  targets are bracketed; `R = 32`, 8 active (224 runs).
- Statistic: A1's matched statistic, metric privacy minus global DP, combined attacker, pair jackknife at 97.5%.
- Gate, fixed before any run:
  - **"metric privacy leaks more than global DP in small federations":** at one testable target, the
    all-candidate difference is at least +0.03 with its interval above 0;
  - **"equivalent":** the interval lies within ±0.03 at both targets;
  - otherwise **"no detectable difference"**.
  - The top decile is reported with its resolution (about 0.09-0.10, v3 P3). Loss-only and noise-only views are
    reported.
- The 0.03 margin is A-3's equivalence margin. A difference larger than that, with the interval above 0, is the
  converse of A-3's claim.

**Risks.**
- **Collapse at high noise** in small federations (A2: rounds in which every update had zero norm). A2's amendment
  applies: collapsed rounds release norm 0, and a level with a collapsed global-DP trajectory does not count.
- **Small federations are CPU-bound** (A2: 1-2% GPU utilization with one worker). Run 4 at a time.
- **Power.**
  - All-candidate effects of about 0.03 sit at the design's resolution. The diagnostic's all-candidate noise-only AUC
    at 8 clients is only 0.57, so a pass on all candidates is not expected unless the noise and loss channels add up.
    The top decile carries the signal but is underpowered.
  - This is the main risk, and the pilot reports the top-decile combined AUC so the owner can judge before Q7.

**Cost.**
- On the laptop, a 32-active run took a median of 1,544 s with two at once (Q1). An 8-active run trains a quarter of
  the clients.
- Expected: Q7-0 about 3-6 GPU-h, Q7 about 15-25 GPU-h. The first pilot runs re-measure this.

## 5. What it would mean for the paper

- **"Leaks more":** the audit paper gains a result specific to metric privacy. In the federations it was proposed for,
  its distance-scaled noise is itself a channel that makes it leakier than global DP at equal accuracy. This would
  extend A-3 ("no better") to "worse where it is meant to be used".
- **"Equivalent" or "no channel at 8 clients":** A-4 gets its matched-accuracy statement. The noise-level channel
  either does not survive matched accuracy or is confined to federations where the loss attacker already saturates
  (A-7). That still closes a reviewer question.
- Either outcome fits the approved paper form (an audit with a "what does and does not beat it" section). Neither
  changes a closed v4 gate.

## 6. What the owner is asked

Open Q7-0 (the 8-client pilot, about 3-6 GPU-h), or keep this memo as a recorded idea. Q7 itself needs a second
decision after the pilot.
