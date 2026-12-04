# Q3 write-up: client subsampling under two threat models

Roadmap v4, package Q3 (write-up, zero GPU), 2026-11-30. Draft text for the paper's "what does and does not beat it"
section (ROADMAP Section 1 decisions 1-2). Every number is quoted from a committed analysis file; sources are listed
in Section 6. No training was run for this document. The optional 100-round test (Q3-T) has not been run (not
opened, decision 7). **Closed by the owner on 2026-12-03** (decision 13).

## 1. Claim in plain words

**Client subsampling reduces client inference only while the sampling schedule stays secret.**
- Against a participant who does not know when the target was sampled (threat model T-A), the composite (subsampling
  at `q = 0.25` with logit adjustment) leaks about 0.11-0.13 AUC less than metric privacy on EuroSAT at matched
  accuracy, whatever loss-trajectory attacker we tried.
- Against an attacker who knows the schedule (T-B: the server, a colluder, or a protocol that reveals participation),
  the same runs leak *more* than metric privacy: +0.097 [0.042, 0.151].
- The T-A advantage does not replicate on CIFAR-10 at the 0.05 bar, and on a frozen-feature head with a meaningful
  guarantee subsampling is not better than global DP at either target.

## 2. Threat models

- **T-A, curious participant, secret schedule.** The participant sees every released global model and holds the
  target's shadow sample (10% of its records). The server samples privately; no participant learns who was sampled.
  This is the default in cross-silo and cross-device deployments with secure aggregation.
- **T-B, schedule-knowing.** As T-A, plus the target's participation schedule (which rounds it would be sampled in).
  The server, a colluding server-side party, or a protocol that leaks participation fits here.

Owner decision 8 of roadmap v3 put "knows or can infer" the schedule in scope. This write-up separates the two: the
reversal is a *knows* result; Sections 3-4 measure how much an attacker can *infer*.

## 3. The measurements (EuroSAT, P3's runs, `design_seed = 2`, `R = 32`, matched accuracy 0.740)

Composite minus metric privacy (metric privacy scored by the standard 11-checkpoint attacker), pair jackknife 97.5%:

| Attacker on the composite | Schedule | Composite AUC (two levels) | Difference at 0.740 | TPR at 1% FPR (two levels) |
|---|---|---|---|---|
| Standard, 11 checkpoints | no | 0.582 / 0.578 | -0.122 [-0.158, -0.086] | 0.025 / 0.021 |
| All 51 rounds | no | 0.600 / 0.556 | -0.132 [-0.186, -0.079] | 0.016 / 0.035 |
| Blind top-k drops + 11 | no | 0.594 / 0.583 | -0.115 [-0.159, -0.071] | 0.021 / 0.027 |
| Blind drop variance + 11 | no | 0.588 / 0.584 | -0.116 [-0.156, -0.076] | 0.023 / 0.025 |
| Blind mixture LR (3 SD) + 11 | no | 0.586 / 0.585 | -0.117 [-0.158, -0.075] | 0.023 / 0.020 |
| Blind mixture LR at the true shift + 11 (oracle parameter) | no | 0.583 / 0.591 | -0.113 [-0.151, -0.075] | 0.023 / 0.029 |
| Sampling-aware, 5-round windows | yes | 0.630 / 0.640 | -0.065 [-0.120, -0.009] | 0.029 / 0.045 |
| Every round, known schedule (P3's gated attacker) | yes | 0.820 / 0.788 | **+0.097 [0.042, 0.151]** | 0.135 / 0.096 |

Metric privacy at its two levels: 0.706 and 0.679 under the standard attacker.

Under measurement standard v4 (Q2, `results/cia_v4/paper/tables/matched_v4.csv`), the T-B difference is `d'` ratio
1.58 and matched TPR at 5% FPR +0.148 [-0.000, +0.295]; the best blind T-A difference is `d'` ratio 0.42 and TPR at 5%
FPR -0.057 [-0.182, +0.068].

**Every schedule-blind attacker leaves the composite at least 0.113 below metric privacy.** The blind statistics were
chosen in a session, not pre-registered, so this part is exploratory (ANALYSIS.md Z1).

## 4. Can a participant infer the schedule?

Two channels were tested.

**(a) The target's own shadow-loss trajectory (Z1).** In a round where the target is sampled, its centred shadow-loss
drop is +0.329 SD (+0.267 at the higher noise level); in an unsampled IN round it is -0.109 (-0.088), and OUT rounds
average -0.001. With the schedule, an attacker adds about `Tq` aligned contrasts coherently. Without it, only the extra
variance of a mixture is visible, a second-order effect. A two-parameter Gaussian model
(`research/cia_roadmap_v4/diagnostics/diagnostics.py`, `analytic_model`) gives:

| | Predicted | Observed |
|---|---|---|
| Known schedule, two levels | 0.828 / 0.779 | 0.820 / 0.788 |
| Blind variance test | 0.551 / 0.533 | 0.52-0.55 (blind statistics alone) |

Held at the measured per-round contrast, the model predicts that blind inference improves with training length:

| Rounds `T` | 50 | 100 | 200 | 500 | 1,000 |
|---|---|---|---|---|---|
| Blind AUC, `r` 0.000773 | 0.551 | 0.571 | 0.600 | 0.656 | 0.715 |
| Blind AUC, `r` 0.003092 | 0.533 | 0.547 | 0.566 | 0.604 | 0.645 |

**(b) The cohort's label mix (Q6a-0, cohort-decoding attack).** On label-skewed data each round's update carries the
cohort's aggregate label mix, which could reveal who was sampled. A participant evaluating every released model on a
public labeled probe set decodes, from per-class probe-loss drops, the posterior that the target was in each round's
cohort (PROPOSAL.md; `results/cia_v4/cohort/head/` on `feature/cia-v4-cohort`). Measured on P5's frozen-feature head
with subsampling (`q = 0.25`, 48 slots, `R = 32`):
- median realized per-round `d'` of the decoder 0.495 at `ss-mu4` (the pre-registered gate needed 0.8), 0.605 even
  without noise, against the 1.20 bound if the cohort histogram were observed directly;
- the decoded schedule adds nothing to the attack: 0.594 [0.557, 0.630] against the blind attacker's 0.592
  [0.558, 0.627], while the known schedule gives 0.693 [0.661, 0.726].

The cohort-decoding threat is therefore **bounded** for this attacker family: label-mix information in released models
does not hand a participant the schedule at a useful quality.

## 5. Statement for the paper, and its limits

**Statement.** "Client subsampling's protection is conditional on a secret sampling schedule. On EuroSAT, against
loss-trajectory attackers that do not know the schedule, including attackers that watch every round and one that
decodes each round's cohort label mix, the composite leaks 0.11-0.13 AUC less than metric privacy at matched accuracy.
An attacker who knows the schedule reverses this (+0.097 [0.042, 0.151]). The advantage does not replicate on CIFAR-10
at the 0.05 bar (-0.017 [-0.027, -0.007] at 0.547 under the standard attacker), and on a frozen-feature head with a
meaningful guarantee subsampling is no better than global DP (-0.007 [-0.050, 0.036] at 0.714) and worse with the
schedule (+0.090 [0.040, 0.140])."

**Limits.**
1. *Attacker class.* Loss-trajectory attackers on released global models, plus one label-mix decoder. Side channels
   outside the released models (timing, traffic) are T-B by definition.
2. *Training length.* The model predicts that blind inference grows with `T` (0.57 at 100 rounds, 0.66 at 500). This
   is an extrapolation at a fixed per-round contrast; Q3-T (100 rounds) would test it out of sample. Not run.
3. *One design.* Z1 uses one EuroSAT design (`design_seed = 2`, `R = 32`) and P3's runs, the only every-round runs of
   the composite. Absolute AUC depends on the design and on `R` (v3 decision 9); differences within one design stand.
4. *Exploratory blind set.* The blind statistics were chosen in a session; the cohort decoder's gate was fixed before
   its runs.
5. *The cohort decoder was measured on the frozen head,* not on the CNN; Q6a (CNN) did not open because Q6a-0 did not
   pass.
6. *Novelty.* That amplification needs a secret sample is known (NOVELTY_REFRESH.md N3); the measured gap between
   blind and schedule-known attackers at matched accuracy is not.

## 6. Sources

| Number | File |
|---|---|
| Section 3 table, model, per-round signal | `research/cia_roadmap_v4/diagnostics/analysis.json`; `tables/z1_schedule_blind.csv`, `z1_attacker_levels.csv`, `z1_per_round_signal.csv`, `z1_analytic_model.csv` |
| `d'` ratios and matched TPR | `results/cia_v4/paper/tables/matched_v4.csv` (`feature/cia-v4-paper`) |
| Cohort decoder | `results/cia_v4/cohort/head/analysis.json`, `STATE.md` (`feature/cia-v4-cohort`) |
| CIFAR-10 | `results/cia_v3/cifar10/analysis.json` |
| Frozen head | `results/cia_v3/formal_cia/analysis.json` |
