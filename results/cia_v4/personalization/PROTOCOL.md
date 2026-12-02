# Q5 pilot protocol: FedRep-style personalization, body-only release

Fixed 2026-11-30, before any Q5 code or run. Hypothesis, design and gate: `STATE.md`.

## 1. Runs

Runner `results/cia_v2/randomized_inclusion/runner.py` with the new default-off option:
`--config q5-pfl-vanilla --privacy vanilla --personalization fedrep --checkpoint-every 1 --replicates 32
--design-seed 2 --replicate-subset j --execute`, `j` = 0, ..., 7 (8 replicates; STATE.md, deviation). Output `results/cia_v4/personalization/results/`.
Runs execute in tmux on the laptop GPU after Q1 closes (decision 6), with `TPU_VISIBLE_CHIPS=` (MACHINE.md).

## 2. Mechanism (FedRep-style, Collins et al. 2021)

- **Head:** the model's last linear layer (`classifier.2`, 128 x 10 plus bias). **Body:** everything else.
- Each client keeps its head in a local file across rounds (initialized from the round-1 global head). In each round
  it loads its own head, trains the head for `head-epochs = 1` epoch with the body frozen, then the body for
  `local-epochs = 5` epochs with the head frozen (Adam, M2's learning rate, batch 32), saves its head, and returns the
  model with the head reset to the received global head, so the head's update is exactly zero.
- The server aggregates as before (FedAvg, equal weights). The released head never changes from its initial value
  (plus server noise under DP in the screen), so the release carries the client only through the body.
- Client evaluation uses the client's own head (personalized accuracy per client).
- Head files live in a scratch directory inside the run folder and are deleted after scoring; they are never
  committed.

## 3. Attacker: per-checkpoint linear probe on the released body

- The EuroSAT test split (the server test set, public) is split once into two stratified halves by a fixed seed:
  probe-fitting and probe-evaluation.
- At every checkpoint `t`, the released model's body maps images to 128 features. A multinomial logistic regression
  (scikit-learn, `C = 1.0`, `max_iter = 2000`, standardized features fitted on the probe-fitting half) is fitted on the
  probe-fitting half.
- The probe's mean cross-entropy on each candidate's shadow sample (no augmentation) is the shadow loss at `t`; the
  probe's loss and accuracy on the probe-evaluation half are the test loss and global accuracy at `t`.
- The calibrated attacker (`experiments.cia.audit_attacks.calibrated_scores`) on the 51-point shadow-loss trajectory
  is the gated attacker; on rounds 0, 5, ..., 50 the reported 11-checkpoint attacker.

## 4. Analysis (`analyze.py`)

1. Reproduction: M2's committed vanilla runs, calibrated attacker, AUC 0.723 to 3 decimals.
2. Per attacker (51 and 11 checkpoints): all-candidate and top-decile AUC with the pair jackknife at 97.5% (four pairs:
   reported, not gated), TPR at 1% and 5% FPR.
3. Personalized accuracy at round 50 (mean over clients and lowest client, per replicate, averaged); global accuracy
   (probe-evaluation half).
4. Reported for context: M2's vanilla (global model, standard attacker) 0.723; the two attackers differ, so this is not
   a matched comparison.

## 5. Decision

51-checkpoint probe attacker, all candidates, point estimate:
- AUC at least 0.65: "pilot passes"; the screen (about 256 runs) needs a new owner decision (decision 6).
- Below 0.65: "no leakage to defend"; the screen stops.
Either way Q5 stops and reports.

## 6. Control: the probe attacker on non-personalized vanilla (added 2026-12-02, ROADMAP decision 10)

Fixed before any control code or run. The pilot gave 0.470 [0.396, 0.544]; it cannot tell whether personalization
removed the client's footprint from the released body or whether the probe attacker is weak on any release.

**Runs.** `--config q5-vanilla-probe --privacy vanilla --scoring probe --checkpoint-every 1 --replicates 32
--design-seed 2 --replicate-subset j --execute`, `j` = 0, ..., 7: the pilot's replicates and seeds (so the two
configurations are paired), ordinary FedAvg training (no personalization), 8 runs, tmux on the laptop GPU.
`--scoring probe` is a new default-off runner option: every checkpoint is scored through the pilot's per-checkpoint
body probe (Section 3, unchanged), and, for non-personalized runs only, also through the full released model as in v2
(`full_shadow_loss`), so the probe and the standard attacker are compared on the same runs.

**No private randomness is shared between worlds:** as in the pilot (STATE.md); the control and the pilot share seeds
replicate by replicate, which is allowed across configurations and makes their difference paired.

**Statistics** (`analyze.py control`):
1. Control, body-probe attacker, 51 checkpoints, all candidates: AUC with the pair jackknife at 97.5% (the reading's
   statistic); 11 checkpoints alongside; TPR at 1% and 5% FPR.
2. Control, standard attacker on the full model's shadow losses (51 and 11 checkpoints), on the same runs.
3. Paired difference, pilot minus control, body-probe attacker at 51 checkpoints (`rz.paired_auc_difference`, pair
   jackknife at 97.5%).
4. Accuracy: control global accuracy (full model) and probe accuracy; the pilot's personalized accuracy for context.

**Reading** (fixed now; not a roadmap gate):
- Control probe AUC at least 0.65 *and* the paired difference's interval below 0: **"personalization removes the
  probe-visible footprint"**. Personalization is a defense lead; the screen needs a new owner decision.
- Control probe AUC at least 0.65, paired interval containing 0: **"inconclusive at 8 replicates"**.
- Control probe AUC below 0.65: **"probe attacker too weak"**; the pilot says nothing about personalization, and any
  follow-up needs a stronger attacker on the released body.
Untestable: the reading has no accuracy target; it is not computed (and `ESCALATION.md` is written) only if a run fails
six times.
