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

## 7. Stronger body attacker: update alignment (proposed 2026-12-02; no code or run before the owner opens it)

**Why.** The control (Section 6) showed that the per-checkpoint probe attacker cannot see a leaking release: on
non-personalized vanilla it gives 0.505 where the standard full-model attacker on the same runs gives 0.663. A probe
refitted on public data at every checkpoint measures how well the body separates public classes, which barely depends
on one client. What the release does carry, round by round, is the body's *update*: the average of the participating
clients' body updates. A participant who sees two consecutive released bodies can ask whether the change points the
way the target's own data would push it.

**Hypothesis.** An update-alignment attacker on the released body sees vanilla's leakage (AUC at least 0.65). If it
does, personalization's effect on the body's footprint can be measured: FedRep with local heads either removes the
footprint (the body attacker drops on personalized runs) or does not.

### 7.1 Runs

Two configurations on replicates 0-15 of the `R = 32` design (`design_seed = 2`; 8 complementary pairs; each
candidate IN in 8 of 16), every round, 32 runs, tmux on the laptop GPU:
- `q5b-pfl-vanilla`: `--privacy vanilla --personalization fedrep --scoring alignment --surrogates`
- `q5b-vanilla`: `--privacy vanilla --scoring alignment --surrogates`

with `--checkpoint-every 1 --replicates 32 --design-seed 2 --replicate-subset j --execute`, `j` = 0, ..., 15.
Replicate `j` of the two configurations shares seeds (paired). 16 replicates, not 8: at 8 the control's interval was
[0.320, 0.689], too wide to read a difference; 16 doubles the pairs. New runs are needed because the pilot and control
deleted each checkpoint after scoring it, and alignment needs consecutive bodies.

**No private randomness is shared between worlds:** each replicate draws its own client and noise seeds from
`(design_seed, replicate)`; a candidate's IN and OUT trials come from different replicates. Public randomness (layout,
initial model, test split, shadow samples, probe halves, surrogate sets) is shared.

### 7.2 Attackers

Notation: `theta_t` the released model after round `t` (`t = 0` initial); `B` the body (every parameter except the
last linear layer, `classifier.2`); `Delta_t = B(theta_t) - B(theta_{t-1})`, flattened, for `t = 1..50`.

1. **Update-alignment attacker on the body (the reading's attacker).** At round `t`, fit the Section 3 probe on
   `B(theta_{t-1})`'s features of the probe-fitting half (standardized multinomial logistic regression, `C = 1`). Write
   the probe as a fixed linear layer on the body's features and compute `g_{c,t}`, the gradient with respect to the
   body parameters of the mean cross-entropy of the candidate's shadow records (no augmentation, eval mode) at
   `theta_{t-1}`. The per-round statistic is `a_{c,t} = cos(-g_{c,t}, Delta_t)`: positive when the released update moves
   the body the way descent on the target's data would. The trajectory `a_{c,1..50}` goes into the v2 calibrated
   attacker (`calibrated_scores`, per-candidate Gaussian likelihood ratio, leave-one-replicate-out); the 10-round
   attacker on rounds 5, 10, ..., 50 is reported alongside.
2. **Label-mix alignment (D-1; reported).** The same statistic on the candidate's label-matched public surrogate set
   (same class counts as its shadow records), drawn from the probe-evaluation half only so that it never overlaps the
   records the probe was fitted on.
3. **Reported for continuity:** the Section 3 probe-loss attacker on the same runs; on `q5b-vanilla` only, the standard
   full-model loss attacker and the full-model alignment attacker (the model's own head, all parameters, `Delta_t` of
   the full model).

### 7.3 Statistics (`analyze.py alignment`)

1. Reproduction first: M2's vanilla AUC 0.723 from the committed runs, to 3 decimals.
2. Per configuration and attacker: all-candidate and top-decile AUC with the pair jackknife at 97.5% (8 pairs); TPR at
   1% and 5% FPR.
3. **Validation statistic V:** body-alignment AUC (attacker 1, all candidates, 50 rounds) on `q5b-vanilla`.
4. **Effect statistic E:** paired difference, `q5b-pfl-vanilla` minus `q5b-vanilla`, body-alignment AUC
   (`rz.paired_auc_difference`, pair jackknife at 97.5%).
5. Accuracy: personalized (each client's own head on its held-out split; mean and lowest client), global full-model
   (vanilla) and probe accuracy, at round 50.

### 7.4 Reading (fixed now)

- **V below 0.65: "body attacker still too weak".** Nothing is learned about personalization; Q5 closes.
- **V at least 0.65 and E at most -0.05 with its interval below 0: "personalization reduces the body's footprint".**
  Body-only release is a defense lead; the screen (DP variants at matched personalized accuracy, with the label-mix and
  shared-part attackers) needs a new owner decision.
- **V at least 0.65, otherwise: "personalization does not reduce the body's footprint"** (with "no detectable
  difference" if E's interval contains 0). Body-only release is not a defense against this attacker; Q5 closes.

The two configurations are compared at their own noise-free accuracies (personalization raises client accuracy, about
0.89 against 0.80 in the pilot and control); this reading asks whether the released body carries the footprint, not a
matched-accuracy question. Untestable: the reading has no accuracy target; it is not computed (and `ESCALATION.md` is
written) only if a run fails six times or the reproduction check fails.

### 7.5 Code (after the owner opens it)

`results/cia_v2/randomized_inclusion/runner.py`: `--scoring alignment` (default off; training unchanged): the scoring
loop keeps the previous checkpoint and probe; per round it writes `shadow_alignment` and `surrogate_alignment`
(body), and on non-personalized runs `full_shadow_alignment` and `full_shadow_loss`; surrogates drawn from the
probe-evaluation half under this option only; manifest entry only when set. Tests: the option off leaves arguments and
manifests unchanged (committed P3 manifests rebuild); the probe written as a torch layer reproduces scikit-learn's
probabilities; the alignment of a synthetic update built from a record's own gradient is near 1 and of an unrelated
update near 0. `results/cia_v4/personalization/analyze.py alignment`. A GPU smoke run (2 rounds, outside `results/`)
before the 32 runs.

### 7.6 Cost

32 runs at about 26 minutes each with two at once: about 7-8 h wall clock at 50 W, plus a few minutes of alignment
scoring per run.
