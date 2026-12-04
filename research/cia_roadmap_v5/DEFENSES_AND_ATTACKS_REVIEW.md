# Beyond noise calibration: new client-inference defenses, and attacks aimed at metric privacy

Written 2026-12-04 for `research/cia_roadmap_v5/`, as a companion to `ROADMAP.md` Sections 5 and 9.

The most useful finding is not in the literature but in metric privacy's own design. As this repository implements it,
and per its docstring as the paper describes it ([Sáinz-Pardo Díaz 2026](https://doi.org/10.1016/j.knosys.2026.115993)),
the round's noise is set from the maximum pairwise distance between
the clients' *raw* models, computed before the server clips the updates (`metricdp_pytorch/metricdp_strategy.py`,
`aggregate_train`). With `sigma_t = z C / (n d_t)`, one participant that submits a model far from everyone else's
makes `d_t` as large as it likes and drives the noise towards zero, while clipping limits its effect on the model to
an ordinary clipped update. We call this **dispersion inflation**. It turns a curious participant into one that can
switch the defense off, and no published work on metric privacy considers it. On the defense side, the literature
adds two families v1-v5 have not tried: mechanisms that change *what participants observe* (hidden intermediate
models, secret per-client randomness) and aggregation rules hardened against *active* participants. None of them has
been evaluated against client inference at matched accuracy.

## Attacks aimed at metric privacy

### Dispersion inflation: switching the noise off

Metric privacy's calibration rests on a statistic every participant can move. Removing one client already shifts the
round's maximum distance by up to 12.3% in committed EuroSAT logs (E3 in `research/cia_review_2026-10/`), and a
deliberately outlying model has no upper bound on the distance it creates. The closest published attacks show that
the pattern is real in neighbouring settings. A malicious server that fills a round with sybil devices reduces
distributed DP to the target's own local noise, because each user's noise share shrinks with the number of
participants, and then reconstructs most of the target's data
([Boenisch 2023](https://doi.org/10.1109/eurosp57164.2023.00023)). Poisoning a training set can raise the success of
inference attacks on other parties' data by one to two orders of magnitude
([Tramèr 2022](https://doi.org/10.1145/3548606.3560554), not read in full). In FL, malicious clients that mislabel
attack samples and mask their updates to stay within the angular spread of benign updates reach about 0.88-0.91
membership-inference accuracy against DP, Top-k, FedAvg, median and trimmed-mean aggregation on Texas100
([Mo 2025](https://doi.org/10.48550/arXiv.2507.00423), a preprint to appear at ICCV 2025). Dispersion inflation needs
none of that craft: it does not have to evade detection, because metric privacy has no outlier check, and it does not
have to change the model.

What it should do in this project's settings follows from earlier results. On the EuroSAT CNN, global DP at the
frontier noise already leaks like vanilla (A-2: AUC 0.720 against 0.723), so suppressing the noise there gains
little. The effect should be largest where noise matters: at 4x-8x noise (AUC 0.666-0.671 against 0.723), and in the
frozen-head regime, where the guarantee is meaningful: there, at 480 pseudo-clients, the distance rose to about 5.9,
metric privacy added about 6 times less noise and leaked almost like vanilla (0.734 against 0.852; handoff A-3).
A deliberately inflated distance would produce that collapse on demand, at any client count. Two repairs are cheap and testable: compute the distance
on clipped updates, which caps `d_t` at about `2C`; or use the repository's private-median variant (A-5), whose median
one participant cannot move far. Either makes metric privacy no better than global DP at matched accuracy, which is
already the audit's conclusion, but the attack itself is a new and concrete failure of the published mechanism.

### Active amplification of the label channel

A participant that can poison can also aim. Record-level poisoning attacks work by making the model behave
differently on target points depending on membership ([Tramèr 2022](https://doi.org/10.1145/3548606.3560554), not read
in full; [Mo 2025](https://doi.org/10.48550/arXiv.2507.00423)). The client-level analogue for this project's
label-mix channel (D-1) is to steer the global model, within the clipping norm, so that classes the target is believed
to hold stay under-fitted unless the target takes part, which enlarges the IN-OUT gap on those classes. This is an
idea, not a result: we found no paper that tests it against client inference. It applies to every mechanism, not only
metric privacy, so it belongs in the audit only as a threat-model extension.

### Auditing with canary clients

An empirical privacy number gives the audit a scale that AUC lacks. The one-shot method inserts canary clients whose
updates are random unit vectors scaled to the clipping norm, measures the cosine between each canary and the final
model, and converts the fitted distribution of cosines into an epsilon estimate within the same training run
([Andrew 2024](https://doi.org/10.48550/arXiv.2302.03098)). It reports much lower estimates when only the final model
is released than when every iterate is observed. Applied here, it would give metric privacy and global DP an
empirical epsilon at matched accuracy, the formal-looking number that metric privacy never had. One caution is
specific to metric privacy: canaries are clients, so they enter the distance statistic and change the noise they are
meant to measure. The audit must either exclude them from `d_t` or report the effect.

### Stronger passive attackers on the label channel

Recent label-distribution attacks claim to survive DP. One simulates virtual clients to learn how class mixes shape
per-class generalization over rounds, and reports that the attack stays effective under DP
([Ma 2025](https://doi.org/10.48550/arXiv.2504.21436), preprint, not read in full); another reads label distributions
from the norms of classifier weights across rounds (WLIA, NeurIPS 2026, not read in full; no DOI found). Both are
candidates for the v5 attacker suite (A0), since D-1 says client inference here is label-mix inference.

## Defenses that change what participants observe

### Hidden intermediate models

The every-round view is worth about 0.03-0.04 AUC against metric privacy (v4 Z2), and a defense can remove it by
construction. PPFL trains each layer inside trusted execution environments on clients and server, so that updates and
the layer being trained never leave the enclave; participants see only converged layers, and the authors report
membership and property inference near chance at comparable utility, with about 15% client CPU overhead and three
times longer training ([Mo 2021](https://doi.org/10.1145/3458864.3466628)). Its threat model excludes TEE side
channels, and only small CNNs were tested. For this project the transferable idea is a release policy: participants
receive only some models (the final one, or every k-th). Its value can be measured on committed every-round runs
without new training, by scoring the calibrated attacker on the final checkpoint alone.

### Secret per-client randomness

Several mechanisms amplify privacy through randomness that the adversary does not see, and all inherit the condition
that made subsampling fragile here (v4 Q3, T-A against T-B). Assigning each client a random submodel, with the
assignment secret and the partition public, allows less noise at the same client-level guarantee; with 8 submodels the
noise standard deviation fell from 6.75e-4 to 5.36e-4 and accuracy rose from 76.96% to 79.11%, against 82.18% without
splitting ([Dong 2025](https://doi.org/10.48550/arXiv.2503.03043), preprint). The same paper's balanced iteration
subsampling makes every client participate in exactly k of T rounds, which matches Poisson sampling at large T and
helps at small T. Random check-ins let clients decide participation locally, without server-initiated sampling
([Balle 2020](https://doi.org/10.48550/arXiv.2007.06605), not read in full), and shuffled check-ins add a trusted
shuffler ([Liew 2022](https://doi.org/10.48550/arXiv.2206.03151), not read in full). Splitting a model into a private
local part and a noised public part combines this with personalization
([Li 2026](https://doi.org/10.1109/TCCN.2026.3694029), not read in full). For client inference the open question is
the one v4 already met: whether a curious participant can decode the secret choice from what it sees. A submodel
assignment may be easier to decode than a schedule, since the target's label mix moves only its own block.

## Defenses that harden the aggregate

### Robust aggregation against active participants

If dispersion inflation and poisoning are in scope, the aggregate needs outlier handling. Angular trimmed mean drops
the updates with the largest mean angle to the others and lowers FedPoisonMIA's accuracy, though not to chance
([Mo 2025](https://doi.org/10.48550/arXiv.2507.00423)). A median-based acceptance rule also lowers client-side
distribution inference, evaluated without matched accuracy at 10 clients
([Xu 2024](https://doi.org/10.1145/3589335.3651555)). Theory for combining the two is recent: a 2026 preprint gives a minimax-optimal
convergence bound for Byzantine-resilient FL under user-level DP
([Xiang 2026](https://doi.org/10.48550/arXiv.2611.10898), not read in full). Contribution caps already failed as a
passive defense here (D-6), so the case for robust rules is defensive against active attackers, not a gain against
the passive one.

### Data-sharing augmentations

Mean-augmented FL improves non-IID accuracy by exchanging averaged local data between clients
([Yoon 2021](https://doi.org/10.48550/arXiv.2107.00233), not read in full). An averaged batch reveals a client's label
mix directly, which is the channel D-1 identifies, so this family runs against the project's goal and is not
recommended.

## Candidate additions to v5

| Package | Type | What it tests | Cost |
|---|---|---|---|
| X1 Dispersion inflation | attack on metric privacy | One participant inflates `d_t`; AUC and accuracy of metric privacy with and without the attacker, at 1x-8x noise on EuroSAT and on the frozen head; repairs: distance on clipped updates, private median | Zero-GPU noise analysis from committed logs first; then about 5-10 GPU-h (frozen head on CPU) |
| X2 Canary audit | measurement | One-shot empirical epsilon for metric privacy and global DP at matched accuracy, canaries excluded from or included in `d_t` | Canaries in runs already planned; little extra |
| X3 Release policy | defense (threat model) | Final-model-only and every-k-th release, scored on committed every-round runs | Zero GPU |
| X4 Secret submodels | defense (T-A) | Random submodel assignment plus a decoding attacker, as Q6a-0 did for schedules | CPU head screen first |
| X5 Label-channel attackers | attack suite | Virtual-client and weight-norm attackers added to A0 | CPU |

In `ROADMAP.md` version 2, X1 and X2 keep their names, X3 became V1, X4 became V2 and X5 became A0 item 5.

X1 is the strongest candidate: it is specific to metric privacy, follows from the published mechanism, and adds a
second, independent failure to the audit paper (the first being A-3). X3 is free and settles how much of the leakage
needs the every-round view.
