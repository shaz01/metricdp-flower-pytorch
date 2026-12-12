# Research roadmap v6: finish the audit paper, LSMA on fixed features, the attack paper, cross-silo

Version 1, 2026-12-06. Status: **approved 2026-12-06 (Section 10 decision 1): the owner chose all four directions below and
approved the Section 1 defaults.** Target folder: `research/cia_roadmap_v6/`.

Built on `research/cia_roadmap_v5/RESULTS_HANDOFF.md` (v2-v5, 323 of 323 numbers checked; Section 9 lists the open
questions) and `research/cia_roadmap_v5/ROADMAP.md` (its measurement standard, Section 2, stays binding, including T-C
results standing apart from passive gates). Process rules from v2-v5 carry over: a protocol before any run with gates fixed
before results; one declared extension, then `ESCALATION.md` to stop; agents never merge into `master`; no
`Co-Authored-By`; every new analysis reproduces a published number to 3 decimals before it reports.

## 0. Why a v6

v5 left four things the owner wants to move on:
1. The **audit paper** (`research/cia_paper_draft/PAPER.md`, Sections 1-10) is a full draft but unreviewed. It is the
   programme's main deliverable.
2. **LSMA works on a frozen head (S1: -0.101 at 0.843) and not on a CNN trained from scratch (S2).** The realistic setting
   in between is federated head-tuning on pretrained features. S1's caveats are open: one dataset, no rare-class holders,
   formal `mu` 6.34 against global DP's 2 at matched noise.
3. **Dispersion inflation (X1) is the clearest novel result.** A standalone attack paper needs the 3-client setting of
   the original paper, a stealth variant, and the repair (b) on the CNN (Agent L's v5 closing summary).
4. **Cross-silo (3-5 clients)** is where metric privacy is most likely deployed and where the loss attacker saturates
   (A-7). Whether anything is measurable there is itself the question.

## 1. Owner decisions (defaults approved in Section 10 decision 1)

| # | Decision | Default |
|---|---|---|
| 1 | Scope | All four: paper finish (W2), LSMA on fixed features (L1), attack paper (A1), cross-silo (C1) |
| 2 | Agent | One agent, Agent L, on the CUDA laptop, as in v5. Pre-authorization as v5 decision 1: gated training runs open without waiting, within caps; stop on a failed or untestable gate, a blind attacker, a projection above 1.25x a cap, or an ambiguous protocol question (write `ESCALATION.md`, close the package with its report, continue elsewhere) |
| 3 | Compute | About 100 GPU-h expected, cap 100 (A1 80, C1 20); L1 and W2 are CPU only |
| 4 | "Beats" and `R` | Unchanged from v5 decision 5 and v5 Section 10 decision 2(b): gate at `R = 64` where the design runs it, `R = 32` reading reported |
| 5 | Attack paper | A1 is the **cut-down set**; the owner decides the full set (R = 64 on EuroSAT, `lambda` sweep, CIFAR-10) after A1 closes |
| 6 | Stealth criterion (A1) | The inflating participant keeps `d_t` at no more than **3x the honest median pairwise distance** (a plausible outlier-filter threshold), fixed now |

## 2. Packages

| Package | What | Machine | Branch | Cost (cap) | Depends on |
|---|---|---|---|---|---|
| W2 Audit paper finish | Review and finish `PAPER.md`: consistency, limitations, figures (each carries one plain-language claim), an `OWNER_REVIEW.md` of points that need the owner. Never declares the paper final | CPU | `docs/cia-paper-finish` | none | approval |
| L1 LSMA on fixed features | Federated head-tuning on pretrained features | CPU | `feature/cia-v6-lsma-fixed` | CPU | approval |
| A1 Attack paper (cut-down) | Three experiment sets, then the paper draft | GPU | `feature/cia-v6-attack` | about 65 GPU-h (80) | approval |
| C1-0 Cross-silo design | Protocol and power memo for 3-5 clients | CPU | `feature/cia-v6-cross-silo` | none | approval |
| C1 Cross-silo screen | Only if C1-0 finds a testable question | GPU | same | up to 20 GPU-h (20) | C1-0 |
| R4 Results handoff | Cumulative v2-v6 handoff, every number checked (`handoff/check_numbers.py` pattern) | CPU | `docs/cia-v6-handoff` | none | last package |

### W2 Audit paper finish
- Read `research/cia_paper_draft/PAPER.md`, its checker and the v5 handoff. Keep the number checker passing (every decimal
  traces to a committed report).
- Make the paper's spine explicit: A-3 (metric privacy leaks like global DP at matched accuracy), A-7 (the original paper's
  3-client claim fails), A-4 and Q7 (noise level), X1 and X2 (active attacker and canary audit, T-C kept apart), D-3/D-4
  under T-A and T-B, and the bounded defense space with LSMA's fixed-feature result.
- Produce the paper's figures from committed tables (derived tables in `tables/`), one claim per figure.
- Write `OWNER_REVIEW.md`: claims that need a decision (framing, venue, how strongly to word X1's "removed" result), gaps
  a reviewer will raise, and which of them A1 or L1 would close. No new numbers beyond committed artifacts.
- Update the paper when L1 or A1 results land (L1's CIFAR-10 head, A1's 3-client attack) and re-run the checker.

### L1 LSMA on fixed features (CPU)
- **Question.** Does S1's gain at 0.843 hold on a second dataset and on a partition where some classes have few holders,
  and what does LSMA's formal accounting cost?
- **Design (protocol first).** S1's frozen-head regime and arms (LSMA, LSMA without server noise, global DP, metric privacy,
  PN, logit adjustment, the fixed-denominator control), at `R = 64`, strongest of the four S1 attackers, vanilla
  validation at least 0.65:
  1. **CIFAR-10 head** on pretrained features (Agent L fixes the extractor and records why in the protocol; the extractor
     is public and unrelated to the clients' records), label-Dirichlet 0.3, 48 slots.
  2. **Rare-class panel**: a partition (label-Dirichlet with low alpha, or an explicit one) in which some classes have at
     most 3 holders, so that v5 ROADMAP Section 2 item 3 is testable; report those targets as their own row.
  3. **Formal accounting**: LSMA's `mu` (worst case, with the holder-count floor `m`) next to global DP's at matched
     accuracy, for each panel; report the floor's effect.
- **Gate G-L1** (as G-S1, fixed in the protocol before any run): LSMA at least 0.05 below global DP and metric privacy and
  at least 0.03 below PN and the control at one accuracy target per panel, intervals below 0; rare-class row reported
  apart. Untestable targets are named, not folded.
- **Outcome rules.** Pass on CIFAR-10 and the rare-class panel: LSMA is a fixed-feature defense with a stated formal cost,
  and a second paper is possible. Fail on either: the report says which, and LSMA stays a single-panel result.

### A1 Attack paper, cut-down set (GPU; threat model T-C)
Reproduce first: P3's metric privacy 1x AUC 0.706 and X1's attacked EuroSAT numbers (AUC 0.719 at 2x). T-C results stay
apart from every passive gate.
1. **3-client Alzheimer setting** (the original paper's): inflation attack and repair (a) against metric privacy at the
   paper's noise levels (`z = 0.01` and `z = 0.024`), target identifiability with and without the attacker, P1's design
   (`results/cia_v3/infra/paper_runner.py`). About 15-25 GPU-h (cap 28).
2. **Stealth variant on EuroSAT**: the inflating participant keeps `d_t` at no more than 3x the honest median (decision 6),
   and an alternate-round variant at the same limit; metric privacy 2x and 4x, P3's design, `R = 32`, every round logged.
   About 28 GPU-h (cap 32).
3. **Repair (b) (private median) on the CNN**: attacked only, 2x and 4x. About 14 GPU-h (cap 16).
- **Outcome reading** (fixed now, reported not gated): "configured protection removed" if attacked minus vanilla AUC lies
  above -0.02 by the pair jackknife at 97.5%; stealth succeeds if it holds at the 3x limit.
- **Draft.** After the runs, write `research/cia_attack_paper_draft/PAPER.md` (branch `docs/cia-attack-paper-draft`): the
  attack, why it follows from the code, results on the head, EuroSAT and the 3-client setting, the stealth limit, the two
  repairs, and the general lesson (a DP mechanism whose noise is set from client data is manipulable by a client). Number
  checker as for the audit paper. State plainly which items of the full set are still missing.

### C1 Cross-silo (3-5 clients)
- **C1-0 (CPU, no runs).** Write `research/cia_roadmap_v6/cross_silo/DESIGN.md`: what can be measured at 3-5 clients when the
  loss attacker saturates (candidates: TPR at low FPR, the noise-level side channel A-4, d' against a weaker or
  budget-limited attacker, an attacker with fewer shadow records), the replicate and pair design, and a power check. End
  with one of: (a) a testable question with a gate, cost and cap, or (b) "not measurable with the attackers built",
  with the reason. Reproduce A-7's 3-client numbers first.
- **C1 screen** opens on its own only if (a), within 20 GPU-h; otherwise C1 closes with the memo.

### R4 Results handoff
Cumulative handoff v2-v6 in the format of v5's, every headline number checked.

## 3. Order
1. W2, L1 and C1-0 start together (CPU). A1's three sets run on the GPU from the start, in the order 1, 2, 3.
2. L1's results update the paper; A1's runs go to the attack paper draft as they land.
3. C1 opens only after C1-0 and only if gated.
4. R4 last. Then Agent L writes `~/cia-laptop/v6/OWNER_SUMMARY.md` (outcomes with numbers, what waits on the owner,
   branches ready to merge, what the full attack-paper set would still cost).

## 5. Version 1.1 additions (2026-12-08; Section 10 decision 2)

Proposed after the first v6 results, to make both papers stronger. All pre-authorized under Section 10 decision 2, within
their caps and under the same stop rules (decision 2 of Section 1). Order: the CPU items start now, beside A1's set 3;
GPU items follow set 3 in the order below.

### Audit paper (W2 additions; no GPU; branch `docs/cia-paper-finish`)
1. **Formal equivalence margin.** Fix a margin of 0.03 AUC (stated in the paper as pre-registered by the v2-v4 gates) and
   re-express every headline matched-accuracy comparison with an equivalence reading (interval inside +-0.03, or not), from
   committed intervals only. The borderline comparison at 0.660 (+0.015 [+0.000, +0.030]) is reported as at the edge.
2. **A short analytic "why".** Half a page from v4's Gaussian model (Z3): at equal effective noise the separability is equal,
   so a data-dependent noise level cannot beat global DP at matched accuracy; state its assumptions and where the
   empirical `d'` ratio 0.93-1.09 agrees.
3. **Measurement pitfall as a contribution.** Foreground v2's finding that IN and OUT trajectories of one seed drew the same
   DP noise (realized-noise correlation 0.93-1.00 at 48 clients), so paired scores cancel the noise and "leakage barely
   responds to noise" was partly an artifact; it motivates the audit design.
4. **New abstract and title.** Three claims (equivalent at matched accuracy; the original claim fails in its own setting;
   an active participant can cut the noise, with repairs); open with A-7 as the hook, A-3 as the thesis. Working title:
   "Equal Accuracy, Equal Leakage: Auditing Metric Privacy Against Client Inference in Federated Learning". The owner picks
   the final title. Update the paper with L1's and A1's results and re-run the checker.

### Attack paper (A1 additions; branch `feature/cia-v6-attack`, draft on `docs/cia-attack-paper-draft`)
5. **Dose-response on the frozen head (CPU, about 3 CPU-h).** P5's design, metric privacy at mu 2 (and one more level),
   `lambda` in {2, 5, 10, 20}, inflation always on and alternate rounds; noise ratio and attacked AUC against `lambda`, with the
   3x outlier-filter line. Reproduce X1's head numbers first (0.631 unattacked, 0.810 at `lambda` = 10).
6. **Canary audit under attack (GPU, about 3 GPU-h, cap 6 for items 6 and 7 together).** X2's tooling (canaries excluded from
   `d_t`), metric privacy at 1x and 2x with the `lambda` = 10 attacker present, 3 seeds, against X2's unattacked runs;
   report the empirical `mu` with and without the attack. Reproduce X2's unattacked numbers first.
7. **3-5 client head screen (CPU, about 2 CPU-h)** as costed in `research/cia_roadmap_v6/cross_silo/DESIGN.md` Section 6;
   replaces the saturated 3-client set 1 as the main small-federation evidence (set 1 stays as the mechanical demonstration).
8. **Reframe.** The attack paper's title and abstract say "cut" or "shrink" the noise, not "switch off", unless item 9 resolves
   the "removed" rule; add a short section on other data-dependent calibrations (adaptive clipping) as analysis only, the
   incompatibility with secure aggregation, and the repair trade-off as a frontier.

### Optional packages, pre-authorized by decision 2
9. **R = 64 on EuroSAT (GPU, about 42 GPU-h, cap 45; branch `feature/cia-v6-attack-r64`).** Replicates 32-63 of X1's EuroSAT
   configurations (attacked metric privacy 2x and 4x, repair (a) at 4x, vanilla, unattacked metric privacy 2x and 4x; same
   design seed), so the "removed" rule is read at `R = 64`. Reproduce X1's `R = 32` readings first. Result reported in both
   papers' wording.
10. **FEMNIST by writer (GPU, about 15-25 GPU-h, cap 30; branch `feature/cia-v6-femnist`).** Natural feature skew. Protocol
   first (writers as clients, public records from held-out writers, the P3 design as far as it transfers, `R = 32`, every round
   logged), then: vanilla (attacker validation at least 0.65 and the D-1 surrogate test of S4 part (i)), global DP and metric
   privacy at matched accuracy (A-3 on a natural partition). If the dataset cannot be obtained or the design does not transfer,
   write `ESCALATION.md`, close with the reason and continue; a one-time download is allowed.

### Attack paper, second round (items 11-14; Section 10 decision 3; CPU only, branch `feature/cia-v6-attack`)
11. **Federation-size sweep (CPU, about 4-6 CPU-h).** The frozen head at n = 6, 12, 24 and 48 clients (the 6-client design of
    item 7 and P5's 48-client design are the two ends), one inflating participant at `lambda` = 2 and 10, metric privacy at
    matched `mu`; noise ratio, attacked AUC and the "removed" rule against n. Reproduce item 7's 6-client numbers first.
    One figure: attack strength against federation size (small cross-silo federations are the exposed case).
12. **Formal statement (no compute).** A proposition in the attack paper: with `sigma_t = z C / (n d_t)` and one participant
    free to choose its submission, the effective privacy loss is unbounded as `lambda` grows (give `mu_eff(lambda)`); with
    repair (a) (`d_t <= 2C`) the loss is bounded and stated explicitly; state assumptions. Plot `mu_eff(lambda)` against the
    canary-audit estimates (item 6) and the dose-response (item 5) where they overlap.
13. **Best stealth attacker (CPU; optional CNN check, cap 3 GPU-h).** Against a server filter at 3x the honest median, the noise
    can fall by at most about 3x (effective ratio about 0.33). Build an adaptive attacker that sets `lambda_t` each round to
    sit just under the 3x limit, with oracle knowledge of the honest median (an explicit upper bound, labelled as such), and
    report its noise ratio and attacked AUC on the head at 6 and 48 clients; run one EuroSAT 2x check only if the head result
    makes it informative.
14. **The filter as a defense, and repair (b)'s breakdown (CPU).** (a) Score a "reject the round if `d_t` exceeds k times the
    honest median" rule (k in {2, 3, 4, 5}) as a detector of attacked rounds from committed distance diagnostics (A1 sets 2
    and X1): detection and false-alarm rates per round, and the attack's AUC after filtering. (b) Private-median breakdown:
    on the head, 1 to n/2 colluding participants inflating, at n = 6 and 12 and 48; attacked AUC and noise ratio against the
    number of colluders.

### A-7 with a secret participant count (item 15; Section 10 decision 4; GPU, cap 12; branch `feature/cia-v6-a7-fixed-denominator`)
15. **Why.** In P1's 3-client setting the noise standard deviation is `z C / (n_t d_t)` with `n_t` the number of
    participants: 3 in IN worlds, 2 in OUT worlds. A noise-level-only attacker scores 1.000 for **both** mechanisms
    (`research/cia_roadmap_v6/cross_silo/DESIGN.md` Section 3), so A-7's calibrated AUC of 0.973-1.000 may mostly be the
    participant count read from the noise level, which affects global DP as much as metric privacy. The paper does not
    say this.
    **Design.** P1's setting (vanilla, global DP and metric privacy at `z = 0.01` and `z = 0.024`, 20 IN/OUT pairs, separate
    seeds per world) with a **fixed denominator** (v1 decision 1: the count is secret, the noise does not depend on `n_t`;
    the same in both worlds). Reproduce P1's committed AUCs first. Report the calibrated attacker on the noisy shadow and,
    beside it, on the clean shadow (vanilla scores 1.000 there; its 0.637 on the noisy shadow reflects the shadow's
    variance), the noise-level-only attacker, accuracy and the paper's statistic.
    **Reading, fixed before the runs.** "A-7 stands without the count channel" if, for both mechanisms at the paper's
    accuracy, the calibrated AUC's 95% interval lies above 0.65; "A-7 is the count channel" if the interval includes 0.5;
    otherwise report the numbers without a verdict. Accuracy may move under the fixed denominator: report it, and do not
    claim a match that is not there.
    **Disclosure in the papers, whatever the result.** Section 5 of the audit paper (and the attack paper where it cites
    the 3-client setting) states the count channel, that it applies to global DP too, and what the fixed-denominator rerun
    found. A-7 is not used as the paper's opening hook; A-3 leads.
    **Order.** After item 9 (R = 64) and before item 10 (FEMNIST).

### A-7 at matched accuracy, and the smaller FEMNIST design (Section 10 decision 5)
16. **A-7 with a secret count at matched accuracy (GPU, cap 12; branch `feature/cia-v6-a7-matched`).** Item 15 hides the
    count but does not match accuracy: at `z = 0.024` metric privacy is at 0.945 and global DP at 0.762, and metric
    privacy's noise level still separates IN from OUT (0.828-0.887). Compare the two mechanisms at matched accuracy in
    that setting (fixed denominator, the v5 matched-accuracy statistic, as many pairs as the cap allows, chosen by a power
    estimate written in STATE.md before any run). **Reading, fixed before the runs**, on metric privacy minus global DP in
    calibrated AUC with its 97.5% interval: "metric privacy leaks more" if the interval lies above 0 and the estimate is
    at least 0.05; "equivalent" if the interval lies within +-0.05; otherwise "inconclusive". Whatever the result, the
    audit paper's title, abstract and Findings 1 and 3 must agree with it.
    **Order.** First.
10 (revised). **FEMNIST, smaller design (GPU, cap 35, stop at 43.75; branch `feature/cia-v6-femnist`).** Option 1 of that
    branch's `ESCALATION.md`: about 16 active clients and 25 rounds, otherwise item 10 as written, and stated in the paper
    as a smaller setting than EuroSAT's. First measure one run. The GPU sat at 0-3% in the first attempt, so changes that
    only speed up data loading or per-client work are allowed if they leave the results unchanged (verify). Update the
    protocol and STATE.md before the runs; if the projection still exceeds the stop, escalate.
    **Order.** After item 16.

**Deferred by the owner (2026-12-09):** a second data-dependent mechanism (adaptive clipping) as an experiment, and a second
harm (record-level membership inference with the noise removed). Both wait for a later decision.
**Owner actions, not agent work:** responsible disclosure to the metric privacy authors before submission, and checking the
authors' reference implementation if one exists. The agent drafts a disclosure paragraph for the attack paper but sends nothing.

**Not authorized:** a larger-model or longer-training study (needs a design and a decision), any LSMA work beyond L1.
**Cap:** v6's additions are 6 + 45 + 30 = 81 GPU-h (items 11-14 add CPU work and at most 3 GPU-h from inside the first 6) on top of Section 1 decision 3, so v6 totals about 181 GPU-h.

## 10. Owner decisions after approval

| # | Decision |
|---|---|
| 1 | **2026-12-06: v6 approved** (owner, in a Claude Code session on the laptop, after being shown the plan, caps and defaults): all four directions (W2, L1, A1 cut-down set, C1) with the Section 1 defaults. Gated training runs are pre-authorized as in v5 decision 1, within the Section 2 caps (A1 80, C1 20 GPU-h). The full attack-paper set and any further LSMA work are separate owner decisions |
| 2 | **2026-12-08: version 1.1 additions approved and pre-authorized** (owner, in a Claude Code session on the laptop, after being shown the estimates): Section 5 items 1-10 (audit-paper additions; the three cheap attack-paper items with a GPU cap of 6 GPU-h; the `R = 64` extension, cap 45 GPU-h; FEMNIST, cap 30 GPU-h), under Section 1 decision 2's stop rules. Expected finish: about Friday 11 December or the weekend. A larger-model study is not authorized |
| 3 | **2026-12-09: attack-paper items 11-14 approved and pre-authorized** (owner, in a Claude Code session on the laptop): the federation-size sweep, the formal statement, the best stealth attacker and the filter and repair-(b) breakdown tests, CPU only, under Section 1 decision 2's stop rules. The second-mechanism experiment and the record-level second harm are deferred. Disclosure to the original authors is an owner action |
| 4 | **2026-12-10: item 15 approved and pre-authorized** (owner, in a Claude Code session on the laptop): rerun A-7's 3-client setting with a secret participant count (fixed denominator), cap 12 GPU-h, run between items 9 and 10; both papers disclose the count channel whatever the result. This replaces item 4's "open with A-7 as the hook": the audit paper leads with A-3 |
| 5 | **2026-12-11: item 16 and the smaller FEMNIST design approved and pre-authorized** (owner, in a Claude Code session on the laptop): A-7 at matched accuracy with a secret count, cap 12 GPU-h; FEMNIST with the shrunk design of its ESCALATION option 1, cap 35 GPU-h (stop 43.75); item 16 runs first |
| 6 | **2026-12-11: full FEMNIST if the data-loading fix makes it affordable** (owner, in a Claude Code session on the laptop). Time one full-design run (item 10 as first written: 32 clients, 50 rounds) with the faster loader, run as planned (two shards), alone on the GPU after item 16. If the projection for stage A and its fill-in runs is at most **70 GPU-h**, run the full design (cap 80 GPU-h, stop 87.5); this replaces decision 5's smaller design. Otherwise (the old estimate of about 142 GPU-h essentially holds) run decision 5's smaller design (cap 35, stop 43.75). Record the measured time and the choice in STATE.md before the runs |
| 7 | **2026-12-13: FEMNIST metric privacy at 0.5x approved and pre-authorized** (owner, in a Claude Code session on the laptop): 32 replicates of metric privacy at noise ratio 0.5x, item 10's full design and seeds law, cap 4 GPU-h (stop 5), so that target (b) (global DP at 2x, accuracy 0.318) can be bracketed. Reading fixed before the run: Amendment 3's targets and words unchanged; if 0.318 is still outside metric privacy's curve, (b) stays "not testable" and no further level is run without the owner. Then update both papers (title, abstract and Finding 1 must agree), the handoff and STATUS, run the full suite, and write a new owner summary |
