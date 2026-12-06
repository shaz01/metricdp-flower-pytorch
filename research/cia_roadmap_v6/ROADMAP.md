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

## 10. Owner decisions after approval

| # | Decision |
|---|---|
| 1 | **2026-12-06: v6 approved** (owner, in a Claude Code session on the laptop, after being shown the plan, caps and defaults): all four directions (W2, L1, A1 cut-down set, C1) with the Section 1 defaults. Gated training runs are pre-authorized as in v5 decision 1, within the Section 2 caps (A1 80, C1 20 GPU-h). The full attack-paper set and any further LSMA work are separate owner decisions |
