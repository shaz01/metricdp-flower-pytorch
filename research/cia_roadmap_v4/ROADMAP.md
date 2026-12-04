# Research roadmap v4: closing the audit, stating subsampling's condition, and two gated defense screens

Version 1, 2026-11-28. Status: **approved by the owner on 2026-11-28** (Section 1 defaults, with decision 4 changed:
Section 10 decisions 1-2). One agent, Agent L, works on the owner's Ubuntu Legion laptop; its prompt is in Section 7.

Built on:
- `research/cia_roadmap_v3/RESULTS_HANDOFF.md`, the cumulative v2+v3 results handoff, checked against the committed
  analysis files (`tables/handoff_v3_number_check.csv`, 38 of 38 match);
- `ANALYSIS.md`: the v3 synthesis and three zero-GPU diagnostics (Z1 schedule inference, Z2 the every-round view and
  low FPR, Z3 scale and structure);
- `NOVELTY_REFRESH.md`: questions N1-N8 against the literature to 2026-11-28;
- `DIRECTIONS.md`: eight directions (G1-G8), scored;
- `PROPOSAL.md`: the cohort-decoding threat and the histogram-balanced cohort defense (Q6).

Process rules from roadmaps v2 and v3 carry over unless changed here:
- a protocol before any run, with gates fixed before results;
- one declared extension, then `ESCALATION.md` to stop;
- agents never merge into `master`; no `Co-Authored-By`;
- the owner closes packages.

## 0. Why a v4

Roadmap v3 closed on 2026-11-09 (P0-P3, P5 and the P6 memo merged; P4 off by its own rule). Its outcome:
- **The audit holds.** Metric privacy leaks like global DP at matched accuracy in three settings (A-3), and the
  published protection claim fails in the paper's own setting (A-7).
- **The positive result did not survive.** The composite (subsampling with logit adjustment) leaks more than metric
  privacy against an attacker who knows the sampling schedule (+0.097 [0.042, 0.151]), and does not replicate on
  CIFAR-10.
- **Decision 1 (the paper form) is open.**

The zero-GPU diagnostics in `ANALYSIS.md` add three facts that shape v4:
1. **Z1.** The composite's reversal needs the schedule. Attackers that watch every round without it stay at the
   standard attacker's level: composite minus metric privacy -0.113 to -0.117 at 0.740. A Gaussian model reproduces
   both regimes and predicts that blind inference improves with training length.
2. **Z2.** Watching every round raises metric privacy's AUC by +0.025 / +0.041. Global DP was never scored at every
   round, so A-3 at every round is the one open leg of the audit.
3. **Z3.** Every noise-side mechanism has been equivalent to global DP at matched accuracy, and correlated noise is
   predicted to be worse under full participation. A defense must change the client's footprint in the release, not
   the noise.

v4 therefore:
- closes the audit (Q1, about 15 GPU-h);
- writes the paper with subsampling stated per threat model (Q2, Q3);
- opens the two signal-side defense screens only behind gates and owner decisions (Q4 on CPU, Q5 on GPU);
- tests a new threat to subsampling's protection, cohort decoding, with a matching defense (Q6, CPU first).

## 1. Owner decisions (proposed defaults, to approve or change)

| # | Decision | Proposed default | Alternatives |
|---|---|---|---|
| 1 | Paper form (v3 decision 1, open) | **Audit paper with a "what does and does not beat it" section.** Spine: A-3 (three settings, plus every round from Q1) and A-7. Supporting: A-1, A-2, A-4, A-5, A-6. Section: D-3/D-4 under two named threat models (Z1), CIFAR-10's non-replication, the noise-side/signal-side analysis (Z3). No new-mechanism claim | Hybrid (the evidence no longer supports a positive defense claim); bare audit without the defense section |
| 2 | Threat model for subsampled mechanisms | **Report both:** T-A, curious participant with a secret schedule (default cross-silo and cross-device deployment); T-B, schedule-knowing (server, colluder, leaking protocol). v3 decision 8 stays true for T-B; Z1 shows the "can infer" branch empty at 50 rounds | T-B only (decision 8 as written: the composite is reported as failing, without Z1) |
| 3 | Compute | **About 15 GPU-h expected for the paper (Q1), cap 21**, escalation at 1.25x. Optional: Q3's 100-round test (cap 25). Defense screens: Q5 cap 40 GPU-h, only if opened; Q4 is CPU (CNN stage 15 GPU-h, only if its head stage passes and the owner opens it) | Paper packages only |
| 4 | Agents (**superseded by Section 10 decision 1:** one agent, Agent L, on the owner's Ubuntu Legion laptop, the project's only machine) | **Two, as in v3.** Agent P on the compute server: Q1, then Q3-T and Q5 if opened. Agent F on the owner PC: Q2 (paper tables and figures), Q3's write-up, Q4 | One agent |
| 5 | Q4, the label-channel head screen (P6 stage 1) | **Open now, CPU only**, with the two control arms of `DIRECTIONS.md` G3 (presence-only attacker, data-minimization arm). The CNN stage needs a new decision | Keep closed until the paper is drafted |
| 6 | Q5, personalization | **Pilot only after Q1 closes** (4 replicates, about 3 GPU-h). The screen needs a new decision after the pilot | Open the full screen; do not open |
| 7 | Carried-over decisions | All of v2's and v3's, including v3 decision 9 (no IN-count correction; absolute AUC conditional on design and `R`) and the P6 design decisions 2-3 | — |
| 8 | "Beats metric privacy" | **Unchanged:** all-candidate AUC at least 0.05 lower at matched accuracy, 97.5% pair-jackknife interval below 0, `R = 32`; every claim names its attacker and threat model (T-A or T-B). Personalized mechanisms are compared in personalized-accuracy space with every baseline personalized the same way | — |
| 9 | Q6, the cohort-decoding threat and HBSC defense (`PROPOSAL.md`) | **Open Q6a-0 now (CPU)**; Q6a on the GPU only if Q6a-0 passes; Q6b only if Q6a confirms the threat. Cap 20 GPU-h | Run Q6a directly; do not open |

## 2. Measurement standard v4

Standard v3 (`research/cia_roadmap_v3/ROADMAP.md` Section 2) stays binding, with these additions:

1. **Every-round logging for every new run**, full participation included. Gates report the 11-checkpoint and the
   51-checkpoint calibrated attackers side by side; a gate names the one it uses.
2. **Low-FPR operating points.** TPR at 1% and 5% FPR, with pair-jackknife intervals, in every gate table. At about 512
   OUT trials per configuration, 1% FPR rests on about 5 false positives, so it is reported, not gated.
3. **The `d'` scale.** Every matched-accuracy AUC difference is also given as the ratio of `d' = sqrt(2) Phi^-1(AUC)`,
   which removes the ceiling compression that made CIFAR-10 hard to read.
4. **Intervals near AUC = 1.** Pair bootstrap clipped to [0, 1], not a normal approximation (A-7's published bounds
   1.018 and 1.014).
5. **Blind and schedule-aware attackers for subsampled mechanisms.** Both Z1's blind set
   (`research/cia_roadmap_v4/diagnostics/diagnostics.py`, `blind_statistics`) and P3's every-round attacker; the claim
   names T-A or T-B.
6. **Personalized comparisons.** Baselines receive the same local head fine-tuning as the personalized mechanism, and
   global accuracy is reported alongside personalized accuracy.
7. **Reproduce-first stays.** New analysis code reproduces a published number to 3 decimals before reporting.
   `diagnostics.py` reproduces C1's -0.095 [-0.137, -0.053] and P3's three gates.

## 3. Work packages

| Package | Direction | Agent, resource (single laptop) | Branch | Cost (cap) | Depends on |
|---|---|---|---|---|---|
| Q1 Every-round global DP leg | G1 | L, laptop GPU | `feature/cia-v4-every-round` | about 15 GPU-h (21) | approval |
| Q2 Paper tables and figures (R1 part 2) | G1 | L, laptop CPU | `feature/cia-v4-paper` | CPU | approval; Q1 for the final A-3 table |
| Q3 Sampling secrecy | G2 | L (write-up on CPU; optional 100-round test on the GPU) | `feature/cia-v4-sampling` | 0 (test: 25) | approval; test needs decision 3 |
| Q4 Label-channel head screen | G3 | L, laptop CPU | `feature/cia-v4-label-channel` | CPU (CNN stage 15 GPU-h) | decision 5 |
| Q5 Personalization pilot and screen | G4 | L, laptop GPU | `feature/cia-v4-personalization` | pilot about 3, screen 40 | Q1 closed; decision 6 |
| Q6 Cohort-decoding threat and HBSC defense | G8 | L (Q6a-0 on CPU; Q6a, Q6b on the GPU) | `feature/cia-v4-cohort` | Q6a 3-7, Q6b 5-10 GPU-h (20) | decision 9 |
| R2 Results handoff | — | L | `docs/cia-v4-handoff` | — | the packages that ran |

### Q1 Every-round global DP leg (Agent P; G1)

- **Design.** EuroSAT, M2's regime, `design_seed = 2` (P3's), `R = 32`, every-round shadow-loss logging. Global DP at
  `r` 0.001546, 0.003092, 0.006184 (1x, 2x, 4x) and metric privacy at 4x: 128 runs. P3's metric privacy at 1x and 2x
  (every round logged) complete the metric-privacy curve.
- **Reproduce first:** P3's metric privacy 1x at 11 checkpoints, AUC 0.706, and Z2's +0.025 [-0.000, 0.051] at 51
  checkpoints.
- **Statistic.** A1's matched statistic at 0.740 and 0.660, with the 51-checkpoint calibrated attacker for both
  mechanisms; the 11-checkpoint result on the same runs alongside.
- **Gate G-Q1.** At each bracketed target, metric privacy minus global DP inside +-0.03 by the pair jackknife at 97.5%
  is "equivalent at every round". Outside it, the A-3 text changes. Either outcome goes into the paper; a target
  outside a curve's range is "not testable".
- **Fairness:** lowest-client accuracy at the targets.

### Q2 Paper tables and figures (Agent F; G1)

- Rebuild every gated number of the paper under standard v4 items 2-4 (TPR at low FPR, `d'` ratio, clipped
  intervals), from committed scores only. Reproduce first.
- R1 part 2: the paper's figure set. Each figure makes one plain-language claim (supervisor's rule, 2026-08). The
  figures in `research/cia_roadmap_v4/figures/` are drafts to start from.
- No gate: Q2 produces `reports/cia_v4_paper_tables.md` and the figures, and the owner closes it.

### Q3 Sampling secrecy (Agent F, write-up; Agent P, optional test; G2)

- **Write-up (zero GPU):** D-4 under T-A and T-B from Z1, with the Gaussian model and its limits, for the paper's
  defense section.
- **Optional test Q3-T** (decision 3): the composite and metric privacy at 100 rounds, two levels each, every round
  logged (about 128 runs). This also answers v3's P4 accuracy-ceiling question.
  - **Gate G-Q3:** the best of Z1's blind attackers on the composite at 100 rounds, compared with the Gaussian model's
    prediction using the contrast measured in the same runs. "Confirmed" if the prediction lies inside the attacker's
    level interval at both levels; otherwise "model rejected", with the measured values reported.
  - The paper's T-A statement at 100 rounds follows from the matched statistic with the best blind attacker.

### Q4 Label-channel head screen (Agent F; G3; P6 stage 1)

- **Design** as in `research/cia_roadmap_v3/label_channel/DESIGN.md` Section 5.0 and v3 decisions 2-3: P5's frozen
  head regime (B4's head, 20 public images, `T = 10`, `n = 48`, randomized inclusion, `R = 32`, P5's design seed).
  PN (fixed subset, no fill-in), LDPM's local Algorithm 1, RR-Label and logit adjustment (reported, not gated), all
  under the same server-side global DP.
- **Added control arms:**
  1. **data minimization:** a fixed random subset of the same total size as PN's, no class balancing, under the same
     global DP;
  2. **presence-only surrogate attacker:** shadow records replaced by public records matching only the target's class
     *set*.
- **Gate G-Q4** (fixed in the protocol before any run), at one of P5's targets:
  - at least 0.05 below global DP;
  - no worse than LDPM by more than 0.03;
  - at least 0.03 below the data-minimization arm.

  If the presence-only attacker is within 0.03 of the full attacker on PN, the protocol reports "presence channel open",
  and the owner may revisit decision 2b (fill-in) before any CNN stage.
- **Cost:** CPU; P5's 832 head runs took 0.32 CPU-h.

### Q5 Personalization pilot and screen (Agent P; G4)

- **Mechanism.** FedRep-style: the convolutional body is trained under DP-FedAvg (client-level clipping and noise on
  the body update); the classifier head stays local and is never released.
- **Pilot** (decision 6): personalized vanilla and body-only release, 4 replicates.
  - Gate: the calibrated attacker on a per-checkpoint linear probe reaches AUC at least 0.65 on personalized vanilla.
  - Otherwise the screen stops ("no leakage to defend").
- **Screen** (new decision after the pilot):
  - PFL at 3 noise levels; global DP (3 levels) and metric privacy (2 levels), each given a local head fine-tuned on
    the final released body; about 256 runs.
  - Attackers: (a) the calibrated probe-loss attacker; (b) the label-mix surrogate attacker (D-1); (c) a shared-part
    distribution attacker after Ma et al. 2026.
  - **Gate G-Q5:** at least 0.05 below personalized global DP and personalized metric privacy at one matched
    personalized-accuracy target, under the strongest of (a)-(c), interval below 0; lowest-client personalized
    accuracy reported.

### Q6 Cohort-decoding threat and HBSC defense (Agents F and P; G8)

Design, evidence and gates are in `PROPOSAL.md` Sections 3-5. Order:
1. **Q6a-0 (Agent F, CPU):** P5's frozen-head regime with subsampling and per-class probe losses. Gate: the median
   realized per-round `d'` of the cohort-decoding attack (CDA) is at least 0.8.
2. **Q6a (Agent P, GPU):** P3's composite levels with per-class probe losses. **Threat confirmed** if CDA brings
   composite minus metric privacy at 0.740 above -0.05.
3. **Q6b (Agent P, GPU):** only if Q6a confirms. HBSC must be at least 0.05 below metric privacy under CDA and the
   best Z1 blind attacker, interval below 0, at no more than 1 pp lower lowest-client accuracy than the composite.

Reproduce first: `diagnostics/cohort_decoding.py`'s C1 contrast at `r` 0.000773 (0.431), and P3's every-round gate.

### R2 Results handoff (Agent F)

A cumulative handoff in the format of `research/cia_roadmap_v3/RESULTS_HANDOFF.md`, written after the last v4 package
closes.

## 4. Decision flow

1. Owner approves Section 1 (or changes it); recorded in Section 10.
2. On the one laptop, in parallel:
   - the GPU runs Q1 (about 15 GPU-h; wall time depends on how many runs fit in VRAM at once, measured by Q1's cost run);
   - the CPU runs Q2's zero-GPU tables, Q3's write-up, Q6a-0 and Q4's head screen. Leave CPU cores for the GPU runs'
     data loading (Agent L sets the split after the cost run).
3. Q1 closes: the A-3 table is final, and the paper draft starts.
4. If Q4's head gate passes, the owner decides on its CNN stage (15 GPU-h). If it fails, the label-channel direction
   closes with a report.
5. After Q1: Q5's pilot (if decision 6 is accepted). If it passes, the owner decides on the screen.
6. Q6 in its gated order (decision 9): Q6a-0 on CPU first; Q6a and Q6b on the GPU only if the previous step passes.
7. Optional: Q3-T, if decision 3 allows.
8. R2 after the last package.

## 5. Calendar (indicative, one laptop)

| Week | Laptop GPU | Laptop CPU |
|---|---|---|
| 2026-11-30 | Setup and reproduce-first; Q1 cost run, then Q1's 128 runs | Q6a-0; Q4 protocol and head screen; Q2 tables |
| 2026-12-07 | Q1 finishing; Q6a if Q6a-0 passed | Q1 analysis and report; Q4 report; Q3 write-up |
| 2026-12-14 | Q5 pilot; Q6b if Q6a confirmed | Paper figures; design memos (decision 2) |
| 2026-12-21 | Q5 screen or Q3-T, only if opened | R2 |

All GPU packages share one GPU, so they run one after another (several runs at a time where VRAM allows). The order
follows Section 10 decision 2: Q1 first, then the attack/defense steps as their gates allow.

## 6. Agent organisation

Since Section 10 decision 1, Agent L holds both roles below on one machine and owns all of the listed folders.


- **Agent P** owns: `results/cia_v4/every_round/`, `results/cia_v4/sampling/` (Q3-T only),
  `results/cia_v4/personalization/`, `results/cia_v4/cohort/` (except `head/`), and the runner changes needed for them
  (Q6a needs per-class probe-loss logging).
- **Agent F** owns: `results/cia_v4/paper/`, `results/cia_v4/label_channel/`, `results/cia_v4/cohort/head/` (Q6a-0), `reports/cia_v4_*.md` for its packages,
  and `research/cia_roadmap_v4/` updates (STATE lines only; ROADMAP changes go through the owner).
- Shared code (`experiments/cia/`, `metricdp_pytorch/`) changes only through a package branch, with tests, and only
  by the agent whose package needs it. If both need it, Agent P changes it and Agent F rebases.
- Each agent works in its own sparse worktree (`.agents/skills/worktrees/SKILL.md`). Derived-table folders are named
  `tables/`, not `data/` (the repo-wide `.gitignore` rule).

## 7. Agent prompts

**Since Section 10 decision 1, a single agent (Agent L, the owner's Ubuntu Legion laptop) replaces Agents P and F.**
Paste the shared opening, then the Agent L prompt. The Agent P and Agent F prompts below stay as the record of the
original two-agent plan.

**Shared opening (paste first in every session)**

```
You are an autonomous research agent on this repository. Follow AGENTS.md. Then read, in order:
HANDOFF.md; research/cia_roadmap_v4/README.md; research/cia_roadmap_v4/ROADMAP.md (Sections 0-4 and 6, and your
packages in Section 3); research/cia_roadmap_v3/RESULTS_HANDOFF.md; research/cia_roadmap_v4/ANALYSIS.md;
research/cia_roadmap_v4/DIRECTIONS.md.
The owner decisions in ROADMAP.md Section 1 (as approved in Section 10) and the measurement standard in Section 2
(v3's plus the v4 additions) are binding. Work through your packages in order, obey gates, caps, file ownership and
escalation rules, and never merge into master. Open your own sparse worktree for each branch
(.agents/skills/worktrees/SKILL.md).
Before your first code change, write your package's STATE.md and reply with five bullets: hypothesis; design (worlds,
replicates, and a statement that no private randomness is shared between worlds); attackers (11- and 51-checkpoint,
blind and schedule-aware where relevant) and metrics (AUC, TPR at 1% and 5% FPR, d' ratio); the gate rule copied
verbatim, including what happens to untestable targets; files you will touch.
```

**Agent L (owner's Ubuntu Legion laptop, Section 10 decisions 1-2)**

```
You are Agent L, the only v4 agent, on the owner's Ubuntu Legion laptop (one NVIDIA GPU). ROADMAP.md Section 10
decisions 1-2 give you all of Agent P's and Agent F's packages and set the research emphasis. Work in this order:
0. Setup. Fast-forward master to origin/docs/cia-roadmap-v4 (decision 1 authorizes this one merge; push master), then
   `uv sync`. Confirm torch sees CUDA and record GPU model, VRAM and driver in results/cia_v4/MACHINE.md. Fetch the
   EuroSAT data the runner needs. Run `uv run pytest`, then reproduce research/cia_roadmap_v4/diagnostics/
   (diagnostics.py, build_tables.py, tests; README.md there lists the commands and the run folders they need). Stop and
   report if any reproduce-first number differs.
1. Q1 (feature/cia-v4-every-round). Protocol and STATE first. One cost run in M2's regime with every-round logging,
   then re-estimate Q1's GPU-h on this GPU; if the projection exceeds 1.25x the 21 GPU-h cap, write ESCALATION.md and
   stop Q1. Otherwise launch the 128 runs in the background, as many concurrent workers as VRAM allows with headroom
   (v3 runs used 3-4 GB each); laptop on AC power; log peak VRAM and GPU temperature.
2. While Q1 runs, on CPU: Q6a-0 (feature/cia-v4-cohort), then Q4 (feature/cia-v4-label-channel) with both control
   arms. Each stops at its gate and reports.
3. Q1 analysis and report.
4. Q6a only if Q6a-0 passed (it needs a default-off runner option for per-class probe-loss logging; no committed
   manifest may change). Q6b only if Q6a confirms the threat.
5. Q5's pilot (4 replicates) after Q1 closes. The Q5 screen and Q4's CNN stage need new owner decisions.
6. Q2 tables and Q3's write-up when the GPU is idle or a package is waiting on the owner.
Research mandate (decision 2): the owner wants new attack and defense mechanisms. Beyond Q4-Q6 you may write design
memos in research/cia_roadmap_v4/proposals/<name>.md for further threats or signal-side defenses (DIRECTIONS.md Section
0: noise-only rules are excluded), each with zero-GPU evidence from committed runs where possible, a literature check
and a fixed gate, in the format of PROPOSAL.md. No new training package starts without a protocol and an owner decision
in Section 10.
Before any new analysis reports a number, reproduce a published number to 3 decimals. Keep STATUS.md's Currently running
table current. Push each package branch; after setup, never merge into master. At every gate outcome, stop that package
and report to the owner in five bullets.
```

**Agent P (compute server; historical, superseded by Section 10 decision 1)**

```
You are Agent P. Packages: Q1 (feature/cia-v4-every-round). Then, only if ROADMAP.md Section 10 records the owner
opening them: Q5's pilot and screen (feature/cia-v4-personalization), Q6a and Q6b (feature/cia-v4-cohort; only
after Agent F's Q6a-0 passes), and Q3-T (feature/cia-v4-sampling).
Before any new analysis reports a number, reproduce a published number to 3 decimals (Q1: P3's metric privacy 1x AUC
0.706 at 11 checkpoints and research/cia_roadmap_v4/diagnostics/analysis.json's +0.025 at 51). Log every round in every
run. Machine: compute server; GPU sharing as in v3 decision 4.
```

**Agent F (owner PC; historical, superseded by Section 10 decision 1)**

```
You are Agent F. Packages: Q2 (feature/cia-v4-paper), Q3's write-up (feature/cia-v4-sampling, documents only), and,
only if ROADMAP.md Section 10 records decision 5 as accepted, Q4 (feature/cia-v4-label-channel, CPU only; its CNN stage
needs a further owner decision), and, if decision 9 is accepted, Q6a-0 (feature/cia-v4-cohort, CPU only). Start Q4 from research/cia_roadmap_v3/label_channel/DESIGN.md and add the two control
arms of ROADMAP.md Section 3. Do not edit files Agent P owns. Machine: owner PC.
```

## 8. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Q1 finds metric privacy and global DP differ at every round | A-3 needs a qualifier | The paper reports both views; equivalence at 11 checkpoints stands |
| Reviewers read the T-A/T-B split as rescuing a failed result | Credibility | The split is stated before any new run; T-B results stay in the paper unchanged; Z1 is labelled exploratory |
| Q4's presence channel stays open | PN cannot pass | The presence-only attacker detects it cheaply on CPU; decision 2b can be revisited |
| Q4's gain is data minimization | A false positive | The data-minimization arm is in the gate |
| Q5's personalized vanilla does not leak | No defense to test | The pilot gate stops the screen at about 3 GPU-h |
| Q5's baselines without saved models | Cost | Baselines are rerun with final-body checkpoints saved (included in the 40 GPU-h cap) |
| One laptop GPU for every package | GPU packages run one after another; delays stack | Q1 first (smallest, closes the audit); several runs at a time where VRAM allows; caps re-estimated on this GPU after the cost run |
| Laptop thermals and power | Throttling inflates GPU-h and wall time; a sleep or power loss kills runs | AC power, sleep disabled during runs, GPU temperature logged; the runner's complete.json markers let interrupted runs be resumed |
| CPU contention | CPU screens slow the GPU runs' data loading | Agent L reserves cores for data loading and sets the split after the cost run |
| Disk space | Every-round logging enlarges run folders (P3: about 0.8 MB per run) | Check free space before launching; commit only the files the analysis needs |

## 9. What the owner is asked now

1. Approve or change Section 1, in particular **decision 1 (paper form)** and **decision 2 (the T-A/T-B split)**.
2. Decide whether Q4 opens now (decision 5), whether Q5's pilot follows Q1 (decision 6), and whether Q6 opens
   (decision 9; `PROPOSAL.md`).
3. Push `master` from your own terminal after reviewing the v4 commit (the sandbox has no push credentials).

## 10. Owner decisions after approval

Decisions taken during v4 are recorded here, dated and numbered from 1.

| # | Decision |
|---|---|
| 1 | **2026-11-28: Section 1 approved, with decision 4 changed** (owner, in a chat with Claude Science). Decisions 1-3 and 5-9 are binding as written. Decision 4 becomes: **one agent, Agent L, on the owner's Ubuntu Legion laptop, takes Agent P's and Agent F's packages (Q1-Q6, R2)**. From now on the laptop is the project's only machine: neither the compute server nor the earlier owner PC is used. Caps stay in GPU-h, measured on the laptop's GPU; Agent L re-estimates them after its first cost run and escalates above 1.25x. The owner authorizes Agent L to fast-forward master to `docs/cia-roadmap-v4` once, at setup. Agent L's prompt is in Section 7 |
| 2 | **2026-11-28: research emphasis** (owner). Continue the search for a new attack or defense mechanism. Q6 (threat, then defense) and Q4 run as early as their gates allow; Q1 runs alongside on the GPU. Agent L may write further design memos in `proposals/` (format of `PROPOSAL.md`; signal-side only, per `DIRECTIONS.md` Section 0). No new training package starts without a protocol and an owner decision here |
| 3 | **2026-11-30: GPU-hour caps do not stop the work** (owner, to Agent L in chat: "dont care about gpu hours, just complete the jobs"). Q1 runs to completion whatever its projection (no ESCALATION.md on cost), including its declared conditional extension if triggered. GPU-h is still measured and reported. The laptop runs at the GPU's 50 W limit (`nvidia-powerd` off, owner's choice for temperature) |
| 4 | **2026-12-01: Q1 closed** (owner, to Agent L in chat: "go" on Agent L's recommendation). G-Q1: 0.740 equivalent at every round (+0.008 [-0.010, +0.027]); 0.660 "different" (+0.015 [+0.0003, +0.0303]). A-3 text: "With every round observed, metric privacy matches global DP at 0.740 (+0.008 [-0.010, +0.027]); at 0.660 it is at most about 0.03 AUC leakier (+0.015 [+0.000, +0.030]), a difference at the edge of the design's resolution; under the 11-checkpoint attacker there is no detectable difference at either target." No further replicates (no post-hoc extension). Report `reports/cia_v4_q1_every_round.md`; Q1's every-round row goes into Q2. Not merged by Agent L (Section 7) |
| 5 | **2026-12-01: Q5 pilot opens now with 8 replicates** (owner, same message; decision 6's pilot after Q1 closed). The 8-replicate deviation (`results/cia_v4/personalization/STATE.md`: at 4 replicates the calibrated attacker is undefined) is approved; the gate is unchanged. The screen still needs a new decision after the pilot |
| 6 | **2026-12-01: Q6a-0 "bounded" accepted** (owner, same message). Q6a (CNN) and Q6b stay closed; the bound enters the Q3 write-up |
| 7 | **2026-12-01: Q4 closed, "not testable"** (owner, same message). The label-channel direction closes with a report (`reports/cia_v4_q4_label_channel.md`); the CNN stage does not open. Q3-T is not opened |
| 8 | **2026-12-01: GPU queue after the Q5 pilot** (owner, to Agent L in chat, choosing "Screen if pass, else idle"). If the pilot passes its gate, the Q5 screen opens without a further decision: Agent L writes the screen protocol and code, commits the protocol before any run, then queues the runs in tmux. If the pilot fails, the GPU stays idle (Q3-T stays closed). Writing work (Q2 report and figures, design memos, R2) goes ahead either way |
| 9 | **2026-12-02: Q5 closed** (owner, to Agent L in chat: "close it"). Pilot gate "no leakage to defend" (body-probe attacker 0.470 [0.396, 0.544] < 0.65); the screen does not open and the optional probe-attacker control on non-personalized vanilla is not run. Report `reports/cia_v4_q5_personalization.md`. Every v4 package has now reached its gate; remaining work is writing (Q2 report and figures, design memos, R2) |
| 10 | **2026-12-02: Q5 reopened for one control; the paper tables report starts** (owner, to Agent L in chat: "yes, reopen Q5 for the control and start the report"). The control: the pilot's body-probe attacker on non-personalized vanilla, same 8 replicates and seeds (8 runs, about 2 GPU-h), to separate "personalization removes the footprint" from "the probe attacker is weak". Its reading is fixed in `results/cia_v4/personalization/PROTOCOL.md` Section 6 before any code or run. The screen still needs a new decision. Q2's report `reports/cia_v4_paper_tables.md` is written now |
| 11 | **2026-12-02: Q5 stronger body attacker opened** (owner, to Agent L in chat: "go" on `results/cia_v4/personalization/PROTOCOL.md` Section 7). Update-alignment attacker on the released body; 32 runs (personalized and vanilla, replicates 0-15); reading as fixed in Section 7.4. A pass ("personalization reduces the body's footprint") still needs a new decision before any screen |
| 12 | **2026-12-03: Q5 closed** (owner, to Agent L in chat: "ok close q5, and start other jobs"). Section 7's reading "body attacker still too weak" (body alignment on vanilla 0.521 < 0.65; full-model alignment 0.703 on the same runs); whether body-only release is a defense stays unmeasured. No GPU package remains open. Writing continues: Q2 figures, R2 handoff, and a design memo on metric privacy's noise-level channel in cross-silo FL (attack option 1) |
| 13 | **2026-12-03: Q2 and Q3 closed; Q7-0 opened** (owner, to Agent L in chat: "go continue with both of them"). Q2 (`reports/cia_v4_paper_tables.md` with its two figures) and Q3 (`results/cia_v4/sampling/WRITEUP.md`) are closed, so R2 (`research/cia_roadmap_v4/RESULTS_HANDOFF.md` on `docs/cia-v4-handoff`) is finalized. Q7-0, the 8-client pilot of `research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md` (on `docs/cia-v4-proposals`), opens on branch `feature/cia-v4-noise-channel` with the memo's gate; its protocol is committed before any run. Q7 (matched accuracy) needs a further decision after the pilot |
| 14 | **2026-12-03: Q7 opened** (owner, to Agent L in chat: "open it lets have a look at it", on Agent L's recommendation not to). The matched-accuracy test of `NOISE_CHANNEL.md` Section 4 at 8 active clients, on `feature/cia-v4-noise-channel`, after Q7-0's "pilot passes" (`reports/cia_v4_q7_0_noise_channel.md`). Protocol, levels and target rule fixed before any new run; the pilot's 1x and vanilla runs are reused (same design) |
| 15 | **2026-12-04: Q7 closed; the noise-channel direction closes** (owner, to Agent L in chat: "close it"). Q7's reading "no detectable difference" at 8 active clients (combined attacker +0.012 [-0.029, +0.053] at 0.614, +0.000 [-0.039, +0.039] at 0.660; loss-only equivalent within +-0.03 at both targets). Report `reports/cia_v4_q7_0_noise_channel.md` on `feature/cia-v4-noise-channel`; the results enter R2. No GPU package remains open |
| 16 | **2026-12-04: roadmap v4 complete; merged into `master`** (owner, to Agent L in chat: "we can treat it as done, merge into the main and write a summary document for v4 roadmap for future planning"). All nine v4 branches merged with `--no-ff` (suite 1,026 passed, 2 skipped), then deleted locally and on `origin` with their worktrees; `SUMMARY.md` written for future planning |
