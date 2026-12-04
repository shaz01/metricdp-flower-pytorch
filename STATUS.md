# Project Status

**Branch:** `master`
**Last updated:** 2026-12-04 12:20, v4 Agent L (CUDA laptop): Q7 closed by the owner (decision 15); noise-channel direction closed; R2 updated with Q7-0 and Q7 (114 of 114 numbers checked). No package open; nothing running. 2026-12-04 12:10: **Q7 gate: no detectable difference** (combined +0.012 [-0.029, +0.053] at 0.614, +0.000 [-0.039, +0.039] at 0.660; loss-only equivalent within 0.03); waiting for the owner; nothing running. 2026-12-03 23:05: **Q7 opened (decision 14) and running** in tmux `q7b`: phase 1 (metric privacy and global DP at 2x, 64 runs), then the pre-declared interim futility check, then phase 2 (96 runs) only if it continues. 2026-12-03 23:00: **Q7-0 gate: pilot passes** (metric privacy blind noise top decile 0.669 [0.461, 0.877] >= 0.65; global DP loss 0.780 < 0.95), but thin: interval contains chance and the noise adds +0.002 to the loss attacker; Q7 needs an owner decision; nothing running. 2026-12-03 11:20: decision 13: Q2 and Q3 closed, R2 final (`docs/cia-v4-handoff`); **Q7-0 noise-channel pilot running** in tmux `q7` (96 runs, metric privacy / global DP / vanilla at 8 active clients; branch `feature/cia-v4-noise-channel`), analysis queued. 2026-12-03 11:03: Q5 closed by the owner (decision 12). Writing done: Q2 figures (`feature/cia-v4-paper`, report Section 8); R2 results handoff draft (`docs/cia-v4-handoff`, `research/cia_roadmap_v4/RESULTS_HANDOFF.md`, number check 92 of 92); design memo on metric privacy's noise-level channel in small federations (`docs/cia-v4-proposals`, `research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md`; proposed Q7-0 pilot needs an owner decision). Nothing running. 2026-12-03 10:42: Q5 Section 7 done: **body attacker still too weak** (body alignment on vanilla 0.521 vs full-model alignment 0.703 on the same runs); Q5 closes by its own rule, waiting for the owner; nothing running. 2026-12-02 21:14: Q5 Section 7 (update-alignment body attacker, decision 11) running in tmux `q5b`, 32 runs, analysis queued. 2026-12-02 20:52: Q5 control reading **probe attacker too weak** (control probe 0.505 vs full-model attacker 0.663 on the same runs): the pilot says nothing about personalization; nothing running; Q2 report written (`feature/cia-v4-paper`). 2026-12-02 17:00: Q5 reopened for the probe control (decision 10), 8 runs in tmux `q5c` with the analysis queued; Q2 report in progress. 2026-12-02 16:49: Q5 closed by the owner (decision 9; report on `feature/cia-v4-personalization`); every v4 package has reached its gate; next: Q2 report and figures, then R2. 2026-12-02 16:48: Q5 pilot gate **no leakage to defend** (body-probe attacker 0.470 [0.396, 0.544] < 0.65); the screen stops and the GPU is idle (decision 8); nothing running. 2026-12-01 22:30, v4 Agent L (CUDA laptop): owner decisions 4-7 (ROADMAP Section 10): Q1 closed (report `reports/cia_v4_q1_every_round.md`), Q6a-0 bounded accepted (report on `feature/cia-v4-cohort`), Q4 closed (report on `feature/cia-v4-label-channel`), Q5 pilot opened with 8 replicates and running in tmux `q5`; Q2 has Q1's every-round A-3 rows. 2026-12-01 21:46, v4 Agent L (CUDA laptop): Q1 complete (160 runs, about 34 GPU-h at 50 W) and G-Q1 computed: 0.740 equivalent at every round (+0.008 [-0.010, +0.027]), 0.660 different (+0.015 [+0.000, +0.030], both edges within 0.001 of the thresholds). 2026-11-30 18:55, v4 Agent L (CUDA laptop): Q1's accuracy-only trigger fired after `q1-gdp-r4x` completed (0.660 outside 13 of 16 leave-one-pair-out ranges); declared extension `q1-gdp-r8x` queued, 160 runs total, 37 done, about 27-28 h left at 50 W. 2026-11-30 11:45, v4 Agent L (CUDA laptop): Q1 running in tmux `q1` (5/128, about 28 h left at the 50 W GPU limit; owner waived the GPU-hour caps, ROADMAP decision 3); Q6a-0 bounded, Q4 not testable (PN fails condition 1), both waiting for the owner; Q2 tables built (44 comparisons reproduced), Q3 write-up drafted, Q5 pilot code ready (runs after Q1). 2026-11-30 02:30, v4 Agent L (CUDA laptop): setup done (master fast-forwarded to the v4 roadmap; suite green; diagnostics reproduce); Q6a-0 gate computed: **bounded** (median realized CDA d' 0.495 < 0.8; Q6a does not open); Q1 cost run done, projection 31.7 GPU-h single-worker (above 26.25), throughput with 2 workers at the raised power limit still to measure; session paused by the owner, nothing running. 2026-11-28, roadmap v4 approved by the owner (`research/cia_roadmap_v4/ROADMAP.md` Section 10 decisions 1-2): one agent, Agent L, on the owner's Ubuntu Legion laptop. 2026-11-28 17:00, R1 part 1 merged (`research/cia_roadmap_v3/RESULTS_HANDOFF.md`, the cumulative v2 and v3 findings for future direction planning). Nothing runs on the compute server; work moves to another machine. Open: the owner's decision 1 (paper form), the P6 screen, R1 part 2. 2026-11-09 13:30, v3 P0-P3 closed by the owner and merged into `master` (`reports/cia_v3_p1_paper_setting.md`, `cia_v3_p2_cifar10.md`, `cia_v3_p3_robustness.md`); ROADMAP decisions 4-9; P4 off (P2 did not pass); R1 waits for the owner's decision 1. 2026-11-09 13:20, v3 Agent P: P2 and P3 complete with FINDINGS. P2: A-3 replicates on CIFAR-10, D-4 does not. P3: the every-round sampling-aware attacker (in scope, decision 8) finds the composite leakier than metric privacy on EuroSAT (+0.097 at 0.740); IN-count follow-up inconclusive, no correction (decision 9). 2026-11-06 21:45, v3 Agent P: P2 G-P2b computed (A-3 replicates at the one testable target; D-4 does not replicate under either attacker; provisional until G-P3(b)); owner reconsiders decision 1; P3 running. 2026-11-04 19:35, v3 Agent P: P2 stage b first half done (no replacement), second half running. 2026-11-02 10:45, v3 Agent P: P1 complete, FINDINGS written (G-P1: the published protection claim fails in its own setting; Table 13 a single draw), awaiting the owner; P2 passed G-P2a (vanilla CIFAR-10 AUC 0.998), pilot done, levels chosen, stage b approved in full (ROADMAP decision 6) and queued. 2026-10-31 12:55, v3 Agent P: G-P0 passed; owner raised P2's and P3's caps (ROADMAP decision 5); P1 (`feature/cia-v3-paper-setting`) and P2 stage a (`feature/cia-v3-cifar10`) running on shared GPUs. 2026-10-30, v3 P6 memo stage (design memo, ROADMAP decisions 2-3) closed by the owner and merged into `master`; screens not open. 2026-10-30, v3 P5 (client inference in the formal regime) closed by the owner and merged into `master` (`reports/cia_v3_p5_formal_cia.md`). 2026-10-30, roadmap v3 approved by the owner (Section 1 defaults) and merged into `master` (`research/cia_roadmap_v3/`); v2 results handoff corrected (`research/cia_roadmap_v3/HANDOFF_AUDIT.md`). 2026-10-30, C1 closed and merged (decision 17; `reports/cia_v2_composite.md`); roadmap v2 complete, results handoff `research/cia_roadmap_v2/RESULTS_HANDOFF.md`. 2026-10-29, B5 and B1 merged (`feature/cia-v2-mechanisms`); C1 opened (decision 14). 2026-10-26, AZ (Alzheimer replication) merged. 2026-10-23, B4 confirmatory run merged; B5 closed (report on `feature/cia-v2-mechanisms`); C1 waits (decision 12). 2026-10-20, owner decisions 7-11 (ROADMAP.md Section 10). CIA v2 Agent A packages M0, M1, M2, A1 and A2 merged into `master` (closed by the owner; reports `reports/cia_v2_m0_measurement.md`, `cia_v2_m1_shared_noise.md`, `cia_v2_m2_frontier.md`, `cia_v2_a1_matched_accuracy.md`, `cia_v2_a2_side_channel.md`). 2026-10-17, CIA v2 B4 (formal regime) and the client-level accountant merged into `master` (Agent C, closed by the owner; report `reports/cia_v2_formal_regime.md`); Agent A's M0 (G-M0 passed) came along as a dependency of B4's audit. CIA roadmap v2 approved (`research/cia_roadmap_v2/`). 2026-10-16: CIA programme closed: WP3, WP6, the consensus-KL follow-up and the programme synthesis
(`research/cia_review_2026-10/SYNTHESIS.md`) merged into `master`; the owner is choosing new directions from the
synthesis. 2026-10-15: WP0-WP2 merged, D1 stopped. 2026-10-10: CIA literature review and agent roadmap added
(`HANDOFF.md`, `research/cia_review_2026-10/`)
(see `git log` for anything more recent)

This file is a short, git-tracked pickup point for any Claude Code session — this machine or
another — starting work on this repo. It reflects the branch it's committed on; check out the
branch you're working on before trusting it. Treat it as a pointer, not the source of truth: for
full narrative detail see `reports/`, for raw run data see `results/`, for chronological detail
use `git log`. Update it whenever a branch merges into `master` or `master`-level state otherwise
changes — keep it short, don't turn it into a changelog. Exception: the Active work
section (including the Currently running table) updates more often, at "worth a commit"
granularity — see `AGENTS.md`'s "Working across machines" section.

## Active work

**CIA roadmap v4: approved by the owner 2026-11-28** (`research/cia_roadmap_v4/ROADMAP.md` Section 10 decisions 1-2).
Agent L (owner's Ubuntu Legion laptop) runs Q1 on the GPU and Q6a-0 and Q4 on CPU first; prompt in ROADMAP.md Section 7.
- **Agent L, 2026-11-30 (CUDA laptop, GPU at 50 W; long runs in tmux):** branches pushed, nothing merged.
  - Setup: `results/cia_v4/MACHINE.md` (on `feature/cia-v4-every-round`); Ray needs `TPU_VISIBLE_CHIPS=`.
  - **Q1 (`feature/cia-v4-every-round`): closed by the owner 2026-12-01 (decision 4),** report `reports/cia_v4_q1_every_round.md`. 160 runs (with the triggered
    `q1-gdp-r8x`), done 2026-12-01 20:52, about 34 GPU-h at 50 W. G-Q1 (51 checkpoints, MP minus GDP): 0.740
    **equivalent at every round** +0.008 [-0.010, +0.027]; 0.660 **different** +0.015 [+0.0003, +0.0303] (two-way
    bootstrap and the 11-checkpoint view contain 0). `results/cia_v4/every_round/FINDINGS.md`.
  - **Q6a-0 (`feature/cia-v4-cohort`): bounded, accepted by the owner (decision 6)** (median CDA d' 0.495 < 0.8 at
    `ss-mu4`; decoded-schedule attacker 0.594 vs blind 0.592). Q6a and Q6b stay closed. Report
    `reports/cia_v4_q6a0_cohort_decoding.md`.
  - **Q4 (`feature/cia-v4-label-channel`): not testable, closed by the owner (decision 7)**; PN fails condition 1 at both
    targets (-0.032 [-0.079, +0.015] at 0.843; +0.007 at 0.714); presence channel open at 0.843. The label-channel
    direction closes; report `reports/cia_v4_q4_label_channel.md`.
  - **Q2 (`feature/cia-v4-paper`):** `build_tables.py` reproduces all 41 testable committed matched comparisons (42 rows,
    including Q1's 4 every-round A-3 rows; Q1 merged into this branch), A-7 and A-2 to 3 decimals, with `d'` ratios,
    matched TPR at 1%/5% FPR and A-7's clipped intervals. Report `reports/cia_v4_paper_tables.md` (decision 10) and
    figures (`figures.py`: A-3 at 11 and 51 checkpoints, D-4 by threat model; 2026-12-03) wait for the owner to close Q2.
  - **R2 (`docs/cia-v4-handoff`), draft 2026-12-03:** `research/cia_roadmap_v4/RESULTS_HANDOFF.md`, cumulative v2-v4;
    `handoff/check_numbers.py` checks 92 of 92 headline numbers against the package branches. Final (decision 13 closed Q2 and Q3).
  - **Q7-0 (`feature/cia-v4-noise-channel`), opened 2026-12-03 (decision 13): gate "pilot passes"** (report
    `reports/cia_v4_q7_0_noise_channel.md`); Q7 needs an owner decision. Design: metric privacy's noise level at
    8 active clients; 96 runs (deviation 1: all 32 replicates, stated before any run); gate on the blind noise attacker's
    top-decile AUC (at least 0.65) and global DP's loss attacker (below 0.95).
  - **Memo (`docs/cia-v4-proposals`), 2026-12-03:** `research/cia_roadmap_v4/proposals/NOISE_CHANNEL.md`. From committed
    runs: metric privacy's noise level alone identifies the largest clients at AUC 0.72-0.76 at 6-8 clients (chance at
    32). Proposed Q7-0 (8-client pilot, about 3-6 GPU-h) needs an owner decision.
  - **Q3 (`feature/cia-v4-sampling`):** `WRITEUP.md` (D-4 under T-A and T-B, Gaussian model, Q6a-0 bound). Q3-T not
    opened (decision 7).
  - **Q5 (`feature/cia-v4-personalization`): pilot gate "no leakage to defend"** (2026-12-02): the 51-checkpoint
    body-probe attacker on personalized vanilla gives 0.470 [0.396, 0.544] < 0.65; M2's vanilla on the same 8
    replicates gives 0.647 (exploratory), so the design still sees a leaking release. The screen stops; GPU idle
    (decision 8). `results/cia_v4/personalization/FINDINGS.md`. Closed by the owner (decision 9), report
    `reports/cia_v4_q5_personalization.md`; **reopened for one control** (decision 10: the probe attacker on
    non-personalized vanilla, 8 runs, PROTOCOL.md Section 6), done 18:43: reading **probe attacker too weak** (control probe
    0.505 [0.320, 0.689] against 0.663 for the full-model attacker on the same runs). **Section 7 opened** (decision 11):
    update-alignment body attacker, 32 runs, done 2026-12-03 04:51: **body attacker still too weak** (V 0.521
    [0.489, 0.554] < 0.65; full-model alignment 0.703 and full-model loss 0.702 on the same runs). Q5 closes by
    Section 7.4; waiting for the owner.
- **Inputs:** `research/cia_roadmap_v3/RESULTS_HANDOFF.md` (v2+v3 results; 38 of 38 headline numbers match their
  committed sources, `research/cia_roadmap_v4/tables/handoff_v3_number_check.csv`).
- **Zero-GPU diagnostics** (`research/cia_roadmap_v4/ANALYSIS.md`, `diagnostics/diagnostics.py`, reproduce-first):
  - Z1: attackers that see every round but not the sampling schedule cannot recover the composite's leakage (composite
    minus metric privacy -0.113 to -0.117 at 0.740, against +0.097 with the schedule).
  - Z2: watching every round adds +0.025 / +0.041 AUC against metric privacy; global DP was never scored at every
    round.
  - Z3: correlated noise needs more noise under full participation; the CIFAR-10 non-replication is not only a ceiling
    effect.
- **Proposed v4:** Q1 every-round global DP leg (about 15 GPU-h, cap 21); Q2 paper tables and figures; Q3 subsampling
  under two threat models; Q4 label-channel head screen (CPU); Q5 personalization pilot and screen (cap 40). Owner
  decisions 1-9 accepted (paper form: audit paper with a defense-boundaries section; T-A/T-B split).
- **Proposed new threat and defense (Q6, `research/cia_roadmap_v4/PROPOSAL.md`):** a cohort-decoding attack (a participant
  reads each round's cohort label mix from per-class probe losses to recover the sampling schedule) and
  histogram-balanced secret cohorts. CPU step first; GPU steps gated, cap 20 GPU-h (decision 9).

**CIA roadmap v3 (closed):** approved by the owner 2026-10-30 (`research/cia_roadmap_v3/ROADMAP.md` Section 1 defaults; decision 1 in Section 10). Agent P (P0-P4, R1) on the compute server, Agent F (P5, P6 memo) on the owner PC; prompts in ROADMAP.md Section 7.
- **Results:**
  - v2 handoff audited and corrected: 8 corrections (C1-C8).
  - Literature and novelty check of Q1-Q9.
  - Zero-GPU re-analysis: the composite's win over metric privacy survives a sampling-aware attacker (-0.071 and
    -0.082 AUC); early-stopped global DP leaks more than subsampling wherever both reach the same accuracy.
  - Paper options: the hybrid paper is recommended.
- **Proposed v3:** packages P0-P6 and R1, about 120 GPU-h expected for the paper packages (148 cap).
- **Running:** nothing yet (agents not started).
- **Agent F (owner PC), 2026-10-30:**
  - **P5: closed by the owner and merged into `master` 2026-10-30** (branch deleted; report
    `reports/cia_v3_p5_formal_cia.md`, data `results/cia_v3/formal_cia/`). 832 head runs, 0.32 CPU-h.
    - G-P5: global DP at `mu = 2` is not protective at 48 clients (AUC 0.639 [0.598, 0.680]); it is at 480
      pseudo-clients (0.480 [0.438, 0.523]).
    - At matched accuracy, metric privacy is equivalent to global DP at 48 clients. Subsampling shows no detectable
      difference, and leaks more under the sampling-aware attacker (+0.090).
  - **P6 memo stage: closed by the owner and merged into `master` 2026-10-30** (branch deleted). The memo is
    `research/cia_roadmap_v3/label_channel/DESIGN.md`; LDPM and RR-Label were read in full. ROADMAP.md decisions 2-3
    set the design:
    - no fill-in, a fixed per-class subset;
    - a head screen (CPU) first, the CNN only if it passes;
    - RR-Label plus logit adjustment (reported) as baselines.

    The screens wait for the paper packages to close and get a new branch.
- **Agent P (compute server), 2026-10-30; P0-P3 closed and merged 2026-11-09:**
  - **P0 (`feature/cia-v3-infra`; `results/cia_v3/infra/STATE.md`): G-P0 passes (2026-10-31).** New runner options (defaults change no committed manifest): `--checkpoint-every`, `--in-count 8|24`,
    `--dataset cifar10` (label-Dirichlet 0.3, 48 slots, candidates fixed from the committed seed-42 partition
    summary), and the 3-client Alzheimer paper-protocol runner (`results/cia_v3/infra/paper_runner.py`, separate seeds
    per world).
    - G-P0 so far: suite green (944 passed; skips need MPS), `reanalyze.py` reproduces C1's gate numbers, the CIFAR-10
      partition is deterministic, the IN-count design passes its checks; the four cost runs are recorded (1.3 GPU-h, on GPU 1 shared with another
      user's job under ROADMAP v3 decision 4; peak VRAM 3.6 GB).
    - **Escalation (`results/cia_v3/infra/ESCALATION.md`):** CIFAR-10 runs take 0.36-0.54 run-hours, so P2 projects to
      about 116 GPU-h (cap 85) and P3, with every-round scoring, to about 32 GPU-h (cap 20). Both are above 1.25x;
      options are listed. P1 projects to about 5 GPU-h (cap 40).
    - Owner decision 5 (2026-10-31): caps raised to P2 120 and P3 35 GPU-h.
  - **P1 (`feature/cia-v3-paper-setting`; `results/cia_v3/paper_setting/FINDINGS.md`): closed and merged.**
    The paper's 3-client Alzheimer setting, 20 IN/OUT pairs per configuration with separate seeds per world (220 runs,
    about 15 GPU-h). **G-P1: "the published protection claim fails in its own setting"**: the calibrated attacker scores
    1.000 for global DP and metric privacy at the paper's `z = 0.01`, and 0.973 / 0.985 at `z = 0.024`, where global DP
    matches the paper's accuracy (0.672 against 0.637). At `z = 0.024` the paper's own per-pair statistic for global DP
    ranges 0.366-0.646 (median 0.497), so **"Table 13 is a single draw from a wide distribution"** also holds.
  - **P2 (`feature/cia-v3-cifar10`; `results/cia_v3/cifar10/FINDINGS.md`): closed and merged.** G-P2a passed
    (vanilla AUC 0.998). G-P2b: **A-3 replicates** (metric privacy minus global DP at 0.547: -0.002 [-0.008, 0.005];
    0.319 not testable); **D-4 does not** (composite minus metric privacy -0.017 and -0.055 under the standard attacker,
    -0.007 and -0.040 sampling-aware; G-C1 needs at least 0.05). 247.7 run-hours. ROADMAP Section 4: the owner
    reconsiders decision 1.
  - **P3 (`feature/cia-v3-robustness`; `results/cia_v3/robustness/FINDINGS.md`): closed and merged.**
    G-P3(a) fails: under the every-round sampling-aware attacker the composite leaks more than metric privacy on EuroSAT
    (+0.097 [0.042, 0.151] at 0.740). G-P3(b) failed (+0.040, 24 against 40 active); at a fixed active count the IN-count
    effect is +0.014 [-0.016, 0.044] at `R = 64`, so no correction (decisions 7-9). 75.6 run-hours.
  - **R1 part 1 merged 2026-11-28:** `research/cia_roadmap_v3/RESULTS_HANDOFF.md`, the cumulative v2 and v3 results
    handoff (audit holds in three settings; the composite does not survive; measurement findings; open questions for
    direction planning). The owner takes it to external research planning.
  - **Next (owner decisions):** decision 1 (paper form; the roadmap asks for it to be reconsidered, and the evidence
    supports audit-only); then R1 part 2, the paper's figure set. P4 is off (it needs P2 to pass). The P6 screen
    (label-channel defense, Agent F) can open now that the paper packages are closed, by a new owner decision.
  - **Handover, 2026-11-28:** work moves from the compute server to another machine. Nothing is running there and no
    GPU claim is held. Local-only files stay on the compute server: P2's and P3's `*.evaluation.json` summaries and the
    `*.predictions.npz` files (not in git by project practice); every analysis in the repo runs from the committed
    run files.

**CIA roadmap v2: approved by the owner 2026-10-17 (ROADMAP.md Section 1 defaults accepted). Agents A and C have
finished; Agent B (B1-B3, B5, C1) has not started. M2's escalation resolved by the owner 2026-10-20 (ROADMAP.md Section 10): audit form is the paper's main line; Alzheimer replication of M2 and A1; B5 then B1 at 2x and 4x with an all-candidate gate at R = 32; B2 deprioritized; B4 confirmatory run.** `research/cia_roadmap_v2/`
(`REVIEW.md`, `ROADMAP.md`, audit script, tables, figure; built from committed results only). Main finding of the
review: the IN and OUT trajectories of a seed draw identical DP noise (realized-noise-energy correlation 0.93-1.00 at
48 clients, about 0 across seeds). The programme's paired leakage scores under DP therefore largely cancel the noise,
which probably explains "leakage barely responds to noise". The roadmap rebuilds the measurement first (M0-M2, with
independent randomness between worlds and randomized inclusion), then the audit of metric privacy (A1-A2), then
mechanisms (B1-B5, C1).
- **Agent A, M0, M1, M2, A1 and A2: closed by the owner and merged into `master` 2026-10-20** (branches deleted; see
  "What's established" below). M2's escalation was resolved by the owner on 2026-10-20 (`research/cia_roadmap_v2/ROADMAP.md` Section 10).

- **Agent C, B4 formal regime + accountant: closed and merged into `master` 2026-10-17** (branch deleted; see
  "What's established" below). Agent B's wait on Agent C (owner decision) is over; its wait on Agent A is not.

- **WP0 shared infrastructure (Agent A, `feature/cia-infra`, 2026-10-11): G0 passed; merged into `master` 2026-10-15
  (with WP1).** Default-off fixed noise
  std for the plan suite (`--fixed-noise-stdv`), server-side leave-one-out residual norms (`--log-loo-residuals`), and
  per-round shadow increments and gradient norms (frontier runner `--diagnostics`); 577 tests pass. State and usage:
  `results/cia_frontier/cia_infra/STATE.md`. Found and fixed (owner approved): asynchronous host-to-MPS batch copies
  corrupted training (NaN weights) and evaluation on the owner PC; with blocking copies MPS training is bit-reproducible
  in a single process, which corrects the 2026-08-04 note in `resolve_device` (`results/cia_frontier/cia_infra/ESCALATION.md`).
  Committed results that record a device all ran on CUDA. Also fixed: the EuroSAT frontier runner was unusable on
  `master` since 2026-10-02 (its data module rejected the forwarded `dirichlet_alpha`); `run_one_combo` now accepts
  checkpoint round 0.
- **WP1 D2 Stage A side-channel audit (Agent A, `feature/cia-audit`, 2026-10-11 to 2026-10-13): G1(a) passed, G1(b)
  failed; merged into `master` 2026-10-15.** Protocol `results/cia_frontier/side_channel_audit/PROTOCOL.md`
  (EuroSAT and Alzheimer, Dirichlet alpha 0.3, 3/5/8 clients, every client a target, global DP and metric privacy with
  fixed noise std, equal weights, 50 rounds; 228 trajectories at seeds 42-44 plus the declared seed-45 extension for
  G1(b), 76 trajectories), run on the compute server, 98.2 h measured (owner budget 101 h). G1(a): metric privacy's
  noise level reveals the largest client's participation, AUC 0.838 [0.779, 0.902], attributed to the noise level by
  the pre-run rule (oracle 0.839; the global-DP update-norm control is 0.763 [0.706, 0.824], strong at 3 clients and
  fading at 8). G1(b): the increment attacker does not beat the loss statistic at 5% FPR, -0.106 [-0.149, -0.005] at
  seeds 42-45 (+0.074 [-0.060, +0.116], inconclusive, at seeds 42-44), so WP4 uses the loss statistic as primary.
  Write-up `results/cia_frontier/side_channel_audit/FINDINGS.md`; state `STATE.md`.
- **WP2 D1 Stage A signature-suppression screen (Agent B role, `feature/signature-suppression`, 2026-10-14 to
  2026-10-15): G2 inconclusive; owner decision: Stage A does not support D1, D1 stops; merged into `master`
  2026-10-15.** EuroSAT alpha 0.3, 48 clients, 50 rounds, no DP, equal weights, ten configurations, five
  targets; 132 trajectories, 34.5 h (cap 30 t-h, extra seeds by owner decision). No variant cuts the clean-view score by
  0.05 within 1 pp accuracy: consensus KL beta 0.3 cuts it by 0.148 [0.048, 0.224] at -1.95 pp (seed 42 only); fixed
  local steps keeps accuracy but its reduction is -0.001 [-0.079, +0.076] over seeds 42-45. WP4 does not start; WP6
  (this role) waits for WP3. Write-up `results/cia_frontier/signature_suppression/FINDINGS.md`.
- **WP3 D3 theory and D4 item 1 (Agent C role, `feature/private-dispersion`, 2026-10-15): G3 passed; merged into
  `master` 2026-10-16.** D3 (`research/cia_review_2026-10/theory/f_cmip.md`): for the loss
  attacker, not knowing the other clients makes the bound 0.546x (EuroSAT 8 clients) and 0.619x (48 clients) the GDP
  bound at the frontier noise, but both bounds are vacuous there and the gain disappears at useful noise levels. D4.1:
  `metricdp_pytorch/private_metric_strategy.py`, metric privacy with a privately tracked median client distance,
  `sqrt(T (q_max^2/z^2 + 1/sigma_b^2))`-GDP, median release 10% of the budget, no noise-level side channel; at a matched
  formal guarantee it cannot use less noise than global DP. Write-up `research/cia_review_2026-10/theory/FINDINGS.md`.
  WP6 can start.
- **WP6 D4 item 2 residual clipping (`feature/residual-clipping`, 2026-10-15 to 2026-10-16): G6 passed as written,
  not through the proposed mechanism; merged into `master` 2026-10-16.** At the same formal
  guarantee the private-`rho` variants cut the top-decile clean-view score by 0.044 [0.012, 0.080] (median) and 0.092
  [0.032, 0.152] (90% quantile) at no accuracy cost, but `rho` settled above C (6.69 / 8.09 vs 5) because the centre
  carries the previous round's noise, so the server added 1.41x / 1.70x more noise; centring alone changed little
  (0.020 [-0.016, 0.056]). 24 trajectories, 7.08 h. Write-up `results/cia_frontier/residual_clipping/FINDINGS.md`.
- **Consensus-KL follow-up (owner request 2026-10-16, `feature/consensus-kl`; not a roadmap package): steps 1 and 3
  done; closed by owner decision 2026-10-16 (step 2, smaller beta, not run); merged into `master`
  2026-10-16.** Step 1 (consensus KL 0.3 at seeds 43-45, 18 trajectories, 5.6 h): the seed-42
  reduction does not replicate; over seeds 42-45 the clean-view score changes by -0.033 [-0.112, +0.048] vs vanilla
  (more leakage) at -2.6 pp accuracy. Step 3 (global DP with and without consensus KL at 1/2/4x frontier noise, seed 42,
  36 trajectories, 10.9 h): the pre-declared matched-leakage rule returns "supports", but gdp's score does not fall with
  noise over this range, so the match is not meaningful; at matched noise consensus KL costs accuracy at every level and
  never lowers leakage significantly. Write-up `results/cia_frontier/consensus_kl/FINDINGS.md`.

**Client-specific noise research direction: CLOSED (2026-10-09, owner decision).** Question: can noise that each client
builds for itself improve CIA protection over the paper's server-side metric calibration at useful accuracy? Merged into
`master`; branches `feature/client-specific-noise` and `feature/stacked-head` deleted. Record and map: `research/README.md`;
Flower implementation, protocols and findings of every later phase: `experiments/stacked_head/` (`README.md`, `protocols/`);
data: `results/client_specific_noise/`, `results/stacked_head/`. Outcome:
- Per-client noise shapes and non-Gaussian densities gave no benefit (analysis; radial Laplace vs Gaussian at matched attack strength).
- One construction (clipped, public-subspace-projected, class-balanced client head gradient + calibrated Gaussian share, public-validation
  step gate) beats public-only models when public training data are scarce: reliable at 32 public images (four dataset-by-class-split
  tasks, 30 public sets per KMNIST task, confirmed on fresh sets and fresh test images), small at 128, gone at 512; attack AUC calibrated and
  verified on the real Flower path; a model-only practical attacker stays far below the calibrated bound.
- It is NOT better than the paper's server-side mechanisms (the repository's global-DP and metric-privacy strategies, tuned on a separate
  dataset, noise matched to equal calibrated risk) in the same pipeline: pre-stated verdict mixed, baselines clearly better at risk 0.80;
  metric calibration behaves like global DP once leakage is matched.
- Transferable piece: the public-validation step-size gate (post-processing) nearly doubles the paper mechanism's utility at risk 0.80.
Caveats: 4-class tasks, small CNN head step, one-shot (the paper's mechanism is a multi-round full-model protocol), Gaussian noise, offline
tuning unaccounted. "Next/proposed" wording inside the research documents is historical; no work on this direction is planned. The detailed
report required by `AGENTS.md` for a finished experiment has NOT been written (the owner decides when).

**`feature/auc-targeted-noise-sweep` is complete (2026-09-01) and merged into `master`.** See
`results/contest_at_scale/auc_frontier/reports/auc_targeted_noise_sweep.md` for the full writeup and "What's established" below for the
summary — not repeated here to avoid drifting out of sync.

---

Nothing else currently running. `results/contest_at_scale/reports/accuracy_vs_roc_auc.html` (refreshed 2026-08-15) was sent to
the project supervisor for review; his feedback asked for a step back from the numbers-heavy
format toward two plain-language, plot-supported claims: (1) more clients → lower CIA attack AUC,
especially vanilla, and (2) DP noise lowers attack AUC at a heavy accuracy cost. **New follow-up
report, 2026-08-16: `results/contest_at_scale/reports/cia_takeaways.html`** (generator: `results/contest_at_scale/reports/build_cia_takeaways.py`,
independent of `build_accuracy_vs_roc_auc.py` — recomputes everything from source rather than
reusing the old script's embedded numbers) builds one plot per claim, one plot per dataset where
data exists, and checked both claims against the actual numbers rather than assuming them true:
- **Claim 1 (client count) holds only partially, and only on CIFAR-10** — the only dataset ever
  run at more than one client count. Round-matched attack AUC does drop net (95%→55% from 8→100
  clients) but isn't monotonic (bumps back to 100% at 48), and Global-DP/Metric-privacy show the
  *same* shape as vanilla, not a weaker one — so the "especially vanilla" framing isn't supported.
  Flagged as an open question in the report, not silently smoothed over.
- **Claim 2 (noise vs. accuracy) holds directionally on every dataset checked** (CIFAR-10 full
  sweep, EuroSAT, CIFAR-100, Alzheimer, Fashion-MNIST — 6 checks, 6/6 show DP attack AUC ≤
  vanilla's) but "heavy cost" is dataset-dependent, not universal: real on CIFAR-100 (~8pp) and
  CIFAR-10 under high noise (~20pp for global-dp), negligible on EuroSAT/Fashion-MNIST (<2pp).
- Old `results/contest_at_scale/reports/accuracy_vs_roc_auc.html` was left as-is (not overwritten) per explicit instruction
  to generate a new file instead — both now exist; `cia_takeaways.html` is the one to send back to
  the supervisor.
- Housekeeping: 4 remote branches confirmed fully merged into `origin/master` (0 unique commits
  each) and deleted, both locally-absent and on `origin` — `feature/cia-client-scaling`,
  `feature/cifar10-scaling` (already reflected below), `improve-logging`, `new_experiments`. `git
  branch -a` now shows only `master`.

Separately, both `feature/eurosat-scaling` (the EuroSAT accuracy sweep and its CIA attack) and
`feature/cifar100-scaling` (the CIFAR-100 accuracy sweep and its CIA attack) are complete, merged
into `master`, and deleted (locally and on `origin`) — see "What's established" below and
`results/contest_at_scale/eurosat/reports/eurosat_accuracy_sweep.md`/`results/contest_at_scale/eurosat/reports/eurosat_cia.md`/
`results/contest_at_scale/reports/cifar-100_and_eurosat_results.tex` for the full writeups.

**CIFAR-100 CIA multi-seed retry was dropped.** The seed-42 single-seed CIA run (6/6 combos, 0
failures) was complete and reportable. A follow-on rerun to add seeds 43/44 — for a properly
3-seed-pooled analysis matching the Alzheimer/CIFAR-10/Fashion-MNIST/EuroSAT CIA protocols —
launched 2026-08-10 20:08 but never finished: the large 100-client/4.6M-parameter model combos hit
persistent, severe GPU VRAM contention on this shared machine. Four separate retry attempts (each
recovering 1-3 of the failing combos, with diminishing returns, despite reducing
`--max-parallel-clients` 16→6→10 and fixing a real `dp_diagnostics.py` crash-on-client-error bug
along the way) never reached a complete 3-seed run. Decision: drop seeds 43/44 entirely and keep
only the complete seed-42 data. `results/contest_at_scale/cifar100/results/attack/cia_in.json`/`cia_out.json`/
`cia_analysis.json` and the 12 per-trajectory result JSONs now hold seed-42-only data for all 6
combos; the 22 seed-43/44 per-trajectory JSONs were deleted.
`results/contest_at_scale/reports/cifar-100_and_eurosat_results.tex`'s CIFAR-100 CIA table reflects this (a single
seed-42-only table, all 6 combos scored, replacing the earlier 3-seed-pooled table that had two
"in progress" `global-dp` rows).

**Model history** (this repo went through several CIFAR-100 architectures before settling):
v1-v3 was a plain 3-block CNN (v2 briefly added a 4th conv block, reverted after its natural
per-round update magnitude exceeded `clipping_norm=5.0` and froze every clipping privacy mode).
v4 replaced it with a DenseNet+SELU architecture (553,220 params, concatenative skip connections,
GroupNorm(8), SELU with LeCun-normal init and AlphaDropout), built and verified for robustness to
that clipping-related freeze — and a second, independent freeze mode was found and fixed in that
generation too (`vanilla`, no DP at all, froze at n=128/homogeneous from many highly-correlated
client updates reinforcing rather than averaging out). **Per project-owner direction, v4 was itself
replaced** with the current model (v5): an adaptation of the project supervisor's own `CNNCIFAR100`
reference architecture (3 blocks of 2x[Conv3x3-GroupNorm-ReLU], channels 128/256/512,
global-average-pooled classifier, 4,631,268 params, 0 buffers — see
`results/contest_at_scale/cifar100/sweep_cifar100_scaling.py`'s docstring for the full model-history
record and `experiments/reproduce/cifar100_cnn.py`'s docstring for the adaptation details). This
consolidation also removed the separate `feature/cifar100-scaling-supervisor` branch/worktree that
had briefly held this model in isolation (merged into this branch, then deleted) and cleared every
prior CIFAR-100 result (v1-v4 sweep data, the supervisor model's own earlier narrower grid) —
none were kept, since all described a model, grid, or directory layout no longer in use.

GroupNorm has no running-stats buffers — unlike BatchNorm — so this still needs no
`metricdp_pytorch/metricdp_strategy.py` changes, same as v1's "no normalization at all" workaround.
Training supports weight decay (`WEIGHT_DECAY = 5e-4`) and an opt-in cosine LR schedule; the
schedule was tried and dropped — a decaying LR eventually drops client updates below
`clipping_norm`, so clipping stops binding late in each run and the DP noise-to-signal ratio drifts
back up against `noise_multiplier`, fighting the whole point of tuning it — so the sweep uses a
fixed LR instead. `noise_multiplier=0.0182`, calibrated specifically for this model at n=100 (the
only client count this sweep runs — see the `NOISE_MULTIPLIER` comment in
`results/contest_at_scale/cifar100/sweep_cifar100_scaling.py` for the full derivation), confirmed via a
verification run: noise-to-signal ratio 1.001 at n=100.

Full sweep and CIA results (tables, protocol, discussion) are in "What's established" below and
`results/contest_at_scale/reports/cifar-100_and_eurosat_results.tex` — not repeated here to avoid drifting out of sync with
those. Raw data: sweep JSONs at `results/contest_at_scale/cifar100/results/accuracy/*.json`; CIA raw/analysis JSONs at
`results/contest_at_scale/cifar100/results/attack/`. Both experiments' `.evaluation.json`/`.predictions.npz`
artifacts stay local-only, gitignored (see `.gitignore` comment) — they blow past GitHub's 100MB
push limit.

Separately, on `master`: nothing currently running. `feature/scale-controlled-redo` (Phase 1 items
1 and 2 of `docs/RESEARCH_ROADMAP.md`) merged into `master` 2026-08-06 and was deleted — see
"What's established" below for what it left behind. The natural next steps there, not yet started:
`fedyogi` at `n=48` (the redo's matrix only covers `n=4/8` for `fedyogi`), and Phase 1's remaining
item (NaN/failure-mode logging in `runner.py`, motivated directly by the zero-norm-update crashes
found during the redo). After that, Phase 2 (mechanism redesign) is the next major phase.

### Currently running

Owner decisions 7-17 (2026-10-20 to 2026-10-30, all by the agent that ran Agent A's packages): AZ, B4's confirmatory run, B5, B1 and C1 are closed and merged (see "What's established"). **C1 closed and merged** (decision 17, report `reports/cia_v2_composite.md`): the composite (client subsampling at q = 0.25 with logit adjustment) passes G-C1 against metric privacy at both targets and holds against both adaptive attackers; the gain comes from subsampling. **Roadmap v2 is complete;** the owner runs the literature and novelty check separately from `research/cia_roadmap_v2/RESULTS_HANDOFF.md` and has not yet chosen between an audit paper and a new-defense paper. Nothing is running. B2 and B3 stay deprioritized or on hold. GPU 0 is left to other users. Roadmap v2 used about 190 GPU-h (about 178 before C1, C1 about 11.5 of its 15 GPU-h cap).

Update this table whenever a machine picks up new work: add a row, edit the Status column
in place (e.g. `running` -> `done`), and leave a finished row for one update cycle before removing
it, so machine-to-results provenance isn't lost; see `AGENTS.md`'s "Working across machines"
section.

| Command | What | Status |
| --- | --- | --- |
| tmux `q7b`: `~/cia-laptop/q7-worker.sh w1`, `w2` with `units-q7-phase1.txt`; `q7b-after.sh` (interim check, then phase 2 workers and the Q7 gate) (CUDA laptop, GPU 50 W; branch `feature/cia-v4-noise-channel`) | Q7: phase 1 `q7-mp-r2x`, `q7-gdp-r2x` (64 runs); interim futility check (PROTOCOL.md 6.5); phase 2 `q7-mp-r4x`, `q7-gdp-r4x`, `q7-gdp-r8x` (96) if it continues | done 2026-12-04 10:00 (160/160, 0 failures; interim not testable, continued); gate: no detectable difference |
| tmux `q7`: `~/cia-laptop/q7-worker.sh w1`, `w2` with `units-q7.txt`; `q7-after.sh` (CUDA laptop, GPU 50 W; branch `feature/cia-v4-noise-channel`) | Q7-0: 96 runs (`q7-mp-r1x`, `q7-gdp-r1x`, `q7-vanilla`; 8 active clients, replicates 0-31), every round; `analyze.py` queued | done 2026-12-03 17:46 (96/96, 0 failures); gate: pilot passes |
| tmux `q5b`: `~/cia-laptop/q5b-worker.sh w1`, `w2`; `q5b-after.sh` (CUDA laptop, GPU 50 W; branch `feature/cia-v4-personalization`) | Q5 Section 7: 32 runs (`q5b-vanilla`, `q5b-pfl-vanilla`, replicates 0-15), update-alignment scoring; `analyze.py alignment` queued | done 2026-12-03 04:51 (0 failures); reading: body attacker still too weak |
| tmux `q5c`: `~/cia-laptop/q5-worker.sh w1`, `w2` with `UNITS=q5-vanilla-probe`; `q5c-after.sh` (CUDA laptop, GPU 50 W; branch `feature/cia-v4-personalization`) | Q5 control: 8 runs, non-personalized vanilla scored by the body probe and the full model; `analyze.py control` queued | done 2026-12-02 18:43 (0 failures); reading: probe attacker too weak |
| tmux `q5`: `~/cia-laptop/q5-worker.sh w1`, `w2` (CUDA laptop, GPU 50 W; branch `feature/cia-v4-personalization`) | Q5 pilot: 8 runs, FedRep vanilla, body-only release | done 2026-12-02 00:07 (0 failures); gate: no leakage to defend |
| tmux `q1`: `~/cia-laptop/q1-worker.sh w1`, `w2` (CUDA laptop, GPU 50 W; branch `feature/cia-v4-every-round`) | Q1: 128 runs (global DP 1x/2x/4x, metric privacy 4x, every round) plus the triggered `q1-gdp-r8x` (32) | done 2026-12-01 20:52 (160/160, 0 failures); G-Q1 computed |
| tmux `q4` (CUDA laptop, CPU; branch `feature/cia-v4-label-channel`) | Q4: 992 frozen-head runs | done 2026-11-30 11:12 |
| `uv run python -m results.cia_v2.randomized_inclusion.runner ... --replicate-subset 0` (CUDA laptop; branch `feature/cia-v4-every-round`) | Q1 cost run, `q1-gdp-r1x` replicate 0 | done 2026-11-30 02:10 (14.9 min) |
| `cda_head run --execute --workers 6` (CUDA laptop, CPU; branch `feature/cia-v4-cohort`) | Q6a-0: 160 frozen-head runs | done 2026-11-30 02:08; gate bounded |
| `p3-worker.sh`, `p3b-worker.sh`, `p3c-worker.sh` under `v3-direct.sh` (compute server; branch `feature/cia-v3-robustness`) | P3: 192 runs, the fixed-active follow-up (32) and its `R = 64` extension (64) | done 2026-11-08 21:16; closed and merged 2026-11-09 |
| 4 x `v3-direct.sh` -> `p2-stage-b.sh` (compute server, tmux `p2-b1`..`p2-b4`, two per GPU; branch `feature/cia-v3-cifar10`) | P2 stage b: first half 152 runs (replicates 0-15; vanilla 8-15), second half 160 runs (16-31); per-run locks and per-run RAM/GPU checks | first half done 2026-11-04 01:56 (no replacement needed); second half done 2026-11-06 06:28; G-P2b computed, provisional until G-P3(b); merged 2026-11-09 |
| `p2-pilot.sh` (compute server, tmux `p2-pilot`, `p2-pilot-w2`; branch `feature/cia-v3-cifar10`) | P2 accuracy pilot, 26 runs | done 2026-11-02 08:51 (GPU 1, shared) |
| `p2-stage-a.sh` (compute server, tmux `p2`; branch `feature/cia-v3-cifar10`) | P2 stage a: CIFAR-10 vanilla, replicates 0-7 | done 2026-11-01 03:01 (GPU 1, shared); G-P2a passed |
| `p1-run.sh`, `p1-extension.sh` (compute server, tmux `p1`, `p1-ext`; branch `feature/cia-v3-paper-setting`) | P1: pilots (20 runs), main runs (120), extension at `z = 0.024` (80) | done 2026-11-02 03:32 (GPUs 0 and 1, shared; about 15 GPU-h); merged 2026-11-09 |
| `p0-cost-wait.sh` -> `p0-cost-run.sh` (compute server, tmux `p0-wait` / `p0-cost`; branch `feature/cia-v3-infra`) | P0 cost runs: CIFAR-10 vanilla and composite, one paper-protocol pair, one 51-checkpoint EuroSAT composite (one worker, 4 parallel clients) | done 2026-10-31 00:41 (1.3 GPU-h on GPU 1, shared with another user's job, ROADMAP v3 decision 4; peak VRAM 3.6 GB); G-P0 passes |
| `formal_cia run` (owner PC, CPU; branch `feature/cia-v3-formal-cia`, merged) | P5: 832 head runs | done 2026-10-30 (0.32 CPU-h); closed and merged |
| 2 x `c1-chain.sh` (compute server, GPU 1 shared by owner approval, 4 parallel clients; branch `feature/cia-v2-composite`) | C1 main runs: composite at 4 levels, 128 runs, surrogates and the defense-aware score | done 2026-10-30 06:24 (about 11.5 GPU-h incl. pilot); G-C1 passes; merged |
| 3 x `b1-chain.sh` (compute server, GPU 1; branch `feature/cia-v2-mechanisms`, merged) | B1 main runs, 256 runs | done 2026-10-27 20:42 (about 9.9 GPU-h); G-B1 passes for q = 0.25 |
| 3 x `az-a1-chain.sh` (compute server, GPU 1; branch `feature/cia-v2-alzheimer`) | A1 on Alzheimer, 192 runs | done 2026-10-25 12:50 (about 40 GPU-h); no robust difference |
| 2 x `b5-worker.sh` (compute server, GPU 1 shared by owner approval; branch `feature/cia-v2-mechanisms`) | B5 stage B: logit adjustment at 4x, 32 runs | done 2026-10-21 20:29 (about 3.7 GPU-h); fails G-B5 |
| 2 x `az1-cal-worker.sh` (compute server, GPU 1 shared by owner approval; branch `feature/cia-v2-alzheimer`) | AZ calibration, alpha 1.0, 100 rounds, 18 runs (accuracy only) | done 2026-10-21 21:23 |
| 3 x `az1-cal-worker.sh` (compute server, GPU 1 idle and unclaimed at launch; branch `feature/cia-v2-alzheimer`) | AZ calibration batch 2, 20 runs (accuracy only) | done 2026-10-22 02:53 (one private-median run collapsed) |
| 3 then 2 x `az-m2-chain.sh` (compute server, GPU 1, shared by owner approval; branch `feature/cia-v2-alzheimer`) | M2 on Alzheimer, 128 runs | done 2026-10-23 20:55 (first launch's runs with failed clients quarantined); G-M2 useful regime at 0.0025 |
| `frozen_head.runner confirm_public --execute --workers 8` (compute server, CPU only; branch `feature/cia-v2-formal-confirm`) | B4 confirmatory run, 480 head-only runs (layout 44, 20 and 50 public images) | done 2026-10-20 10:25 (0.68 CPU-h); confirmed |
| `az-wait.sh` then `az-cal-worker.sh` (compute server, GPU 1 idle and unclaimed at launch; branch `feature/cia-v2-alzheimer`) | AZ Alzheimer accuracy calibration batch 1, 18 runs (design seed 3, accuracy only) | stopped 2026-10-20 11:35 after 8 runs (vanilla 0.55 accuracy; escalated) |
| `b5-wait.sh` then 2 x `b5-worker.sh` (compute server, first idle unclaimed GPU; branch `feature/cia-v2-mechanisms`) | B5 stage A at 2x: cap 326, cap 182, logit adjustment, 96 runs | done 2026-10-20 19:44 (about 8.8 GPU-h); logit adjustment passes G-B5 |
| `randomized_inclusion.runner --config cost-gdp-r1x ... --replicate-subset 0` (compute server, GPU 1, shared by owner approval) | CIA v2 M0 cost run, 1 randomized-inclusion run | done 2026-10-17 18:51 (0.20 GPU-h) |
| `cia_v2.measurement.m1.runner --execute` (compute server, GPU 1, two workers) | CIA v2 M1, 12 trajectories | done 2026-10-17 20:51 (about 2.2 GPU-h; G-M1 confirmed) |
| `cia_v2.side_channel.runner --stage pilot --multiple 1 ...` (compute server, GPU 1, shared by owner approval; branch `feature/cia-v2-side-channel`) | CIA v2 A2 pilot at 1x, 32 trajectories | done 2026-10-18 08:44; cost stop rule triggered, owner chose 4 workers per GPU (`results/cia_v2/side_channel/ESCALATION.md`) |
| `a2-wait.sh` then 4 x `a2-worker.sh` (compute server, first idle unclaimed GPU; branch `feature/cia-v2-side-channel`) | CIA v2 A2 pilot at 4x, 32 trajectories | done 2026-10-18 19:29; Alzheimer 3 and 5 qualify at 4x, cost 0.12 GPU-h per trajectory, projection 34-36 GPU-h (under the stop threshold) |
| 4 x `a2-worker.sh` (compute server, GPU 1, idle and unclaimed at launch; branch `feature/cia-v2-side-channel`) | CIA v2 A2 16x pilot (Alzheimer 8, EuroSAT 3; 16 trajectories), then main runs at 4x (Alzheimer 3 and 5; 64 trajectories) | done 2026-10-19 04:42 (about 7.5 GPU-h); collapsed rounds escalated |
| `randomized_inclusion.runner --config {vanilla,gdp-r1x,gdp-r4x,gdp-r16x} --design-seed 2` replicates 0-15 (compute server, GPU 1, two workers, shared by owner approval; branch `feature/cia-v2-frontier`) | CIA v2 M2 stage 1, 64 runs | done 2026-10-18 03:52 (fill-in rule adds 2x and 8x) |
| `m2-chain.sh` (compute server, GPU 0, two workers; branch `feature/cia-v2-frontier`) | CIA v2 M2 stage 2 plus 2x and 8x, 128 runs | done 2026-10-19 00:51 (192 runs, about 19 GPU-h); G-M2 no useful regime |
| `a1-cal-worker.sh` (compute server, both GPUs, idle and unclaimed at launch; branch `feature/cia-v2-frontier`) | CIA v2 A1 accuracy calibration, 20 runs (design seed 3, accuracy only) | done 2026-10-19 21:32 (about 2.3 GPU-h); levels fixed in `a1/PROTOCOL.md` |
| `a1-chain.sh` (compute server, GPUs 0 and 1, two workers each, idle and unclaimed at launch; branch `feature/cia-v2-frontier`) | CIA v2 A1 main runs, 7 configurations x 32 = 224 runs | done 2026-10-20 08:26 (about 21.7 GPU-h); G-A1 recorded |

## What's established on `master`

- **CIA v3 P0-P3 (2026-11-09)** (`reports/cia_v3_p1_paper_setting.md`, `cia_v3_p2_cifar10.md`, `cia_v3_p3_robustness.md`;
  data `results/cia_v3/{infra,paper_setting,cifar10,robustness}/`; ROADMAP v3 decisions 4-9).
  - **P0:** runner options `--checkpoint-every`, `--in-count`, `--always-in-count` (default-off; committed manifests
    rebuild unchanged), the CIFAR-10 profile and the 3-client paper-protocol runner.
  - **P1:** in the paper's own 3-client setting the target client is identifiable under global DP and metric privacy
    (calibrated AUC 1.000 at the paper's `z = 0.01`; 0.973 and 0.985 at its accuracy); the paper's AUCs below 0.5 are
    single draws of a high-variance statistic.
  - **P2:** on CIFAR-10, A-3 replicates (metric privacy equivalent to global DP at matched accuracy) and D-4 does not
    (the composite's reduction reaches 0.05 once, and the sampling-aware attacker removes most of it).
  - **P3:** an attacker who knows the target's sampling schedule and sees every round finds the composite leakier than
    metric privacy on EuroSAT (+0.097 at 0.740); absolute AUC depends on the active count and on `R`, comparisons
    within one design do not (no IN-count correction, decision 9).

- **CIA v2 C1: the composite beats metric privacy at matched accuracy (2026-10-30)** (`reports/cia_v2_composite.md`; data `results/cia_v2/composite/`). Client subsampling at q = 0.25 with logit adjustment (tau 1) has an all-candidate AUC 0.095 [-0.137, -0.053] below the paper's metric privacy at 0.740 accuracy and 0.108 [-0.163, -0.053] below at 0.660 (two-way bootstrap also below 0); also about 0.08-0.10 below private median and global DP; a defense-aware and a label-only attacker recover no leakage. At matched accuracy it is indistinguishable from subsampling alone: logit adjustment adds 3-10 pp accuracy at the same noise, not privacy. Formal guarantee vacuous or not computable. Roadmap v2 complete; results handoff `research/cia_roadmap_v2/RESULTS_HANDOFF.md`.
- **CIA v2 B5 and B1: two defenses against the label channel (2026-10-29)** (`reports/cia_v2_b5_large_clients.md`, `reports/cia_v2_b1_subsampling.md`; data `results/cia_v2/mechanisms/`). EuroSAT's client-inference leakage is mostly label-distribution inference (a label-matched public surrogate attacker is within 0.009-0.025 AUC of the true one). Logit adjustment in local training lowers the AUC by 0.100 [-0.152, -0.049] at 2x with +1.1 pp accuracy (fails at 4x); client subsampling at q = 0.25 lowers it by 0.10 at 0.740 and 0.06 at 0.660 accuracy against global DP at matched accuracy (q = 0.5 fails). Neither strengthens the formal guarantee. Code: `metricdp_pytorch/subsampled_dp_strategy.py`, `--contribution-cap`, `--logit-adjustment-tau`, `--privacy subsampled-global-dp`.

- **CIA v2 AZ, Alzheimer replication of M2 and A1 (2026-10-26)** (`reports/cia_v2_alzheimer_replication.md`; data `results/cia_v2/alzheimer/`): at alpha 1.0 and 100 rounds (alpha 0.3 did not train), leakage is near chance for every configuration (AUC 0.49-0.56, vanilla 0.564). G-M2 finds a useful regime at r = 0.0025 for that reason; G-A1 finds no robust difference (one nominal "better" for metric privacy fails the two-way bootstrap). Also merged: `--require-all-clients` (a run stops at the first failed or missing client), the run check, dataset profiles in the randomized-inclusion runner, the private-median collapse guard.

- **CIA v2 B4 confirmatory run (2026-10-23)** (`reports/cia_v2_formal_confirm.md`; data `results/cia_v2/formal_regime/confirm/`): on a fresh layout, public subsets and seeds, all 13 scarce-public settings that beat the strongest legitimate baseline in B4's sweep do so again (20 public images: 14-26 pp at `mu_total <= 2`; 50: 10-14 pp). B4's scarce-public positive is confirmed for this setup.

- **CIA v2 Agent A: measurement rebuilt, global DP's real frontier, and the audit of metric privacy (2026-10-20)**
  (reports `reports/cia_v2_m0_measurement.md`, `cia_v2_m1_shared_noise.md`, `cia_v2_m2_frontier.md`,
  `cia_v2_a1_matched_accuracy.md`, `cia_v2_a2_side_channel.md`; data `results/cia_v2/{measurement,frontier,side_channel}/`).
  - **M0 (G-M0 pass):** separate layout, init, client and noise seeds; randomized inclusion with 32 candidates and
    `R = 32`; a calibrated LiRA-style loss attacker; the 97.5% pair-jackknife gate interval.
  - **M1 (G-M1 confirmed):** with independent seeds per world, v1's 4x paired score falls from 0.792 to 0.516; v1's flat
    noise response was a shared-noise artifact.
  - **M2 (G-M2: no useful regime, escalated):** global DP keeps the attacker at AUC 0.70-0.72 wherever accuracy is
    0.70 or above (vanilla 0.723, 2x 0.702 at accuracy 0.740); 0.593 only at 16x, accuracy 0.199.
  - **A1 (G-A1):** at matched accuracy neither the paper's metric privacy nor private-median metric privacy leaks
    detectably less than global DP; the paper's mechanism is equivalent at 0.740 (difference -0.000 [-0.019, 0.018]).
  - **A2 (G-A2: channel size recorded):** metric privacy's noise level is visible to a blind observer in small Alzheimer
    federations (AUC 1.000 and 0.875), but at the same noise it also leaks fully through the loss; the strong claim
    fails (one cell, through an attacker artifact).

- **CIA v2 B4: formal client-level regime with frozen features and a small head, plus the accountant (2026-10-17)**
  (`reports/cia_v2_formal_regime.md`; data `results/cia_v2/formal_regime/`). G-B4 fails (owner accepted): a linear head
  on frozen ResNet-18 ImageNet features of EuroSAT gains at most 3.49 [2.37, 4.64] pp over the 1,350-image public-only
  head at `mu_total <= 8` (extended grid 3.81). At 480 (pseudo-)clients, `mu = 1` still gains 2.1-2.4 pp. Recorded as
  exploration: with 20-100 public images, `mu <= 2` gains 5-26 pp, robust to a stronger baseline (fails at 500). The
  randomized-inclusion audit never exceeds the GDP bound (`mu = 1`: AUC 0.52-0.61 vs 0.760; no noise 0.84-0.98). The
  accountant `metricdp_pytorch/accounting.py` (Poisson client sampling, PLD/RDP via `dp-accounting==0.6.0`, now a
  project dependency) reproduces TF Privacy and Abadi et al. epsilons; notes in
  `research/cia_roadmap_v2/theory/accounting.md`.

- **CIA programme WP1 and WP2 (2026-10-15)** (`results/cia_frontier/side_channel_audit/FINDINGS.md`,
  `results/cia_frontier/signature_suppression/FINDINGS.md`): with a fixed noise std in 3-8 client federations, metric
  privacy's noise level reveals the largest client's participation (AUC 0.838 [0.779, 0.902]); a per-round increment
  attacker does not beat the loss statistic at 5% FPR. Signature-suppressing local training (FedProx, fixed local
  steps, consensus KL) does not cut CIA leakage by 0.05 within 1 pp accuracy on EuroSAT without DP (G2 inconclusive,
  D1 stopped by owner decision). No `reports/` write-up yet (owner's call).

- **AUC-targeted noise sweep** (`results/contest_at_scale/auc_frontier/reports/auc_targeted_noise_sweep.md`, `results/contest_at_scale/auc_frontier/reports/auc_frontier.html`):
  4 datasets (EuroSAT n=48, Alzheimer n=48, Fashion-MNIST n=48, CIFAR-10 n=100) x 2 partition modes
  x 2 privacy modes = 16 curves, each an autonomous search for the noise multiplier that pushes CIA
  round-matched attack AUC to ~0.5 (10 landed, 4 collapsed-before-target, 2 anchor-not-found — see
  the report for the full per-curve table). Noise-to-neutralize-attack cost is dataset/partition/
  mechanism-dependent, not a single number: EuroSAT reaches the target cheaply in all 4
  combinations; CIFAR-10 reaches it in all 4 but the accuracy cost swings from negligible
  (non-iid/global-dp) to severe (homogeneous/global-dp, pushed to near-random accuracy); Alzheimer
  and Fashion-MNIST/homogeneous show the sweep's clearest negative result — several combinations
  break the model before the attack is ever actually neutralized, and Fashion-MNIST/homogeneous
  (both privacy modes) never found a usable low-noise anchor at all in the range searched.
  Metric-privacy's cost advantage over global-DP shows up clearly on CIFAR-10/homogeneous but
  reverses on CIFAR-10/non-iid — no blanket "metric-privacy is cheaper" claim survives this data.
- The metric-privacy mechanism reproduces the source paper at 4 clients — the effect is barely
  visible at the paper's `noise_multiplier=0.01` (`reports/paper_reproduction.md`).
- A genuine, previously unpublished effect exists at 8 clients: metric-privacy beats global-DP by
  +6.9pp (homogeneous) / +12.2pp (non-IID) at `noise_multiplier=0.05`
  (`reports/client_count_scaling.md`).
- `MetricPrivacyServerSideFixedClipping.aggregate_train` (`metricdp_pytorch/metricdp_strategy.py`)
  no longer aborts a whole run on a non-finite/non-positive client-model distance or a
  `ZeroDivisionError` from Flower's own clipping code on zero-norm updates — both fall back
  gracefully (last-valid distance, or skip-and-keep-previous-round respectively) so a run's full
  round-by-round history survives instead of being discarded on one bad round. Richer per-round
  diagnostics also landed: full pairwise client-model distance distribution, per-pair client IDs,
  min/median/mean/count, not just the single max used for calibration.
  `LoggedGlobalDPServerSideFixedClipping` (`metricdp_pytorch/globaldp_strategy.py`) has the same
  zero-norm-update guard as of the scale-controlled redo — it never had one before, and 12/96 runs
  in `results/noise_by_clients/` hit exactly this crash before the fix landed.
- **A genuine client-reply-ordering non-determinism was found and fixed**: Flower's own weighted
  aggregation summed replies in network-arrival order, not deterministically — floating-point
  addition isn't associative, so this compounded into real numeric drift over rounds. Fixed via
  `DeterministicReplyOrderMixin` (`metricdp_pytorch/strategy_factory.py`, covers every aggregation
  method, not just metric-privacy) and a matching fix in `metricdp_pytorch/metrics.py`.
- **Phase 1 items 1 and 2 of `docs/RESEARCH_ROADMAP.md` are done**, redone on CUDA hardware (moved
  off this project's original Mac MPS backend, whose own non-determinism made every earlier result
  on these questions untrustworthy — see `reports/archive/constant_compute_scaling_mps_v1v2.md`).
  - **Constant-compute client-count scaling** (`reports/constant_compute_scaling.md`/`.tex`):
    `fedavg` at `n=4/8/48` + `fedyogi` at `n=4/8` — 40/40 combinations, 0 failures, 0
    invalid-distance/collapsed-aggregation rounds anywhere. The metric-privacy-vs-global-dp
    advantage shrinks from `n=4` to `n=48` but converges toward parity (`fedavg`: -2.5pp to
    +0.6pp at `n=48`), not the large reversal the MPS-era attempt found (which never survived its
    own noise-floor check). `fedyogi` at `n=48` not yet run.
  - **Noise-multiplier x client-count sweep** (`reports/noise_by_clients.md`): `n ∈ {8,16,32,48}` x
    6 noise multipliers, `fedavg` only — 96/96, 0 failures. The noise ceiling genuinely shifts up
    with client count (a fixed `noise_multiplier` is relatively less noisy at higher `n`, since
    `compute_stdv` divides by `num_sampled_clients`) — `nm=0.1` collapses training at `n=8` but
    stays healthy through `n=48`. Separately, metric-privacy's own calibrated noise goes unstable
    right at each client count's collapse boundary and underperforms global-dp there by as much as
    -18pp, worse at higher `n` — a real, more precisely localized version of the original
    `results/48client_scaling` scaling concern, and a lead for Phase 2's mechanism redesign.
- `reports/first_round_cia.md` is stale — says "no result data yet," but `results/cia_client_scaling/`
  has real trained models and partial attack scores. Needs a rewrite, not done yet. The Flower-1.32
  port-equivalence check (`reports/port_equivalence.md`) still has no committed result data.
- **CIFAR-100 accuracy sweep + CIA** (`results/contest_at_scale/reports/cifar-100_and_eurosat_results.tex`): `n=100`
  clients, 250 rounds, `fedavg`, `noise_multiplier=0.0182`. Accuracy sweep: 6/6 combos, 0 failed,
  21.4–29.1% accuracy (100-class task, ~1% random-baseline) — metric-privacy roughly ties
  global-dp (within ~0.6pp either way), both DP modes ~7–8pp below vanilla, partition mode barely
  moves the numbers. CIA: seed-42-only (a multi-seed 43/44 rerun was attempted for proper 3-seed
  pooling but dropped after repeated GPU VRAM contention on this large 4.6M-parameter model
  prevented it from ever completing — see `git log` on the deleted `feature/cifar100-scaling` for
  the retry history), 26 round-matched pairs per combo, all 6/6 combos scored. Leakage is highest
  for `homogeneous/vanilla` (0.846) and lowest for `non-iid/vanilla` (0.500, the no-leakage line);
  `global-dp` shows more leakage than `metric-privacy` in every partition/shadow combination on
  this seed. Every 95% CI includes 0.5 (single-seed, underpowered), so read this as a directional
  pattern, not a statistically confirmed ranking.
- **EuroSAT accuracy sweep + CIA** (`results/contest_at_scale/eurosat/reports/eurosat_accuracy_sweep.md`, `results/contest_at_scale/eurosat/reports/eurosat_cia.md`):
  a comparison point on satellite land-use imagery (10-class, genuinely different domain from
  CIFAR-10/CIFAR-100/Fashion-MNIST/Alzheimer), `n=48`. Accuracy sweep: 6/6 combos, 0 failed,
  87.5–90.7% accuracy across all combos; `non-iid` partitioning slightly *outperformed*
  `homogeneous` in every privacy mode, and DP mechanisms cost only 0.4–2.4pp versus vanilla. CIA:
  36/36 trajectories (18 IN + 18 OUT), 0 failed, 3 seeds from the start (CIFAR-100's CIA needed a
  post-hoc multi-seed redo after an underpowered single-seed pilot — this one skipped that
  mistake). Round-matched AUC shows the clearest leak at `homogeneous/vanilla` (0.727), both DP
  mechanisms suppress it there (to 0.606), and `non-iid` leaks much less across every privacy mode
  (one combo's noisy-shadow AUC drops to 0.212, below chance) — but confidence intervals are wide
  (~0.30–0.35 AUC units, all overlapping 0.5), so read this as a directional pattern, not a
  statistically confirmed ranking. Along the way: found and fixed a real bug in `server.py`
  (`_require_trained_arrays`) where a run whose every single round failed to aggregate crashed
  with a confusing "Missing key(s) in state_dict" error instead of a clear one — Flower's
  `Strategy.start()` only assigns `result.arrays` on a successful round, with no fallback to the
  initial model.

- **Client-specific noise / stacked head step** (`research/README.md`, `experiments/stacked_head/protocols/*findings.md`): see the closed-direction
  entry under Active work. Utility versus public-only models only in the limited-public regime (reliable at 32 public images, fades by 512);
  not better than server-side global DP or metric privacy at matched calibrated risk; the public-validation gate is the transferable improvement.

## Where to look

- `research/README.md` — closure note and map of the (closed) client-specific-noise research record;
  `research/literature_review/README.md` — its systematic/integrative review and technique tutorials.
- `experiments/stacked_head/README.md` — the Flower implementation, runner, protocols and findings of that direction.
- `reports/*.md`, `reports/*.tex` — narrative writeups; source of truth over this file for
  anything beyond a one-line summary.
- `results/<name>/` — raw run data; `results/archive/` — superseded data kept for comparison.
- `AGENTS.md` — repo conventions, including the branch-per-experiment workflow that explains why
  most in-progress work isn't here yet.
- `git branch -a` — see which experiment branches are currently active.
