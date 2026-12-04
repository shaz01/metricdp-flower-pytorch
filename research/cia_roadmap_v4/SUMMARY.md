# CIA roadmap v4: closing summary for future planning

Written 2026-12-04, when the owner declared v4 done and merged every v4 branch into `master` (ROADMAP Section 10
decision 16). v4 ran from 2026-11-28 (approval) to 2026-12-04 on one machine, the owner's CUDA laptop, with one agent
(Agent L). This file is the short entry point for planning what comes next. The full, number-checked record is
`RESULTS_HANDOFF.md` (cumulative v2-v4; 114 of 114 headline numbers checked against the committed analysis files by
`handoff/check_numbers.py`). Every number below is quoted from it or from the package reports in `reports/cia_v4_*.md`.

## 1. In one paragraph

v4 set out to finish the audit of metric privacy (a published federated-learning defense that scales server noise by
the maximum distance between client models) and to keep looking for an attack or a defense that changes the picture.
The audit is now complete and stronger than at v3: **at matched accuracy metric privacy leaks like global DP** in three
settings, with every round observed, and in an 8-client federation. **No defense beat global DP** against the attacker
class studied: subsampling helps only while the sampling schedule stays secret, hiding the label mix fails, and
body-only personalization could not be measured. **No new attack broke metric privacy specifically**: its noise level
is readable in small federations but adds nothing to the ordinary loss attack. The approved paper form, an audit paper
with a "what does and does not beat it" section, is fully supported, and its tables and figures are built.

## 2. Package ledger

| Package | Question | Outcome | Report |
|---|---|---|---|
| Q1 every round | Does A-3 hold when both mechanisms are attacked at all 51 rounds? | **Equivalent at 0.740** (+0.008 [-0.010, +0.027]); at 0.660 at most about 0.03 leakier (+0.015 [+0.000, +0.030]), at the design's resolution | `cia_v4_q1_every_round.md` |
| Q2 paper tables | Rebuild every gated number under measurement standard v4 | 42 matched rows, 41 reproduced to 3 decimals, 1 not testable; `d'` ratios, low-FPR columns, two figures | `cia_v4_paper_tables.md` |
| Q3 sampling write-up | Is subsampling's advantage a threat-model question? | **Yes:** about -0.11 against metric privacy with the schedule secret (T-A), +0.097 [+0.042, +0.151] with it known (T-B) | `results/cia_v4/sampling/WRITEUP.md` |
| Q4 label channel | Does hiding the label mix (prior-neutral update) beat global DP? | **No** (-0.032 [-0.079, +0.015] at 0.843; +0.007 at 0.714); gate not testable (LDPM cannot reach the targets); which classes a client has stays visible | `cia_v4_q4_label_channel.md` |
| Q5 personalization | Does releasing only the shared body protect clients? | **Not measurable:** no attacker reaches a client through a released body without its head (probe 0.470 / 0.505; update alignment 0.521, against 0.703 on the full model) | `cia_v4_q5_personalization.md` |
| Q6a-0 cohort decoding | Can a participant recover the secret schedule from each round's label mix? | **Bounded:** realized per-round `d'` 0.495 (0.8 needed); decoded schedule adds nothing (0.594 against blind 0.592) | `cia_v4_q6a0_cohort_decoding.md` |
| Q7-0, Q7 noise channel | Is metric privacy's noise level a leak in small federations? | **Readable but no leakier:** at 8 clients the blind noise attacker reaches 0.669 on the largest clients, but at matched accuracy metric privacy minus global DP is +0.012 [-0.029, +0.053] and +0.000 [-0.039, +0.039]; loss-only equivalent within 0.03 | `cia_v4_q7_0_noise_channel.md` |
| R2 results handoff | Cumulative record for planning | `RESULTS_HANDOFF.md`, 114 of 114 numbers checked | this folder |

## 3. What the evidence supports (ready for the paper)

1. **Metric privacy gives no protection that global DP does not give at equal accuracy.** EuroSAT (standard and
   every-round attackers), CIFAR-10, a frozen-feature head with a meaningful guarantee, and an 8-client federation; `d'`
   ratios 0.93-1.09 over all testable cells.
2. **The paper's own protection claim fails in its own 3-client setting** (v3 A-7: calibrated AUC 0.973-1.000; the
   published AUCs are single draws of a high-variance statistic).
3. **Its noise level is a side channel, but it adds nothing at matched accuracy** (A-4 with Q7): strong at 3-8 clients
   alone, at chance at 32, no extra leakage over global DP at 8.
4. **Client subsampling protects only under a secret schedule**, and the schedule cannot be recovered from shadow losses
   (Z1) or from each round's label mix (Q6a-0) at 50 rounds; it does not replicate on CIFAR-10.
5. **Negative results that bound the defense space:** noise rescaling and noise shapes, local-training variants, logit
   adjustment (-0.038, short of 0.05), the prior-neutral update, contribution caps.

## 4. Closed directions (do not reopen without new evidence)

| Direction | Why it is closed |
|---|---|
| Noise-side defenses (calibration rules, shapes, correlated noise) | Leakage at matched accuracy depends on what the release carries, not how it is noised (A-3; Z3 analytic screen) |
| Label-channel defenses (prior-neutral update and its CNN stage) | Fails against global DP on the head; the class-set (presence) channel stays open (Q4, decision 7) |
| Cohort decoding and histogram-balanced cohorts (Q6a, Q6b) | The threat is bounded, so the defense has nothing to defend against (decision 6) |
| Body-only personalization with public-data attackers | Three attackers failed validation on vanilla (decision 12); reopening needs a stronger threat model |
| Metric privacy's noise channel | Readable, no leakier at matched accuracy (decision 15) |

## 5. Methods lessons worth keeping

- **Validate the attacker before testing a defense.** Q5's pilot read "no leakage to defend" until a control showed the
  attacker was blind on an unprotected release. Every defense screen should include the same attacker on vanilla.
- **Run-level features need care with the calibrated attacker.** It pools one projection over candidates; a run-level
  feature whose IN-minus-OUT sign differs between candidates cancels in a multi-dimensional vector (a planted channel
  scored 0.43). Use a one-dimensional summary (Q7-0 PROTOCOL Section 2).
- **Check power on the actual design before running.** Simulating a planted effect showed 16 replicates could not read
  Q7-0's gate, so 32 were run (deviation 1). The same check caught Q5's 4-replicate design (undefined attacker).
- **Designs without complementary pairs** (8 IN of 32) use P3's leave-one-block-out jackknife, as in Q7.
- **Interim futility rules must be fixed before the runs**, and a target at a curve's edge can make the interim look
  untestable (Q7: interim target 0.704 at the top of metric privacy's range); pick interim targets inside the range.
- **Absolute AUC is conditional** on the active count, `R` and the replicate subset; only within-design differences
  carry over. The `d'` ratio is unstable below a reference AUC of 0.55.
- **Runs are not bit-identical across GPUs** (Q1: AUC within 0.004, accuracy within 0.002); state the machine.
- **Reproduce first** caught nothing wrong in v4 but made every new number traceable; keep it.

## 6. Open questions, ranked for v5

| # | Direction | What it would answer | Cost | Notes |
|---|---|---|---|---|
| 1 | **Write the paper** | The audit and its defense boundaries | none | Inputs are complete: `reports/cia_v4_paper_tables.md`, figures, `results/cia_v4/sampling/WRITEUP.md`, `RESULTS_HANDOFF.md` |
| 2 | Q3-T: blind schedule inference at 100 rounds | Does subsampling's T-A protection erode with training length? A Gaussian model predicts blind AUC 0.57 at 100 rounds and 0.66 at 500 | about 15-25 GPU-h | The only open item with a sharp out-of-sample prediction; also settles v3's P4 accuracy ceiling |
| 3 | Stronger threat model for personalization | Is body-only release a defense against an attacker who sees client heads' outputs or fits a head on the target's shadow data? | 10-30 GPU-h | Changes the threat model; needs an owner decision on scope |
| 4 | Combine update alignment with the loss attacker | Does a second every-round signal (0.703 alone) add leakage on full models? | CPU on the committed Q5 vanilla runs | Zero-GPU check first |
| 5 | Many small owners on the full network (G5) | Where client-level DP is both meaningful and protective (480 pseudo-clients on the head: chance) | large | Characterizes a regime; no defense claim |
| 6 | A relative metric for randomized-inclusion audits | Comparability across designs and `R` | none | Methods contribution |

**Recommendation:** treat the empirical programme as complete and write the paper (item 1). If more compute is wanted,
item 2 is the one experiment whose outcome is genuinely uncertain and pre-predicted; item 4 costs nothing and should
precede any new attack work.

## 7. State of the repository and the machine

- **Everything is on `master`** (merged 2026-12-04, test suite 1,026 passed, 2 skipped): code and results in
  `results/cia_v4/{every_round,paper,sampling,label_channel,personalization,cohort,noise_channel}/`, reports
  `reports/cia_v4_*.md`, the roadmap and its proposals and handoff in `research/cia_roadmap_v4/`. All v4 branches and
  worktrees are deleted.
- **Runner options added in v4** (default off; committed manifests rebuild unchanged):
  `results/cia_v2/randomized_inclusion/runner.py --personalization fedrep` and `--scoring {probe, alignment}`.
- **Machine setup:** `results/cia_v4/MACHINE.md` (Ray needs `TPU_VISIBLE_CHIPS=` on this laptop). The local tmux worker
  scripts were not part of the repo and were removed; the pattern was one worker per GPU slot taking runs under
  per-run locks, skipping runs with `complete.json`, retrying failures, and a queued analysis after the last run.
- **Compute (v4):** Q1 about 34.3 GPU-h of occupancy (68.0 h summed run time); Q5 about 11 h wall clock; Q7-0 and Q7
  about 17.5 h wall clock (34.7 h summed); Q4 and Q6a-0 a few CPU-minutes; everything at the GPU's 50 W limit.
- **Owner decisions:** `ROADMAP.md` Section 10, decisions 1-16.
