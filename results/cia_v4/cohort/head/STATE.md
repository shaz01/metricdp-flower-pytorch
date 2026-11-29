Package: Q6a-0, cohort-decoding screen on the frozen head (CIA roadmap v4, Agent L in Agent F's role; direction G8)
status: protocol fixed; code and runs next
gate: not computed
protocol: results/cia_v4/cohort/head/PROTOCOL.md (fixed before any run)
machine: CUDA laptop, CPU only (`results/cia_v4/MACHINE.md`)
cost: CPU minutes (P5's 832 head runs took 0.32 CPU-h)
next: code with tests, reproduction checks, runs, gate
needs from others: none

Roadmap: `research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q6), decision 9; design in `research/cia_roadmap_v4/PROPOSAL.md`
Sections 3 and 5. Branch `feature/cia-v4-cohort` from `master` 5c09e843. Sparse worktree
`../metricdp-pytorch-feature-cia-v4-cohort`.

## Hypothesis

Z1 found that a participant without the sampling schedule cannot recover subsampling's every-round leakage from shadow
losses. PROPOSAL.md's cohort-decoding attack (CDA) reads each round's per-class probe-loss drops on a public labeled
set, which carry the cohort's aggregate label mix, and decodes from them when the target was sampled. If the cohort
label mix is visible in the released model's per-class losses, the realized per-round detectability `d'` of one
candidate's participation is close to PROPOSAL.md C2's bound (median 1.20 when the histogram is observed), and at least
0.8, where C3 predicts the decoded-schedule attacker gets AUC 0.625 or more on the composite. The alternative: DP and
optimizer noise and the nonlinear map from histogram to probe losses keep realized `d'` well below the bound, and the
threat is "bounded".

## Design

P5's frozen-head regime (`results/cia_v3/formal_cia/PROTOCOL.md`): ResNet-18 features of EuroSAT, a linear head,
20 public images, `T = 10`, `n = 48` (32 active: 16 non-candidates plus 16 of 32 candidates IN), randomized inclusion
with P5's design seed 2026103001, `R = 32`, Poisson client sampling at `q = 0.25` with the noise of P5's `ss`
mechanism. Configurations: `ss-mu0.5`, `ss-mu1`, `ss-mu2`, `ss-mu4` (P5's levels, same seeds, same hyperparameters),
plus `ss-free` (sampling without noise, vanilla's hyperparameters; an upper reference). 160 runs. New: every run also
records the per-class mean cross-entropy of every released head (rounds `0..T`) on the probe set, the server-test split
of the evaluation layout (public).

**No private randomness is shared between worlds.** Replicate `j` draws its own `(client_seed, noise_seed,
sampling_seed)` from `SeedSequence([2026103001, j])`; a candidate's IN and OUT trials come from different replicates with
independent server noise, batch order, client sampling and inclusion of the other candidates. Public randomness
(layout, features, public set, initial head, probe set, shadow samples) is shared. The same replicate of two
configurations shares seeds (pairing across configurations, as P5).

## Attackers and metrics

- **CDA** (PROPOSAL.md Section 3), with per-round decoding fitted leave-one-replicate-out on the other replicates
  (the attacker's references, with known cohorts). Gate metric: per candidate, the realized per-round
  `d' = sqrt(2) Phi^-1(AUC)` of the CDA log-likelihood ratio between rounds in which the candidate was sampled and
  rounds in which it was not, over its IN replicates; the gate uses the median over the 32 candidates.
- **Reported, not gated:** per level, the 10th/90th percentile and top-5 `d'`; the mean-difference `d'`; the CDA
  posterior used in P5's every-round schedule statistic and appended to the calibrated attacker (the "decoded schedule"
  attacker, all-candidate AUC with pair-jackknife 97.5% intervals and TPR at 1% and 5% FPR) next to P5's standard
  (no schedule) and sampling-aware (known schedule) attackers on the same runs; C3's model prediction at the realized
  `d'`.
- 11-/51-checkpoint attackers do not apply (the head has 10 rounds; all are logged). Blind attackers: the standard
  calibrated attacker on all rounds is the blind reference, as in P5.
- **Reproduce first:** (1) `research/cia_roadmap_v4/diagnostics/cohort_decoding.py`'s C1 contrast at `r` 0.000773,
  0.431, and P3's every-round gate +0.097 [0.042, 0.151] (via `diagnostics.py`), both to 3 decimals; (2) P5's committed
  `ss` runs: the new runs' shadow losses within 1e-4 and final accuracies equal (PROTOCOL.md Section 2), and P5's
  `ss-mu2` sampling-aware AUC 0.648 recomputed from the new runs to 3 decimals.

## Gate

**Q6a-0 gate** (ROADMAP v4 Section 3, verbatim): "Gate: the median realized per-round `d'` of the cohort-decoding attack
(CDA) is at least 0.8." PROPOSAL.md Section 5, verbatim: "Proceed if the median realized `d'` is at least 0.8, the level
where C3 predicts AUC 0.625 or more". If it fails: "the threat is reported as "bounded" (C2's channel is not measurable
through probe losses), and the paper's T-A statement stands with that bound."

Level gated: `ss-mu4` (fixed here, before any run; reason in PROTOCOL.md Section 4). **Untestable targets:** the gate
has no accuracy target, so it is always testable once `ss-mu4`'s 32 runs pass the reproduction check; if the
reproduction check fails, the gate is not computed and `ESCALATION.md` is written.

## Files

| File | Change |
|---|---|
| `results/cia_v4/cohort/head/` | STATE, PROTOCOL, `cda_head.py` (runs and analysis), `tests/`, `results/runs/`, `analysis.json`, FINDINGS after the gate |
| `STATUS.md` | Active work rows |

No shared-code change: `experiments/frozen_head/` is imported, not edited.

## Log

| When | What |
|---|---|
| 2026-11-30 | STATE and PROTOCOL written before any code or run. Reproduce-first (1) already holds: `cohort_decoding.py` and `diagnostics.py` regenerate their committed outputs to 4.5e-13 (`results/cia_v4/MACHINE.md`). |
