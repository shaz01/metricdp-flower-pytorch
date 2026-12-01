Package: Q5, personalization pilot (CIA roadmap v4, Agent L in Agent P's role; direction G4)
status: pilot running (tmux `q5`, 2 workers, GPU at 50 W); owner opened it with 8 replicates (ROADMAP Section 10 decision 5)
gate: not computed
protocol: results/cia_v4/personalization/PROTOCOL.md (fixed before any code or run)
machine: CUDA laptop (GPU at 50 W, `results/cia_v4/MACHINE.md`)
cost: about 3 GPU-h estimated at v3 speed; caps do not stop the work (ROADMAP Section 10 decision 3)
next: `analyze.py` when the 8 runs complete; gate; report in five bullets
needs from others: none. The screen needs a new owner decision after the pilot (ROADMAP Section 1 decision 6)

Roadmap: `research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q5), decision 6; `DIRECTIONS.md` G4. Branch
`feature/cia-v4-personalization` from `master` 5c09e843. Sparse worktree `../metricdp-pytorch-feature-cia-v4-personalization`.

## Hypothesis

If only the convolutional body is released and each client's classifier head stays local, much of the label-mix
channel (D-1) is never released, so a client-inference attacker on the released models leaks less. The pilot checks
the precondition: personalized FedRep without noise must leak enough to be worth defending (AUC at least 0.65 for a
body-only attacker); otherwise there is nothing to screen.

## Design

EuroSAT in M2's regime (48 slots, label-Dirichlet 0.3, layout 42, 50 rounds, equal weights), randomized inclusion with
`design_seed = 2`, replicates 0-7 of the `R = 32` design (four complementary pairs; each candidate IN in 4 of 8), every
round logged. One configuration, `q5-pfl-vanilla`: FedRep-style personalized training without noise; the server
aggregates the body; each client's head is kept locally across rounds and never released (PROTOCOL.md Section 2). 8 runs.

**Deviation from the roadmap (stated before any run):** ROADMAP Section 3 says 4 replicates. With 4, leaving out a
complementary pair leaves one IN and one OUT reference per candidate, the calibrated attacker's pooled covariance has
zero degrees of freedom, and every score is NaN (checked on synthetic data 2026-11-30; at 8 replicates it works). The
pilot therefore uses 8 replicates, the smallest design on which the gated attacker is defined. The gate is unchanged.

**No private randomness is shared between worlds.** Each replicate draws its own `client_seed` and `noise_seed` from
`(design_seed, replicate)` as in M2; IN and OUT trials of a candidate come from different replicates. Public randomness
(layout, initial model, test split, shadow samples, probe sets) is shared.

## Attackers and metrics

- **Gated attacker:** the v2 calibrated attacker on the shadow-loss trajectory of a per-checkpoint linear probe fitted
  on the released body's features of a public probe-fitting set (PROTOCOL.md Section 3), **51 checkpoints**; the
  11-checkpoint attacker on the same runs alongside. Blind/schedule-aware attackers do not apply (full participation).
- **Metrics:** all-candidate AUC with the pair jackknife (four pairs, so the interval is wide and reported only); TPR at
  1% and 5% FPR; personalized accuracy (each client's local head on its own held-out split, mean and lowest client);
  global accuracy (the probe's accuracy on the public probe-evaluation half).
- **Reproduce first:** M2's vanilla AUC 0.723 from the committed M2 runs with the same attacker code path, to 3
  decimals, before any new number.

## Gate

**Pilot gate** (ROADMAP v4 Section 3, verbatim): "Gate: the calibrated attacker on a per-checkpoint linear probe reaches
AUC at least 0.65 on personalized vanilla. Otherwise the screen stops ("no leakage to defend")."

Operational reading: the point estimate of the all-candidate AUC of the 51-checkpoint probe attacker over the 8 runs.
**Untestable targets:** the pilot has no accuracy target; it is not computed (and `ESCALATION.md` is written) only if a
run fails the every-client check six times or the reproduction check fails.

## Files

| File | Change |
|---|---|
| `experiments/reproduce/client.py`, `experiments/reproduce/runner.py` | default-off FedRep option (`personalization = fedrep`, personal-head directory, head epochs) |
| `results/cia_v2/randomized_inclusion/runner.py` | default-off `--personalization fedrep`: runner arguments, and probe-based scoring of checkpoints; no committed manifest changes |
| tests next to each (`experiments/reproduce/tests/`, `results/cia_v2/randomized_inclusion/tests/`) | option off leaves every path unchanged; FedRep keeps heads local; probe scoring |
| `results/cia_v4/personalization/` | STATE, PROTOCOL, `analyze.py`, `results/`, `analysis.json` |

## Log

| When | What |
|---|---|
| 2026-11-30 | STATE and PROTOCOL written before any code or run. |
| 2026-11-30 12:20 | Default-off FedRep option: `experiments/reproduce/runner.py` (`--personalization`, `--personal-state-dir`, `--head-epochs`; run-config keys only when set), `experiments/reproduce/client.py` (local head files, head-then-body training through the unchanged `train_with_adam`, zero head update returned, personalized client evaluation), `results/cia_v2/randomized_inclusion/runner.py` (`--personalization fedrep`: runner arguments, manifest entry only when set, body-probe scoring, local heads deleted after scoring). 6 new tests; 160 tests pass in `experiments/reproduce/tests` and `results/cia_v2/randomized_inclusion/tests`, including committed P3 manifests rebuilding unchanged. CPU smoke run (2 rounds, outside `results/`): complete, 96 probe-scored rows, personalized client accuracy logged. |
| 2026-12-01 22:19 | **Owner decision 5** (recorded on `feature/cia-v4-every-round`): Q1 closed, pilot opens now, 8-replicate deviation approved. Pilot started in tmux `q5` (local `~/cia-laptop/q5-worker.sh`, 2 workers, 4 parallel clients each, `TPU_VISIBLE_CHIPS=`), replicates 0-7, about 21 min per run with two at once. |
