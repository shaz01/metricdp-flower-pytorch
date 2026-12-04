Package: Q5, personalization pilot (CIA roadmap v4, Agent L in Agent P's role; direction G4)
status: **closed by the owner 2026-12-03** (ROADMAP Section 10 decision 12, recorded on `feature/cia-v4-every-round`); not merged by Agent L
gate: pilot "no leakage to defend" (0.470); control "probe attacker too weak" (0.505 vs full-model 0.663); Section 7 "body attacker still too weak" (body alignment on vanilla 0.521 vs full-model alignment 0.703 and full-model loss 0.702 on the same runs); FINDINGS.md
protocol: results/cia_v4/personalization/PROTOCOL.md (fixed before any code or run)
machine: CUDA laptop (GPU at 50 W, `results/cia_v4/MACHINE.md`)
cost: 8 runs, about 1.8 h wall clock with two at once (median 1,620 s per run), GPU at 50 W
next: none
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
| `results/cia_v2/randomized_inclusion/runner.py` + tests (control, Section 7) | default-off `--scoring probe`: body-probe scoring without personalization, plus full-model shadow losses; manifest entry only when set |

## Log

| When | What |
|---|---|
| 2026-11-30 | STATE and PROTOCOL written before any code or run. |
| 2026-11-30 12:20 | Default-off FedRep option: `experiments/reproduce/runner.py` (`--personalization`, `--personal-state-dir`, `--head-epochs`; run-config keys only when set), `experiments/reproduce/client.py` (local head files, head-then-body training through the unchanged `train_with_adam`, zero head update returned, personalized client evaluation), `results/cia_v2/randomized_inclusion/runner.py` (`--personalization fedrep`: runner arguments, manifest entry only when set, body-probe scoring, local heads deleted after scoring). 6 new tests; 160 tests pass in `experiments/reproduce/tests` and `results/cia_v2/randomized_inclusion/tests`, including committed P3 manifests rebuilding unchanged. CPU smoke run (2 rounds, outside `results/`): complete, 96 probe-scored rows, personalized client accuracy logged. |
| 2026-12-01 22:19 | **Owner decision 5** (recorded on `feature/cia-v4-every-round`): Q1 closed, pilot opens now, 8-replicate deviation approved. Pilot started in tmux `q5` (local `~/cia-laptop/q5-worker.sh`, 2 workers, 4 parallel clients each, `TPU_VISIBLE_CHIPS=`), replicates 0-7, about 21 min per run with two at once. |
| 2026-12-02 00:08 | 8 runs complete (00:07; 0 failures), analysis queued in tmux. Reproduce-first holds (M2 vanilla 0.723). **Gate: no leakage to defend**: 51-checkpoint body-probe attacker 0.470 [0.396, 0.544], 11-checkpoint 0.491 [0.401, 0.581]; TPR at 1% FPR 0.000 / 0.008. Personalized accuracy 0.893 (lowest client 0.726), global probe accuracy 0.838. Exploratory, after the gate: M2's committed vanilla runs restricted to the same 8 replicates give 0.647 [0.516, 0.778] with the standard attacker, so the 8-replicate design still sees a leaking release. `FINDINGS.md`. The screen stops. |
| 2026-12-02 16:49 | **Closed by the owner** (decision 9); the screen and the probe control are not run. Report `reports/cia_v4_q5_personalization.md`. |
| 2026-12-02 | **Reopened for the control** (decision 10). PROTOCOL.md Section 6 written before any control code or run: `q5-vanilla-probe`, 8 runs on the pilot's replicates and seeds, body probe plus full-model scoring; reading fixed (control probe AUC at least 0.65 and paired pilot - control interval below 0: personalization removes the probe-visible footprint; at least 0.65 with the interval containing 0: inconclusive; below 0.65: probe attacker too weak). |
| 2026-12-02 16:57 | `--scoring probe` (default-off; training unchanged, manifest entry only when set) with 2 tests: 162 pass. GPU smoke run (2 rounds, outside `results/`): probe and full-model scores recorded. `analyze.py control` added (pilot path unchanged: 0.4703 recomputed). 8 control runs started in tmux `q5c` (local `~/cia-laptop/q5-worker.sh` with `UNITS=q5-vanilla-probe`), analysis queued in the same session. |
| 2026-12-02 18:44 | 8 control runs complete (18:43, 0 failures); `analyze.py control` ran from the tmux queue. Reproduce-first holds (0.723). **Reading: probe attacker too weak.** Control (non-personalized vanilla, same replicates and seeds): body-probe attacker 0.505 [0.320, 0.689] at 51 checkpoints, 0.478 [0.413, 0.542] at 11; the standard full-model attacker on the same runs 0.663 [0.580, 0.747] at 51 and 0.649 [0.598, 0.699] at 11. Paired pilot - control (probe, 51): -0.034 [-0.222, +0.153]; control probe - full model: -0.158 [-0.329, +0.013]. Accuracy: control full model 0.804 (client mean 0.805, lowest client 0.607), probe 0.851; pilot personalized 0.893 (lowest client 0.726). |
| 2026-12-02 21:03 | At the owner's request, **PROTOCOL.md Section 7** written: a stronger body attacker (update alignment: cosine between the released body's round-to-round change and the descent direction of the target's shadow records through the probe head), validated on non-personalized vanilla (V at least 0.65), then the paired personalized - vanilla difference E (at most -0.05, interval below 0: personalization reduces the body's footprint). 32 runs on replicates 0-15. Proposed only: no code or run before the owner opens it. |
| 2026-12-02 21:11 | **Owner opened Section 7** (decision 11). `--scoring alignment` (default off, training unchanged; update alignment of the body through the probe head, label-mix alignment on surrogates drawn from the probe-evaluation half, full-model alignment on non-personalized runs) with 5 tests (probe as a torch layer equals scikit-learn in the binary and multiclass case; a record's own descent aligns above 0.999 and a random update below 0.2; surrogate pool; option off leaves arguments and manifests unchanged): 167 pass. GPU smoke runs (2 rounds, both configurations, outside `results/`) complete with alignment from round 1. `analyze.py alignment` checked on synthetic folders. 32 runs started in tmux `q5b` (local `~/cia-laptop/q5b-worker.sh`, units `q5b-vanilla` then `q5b-pfl-vanilla`), analysis queued. |
| 2026-12-03 04:52 | 32 runs complete (04:51; 0 failures; about 7.7 h, median about 1,700 s per run with two at once); `analyze.py alignment` ran from the tmux queue. Reproduce-first holds (0.723). **Reading: body attacker still too weak.** Vanilla (`q5b-vanilla`, 16 replicates): body alignment V = 0.521 [0.489, 0.554] (every 5th round 0.447); label-mix alignment 0.526; body probe loss 0.554; full-model loss 0.702 [0.655, 0.750]; full-model alignment 0.703 [0.626, 0.780] (every 5th round 0.501). Personalized (`q5b-pfl-vanilla`): body alignment 0.507, label-mix alignment 0.558 [0.515, 0.601], probe loss 0.505. Paired: E (pfl - vanilla, body alignment) -0.014 [-0.098, +0.070]; vanilla body alignment - full-model alignment -0.181 [-0.271, -0.092]. Accuracy: vanilla full model 0.802 (lowest client 0.596); personalized 0.894 (lowest client 0.738). |
| 2026-12-03 10:44 | **Closed by the owner** (decision 12). |
