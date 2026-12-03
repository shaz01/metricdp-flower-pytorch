# Q5 pilot findings: personalized vanilla, body-only release

Roadmap v4 Q5 pilot (`feature/cia-v4-personalization`), 8 runs complete 2026-12-02 00:07, analysis 00:08 (queued in
tmux). Source: `analysis.json` (from `analyze.py`). Protocol `PROTOCOL.md`; design and gate `STATE.md`. The owner
closes the package.

## Reproduce first

M2's vanilla AUC (committed runs, calibrated attacker): **0.723**, to 3 decimals.

## Gate

| Attacker on the released body (per-checkpoint linear probe) | AUC, all candidates [97.5%] | Top decile | TPR at 1% / 5% FPR |
|---|---|---|---|
| **51 checkpoints (gated)** | **0.470 [0.396, 0.544]** | 0.533 [0.015, 1.050] | 0.000 / 0.023 |
| 11 checkpoints | 0.491 [0.401, 0.581] | 0.598 [-0.076, 1.271] | 0.008 / 0.016 |

**Gate: "no leakage to defend"** (0.470 < 0.65). The screen stops (PROTOCOL.md Section 5; ROADMAP decision 8: the GPU
stays idle). Both attackers are at chance; the intervals contain 0.5 and lie below 0.65.

Accuracy at round 50: personalized 0.893 (mean over clients; lowest client 0.726 on average); global, the probe on the
probe-evaluation half, 0.838.

## Reported, not gated (exploratory, computed after the gate)

- **Is the 8-replicate design too small to see anything?** On M2's committed vanilla runs (same design seed, same
  first 8 replicates, identical membership matrix; full model released; standard 11-checkpoint attacker) the calibrated
  attacker gives 0.647 [0.516, 0.778], against 0.723 at `R = 32`. So 8 replicates lower the AUC and widen the
  interval, but a leaking release is still visible; the pilot's 0.470 [0.396, 0.544] lies below that interval's point
  estimate by 0.18.
- Context, not a matched comparison: M2's vanilla (global model, standard attacker, `R = 32`) 0.723.

## What this does and does not show

- With each client's head kept local and only the body released, a participant who probes every released body with a
  linear classifier fitted on public data does not distinguish IN from OUT candidates.
- Two explanations remain and the pilot cannot separate them: (i) personalization removes the client's footprint from
  the released body; (ii) the probe attacker is weaker than the standard attacker even on a non-personalized release
  (the probe is refitted at every checkpoint, which adds noise to the loss trajectory). A control, the same probe
  attacker on non-personalized vanilla at the same 8 replicates (8 runs, about 3.5 h on the GPU), would separate them.
  Not run (ROADMAP decision 8).
- Attackers (b) label-mix surrogate and (c) shared-part distribution attacker (Ma et al. 2026) were part of the screen
  and were not run; Ma et al. report that shared parts encode label distributions, so "no leakage" holds for the probe
  attacker only.

## Control (PROTOCOL.md Section 6, ROADMAP decision 10): the probe attacker on non-personalized vanilla

8 runs on the pilot's replicates and seeds, complete 2026-12-02 18:43; `control_analysis.json` (from
`analyze.py control`). Reproduce-first holds (M2 vanilla 0.723).

| Runs | Attacker | 51 checkpoints [97.5%] | 11 checkpoints [97.5%] | TPR at 1% / 5% FPR (51) |
|---|---|---|---|---|
| Control (vanilla, no personalization) | body probe | **0.505 [0.320, 0.689]** | 0.478 [0.413, 0.542] | 0.016 / 0.063 |
| Control (same runs) | standard, full released model | 0.663 [0.580, 0.747] | 0.649 [0.598, 0.699] | 0.008 / 0.125 |
| Pilot (personalized) | body probe | 0.470 [0.396, 0.544] | 0.491 [0.401, 0.581] | 0.000 / 0.023 |

Paired, 51 checkpoints: pilot minus control (probe) -0.034 [-0.222, +0.153]; control probe minus control full model
-0.158 [-0.329, +0.013].

**Reading (fixed before the runs): "probe attacker too weak".** The probe attacker does not see the leakage of a
release that the standard attacker sees on the same runs (0.505 against 0.663). The pilot's 0.470 is therefore no
evidence that personalization removes the client's footprint: the attacker could not have seen it either way.
Personalization stays an open question; a follow-up needs a stronger attacker on the released body (for example one
that does not refit a probe at every checkpoint, the label-mix surrogate, or the shared-part attacker after Ma et al.
2026).

Accuracy: control full model 0.804 (client mean 0.805, lowest client 0.607), probe 0.851; pilot personalized 0.893
(lowest client 0.726).

## Section 7: update-alignment body attacker (ROADMAP decision 11)

32 runs (`q5b-vanilla`, `q5b-pfl-vanilla`, replicates 0-15, 8 complementary pairs), complete 2026-12-03 04:51;
`alignment_analysis.json` (from `analyze.py alignment`). Reproduce-first holds (M2 vanilla 0.723). Pair jackknife at
97.5%.

| Configuration | Attacker | All rounds | Every 5th round | TPR at 1% / 5% FPR |
|---|---|---|---|---|
| vanilla | **body alignment (V)** | **0.521 [0.489, 0.554]** | 0.447 [0.381, 0.513] | 0.016 / 0.047 |
| vanilla | label-mix alignment | 0.526 [0.440, 0.612] | 0.494 [0.437, 0.551] | 0.016 / 0.043 |
| vanilla | body probe loss | 0.554 [0.469, 0.638] | 0.542 [0.458, 0.626] | 0.020 / 0.047 |
| vanilla | full-model loss (standard) | 0.702 [0.655, 0.750] | 0.696 [0.657, 0.735] | 0.031 / 0.164 |
| vanilla | full-model alignment | 0.703 [0.626, 0.780] | 0.501 [0.390, 0.612] | 0.062 / 0.191 |
| personalized | body alignment | 0.507 [0.449, 0.565] | 0.525 [0.470, 0.580] | 0.020 / 0.062 |
| personalized | label-mix alignment | 0.558 [0.515, 0.601] | 0.526 [0.466, 0.587] | 0.031 / 0.070 |
| personalized | body probe loss | 0.505 [0.425, 0.584] | 0.486 [0.424, 0.549] | 0.012 / 0.059 |

Paired: E = personalized - vanilla (body alignment) -0.014 [-0.098, +0.070]; personalized - vanilla (label-mix
alignment) +0.032 [-0.046, +0.111]; vanilla body alignment - full-model loss -0.181 [-0.240, -0.122]; vanilla body
alignment - full-model alignment -0.181 [-0.271, -0.092].

**Reading (Section 7.4, fixed before the runs): "body attacker still too weak"** (V 0.521 < 0.65). Nothing is learned
about personalization; Q5 closes.

What the run does show (reported, not part of the reading):
- The alignment idea works on the full model: with the model's own head and all parameters, update alignment over all
  50 rounds reaches 0.703, as strong as the standard loss attacker (0.702). Every 5th round alone it is at chance
  (0.501): the signal is spread over consecutive rounds.
- Through a public probe head, restricted to the body, the same idea falls to chance (0.521), 0.181 below the full model
  on the same runs. Whatever carries the client in this CNN is not reachable through a head fitted on public data. This
  is consistent with the pilot and control, and it means a participant without the clients' heads has, so far, no
  attacker on the released body: personalization's effect cannot be measured with the attackers built here.
- Personalized accuracy 0.894 (lowest client 0.738) against vanilla's 0.802 (lowest client 0.596).
