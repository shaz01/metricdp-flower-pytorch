Package: Q4, label-channel head screen (CIA roadmap v4, Agent L in Agent F's role; direction G3; P6 stage 1)
status: protocol fixed; code next
gate: not computed
protocol: results/cia_v4/label_channel/PROTOCOL.md (fixed before any code or run)
machine: CUDA laptop, CPU only (`results/cia_v4/MACHINE.md`)
cost: CPU (P5's 832 head runs took 0.32 CPU-h); 992 runs planned
next: code with tests, reproduction checks, runs, gate
needs from others: none (LDPM's full text is in the owner's local `papers/`, not committed)

Roadmap: `research/cia_roadmap_v4/ROADMAP.md` Section 3 (Q4), decision 5; v3 decisions 2-3;
`research/cia_roadmap_v3/label_channel/DESIGN.md` Sections 2-5.0; `research/cia_roadmap_v4/DIRECTIONS.md` G3. Branch
`feature/cia-v4-label-channel` from `master` 5c09e843. Sparse worktree `../metricdp-pytorch-feature-cia-v4-label-channel`.

## Hypothesis

D-1: on label-skewed data, client inference is mostly label-mix inference. The prior-neutral update (PN) trains each
client on a fixed, class-balanced subset gated by a once-noised label histogram, so the update depends on the label mix
only through the noised histogram. Hypothesis: at matched accuracy, PN leaks at least 0.05 less than global DP, no more
than LDPM + 0.03, and at least 0.03 less than training on a random subset of the same size (so the effect is the
label channel, not data minimization). Known risk (DIRECTIONS.md G3): without fill-in, the set of classes a client
trains on stays visible ("presence channel"), tested by a presence-only surrogate attacker.

## Design

P5's frozen-head regime: ResNet-18 features of EuroSAT, linear head, 20 public images, `T = 10`, `n = 48` (32 active),
randomized inclusion with P5's design seed 2026103001, `R = 32`, server-side client-level DP-FedAvg at P5's global-DP
noise multipliers. Mechanisms (local training changes only; the server step is global DP's in every arm):
global DP (reference), PN, data minimization (DM), LDPM's local Algorithm 1, RR-Label, logit adjustment (LA). Each at
P5's levels `mu` 0.5, 1, 2, 4 plus noise-free: 30 configurations, 960 runs, plus an RR-Label reading pilot (32 runs,
accuracy only). Details in PROTOCOL.md Sections 1-3.

**No private randomness is shared between worlds.** Replicate `j` draws `(client_seed, noise_seed, sampling_seed)` from
`SeedSequence([2026103001, j])` as in P5, and the mechanisms' own client-side randomness (histogram noise, subset
draws, LDPM's sampling and noise, RR-Label's flips) from `SeedSequence([2026103001, j, 4])`, so a candidate's IN and OUT
trials come from different replicates with independent randomness. Public randomness (layout, features, public set,
initial head, shadow samples, surrogate sets) is shared. The same replicate of two configurations shares seeds
(pairing).

## Attackers and metrics

- **Gated attacker:** P5's calibrated attacker on the shadow-loss trajectory after rounds `1..T` (all rounds are
  logged; the head has 10 rounds, so the 11-/51-checkpoint distinction does not apply). Blind/schedule-aware attackers
  do not apply (full participation).
- **Presence-only surrogate attacker** (control arm 2): the same attacker on losses of public records matching only the
  candidate's class *set* (equal counts per present class).
- **Reported:** a label-mix surrogate attacker (public records with the candidate's shadow class counts, D-1); LA under
  C1's defense-aware attacker (logit-adjusted shadow loss).
- **Metrics:** all-candidate and top-5 AUC (pair jackknife 97.5%); TPR at 1% and 5% FPR; A1's matched statistic at
  P5's targets 0.843 and 0.714 (pair jackknife 97.5%, two-way bootstrap alongside, P5's testability labels); the `d'`
  ratio at each target; lowest-client accuracy at the targets; the label-channel guarantee (PN `mu_h`, `delta_F`; LDPM
  `gamma` at `m = 10`, `xi = 1e-5`) and the client-level `mu_total` of each configuration.
- **Reproduce first:** (1) the new global-DP and vanilla runs reproduce P5's committed runs (shadow losses within 1e-4,
  accuracy within one test record, Q6a-0's Amendment 1 tolerance); (2) P5's `gdp-mu2` calibrated AUC 0.639 from the new
  runs to 3 decimals; (3) the LDPM accountant reproduces LDPM's Figure 2(a)/Section 5.2 value: `(m, gamma, xi) =
  (64, 16, 1e-5)` reached near `T = 1200` at `sigma = 15`, `q = 0.05`, `c = 10`.

## Gate

**G-Q4** (ROADMAP v4 Section 3, verbatim): "at one of P5's targets:
  - at least 0.05 below global DP;
  - no worse than LDPM by more than 0.03;
  - at least 0.03 below the data-minimization arm.

  If the presence-only attacker is within 0.03 of the full attacker on PN, the protocol reports "presence channel open",
  and the owner may revisit decision 2b (fill-in) before any CNN stage."

Operational reading (PROTOCOL.md Section 5): at a target, PN minus global DP at most -0.05 with the 97.5%
pair-jackknife interval below 0 (decision 8's rule); PN minus LDPM at most +0.03 and PN minus DM at most -0.03 (point
estimates, interval reported). Pass if all three hold at one target. **Untestable targets:** a target outside any of
the four curves (PN, global DP, LDPM, DM), or one a leave-one-pair-out curve cannot reach, is "not testable" there and
never counts as a pass; if neither target is testable, G-Q4 is "not testable", which is not a pass.

## Files

| File | Change |
|---|---|
| `results/cia_v4/label_channel/` | STATE, PROTOCOL, `screen.py` (mechanisms, runs, analysis), `tests/`, `results/runs/`, `analysis.json`, FINDINGS after the gate |
| `STATUS.md` | Active work rows |

No shared-code change: `experiments/frozen_head/` is imported, not edited; the mechanisms' local training lives in
`screen.py`.

## Log

| When | What |
|---|---|
| 2026-11-30 | STATE and PROTOCOL written before any code or run. LDPM read in full from the owner's copy (`papers/`, local only). |
