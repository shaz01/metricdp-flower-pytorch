# A1 attack paper, cut-down set: state

Package A1 of `research/cia_roadmap_v6/ROADMAP.md` (Section 2; owner decision 1 of Section 10 pre-authorizes the GPU
runs within the cap of 80 GPU-h; Section 1 decisions 5-6). Agent L, CUDA laptop. Branch `feature/cia-v6-attack`.
Started 2026-12-06. Threat model T-C throughout: results stand apart from every passive gate.

## Five bullets (written before the first run)

- **Hypothesis.** Metric privacy's noise is `z C / (n_t d_t)` with `d_t` the largest pairwise model distance, so one
  participant that inflates its submission lowers everyone's noise. v5 X1 showed this on the head and on EuroSAT at
  `lambda = 10` (noise cut to 15-18%, AUC 0.719 against vanilla 0.723). A1 asks (1) whether the same holds in the
  original paper's 3-client Alzheimer setting, (2) whether it survives a stealth limit (`d_t <= 3x` the honest median
  pairwise distance, decision 6), also when inflating in alternate rounds, and (3) whether the private-median repair (b)
  holds on the CNN.
- **Design.** All three sets pair the attacked runs with committed unattacked runs on the same seeds. No private
  randomness is shared between worlds: set 1 draws each world's client and noise seed from
  `SeedSequence([design_seed, pair, world])` (P1's rule); sets 2-3 give every replicate its own streams and the
  attacker its own direction stream `default_rng([client_seed, slot, round, 7])` (X1's rule), so a candidate's IN and
  OUT trials come from different replicates.
  - Set 1 (3-client Alzheimer, P1's design, `results/cia_v3/infra/paper_runner.py`, design seed 1, 20 pairs, 20 rounds):
    client 0 (a non-target client, present in both worlds; the OUT world has clients 0 and 1) inflates with
    `lambda = 10` every round. Four configs: `mpinf-z0.01`, `mpinf-z0.024`, `mpclipinf-z0.01`, `mpclipinf-z0.024`
    (repair (a): `d_t` on clipped models), 40 runs each, 160 runs. Unattacked references (committed, same seeds):
    P1's `vanilla`, `gdp-z0.01`, `mp-z0.01`, `gdp-z0.024`, `mp-z0.024`. The paper's `z = 0.01` and `z_acc = 0.024`.
    Estimate about 0.064 run-hours per world (P1), so about 10 GPU-h (cap 28).
  - Set 2 (stealth, EuroSAT, P3's design: `design_seed = 2`, `R = 32`, 32 replicates, `--checkpoint-every 1`):
    metric privacy 2x and 4x (noise ratios 0.003092, 0.006184), attacker as X1 (slot 0). Stealth `lambda_s` chosen
    before the main runs by a pilot on replicate 0 at 2x, `lambda` in {2, 2.5, 3, 3.5}: the largest value whose
    per-round `d_t` / (median pairwise distance among honest clients) has a maximum at most 2.8 over all 50 rounds (a
    7% margin under the limit of 3; pilot runs are used for distances only and never for AUC). Configs `a1-stealth-r2x`,
    `a1-stealth-r4x` (every round at `lambda_s`) and `a1-stealthalt-r2x`, `a1-stealthalt-r4x` (odd rounds at the same
    `lambda_s`), 128 runs, about 28 GPU-h (cap 32). The per-round ratio is logged from the committed pairwise-distance
    diagnostics and reported per run (share of rounds at most 3, maximum).
  - Set 3 (repair (b), EuroSAT, same design): `--privacy private-median` (public bounds 0.3 in [0.03, 1.0], the
    runner's EuroSAT profile) attacked at `lambda = 10` every round, 2x and 4x, configs `a1-pm-inf10-r2x`,
    `a1-pm-inf10-r4x`, 64 runs, about 14 GPU-h (cap 16). Attacked only (roadmap).
- **Attackers and metrics.** The attacker is the T-C participant of X1 (inflation) that also runs the standard calibrated
  attacker (shadow losses, leave-one-replicate-out; set 1: P1's calibrated attacker over the 40 trajectories and the
  paper's own pooled statistic per pair). Vanilla validation: M2's vanilla runs reach 0.723 on EuroSAT (at least 0.65);
  in set 1 P1's calibrated vanilla attacker reaches only 0.637 [0.474, 0.801] (a 20-pair, 3-client design), so set 1's
  vanilla reference is weak by construction and is reported as such. Metrics: AUC with the pair jackknife (97.5% on
  EuroSAT; 95% and 97.5% in set 1, one target), TPR at 1% and 5% FPR, accuracy, mean noise std against the unattacked
  runs, and `d'` ratios only where the reference AUC is at least 0.55. Reproduce first: P3's metric privacy 1x AUC
  0.706 and X1's attacked EuroSAT numbers (AUC 0.719 at 2x); set 1 reproduces P1's calibrated AUCs.
- **Rule (copied from ROADMAP Section 2, A1).** "Outcome reading (fixed now, reported not gated): "configured
  protection removed" if attacked minus vanilla AUC lies above -0.02 by the pair jackknife at 97.5%; stealth succeeds if
  it holds at the 3x limit." Reading notes fixed now: (a) in set 1 unattacked metric privacy is already above vanilla
  (P1: 1.000 and 0.985 against 0.637), so the rule is vacuously met and is reported as "ceiling: not informative"; the
  informative set-1 outcomes are the noise cut and the accuracy at the configured `z`, plus the paper's pooled statistic
  against its 0.493; (b) in set 2, stealth "holds at the 3x limit" only if the compliance rule above is met in the main
  runs (every run's share of rounds at most 3x is reported; a run with more than 5% of rounds above 3x is listed); (c) an
  untestable configuration (runs diverge, or the attacker is blind on vanilla) is reported as such. Stop conditions:
  attacker blind, a set projecting above 1.25x its cap (set 1 35, set 2 40, set 3 20; total 80 GPU-h), or an ambiguous
  protocol question: `ESCALATION.md`.
- **Files.** Changed, defaults off: `results/cia_v3/infra/paper_runner.py` (inflation and repair (a) options, manifests
  of existing runs unchanged) and its test. New: this file, `results/cia_v6/attack/` (runners, analysis, `tables/`,
  `tests/`), `reports/cia_v6_a1_attack.md`; and the draft `research/cia_attack_paper_draft/` on
  `docs/cia-attack-paper-draft`. Run outputs: set 1 in `results/cia_v6/attack/paper_setting/`, sets 2-3 in
  `results/cia_v6/attack/results/`. No change to the strategy or the client.

## Log

- 2026-12-06: worktree opened; inflation options added to the 3-client runner (9 tests pass); 3-round smoke run of the
  attacked 3-client setting works (distance 22 against 2 unattacked pair distances; diagnostics logged).

## Log 2026-12-07: stealth pilot result and a recorded deviation

Pilot (replicate 0, metric privacy 2x, 50 rounds; `stealth_lambda.json`): maximum d_t / honest median is 2.88 (lambda 2), 3.36 (2.5), 3.84 (3), 4.34
(3.5); the share of rounds within the decision-6 limit of 3 is 1.00, 0.36, 0, 0. My own pre-set margin (maximum <= 2.8) is met by none, so the
script escalated. Decision 6 itself (d_t <= 3x the honest median) is met in every pilot round only by lambda = 2. **Deviation:** I use lambda = 2, the
smallest tested and the only value inside decision 6's limit, and drop the 2.8 margin (an own buffer, not a roadmap rule). Other replicates may
exceed 3 in some rounds; the report states the per-run compliance share (`stealth.compliance`) and does not call the attack stealthy where it is below 1.
Gate rules and attackers are unchanged. See ESCALATION.md.

## Log 2026-12-08: version 1.1 item 6 (canary audit under attack), written before any run

- **Hypothesis.** The attacker's dispersion inflation (lambda = 10) lowers the noise actually deployed, so X2's one-shot canary estimator should measure a larger empirical `mu` than
  on the unattacked twin runs; with canaries kept out of `d_t` (X2's default) the estimator sees the attacked noise level.
- **Design.** X2's design and tooling (P3 EuroSAT design, `design_seed = 2`, 48 slots, 32 active; `k = 100` observed and 200 unobserved canaries, canary seed fixed and public, independent of
  training and noise streams; no private randomness shared between worlds): metric privacy at 1x and 2x with the lambda = 10 attacker (always) and canaries excluded from `d_t`,
  replicates 0-2 (the three seeds), `--checkpoint-every 50`; configs `a1-canary-inf-r1x`, `a1-canary-inf-r2x` (6 runs, about 1 GPU-h). Reference: X2's committed unattacked runs
  (`x2-mp-r1x`, `x2-mp-r2x`, same seeds; and global DP at the same levels).
- **Attackers and metrics.** X2's all-iterates estimator and final-model estimate, `mu_hat` and epsilon at `delta = 1e-5`, accuracy; validation first: X2's analysis reproduces its committed unattacked numbers.
- **Rule.** Reported, no gate (as X2): empirical `mu` with and without the attack, and the ratio. Cap 6 GPU-h for items 6 and 7 together.
- **Files.** `results/cia_v6/attack/canary_under_attack.py` (analysis), run data `results/cia_v6/attack/results/`, report section in `reports/cia_v6_a1_attack.md`.

## Log 2026-12-08: version 1.1 item 5 (lambda dose-response on the head, CPU), written before any run

- **Hypothesis.** On the frozen head the noise cut grows with lambda (X1: lambda 10 cuts the noise about 4-5 times and lifts the mu = 2 AUC from 0.631 to 0.810); the dose-response is
  monotone and saturating, and the stealth-limit lambda (about 2) buys a fraction of it.
- **Design.** P5's design exactly as X1's head stage (`results/cia_v5/dispersion_inflation/head.py`: 48 clients, 32 replicates, complementary pairs, P5 seeds), metric privacy at mu 2 and 4,
  arms `mpinf` (always) and `mpalt` (alternate rounds), lambda in {2, 5, 20} new plus X1's lambda 10 (committed), 384 new runs. Seeds are the committed replicate seeds; the attacker's
  direction seed is derived from the replicate's client seed, so no randomness is shared between worlds beyond the design's. Output `results/cia_v6/attack/dose_response/<lambda>/`.
- **Attackers and metrics.** The same calibrated shadow-loss attacker; AUC with pair jackknife 97.5%; noise std and mean `d_t` ratio against unattacked metric privacy; the 3x line is where the mean
  `d_t` ratio exceeds 3 (the stealth limit's proxy on the head, where the honest median is not logged). Reproduction first: X1's head numbers (P5's `gdp-mu2` 0.639, unattacked `mp-mu2` 0.631, `mpinf-mu2` 0.810).
- **Rule.** Reported, no gate.
- **Files.** `results/cia_v6/attack/dose_response.py`, `results/cia_v6/attack/dose_response/`, `results/cia_v6/attack/dose_response_analysis.json`, tables, report section.

## Log 2026-12-08: version 1.1 item 7 (small-federation head screen, CPU), written before any run

- **Hypothesis.** The cross-silo question C1-0 could not measure (does metric privacy leak like global DP in a federation of 3-6 organizations?) is measurable on the frozen head, where the loss attacker is not saturated
  and 256 complementary pairs are affordable. Expected: metric privacy equals global DP at matched accuracy (A-3), with the noise-level channel (A-4) visible at this size.
- **Design.** EuroSAT frozen head (ResNet-18 ImageNet features, as P5/S1), **6 clients: 5 candidates plus one always-active background client; fixed public denominator N = 6** (so the noise-level channel is metric
  privacy's own and the active count is not revealed by the denominator). Dirichlet 0.3 layout seed 42 (B4's evaluation layout seed), 10 rounds, B4's public hyperparameter selection at 48 clients (`formal_cia.selection`) with the clip
  base recomputed on the public tuning layout for 6 clients (`runner.base_clip(6, ...)`), 20 public images. R = 512 replicates = 256 complementary pairs over the 5 candidates
  (each candidate IN in exactly half; the background client always in; design seed 20261208); global DP and metric privacy at nominal mu 0.5, 1, 2, 4 plus vanilla: 9 configurations x 512 = 4,608 runs (about 2 s each).
  **No private randomness is shared between worlds**: a candidate's IN and OUT trials come from different replicates with independent client and noise seeds (`SeedSequence([design seed, replicate])`).
- **Attackers and metrics.** The calibrated shadow-loss attacker (10% of each candidate's training records as its shadow set, as audit.panel) over the 11 released heads; AUC with the pair jackknife at 97.5%;
  matched-accuracy difference (metric privacy minus global DP) with `formal_cia.matched` at two targets fixed from global DP's accuracy curve only (its accuracies at mu 2 and mu 1, computed before any attack score); `d'` ratio where the reference AUC is at least 0.55; the equivalence reading at +-0.03.
- **Gate rule (fixed before any run, from DESIGN.md Section 6).** Vanilla attacker AUC at least 0.65, else "attacker blind, stop"; reference AUC at the target at most 0.95, else "saturated, not testable"; metric privacy minus global DP at matched accuracy by the 97.5% pair jackknife; equivalence if the interval lies in +-0.03.
- **Files.** `results/cia_v6/attack/small_head.py`, `results/cia_v6/attack/small_head/` (runs), `small_head_analysis.json`, tests, report section.
- 2026-12-08, amendment 1 to item 7 (before any attack score beyond the vanilla gate check, which passed: vanilla AUC 0.939 [0.927, 0.951]): global DP's mean final accuracy on this panel is
  0.130, 0.172, 0.251 and 0.426 at nominal mu 0.5, 1, 2 and 4 (vanilla 0.912), because the fixed denominator N = 6 with 2-5 active clients makes formal noise expensive; matched accuracy needs levels that
  reach the accuracy range between 0.43 and 0.91. Added levels mu 8, 16, 32, 64 for both mechanisms (levels above 8 reuse B4's mu = 8 selection), 4,096 more runs; the targets are then fixed from global DP's
  accuracy curve only: the accuracy at mu 8 and at mu 16. Gate unchanged.
- 2026-12-08, amendment 2 to item 7 (after the passive analysis `small_head_analysis.json`, before any attacked run): the attack itself is run on the same panel so the small-federation evidence is an attack result and not
  only a baseline. The background client (client 5, always active, present in both worlds) is the T-C attacker; metric privacy at nominal mu 4, 8, 16 with lambda 2 (stealth-sized) and lambda 10, inflating every round, 512 replicates
  each: 3,072 runs. Metrics: AUC, noise ratio and attacked minus the unattacked metric-privacy twin (pair jackknife 97.5%) at the same level, with accuracy. Reported, no gate. The attacked runs share replicate seeds with their twins
  (same design, same seeds), so the attack is the only difference.
