# L1 LSMA on fixed features: state

Package L1 of `research/cia_roadmap_v6/ROADMAP.md` (Section 2), Agent L, CUDA laptop, CPU only. Branch
`feature/cia-v6-lsma-fixed`. Started 2026-12-06. Builds on S1 (`results/cia_v5/lsma/`, `PROTOCOL.md` there stays the
template; `reports/cia_v5_s1_lsma_head.md`). Protocol with the frozen choices: `PROTOCOL.md` in this folder.

## Five bullets (written before the first code change)

- **Hypothesis.** S1's gain at accuracy 0.843 (LSMA -0.101 [-0.136, -0.065] against global DP) holds on a second
  dataset (CIFAR-10 head on public pretrained features, label-Dirichlet 0.3, 48 slots), and also on a partition where
  some classes have at most 3 holders (the "rare-class panel"), where LSMA predicts a residual channel (removing a sole
  holder changes a class average a lot, or empties it). LSMA's formal `mu` at the same noise is larger than global DP's
  (S1: 6.34 against 2 at `mu = 2`); L1 reports what that costs at matched accuracy, per panel, and the floor's effect.
- **Design.** S1's frozen-head regime and replicate design (`R = 64`: P5's block 1 plus a second balanced
  complementary-pair block; 48 slots, 32 candidates incl. the top 5, 32 active clients per run, `T = 10` rounds, batch
  32, 20 public images), applied to two new panels, one run per (arm, level, replicate); arms `gdp`, `mp`, `pn`, `la`,
  `lsma`, `ctrl` (LDPM and the median filter stay out: reported-only in S1) at `mu` 0.5, 1, 2, 4 and `free`.
  Panel C: CIFAR-10 (50,000 train records to the clients, the 10,000 test records halved into public and server test, as
  EuroSAT's). Panel R: EuroSAT features with a partition in which two classes have 2 and 3 holders (PROTOCOL.md).
  Layout 42 (evaluation), 43 (tuning). **No private randomness is shared between worlds**: every replicate draws its
  client, noise, count-release and mechanism streams from `SeedSequence([design seed, replicate, ...])` (S1's `design()`,
  `replicate_seeds()`, `mechanism_rng()`, unchanged); IN and OUT trials of a candidate come from different replicates,
  complementary pairs differ only in which candidates take part.
- **Attackers and metrics.** As S1: the strongest of the four (2a class-resolved, 2b label-mix surrogate, 2c
  sample-size, 2d standard calibrated on all checkpoints), the same on both arms of a comparison; vanilla check (2d on
  `gdp-free`) at least 0.65, else "attacker blind" for that panel (stop that panel, `ESCALATION.md`). Metrics: AUC with
  the pair jackknife at 97.5% (gated; two-way bootstrap alongside), TPR at 1% and 5% FPR, `d'` ratio (reference AUC at
  least 0.55), lowest-client and per-class accuracy at the targets, and LSMA's formal `mu` (worst case `K = 10`
  classes with the count release and the holder-count floor `m = 4`, and the actual per-client `mu` for the rare-class
  holders) next to global DP's at matched accuracy. Reproduce first: the refactored pipeline on EuroSAT reproduces
  P5's global DP `mu = 2` AUC 0.639 and Q4's PN row to 3 decimals, and S1's committed block-1 LSMA runs within 1e-4.
- **Gate rule (copied from ROADMAP Section 2, L1).** "Gate G-L1 (as G-S1, fixed in the protocol before any run): LSMA
  at least 0.05 below global DP and metric privacy and at least 0.03 below PN and the control at one accuracy target
  per panel, intervals below 0; rare-class row reported apart. Untestable targets are named, not folded." Outcome rules:
  "Pass on CIFAR-10 and the rare-class panel: LSMA is a fixed-feature defense with a stated formal cost, and a second
  paper is possible. Fail on either: the report says which, and LSMA stays a single-panel result." Reading, as in G-S1
  (PROTOCOL.md Section 5): the 0.05 conditions need their 97.5% interval below 0, the 0.03 conditions are read on the
  point estimate with the interval reported; one testable target per panel suffices; a target outside any compared
  arm's accuracy curve is named "not testable" there and cannot pass; a panel with no testable target is "not
  testable" (`ESCALATION.md`, stop for that panel).
- **Files.** Changed, defaults unchanged (EuroSAT results rebuild identically): `experiments/frozen_head/features.py`,
  `data.py`, `runner.py`, `audit.py` (a dataset selected by `FROZEN_HEAD_DATASET`, default `eurosat`) and
  `results/cia_v5/lsma/screen.py` (dataset-aware paths and constants). New: `results/cia_v6/lsma_fixed/` (this file,
  `PROTOCOL.md`, `tuning_*.json`, `analysis_*.json`, `results/`, `tests/`, `tables/`), `reports/cia_v6_l1_lsma_fixed.md`.

## Log

- 2026-12-06: worktree opened, STATE written.
- 2026-12-06: reproduction passed (`reproduction_eurosat.json`): P5 0.639, Q4's PN row, and 24 fresh runs of the refactored pipeline match S1's committed block-1 runs (shadow-loss difference 0.0, accuracy gap 0). EuroSAT train features extracted (fingerprint 30ee5d88...); CIFAR-10 extraction running.
