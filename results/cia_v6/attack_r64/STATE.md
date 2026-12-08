# A1 item 9: R = 64 on EuroSAT for the X1 "removed" rule (state)

Roadmap v6 version 1.1, Section 5 item 9 (decision 2). Agent L, CUDA laptop. Branch `feature/cia-v6-attack-r64` from master. Cap 45 GPU-h (about 42 expected).

## Five bullets (written 2026-12-08 before any run)

- **Hypothesis.** X1 at `R = 32` left the "configured protection removed" rule unresolved: attacked minus vanilla was -0.005 [-0.026, +0.016] at 2x and
  -0.005 [-0.031, +0.022] at 4x, intervals reaching below -0.02. Doubling the replicates narrows the intervals; the attack is expected to sit at vanilla, so the rule
  should be met at `R = 64` if the point estimates hold (half-width about 0.02 at 32 shrinking by about 1/sqrt(2)).
- **Design.** P3/Q1's design (`design_seed = 2`, `R = 64`). The design matrix is a prefix-stable extension (checked: `design_matrix(64, design_seed=2)[:, :32]`
  equals the 32-replicate design), so replicates 32-63 are new runs of the same design with new replicate seeds, and replicates 0-31 are the committed runs. Six configurations,
  32 new runs each (192 runs), `--checkpoint-every 1` for the attacked/unattacked metric-privacy configs as committed and as the committed twin for vanilla
  (11 checkpoints, M2's setting): attacked metric privacy 2x (`x1-mp-r2x-inf10`) and 4x (`x1-mp-r4x-inf10`), repair (a) 4x (`x1-mpclip-r4x-inf10`),
  vanilla, unattacked metric privacy 2x (`p3-mp-r2x`) and 4x (`q1-mp-r4x`). Lambda 10. **No private randomness is shared between worlds** (inherited from the design: independent
  seeds per replicate, complementary pairs inside the design).
- **Attackers and metrics.** The standard 11-checkpoint calibrated attacker (the vanilla runs have 11); the 51-round attacker reported; pair jackknife at 97.5%; attacked minus vanilla;
  TPR at low FPR; noise ratio. Reproduce first: X1's `R = 32` readings (`eurosat_analysis.json`) from the committed runs, through the same loader.
- **Rule (copied from v5 X1 STATE.md, ROADMAP v5).** "Configured protection removed" if the attacked AUC is within 0.02 of vanilla by the pair jackknife at 97.5%, read as the interval of
  (attacked - vanilla) lying above -0.02; reported, not a gate. Stop rule: decision 2 of Section 1 (a run failing 6 times, or the cost projection above 1.25x the cap = 56 GPU-h, stops and escalates).
- **Files.** `results/cia_v6/attack_r64/` (STATE, queue helpers, analysis, `results/`), `reports/cia_v6_a1_r64.md`.

## Log

- 2026-12-08: worktree opened from master 3fab9dda3. GPU is busy with A1 set 3 (`a1-pm-inf10-*`); this stage chains behind set 3 and item 6.
