# S4 premise test (feature skew): state

Package S4 of `research/cia_roadmap_v5/ROADMAP.md` (Section 3; decision 6), opened 2026-12-04 by G-S1 passing
(decision 1: pre-authorized, cap 30 GPU-h). Agent L, CUDA laptop. Branch `feature/cia-v5-premise`.

## Five bullets (written before the first code change)

- **Hypothesis.** S1's diagnostics suggest that on label-skewed partitions most client-inference signal is the label
  mix, which LSMA removes. Once clients also differ within classes (a fixed per-client feature transform), part of the
  signal lies outside the label mix; LSMA cannot remove that part, and the label-matched surrogate attacker falls
  below the real-shadow attacker.
- **Design.** CIFAR-10, label-Dirichlet 0.3 plus a fixed per-client transform (colour jitter and blur strength drawn
  once per client from the layout seed), P2's randomized-inclusion design (`R = 32`, complementary pairs). (i) Vanilla
  runs scored by the real-shadow and the label-matched surrogate attackers (the D-1 test); (ii) LSMA against global DP
  at matched accuracy. **No private randomness is shared between worlds**: each replicate has its own client and noise
  seeds, the per-client transform is part of the fixed layout (public to the design, the same in both worlds), and a
  candidate's IN and OUT trials come from different replicates.
- **Attackers and metrics.** Vanilla validation: the real-shadow attacker on vanilla must reach 0.65. The D-1 surrogate
  attacker and attackers 2a-2d for LSMA. AUC with the pair jackknife at 97.5%, TPR at 1% and 5% FPR, `d'` ratio, and
  the surrogate/real gap.
- **Rule (ROADMAP S4, verbatim).** "No pass or fail: the result bounds the paper's claim. If the surrogate attacker
  falls far below the real one, LSMA's claim is restricted to label-skew-dominated settings, and the paper says so."
  Untestable: a matched target outside a curve is not testable. Rare-class targets reported as their own row.
- **Files.** `results/cia_v2/randomized_inclusion/` data module option for the per-client transform (opt-in),
  `results/cia_v5/premise/`, `reports/cia_v5_s4_premise.md`.

## Cost projection and stop (2026-12-04)

P2's CIFAR-10 runs took about 55 min per run on the compute server's shared GPUs (`results/cia_v3/cifar10/STATE.md`).
Even at an optimistic 0.5 GPU-h per run on this laptop:

| Item | Runs | GPU-h at 0.5-0.9 |
|---|---|---|
| (i) vanilla, D-1 scoring | 32 | 16-29 |
| (ii) global DP 3 levels + LSMA 3 levels (`R = 32`) | 192 | 96-173 |

The whole package is about 112-200 GPU-h, far above 1.25 x 30 = 37.5; part (i) alone fits. **S4 stops before any GPU
run; `ESCALATION.md`.**

## Log

- 2026-12-04: opened by G-S1; projection above 1.25x the cap; escalated.
