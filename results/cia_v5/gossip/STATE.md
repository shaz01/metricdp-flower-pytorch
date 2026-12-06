# V0 decentralized (gossip) analytic screen: state

Package V0 of `research/cia_roadmap_v5/ROADMAP.md` (Section 3), Agent L, CUDA laptop, zero GPU. Branch
`feature/cia-v5-gossip-screen`. Started 2026-12-04.

## Five bullets (written before the first code change)

- **Hypothesis.** In gossip training with local noise, a curious participant sees only its neighbours' models; at
  matched accuracy, a non-neighbour's best attacker might be weaker than the central-DP attacker who sees every
  global model. The roadmap's stated expectation is the opposite: near consensus the non-neighbour's view approaches
  the central model, so the advantage fades for a whole-trajectory attacker. The screen decides which holds in a model
  calibrated to our regime.
- **Design.** Analytic, no training. A linear-Gaussian model along the target's signal direction (Z1/Z3 style): `n =
  32` nodes (the EuroSAT design's active clients), `T = 50` rounds, quadratic local objectives with optima `theta_i*`
  (others' optima random with spread `tau`, unknown to the attacker), one local step of size `eta h` per round, then
  gossip with a doubly stochastic Metropolis matrix `W` (ring, 4-regular ring lattice, random 4-regular, exponential
  graph, complete), local Gaussian noise on each node's update. Central DP-FedAvg is the complete-averaging case with
  noise on the mean. The target's presence (IN) gives its node the idiosyncratic optimum `delta`; OUT gives it the
  population optimum 0 (the slot is filled by a generic client, so the graph does not change). The signal size `delta`
  is calibrated so that the central attacker's AUC equals Q1's global-DP every-round AUC at 0.740 (0.721). The noise
  of each gossip configuration is set so that the mean final squared error of the node models equals central DP's
  (matched consensus accuracy). Because the model is analytic, worlds are exact distributions; **no randomness is
  shared between worlds** (IN and OUT differ in their means only; each has its own noise distribution).
- **Attackers and metrics.** The optimal (likelihood-ratio) attacker who knows the dynamics and noise law, observing:
  central, the released global model at every round (the 51-checkpoint attacker's analogue); gossip, its own model and
  its neighbours' models at every round. `d'^2 = Dmu^T Sigma^-1 Dmu` over the stacked observations; AUC `Phi(d' /
  sqrt 2)`. Vanilla validation in the model: with no noise and no spread the attacker separates perfectly (`d'` grows
  without bound), and the complete graph reproduces central DP exactly (unit test). Reported per graph and attacker
  distance (1 = neighbour, 2, farthest); the median over targets at distance at least 2 is the gated statistic; TPR at
  1% and 5% FPR follow from `d'` for equal-variance Gaussians; `d'` ratio gossip / central.
- **Gate rule (copied from ROADMAP Section 3, V0).** "Gate G-V0: a predicted reduction of at least 0.05 AUC at matched
  accuracy, for the median candidate, under the 51-checkpoint attacker. Otherwise close with the analysis as a
  discussion point." Here "median candidate" is the median over target nodes at graph distance at least 2 from the
  attacker (the roadmap's curious non-neighbour), and G-V0 passes if any graph reaches the reduction at the calibrated
  operating point. Untestable: if no gossip configuration can match central DP's accuracy (no noise level reaches it),
  that graph is "not testable"; G-V0 is "not testable" if no graph is testable. Rare-class targets do not arise in
  this scalar model (no classes); stated in the report.
- **Files.** New: `results/cia_v5/gossip/` (this file, `screen.py`, `tests/`, `analysis.json`, `tables/*.csv`),
  `reports/cia_v5_v0_gossip.md`. Nothing else changes.

## Outcome

G-V0 **fail** under the primary setting (only the exponential graph is testable: median far AUC 1.000 against central
0.721); with homogeneous data the ring (0.507) and the ring lattice (0.621) would pass. Escalated as ambiguous
(`ESCALATION.md`); report `reports/cia_v5_v0_gossip.md`.

**Closed 2026-12-04 by owner decision 2(c)** (ROADMAP Section 10): V0 closes as a discussion point for the paper
(G-V0 fails in the heterogeneous primary setting; neighbours always exposed); no calibration of `h`.

## Deviation

- The heterogeneity term `h` in the accuracy match was added after the first run (which had none and equals the
  `h = 0` rows). Both are reported.

## Log

- 2026-12-04: worktree opened, STATE written.
- 2026-12-04: screen run (36 settings x 5 graphs), 4 tests pass; outcome fail (primary), escalated.
- 2026-12-04: closed by owner decision 2(c); full test suite passed on this branch (1,028 passed, 4 skipped).
