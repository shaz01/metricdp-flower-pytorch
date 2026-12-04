# CIA roadmap v5, V0: analytic gossip screen

Agent L, CUDA laptop, 2026-12-04. Branch `feature/cia-v5-gossip-screen`. Code `results/cia_v5/gossip/screen.py`,
numbers `results/cia_v5/gossip/analysis.json` and `results/cia_v5/gossip/tables/gossip_screen.csv`, state and the five
bullets in `results/cia_v5/gossip/STATE.md`. Zero GPU. Every number below comes from `analysis.json`.

## Question

Gossip training with local noise against a curious participant: at matched accuracy, is the median target at graph
distance at least 2 at least 0.05 AUC less exposed than under central global DP with an every-round attacker (G-V0)?

## Model

A linear-Gaussian model along the target's signal direction (`STATE.md`): `n = 32` nodes, `T = 50` rounds, one local
step of size `a` towards the node's optimum, local Gaussian noise, Metropolis gossip. Central global DP is complete
averaging with noise on the mean. The attacker (node 0) is the optimal likelihood-ratio attacker on its own and its
neighbours' models at every round. The target's signal `delta` is calibrated so that the central attacker's AUC equals
Q1's global-DP every-round AUC at accuracy 0.740 (**0.721**). Gossip's local noise is set to match central DP's mean
final squared model error, including a data-heterogeneity term: every node's optimum has spread `h delta` (`h` =
heterogeneity ratio), so a slowly mixing graph pays in accuracy. A graph that cannot reach central DP's accuracy at any
noise level is "not testable". Checked by four unit tests: Metropolis matrices are doubly stochastic; the complete graph
reproduces central DP exactly (matched noise `sqrt(n)` times central, AUC 0.700 at the 0.700 calibration); `d'` is linear
in `delta`; the covariance recursion equals the direct sum.

Graphs: ring (degree 2), ring lattice (degree 4), random 4-regular, exponential (degree 9), complete. Sensitivity: step
`a` in {0.1, 0.2, 0.4}; attacker-unknown spread of the others' optima `tau / delta` in {0, 0.1}; heterogeneity `h` in
{1, 0.5, 0}. Primary: `a = 0.2`, `tau = 0`, `h = 1`.

## Results

Median AUC of targets at distance >= 2 (central: 0.721). "nt" = not testable (cannot match central accuracy).

| `a`, `tau/delta` | `h` | ring 2 | ring lattice 4 | random 4-regular | exponential 9 |
|---|---|---|---|---|---|
| 0.2, 0 (primary) | 1 | nt | nt | nt | **1.000** |
| 0.2, 0 | 0.5 | nt | nt | 1.000 | 0.999 |
| 0.2, 0 | 0 | **0.507** | **0.621** | 0.848 | 0.997 |
| 0.1, 0 | 1 / 0.5 / 0 | nt / nt / 0.533 | nt / nt / 0.715 | nt / 0.988 / 0.861 | 1.000 / 0.995 / 0.992 |
| 0.4, 0 | 1 / 0.5 / 0 | nt / nt / 0.500 | nt / nt / 0.533 | nt / 1.000 / 0.774 | nt / 1.000 / 0.999 |
| 0.2, 0.1 | 1 / 0.5 / 0 | nt / nt / 0.505 | nt / nt / 0.596 | nt / nt / 0.797 | 1.000 / 0.998 / 0.996 |

Neighbours (distance 1) are near-perfectly exposed in every testable case (median AUC 0.99-1.00): a neighbour sees the
target node's own noisy model every round.

**Gate under the primary setting: fail.** The only testable graph (exponential) raises the median far target's AUC
from 0.721 to 1.000 (reduction -0.279). The same holds wherever a graph is testable with heterogeneous data (`h` 0.5 or
1): matched accuracy requires fast mixing, fast mixing lets the per-node noise drop below the central equivalent
(0.09-0.77 of it), and the attacker's view of nearby models then carries far more signal than the noised global model.

**With homogeneous data (`h = 0`) the gate would pass** on the ring (0.507, reduction 0.214) and the ring lattice
(0.621, reduction 0.100): slow mixing costs nothing in accuracy there, and distance plus local noise attenuate the
signal. That setting is unrealistic for our regime (label-Dirichlet 0.3 clients have very different optima), but the
model has no calibrated value of `h`.

## Conclusions

- Under heterogeneous data, gossip with local noise exposes clients more than central DP at matched accuracy, for
  neighbours always and for distant targets too. This matches the roadmap's stated expectation (the advantage fades for
  a whole-trajectory attacker).
- The only setting where G-V0 passes is homogeneous data on slowly mixing graphs, and there only for non-neighbours;
  neighbours are fully exposed.
- **Outcome: fail under the primary setting, escalated as ambiguous** (`results/cia_v5/gossip/ESCALATION.md`): the
  heterogeneity scale `h` decides the result and is not calibrated. Recommended reading: close V0 as a discussion point
  for the paper (the result in the heterogeneous regime matches our data).

## Caveats

- Scalar linear-Gaussian model: one signal direction, quadratic objectives, one local step. A model, not a measurement.
- The heterogeneity choice `h = 1` (spread of client optima equal to the target's idiosyncratic signal) was added after
  a first run without it; both are reported above. The first run's result equals the `h = 0` rows.
- No rare-class targets: the model has no classes.
