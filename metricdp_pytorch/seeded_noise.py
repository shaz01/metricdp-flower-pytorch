"""Server noise from a dedicated generator, and diagnostics of the noise actually drawn (CIA roadmap v2, M0).

Flower's ``add_gaussian_noise_inplace`` draws from NumPy's global state, which
``seed_training(seed)`` sets, so two trajectories with the same seed draw identical noise
(research/cia_roadmap_v2/REVIEW.md Section 3). ``set_noise_seed`` gives a strategy its own
generator; strategies without one keep the global draws, so committed runs replay unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from flwr.supercore.differential_privacy import add_gaussian_noise_inplace

# Fixed coordinate blocks for the realized-noise-energy statistic: two whole-model values per
# 2-round run would make every correlation +-1; 64 blocks per round give 128 points per run.
NOISE_BLOCKS = 64


def add_gaussian_noise(arrays: Sequence[np.ndarray], std: float, rng: np.random.Generator | None) -> None:
    """Add N(0, std^2) noise in place; ``rng=None`` keeps Flower's global-state draws."""
    if rng is None:
        add_gaussian_noise_inplace(list(arrays), std)
        return
    for array in arrays:
        array += rng.normal(0.0, std, array.shape).astype(array.dtype)


def set_noise_seed(strategy, noise_seed: int) -> None:
    """Draw all of ``strategy``'s server noise from one generator seeded by ``noise_seed``.

    Strategies that already own a generator (private median, residual clipping) use it for
    every draw, so the noise seed replaces their ``seed``.
    """
    strategy.noise_rng = np.random.default_rng(int(noise_seed))
    if hasattr(strategy, "rng"):
        strategy.rng = strategy.noise_rng


def _flat(arrays: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])


def noise_diagnostics(
    aggregated: Sequence[np.ndarray],
    released: Sequence[np.ndarray],
    current: Sequence[np.ndarray],
    *,
    std: float,
) -> dict[str, float | list[float]]:
    """Released-update norm and, per block, ``||Delta_b||^2 - ||s_b||^2 - std^2 D_b``.

    ``Delta = released - current`` is what every participant sees; ``s = aggregated - current``
    is the pre-noise signal. The block statistic equals ``||xi_b||^2 - E||xi_b||^2 + 2 <s_b, xi_b>``
    (the statistic of ``research/cia_roadmap_v2/scripts/measurement_audit.py`` per block).
    """
    current_flat = _flat(current)
    delta = _flat(released) - current_flat
    signal = _flat(aggregated) - current_flat
    blocks = [float(d @ d - s @ s - std**2 * len(d))
              for d, s in zip(np.array_split(delta, NOISE_BLOCKS), np.array_split(signal, NOISE_BLOCKS), strict=True)]
    return {"dp-released-update-norm": float(np.linalg.norm(delta)), "dp-noise-energy-blocks": blocks}


class SeededNoiseMixin:
    """Attributes and the noise step shared by the server-side DP strategies."""

    noise_rng: np.random.Generator | None = None
    log_noise_diagnostics: bool = False
    canaries: "Canaries | None" = None  # CIA v5 X2 (opt-in; off in every committed run)

    def _noisy_copy(self, aggregated: list[np.ndarray], std: float) -> list[np.ndarray]:
        """Return ``aggregated`` plus noise; fills ``noise_round_diagnostics`` when logging."""
        released = [np.array(a, copy=True) for a in aggregated]
        if self.canaries is not None:
            self.canaries.insert(released, self.current_arrays.to_numpy_ndarrays(), self.num_sampled_clients)
        add_gaussian_noise(released, std, self.noise_rng)
        self.noise_round_diagnostics = (
            noise_diagnostics(aggregated, released, self.current_arrays.to_numpy_ndarrays(), std=std)
            if self.log_noise_diagnostics else {}
        )
        if self.canaries is not None:
            self.noise_round_diagnostics.update(self.canaries.cosines(released))
        return released


class Canaries:
    """CIA v5 X2: canary clients for the one-shot audit (Andrew et al. 2024), inserted server-side.

    ``observed`` canaries take part every round like clients that return ``C u_j`` (``u_j`` a fixed random unit vector
    over all float arrays, from ``seed``): the aggregate gains ``C u_j / N`` each, ``N`` the noise denominator, so each
    has a real client's sensitivity. ``unobserved`` canaries are drawn the same way and never inserted. Each round the
    cosines between every canary and the released model's change since round 1's starting model are logged.
    """

    def __init__(self, observed: int, unobserved: int, seed: int, clipping_norm: float) -> None:
        if observed < 1 or unobserved < 2:
            raise ValueError("need at least one observed and two unobserved canaries")
        self.observed, self.unobserved, self.seed, self.clipping_norm = observed, unobserved, seed, clipping_norm
        self.initial: np.ndarray | None = None
        self.directions: np.ndarray | None = None  # (observed + unobserved, D) float32, unit rows
        self.mask: list[bool] | None = None

    def _setup(self, current: list[np.ndarray]) -> None:
        if self.directions is not None:
            return
        self.mask = [np.issubdtype(np.asarray(a).dtype, np.floating) for a in current]
        self.initial = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a, m in zip(current, self.mask) if m])
        rng = np.random.default_rng([self.seed, 10])
        d = rng.standard_normal((self.observed + self.unobserved, self.initial.size), dtype=np.float32)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.directions = d

    def models(self, current: list[np.ndarray]) -> list[list[np.ndarray]]:
        """The observed canaries' submitted models ``current + C u_j`` (for metric privacy's distance, opt-in)."""
        self._setup(current)
        return [self._unflat(current, self.clipping_norm * self.directions[j]) for j in range(self.observed)]

    def _unflat(self, template: list[np.ndarray], flat: np.ndarray) -> list[np.ndarray]:
        out, start = [], 0
        for a, m in zip(template, self.mask, strict=True):
            a = np.asarray(a)
            if m:
                out.append((a + flat[start:start + a.size].reshape(a.shape)).astype(a.dtype))
                start += a.size
            else:
                out.append(np.array(a, copy=True))
        return out

    def insert(self, aggregated: list[np.ndarray], current: list[np.ndarray], denominator: int) -> None:
        self._setup(current)
        total = self.clipping_norm * self.directions[: self.observed].sum(axis=0, dtype=np.float64) / denominator
        start = 0
        for i, (a, m) in enumerate(zip(aggregated, self.mask, strict=True)):
            if m:
                aggregated[i] = a + total[start:start + a.size].reshape(a.shape).astype(a.dtype)
                start += a.size

    def cosines(self, released: list[np.ndarray]) -> dict:
        change = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a, m in zip(released, self.mask) if m])
        change -= self.initial
        norm = float(np.linalg.norm(change))
        cos = (self.directions @ change.astype(np.float32)) / max(norm, 1e-30)
        return {"canary-cos-observed": cos[: self.observed].astype(float).tolist(),
                "canary-cos-unobserved": cos[self.observed:].astype(float).tolist(),
                "canary-change-norm": norm}
