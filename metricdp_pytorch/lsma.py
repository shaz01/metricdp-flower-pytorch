"""Label-stratified mean aggregation (LSMA), roadmap v5 S0 (``research/cia_roadmap_v5/lsma/DESIGN.md``).

Pure NumPy server step, shared by the frozen-head screen (S1) and the Flower strategy (``LSMAStrategy``):

1. once, the holder counts ``n_c`` (clients with at least ``s`` class-``c`` records) are released with Gaussian noise
   ``s_n`` and floored at ``m``;
2. each round every holder of class ``c`` sends one clipped class-``c`` contribution; the server releases, per class,
   ``G_c = (sum_i clip(u_ic, C) + N(0, (z C)^2 I)) / n~_c`` and combines ``sum_c pi_c G_c`` with fixed public weights.

``denominator`` (a fixed number) replaces ``n~_c`` for the S1 control arm (per-class clipping without across-client
normalization).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

HOLDER_THRESHOLD = 4  # s
COUNT_FLOOR = 4  # m
COUNT_NOISE = 2 * math.sqrt(10)  # s_n: the 10-class count release costs mu = 0.5


def holder_sets(class_counts: np.ndarray, threshold: int = HOLDER_THRESHOLD) -> np.ndarray:
    """Boolean ``(clients, classes)``: client ``i`` holds class ``c`` if it has at least ``threshold`` records."""
    return np.asarray(class_counts) >= threshold


def release_counts(holders: np.ndarray, rng: np.random.Generator, *, noise: float = COUNT_NOISE,
                   floor: float = COUNT_FLOOR) -> np.ndarray:
    """``max(floor, n_c + N(0, noise^2))`` per class, ``n_c`` the column sums of ``holders`` (participating clients)."""
    true = np.asarray(holders, dtype=float).sum(axis=0)
    return np.maximum(floor, true + rng.normal(0.0, noise, true.shape))


def clip(update: np.ndarray, bound: float) -> np.ndarray:
    norm = float(np.linalg.norm(update))
    return update if norm <= bound else update * (bound / norm)


def class_averages(contributions: Mapping[int, Sequence[np.ndarray]], counts: np.ndarray, *, clip_bound: float,
                   noise_multiplier: float, rng: np.random.Generator | None, size: int,
                   denominator: float | None = None) -> np.ndarray:
    """``(classes, size)`` noised class averages ``G_c``.

    ``contributions[c]`` lists the (unclipped) class-``c`` contributions of the clients holding ``c``; classes with no
    contribution get a zero sum (plus noise). Noise is drawn for every class in class order, whether or not it has
    holders, so the noise stream does not depend on who takes part.
    """
    classes = len(counts)
    out = np.zeros((classes, size))
    std = noise_multiplier * clip_bound
    for c in range(classes):
        total = np.zeros(size)
        for u in contributions.get(c, ()):
            total += clip(np.asarray(u, dtype=float), clip_bound)
        if std > 0:
            total += rng.normal(0.0, std, size)
        out[c] = total / (denominator if denominator is not None else counts[c])
    return out


def aggregate(contributions: Mapping[int, Sequence[np.ndarray]], counts: np.ndarray, *, clip_bound: float,
              noise_multiplier: float, rng: np.random.Generator | None, size: int,
              weights: np.ndarray | None = None, denominator: float | None = None) -> np.ndarray:
    """The released update ``sum_c pi_c G_c`` (uniform ``pi`` by default)."""
    classes = len(counts)
    pi = np.full(classes, 1.0 / classes) if weights is None else np.asarray(weights, dtype=float)
    averages = class_averages(contributions, counts, clip_bound=clip_bound, noise_multiplier=noise_multiplier,
                              rng=rng, size=size, denominator=denominator)
    return pi @ averages


def lsma_mu(classes_held: int, noise_multiplier: float, rounds: int, count_noise: float | None = COUNT_NOISE) -> float:
    """Client-level GDP ``mu`` (DESIGN.md Section 3): ``sqrt(|A|) sqrt(1 / s_n^2 + T / z^2)``.

    ``classes_held`` is ``|A_i|`` (``K`` for the worst case); ``count_noise=None`` leaves out the count release.
    ``noise_multiplier = 0`` gives ``inf``.
    """
    if noise_multiplier <= 0:
        return math.inf
    per = rounds / noise_multiplier ** 2 + (0.0 if count_noise is None else 1.0 / count_noise ** 2)
    return math.sqrt(classes_held) * math.sqrt(per)
