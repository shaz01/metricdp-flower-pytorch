"""Which public data the frozen-head federation uses (CIA roadmap v6 L1). Default: EuroSAT, unchanged.

``FROZEN_HEAD_DATASET`` selects the panel for the whole process (and its workers):

- ``eurosat`` (default): the EuroSAT panel of P5, Q4 and S1; every committed result rebuilds unchanged.
- ``cifar10``: CIFAR-10 images (50,000 train records to the clients, the 10,000 test records halved into the public
  and server-test sets as EuroSAT's), the same public ResNet-18 extractor, label-Dirichlet 0.3.
- ``eurosat_rare``: EuroSAT features with the base label-Dirichlet partition altered so that two classes have few
  holders (``RARE_CLASSES``): the rare-class panel of L1 (``results/cia_v6/lsma_fixed/PROTOCOL.md`` Section 2).
"""

from __future__ import annotations

import os

import numpy as np

NAMES = ("eurosat", "cifar10", "eurosat_rare")
NAME = os.environ.get("FROZEN_HEAD_DATASET", "eurosat")
if NAME not in NAMES:
    raise ValueError(f"FROZEN_HEAD_DATASET must be one of {NAMES}, got {NAME!r}")
FEATURE_SOURCE = {"eurosat": "eurosat", "eurosat_rare": "eurosat", "cifar10": "cifar10"}[NAME]
RARE_CLASSES = {8: 2, 9: 3}  # class -> number of holders (fixed before any L1 run)


def rare_partitions(labels, base_parts, seed: int, rare: dict[int, int] | None = None):
    """Base partition with each rare class moved to its few holders.

    The holders of class ``c`` are the ``rare[c]`` clients with the most class-``c`` records in the base partition
    (ties by index). Every other client's class-``c`` records go to the holders, one holder per record drawn by
    ``default_rng([seed, c])``. All other records stay where they are.
    """
    rare = RARE_CLASSES if rare is None else rare
    y = np.asarray(labels)
    parts = [list(p) for p in base_parts]
    for c, holders_count in sorted(rare.items()):
        counts = np.array([int(np.sum(y[np.asarray(p, dtype=int)] == c)) if len(p) else 0 for p in parts])
        holders = [int(i) for i in np.lexsort((np.arange(len(parts)), -counts))[:holders_count]]
        rng = np.random.default_rng([seed, c])
        moved = []
        for i, p in enumerate(parts):
            if i in holders:
                continue
            keep = [r for r in p if y[r] != c]
            moved.extend(r for r in p if y[r] == c)
            parts[i] = keep
        for r in moved:
            parts[holders[int(rng.integers(len(holders)))]].append(r)
    return tuple(tuple(sorted(p)) for p in parts)


def partitions(labels, clients: int, alpha: float, seed: int):
    """Client index sets: the EuroSAT frontier's label-Dirichlet allocation, altered for ``eurosat_rare``."""
    from results.cia_frontier.eurosat_frontier.data import dirichlet_partitions

    base = dirichlet_partitions(tuple(labels), clients, alpha, seed)
    if NAME != "eurosat_rare":
        return base
    parts = rare_partitions(labels, base, seed)
    if min(map(len, parts)) < 10:
        raise ValueError("a client fell below 10 records after the rare-class reassignment")
    return parts


def holder_counts(labels, parts, classes: int = 10) -> np.ndarray:
    """Clients holding at least one record of each class (for the rare-class check)."""
    y = np.asarray(labels)
    return np.array([sum(int(np.any(y[np.asarray(p, dtype=int)] == c)) for p in parts) for c in range(classes)])
