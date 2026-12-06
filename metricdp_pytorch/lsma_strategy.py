"""Flower strategy for label-stratified mean aggregation (LSMA; ``research/cia_roadmap_v5/lsma/DESIGN.md``).

Client protocol: a train reply carries, besides the usual ``"arrays"`` record, one ``ArrayRecord`` per held class,
named ``lsma-class-<c>``, holding the client's class-``c`` local model (same keys and shapes as the global model).
The server turns each into a delta from the current global model, clips it to ``clipping_norm`` (L2 over all arrays),
and applies ``metricdp_pytorch.lsma``'s server step with the once-released holder counts given at construction.

Not used by any committed manifest; built by ``make_strategy(..., privacy="lsma")`` only (default off).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp.strategy import FedAvg

from metricdp_pytorch import lsma

CLASS_RECORD_PREFIX = "lsma-class-"


def class_record_name(c: int) -> str:
    return f"{CLASS_RECORD_PREFIX}{c}"


class LSMAStrategy(FedAvg):
    """FedAvg's client selection and evaluation, with LSMA's per-class server step for training."""

    def __init__(self, *, released_counts: np.ndarray, noise_multiplier: float, clipping_norm: float,
                 seed: int | None = None, class_weights: np.ndarray | None = None,
                 denominator: float | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.released_counts = np.asarray(released_counts, dtype=float)
        if (self.released_counts <= 0).any():
            raise ValueError("released counts must be positive (floored)")
        self.noise_multiplier, self.clipping_norm = float(noise_multiplier), float(clipping_norm)
        self.class_weights = class_weights
        self.denominator = denominator
        self.rng = np.random.default_rng(seed)
        self.current_arrays: ArrayRecord | None = None

    def __repr__(self) -> str:
        return "Label-stratified mean aggregation (LSMA)"

    def configure_train(self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid) -> Iterable[Message]:
        self.current_arrays = arrays
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round: int, replies: Iterable[Message]
                        ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        if self.current_arrays is None:
            raise RuntimeError("configure_train must run before aggregate_train")
        keys = list(self.current_arrays.keys())
        current = self.current_arrays.to_numpy_ndarrays()
        shapes = [a.shape for a in current]
        flat_current = np.concatenate([a.ravel() for a in current])
        classes = len(self.released_counts)
        contributions: dict[int, list[np.ndarray]] = {}
        replies = [r for r in replies if not r.has_error()]
        for reply in replies:
            for c in range(classes):
                record = reply.content.get(class_record_name(c))
                if isinstance(record, ArrayRecord):
                    local = np.concatenate([a.ravel() for a in record.to_numpy_ndarrays()])
                    contributions.setdefault(c, []).append(local - flat_current)
        update = lsma.aggregate(contributions, self.released_counts, clip_bound=self.clipping_norm,
                                noise_multiplier=self.noise_multiplier, rng=self.rng, size=flat_current.size,
                                weights=self.class_weights, denominator=self.denominator)
        released, start = [], 0
        for shape in shapes:
            n = int(np.prod(shape))
            released.append((flat_current[start:start + n] + update[start:start + n]).reshape(shape))
            start += n
        arrays = ArrayRecord({k: Array(np.asarray(v)) for k, v in zip(keys, released, strict=True)})
        client_ids = sorted(int(next(iter(r.content.metric_records.values()), MetricRecord()).get("client-id", -1))
                            for r in replies)
        metrics = MetricRecord({"lsma-clients": len(replies), "client-ids": client_ids,
                                "lsma-contributions": int(sum(len(v) for v in contributions.values())),
                                "lsma-noise-stdv": self.noise_multiplier * self.clipping_norm})
        return arrays, metrics
