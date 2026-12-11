"""Message-based metric-aware server-side DP strategy for Flower."""

from collections.abc import Iterable, Sequence
from logging import INFO, WARNING

import numpy as np
from flwr.app import Array, ArrayRecord, Message, MetricRecord
from flwr.common import log
from flwr.serverapp.strategy import (
    DifferentialPrivacyServerSideFixedClipping,
    Strategy,
)
from flwr.supercore.differential_privacy import compute_stdv

from metricdp_pytorch.dp_diagnostics import (
    add_diagnostics,
    clipping_diagnostics,
    signal_to_noise_diagnostics,
)
from metricdp_pytorch.seeded_noise import SeededNoiseMixin

# Full per-round pairwise-distance/client-id lists are diagnostic-only --
# the calibration itself only ever uses their max/min/median/mean/count
# (all of which stay in the round metrics regardless of client count). But
# the raw lists grow as C(num_clients, 2), and past this threshold that
# means 8,128+ pairs x 3 lists x every round, ballooning a single run's
# JSON past GitHub's 100MB push limit (measured ~230-400MB at 256 clients /
# 120 rounds during the CIFAR-100 client-scaling experiment). Above this
# many clients, omit the raw lists and keep only the summary statistics.
MAX_CLIENTS_FOR_PAIRWISE_LOGGING = 64


def pairwise_model_distances(models: Sequence[ArrayRecord]) -> list[float]:
    """Return every pairwise mean layer-wise Euclidean distance between models.

    Order is unspecified (insertion order of the ``i < j`` pairs); callers
    that need a single summary statistic should reduce this list themselves
    (see ``maximum_pairwise_model_distance``) rather than assume an order.
    """
    if len(models) < 2:
        raise ValueError("Metric-aware calibration requires at least two client models.")

    ndarrays = [model.to_numpy_ndarrays() for model in models]
    reference_shapes = [array.shape for array in ndarrays[0]]
    for model_arrays in ndarrays[1:]:
        if [array.shape for array in model_arrays] != reference_shapes:
            raise ValueError("All client models must have matching array shapes.")

    distances: list[float] = []
    for i, model_i in enumerate(ndarrays):
        for model_j in ndarrays[i + 1 :]:
            layer_distances = [
                float(np.linalg.norm((array_i - array_j).ravel(), ord=2))
                for array_i, array_j in zip(model_i, model_j, strict=True)
            ]
            distances.append(float(np.mean(layer_distances)))

    return distances


def maximum_pairwise_model_distance(models: Sequence[ArrayRecord]) -> float:
    """Return the maximum mean layer-wise Euclidean distance between models."""
    return max(pairwise_model_distances(models))


def clipped_model(model: ArrayRecord, current: ArrayRecord, clipping_norm: float) -> ArrayRecord:
    """``current + clip(model - current, C)`` with the L2 norm over all arrays, as the server's fixed clipping."""
    if current is None:
        raise RuntimeError("distance_on_clipped needs the round's current arrays")
    base = current.to_numpy_ndarrays()
    delta = [np.asarray(m, dtype=float) - b for m, b in zip(model.to_numpy_ndarrays(), base, strict=True)]
    norm = float(np.sqrt(sum(float(np.sum(d ** 2)) for d in delta)))
    scale = min(1.0, clipping_norm / norm) if norm > 0 else 1.0
    return ArrayRecord({k: Array(np.asarray(b + scale * d)) for k, b, d in zip(model.keys(), base, delta, strict=True)})


class MetricPrivacyServerSideFixedClipping(
    SeededNoiseMixin, DifferentialPrivacyServerSideFixedClipping
):
    """Calibrate server-side Gaussian DP noise by client-model distance.

    This modern Flower wrapper follows the mechanism described in the paper:
    compute the maximum pairwise mean layer distance ``d`` and use
    ``noise_multiplier / d`` for the current round. Client updates are then
    clipped by Flower's server-side fixed-clipping wrapper before aggregation.

    The distance-aware calibration is empirical and does not, by itself,
    establish a formal metric-DP guarantee.
    """

    def __init__(
        self,
        strategy: Strategy,
        noise_multiplier: float,
        clipping_norm: float,
        num_sampled_clients: int,
        arrayrecord_key: str = "arrays",
    ) -> None:
        super().__init__(
            strategy=strategy,
            noise_multiplier=noise_multiplier,
            clipping_norm=clipping_norm,
            num_sampled_clients=num_sampled_clients,
        )
        self.arrayrecord_key = arrayrecord_key
        self.current_distance: float | None = None
        self.current_noise_stdv: float | None = None
        self.current_round_diagnostics: dict[str, float | int] = {}
        self.noise_round_diagnostics: dict[str, float | list[float]] = {}
        # CIA v5 X1 repair (a), opt-in: measure the distance between clipped client models (theta + clip(u)), so one
        # participant cannot inflate it beyond about 2C. Default off: the paper's distance on the submitted models.
        self.distance_on_clipped = False
        self.canaries_in_distance = False  # CIA v5 X2
        self.noise_denominator: int | None = None  # CIA v6 item 15, opt-in: fixed N in z C / (N d)

    def set_noise_denominator(self, denominator: int) -> None:
        """Opt-in (CIA v6 item 15): a fixed participant count in the noise standard deviation."""
        self.noise_denominator = int(denominator)

    def __repr__(self) -> str:
        """Return a concise strategy description."""
        return "Metric-aware DP Strategy (Server-Side Fixed Clipping)"

    def summary(self) -> None:
        """Log metric-aware DP settings and the wrapped strategy summary."""
        log(INFO, "\t├──> Metric-aware DP settings:")
        log(INFO, "\t│\t├── Base noise multiplier: %s", self.noise_multiplier)
        log(INFO, "\t│\t└── Clipping norm: %s", self.clipping_norm)
        self.strategy.summary()

    def aggregate_train(
        self,
        server_round: int,
        replies: Iterable[Message],
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Measure model divergence, clip, aggregate, and add calibrated noise."""
        reply_list = list(replies)

        # Let Flower's DP wrapper handle and log client errors.
        if any(reply.has_error() for reply in reply_list):
            return super().aggregate_train(server_round, reply_list)

        client_models: list[tuple[int, ArrayRecord]] = []
        for fallback_id, reply in enumerate(reply_list):
            record = reply.content.get(self.arrayrecord_key)
            if not isinstance(record, ArrayRecord):
                raise ValueError(f"Client reply is missing ArrayRecord {self.arrayrecord_key!r}.")
            metrics = next(iter(reply.content.metric_records.values()), MetricRecord())
            client_id = int(metrics.get("client-id", fallback_id))
            client_models.append((client_id, record))
        client_models.sort(key=lambda item: item[0])
        client_ids = [client_id for client_id, _ in client_models]
        models = [model for _, model in client_models]
        if self.distance_on_clipped:
            models = [clipped_model(model, self.current_arrays, self.clipping_norm) for model in models]
        if self.canaries is not None and self.canaries_in_distance:  # CIA v5 X2, Section 2 item 8 (opt-in)
            template = self.current_arrays.to_numpy_ndarrays()
            models = models + [ArrayRecord(dict(zip(self.current_arrays.keys(), [Array(np.asarray(a)) for a in m],
                                                    strict=True)))
                               for m in self.canaries.models(template)]
            client_ids = client_ids + [-1 - j for j in range(self.canaries.observed)]

        distances = pairwise_model_distances(models)
        pair_client_i = [
            client_ids[i]
            for i in range(len(client_ids))
            for _j in range(i + 1, len(client_ids))
        ]
        pair_client_j = [
            client_ids[j]
            for i in range(len(client_ids))
            for j in range(i + 1, len(client_ids))
        ]
        raw_distance = max(distances)
        distance_invalid = not np.isfinite(raw_distance) or raw_distance <= 0.0
        if distance_invalid:
            # A non-finite/non-positive distance means client models have
            # already diverged (typically from too much accumulated DP
            # noise at a high noise_multiplier) -- noise_multiplier / distance
            # is undefined in that case. Rather than raising and aborting the
            # whole run (which previously discarded every prior round's
            # history, since Strategy.start()'s Result accumulator lives
            # entirely inside the base-class call stack), fall back to the
            # last valid distance so training keeps running and a full
            # round-by-round history -- including the divergence itself --
            # survives to the result JSON for post-mortem analysis.
            fallback = (
                self.current_distance
                if self.current_distance is not None
                and np.isfinite(self.current_distance)
                and self.current_distance > 0.0
                else 1.0
            )
            log(
                WARNING,
                "aggregate_train: round %d client-model distance is "
                "non-finite/non-positive (%.6f) -- likely model divergence; "
                "falling back to %.6f for this round's noise calibration",
                server_round,
                raw_distance,
                fallback,
            )
            self.current_distance = fallback
        else:
            self.current_distance = raw_distance

        self.current_noise_stdv = None
        self.current_round_diagnostics = {}
        log(
            INFO,
            "aggregate_train: pairwise model distance -- max=%.6f mean=%.6f "
            "median=%.6f count=%d",
            raw_distance,
            float(np.mean(distances)),
            float(np.median(distances)),
            len(distances),
        )
        diagnostics = clipping_diagnostics(
            reply_list,
            current_arrays=self.current_arrays,
            clipping_norm=self.clipping_norm,
            arrayrecord_key=self.arrayrecord_key,
        )
        diagnostics.update(
            {
                "metric-dp-distance-min": float(np.min(distances)),
                "metric-dp-distance-median": float(np.median(distances)),
                "metric-dp-distance-mean": float(np.mean(distances)),
                "metric-dp-distance-count": len(distances),
                "metric-dp-distance": raw_distance,
                "metric-dp-distance-invalid": 1.0 if distance_invalid else 0.0,
            }
        )
        if len(client_ids) <= MAX_CLIENTS_FOR_PAIRWISE_LOGGING:
            diagnostics.update(
                {
                    "metric-dp-pairwise-distances": distances,
                    "metric-dp-pairwise-client-i": pair_client_i,
                    "metric-dp-pairwise-client-j": pair_client_j,
                }
            )

        try:
            aggregated_arrays, aggregated_metrics = super().aggregate_train(
                server_round, reply_list
            )
        except ZeroDivisionError:
            # Flower's own DifferentialPrivacyServerSideFixedClipping.
            # aggregate_train (flwr.supercore.differential_privacy.
            # clip_inputs_inplace) divides by a client update's L2 norm to
            # compute its clipping scale, with no guard for a zero-norm
            # update. This is reachable in practice: when calibrated noise
            # (noise_multiplier / distance) has already blown up because
            # client models converged to a small pairwise distance (the
            # non-finite/non-positive fallback above), the resulting noise
            # can be large enough that every client's next-round local
            # update becomes numerically indistinguishable from the current
            # global model -- a genuine total-divergence state, observed
            # live on metric-privacy combos (never global-dp, which doesn't
            # have this distance-dependent noise blowup). Returning None
            # for arrays keeps Strategy.start() on the previous round's
            # model (see flwr's Strategy.start(): "if agg_arrays is not
            # None: arrays = agg_arrays"), so a run survives one collapsed
            # round instead of losing every prior round's history.
            log(
                WARNING,
                "aggregate_train: round %d client updates collapsed to a "
                "zero-norm state (likely total divergence following an "
                "earlier non-finite/non-positive distance round) -- "
                "Flower's clipping code can't handle a zero-magnitude "
                "update; skipping aggregation this round and keeping the "
                "previous round's model",
                server_round,
            )
            diagnostics["metric-dp-aggregation-collapsed"] = 1.0
            return None, add_diagnostics(None, diagnostics)

        diagnostics["metric-dp-aggregation-collapsed"] = 0.0
        diagnostics.update(self.current_round_diagnostics)
        diagnostics.update(self.noise_round_diagnostics)
        if self.current_noise_stdv is not None:
            diagnostics["metric-dp-noise-stdv"] = self.current_noise_stdv
        return aggregated_arrays, add_diagnostics(aggregated_metrics, diagnostics)

    def _add_noise_to_aggregated_arrays(
        self, aggregated_arrays: ArrayRecord
    ) -> ArrayRecord:
        """Add Gaussian noise calibrated with the current model distance."""
        if self.current_distance is None:
            raise RuntimeError("Model distance was not computed before adding noise.")

        calibrated_multiplier = self.noise_multiplier / self.current_distance
        stdv = compute_stdv(
            calibrated_multiplier,
            self.clipping_norm,
            self.noise_denominator or self.num_sampled_clients,
        )
        self.current_round_diagnostics = signal_to_noise_diagnostics(
            aggregated_arrays,
            current_arrays=self.current_arrays,
            noise_stdv=stdv,
        )
        aggregated_ndarrays = self._noisy_copy(aggregated_arrays.to_numpy_ndarrays(), stdv)
        self.current_noise_stdv = stdv

        log(
            INFO,
            "aggregate_train: metric-aware noise with %.6f stdev added",
            stdv,
        )

        return ArrayRecord(
            {
                key: Array(np.asarray(value))
                for key, value in zip(
                    aggregated_arrays.keys(), aggregated_ndarrays, strict=True
                )
            }
        )
