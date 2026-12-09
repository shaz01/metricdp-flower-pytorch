"""Client-level DP-FedAvg on a linear softmax head over fixed features (in process, float64 NumPy).

One round from the released head ``theta``:

1. every active client runs ``local_epochs`` epochs of minibatch SGD on its mean cross-entropy,
   with batch order from ``default_rng([client_seed, client, round])``;
2. its update ``theta_local - theta`` is clipped to L2 norm ``clip``;
3. the server releases ``theta + server_lr * (sum_clipped / num_slots + xi)`` with
   ``xi ~ N(0, (noise_multiplier * clip / num_slots)^2 I)`` drawn from ``default_rng(noise_seed)``.

The denominator is the public slot count whatever the active set, and the noise std does not
depend on who takes part (roadmap v2 Section 1, decision 4). Adding or removing one client changes
the clipped sum by at most ``clip``, so one round is ``(1 / noise_multiplier)``-GDP and ``T`` rounds
are ``sqrt(T) / noise_multiplier``-GDP (``metricdp_pytorch.accounting.gdp_mu``).

Two options of roadmap v3 P5 (``results/cia_v3/formal_cia/PROTOCOL.md`` Section 4); their defaults leave the path above
unchanged:

* ``calibration="metric"``: the paper's distance calibration (``metricdp_pytorch.metricdp_strategy``), noise std
  ``(noise_multiplier / d_t) * clip / num_slots`` with ``d_t`` the maximum pairwise mean layer-wise (``W``, ``b``)
  distance between the active clients' local models ``theta + u_i`` (unclipped). No formal guarantee.
* ``sampling_rate = q < 1``: Poisson client sampling from ``default_rng(sampling_seed)``; the sampled clipped sum is
  divided by ``q * num_slots`` and the noise std is ``noise_multiplier * clip / (q * num_slots)``, so the noise does
  not depend on who was sampled (``metricdp_pytorch.subsampled_dp_strategy``; ``accounting.SubsampledGaussian``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class HeadConfig:
    rounds: int
    local_epochs: int
    local_lr: float
    batch_size: int
    clip: float
    server_lr: float
    noise_multiplier: float  # 0 = no noise
    num_slots: int

    def as_dict(self) -> dict:
        return asdict(self)


class Head:
    """Parameter vector ``[W.ravel(), b]`` of a ``(classes, dim)`` softmax head."""

    def __init__(self, classes: int, dim: int) -> None:
        self.classes, self.dim = classes, dim
        self.size = classes * dim + classes

    def unpack(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return theta[: self.classes * self.dim].reshape(self.classes, self.dim), theta[self.classes * self.dim:]

    def pack(self, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(weights, dtype=float).ravel(), np.asarray(bias, dtype=float)])

    def logits(self, theta: np.ndarray, features: np.ndarray) -> np.ndarray:
        weights, bias = self.unpack(theta)
        return features @ weights.T + bias

    def predict(self, theta: np.ndarray, features: np.ndarray) -> np.ndarray:
        return np.argmax(self.logits(theta, features), axis=1)

    def accuracy(self, theta: np.ndarray, features: np.ndarray, labels: np.ndarray) -> float:
        return float(np.mean(self.predict(theta, features) == labels))

    def loss_and_grad(self, theta: np.ndarray, features: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
        """Mean cross-entropy and its gradient."""
        logits = self.logits(theta, features)
        logits -= logits.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(logits).sum(axis=1))
        loss = float(np.mean(log_norm - logits[np.arange(len(labels)), labels]))
        probs = np.exp(logits - log_norm[:, None])
        probs[np.arange(len(labels)), labels] -= 1.0
        probs /= len(labels)
        return loss, self.pack(probs.T @ features, probs.sum(axis=0))


def local_update(head: Head, theta: np.ndarray, features: np.ndarray, labels: np.ndarray, config: HeadConfig,
                 rng: np.random.Generator) -> np.ndarray:
    """Unclipped update ``theta_local - theta`` after ``local_epochs`` of minibatch SGD."""
    local = theta.copy()
    for _ in range(config.local_epochs):
        order = rng.permutation(len(labels))
        for start in range(0, len(order), config.batch_size):
            batch = order[start:start + config.batch_size]
            _, grad = head.loss_and_grad(local, features[batch], labels[batch])
            local -= config.local_lr * grad
    return local - theta


def clip_update(update: np.ndarray, clip: float) -> np.ndarray:
    norm = float(np.linalg.norm(update))
    return update if norm <= clip else update * (clip / norm)


def layer_distance(head: Head, a: np.ndarray, b: np.ndarray) -> float:
    """Mean of the per-layer (``W``, ``b``) Euclidean distances between two flat heads."""
    return float(max_pairwise_layer_distance(head, np.stack([a, b])))


def inflation(head: Head, update: np.ndarray, lam: float, rng: np.random.Generator) -> np.ndarray:
    """CIA v5 X1: ``v`` of size ``lam sqrt(2) s`` in the mean layer-wise metric, random direction per layer."""
    size = lam * np.sqrt(2.0) * layer_distance(head, update, np.zeros_like(update))
    split = head.size - head.classes  # flat layout: W first, then b (as max_pairwise_layer_distance)
    v = np.empty_like(update)
    for part in (slice(0, split), slice(split, head.size)):
        g = rng.standard_normal(v[part].shape)
        v[part] = size * g / max(float(np.linalg.norm(g)), 1e-12)
    return v


def pairwise_layer_matrix(head: Head, models: np.ndarray) -> np.ndarray:
    """``(clients, clients)`` matrix of the mean of the per-layer Euclidean distances (as ``max_pairwise_layer_distance``)."""
    split = head.classes * head.dim
    layers = []
    for block in (models[:, :split], models[:, split:]):
        squared = np.einsum("ij,ij->i", block, block)
        layers.append(np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2.0 * (block @ block.T), 0.0)))
    return (layers[0] + layers[1]) / 2.0


def adaptive_inflation(head: Head, theta: np.ndarray, update: np.ndarray, honest_models: list, attack_models: list,
                       limit: float, rng: np.random.Generator, clip: float, on_clipped: bool) -> np.ndarray:
    """CIA v6 item 13: the inflation ``lambda v1`` with the largest ``lambda`` whose largest pairwise distance is at most
    ``limit`` times the median honest pairwise distance (bisection; ``v1`` is one random direction per round)."""
    v1 = inflation(head, update, 1.0, rng)
    honest = np.stack(honest_models)
    pair = pairwise_layer_matrix(head, honest)
    typical = float(np.median(pair[np.triu_indices(len(honest), k=1)]))

    def ratio(lam: float) -> float:
        mine = update + lam * v1
        model = theta + (clip_update(mine, clip) if on_clipped else mine)
        everything = np.vstack([honest, *(np.stack(attack_models) if attack_models else np.empty((0, honest.shape[1]))), model[None]])
        return max_pairwise_layer_distance(head, everything) / typical

    if ratio(0.0) > limit:
        return np.zeros_like(update)
    low, high = 0.0, 1.0
    while ratio(high) <= limit and high < 4096.0:
        low, high = high, high * 2.0
    for _ in range(30):
        mid = (low + high) / 2.0
        low, high = (mid, high) if ratio(mid) <= limit else (low, mid)
    return low * v1


def max_pairwise_layer_distance(head: Head, models: np.ndarray) -> float:
    """Maximum over pairs of the mean of the per-layer (``W``, ``b``) Euclidean distances, as
    ``metricdp_strategy.pairwise_model_distances``; ``models`` is ``(clients, size)``."""
    split = head.classes * head.dim
    layers = []
    for block in (models[:, :split], models[:, split:]):
        squared = np.einsum("ij,ij->i", block, block)
        gram = block @ block.T
        layers.append(np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2.0 * gram, 0.0)))
    mean = (layers[0] + layers[1]) / 2.0
    return float(mean[np.triu_indices(len(models), k=1)].max()) if len(models) > 1 else float("nan")


def run(head: Head, init: np.ndarray, clients: Sequence[tuple[np.ndarray, np.ndarray]], config: HeadConfig, *,
        client_seed: int, noise_seed: int, active: Sequence[int] | None = None,
        evaluate: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        keep_updates: bool = False, record_thetas: bool = False, calibration: str = "fixed",
        sampling_rate: float = 1.0, sampling_seed: int | None = None, adversary: dict | None = None,
        distance_on_clipped: bool = False, median: dict | None = None, round_filter: float | None = None) -> dict:
    """Run ``config.rounds`` rounds; ``clients[i] = (features, labels)`` of client ``i``'s train set.

    ``active`` lists the participating clients (default all); the denominator stays ``num_slots``.
    ``evaluate`` maps names to ``(features, labels)`` scored after every round. ``keep_updates``
    stores each round's clipped updates (``(rounds, len(active), size)``) and round-start heads
    (``(rounds, size)``) for the crowd bound. ``record_thetas`` stores the released head after every
    round (``(rounds, size)``) for attack scoring. ``calibration`` and ``sampling_rate`` are P5's options (module
    docstring); with either set, the output also has per-round ``noise_std_by_round``, and ``distance_by_round``
    (metric) or ``sampled_by_round`` (the sampled client ids, sampling).

    CIA v5 X1 options (default off; committed runs are unchanged):
    ``adversary = {"client", "lambda", "mode" ("always" | "alternate"), "seed"}``: that client submits ``theta + u + v``
    (threat model T-C), ``v`` with a random direction per layer and size ``lambda sqrt(2) s`` in the mean layer-wise
    metric, ``s`` its own update size; the server clips ``u + v`` like any update. ``distance_on_clipped``: repair (a),
    the metric distance between ``theta + clip(u)``. ``calibration="private-median"`` with ``median = {"initial",
    "minimum", "maximum", "bit_noise_std", "target", "learning_rate"}``: repair (b), the private median of A-5
    (``metricdp_pytorch.private_metric_strategy``), noise ``z C / (num_slots q_t)``.

    CIA v6 A1 items 13-14 options (default off): ``adversary["clients"]`` (a list) makes several participants inflate (collusion,
    each its own random direction); ``adversary["mode"] == "adaptive"`` with ``"limit"``: the inflating participants are computed
    after the honest ones and each sets ``lambda_t`` per round (bisection) so the ratio of the largest pairwise distance to
    the median honest pairwise distance sits at ``limit`` (oracle knowledge of the honest median; an upper bound on a stealth
    attacker). ``round_filter = k`` (metric calibration only): the server rejects a round (head unchanged) when ``d_t`` exceeds
    ``k`` times the median of all pairwise distances; ``filtered_by_round`` records the decisions.
    """
    if config.num_slots < 1 or config.clip <= 0 or config.noise_multiplier < 0:
        raise ValueError("Require num_slots >= 1, clip > 0 and noise_multiplier >= 0.")
    active = list(range(len(clients))) if active is None else list(active)
    if len(active) > config.num_slots:
        raise ValueError("More active clients than public slots.")
    if calibration not in ("fixed", "metric", "private-median") or not 0 < sampling_rate <= 1:
        raise ValueError("calibration must be 'fixed', 'metric' or 'private-median' and sampling_rate in (0, 1].")
    if (calibration == "private-median") != (median is not None):
        raise ValueError("private-median calibration needs its median parameters, and only it takes them.")
    quantile = None if median is None else float(median["initial"])
    quantile_by_round = []
    adversary_rng = None if adversary is None else np.random.default_rng([int(adversary["seed"]), 7])
    adv_clients = () if adversary is None else tuple(adversary["clients"] if "clients" in adversary else [adversary["client"]])
    adaptive = adversary is not None and adversary.get("mode") == "adaptive"
    if round_filter is not None and calibration != "metric":
        raise ValueError("round_filter is defined for the metric calibration only.")
    filtered_by_round = []
    if calibration == "metric" and sampling_rate < 1:
        raise ValueError("Metric calibration is defined for full participation only.")
    subsampled = sampling_rate < 1
    if subsampled and sampling_seed is None:
        raise ValueError("Client sampling needs its own sampling_seed (private randomness).")
    noise_rng = np.random.default_rng(noise_seed)
    sampling_rng = np.random.default_rng(sampling_seed) if subsampled else None
    denominator = sampling_rate * config.num_slots if subsampled else config.num_slots
    noise_std = config.noise_multiplier * config.clip / denominator
    theta = np.asarray(init, dtype=float).copy()
    history: dict[str, list] = {name: [] for name in (evaluate or {})}
    norms, clipped_fraction, updates, starts, released = [], [], [], [], []
    noise_by_round, distance_by_round, sampled_by_round = [], [], []
    distance = None
    for round_index in range(config.rounds):
        theta_start = theta.copy()
        total = np.zeros(head.size)
        round_norms, round_updates, local_models = [], [], []
        participants = active
        if subsampled:
            participants = [c for c, s in zip(active, sampling_rng.random(len(active)) < sampling_rate) if s]
            sampled_by_round.append(participants)
        ordered = participants
        if adaptive:  # the inflating participants see the honest models first (oracle upper bound)
            ordered = [c for c in participants if c not in adv_clients] + [c for c in participants if c in adv_clients]
        honest_models = []
        for client in ordered:
            features, labels = clients[client]
            rng = np.random.default_rng([client_seed, client, round_index])
            update = local_update(head, theta, features, labels, config, rng)
            attacking = client in adv_clients and (adversary.get("mode", "always") in ("always", "adaptive") or round_index % 2 == 0)
            if attacking and adaptive:
                update = update + adaptive_inflation(head, theta, update, honest_models, local_models, float(adversary["limit"]),
                                                     adversary_rng, config.clip, distance_on_clipped)
            elif attacking:
                update = update + inflation(head, update, float(adversary["lambda"]), adversary_rng)
            if client not in adv_clients:
                honest_models.append(theta + (clip_update(update, config.clip) if distance_on_clipped else update))
            round_norms.append(float(np.linalg.norm(update)))
            if calibration in ("metric", "private-median"):
                local_models.append(theta + (clip_update(update, config.clip) if distance_on_clipped else update))
            clipped = clip_update(update, config.clip)
            total += clipped
            if keep_updates:
                round_updates.append(clipped)
        round_std = noise_std
        if calibration == "private-median":
            # A-5: noise from q_t (fixed before this round's data), then the noisy-bit update of q.
            quantile_by_round.append(quantile)
            round_std = noise_std / quantile
            distances = [layer_distance(head, m, theta) for m in local_models]
            bits = sum(d <= quantile for d in distances)
            fraction = (bits + noise_rng.normal(0.0, float(median["bit_noise_std"]))) / config.num_slots
            quantile = float(min(max(quantile * np.exp(-float(median.get("learning_rate", 0.2))
                                                       * (fraction - float(median.get("target", 0.5)))),
                                     float(median["minimum"])), float(median["maximum"])))
        if calibration == "metric":
            raw = max_pairwise_layer_distance(head, np.stack(local_models))
            if np.isfinite(raw) and raw > 0:
                distance = raw
            elif distance is None:
                distance = 1.0  # the strategy's fallback when no valid distance was seen yet
            distance_by_round.append(raw)
            round_std = noise_std / distance
            if round_filter is not None:
                pair = pairwise_layer_matrix(head, np.stack(local_models))
                typical = float(np.median(pair[np.triu_indices(len(local_models), k=1)])) if len(local_models) > 1 else float("nan")
                reject = bool(np.isfinite(raw) and typical > 0 and raw > round_filter * typical)
                filtered_by_round.append(reject)
                if reject:  # the server discards the round: head unchanged, nothing released
                    noise_by_round.append(float("nan"))
                    if record_thetas:
                        released.append(theta.copy())
                    norms.append(float(np.median(round_norms)) if round_norms else float("nan"))
                    clipped_fraction.append(float(np.mean(np.asarray(round_norms) > config.clip)) if round_norms else float("nan"))
                    for name, (features, labels) in (evaluate or {}).items():
                        history[name].append(head.accuracy(theta, features, labels))
                    continue
        noise = noise_rng.normal(0.0, round_std, head.size) if round_std > 0 else np.zeros(head.size)
        noise_by_round.append(round_std)
        theta = theta + config.server_lr * (total / denominator + noise)
        if record_thetas:
            released.append(theta.copy())
        norms.append(float(np.median(round_norms)) if round_norms else float("nan"))
        clipped_fraction.append(float(np.mean(np.asarray(round_norms) > config.clip)) if round_norms else float("nan"))
        if keep_updates:
            updates.append(np.stack(round_updates))
            starts.append(theta_start)
        for name, (features, labels) in (evaluate or {}).items():
            history[name].append(head.accuracy(theta, features, labels))
    out = {"theta": theta, "accuracy": history, "median_update_norm": norms, "clipped_fraction": clipped_fraction,
           "noise_std": noise_std}
    if calibration in ("metric", "private-median") or subsampled:
        out["noise_std_by_round"] = noise_by_round
    if calibration == "private-median":
        out["quantile_by_round"] = quantile_by_round
    if calibration == "metric":
        out["distance_by_round"] = distance_by_round
    if round_filter is not None:
        out["filtered_by_round"] = filtered_by_round
    if subsampled:
        out["sampled_by_round"] = sampled_by_round
    if record_thetas:
        out["thetas"] = np.stack(released)
    if keep_updates:
        out["updates"] = np.stack(updates)
        out["round_start_theta"] = np.stack(starts)
    return out
