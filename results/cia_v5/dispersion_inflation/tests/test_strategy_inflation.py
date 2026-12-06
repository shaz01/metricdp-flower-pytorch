"""X1-0 item 1: one inflated client model against the Flower metric privacy strategy."""

import numpy as np
import pytest
from flwr.app import Array, ArrayRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg

from metricdp_pytorch.metricdp_strategy import MetricPrivacyServerSideFixedClipping, maximum_pairwise_model_distance

CLIP, HONEST = 1.0, 6


def record(theta):
    return ArrayRecord({"w": Array(np.asarray(theta[:4]).reshape(2, 2)), "b": Array(np.asarray(theta[4:]))})


def flat(arrays):
    return np.concatenate([arrays["w"].numpy().ravel(), arrays["b"].numpy().ravel()])


def run_round(theta, submitted, z):
    strategy = MetricPrivacyServerSideFixedClipping(strategy=FedAvg(), noise_multiplier=z, clipping_norm=CLIP,
                                                    num_sampled_clients=len(submitted))
    strategy.current_arrays = record(theta)
    replies = []
    for node, model in enumerate(submitted, start=1):
        request = Message(content=RecordDict(), message_type="train", dst_node_id=node)
        content = RecordDict({"arrays": record(model),
                              "metrics": MetricRecord({"num-examples": 1, "client-id": node - 1})})
        replies.append(Message(content=content, reply_to=request))
    arrays, _ = strategy.aggregate_train(1, replies)
    return strategy, flat(arrays)


def clip(u):
    return u * min(1.0, CLIP / np.linalg.norm(u))


@pytest.mark.parametrize("lam", [5.0, 50.0])
def test_inflated_model_scales_noise_by_distance_ratio_and_moves_only_its_own_clipped_update(lam):
    rng = np.random.default_rng(0)
    theta = rng.normal(size=6)
    updates = [0.1 * rng.normal(size=6) for _ in range(HONEST + 1)]
    honest_models = [theta + u for u in updates]
    direction = rng.normal(size=6)
    pair = [np.linalg.norm(a - b) for i, a in enumerate(updates) for b in updates[i + 1:]]
    inflated_update = lam * float(np.median(pair)) * direction / np.linalg.norm(direction)
    attacked_models = honest_models[:-1] + [theta + inflated_update]

    d_honest = maximum_pairwise_model_distance([record(m) for m in honest_models])
    d_inflated = maximum_pairwise_model_distance([record(m) for m in attacked_models])
    assert d_inflated > d_honest

    z = 0.3
    honest, _ = run_round(theta, honest_models, z)
    attacked, _ = run_round(theta, attacked_models, z)
    assert attacked.current_noise_stdv / honest.current_noise_stdv == pytest.approx(d_honest / d_inflated)

    # Noise switched off (z = 0): the aggregate changes only by the attacker's clipped update over the slot count.
    _, agg_honest = run_round(theta, honest_models, 0.0)
    _, agg_attacked = run_round(theta, attacked_models, 0.0)
    expected = (clip(inflated_update) - clip(updates[-1])) / (HONEST + 1)
    np.testing.assert_allclose(agg_attacked - agg_honest, expected, atol=1e-6)


def test_repair_a_caps_the_inflated_distance_by_clipping():
    rng = np.random.default_rng(1)
    theta = rng.normal(size=6)
    updates = [0.1 * rng.normal(size=6) for _ in range(HONEST)]
    attacked = [theta + u for u in updates] + [theta + 1000.0 * rng.normal(size=6)]
    plain, _ = run_round(theta, attacked, 0.3)

    strategy = MetricPrivacyServerSideFixedClipping(strategy=FedAvg(), noise_multiplier=0.3, clipping_norm=CLIP,
                                                    num_sampled_clients=len(attacked))
    strategy.distance_on_clipped = True
    strategy.current_arrays = record(theta)
    replies = []
    for node, m in enumerate(attacked, start=1):
        request = Message(content=RecordDict(), message_type="train", dst_node_id=node)
        content = RecordDict({"arrays": record(m), "metrics": MetricRecord({"num-examples": 1, "client-id": node - 1})})
        replies.append(Message(content=content, reply_to=request))
    strategy.aggregate_train(1, replies)
    # Clipped models lie within C of theta in L2 over all arrays, so any pairwise mean layer distance is at most 2C.
    assert strategy.current_distance <= 2 * CLIP + 1e-9
    assert plain.current_distance > 100
    assert strategy.current_noise_stdv > 50 * plain.current_noise_stdv
