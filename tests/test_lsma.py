"""Unit tests of LSMA's server step (research/cia_roadmap_v5/lsma/DESIGN.md Section 5)."""

import math

import numpy as np
import pytest

from metricdp_pytorch import lsma

K, D = 4, 6


def test_holder_threshold():
    counts = np.array([[5, 3, 0, 4], [0, 10, 4, 1]])
    np.testing.assert_array_equal(lsma.holder_sets(counts, 4), [[True, False, False, True], [False, True, True, False]])


def test_single_class_client_moves_only_its_class_average():
    """(i) Adding a client that holds only class 2 changes G_2 and no other class average."""
    rng = np.random.default_rng(0)
    base = {c: [rng.normal(size=D) for _ in range(3)] for c in range(K)}
    counts = np.full(K, 3.0)
    before = lsma.class_averages(base, counts, clip_bound=100.0, noise_multiplier=0.0, rng=None, size=D)
    added = {c: list(v) for c, v in base.items()}
    added[2].append(rng.normal(size=D))
    after = lsma.class_averages(added, counts, clip_bound=100.0, noise_multiplier=0.0, rng=None, size=D)
    changed = [c for c in range(K) if not np.allclose(before[c], after[c])]
    assert changed == [2]


def _world(rng, sizes, mixes, include_target, rule):
    """One round's released update with per-record contributions iid within class (mean m_c, unit noise)."""
    means = np.arange(1, K + 1)[:, None] * np.ones(D) / 4
    contributions, fedavg = {}, []
    for i, (n, mix) in enumerate(zip(sizes, mixes)):
        if i == 0 and not include_target:
            continue
        counts = rng.multinomial(n, mix)
        per_class = {c: means[c] + rng.normal(size=(counts[c], D)).mean(axis=0) for c in range(K) if counts[c] >= 1}
        for c, g in per_class.items():
            contributions.setdefault(c, []).append(g)
        fedavg.append(sum(counts[c] * per_class[c] for c in per_class) / n)
    if rule == "fedavg":
        return np.mean(fedavg, axis=0)
    holders = np.array([len(contributions.get(c, [])) for c in range(K)], dtype=float)
    return lsma.aggregate(contributions, holders, clip_bound=1e9, noise_multiplier=0.0, rng=None, size=D)


def test_removing_a_client_leaves_the_expected_update_unchanged_under_lsma_not_fedavg():
    """(ii) With records iid within class, the target's presence moves FedAvg's mean, not LSMA's."""
    rng = np.random.default_rng(1)
    clients = 12
    sizes = rng.integers(20, 60, clients)
    mixes = rng.dirichlet(np.full(K, 0.5), clients)
    mixes[0] = [0.85, 0.05, 0.05, 0.05]  # a target with a skewed label mix
    for rule, expect_shift in (("lsma", False), ("fedavg", True)):
        diffs = np.array([_world(np.random.default_rng([2, s]), sizes, mixes, True, rule)
                          - _world(np.random.default_rng([3, s]), sizes, mixes, False, rule) for s in range(1500)])
        z = np.abs(diffs.mean(axis=0)) / (diffs.std(axis=0, ddof=1) / math.sqrt(len(diffs)))
        if expect_shift:
            assert z.max() > 10
        else:
            assert z.max() < 4


def test_noise_and_count_release_match_the_accountant():
    """(iii) Per-class noise sd z C, count noise sd s_n with floor m, and the mu formula."""
    rng = np.random.default_rng(4)
    z, c = 1.5, 2.0
    draws = np.array([lsma.class_averages({}, np.ones(K), clip_bound=c, noise_multiplier=z, rng=rng, size=D)
                      for _ in range(4000)])
    assert abs(draws.std() / (z * c) - 1) < 0.02
    holders = np.zeros((30, K), dtype=bool)
    holders[:20] = True
    released = np.array([lsma.release_counts(holders, rng) for _ in range(20000)])
    assert abs(released.mean() - 20) < 0.1 and abs(released.std() / lsma.COUNT_NOISE - 1) < 0.03
    low = lsma.release_counts(np.zeros((3, K), dtype=bool), np.random.default_rng(5), noise=0.5)
    assert (low >= lsma.COUNT_FLOOR).all()
    assert lsma.lsma_mu(1, z, 10, count_noise=None) == pytest.approx(math.sqrt(10) / z)
    assert lsma.lsma_mu(10, z, 10) == pytest.approx(math.sqrt(10) * math.sqrt(10 / z ** 2 + 1 / lsma.COUNT_NOISE ** 2))
    assert lsma.lsma_mu(9, z, 10, None) == pytest.approx(3 * lsma.lsma_mu(1, z, 10, None))
    assert lsma.lsma_mu(10, 0.0, 10) == math.inf


def test_fixed_denominator_control():
    contributions = {0: [np.ones(D)], 1: [np.ones(D), np.ones(D)]}
    out = lsma.aggregate(contributions, np.array([1.0, 2.0]), clip_bound=10.0, noise_multiplier=0.0, rng=None, size=D,
                         denominator=4.0)
    np.testing.assert_allclose(out, 0.5 * (1 / 4) + 0.5 * (2 / 4))
    lsma_out = lsma.aggregate(contributions, np.array([1.0, 2.0]), clip_bound=10.0, noise_multiplier=0.0, rng=None,
                              size=D)
    np.testing.assert_allclose(lsma_out, 1.0)


def _flower_replies(current, class_models):
    from flwr.app import Array, ArrayRecord, Message, MetricRecord, RecordDict

    from metricdp_pytorch.lsma_strategy import class_record_name

    out = []
    for node_id, per_class in enumerate(class_models, start=1):
        request = Message(content=RecordDict(), message_type="train", dst_node_id=node_id)
        records = {"arrays": current, "metrics": MetricRecord({"client-id": node_id - 1, "num-examples": 1})}
        for c, arrays in per_class.items():
            records[class_record_name(c)] = ArrayRecord({k: Array(np.asarray(v)) for k, v in arrays.items()})
        out.append(Message(content=RecordDict(records), reply_to=request))
    return out


def test_flower_strategy_matches_the_numpy_server_step():
    from flwr.app import Array, ArrayRecord

    from metricdp_pytorch.strategy_factory import make_strategy

    rng = np.random.default_rng(6)
    base = {"w": rng.normal(size=(2, 3)), "b": rng.normal(size=2)}
    current = ArrayRecord({k: Array(v) for k, v in base.items()})
    class_models = [{c: {k: v + rng.normal(size=v.shape) for k, v in base.items()} for c in cs}
                    for cs in ([0, 1], [1], [0, 2])]
    counts = np.array([2.0, 2.0, 1.0])
    strategy = make_strategy("fedavg", "lsma", num_clients=3, fraction_evaluate=0.0, noise_multiplier=0.0,
                             clipping_norm=100.0, seed=0, lsma_counts=counts)
    strategy.current_arrays = current
    arrays, metrics = strategy.aggregate_train(1, _flower_replies(current, class_models))
    flat = lambda d: np.concatenate([np.asarray(d[k]).ravel() for k in ("w", "b")])
    contributions = {}
    for per_class in class_models:
        for c, m in per_class.items():
            contributions.setdefault(c, []).append(flat(m) - flat(base))
    expected = flat(base) + lsma.aggregate(contributions, counts, clip_bound=100.0, noise_multiplier=0.0, rng=None,
                                           size=8)
    got = np.concatenate([arrays[k].numpy().ravel() for k in ("w", "b")])
    np.testing.assert_allclose(got, expected)
    assert metrics["lsma-contributions"] == 5
