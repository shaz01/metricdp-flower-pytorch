"""E3 (v7): exclusion filter and sub-threshold attacker of ``fedavg.run`` (synthetic, CPU)."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.frozen_head.fedavg import (Head, adaptive_exclusion_inflation, exclusion_scores, excluded_indices, run)
from experiments.frozen_head.tests.test_frozen_head import CLASSES, DIM, _clients, _config


def _models(count: int, spread: float, seed: int = 0) -> tuple[Head, np.ndarray]:
    head = Head(CLASSES, DIM)
    return head, np.random.default_rng(seed).normal(0.0, spread, (count, head.size))


def _go(n: int = 8, **kw):
    head = Head(CLASSES, DIM)
    cfg = _config(rounds=4, noise_multiplier=1.0, num_slots=n)
    return run(head, np.zeros(head.size), _clients(n), cfg, client_seed=1, noise_seed=2, calibration="metric", **kw)


def test_planted_far_client_is_excluded_and_only_it():
    head, models = _models(8, 0.1)
    models[3] += 50.0
    assert excluded_indices(head, models, 3.0) == [3]


def test_identical_and_near_clients_are_not_excluded():
    head, models = _models(1, 0.1)
    assert excluded_indices(head, np.repeat(models, 6, axis=0), 3.0) == []
    head, models = _models(10, 0.1)
    assert excluded_indices(head, models, 3.0) == []


def test_two_clients_are_never_excluded():
    head, models = _models(2, 1.0)
    models[1] += 100.0
    scores, typical = exclusion_scores(head, models)
    assert np.allclose(scores, typical)
    assert excluded_indices(head, models, 3.0) == []


def test_round_rejected_when_fewer_than_two_kept():
    out = _go(exclusion_filter=0.0)  # every client has s_i > 0: none kept
    assert all(out["filtered_by_round"])
    assert all(np.isnan(out["noise_std_by_round"]))
    assert np.array_equal(out["theta"], np.zeros_like(out["theta"]))
    assert all(len(e) == 8 for e in out["excluded_by_round"])


def test_exclusion_drops_attacker_and_keeps_honest():
    out = _go(exclusion_filter=3.0, adversary={"clients": [7], "lambda": 50.0, "mode": "always", "seed": 4})
    assert all(e == [7] for e in out["excluded_by_round"])
    assert not any(out["filtered_by_round"])
    clean = _go(exclusion_filter=3.0)
    assert all(e == [] for e in clean["excluded_by_round"])


def test_default_path_unchanged_when_nothing_is_excluded():
    base = _go()
    same = _go(exclusion_filter=1e9)
    assert np.array_equal(base["theta"], same["theta"])
    assert base["distance_by_round"] == same["distance_by_round"] and base["noise_std_by_round"] == same["noise_std_by_round"]
    assert "excluded_by_round" not in base and "filtered_by_round" not in base


def test_exclusion_requires_metric_calibration_and_no_round_filter():
    head = Head(CLASSES, DIM)
    with pytest.raises(ValueError):
        run(head, np.zeros(head.size), _clients(4), _config(), client_seed=1, noise_seed=2, exclusion_filter=3.0)
    with pytest.raises(ValueError):
        _go(exclusion_filter=3.0, round_filter=3.0)


def test_sub_threshold_attacker_ratio_is_below_the_limit():
    limit = 0.95 * 3.0
    head, honest = _models(7, 0.1, seed=3)
    theta = np.zeros(head.size)
    update = np.random.default_rng(5).normal(0.0, 0.1, head.size)
    v = adaptive_exclusion_inflation(head, theta, update, list(honest), limit, np.random.default_rng(6), 1e9, False)
    assert float(np.linalg.norm(v)) > 0  # lambda_t > 0
    scores, typical = exclusion_scores(head, np.vstack([honest, (theta + update + v)[None]]))
    ratio = scores[-1] / typical
    assert ratio <= limit
    assert ratio > 0.9 * limit  # bisection ends close to the limit, not at 0


def test_sub_threshold_attacker_is_never_excluded_in_a_run():
    out = _go(exclusion_filter=3.0, adversary={"clients": [7], "mode": "adaptive-exclusion", "limit": 0.95 * 3.0, "seed": 4})
    assert all(7 not in e for e in out["excluded_by_round"])
    plain = _go(exclusion_filter=3.0)
    assert out["distance_by_round"] != plain["distance_by_round"]  # it does inflate d_t
