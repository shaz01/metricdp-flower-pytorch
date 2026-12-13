"""CIA v6 A1 items 13-14 options of ``fedavg.run``: collusion, adaptive stealth attacker, round filter (synthetic, CPU)."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.frozen_head.fedavg import Head, HeadConfig, max_pairwise_layer_distance, pairwise_layer_matrix, run
from experiments.frozen_head.tests.test_frozen_head import CLASSES, DIM, _clients, _config


def _go(**kw):
    head = Head(CLASSES, DIM)
    cfg = _config(rounds=4, noise_multiplier=1.0, num_slots=6)
    return run(head, np.zeros(head.size), _clients(6), cfg, client_seed=1, noise_seed=2, calibration="metric", **kw)


def test_defaults_unchanged_with_list_of_one():
    base = _go(adversary={"client": 5, "lambda": 3.0, "mode": "always", "seed": 4})
    same = _go(adversary={"clients": [5], "lambda": 3.0, "mode": "always", "seed": 4})
    assert np.array_equal(base["theta"], same["theta"])


def test_collusion_changes_distance():
    one = _go(adversary={"clients": [5], "lambda": 5.0, "seed": 4})
    two = _go(adversary={"clients": [4, 5], "lambda": 5.0, "seed": 4})
    assert not np.array_equal(one["distance_by_round"], two["distance_by_round"])


def test_adaptive_stays_at_limit():
    limit = 2.0
    out = _go(adversary={"clients": [5], "mode": "adaptive", "limit": limit, "seed": 4})
    plain = _go()
    # the honest-only distance is below the limit x honest median, so the attacker can reach it: d_t rises above the honest d_t
    assert all(a >= b - 1e-9 for a, b in zip(out["distance_by_round"], plain["distance_by_round"]))
    assert max(out["distance_by_round"]) > min(plain["distance_by_round"])


def test_filter_rejects_inflated_rounds_and_keeps_head():
    out = _go(adversary={"clients": [5], "lambda": 50.0, "seed": 4}, round_filter=2.0)
    assert any(out["filtered_by_round"])
    clean = _go(round_filter=100.0)
    assert not any(clean["filtered_by_round"])


def test_filter_requires_metric_calibration():
    head = Head(CLASSES, DIM)
    with pytest.raises(ValueError):
        run(head, np.zeros(head.size), _clients(4), _config(), client_seed=1, noise_seed=2, round_filter=3.0)


def test_pairwise_matrix_matches_max():
    rng = np.random.default_rng(0)
    head = Head(CLASSES, DIM)
    models = rng.normal(size=(5, head.size))
    m = pairwise_layer_matrix(head, models)
    assert m[np.triu_indices(5, k=1)].max() == pytest.approx(max_pairwise_layer_distance(head, models))
