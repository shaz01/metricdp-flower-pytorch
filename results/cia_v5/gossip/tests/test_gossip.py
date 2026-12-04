"""Checks of the V0 analytic gossip model."""

import math

import numpy as np
import pytest

from results.cia_v5.gossip import screen as g


def test_metropolis_is_doubly_stochastic_and_graphs_connected():
    for name, adj in g.graphs().items():
        w = g.metropolis(adj)
        np.testing.assert_allclose(w.sum(axis=0), 1.0)
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        np.testing.assert_allclose(w, w.T)
        assert np.isfinite(g.distances(adj, 0)).all(), name


def test_complete_graph_reproduces_central_dp():
    """With every node averaging everything, local noise sqrt(n) s_c equals central noise s_c on the mean."""
    step = 0.2
    delta = g.calibrate_delta(0.7, step=step, tau_ratio=0.0)
    w = g.metropolis(~np.eye(g.N, dtype=bool))
    noise = g.matched_noise(w, delta, step)
    assert noise == pytest.approx(math.sqrt(g.N) * g.CENTRAL_NOISE, rel=1e-6)
    dmu, cov = g.observation_moments(w, [0, 1], 5, 0, step=step, noise=noise, tau=0.0)
    d = delta * math.sqrt(g.dprime_per_delta2(dmu, cov))
    assert g.auc_from_dprime(d) == pytest.approx(0.7, abs=2e-3)


def test_dprime_is_linear_in_delta_without_unknown_spread():
    a = g.central_d(1.0, step=0.2, tau_ratio=0.0)
    b = g.central_d(3.0, step=0.2, tau_ratio=0.0)
    assert b == pytest.approx(3 * a)


def test_noise_covariance_recursion_matches_the_direct_sum():
    w = g.metropolis(g.ring(6, 2))
    step, noise, rounds = 0.3, 0.7, 5
    _, powers = g.propagators(w, step, rounds)
    blocks = g.noise_covariance(w, step, noise, rounds)
    for t in range(rounds):
        for u in range(t, rounds):
            direct = noise ** 2 * sum(powers[t - v] @ powers[u - v].T for v in range(t + 1))
            np.testing.assert_allclose(blocks[t][u], direct, atol=1e-12)
