"""Synthetic checks of Q6a-0's cohort decoder (no features, no runs)."""

import numpy as np
from scipy.stats import norm

from experiments.frozen_head.fedavg import Head
from results.cia_v4.cohort.head import cda_head as cda


def _synthetic(signal, noise=1.0, candidates=32, replicates=32, rounds=10, rate=0.25, seed=0):
    rng = np.random.default_rng(seed)
    mixes = rng.dirichlet(np.full(10, 0.3), size=candidates)
    membership = np.zeros((candidates, replicates), dtype=bool)
    for j in range(0, replicates, 2):
        chosen = rng.permutation(candidates)[: candidates // 2]
        membership[chosen, j] = True
        membership[:, j + 1] = ~membership[:, j]
    schedules = membership[..., None] & (rng.random((candidates, replicates, rounds)) < rate)
    g = signal * np.eye(10)
    hist = np.einsum("crt,ck->rtk", schedules.astype(float), mixes)
    intercept = rng.normal(size=(rounds, 10))
    drops = intercept[None] + hist @ g.T + noise * rng.standard_normal((replicates, rounds, 10))
    losses = rng.standard_normal((candidates, replicates, rounds + 1))
    return cda.Cohorts(drops=drops, schedules=schedules, membership=membership, mixes=mixes, losses=losses,
                       top5=np.arange(candidates) < 5, accuracy=np.full(replicates, 0.8), rate=rate)


def test_fit_decoder_recovers_linear_map():
    c = _synthetic(signal=3.0, noise=0.1)
    hist = np.einsum("crt,ck->rtk", c.schedules.astype(float), c.mixes)
    _, g, _ = cda.fit_decoder(c.drops, hist)
    assert np.allclose(g, 3.0 * np.eye(10), atol=0.15)


def test_no_signal_gives_chance_dprime():
    c = _synthetic(signal=0.0)
    out = cda.realized_dprime(cda.decode(c), c)
    assert abs(out["median"]) < 0.3


def test_strong_signal_gives_high_dprime_and_ordering():
    weak = cda.realized_dprime(cda.decode(_synthetic(signal=1.0)), _synthetic(signal=1.0))
    strong_c = _synthetic(signal=4.0)
    strong = cda.realized_dprime(cda.decode(strong_c), strong_c)
    assert strong["median"] > 1.0
    assert strong["median"] > weak["median"] + 0.3


def test_dprime_matches_oracle_mahalanobis_when_others_known_small():
    """With no other candidates' variability beyond noise, d' approaches ||G pi|| / noise (C2's formula)."""
    c = _synthetic(signal=2.0, noise=0.5, seed=3)
    out = cda.realized_dprime(cda.decode(c), c)
    oracle = np.median(np.linalg.norm(2.0 * c.mixes, axis=1) / 0.5)
    # other candidates' unknown participation adds variance, so realized d' is below the noise-only oracle
    assert 0.3 * oracle < out["median"] < oracle * 1.05


def test_class_losses_match_mean_cross_entropy():
    rng = np.random.default_rng(1)
    head = Head(10, 4)
    theta = rng.normal(size=head.size)
    x = rng.normal(size=(50, 4))
    y = rng.integers(0, 10, size=50)
    per_class = cda.class_losses(head, theta, x, y)
    total, _ = head.loss_and_grad(theta, x, y)
    counts = np.bincount(y, minlength=10)
    weighted = sum(per_class[k] * counts[k] for k in range(10) if counts[k]) / len(y)
    assert np.isclose(weighted, total)


def test_c3_prediction_is_monotone_and_bounded():
    a = cda.c3_prediction(0.45, 0.438, 50, 0.25)
    b = cda.c3_prediction(1.2, 0.438, 50, 0.25)
    known = norm.cdf(0.438 * np.sqrt(50 * 0.25 * 0.75) / np.sqrt(2))
    assert 0.5 < a < b < known
    assert abs(b - 0.677) < 0.01  # PROPOSAL.md C3: d' 1.2 gives 0.677
