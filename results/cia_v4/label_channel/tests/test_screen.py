"""Synthetic checks of Q4's mechanisms and the LDPM accountant (no features, no runs)."""

import math

import numpy as np

from experiments.frozen_head.fedavg import Head, HeadConfig
from results.cia_v4.label_channel import screen as sc


def test_ldpm_accountant_reproduces_paper_section_5_2():
    """LDPM Section 5.2 / Figure 2(a): (64, 16, 1e-5) holds beyond T = 1200 at sigma 15, q 0.05, c 10."""
    assert sc.ldpm_gamma(15.0, 0.05, 10, 64, 1200, 1e-5) <= 16
    assert sc.ldpm_gamma(15.0, 0.05, 10, 64, 2000, 1e-5) > 16


def test_ldpm_gamma_monotone():
    g = [sc.ldpm_gamma(s, 0.1, 10, 10, 500, 1e-5) for s in (2.0, 4.0, 8.0)]
    assert g[0] > g[1] > g[2]
    assert sc.ldpm_gamma(4.0, 0.1, 10, 10, 100, 1e-5) < sc.ldpm_gamma(4.0, 0.1, 10, 10, 500, 1e-5)


def test_ldpm_sigma_meets_target_minimally():
    sigma = sc.ldpm_sigma(4.38, 500)
    assert sc.ldpm_gamma(sigma, sc.LDPM_Q, 10, sc.LDPM_M, 500, sc.LDPM_XI) <= 4.38
    assert sc.ldpm_gamma(sigma - 0.05, sc.LDPM_Q, 10, sc.LDPM_M, 500, sc.LDPM_XI) > 4.38


def test_pn_subset_balanced_and_gated():
    labels = np.repeat(np.arange(10), [200, 100, 50, 30, 10, 3, 0, 0, 0, 0])
    rng_h, rng_s = np.random.default_rng(0), np.random.default_rng(1)
    subset, stats = sc.pn_subset(labels, rng_h, rng_s)
    counts = np.bincount(labels[subset], minlength=10)
    assert set(np.unique(counts)) <= {0, sc.PN_S}
    assert counts[:2].tolist() == [sc.PN_S, sc.PN_S]  # far above s + tau whatever the noise draw
    assert counts[5:].sum() == 0  # 3 or 0 records: below s + tau with overwhelming probability
    assert stats["size"] == len(subset) and len(np.unique(subset)) == len(subset)


def test_rr_flips_only_majority_into_minority():
    labels = np.repeat(np.arange(10), [50, 40, 30, 20, 10, 9, 8, 7, 6, 5])
    out, n = sc.rr_labels(labels, np.random.default_rng(0), 0.3)
    changed = out != labels
    assert n == changed.sum() > 0
    assert set(labels[changed]) <= set(range(5)) and set(out[changed]) <= set(range(5, 10))
    assert abs(changed[labels < 5].mean() - 0.3) < 0.1


def test_la_grad_matches_finite_difference():
    rng = np.random.default_rng(2)
    head = Head(10, 3)
    theta = rng.normal(size=head.size)
    x, y = rng.normal(size=(7, 3)), rng.integers(0, 10, 7)
    adj = np.log(rng.dirichlet(np.ones(10)))

    def loss(th):
        logits = head.logits(th, x) + adj
        logits -= logits.max(axis=1, keepdims=True)
        return float(np.mean(np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(7), y]))

    g = sc.la_grad(head, theta, x, y, adj)
    eps = 1e-6
    numeric = np.array([(loss(theta + eps * e) - loss(theta - eps * e)) / (2 * eps) for e in np.eye(head.size)])
    assert np.allclose(g, numeric, atol=1e-6)


def test_la_with_zero_adjustment_equals_plain_gradient():
    rng = np.random.default_rng(3)
    head = Head(10, 4)
    theta = rng.normal(size=head.size)
    x, y = rng.normal(size=(9, 4)), rng.integers(0, 10, 9)
    assert np.allclose(sc.la_grad(head, theta, x, y, np.zeros(10)), head.loss_and_grad(theta, x, y)[1])


def test_ldpm_update_is_noisy_descent_with_bounded_rows():
    rng = np.random.default_rng(4)
    head = Head(10, 5)
    theta = np.zeros(head.size)
    x = rng.normal(size=(400, 5))
    y = np.argmax(x @ rng.normal(size=(5, 10)), axis=1)  # learnable labels
    config = HeadConfig(rounds=1, local_epochs=1, local_lr=0.1, batch_size=32, clip=1.0, server_lr=1.0,
                        noise_multiplier=0.0, num_slots=1)
    upd = sc.ldpm_update(head, theta, x, y, config, np.random.default_rng(5), clip_l=1e9, sigma_l=0.0,
                         iterations=200)
    assert head.loss_and_grad(theta + upd, x, y)[0] < head.loss_and_grad(theta, x, y)[0]
    noisy = sc.ldpm_update(head, theta, x, y, config, np.random.default_rng(5), clip_l=1e-3, sigma_l=0.0,
                           iterations=1)
    # each sampled record contributes at most clip_l; scaled by c / (q N): bound on the step norm
    bound = 0.1 * 10 / (sc.LDPM_Q * 400) * 1e-3 * 400
    assert np.linalg.norm(noisy) <= bound + 1e-12
    assert math.isfinite(np.linalg.norm(noisy))
