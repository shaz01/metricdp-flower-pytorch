import numpy as np

from experiments.cia.audit_attacks import (calibrated_scores, centered_label_share, roc_auc, virtual_client_feature,
                                           weight_norm_feature)


def test_centered_share_sums_to_zero_per_class():
    s = centered_label_share(np.array([[4, 0, 0], [0, 4, 0], [2, 2, 0]]))
    assert np.allclose(s.sum(axis=0), 0.0) and s.shape == (3, 3)


def test_weight_norm_feature_detects_planted_label_signal():
    rng = np.random.default_rng(0)
    c, r, t, k = 16, 32, 10, 5
    counts = rng.integers(0, 6, size=(c, k)) * (rng.random((c, k)) < 0.4) + np.eye(k, dtype=int)[np.arange(c) % k] * 5
    member = np.zeros((c, r), dtype=bool)
    member[:, ::2] = rng.random((c, r // 2)) < 0.5
    member[:, 1::2] = ~member[:, ::2]
    share = counts / counts.sum(1, keepdims=True)
    drift = np.einsum("cr,ck->rk", member.astype(float), share)[:, None, :] * 0.05 + rng.normal(0, 0.05, (r, t, k))
    norms = np.concatenate([np.zeros((r, 1, k)), np.cumsum(drift, axis=1)], axis=1)
    f = weight_norm_feature(norms, counts)
    assert f.shape == (c, r, t)
    assert roc_auc(calibrated_scores(f, member).ravel(), member.ravel()) > 0.6


def test_virtual_client_feature_normalizes_estimates():
    counts = np.array([[3, 1], [1, 3]])
    est = np.array([[[2.0, 2.0]], [[4.0, 0.0]]])  # R=2, T=1, K=2
    f = virtual_client_feature(est, counts)
    assert f.shape == (2, 2, 1)
    assert np.isclose(f[0, 0, 0], 0.0) and f[0, 1, 0] > 0 > f[1, 1, 0]
