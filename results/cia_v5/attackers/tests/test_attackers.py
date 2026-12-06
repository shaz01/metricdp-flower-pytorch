"""Synthetic tests of the v5 attackers (no datasets, no GPU)."""

import numpy as np
import pytest

from experiments.cia.audit_attacks import (
    calibrated_scores, class_resolved_summary, class_share_weights, combined_scores, roc_auc, sample_size_feature,
)
from experiments.cia.inclusion import balanced_design

C, R, K = 32, 32, 10


def design(seed=7):
    return balanced_design(C, R, seed=seed)


def test_share_weights_rows_sum_to_one_and_skip_absent_classes():
    counts = np.array([[3, 0, 1], [0, 2, 2]])
    w = class_share_weights(counts, np.array([30, 10, 10]))
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert w[0, 1] == 0 and w[1, 0] == 0
    np.testing.assert_allclose(w[0], np.array([0.1, 0.0, 0.1]) / 0.2)
    with pytest.raises(ValueError):
        class_share_weights(np.array([[0, 0, 0]]), np.array([1, 1, 1]))


def test_count_weights_give_the_pooled_shadow_loss():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 5, size=(C, K))
    counts[:, 0] += 1
    per_class = rng.random((C, R, 4, K))
    per_class[np.broadcast_to((counts == 0)[:, None, None, :], per_class.shape)] = np.nan
    pooled = np.einsum("crtk,ck->crt", np.nan_to_num(per_class), counts) / counts.sum(axis=1)[:, None, None]
    w = counts / counts.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(class_resolved_summary(per_class, w), pooled)


def test_class_resolved_summary_refuses_missing_weighted_class():
    per_class = np.ones((2, 2, 3, 2))
    per_class[0, 0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        class_resolved_summary(per_class, np.array([[0.5, 0.5], [1.0, 0.0]]))


def planted_logits(member, effect, seed):
    """Run-level class logits whose round-to-round variance on the classes of IN candidates is lower.

    Candidate ``c`` holds classes ``c % K`` (and is a large share of it); class ``k``'s variance falls by ``effect`` per
    IN holder of that class among the candidates.
    """
    rng = np.random.default_rng(seed)
    holders = np.array([[c % K == k for k in range(K)] for c in range(C)])
    out = np.empty((R, 12, K))
    for j in range(R):
        in_count = (holders & member[:, j][:, None]).sum(axis=0)
        sd = np.exp(-effect * in_count)
        out[j] = np.cumsum(rng.normal(0.1, sd, size=(12, K)), axis=0)
    weights = holders / holders.sum(axis=1, keepdims=True)
    return out, weights


def test_sample_size_attacker_detects_a_planted_variance_effect_and_not_its_absence():
    member = design()
    logits, weights = planted_logits(member, effect=0.5, seed=1)
    feature = sample_size_feature(logits, weights)
    assert feature.shape == (C, R, 1)
    assert roc_auc(calibrated_scores(feature, member), member) > 0.7
    null, _ = planted_logits(member, effect=0.0, seed=2)
    auc = roc_auc(calibrated_scores(sample_size_feature(null, weights), member), member)
    assert 0.4 < auc < 0.6


def test_combination_beats_each_independent_attacker():
    member = design(3)
    rng = np.random.default_rng(4)
    shift = 0.35 * member[..., None]
    a = rng.normal(size=(C, R, 5)) - shift
    b = rng.normal(size=(C, R, 5)) - shift
    single = max(roc_auc(calibrated_scores(x, member), member) for x in (a, b))
    assert roc_auc(combined_scores([a, b], member), member) > single
