"""Checks of the v4 diagnostics that need no committed runs.

    PYTHONPATH="$PWD" uv run --no-sync python -m pytest research/cia_roadmap_v4/diagnostics/tests/
"""
import numpy as np
import pytest

from experiments.cia.audit_attacks import roc_auc
from research.cia_roadmap_v4.diagnostics import diagnostics as dg


def test_identity_factorization_is_the_reference():
    rows = [r for r in dg.correlated_noise_screen() if r["factorization"] == "identity (DP-FedAvg)"]
    assert len(rows) == 2
    for r in rows:
        assert r["noise_ratio_prefix"] == pytest.approx(1.0)
        assert r["leak_snr_ratio_aligned"] == pytest.approx(1.0)
        assert r["leak_snr_ratio_decorrelated"] == pytest.approx(1.0)


def test_positive_factorizations_need_more_noise_under_full_participation():
    for r in dg.correlated_noise_screen():
        assert r["noise_ratio_prefix"] >= 1.0 - 1e-9


def test_analytic_model_grows_with_rounds():
    rows = dg.analytic_model([{"level": "x", "mean_sampled": 0.33, "mean_in_unsampled": -0.11}], 0.25)
    known = [r["known_auc"] for r in rows]
    blind = [r["blind_auc"] for r in rows]
    assert known == sorted(known) and blind == sorted(blind)
    assert all(b < k for b, k in zip(blind, known))


def _simulate(trials=4000, rounds=50, rate=0.25, high=0.33, low=-0.11, seed=0):
    """Per-round drops: OUT N(0, 1); IN N(high, 1) in sampled rounds and N(low, 1) otherwise."""
    rng = np.random.default_rng(seed)
    schedule = rng.random((trials, rounds)) < rate
    out = rng.standard_normal((trials, rounds))
    inside = rng.standard_normal((trials, rounds)) + np.where(schedule, high, low)
    out_schedule = rng.random((trials, rounds)) < rate
    return schedule, out_schedule, inside, out


def test_analytic_model_matches_simulation():
    rate, high, low = 0.25, 0.33, -0.11
    schedule, out_schedule, inside, out = _simulate(rate=rate, high=high, low=low)
    labels = np.r_[np.ones(len(inside)), np.zeros(len(out))]
    known = np.r_[((schedule - rate) * inside).sum(1), ((out_schedule - rate) * out).sum(1)]
    blind = np.r_[inside.var(1), out.var(1)]
    (model,) = [r for r in dg.analytic_model([{"level": "x", "mean_sampled": high, "mean_in_unsampled": low}], rate)
                if r["T"] == 50]
    assert roc_auc(known, labels) == pytest.approx(model["known_auc"], abs=0.02)
    assert roc_auc(blind, labels) == pytest.approx(model["blind_auc"], abs=0.02)


def test_blind_statistics_do_not_need_the_schedule():
    rng = np.random.default_rng(1)
    losses = np.cumsum(rng.standard_normal((4, 8, 51)), axis=2)
    stats = dg.blind_statistics(losses, 0.25)
    assert set(stats) == {"top_k", "positive_mass", "variance", "mixture_lr_1", "mixture_lr_2", "mixture_lr_3"}
    assert all(v.shape == (4, 8) for v in stats.values())


def test_cohort_projection_is_monotone_and_bounded_by_the_known_schedule():
    from research.cia_roadmap_v4.diagnostics import cohort_decoding as cd
    rows = cd.c3(draws=50_000)
    known = rows[0]["attack_auc_model"]
    aucs = [r["attack_auc_model"] for r in rows[1:]]
    assert known == pytest.approx(0.829, abs=0.002)
    assert aucs == sorted(aucs) and max(aucs) < known
