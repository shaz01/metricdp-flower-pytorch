import numpy as np
import pytest

from results.cia_v4.noise_channel import analyze as a


def test_sigma_hat_scales_by_sqrt_d_and_zeroes_collapsed_rounds():
    s = a.sigma_hat([3.0, 6.0, 9.0], 9, [False, True, False])
    assert np.allclose(s, [1.0, 0.0, 3.0])


def test_design_prefix_is_balanced_with_eight_active():
    d = a.expected_design()
    assert d.shape == (32, 32)
    assert (d.sum(axis=0) == 8).all() and (d.sum(axis=1) == 8).all()


@pytest.mark.parametrize("noise, loss, expected", [
    (0.65, 0.90, "pilot passes"), (0.649, 0.50, "no channel at 8 clients"), (0.80, 0.95, "saturated"),
    (0.60, 0.99, "no channel at 8 clients"),
])
def test_reading_follows_protocol_table(noise, loss, expected):
    assert a.reading(noise, loss) == expected


def test_standardized_columns():
    x = np.random.default_rng(0).normal(3.0, 2.0, size=(4, 5, 3))
    z = a.standardized(x).reshape(-1, 3)
    assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)


def test_blind_noise_attacker_finds_a_planted_large_client():
    rng = np.random.default_rng(1)
    member = a.expected_design()
    top = np.zeros(32, dtype=bool)
    top[:5] = True
    # each run's noise level rises 5% per top-decile client present, with 1% round noise
    level = 1 + 0.05 * member[:5].sum(axis=0)
    sig = level[:, None] * (1 + 0.01 * rng.standard_normal((32, 50)))
    out = a.summary(a.broadcast(a.round_mean(sig), 32), member, top)
    assert out["top_decile"]["estimate"] > 0.68
    assert out["top_decile"]["estimate"] > out["all"]["estimate"]


def test_pooled_direction_cancels_on_the_50_round_vector():
    """Why the gated feature is one-dimensional (PROTOCOL.md Section 2)."""
    rng = np.random.default_rng(1)
    member = a.expected_design()
    top = np.zeros(32, dtype=bool)
    top[:5] = True
    level = 1 + 0.05 * member[:5].sum(axis=0)
    sig = level[:, None] * (1 + 0.01 * rng.standard_normal((32, 50)))
    vector = a.summary(a.broadcast(sig, 32), member, top)["top_decile"]["estimate"]
    mean = a.summary(a.broadcast(a.round_mean(sig), 32), member, top)["top_decile"]["estimate"]
    assert mean - vector > 0.1


def test_noise_shift_percent_reads_in_minus_out():
    member = a.expected_design()
    top = np.zeros(32, dtype=bool)
    top[0] = True
    sig = np.where(member[0][:, None], 1.1, 1.0) * np.ones((32, 50))
    runs = a.Runs("x", tuple(range(32)), top, tuple(range(51)), np.zeros((32, 32, 51)), member, sig, None,
                  np.zeros(32), np.zeros(32))
    assert a.noise_shift_percent(runs) == pytest.approx([10.0])


def _planted(replicates, effect, seeds=20):
    from experiments.cia.audit_attacks import calibrated_scores, roc_auc
    from results.cia_v2.randomized_inclusion.runner import design_matrix
    member = design_matrix(32, design_seed=2, in_count=8)[:, :replicates]
    top = np.zeros(32, dtype=bool)
    top[:5] = True
    values = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        level = 1 + effect * member[:5].sum(axis=0) + 0.005 * rng.standard_normal(replicates)
        scores = calibrated_scores(a.broadcast(level[:, None], 32), member)
        values.append(roc_auc(scores[top].ravel(), member[top].ravel()))
    return float(np.mean(values)), float(np.std(values))


def test_deviation_1_power_16_against_32_replicates():
    """PROTOCOL.md Section 1, deviation 1: the numbers quoted there."""
    assert [round(v, 3) for v in _planted(16, 0.05)] == [0.606, 0.014]
    assert [round(v, 3) for v in _planted(16, 0.0)] == [0.522, 0.087]
    assert [round(v, 3) for v in _planted(32, 0.05)] == [0.719, 0.005]
    assert [round(v, 3) for v in _planted(32, 0.0)] == [0.498, 0.071]
