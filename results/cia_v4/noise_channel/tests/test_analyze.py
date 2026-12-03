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


# ---- Q7 (PROTOCOL.md Section 6) ----

def test_targets_split_the_accuracy_overlap():
    assert a.targets([0.70, 0.62, 0.55], [0.73, 0.66, 0.58, 0.45]) == [0.6, 0.65]
    assert a.targets([0.70, 0.62], [0.73, 0.66], parts=2) == [0.68]
    assert a.targets([0.9, 0.8], [0.7, 0.6]) == []


def _gate(est, low, high, testable=True):
    return {"gate": {"estimate": est, "low": low, "high": high, "testable": testable}}


def test_q7_reading_follows_section_6_4():
    assert a.q7_reading([_gate(0.035, 0.005, 0.06), _gate(0.0, -0.02, 0.02)]).startswith("metric privacy leaks more")
    assert a.q7_reading([_gate(0.01, -0.02, 0.029), _gate(0.0, -0.025, 0.02)]) == "equivalent"
    assert a.q7_reading([_gate(0.02, -0.01, 0.05), _gate(0.0, -0.02, 0.02)]) == "no detectable difference"
    assert a.q7_reading([_gate(0.01, -0.02, 0.02), _gate(float("nan"), float("nan"), float("nan"), False)]) \
        == "no detectable difference"


def test_interim_reading_stops_only_below_futility():
    assert a.interim_reading(_gate(0.009, -0.1, 0.1)).startswith("stopped")
    assert a.interim_reading(_gate(0.01, -0.1, 0.1)) == "continue"
    assert a.interim_reading(_gate(0.0, 0, 0, testable=False)).startswith("continue")


def _curve(member, accs, aucs_shift, rng):
    from research.cia_roadmap_v3.reanalysis import reanalyze as rz
    points = []
    for acc, shift in zip(accs, aucs_shift):
        scores = rng.standard_normal(member.shape) + shift * member
        points.append(rz.Scored(scores, member, np.full(member.shape[1], acc)))
    return points


def test_matched_block_finds_a_planted_difference_and_not_a_null():
    member = a.expected_design()
    rng = np.random.default_rng(3)
    ref = _curve(member, [0.73, 0.66, 0.58, 0.45], [1.0, 0.9, 0.8, 0.7], rng)
    same = _curve(member, [0.70, 0.62, 0.55], [0.97, 0.87, 0.82], rng)
    more = _curve(member, [0.70, 0.62, 0.55], [1.6, 1.5, 1.4], rng)
    null = a.matched_block(same, ref, 0.62, resamples=50)
    leak = a.matched_block(more, ref, 0.62, resamples=50)
    assert null["gate"]["testable"] and null["gate"]["low"] < 0 < null["gate"]["high"]
    assert leak["gate"]["estimate"] > 0.05 and leak["gate"]["low"] > 0
    assert not a.matched_block(same, ref, 0.80, resamples=10)["gate"]["testable"]
