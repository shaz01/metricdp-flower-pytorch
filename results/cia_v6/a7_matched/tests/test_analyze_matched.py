import math

import numpy as np

from results.cia_v6.a7_matched import analyze_matched as am


def _level(shift, accuracy, pairs=44, seed=0):
    rng = np.random.default_rng(seed)
    member = np.array([True, False] * pairs)[None]
    noisy = rng.normal(5, 1, (1, 2 * pairs, 1)) + rng.normal(0, 0.1, (1, 2 * pairs, 20)) - shift * member[..., None]
    return {"noisy": noisy, "member": member, "accuracy": accuracy + rng.normal(0, 0.01, 2 * pairs), "pairs": pairs}


def test_reading_rule():
    d = lambda e, l, h: {"estimate": e, "low": l, "high": h}
    assert am.reading(d(0.12, 0.01, 0.2)) == "metric privacy leaks more"
    assert am.reading(d(0.04, 0.01, 0.07)) == "inconclusive"  # above 0 but under the 0.05 bar, and not inside +-0.05
    assert am.reading(d(0.02, 0.01, 0.04)) == "equivalent"
    assert am.reading(d(0.1, -0.1, 0.3)) == "inconclusive"
    assert am.reading(d(-0.2, -0.3, -0.1)) == "inconclusive"
    assert am.reading(d(0.1, math.nan, math.nan)) == "not testable"


def test_compare_recovers_a_planted_difference_and_a_null():
    gdp = {"a": _level(0.5, 0.95, seed=1), "b": _level(0.5, 0.67, seed=2)}
    leaky = {"c": _level(3.0, 0.92, seed=3), "d": _level(3.0, 0.65, seed=4)}
    names = {"gdp": ("a", "b"), "mp": ("c", "d")}
    out = am.compare({**gdp, **leaky}, names, 0.70, 44)
    assert out["reading"] == "metric privacy leaks more"
    same = am.compare({**gdp, "c": gdp["a"], "d": gdp["b"]}, names, 0.70, 44)
    assert same["difference"]["estimate"] == 0 and same["reading"] == "equivalent"
    assert am.compare({**gdp, **leaky}, names, 0.60, 44)["reading"] == "not testable"


def test_in_accuracy_is_assigned_to_both_worlds():
    level = _level(1.0, 0.8)
    level["accuracy"][1::2] = 0.1
    assert abs(am.scored(level, 44).accuracy.mean() - 0.8) < 0.01
    assert am.scored(level, 44, pooled=True).accuracy.mean() < 0.5


def test_collapsed_round_noise_is_zero():
    from results.cia_v6.a7_matched.analyze_matched import round_noise
    assert round_noise({"metric-dp-aggregation-collapsed": 1.0}, "metric-privacy") == 0.0
    assert round_noise({"metric-dp-aggregation-collapsed": 0.0, "metric-dp-noise-stdv": 0.2}, "metric-privacy") == 0.2
