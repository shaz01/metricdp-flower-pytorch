import math

from results.cia_v6.femnist import analyze as a


def test_targets_use_2x_when_present_else_midpoint():
    assert a.targets({"1x": 0.8, "4x": 0.6, "16x": 0.3}) == [0.6, 0.7]
    assert a.targets({"1x": 0.8, "2x": 0.75, "4x": 0.6, "16x": 0.3}) == [0.6, 0.75]


def test_fill_rule_reads_global_dp_accuracy(monkeypatch):
    accuracy = {"femnist-gdp-1x": 0.80, "femnist-gdp-4x": 0.76, "femnist-gdp-16x": 0.30}
    monkeypatch.setattr(a, "accuracy", lambda root, config: accuracy[config])
    out = a.fill_levels("unused")
    assert out["fill"] == ["8x"] and out["transfers"]
    accuracy["femnist-gdp-1x"] = 0.39
    assert not a.fill_levels("unused")["transfers"]


def test_verdict_words():
    v = lambda e, lo, hi: a.verdict({"estimate": e, "low": lo, "high": hi})
    assert v(0.0, -0.02, 0.02) == "equivalent within 0.03"
    assert v(0.05, 0.01, 0.09) == "metric privacy leaks more"
    assert v(-0.05, -0.09, -0.01) == "metric privacy leaks less"
    assert v(0.0, -0.05, 0.05) == "inconclusive"
    assert v(math.nan, math.nan, math.nan) == "not testable"
