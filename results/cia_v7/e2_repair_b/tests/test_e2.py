"""E2: the E2 analysis path, restricted to committed levels, reproduces head_analysis.json (pre-registered check 2)."""
from results.cia_v7.e2_repair_b import run_e2


def test_committed_levels_reproduce_head_analysis():
    check = run_e2.reproduction_check()
    assert set(check["cells"]) == {"0.843|pmed-gdp", "0.843|pmedinf-gdp", "0.714|pmed-gdp", "0.714|pmedinf-gdp"}
    for key, row in check["cells"].items():
        assert row["match"], (key, row)
        assert row["max_abs_diff"] <= 1e-9


def test_selection_fallback_only_where_no_entry():
    from experiments.frozen_head import formal_cia as fc

    assert run_e2.fc.selection(48, "mp", 1.5) == run_e2._selection(48, "mp", 2.0)
    assert run_e2.fc.selection(48, "mp", 6.0) == run_e2._selection(48, "mp", 4.0)
    assert run_e2.fc.selection(48, "mp", 8.0) == run_e2._selection(48, "mp", 8.0)  # own entry, not the fallback
    assert fc.selection is run_e2.selection_with_fallback


def test_verdict_rule():
    v = run_e2.verdict
    t = "testable"
    assert v({"testability": t, "low": -0.02, "high": 0.02}) == "equivalent"
    assert v({"testability": t, "low": 0.01, "high": 0.05}) == "leaks more"
    assert v({"testability": t, "low": -0.07, "high": -0.01}) == "leaks less"
    assert v({"testability": t, "low": -0.04, "high": 0.05}) == "inconclusive"
    assert v({"testability": "not testable", "low": float("nan"), "high": float("nan")}) == "not testable"
