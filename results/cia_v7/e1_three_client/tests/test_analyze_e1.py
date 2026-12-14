"""P = 44 must reproduce item 16's committed analysis.json (CPU only)."""
import json

from results.cia_v6.a7_matched import analyze_matched as am
from results.cia_v7.e1_three_client import analyze_e1 as e1


def test_p44_reproduces_item16():
    out = e1.analyze(44)
    assert e1.check_against_item16(out) == []
    ref = json.loads((am.HERE / "analysis.json").read_text())["primary"]["difference"]
    assert abs(out["primary"]["difference"]["estimate"] - ref["estimate"]) < 1e-12


def test_pair_counts_include_committed_pairs():
    sets = e1.pair_sets()
    assert all(set(range(44)) <= s for s in sets.values())
    assert e1.largest_pairs(sets) >= 44
