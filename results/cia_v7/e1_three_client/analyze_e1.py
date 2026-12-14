"""E1 analysis: item 16's matched comparison (3 clients, count hidden) extended past 44 pairs (STATE.md).

Reuses ``results.cia_v6.a7_matched.analyze_matched`` for every statistic. Pairs 0-43 are the committed v6 worlds, pairs >= 44
are this folder's ``results/``. At P = 44 it must reproduce item 16's ``analysis.json`` exactly, else it refuses.

    uv run --no-sync python -m results.cia_v7.e1_three_client.analyze_e1 [--pairs P] [--check-only]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from results.cia_v6.a7_matched import analyze_matched as am

HERE = Path(__file__).resolve().parent
E1 = HERE / "results"
BASE_PAIRS, BLOCK, TOL = 44, 8, 1e-12
NAMES = ("gdp-0.01", "gdp-0.024", "mp-0.024", "mp-0.05")
CONFIG = {"gdp-0.01": "m-gdp-z0.01", "gdp-0.024": "m-gdp-z0.024", "mp-0.024": "m-mp-z0.024", "mp-0.05": "m-mp-z0.05"}
_all_runs = am.fd._runs
LEVELS = {n: (am.LEVELS[n][0], am.LEVELS[n][1] + [(E1, CONFIG[n])]) for n in NAMES}


def _runs(root, config, world, limit=None):
    """fd._runs, but incomplete or missing worlds are skipped (an unfinished block) and pairs >= limit ignored."""
    found = {}
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        if manifest["config"] == config and manifest["world"] == world and (path.parent / "complete.json").exists():
            if limit is None or manifest["pair"] < limit:
                found[manifest["pair"]] = (path.parent, manifest)
    return found


def pair_sets():
    """level -> set of pairs with both worlds complete."""
    out = {}
    for n in NAMES:
        ins, outs = ({} for _ in range(2))
        for root, config in LEVELS[n][1]:
            ins.update(_runs(root, config, "in"))
            outs.update(_runs(root, config, "out"))
        out[n] = set(ins) & set(outs)
    return out


def largest_pairs(sets):
    """Largest P = 44 + 8k with every pair < P present in all four levels."""
    common, p = set.intersection(*sets.values()), BASE_PAIRS
    if not set(range(p)) <= common:
        raise SystemExit(f"the committed pairs 0-{p - 1} are not all present")
    while set(range(p + BLOCK)) <= common:
        p += BLOCK
    return p


def load(pairs):
    am.LEVELS = LEVELS
    am.fd._runs = lambda root, config, world: _runs(root, config, world, pairs)
    try:
        return {n: am.load_level(n) for n in NAMES}
    finally:
        am.fd._runs = _all_runs


def analyze(pairs):
    levels = load(pairs)
    names = {m: am.PRIMARY[m] for m in am.PRIMARY}
    return {"pairs": pairs, "levels": {n: am.describe(v) for n, v in levels.items()},
            "primary": am.compare(levels, names, am.primary_target(levels, pairs), pairs),
            "primary_pooled_accuracy": am.compare(levels, names, am.primary_target(levels, pairs, True), pairs, True)}


def check_against_item16(out44):
    """Every number of the P = 44 primary, pooled-accuracy and per-level results must equal item 16's analysis.json."""
    ref = json.loads((am.HERE / "analysis.json").read_text())
    bad = []

    def walk(a, b, path):
        if isinstance(b, dict):
            for k in b:
                walk(a[k], b[k], f"{path}/{k}")
        elif isinstance(b, (int, float)):
            if not (a == b or abs(a - b) <= TOL or (math.isnan(a) and math.isnan(b))):
                bad.append(f"{path}: {a} != {b}")
        elif a != b:
            bad.append(f"{path}: {a} != {b}")

    walk(out44["primary"], ref["primary"], "primary")
    walk(out44["primary_pooled_accuracy"], ref["primary_pooled_accuracy"], "primary_pooled_accuracy")
    for n in NAMES:
        walk(out44["levels"][n], ref["levels"][n], f"levels/{n}")
    return bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, help="P (default: the largest 44 + 8k complete in all four levels)")
    parser.add_argument("--check-only", action="store_true", help="print pair counts per level; no AUC")
    args = parser.parse_args()
    sets = pair_sets()
    available = largest_pairs(sets)
    print("complete pairs per level:", {n: len(s) for n, s in sets.items()}, "| largest P:", available)
    if args.check_only:
        return
    pairs = args.pairs or available
    if pairs < BASE_PAIRS or pairs > available:
        raise SystemExit(f"--pairs {pairs} outside [{BASE_PAIRS}, {available}]")
    reproduced = am.p1.reproduce_m2()
    if round(reproduced, 3) != am.p1.M2_VANILLA_AUC:
        raise SystemExit(f"reproduction failed: {reproduced:.4f} != {am.p1.M2_VANILLA_AUC}")
    bad = check_against_item16(analyze(BASE_PAIRS))
    if bad:
        raise SystemExit("P = 44 does not reproduce item 16's analysis.json:\n" + "\n".join(bad[:10]))
    print("P = 44 reproduces item 16's analysis.json (primary, pooled-accuracy, four levels)")
    out = analyze(pairs) if pairs != BASE_PAIRS else analyze(BASE_PAIRS)
    out["reproduction_m2_vanilla_auc"] = reproduced
    out["level"] = am.LEVEL
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    d = out["primary"]["difference"]
    print(f"P={pairs} target {out['primary']['target_accuracy']:.4f}: mp - gdp = {d['estimate']:+.3f} "
          f"[{d['low']:+.3f}, {d['high']:+.3f}] -> {out['primary']['reading']}")


if __name__ == "__main__":
    main()
