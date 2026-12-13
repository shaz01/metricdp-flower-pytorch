"""Item 16 analysis: A-7 with a secret participant count at matched accuracy (STATE.md, Amendment 1).

v5's matched-accuracy statistic (``results.cia_v4.paper.build_tables.matched_metric``): each mechanism's calibrated AUC is
interpolated linearly in accuracy at a common target, and the difference is jackknifed over pairs at 97.5%. All worlds are the
laptop's, with a fixed noise denominator. The reading rule is applied to the primary target.

    uv run --no-sync python -m results.cia_v6.a7_matched.analyze_matched [--allow-partial]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import calibrated_scores, pair_jackknife, roc_auc, tpr_at_fpr
from research.cia_roadmap_v3.reanalysis.reanalyze import Scored
from results.cia_v3.paper_setting import analyze as p1
from results.cia_v4.paper.build_tables import matched_metric
from results.cia_v6.a7_fixed_denominator import analyze_fd as fd

HERE = Path(__file__).resolve().parent
NEW, FD = HERE / "results", fd.HERE / "results"
LEVEL, PAIRS, PAIRS_SHARED = 0.975, 44, 20
BAR = 0.05
SECONDARY_TARGET, MARGIN = 0.93, 0.03
# level -> (mechanism, [(root, config), ...]); pairs 0-19 of the shared levels are item 15's
LEVELS = {
    "gdp-0.01": ("gdp", [(FD, "fd-gdp-z0.01"), (NEW, "m-gdp-z0.01")]),
    "gdp-0.024": ("gdp", [(FD, "fd-gdp-z0.024"), (NEW, "m-gdp-z0.024")]),
    "mp-0.01": ("mp", [(FD, "fd-mp-z0.01")]),
    "mp-0.024": ("mp", [(FD, "fd-mp-z0.024"), (NEW, "m-mp-z0.024")]),
    "mp-0.05": ("mp", [(NEW, "m-mp-z0.05")]),
}
PRIMARY = {"gdp": ("gdp-0.01", "gdp-0.024"), "mp": ("mp-0.024", "mp-0.05")}
SECONDARY = {"gdp": ("gdp-0.01", "gdp-0.024"), "mp": ("mp-0.01", "mp-0.024")}


def round_noise(metrics, privacy):
    """The round's noise std; 0 in a collapsed round (v2 A2 owner amendment: nothing is released, the model is unchanged)."""
    if metrics.get("metric-dp-aggregation-collapsed") == 1.0:
        return 0.0
    return metrics[fd.NOISE_KEY[privacy]]


def load_level(name):
    """Arrays of every complete pair of one level: losses, clean losses, membership, IN and OUT accuracy, noise std."""
    ins, outs = {}, {}
    for root, config in LEVELS[name][1]:
        for world, store in (("in", ins), ("out", outs)):
            for pair, run in fd._runs(root, config, world).items():
                if pair in store:
                    raise ValueError(f"{name}: pair {pair} ({world}) appears twice")
                store[pair] = run
    pairs = sorted(set(ins) & set(outs))
    if pairs != list(range(len(pairs))):
        raise ValueError(f"{name}: pairs are not 0..n-1: {pairs}")
    noisy, clean, noise, worlds = [], [], [], []
    for pair in pairs:
        for folder, manifest in (ins[pair], outs[pair]):
            if manifest.get("noise_denominator") != 3:
                raise ValueError(f"{folder}: not a fixed-denominator run")
            rows = {r["round"]: r for r in json.loads((folder / "measurements.json").read_text())}
            noisy.append([rows[r]["noisy_shadow_loss"] for r in p1.ROUNDS])
            clean.append([rows[r]["shadow_loss"] for r in p1.ROUNDS])
            metrics = json.loads((folder / f"{manifest['run_name']}.json").read_text())["train_metrics"]
            noise.append(np.mean([round_noise(metrics[str(r)], manifest["privacy"]) for r in p1.ROUNDS]))
            worlds.append((folder, manifest))
    accuracy, _ = p1.table13_accuracy(worlds)
    return {"noisy": np.array(noisy)[None], "clean": np.array(clean)[None], "noise": np.array(noise)[None],
            "member": np.array([True, False] * len(pairs))[None], "accuracy": accuracy, "pairs": len(pairs)}


def scored(level, pairs, pooled=False):
    """A curve point on the first ``pairs`` pairs. Accuracy: the pair's IN accuracy for both worlds, or each world's own."""
    k = 2 * pairs
    member = level["member"][:, :k]
    acc = level["accuracy"][:k] if pooled else np.repeat(level["accuracy"][:k:2], 2)
    return Scored(calibrated_scores(level["noisy"][:, :k], member), member, acc)


def reading(d):
    if math.isnan(d["estimate"]) or math.isnan(d["low"]):
        return "not testable"
    if d["low"] > 0 and d["estimate"] >= BAR:
        return "metric privacy leaks more"
    if d["low"] >= -BAR and d["high"] <= BAR:
        return "equivalent"
    return "inconclusive"


def compare(levels, names, target, pairs, pooled=False):
    point = {m: [scored(levels[n], pairs, pooled) for n in names[m]] for m in ("gdp", "mp")}
    d = matched_metric(point["mp"], point["gdp"], target, roc_auc)
    tpr = matched_metric(point["mp"], point["gdp"], target, lambda s, m: tpr_at_fpr(s, m, 0.05))
    return {"target_accuracy": target, "pairs": pairs, "metric_privacy_auc": d["mechanism"], "global_dp_auc": d["reference"],
            "difference": {k: d[k] for k in ("estimate", "low", "high")}, "reading": reading(d),
            "tpr5_metric_privacy": tpr["mechanism"], "tpr5_global_dp": tpr["reference"]}


def primary_target(levels, pairs, pooled=False):
    acc = [float(scored(levels[n], pairs, pooled).accuracy.mean()) for n in ("gdp-0.024", "mp-0.05")]
    return max(acc) + MARGIN


def describe(level):
    member, iv = level["member"], lambda s: p1._interval(pair_jackknife(s, member, roc_auc, level=LEVEL))
    scores = calibrated_scores(level["noisy"], member)
    return {"pairs": level["pairs"], "auc": iv(scores), "auc_clean_shadow": iv(calibrated_scores(level["clean"], member)),
            "noise_level_attacker": iv(-level["noise"]), "tpr5": float(tpr_at_fpr(scores, member, 0.05)),
            "accuracy_in": float(level["accuracy"][::2].mean()), "accuracy_out": float(level["accuracy"][1::2].mean()),
            "paper_statistic_median": float(np.median(p1.paper_statistic(level["noisy"], member))),
            "noise_std_in": float(level["noise"][0, ::2].mean()), "noise_std_out": float(level["noise"][0, 1::2].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true", help="use the pairs complete in every primary level; writes nothing")
    args = parser.parse_args()
    reproduced = p1.reproduce_m2()
    if round(reproduced, 3) != p1.M2_VANILLA_AUC:
        raise SystemExit(f"reproduction failed: {reproduced:.4f} != {p1.M2_VANILLA_AUC}")
    levels = {n: load_level(n) for n in LEVELS}
    used = min(levels[n]["pairs"] for names in PRIMARY.values() for n in names)
    if used != PAIRS and not args.allow_partial:
        raise SystemExit(f"primary levels have {used} common pairs, not {PAIRS}")
    out = {"reproduction_m2_vanilla_auc": reproduced, "level": LEVEL, "levels": {n: describe(v) for n, v in levels.items()},
           "primary": compare(levels, PRIMARY, primary_target(levels, used), used),
           "primary_pooled_accuracy": compare(levels, PRIMARY, primary_target(levels, used, True), used, True),
           "secondary": compare(levels, SECONDARY, SECONDARY_TARGET, PAIRS_SHARED)}
    text = json.dumps(out, indent=1)
    if not args.allow_partial:
        (HERE / "analysis.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
