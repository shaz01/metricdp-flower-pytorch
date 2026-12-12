"""FEMNIST by writer (item 10): the vanilla gate, A-3 at matched accuracy and the D-1 surrogate test (STATE.md).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.femnist.analyze --root <results> --stage gate|fill|full
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import GATE_LEVEL, calibrated_scores, pair_jackknife, roc_auc, tpr_at_fpr
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1
from results.cia_v4.paper.build_tables import dprime, matched_metric
from results.cia_v5.premise.analyze import summary as surrogate_summary

HERE = Path(__file__).resolve().parent
LEVELS = ("0.5x", "1x", "2x", "4x", "8x", "16x")
VALID, TRANSFERS, STEP, EQUIVALENCE = 0.65, 0.40, 0.05, 0.03
METRIC_PRIVACY_ONLY = {"0.5x"}  # Amendment 4 (decision 7)


def reproduce():
    """EuroSAT through the same loader first: M2's vanilla 0.723 and P3's metric privacy 1x 0.706."""
    vanilla = load_audit(q1.M2_RESULTS, config="vanilla")
    mp = p3.standard_checkpoints(load_audit(q1.P3_RESULTS, config="p3-mp-r1x"))
    got = [round(float(roc_auc(calibrated_scores(a.losses, a.membership).ravel(), a.membership.ravel())), 3) for a in (vanilla, mp)]
    if got != [0.723, 0.706]:
        raise SystemExit(f"EuroSAT reproduction failed: {got}")
    return got


def interval(scores, member):
    iv = pair_jackknife(scores, member, roc_auc, level=GATE_LEVEL)
    return [iv.estimate, iv.low, iv.high]


def level(audit):
    s = p3.scored(audit)
    return {"accuracy": float(np.mean(s.accuracy)), "auc": interval(s.scores, s.membership), "tpr_1pct": float(tpr_at_fpr(s.scores, s.membership, 0.01)),
            "tpr_5pct": float(tpr_at_fpr(s.scores, s.membership, 0.05))}


def gate(root):
    out = surrogate_summary(load_audit(root, config="femnist-vanilla"))
    out["attacker_validated"] = bool(out["real_shadow"]["auc"][0] >= VALID)
    return out


def accuracy(root, config):
    return float(load_audit(root, config=config).final_accuracy.mean())


def fill_levels(root):
    """M2's rule on global DP's accuracy only; also whether the design transfers (lowest-noise accuracy at least 0.40)."""
    a = {lv: accuracy(root, f"femnist-gdp-{lv}") for lv in ("1x", "4x", "16x")}
    fill = (["2x"] if a["1x"] - a["4x"] > STEP else []) + (["8x"] if a["4x"] - a["16x"] > STEP else [])
    return {"global_dp_accuracy": a, "transfers": a["1x"] >= TRANSFERS, "fill": fill}


def targets(gdp_accuracy):
    """Two targets from global DP's accuracy only (STATE.md Amendment 3): its 4x accuracy, and its 2x accuracy (or the 1x-4x midpoint)."""
    second = gdp_accuracy["2x"] if "2x" in gdp_accuracy else (gdp_accuracy["1x"] + gdp_accuracy["4x"]) / 2
    return [gdp_accuracy["4x"], second]


def verdict(d):
    if not np.isfinite([d["estimate"], d["low"], d["high"]]).all():
        return "not testable"
    if d["low"] >= -EQUIVALENCE and d["high"] <= EQUIVALENCE:
        return "equivalent within 0.03"
    return "metric privacy leaks more" if d["low"] > 0 else "metric privacy leaks less" if d["high"] < 0 else "inconclusive"


def full(root):
    out = {"vanilla": gate(root), "global_dp": {}, "metric_privacy": {}, "matched": []}
    points = {"gdp": [], "mp": []}
    for mech, key in (("gdp", "global_dp"), ("mp", "metric_privacy")):
        for lv in LEVELS:
            if any(Path(root).glob(f"ri-femnist-{mech}-{lv}-d*")):
                audit = load_audit(root, config=f"femnist-{mech}-{lv}")
                out[key][lv] = level(audit)
                points[mech].append(p3.scored(audit))
    if not set(out["global_dp"]) <= set(out["metric_privacy"]):
        raise SystemExit("a global DP level has no metric privacy counterpart")
    if set(out["metric_privacy"]) - set(out["global_dp"]) - METRIC_PRIVACY_ONLY:
        raise SystemExit("unexpected metric-privacy-only level")
    for t in targets({lv: v["accuracy"] for lv, v in out["global_dp"].items()}):
        d = matched_metric(points["mp"], points["gdp"], t, roc_auc, two_way=True)
        row = {"target": t, "metric_privacy_auc": d["mechanism"], "global_dp_auc": d["reference"],
               "difference": {k: d[k] for k in ("estimate", "low", "high")}, "two_way": d["two_way"], "verdict": verdict(d)}
        row["dprime_ratio"] = dprime(d["mechanism"]) / dprime(d["reference"]) if d["reference"] >= 0.55 else None
        out["matched"].append(row)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=("gate", "fill", "full"), required=True)
    args = parser.parse_args()
    if args.stage == "gate":
        out = gate(args.root)
    elif args.stage == "fill":
        out = fill_levels(args.root)
    else:
        out = {"reproduced_eurosat": reproduce(), **full(args.root)}
    (HERE / f"analysis_{args.stage}.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
