"""E4 analysis (STATE.md): metric privacy against global DP at matched accuracy on the second partition.

Calls A1's functions unchanged (``results.cia_v2.frontier.a1.analyze``: ``matched_difference``, ``outcome``,
``config_summary`` via M2) on a run directory, and adds TPR at 5% FPR at matched accuracy
(``results.cia_v4.paper.build_tables.matched_metric``). Levels that are not on disk are skipped.

    uv run --no-sync python -m results.cia_v7.e4_partition.analyze_e4 --out results/cia_v7/e4_partition/analysis.json

Check against the committed A1 (layout 42, R = 32; ``--reproduce`` sets the roots and names):

    ... analyze_e4 --reproduce [--replicates 16]
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.cia.audit_attacks import calibrated_scores
from results.cia_v2.frontier import analyze as m2
from results.cia_v2.frontier.a1 import analyze as a1
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v4.paper.build_tables import matched_metric, tpr

HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parents[1] / "cia_v2" / "frontier"
UNIT = m2.FRONTIER_RATIO  # 0.001546
GDP_LEVELS, MP_LEVELS = (1, 2, 4, 8), (1, 2, 4)
TARGETS = (0.740, 0.660)


def name(prefix, multiple):
    return f"{prefix}-r{multiple:g}x"


def restrict(audit, replicates):
    """The first ``replicates`` replicates of an audit (used on the committed R = 32 data to see R = 16 widths)."""
    k = slice(0, replicates)
    pick = lambda a: None if a is None else a[..., k] if a.ndim == 2 else a[:, k]
    return replace(audit, losses=audit.losses[:, k], membership=audit.membership[:, k],
                   final_accuracy=audit.final_accuracy[k], released_norms=None if audit.released_norms is None
                   else audit.released_norms[k], surrogate_losses=None if audit.surrogate_losses is None
                   else audit.surrogate_losses[:, k], adjusted_losses=None, run_names=audit.run_names[k],
                   min_client_accuracy=None if audit.min_client_accuracy is None else audit.min_client_accuracy[k])


def load_levels(root, prefix, multiples, replicates=None):
    out = {}
    for multiple in multiples:
        try:
            audit = load_audit(root, config=name(prefix, multiple))
        except ValueError as error:
            if "no runs of" in str(error) or "incomplete" in str(error):
                continue
            raise
        out[multiple] = audit if replicates is None else restrict(audit, replicates)
    return out


def points(audits):
    return [SimpleNamespace(scores=calibrated_scores(a.losses, a.membership), membership=a.membership,
                            accuracy=a.final_accuracy) for a in audits]


def analyse(gdp, mp, targets):
    """``gdp`` and ``mp``: {multiple: Audit}. Returns the report dict."""
    report = {"targets": list(targets), "replicates": int(next(iter(gdp.values())).membership.shape[1]),
              "gdp_levels": [], "mp_levels": [], "matched": {}}
    for multiple, audit in gdp.items():
        report["gdp_levels"].append(a1._json(m2.config_summary(audit, noise_ratio=multiple * UNIT)))
    for multiple, audit in mp.items():
        report["mp_levels"].append(a1._json(m2.config_summary(audit, noise_ratio=multiple * UNIT)
                                            | {"formal_mu": None}))
    if not gdp or not mp:
        return report
    g, m = list(gdp.values()), list(mp.values())
    gp, mpp = points(g), points(m)
    for label, ts in (("paper_targets", targets),
                      ("own_targets", [float(gdp[k].final_accuracy.mean()) for k in (2, 4) if k in gdp])):
        report["matched"][label] = {}
        for target in ts:
            result = a1.matched_difference(m, g, target=target)
            tpr5 = matched_metric(mpp, gp, target, metric=tpr(0.05))
            report["matched"][label][f"{target:.3f}"] = a1._json(
                result | {"outcome": a1.outcome(result["difference"]),
                          "tpr5": {k: v for k, v in tpr5.items() if k != "two_way"}})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--gdp-prefix", default="gdp")
    parser.add_argument("--mp-prefix", default="mp")
    parser.add_argument("--reproduce", action="store_true", help="the committed A1/M2 directories and names")
    parser.add_argument("--replicates", type=int, help="restrict to the first R replicates")
    parser.add_argument("--targets", nargs="+", type=float, default=list(TARGETS))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    gdp_root = mp_root = args.root
    if args.reproduce:
        gdp_root, mp_root, args.mp_prefix = FRONTIER / "results", FRONTIER / "a1" / "results", "a1-mp"
    gdp = load_levels(gdp_root, args.gdp_prefix, GDP_LEVELS, args.replicates)
    mp = load_levels(mp_root, args.mp_prefix, MP_LEVELS, args.replicates)
    report = analyse(gdp, mp, tuple(args.targets))
    text = json.dumps(report, indent=2, allow_nan=False, default=float)
    if args.out:
        args.out.write_text(text + "\n")
    m = report["matched"]
    for label, cells in m.items():
        for target, cell in cells.items():
            d = cell["difference"]
            print(f"{label} {target}: {d['estimate']:+.3f} [{d['low']:+.3f},{d['high']:+.3f}] {cell['outcome']}; "
                  f"TPR5 {cell['tpr5']['estimate']:+.3f} [{cell['tpr5']['low']:+.3f},{cell['tpr5']['high']:+.3f}]")
    print("accuracy/AUC:", [(l["config"], round(l["accuracy"]["estimate"], 3), round(l["all"]["auc"]["estimate"], 3))
                           for l in report["gdp_levels"] + report["mp_levels"]])


if __name__ == "__main__":
    main()
