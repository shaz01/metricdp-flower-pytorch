"""P3: matched TPR at 5% FPR (MP minus GDP) for the cells missing from reports/cia_v4_paper_tables.md.

Reuses results.cia_v4.paper.build_tables.matched_metric and tpr (the code path behind that table's TPR column).
AUC differences are reproduced first against the committed values; a mismatch aborts that cell.

    PYTHONPATH="$PWD" uv run --no-sync python results/cia_v7/p3_tpr/compute_tpr.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import roc_auc, tpr_at_fpr
from experiments.frozen_head import formal_cia as fc
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1
from results.cia_v4.paper.build_tables import matched_metric, tpr
from results.cia_v6.attack import small_head as sh
from results.cia_v6.femnist import analyze as fem

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LEVELS_FEM = fem.LEVELS


def fmt(d):
    return f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]"


def cell(name, mp, gdp, target, committed):
    auc = matched_metric(mp, gdp, target, roc_auc)
    got = fmt(auc)
    out = {"cell": name, "target": target, "auc_diff": got, "auc_committed": committed,
           "auc_mp": auc["mechanism"], "auc_gdp": auc["reference"], "auc_reproduced": got == committed}
    if got != committed:
        print("MISMATCH", name, got, committed)
        return out
    for fpr in (0.05, 0.01):
        d = matched_metric(mp, gdp, target, tpr(fpr))
        out[f"tpr{int(fpr * 100)}_diff"] = fmt(d)
        out[f"tpr{int(fpr * 100)}_mp"] = d["mechanism"]
        out[f"tpr{int(fpr * 100)}_gdp"] = d["reference"]
    print(out["cell"], target, got, "| TPR5", out["tpr5_diff"], "| TPR1", out["tpr1_diff"])
    return out


def negatives(points):
    p = points[0]
    neg = int((~p.membership).sum())
    return {"negatives_per_config": neg, "positives_per_config": int(p.membership.sum()),
            "fp_at_1pct": neg * 0.01, "fp_at_5pct": neg * 0.05}


def main():
    res = {"cells": [], "negatives": {}}
    # (a) frozen head, 6 clients
    data = {"vanilla": sh.load("vanilla")}
    for m in sh.MECHANISMS:
        for lv in sh.LEVELS:
            data[f"{m}-mu{lv:g}"] = sh.load(f"{m}-mu{lv:g}")
    van = data["vanilla"]

    def curve(prefix):
        return [fc.Point(data[f"{prefix}-mu{lv:g}"]["scores"], data[f"{prefix}-mu{lv:g}"]["member"],
                         data[f"{prefix}-mu{lv:g}"]["accuracy"]) for lv in sh.LEVELS] + \
               [fc.Point(van["scores"], van["member"], van["accuracy"])]
    mp, gdp = curve("mp"), curve("gdp")
    tg = json.loads((Path(sh.HERE) / "small_head_targets.json").read_text())["targets"]
    for t, c in zip(tg, ("+0.007 [+0.002, +0.012]", "-0.013 [-0.017, -0.009]")):
        res["cells"].append(cell("Frozen head, 6 clients", mp, gdp, t, c))
    res["negatives"]["frozen_head_6"] = negatives(mp)
    # (b) FEMNIST by writer
    root = REPO / "results/cia_v6/femnist/results"
    pts = {"gdp": [], "mp": []}
    gdp_acc = {}
    for mech in ("gdp", "mp"):
        for lv in LEVELS_FEM:
            if any(root.glob(f"ri-femnist-{mech}-{lv}-d*")):
                a = load_audit(root, config=f"femnist-{mech}-{lv}")
                pts[mech].append(p3.scored(a))
                if mech == "gdp":
                    gdp_acc[lv] = float(a.final_accuracy.mean())
    tf = fem.targets(gdp_acc)  # [gdp 4x accuracy, second]
    committed = {0: "-0.033 [-0.064, -0.002]", 1: "-0.003 [-0.016, +0.011]"}
    for i, t in enumerate(tf):
        res["cells"].append(cell("FEMNIST by writer", pts["mp"], pts["gdp"], t, committed[i]))
    res["negatives"]["femnist"] = negatives(pts["mp"])
    # (c) EuroSAT dispersion inflation, unattacked rows
    pairs = {"2x": ("x1-mp-r2x-inf10", "p3-mp-r2x", q1.P3_RESULTS, 0.166), "4x": ("x1-mp-r4x-inf10", "q1-mp-r4x", q1.RESULTS, 0.160)}
    res["eurosat"] = {}
    from results.cia_v5.dispersion_inflation import eurosat as ex
    for k, (att, base, root2, expect) in pairs.items():
        e = {}
        if ex.available(att):
            a = p3.scored(p3.standard_checkpoints(load_audit(ex.RESULTS, config=att)))
            e["attacked_tpr5"] = float(tpr_at_fpr(a.scores, a.membership, 0.05))
            e["attacked_tpr1"] = float(tpr_at_fpr(a.scores, a.membership, 0.01))
        b = p3.scored(p3.standard_checkpoints(load_audit(root2, config=base)))
        e["attacked_reproduced"] = f"{e.get('attacked_tpr5', float('nan')):.3f}" == f"{expect:.3f}"
        e["unattacked_tpr5"] = float(tpr_at_fpr(b.scores, b.membership, 0.05))
        e["unattacked_tpr1"] = float(tpr_at_fpr(b.scores, b.membership, 0.01))
        e["unattacked_auc"] = float(roc_auc(b.scores.ravel(), b.membership.ravel()))
        e["negatives"] = int((~b.membership).sum())
        res["eurosat"][k] = e
        print("EuroSAT", k, e)
    (HERE / "tpr.json").write_text(json.dumps(res, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
