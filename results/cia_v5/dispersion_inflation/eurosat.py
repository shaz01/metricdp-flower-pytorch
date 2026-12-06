"""Roadmap v5 X1 EuroSAT stage: dispersion inflation (lambda = 10) against metric privacy and repair (a).

P3's design (``design_seed = 2``, ``R = 32``, every round logged). Outcome rule (``STATE.md``): "configured protection
removed" if the attacked AUC is within 0.02 of vanilla's (M2, same design) by the pair jackknife at 97.5%, read as the
interval of (attacked - vanilla) lying above -0.02. Standard 11-checkpoint attacker (the vanilla runs have 11); the
51-round attacker is reported for the attacked runs. Also: matched accuracy against global DP (Q1, 11 checkpoints).
Reproduces P3's metric privacy 1x AUC 0.706 first.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.dispersion_inflation.eurosat
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc, tpr_at_fpr
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1
from results.cia_v5.dispersion_inflation.predict import noise_rounds, run_files

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ATTACKED = {"x1-mp-r2x-inf10": ("p3-mp-r2x", q1.P3_RESULTS), "x1-mp-r4x-inf10": ("q1-mp-r4x", q1.RESULTS),
            "x1-mpclip-r4x-inf10": ("q1-mp-r4x", q1.RESULTS)}
WITHIN = 0.02
TARGETS = (0.740, 0.660)


def available(config: str) -> bool:
    return len(list(RESULTS.glob(f"ri-{config}-*/complete.json"))) == 32


def analyze() -> dict:
    reproduced = q1.reproduce()
    vanilla = p3.scored(load_audit(q1.M2_RESULTS, config="vanilla"))
    gdp = [p3.scored(p3.standard_checkpoints(load_audit(q1.RESULTS, config=n))) for n in list(q1.GDP) + list(q1.EXTENSION)]
    out = {"reproduced": reproduced, "vanilla_auc": float(roc_auc(vanilla.scores.ravel(), vanilla.membership.ravel())),
           "configs": {}, "dropped": [c for c in ATTACKED if not available(c)]}
    for config, (base, root) in ATTACKED.items():
        if not available(config):
            continue
        audit = load_audit(RESULTS, config=config)
        s11 = p3.scored(p3.standard_checkpoints(audit))
        s51 = p3.scored(audit)
        b11 = p3.scored(p3.standard_checkpoints(load_audit(root, config=base)))
        iv = pair_jackknife(s11.scores, s11.membership, roc_auc, level=GATE_LEVEL)
        diff = pair_jackknife_difference(s11.scores, s11.membership, vanilla.scores, vanilla.membership, roc_auc,
                                         level=GATE_LEVEL)
        runs = run_files(RESULTS, config)
        std = float(np.mean([noise_rounds(r)[0].mean() for r in runs]))
        base_std = float(np.mean([noise_rounds(r)[0].mean() for r in run_files(root, base)]))
        entry = {"accuracy": float(s11.accuracy.mean()), "unattacked_accuracy": float(b11.accuracy.mean()),
                 "auc_11": [iv.estimate, iv.low, iv.high],
                 "unattacked_auc_11": float(roc_auc(b11.scores.ravel(), b11.membership.ravel())),
                 "auc_51": float(roc_auc(s51.scores.ravel(), s51.membership.ravel())),
                 "tpr_1pct": tpr_at_fpr(s11.scores, s11.membership, 0.01),
                 "tpr_5pct": tpr_at_fpr(s11.scores, s11.membership, 0.05),
                 "mean_noise_std": std, "unattacked_mean_noise_std": base_std, "noise_ratio": std / base_std,
                 "attacked_minus_vanilla": [diff.estimate, diff.low, diff.high],
                 "configured_protection_removed": bool(diff.low >= -WITHIN)}
        out["configs"][config] = entry
    attacked = [p3.scored(p3.standard_checkpoints(load_audit(RESULTS, config=c)))
                for c in ("x1-mp-r2x-inf10", "x1-mp-r4x-inf10") if available(c)]
    out["matched_vs_gdp"] = {}
    if len(attacked) == 2:
        for t in TARGETS:
            r = rz.matched(attacked + [vanilla], gdp + [vanilla], t)
            out["matched_vs_gdp"][f"{t:.3f}"] = {"mechanism_auc": r["mechanism_auc"], "reference_auc": r["reference_auc"],
                                                 **r["gate"]}
    (HERE / "eurosat_analysis.json").write_text(json.dumps(out, indent=1, default=float, allow_nan=True) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    print(json.dumps({k: v for k, v in o.items() if k != "reproduced"}, indent=1, default=float))
