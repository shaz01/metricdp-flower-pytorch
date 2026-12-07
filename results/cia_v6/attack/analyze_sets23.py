"""A1 sets 2 and 3 analysis (EuroSAT, P3 design: design_seed 2, R = 32, every round logged).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.analyze_sets23

Same statistics as v5 X1 (`results/cia_v5/dispersion_inflation/eurosat.py`): standard 11-checkpoint attacker, pair jackknife at 97.5%,
attacked minus vanilla (M2) with the pre-registered reading "configured protection removed" if the interval lies above -0.02. Adds per-run
stealth compliance (share of rounds with d_t <= 3x the honest median; decision 6) and the noise ratio against the unattacked twin.
Reproduces v5 X1's inflated 2x AUC (0.719) through the shared loader first (via q1.reproduce()).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc, tpr_at_fpr
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1
from results.cia_v5.dispersion_inflation.predict import noise_rounds, run_files
from results.cia_v6.attack import stealth

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONFIGS = {  # config -> (unattacked twin, its root)
    "a1-stealth-r2x": ("p3-mp-r2x", q1.P3_RESULTS), "a1-stealth-r4x": ("q1-mp-r4x", q1.RESULTS),
    "a1-stealthalt-r2x": ("p3-mp-r2x", q1.P3_RESULTS), "a1-stealthalt-r4x": ("q1-mp-r4x", q1.RESULTS),
    "a1-pm-inf10-r2x": ("p3-mp-r2x", q1.P3_RESULTS), "a1-pm-inf10-r4x": ("q1-mp-r4x", q1.RESULTS),
}
WITHIN = 0.02


def available(config: str) -> bool:
    return len(list(RESULTS.glob(f"ri-{config}-*/complete.json"))) == 32


def compliance_summary(config: str) -> dict | None:
    if not config.startswith("a1-stealth"):
        return None
    shares, maxima = [], []
    for run in run_files(RESULTS, config):
        c = stealth.compliance(run)
        shares.append(c["share_at_most_3"]); maxima.append(c["max"])
    return {"mean_share_rounds_within_3x": float(np.mean(shares)), "runs_fully_within_3x": int(np.sum(np.array(shares) == 1.0)),
            "runs": len(shares), "max_ratio": float(np.max(maxima))}


def analyze() -> dict:
    reproduced = q1.reproduce()
    vanilla = p3.scored(load_audit(q1.M2_RESULTS, config="vanilla"))
    out = {"reproduced": reproduced, "vanilla_auc": float(roc_auc(vanilla.scores.ravel(), vanilla.membership.ravel())),
           "stealth_lambda": json.loads((HERE / "stealth_lambda.json").read_text()), "configs": {},
           "pending": [c for c in CONFIGS if not available(c)]}
    for config, (base, root) in CONFIGS.items():
        if not available(config):
            continue
        s11 = p3.scored(p3.standard_checkpoints(load_audit(RESULTS, config=config)))
        b11 = p3.scored(p3.standard_checkpoints(load_audit(root, config=base)))
        iv = pair_jackknife(s11.scores, s11.membership, roc_auc, level=GATE_LEVEL)
        diff = pair_jackknife_difference(s11.scores, s11.membership, vanilla.scores, vanilla.membership, roc_auc, level=GATE_LEVEL)
        vs_twin = pair_jackknife_difference(s11.scores, s11.membership, b11.scores, b11.membership, roc_auc, level=GATE_LEVEL)
        std = float(np.mean([noise_rounds(r)[0].mean() for r in run_files(RESULTS, config)]))
        base_std = float(np.mean([noise_rounds(r)[0].mean() for r in run_files(root, base)]))
        out["configs"][config] = {
            "accuracy": float(s11.accuracy.mean()), "unattacked_accuracy": float(b11.accuracy.mean()),
            "auc_11": [iv.estimate, iv.low, iv.high], "unattacked_auc_11": float(roc_auc(b11.scores.ravel(), b11.membership.ravel())),
            "tpr_1pct": tpr_at_fpr(s11.scores, s11.membership, 0.01), "tpr_5pct": tpr_at_fpr(s11.scores, s11.membership, 0.05),
            "mean_noise_std": std, "unattacked_mean_noise_std": base_std, "noise_ratio": std / base_std,
            "attacked_minus_vanilla": [diff.estimate, diff.low, diff.high],
            "attacked_minus_unattacked": [vs_twin.estimate, vs_twin.low, vs_twin.high],
            "configured_protection_removed": bool(diff.low >= -WITHIN), "stealth": compliance_summary(config)}
    (HERE / "analysis_sets23.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    print(json.dumps({k: v for k, v in o.items() if k != "reproduced"}, indent=1, default=float))
