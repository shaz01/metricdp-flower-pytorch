"""S4 part (i): how much client-inference signal lies outside the label mix once clients differ in features.

Real-shadow attacker against the D-1 label-matched surrogate attacker, both calibrated (11 checkpoints), on vanilla
runs of the feature-skewed EuroSAT partition, with the same gap on M2's unskewed vanilla runs. Reproduces M2's vanilla
AUC 0.723 first. No pass or fail (ROADMAP S4).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.premise.analyze
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.cia.audit_attacks import (GATE_LEVEL, calibrated_scores, pair_jackknife, pair_jackknife_difference,
                                           roc_auc, tpr_at_fpr)
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v4.every_round import analyze as q1

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONFIG = "s4-vanilla-skew"


def summary(audit) -> dict:
    member = audit.membership
    real = calibrated_scores(audit.losses, member)
    surrogate = calibrated_scores(audit.surrogate_losses, member)
    out = {"accuracy": float(audit.final_accuracy.mean())}
    for name, s in (("real_shadow", real), ("d1_surrogate", surrogate)):
        iv = pair_jackknife(s, member, roc_auc, level=GATE_LEVEL)
        out[name] = {"auc": [iv.estimate, iv.low, iv.high], "tpr_1pct": tpr_at_fpr(s, member, 0.01),
                     "tpr_5pct": tpr_at_fpr(s, member, 0.05)}
    gap = pair_jackknife_difference(surrogate, member, real, member, roc_auc, level=GATE_LEVEL)
    out["surrogate_minus_real"] = [gap.estimate, gap.low, gap.high]
    return out


def analyze() -> dict:
    plain = load_audit(q1.M2_RESULTS, config="vanilla")
    reproduced = round(float(roc_auc(calibrated_scores(plain.losses, plain.membership).ravel(),
                                     plain.membership.ravel())), 3)
    if reproduced != 0.723:
        raise SystemExit(f"M2 vanilla reproduction failed: {reproduced}")
    skew = summary(load_audit(RESULTS, config=CONFIG))
    out = {"reproduced_m2_vanilla_auc": reproduced, "unskewed_m2": summary(plain), "feature_skewed": skew,
           "attacker_validated": skew["real_shadow"]["auc"][0] >= 0.65}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=1, default=float))
