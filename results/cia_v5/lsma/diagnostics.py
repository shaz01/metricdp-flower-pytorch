"""S1 post-gate diagnostics (reported, never gated; the gate is G-S1 in ``analysis.json``).

Why LSMA without server noise is near chance (0.540) while the arm-5 control is at 0.898. Two checks:

1. **Exact counts** (arm ``lsmax``): LSMA with the true holder counts, no count noise. If AUC returns towards the
   control's, the protection comes from the once-released count noise, which rescales every class's step by a random
   per-run factor, rather than from the across-client normalization.
2. **Class-relative attacker** (``rel``): the shadow loss minus the label-mix surrogate's loss (public records with the
   target's label mix) at each checkpoint, calibrated as the others. It cancels run-level class movements (including
   the count-noise rescaling) and keeps the target's own within-class signal.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma.diagnostics
"""

from __future__ import annotations

import json
import math

import numpy as np

from results.cia_v5.lsma import screen as s

ARMS = ("gdp", "mp", "pn", "lsma", "ctrl", "lsmax")
TARGETS = (0.843, 0.714)


def main() -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, calibrated_scores, pair_jackknife, roc_auc
    from experiments.frozen_head import formal_cia as fc

    data = {c: s.arrays(s.load_records(c)) for a in ARMS for c in s.configs(a)}
    scores = {}
    for c, a in data.items():
        sc = s.attack_scores(a)
        sc["rel_class_relative"] = calibrated_scores(a["pooled"] - a["labelmix"], a["member"])
        scores[c] = sc
    attackers = list(next(iter(scores.values())))
    levels = {c: {"accuracy": float(data[c]["accuracy"].mean()),
                  **{k: pair_jackknife(scores[c][k], data[c]["member"], roc_auc, level=GATE_LEVEL).estimate
                     for k in attackers}} for c in data}

    def curve(arm, k):
        return [fc.Point(scores[c][k], data[c]["member"], data[c]["accuracy"]) for c in s.configs(arm)]

    matched = {}
    for t in TARGETS:
        for k in attackers:
            for a, b in (("lsma", "gdp"), ("lsma", "ctrl"), ("lsma", "pn"), ("lsmax", "gdp"), ("lsmax", "lsma"),
                         ("lsmax", "ctrl")):
                r = fc.matched(curve(a, k), curve(b, k), t, resamples=200)
                matched[f"{t:.3f}|{a}-{b}|{k}"] = {"mechanism_auc": r["mechanism_auc"],
                                                   "reference_auc": r["reference_auc"],
                                                   "testability": r["testability"], **r["gate"]}
    released = {}
    for c in s.configs("lsma"):
        recs = s.load_records(c)
        ratio = np.array([np.array(r["mechanism_stats"]["true_counts"]) / np.array(r["mechanism_stats"]["released_counts"])
                          for r in recs])
        released[c] = {"true_over_released_mean": float(ratio.mean()), "true_over_released_sd": float(ratio.std())}
    out = {"levels": levels, "matched": matched, "count_scaling": released,
           "note": "diagnostic only; two-way bootstrap at 200 resamples; the gate is analysis.json"}
    s.HERE.joinpath("diagnostics.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


if __name__ == "__main__":
    out = main()
    for c, e in out["levels"].items():
        print(f"{c:12s} acc {e['accuracy']:.3f} " + " ".join(f"{k[:3]} {v:.3f}" for k, v in e.items() if k != "accuracy"))
    for k, v in out["matched"].items():
        if not math.isnan(v["estimate"]):
            print(f"{k:45s} {v['mechanism_auc']:.3f} {v['reference_auc']:.3f} {v['estimate']:+.3f} "
                  f"[{v['low']:+.3f}, {v['high']:+.3f}]")
    print(json.dumps(out["count_scaling"], indent=0))
