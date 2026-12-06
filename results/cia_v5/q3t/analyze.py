"""Q3-T: Z1's blind schedule attackers on the composite at 100 rounds, against the Gaussian model (``STATE.md``).

Reproduces v4 Z1's C1 gate (-0.095 [-0.137, -0.053]) first. Gate G-Q3: the best blind attacker alone (Z1's
"_only" statistics, the quantity the model describes) at each level; "confirmed" if the model's blind AUC at
T = 100, computed with the contrast measured in these runs, lies inside that attacker's 97.5% level interval at both
levels, else "model rejected". Reported: blind attackers combined with the standard view (every 5th round), the
known-schedule (T-B) attacker, the standard attacker, accuracy at 100 rounds, and v4's out-of-sample prediction
(0.571 and 0.547, with the 50-round contrast).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.q3t.analyze
"""

from __future__ import annotations

import json
from pathlib import Path

from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from research.cia_roadmap_v4.diagnostics import diagnostics as z1
from results.cia_v3.robustness import analyze as p3

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONFIGS = ("q3t-comp-r0.000773", "q3t-comp-r0.003092")
V4_PREDICTION = {"q3t-comp-r0.000773": 0.571, "q3t-comp-r0.003092": 0.547}


def analyze() -> dict:
    reproduced = z1._check("c1", tuple(round(x, 3) for x in p3.reproduce_c1()))
    every = [rz.load_config(RESULTS, name) for name in CONFIGS]
    attackers = {"standard_every5": [p3.scored(p3.standard_checkpoints(c.audit)) for c in every],
                 "known_schedule_TB": [p3.every_round_scored(c) for c in every],
                 "all_rounds": [p3.scored(c.audit) for c in every]}
    blind = [z1.blind_statistics(c.audit.losses, c.sampling_rate) for c in every]
    for key in blind[0]:
        attackers[f"blind_{key}_only"] = [z1.with_feature(c.audit, b[key], only=True) for c, b in zip(every, blind)]
        attackers[f"blind_{key}+every5"] = [z1.with_feature(c.audit, b[key]) for c, b in zip(every, blind)]
    levels = {name: {c.name: z1.level_auc(p) for c, p in zip(every, points)} for name, points in attackers.items()}
    signal = [z1.per_round_signal(c) for c in every]
    rounds = max(every[0].audit.rounds)  # 100 for Q3-T
    model = {row["level"]: row for row in z1.analytic_model(signal, every[0].sampling_rate, rounds=(rounds,))}
    gate = {}
    for c in every:
        only = {k: v[c.name] for k, v in levels.items() if k.startswith("blind_") and k.endswith("_only")}
        best = max(only, key=lambda k: only[k]["estimate"])
        pred = model[c.name]["blind_auc"]
        inside = only[best]["low"] <= pred <= only[best]["high"]
        gate[c.name] = {"best_blind_attacker": best, "auc": only[best], "model_blind_auc": pred,
                        "contrast": model[c.name]["contrast"], "v4_prediction": V4_PREDICTION[c.name],
                        "prediction_inside": bool(inside)}
    outcome = "confirmed" if all(g["prediction_inside"] for g in gate.values()) else "model rejected"
    out = {"reproduced": reproduced, "outcome": outcome, "gate": gate, "levels": levels, "signal": signal,
           "accuracy": {c.name: float(c.audit.final_accuracy.mean()) for c in every}}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    print(json.dumps({k: o[k] for k in ("reproduced", "outcome", "gate", "accuracy")}, indent=1, default=float))
