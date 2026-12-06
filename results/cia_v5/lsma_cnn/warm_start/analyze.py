"""S2 warm-start pilot (decision 4(b)): accuracy per round, and the pilot's reading (``STATE.md``).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma_cnn.warm_start.analyze
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from results.cia_v4.every_round import analyze as q1

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CONFIGS = ("s2-warm-free", "s2-warm-r0.003092")
REFERENCES = {"global DP r = 0.003092 (Q1)": (q1.RESULTS, "q1-gdp-r2x"), "vanilla (M2)": (q1.M2_RESULTS, "vanilla")}
REPLICATES = (0, 1, 2, 3)
SWITCH = 10
FLOOR = 0.70


def curves(root: Path, config: str) -> np.ndarray:
    """(replicates 0-3, rounds 0-50) server accuracy."""
    out = []
    for j in REPLICATES:
        files = [f for f in glob.glob(str(root / f"ri-{config}-d2-rep{j:02d}*" / f"ri-{config}-*.json"))
                 if not f.endswith(".evaluation.json")]
        if len(files) != 1:
            raise SystemExit(f"{config} replicate {j}: {len(files)} run files")
        s = json.load(open(files[0]))["server_evaluate_metrics"]
        out.append([s[str(t)]["accuracy"] for t in range(51) if str(t) in s])
    return np.array(out)


def analyze() -> dict:
    out = {"switch_round": SWITCH, "floor": FLOOR, "levels": {}, "references": {}}
    for c in CONFIGS:
        a = curves(RESULTS, c)
        mean = a.mean(axis=0)
        out["levels"][c] = {"mean_per_round": mean.tolist(), "per_replicate_final": a[:, -1].tolist(),
                            "at_switch": float(mean[SWITCH]), "final": float(mean[-1]),
                            "final_at_least_0.70": bool(mean[-1] >= FLOOR),
                            "learns_after_switch": bool(mean[-1] > mean[SWITCH])}
    for name, (root, config) in REFERENCES.items():
        a = curves(root, config)
        out["references"][name] = {"rounds": a.shape[1], "mean_per_round": a.mean(axis=0).tolist(),
                                   "final": float(a.mean(axis=0)[-1])}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    for c, e in o["levels"].items():
        m = e["mean_per_round"]
        print(c, "rounds 0/5/10/11/15/20/30/50:", [round(m[t], 3) for t in (0, 5, 10, 11, 15, 20, 30, 50)],
              "final >= 0.70:", e["final_at_least_0.70"], "learns after switch:", e["learns_after_switch"])
    for n, e in o["references"].items():
        print(n, "final", round(e["final"], 3), "rounds", e["rounds"])
