"""S2 pilot selection (``STATE.md``, protocol): accuracy only, fixed before any run.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma_cnn.pilot
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
VARIANTS = {"sliced": "s2-pilot-sliced", "onestep": "s2-pilot-onestep"}
PILOT_R = 0.003092
LEVELS = (0.0, 0.001546, 0.003092, 0.006184)
LOW_LEVELS = (0.0, 0.000773, 0.001546, 0.003092)
FLOOR = 0.66


def final_accuracy(config: str) -> list[float]:
    out = []
    for f in sorted(glob.glob(str(RESULTS / f"ri-{config}-*" / f"ri-{config}-*eurosat_cnn.json"))):
        s = json.load(open(f))["server_evaluate_metrics"]
        out.append(float(s[max(s, key=int)]["accuracy"]))
    return out


def select() -> dict:
    acc = {}
    for name, prefix in VARIANTS.items():
        for tag in ("free", f"r{PILOT_R}"):
            values = final_accuracy(f"{prefix}-{tag}")
            if len(values) != 4:
                raise SystemExit(f"{prefix}-{tag}: {len(values)} of 4 pilot runs")
            acc[f"{name}|{tag}"] = float(np.mean(values))
    noisy = {n: acc[f"{n}|r{PILOT_R}"] for n in VARIANTS}
    chosen = "onestep" if noisy["onestep"] > noisy["sliced"] else "sliced"
    levels = LEVELS if noisy[chosen] >= FLOOR else LOW_LEVELS
    out = {"accuracy": acc, "chosen": chosen, "levels": list(levels),
           "local_steps": 1 if chosen == "onestep" else 0,
           "rule": "higher mean final accuracy at r = 0.003092 (tie: sliced); low levels if below 0.66"}
    (HERE / "pilot.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(select(), indent=1))
    sys.exit(0)
