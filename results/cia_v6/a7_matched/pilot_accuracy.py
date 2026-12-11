"""Item 16 accuracy pilot: metric privacy's IN accuracy (last-5-round mean) at each pilot `z`, and the matched `z_mp` (STATE.md).

    uv run --no-sync python -m results.cia_v6.a7_matched.pilot_accuracy [--write]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from results.cia_v3.paper_setting import analyze as p1

HERE = Path(__file__).resolve().parent
TARGET = 0.672  # global DP z = 0.024, IN accuracy (P1)
TOLERANCE = 0.03


def accuracies(root):
    found = {}
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        if not manifest["config"].startswith("pilot-mp-z") or not (path.parent / "complete.json").exists():
            continue
        found.setdefault(manifest["noise_multiplier"], []).append((path.parent, manifest))
    return ({z: float(np.mean(p1.table13_accuracy(runs)[0])) for z, runs in found.items()},
            {z: len(runs) for z, runs in found.items()})


def interpolate(acc):
    zs = sorted(acc)
    for lo, hi in zip(zs, zs[1:]):
        if (acc[lo] - TARGET) * (acc[hi] - TARGET) <= 0 and acc[lo] != acc[hi]:
            t = (acc[lo] - TARGET) / (acc[lo] - acc[hi])
            z = math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo)))
            return float(f"{z:.2g}")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE / "pilot")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    acc, n = accuracies(args.root)
    z_mp = interpolate(acc)
    out = {"target_accuracy": TARGET, "accuracy_by_z": {str(z): a for z, a in sorted(acc.items())}, "runs_by_z": {str(z): k for z, k in n.items()},
           "z_mp": z_mp}
    print(json.dumps(out, indent=1))
    if args.write and z_mp is not None:
        (HERE / "pilot_accuracy.json").write_text(json.dumps(out, indent=1) + "\n")
        (HERE / "z_mp.txt").write_text(f"{z_mp:g}\n")


if __name__ == "__main__":
    main()
