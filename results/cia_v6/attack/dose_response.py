"""A1 item 5: lambda dose-response on the frozen head (CPU). STATE.md has the design.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.dose_response run --workers 12
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.dose_response analyze

Reuses X1's head stage (`results.cia_v5.dispersion_inflation.head`) with only the attacker's lambda and the output folder changed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from results.cia_v5.dispersion_inflation import head

HERE = Path(__file__).resolve().parent
ROOT = HERE / "dose_response"
NEW_LAMBDAS = (2.0, 5.0, 20.0)
ALL_LAMBDAS = (2.0, 5.0, 10.0, 20.0)
LEVELS = (2.0, 4.0)
ARMS = ("mpinf", "mpalt")


def _run(spec):
    lam, arm, level, replicate = spec
    head.LAMBDA = lam
    head.RUNS = ROOT / f"l{lam:g}"
    head.RUNS.mkdir(parents=True, exist_ok=True)
    return head.execute(head.Job(arm, level, replicate))


def specs():
    return [(lam, arm, lv, j) for lam in NEW_LAMBDAS for arm in ARMS for lv in LEVELS for j in range(head.REPLICATES)]


def root_for(lam: float) -> Path:
    return head.RUNS if lam == 10.0 else ROOT / f"l{lam:g}"  # lambda 10 is X1's committed head runs


def analyze() -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, roc_auc

    reference = round(float(roc_auc(*(lambda d: (d["scores"].ravel(), d["member"].ravel()))(head.load("gdp-mu2", head.P5_RUNS)))), 3)
    if reference != 0.639:
        raise SystemExit(f"P5 reproduction failed: {reference}")
    out = {"reproduced_p5_gdp_mu2": reference, "rows": []}
    for lv in LEVELS:
        base = head.load(f"mp-mu{lv:g}", head.P5_RUNS)
        base_auc = float(roc_auc(base["scores"].ravel(), base["member"].ravel()))
        base_d = float(np.mean([np.mean(json.loads(p.read_text())["distance_by_round"])
                                for p in head.P5_RUNS.glob(f"mp-mu{lv:g}_n{head.CLIENTS}_r*.json")]))
        for arm in ARMS:
            for lam in ALL_LAMBDAS:
                root = root_for(lam)
                if lam == 10.0:
                    root = head.RUNS
                d = head.load(f"{arm}-mu{lv:g}", root)
                iv = pair_jackknife(d["scores"], d["member"], roc_auc, level=GATE_LEVEL)
                dist = float(np.mean([np.mean(json.loads(p.read_text())["distance_by_round"])
                                      for p in root.glob(f"{arm}-mu{lv:g}_n{head.CLIENTS}_r*.json")]))
                out["rows"].append({"arm": arm, "level": lv, "lambda": lam, "auc": [iv.estimate, iv.low, iv.high],
                                    "unattacked_auc": base_auc, "accuracy": float(d["accuracy"].mean()),
                                    "noise_ratio": d["mean_noise_std"] / base["mean_noise_std"],
                                    "distance_ratio": dist / base_d, "beyond_3x_filter": bool(dist / base_d > 3.0)})
    (HERE / "dose_response_analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run"); r.add_argument("--workers", type=int, default=12)
    sub.add_parser("analyze")
    a = ap.parse_args()
    if a.command == "run":
        todo = specs()
        print(json.dumps({"jobs": len(todo)}), flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for m in pool.map(_run, todo, chunksize=4):
                print(m, flush=True)
    else:
        for row in analyze()["rows"]:
            print(row["arm"], row["level"], row["lambda"], [round(x, 3) for x in row["auc"]], round(row["noise_ratio"], 3), round(row["distance_ratio"], 2))
