"""A1 set 2: the stealth criterion (ROADMAP decision 6) from logged pairwise distances.

Per round, ``ratio = d_t / (median pairwise distance among the honest clients)`` where ``d_t`` is the largest pairwise
distance among all submitted models (the quantity metric privacy divides by). The stealth limit is ratio <= 3.

    choose   the pilot: replicate 0 at metric privacy 2x for lambda in LAMBDAS (50 rounds each); the largest lambda whose
             maximum ratio over the rounds is at most MARGIN x LIMIT (2.8); writes ``stealth_lambda.json``.
    compliance(run json) per-run share of rounds with ratio <= 3 and the maximum.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAMBDAS = (2.0, 2.5, 3.0, 3.5)
LIMIT, MARGIN = 3.0, 2.8
ATTACKER = 0  # the lowest-numbered non-candidate slot (results.cia_v2.randomized_inclusion.runner)


def ratios(run: dict, attacker: int = ATTACKER) -> np.ndarray:
    out = []
    tm = run["train_metrics"]
    for r in sorted(tm, key=int):
        m = tm[r]
        d = np.array(m["metric-dp-pairwise-distances"], dtype=float)
        i, j = np.array(m["metric-dp-pairwise-client-i"]), np.array(m["metric-dp-pairwise-client-j"])
        honest = (i != attacker) & (j != attacker)
        out.append(d.max() / np.median(d[honest]))
    return np.array(out)


def compliance(run: dict, attacker: int = ATTACKER) -> dict:
    x = ratios(run, attacker)
    return {"share_at_most_3": float(np.mean(x <= LIMIT)), "max": float(x.max()), "median": float(np.median(x))}


def run_json(root: Path, config: str, replicate: int) -> dict:
    files = [f for f in glob.glob(str(root / f"ri-{config}-*rep{replicate:02d}__*" / "ri-*.json")) if not f.endswith(".evaluation.json")]
    if len(files) != 1:
        raise FileNotFoundError(f"{config} rep {replicate}: {len(files)} run files under {root}")
    return json.loads(Path(files[0]).read_text())


def choose(root: Path = HERE / "pilot") -> dict:
    stats = {}
    for lam in LAMBDAS:
        stats[str(lam)] = compliance(run_json(root, f"a1-pilot-l{lam:g}", 0))
    ok = [lam for lam in LAMBDAS if stats[str(lam)]["max"] <= MARGIN]
    out = {"lambdas": stats, "rule": f"largest lambda with max ratio <= {MARGIN}",
           "stealth_lambda": max(ok) if ok else None}
    (HERE / "stealth_lambda.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(choose(), indent=1))
