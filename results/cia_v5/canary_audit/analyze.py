"""Roadmap v5 X2: the one-shot canary estimate (Andrew et al. 2024) for global DP and metric privacy (``STATE.md``).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.canary_audit.analyze
"""

from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

from metricdp_pytorch.private_metric_strategy import gaussian_epsilon

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
LEVELS = {"r1x": 0.001546, "r2x": 0.003092, "r4x": 0.006184}
ARMS = ("gdp", "mp", "mpin")
DELTA = 1e-5
TARGETS = (0.740, 0.660)
VALIDATION = 0.30


def config_name(arm: str, level: str) -> str:
    return f"x2-{arm}-{level}"


def run_record(path: str) -> dict:
    d = json.load(open(path))
    tm = d["train_metrics"]
    rounds = sorted(tm, key=int)
    obs = np.array([tm[r]["canary-cos-observed"] for r in rounds])
    uno = np.array([tm[r]["canary-cos-unobserved"] for r in rounds])
    norm = np.array([tm[r]["canary-change-norm"] for r in rounds])
    final_mu = (obs[-1].mean() - uno[-1].mean()) / uno[-1].std(ddof=1)
    dot_o, dot_u = obs * norm[:, None], uno * norm[:, None]
    inc_o = np.diff(np.vstack([np.zeros(obs.shape[1]), dot_o]), axis=0)
    inc_u = np.diff(np.vstack([np.zeros(uno.shape[1]), dot_u]), axis=0)
    per_round = (inc_o.mean(axis=1) - inc_u.mean(axis=1)) / inc_u.std(axis=1, ddof=1)
    server = d.get("server_evaluate_metrics", {})
    last = server[max(server, key=int)] if server else {}
    accuracy = last.get("accuracy", last.get("server-accuracy"))
    return {"final_mu": float(final_mu), "all_iterates_mu": float(math.sqrt(np.sum(per_round ** 2))),
            "per_round_mu_mean": float(per_round.mean()), "accuracy": accuracy,
            "noise_stdv_mean": float(np.mean([tm[r].get("metric-dp-noise-stdv", tm[r].get("global-dp-noise-stdv", 0))
                                              for r in rounds])),
            "distance_mean": float(np.mean([tm[r].get("metric-dp-distance", np.nan) for r in rounds])),
            "rounds": len(rounds)}


def eps(mu: float) -> float:
    return gaussian_epsilon(mu, DELTA) if mu > 0 else 0.0


def analyze() -> dict:
    rows, configs = [], {}
    for arm in ARMS:
        for level, r in LEVELS.items():
            name = config_name(arm, level)
            files = [f for f in glob.glob(str(RESULTS / f"ri-{name}-*" / f"ri-{name}-*.json"))
                     if f.endswith("eurosat_cnn.json")]
            recs = [run_record(f) for f in sorted(files)]
            if len(recs) != 3:
                raise ValueError(f"{name}: {len(recs)} runs")
            z = r * 32  # nm = r x 32 active (P3's convention)
            entry = {"runs": recs, "formal_gdp_mu": math.sqrt(50) / z if arm == "gdp" else None}
            for k in ("final_mu", "all_iterates_mu", "accuracy", "noise_stdv_mean", "distance_mean"):
                entry[k] = float(np.mean([x[k] for x in recs]))
            entry["final_epsilon"] = eps(entry["final_mu"])
            entry["all_iterates_epsilon"] = eps(entry["all_iterates_mu"])
            configs[name] = entry
            rows.append({"config": name, "accuracy": entry["accuracy"], "final_mu": entry["final_mu"],
                         "final_epsilon": entry["final_epsilon"], "all_iterates_mu": entry["all_iterates_mu"],
                         "all_iterates_epsilon": entry["all_iterates_epsilon"],
                         "formal_gdp_mu": entry["formal_gdp_mu"], "noise_stdv_mean": entry["noise_stdv_mean"]})
    validation = {n: {"all_iterates_mu": e["all_iterates_mu"], "formal": e["formal_gdp_mu"],
                      "ratio": e["all_iterates_mu"] / e["formal_gdp_mu"]}
                  for n, e in configs.items() if e["formal_gdp_mu"]}
    blind = any(abs(v["ratio"] - 1) > VALIDATION for v in validation.values())

    def at(arm, key, target):
        pts = sorted((configs[config_name(arm, lv)]["accuracy"], configs[config_name(arm, lv)][key]) for lv in LEVELS)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if not xs[0] <= target <= xs[-1]:
            return float("nan")
        return float(np.interp(target, xs, ys))

    matched = {f"{t:.3f}": {arm: {k: at(arm, k, t) for k in ("final_mu", "all_iterates_mu")} for arm in ARMS}
               for t in TARGETS}
    for t in matched.values():
        for arm in t.values():
            arm["final_epsilon"] = eps(arm["final_mu"]) if arm["final_mu"] == arm["final_mu"] else float("nan")
    out = {"validation": validation, "estimator_blind": blind, "configs": configs, "matched": matched,
           "delta": DELTA, "note": "mu_hat: Gaussian fit of observed vs unobserved canary cosines"}
    (HERE / "tables").mkdir(exist_ok=True)
    with (HERE / "tables" / "x2_levels.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, default=float, allow_nan=True) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    print(json.dumps({"validation": o["validation"], "blind": o["estimator_blind"], "matched": o["matched"]},
                     indent=1, default=float))
    for n, e in o["configs"].items():
        print(f"{n:12s} acc {e['accuracy']:.3f} final mu {e['final_mu']:.2f} eps {e['final_epsilon']:.1f} "
              f"all mu {e['all_iterates_mu']:.2f} eps {e['all_iterates_epsilon']:.1f}")
