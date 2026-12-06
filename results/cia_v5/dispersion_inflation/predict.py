"""Roadmap v5 X1-0 item 2: what dispersion inflation does to metric privacy, predicted from committed runs.

Metric privacy's per-round noise is ``std_t = z C / (N d_t)``. A participant submitting ``theta_t + v_t`` with
``||v_t|| = lambda m_t`` (``m_t`` the median honest pairwise distance, in the strategy's mean layer-wise metric, random
direction) is at distance about ``sqrt(lambda^2 m_t^2 + s_i^2)`` from honest model ``i`` (``s_i`` its own distance to
``theta_t``, at most about ``d_t / sqrt 2``), so ``d_t`` becomes ``max(d_t, sqrt(lambda^2 m_t^2 + d_t^2 / 2))`` and the
noise shrinks by ``d_t`` over that. The round-averaged effective standard deviation is placed on the global DP curve
of the same design (Q1 1x-8x, M2's vanilla and 16x; global DP's noise is ``z C / N`` and cannot be moved), whose
attack AUC and accuracy give the prediction. First order: the feedback of lower noise on later ``d_t`` is ignored.

The mapping is validated on unattacked metric privacy: its mean noise placed on the same curve must predict its
committed AUC and accuracy. Reproduces P3's metric privacy 1x AUC 0.706 first.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.dispersion_inflation.predict
"""

from __future__ import annotations

import csv
import glob
import json
import math
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import roc_auc
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1

HERE = Path(__file__).resolve().parent
LAMBDAS = (1.5, 2.0, 5.0, 10.0, 100.0)
MP = {"p3-mp-r1x": q1.P3_RESULTS, "p3-mp-r2x": q1.P3_RESULTS, "q1-mp-r4x": q1.RESULTS}
GDP = {"vanilla": (q1.M2_RESULTS, "vanilla"), "gdp-1x": (q1.RESULTS, "q1-gdp-r1x"), "gdp-2x": (q1.RESULTS, "q1-gdp-r2x"),
       "gdp-4x": (q1.RESULTS, "q1-gdp-r4x"), "gdp-8x": (q1.RESULTS, "q1-gdp-r8x"),
       "gdp-16x": (q1.M2_RESULTS, "gdp-r16x")}
WITHIN = 0.02  # the outcome rule's margin to vanilla


def run_files(root: Path, config: str) -> list[dict]:
    files = sorted(f for f in glob.glob(str(root / f"ri-{config}-*" / f"ri-{config}-*.json"))
                   if not f.endswith(".evaluation.json"))
    if len(files) != 32:
        raise ValueError(f"{config}: {len(files)} run files")
    return [json.load(open(f)) for f in files]


def noise_rounds(run: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per round: the logged noise standard deviation, the max and the median pairwise distance (NaN without)."""
    tm = run["train_metrics"]
    rounds = sorted(tm, key=int)
    std = np.array([tm[r].get("metric-dp-noise-stdv", tm[r].get("global-dp-noise-stdv", 0.0)) for r in rounds])
    dmax = np.array([tm[r].get("metric-dp-distance", np.nan) for r in rounds])
    dmed = np.array([tm[r].get("metric-dp-distance-median", np.nan) for r in rounds])
    return std, dmax, dmed


def inflated_std(std, dmax, dmed, lam):
    d_inf = np.maximum(dmax, np.sqrt((lam * dmed) ** 2 + dmax ** 2 / 2))
    return std * dmax / d_inf


def curve():
    """Global DP on this design: (mean noise std, AUC 11 checkpoints, accuracy) per level, ascending in noise."""
    pts = []
    for label, (root, config) in GDP.items():
        audit = load_audit(root, config=config)
        a11 = p3.standard_checkpoints(audit) if len(audit.rounds) > 11 else audit
        s = p3.scored(a11)
        std = 0.0 if label == "vanilla" else float(np.mean([noise_rounds(r)[0].mean() for r in run_files(root, config)]))
        pts.append({"label": label, "config": config, "std": std,
                    "auc_11": float(roc_auc(s.scores.ravel(), s.membership.ravel())),
                    "accuracy": float(audit.final_accuracy.mean())})
    return sorted(pts, key=lambda p: p["std"])


def place(std: float, pts: list[dict], key: str) -> float:
    """Piecewise linear in log(std) between global DP levels; linear in std between vanilla (0) and the lowest level."""
    xs = [p["std"] for p in pts]
    ys = [p[key] for p in pts]
    if std <= xs[1]:
        return float(np.interp(std, xs[:2], ys[:2]))
    if std >= xs[-1]:
        return float("nan")  # beyond 16x: no extrapolation
    return float(np.interp(math.log(std), np.log(xs[1:]), ys[1:]))


def predict() -> dict:
    reproduced = q1.reproduce()
    pts = curve()
    vanilla = next(p for p in pts if p["label"] == "vanilla")
    rows, out = [], {}
    for config, root in MP.items():
        audit = load_audit(root, config=config)
        s = p3.scored(p3.standard_checkpoints(audit))
        observed = {"auc_11": float(roc_auc(s.scores.ravel(), s.membership.ravel())),
                    "accuracy": float(audit.final_accuracy.mean())}
        runs = [noise_rounds(r) for r in run_files(root, config)]
        base = float(np.mean([r[0].mean() for r in runs]))
        entry = {"observed": observed, "mean_std": base, "ratio_max_to_median_distance":
                 float(np.nanmean([np.nanmean(r[1] / r[2]) for r in runs])),
                 "validation": {"auc_11": place(base, pts, "auc_11"), "accuracy": place(base, pts, "accuracy")},
                 "attacked": {}}
        for lam in LAMBDAS:
            eff = float(np.mean([inflated_std(*r, lam).mean() for r in runs]))
            pred = {"effective_std": eff, "std_ratio": eff / base, "gdp_equivalent_multiple": eff / pts[1]["std"],
                    "auc_11": place(eff, pts, "auc_11"), "accuracy": place(eff, pts, "accuracy")}
            pred["auc_minus_vanilla"] = pred["auc_11"] - vanilla["auc_11"]
            pred["predicted_protection_removed"] = abs(pred["auc_minus_vanilla"]) <= WITHIN or pred["auc_minus_vanilla"] > 0
            entry["attacked"][f"{lam:g}"] = pred
            rows.append({"config": config, "lambda": lam, **{k: v for k, v in pred.items()}})
        out[config] = entry
    tables = HERE / "tables"
    tables.mkdir(exist_ok=True)
    with (tables / "x1_0_prediction.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = {"reproduced": reproduced, "global_dp_curve": pts, "vanilla": vanilla, "metric_privacy": out,
              "lambdas": list(LAMBDAS)}
    (HERE / "prediction.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    return result


if __name__ == "__main__":
    r = predict()
    print(json.dumps(r["reproduced"], default=float))
    for p in r["global_dp_curve"]:
        print(f"{p['label']:8s} std {p['std']:.5f} auc11 {p['auc_11']:.3f} acc {p['accuracy']:.3f}")
    for c, e in r["metric_privacy"].items():
        print(c, "observed", {k: round(v, 3) for k, v in e["observed"].items()}, "validation",
              {k: round(v, 3) for k, v in e["validation"].items()}, "std", round(e["mean_std"], 5),
              "max/med", round(e["ratio_max_to_median_distance"], 2))
        for lam, p in e["attacked"].items():
            print(f"   lambda {lam:>5s}: std x{p['std_ratio']:.3f} (= {p['gdp_equivalent_multiple']:.2f}x gdp) "
                  f"auc {p['auc_11']:.3f} acc {p['accuracy']:.3f} removed {p['predicted_protection_removed']}")
