"""Roadmap v5 V1: how much would hiding intermediate models buy? (``STATE.md`` in this folder.)

Rescores committed every-round runs (Q1, P3) with the calibrated attacker restricted to a release view: the final
checkpoint, every 10th round, the standard 11 (every 5th), or all 51. Reproduces P3's metric privacy 1x AUC 0.706,
Z2's +0.025 [-0.000, 0.051] and Q1's +0.008 [-0.010, +0.027] at 0.740 first.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.release_policy.analyze
"""

from __future__ import annotations

import csv
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, roc_auc, tpr_at_fpr
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1

HERE = Path(__file__).resolve().parent
TARGETS = (0.740, 0.660)
VIEWS = {"final": (50,), "every10": tuple(range(0, 51, 10)), "every5_11": tuple(range(0, 51, 5)),
         "all51": tuple(range(51))}
REDUCTION = 0.05
PUBLISHED_Q1 = (0.008, -0.010, 0.027)


def view(audit, rounds):
    keep = [audit.rounds.index(t) for t in rounds]
    return replace(audit, rounds=tuple(rounds), losses=audit.losses[..., keep],
                   adjusted_losses=None if audit.adjusted_losses is None else audit.adjusted_losses[..., keep])


def dprime(auc: float) -> float:
    return float(math.sqrt(2) * norm.ppf(min(max(auc, 1e-6), 1 - 1e-6)))


def load() -> dict[str, list]:
    gdp = [load_audit(q1.RESULTS, config=n) for n in list(q1.GDP) + list(q1.EXTENSION)]
    mp = ([load_audit(q1.P3_RESULTS, config=n) for n in q1.MP_P3]
          + [load_audit(q1.RESULTS, config=n) for n in q1.MP_NEW])
    comp = [rz.load_config(q1.P3_RESULTS, n) for n in p3.COMPOSITE]
    for a in gdp + mp + [c.audit for c in comp]:
        if tuple(a.rounds) != VIEWS["all51"]:
            raise ValueError(f"{a.config}: rounds {a.rounds[:3]}..., expected 0..50")
    return {"global_dp": gdp, "metric_privacy": mp, "composite": comp}


def scored_views(data) -> dict[str, dict[str, list]]:
    out = {v: {} for v in VIEWS}
    for v, rounds in VIEWS.items():
        out[v]["global_dp"] = [p3.scored(view(a, rounds)) for a in data["global_dp"]]
        out[v]["metric_privacy"] = [p3.scored(view(a, rounds)) for a in data["metric_privacy"]]
        out[v]["composite"] = [p3.scored(view(c.audit, rounds)) for c in data["composite"]]
    out["all51"]["composite_tb"] = [p3.every_round_scored(c) for c in data["composite"]]
    return out


def comparison(mech, ref, target) -> dict:
    r = rz.matched(mech, ref, target)
    g = r["gate"]
    r["testability"] = ("not testable" if math.isnan(g["estimate"]) else
                        "not testable by the gate interval" if math.isnan(g["low"]) else "testable")
    m, f = r["mechanism_auc"], r["reference_auc"]
    r["dprime_ratio"] = (dprime(m) / dprime(f) if not (math.isnan(m) or math.isnan(f)) and f >= 0.55 else None)
    return r


def triple(gate) -> tuple:
    return tuple(round(float(gate[k]), 3) for k in ("estimate", "low", "high"))


def analyze() -> dict:
    reproduced = q1.reproduce()
    data = load()
    s = scored_views(data)
    a3 = triple(comparison(s["all51"]["metric_privacy"], s["all51"]["global_dp"], 0.740)["gate"])
    if a3 != PUBLISHED_Q1:
        raise SystemExit(f"Q1 reproduction failed: {a3} != {PUBLISHED_Q1}")
    reproduced["q1_mp_minus_gdp_0.740"] = a3

    levels, rows = {}, []
    names = {k: [a.config for a in data[k]] for k in ("global_dp", "metric_privacy")}
    names["composite"] = [c.name for c in data["composite"]]
    names["composite_tb"] = names["composite"]
    for v in VIEWS:
        for mech, scored in s[v].items():
            for name, sc in zip(names[mech], scored):
                iv = pair_jackknife(sc.scores, sc.membership, roc_auc, level=GATE_LEVEL)
                row = {"view": v, "mechanism": mech, "config": name, "accuracy": float(sc.accuracy.mean()),
                       "auc": iv.estimate, "auc_low": iv.low, "auc_high": iv.high,
                       "tpr_1pct": tpr_at_fpr(sc.scores, sc.membership, 0.01),
                       "tpr_5pct": tpr_at_fpr(sc.scores, sc.membership, 0.05)}
                rows.append(row)
                levels[f"{v}|{mech}|{name}"] = row

    matched, mrows = {}, []

    def record(key, mech, ref, t):
        r = comparison(mech, ref, t)
        matched.setdefault(key, {})[f"{t:.3f}"] = r
        g = r["gate"]
        mrows.append({"comparison": key, "target": t, "testability": r["testability"],
                      "mechanism_auc": r["mechanism_auc"], "reference_auc": r["reference_auc"],
                      "estimate": g["estimate"], "low": g["low"], "high": g["high"], "dprime_ratio": r["dprime_ratio"],
                      "two_way_low": r["two_way"]["low"], "two_way_high": r["two_way"]["high"]})

    for t in TARGETS:
        for mech in ("global_dp", "metric_privacy", "composite"):
            for v in ("final", "every10", "every5_11"):
                record(f"{mech}: {v} minus all51", s[v][mech], s["all51"][mech], t)
        for v in VIEWS:
            record(f"{v}: metric_privacy minus global_dp", s[v]["metric_privacy"], s[v]["global_dp"], t)
            record(f"{v}: composite (T-A) minus metric_privacy", s[v]["composite"], s[v]["metric_privacy"], t)
            record(f"{v}: composite (T-A) minus global_dp", s[v]["composite"], s[v]["global_dp"], t)
        record("all51: composite (T-B) minus metric_privacy", s["all51"]["composite_tb"], s["all51"]["metric_privacy"], t)

    # The no-gate rule: final-only cuts AUC by >= 0.05 at matched accuracy for every mechanism (testable targets only).
    cut = {}
    for mech in ("global_dp", "metric_privacy", "composite"):
        per = {t: matched[f"{mech}: final minus all51"][t] for t in matched[f"{mech}: final minus all51"]}
        testable = {t: r["gate"]["estimate"] for t, r in per.items() if r["testability"] == "testable"}
        cut[mech] = {"testable_targets": testable, "cuts_0.05": bool(testable) and all(
            -e >= REDUCTION for e in testable.values())}
    proposal = all(c["cuts_0.05"] for c in cut.values())

    tables = HERE / "tables"
    tables.mkdir(exist_ok=True)
    for fname, data_rows in (("levels_by_view.csv", rows), ("matched_by_view.csv", mrows)):
        with (tables / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data_rows[0]))
            w.writeheader()
            w.writerows(data_rows)
    out = {"reproduced": reproduced, "views": {k: list(v) for k, v in VIEWS.items()}, "targets": list(TARGETS),
           "final_only_cut": cut, "hidden_model_track_may_be_proposed": proposal, "levels": levels,
           "matched": matched, "configs": names}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


if __name__ == "__main__":
    out = analyze()
    print(json.dumps({"reproduced": out["reproduced"], "final_only_cut": out["final_only_cut"],
                      "proposal": out["hidden_model_track_may_be_proposed"]}, indent=1, default=float))
