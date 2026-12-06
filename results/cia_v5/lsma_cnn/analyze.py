"""S2: LSMA on the EuroSAT CNN, gate G-S2 at R = 32 (``STATE.md``, protocol and decision 3).

Reproduces Q1's metric privacy - global DP at 0.740 (+0.008 [-0.010, +0.027]) first. LSMA and logit adjustment are
scored with attackers 2a (class-resolved), 2b (label-mix surrogate), 2c (sample size) and 2d (standard calibrated,
51 checkpoints); the committed global DP and metric privacy references with 2d. Writes ``analysis.json``.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma_cnn.analyze
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from experiments.cia.audit_attacks import (GATE_LEVEL, calibrated_scores, class_resolved_summary, class_share_weights,
                                           pair_jackknife, roc_auc, sample_size_feature, tpr_at_fpr)
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TARGETS = (0.740, 0.660, 0.786)
CLASSES = 10
HOLDER_THRESHOLD = 4
RARE = 3
PUBLISHED_Q1 = (0.008, -0.010, 0.027)
LA_LEVELS = (0.001546, 0.003092, 0.006184)


def pilot() -> dict:
    return json.loads((HERE / "pilot.json").read_text())


def lsma_configs() -> list[str]:
    return [f"s2-lsma-r{r!r}" for r in pilot()["levels"]]


def la_configs() -> list[str]:
    return [f"s2-la-r{r!r}" for r in LA_LEVELS]


def panel():
    """Shadow class counts per candidate, federation class totals and holders per class (all 48 slots)."""
    from experiments.cia.datasets.shadow import _labels_from_dataset
    from results.cia_v2.randomized_inclusion import runner

    _, sets = runner.evaluation_sets(32, False, runner.PROFILES["eurosat"])
    candidates = list(runner.PROFILES["eurosat"].candidates)
    shadow = np.array([np.bincount(_labels_from_dataset(sets[c]["shadow"].dataset), minlength=CLASSES)
                       for c in candidates])
    base = runner._base_module("eurosat")
    per_client = []
    for k in range(runner.SLOTS):
        loader, _ = base.client_loaders(k, num_partitions=runner.SLOTS, partition_mode="non-iid", batch_size=32,
                                        seed=runner.LAYOUT_SEED)
        per_client.append(np.bincount(_labels_from_dataset(loader.dataset), minlength=CLASSES))
    per_client = np.array(per_client)
    holders = (per_client >= HOLDER_THRESHOLD).sum(axis=0)
    rare = [c for i, c in enumerate(candidates)
            if any(per_client[c, k] >= HOLDER_THRESHOLD and holders[k] <= RARE for k in range(CLASSES))]
    return candidates, shadow, per_client.sum(axis=0), holders, rare


def class_arrays(config: str, audit):
    """(C, R, T, K) per-class shadow losses and (R, T, K) per-class mean test log-probabilities."""
    folders = sorted(RESULTS.glob(f"ri-{config}-*"))
    position = {c: i for i, c in enumerate(audit.candidates)}
    rounds = {t: i for i, t in enumerate(audit.rounds)}
    per_class = np.full((len(audit.candidates), len(folders), len(audit.rounds), CLASSES), np.nan)
    logprob = np.full((len(folders), len(audit.rounds), CLASSES), np.nan)
    for j, folder in enumerate(folders):
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["replicate"] != j:
            raise ValueError(f"{config}: replicate order")
        for row in json.loads((folder / "measurements.json").read_text()):
            t = rounds[row["round"]]
            per_class[position[row["candidate"]], j, t] = [np.nan if v is None else v
                                                           for v in row["shadow_class_losses"]]
            logprob[j, t] = row["test_class_logprob"]
    return per_class, logprob


def attacker_scores(config: str, weights) -> tuple[dict, object]:
    audit = load_audit(RESULTS, config=config)
    per_class, logprob = class_arrays(config, audit)
    member = audit.membership
    scores = {"2a_class_resolved": calibrated_scores(class_resolved_summary(per_class[..., 1:, :], weights), member),
              "2b_label_mix": calibrated_scores(audit.surrogate_losses[..., 1:], member),
              "2c_sample_size": calibrated_scores(sample_size_feature(logprob, weights), member),
              "2d_standard": calibrated_scores(audit.losses[..., 1:], member)}
    return scores, audit


def dprime(auc: float) -> float:
    return math.sqrt(2) * norm.ppf(min(max(auc, 1e-6), 1 - 1e-6))


def strongest(mech: dict, ref, target):
    """The attacker with the largest mechanism AUC at the target, and its matched comparison."""
    results = {k: rz.matched(points, ref, target) for k, points in mech.items()}
    finite = {k: r for k, r in results.items() if not math.isnan(r["mechanism_auc"])}
    if not finite:
        return None, results[next(iter(results))]
    best = max(finite, key=lambda k: finite[k]["mechanism_auc"])
    return best, finite[best]


def summary(r) -> dict:
    g = r["gate"]
    m, f = r["mechanism_auc"], r["reference_auc"]
    testability = ("not testable" if math.isnan(g["estimate"]) else
                   "not testable by the gate interval" if math.isnan(g["low"]) else "testable")
    return {"testability": testability, "mechanism_auc": m, "reference_auc": f, "estimate": g["estimate"],
            "low": g["low"], "high": g["high"],
            "dprime_ratio": dprime(m) / dprime(f) if not (math.isnan(m) or math.isnan(f)) and f >= 0.55 else None}


def analyze() -> dict:
    reproduced = q1.reproduce()
    gdp = [p3.scored(load_audit(q1.RESULTS, config=n)) for n in list(q1.GDP) + list(q1.EXTENSION)]
    mp = ([p3.scored(load_audit(q1.P3_RESULTS, config=n)) for n in q1.MP_P3]
          + [p3.scored(load_audit(q1.RESULTS, config=n)) for n in q1.MP_NEW])
    check = rz.matched(mp, gdp, 0.740)["gate"]
    got = tuple(round(float(check[k]), 3) for k in ("estimate", "low", "high"))
    if got != PUBLISHED_Q1:
        raise SystemExit(f"Q1 reproduction failed: {got}")
    vanilla = p3.scored(load_audit(q1.M2_RESULTS, config="vanilla"))
    vanilla_auc = float(roc_auc(vanilla.scores.ravel(), vanilla.membership.ravel()))

    candidates, shadow, totals, holders, rare = panel()
    weights = class_share_weights(shadow, totals)
    arms = {"lsma": lsma_configs(), "la": la_configs()}
    curves, levels = {}, {}
    for arm, configs in arms.items():
        per_attacker = {}
        for c in configs:
            scores, audit = attacker_scores(c, weights)
            levels[c] = {"accuracy": float(audit.final_accuracy.mean())}
            for k, s in scores.items():
                iv = pair_jackknife(s, audit.membership, roc_auc, level=GATE_LEVEL)
                levels[c][k] = {"auc": [iv.estimate, iv.low, iv.high], "tpr_1pct": tpr_at_fpr(s, audit.membership, 0.01),
                                "tpr_5pct": tpr_at_fpr(s, audit.membership, 0.05)}
                per_attacker.setdefault(k, []).append(rz.Scored(s, audit.membership, audit.final_accuracy))
        curves[arm] = per_attacker

    gate = {}
    for t in TARGETS:
        key = f"{t:.3f}"
        best_gdp, r_gdp = strongest(curves["lsma"], gdp, t)
        best_mp, r_mp = strongest(curves["lsma"], mp, t)
        if best_gdp is None:
            gate[key] = {"testable": False, "reason": "LSMA curve does not reach the target"}
            continue
        # LSMA's strongest attacker against logit adjustment under each of its attackers; the strongest LA attacker.
        la_auc = {k: rz.matched(curves["la"][k], gdp, t)["mechanism_auc"] for k in curves["la"]}
        la_finite = {k: v for k, v in la_auc.items() if not math.isnan(v)}
        r_la = (rz.matched(curves["lsma"][best_gdp], curves["la"][max(la_finite, key=la_finite.get)], t)
                if la_finite else None)
        s_gdp, s_mp = summary(r_gdp), summary(r_mp)
        s_la = summary(r_la) if r_la is not None else None
        testable = s_gdp["testability"] == "testable" and s_mp["testability"] == "testable"
        c1 = testable and s_gdp["estimate"] <= -0.05 and s_gdp["high"] < 0
        c2 = testable and s_mp["estimate"] <= -0.05 and s_mp["high"] < 0
        c3 = s_la is not None and not math.isnan(s_la["estimate"]) and s_la["estimate"] <= -0.03
        gate[key] = {"testable": testable, "strongest_attacker": best_gdp, "strongest_attacker_vs_mp": best_mp,
                     "lsma_minus_gdp": s_gdp, "lsma_minus_mp": s_mp, "lsma_minus_la": s_la,
                     "la_strongest_attacker_auc": la_auc, "below_gdp": c1, "below_mp": c2, "below_la": c3,
                     "control": "not run (decision 3(a) run list)", "pass": bool(c1 and c2 and c3)}
    testable_targets = [k for k, g in gate.items() if g["testable"]]
    passed = any(g.get("pass") for g in gate.values())
    outcome = ("attacker blind" if vanilla_auc < 0.65 else "pass" if passed
               else "fail" if testable_targets else "not testable")
    extension = (not passed) and any(
        g["lsma_minus_gdp"]["estimate"] <= -0.03 and g["lsma_minus_mp"]["estimate"] <= -0.03
        for g in gate.values() if g["testable"])
    out = {"reproduced": {**reproduced, "q1_mp_minus_gdp_0.740": got}, "vanilla_check": vanilla_auc,
           "pilot": pilot(), "outcome": outcome, "extension_to_R64": bool(extension), "gate": gate,
           "levels": levels, "rare_class_targets": {"holders_per_class": holders.tolist(), "candidates": rare}}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    print(json.dumps({k: o[k] for k in ("outcome", "extension_to_R64", "vanilla_check", "rare_class_targets")},
                     indent=1, default=float))
    for t, g in o["gate"].items():
        if g.get("testable"):
            print(t, g["strongest_attacker"], {k: (round(g[k]["estimate"], 3), round(g[k]["low"], 3),
                                                   round(g[k]["high"], 3)) for k in ("lsma_minus_gdp", "lsma_minus_mp")},
                  "pass", g["pass"])
        else:
            print(t, g)
