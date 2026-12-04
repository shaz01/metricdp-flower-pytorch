"""Roadmap v4 Q2: the paper's gated numbers under measurement standard v4 (``STATE.md`` in this folder).

Every matched-accuracy comparison is recomputed from committed scores, checked against its committed estimate and
97.5% pair-jackknife interval to 3 decimals, then extended with the d' ratio and matched TPR at 1% and 5% FPR
(pair jackknife). A-7 gets a pair bootstrap clipped to [0, 1]; A-2 per-level TPR intervals.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.paper.build_tables
"""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from experiments.cia.audit_attacks import (
    GATE_LEVEL, _complementary_pairs, _jackknife_interval, _resampled_indices, calibrated_scores, pair_jackknife,
    roc_auc, tpr_at_fpr,
)
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.frontier import analyze as m2
from results.cia_v2.frontier.a1.analyze import curve_value
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TABLES = HERE / "tables"
R = REPO / "results"
FPRS = (0.01, 0.05)


def tpr(fpr):
    return lambda s, y: tpr_at_fpr(s, y, fpr)


def dprime(auc):
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


def _value(points, target, metric, index=None):
    values = []
    for p in points:
        s, m, a = p.scores, p.membership, p.accuracy
        if index is not None:
            s, m, a = s[index], m[index], a[index[1].ravel()]
        values.append((float(a.mean()), metric(s.ravel(), m.ravel())))
    return curve_value(values, target)


def matched_metric(mech, ref, target, metric=roc_auc, two_way=False, resamples=m2.RESAMPLES, seed=m2.BOOTSTRAP_SEED):
    """A1's matched statistic for any per-configuration metric: pair jackknife at GATE_LEVEL (two-way optional)."""
    candidates, replicates = mech[0].scores.shape
    rows = np.arange(candidates)[:, None]
    mv, rv = _value(mech, target, metric), _value(ref, target, metric)
    estimate = mv - rv
    pairs = _complementary_pairs(mech[0].membership)
    leave = [(rows, np.setdiff1d(np.arange(replicates), p)[None, :]) for p in pairs]
    values = np.array([_value(mech, target, metric, i) - _value(ref, target, metric, i) for i in leave])
    if math.isnan(estimate) or np.isnan(values).any():
        out = {"estimate": estimate, "low": math.nan, "high": math.nan}
    else:
        iv = _jackknife_interval(estimate, values, GATE_LEVEL)
        out = {"estimate": iv.estimate, "low": iv.low, "high": iv.high}
    out.update({"mechanism": mv, "reference": rv})
    if two_way:
        draws = np.array([_value(mech, target, metric, i) - _value(ref, target, metric, i)
                          for i in _resampled_indices(candidates, replicates, resamples, seed)])
        finite = draws[np.isfinite(draws)]
        lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) else (math.nan, math.nan)
        out["two_way"] = [float(lo), float(hi)]
    return out


def level_row(name, point):
    out = {"config": name, "accuracy": float(np.mean(point.accuracy))}
    for label, metric in (("auc", roc_auc), ("tpr1", tpr(0.01)), ("tpr5", tpr(0.05))):
        iv = pair_jackknife(point.scores, point.membership, metric)
        out[label], out[f"{label}_low"], out[f"{label}_high"] = iv.estimate, iv.low, iv.high
    if out["auc"] > 0.95:
        out["auc_clipped_bootstrap"] = clipped_pair_bootstrap(point.scores, point.membership)
    return out


def clipped_pair_bootstrap(scores, membership, resamples=2000, seed=2026, level=0.975):
    """Standard v4 item 4: resample complementary pairs (or IN/OUT pairs) with replacement; percentile interval
    clipped to [0, 1]."""
    rng = np.random.default_rng(seed)
    pairs = _complementary_pairs(membership)
    draws = []
    for _ in range(resamples):
        keep = np.concatenate([pairs[i] for i in rng.integers(0, len(pairs), len(pairs))])
        draws.append(roc_auc(scores[:, keep].ravel(), membership[:, keep].ravel()))
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(draws, [tail, 100 - tail])
    return [float(np.clip(lo, 0, 1)), float(np.clip(hi, 0, 1))]


# ---------------------------------------------------------------- the comparisons

def eurosat():
    from research.cia_roadmap_v4.diagnostics import diagnostics as dg

    gdp_names = ["gdp-r1x", "gdp-r2x", "gdp-r4x", "gdp-r8x", "gdp-r16x"]
    gdp = [p3.scored(load_audit(R / "cia_v2/frontier/results", config=n)) for n in gdp_names]
    a1_root = R / "cia_v2/frontier/a1/results"
    mp = [p3.scored(load_audit(a1_root, config=n)) for n in ("a1-mp-r1x", "a1-mp-r2x", "a1-mp-r4x")]
    pm = [p3.scored(load_audit(a1_root, config=n)) for n in ("a1-pm-r0.5x", "a1-pm-r1x", "a1-pm-r2x", "a1-pm-r4x")]
    b1j = json.loads((R / "cia_v2/mechanisms/b1_subsampling/analysis.json").read_text())
    b1_root = R / "cia_v2/mechanisms/b1_subsampling/results"
    b1 = {q: [p3.scored(load_audit(b1_root, config=l["config"])) for l in b1j["rates"][q]["levels"]]
          for q in ("0.25", "0.5")}
    c1j = json.loads((R / "cia_v2/composite/analysis.json").read_text())
    c1 = [p3.scored(load_audit(R / "cia_v2/composite/results", config=l["config"])) for l in c1j["levels"]]
    a1j = json.loads((R / "cia_v2/frontier/a1/analysis.json").read_text())
    p3_root = R / "cia_v3/robustness/results"
    every = [rz.load_config(p3_root, n) for n in p3.COMPOSITE]
    mp11 = [p3.scored(p3.standard_checkpoints(load_audit(p3_root, config=n))) for n in p3.METRIC_PRIVACY]
    every_known = [p3.every_round_scored(c) for c in every]
    signal = [dg.per_round_signal(c) for c in every]
    blind = [dg.with_feature(c.audit, dg.mixture_statistic(dg.centered_drops(c.audit.losses), c.sampling_rate,
                                                           s["delta_per_round"])) for c, s in zip(every, signal)]
    dgj = json.loads((REPO / "research/cia_roadmap_v4/diagnostics/analysis.json").read_text())

    def pub(d):
        return (d["estimate"], d["low"], d["high"])

    items = []
    for t in (0.74, 0.66):
        k = f"{t}"
        items.append(("A-3", "EuroSAT", "metric privacy - global DP", "standard 11", "-", t, mp, gdp,
                      pub(a1j["mechanisms"]["metric-privacy"]["matched"]["all"][k]["difference"]), mp + gdp))
        items.append(("A-3", "EuroSAT", "private median - global DP", "standard 11", "-", t, pm, gdp,
                      pub(a1j["mechanisms"]["private-median"]["matched"]["all"][k]["difference"]), pm + gdp))
        for q in ("0.25", "0.5"):
            items.append(("D-3", "EuroSAT", f"subsampling q={q} - global DP", "standard 11", "T-A", t, b1[q], gdp,
                          pub(b1j["rates"][q]["matched"]["all"][k]["difference"]), b1[q]))
        items.append(("D-4", "EuroSAT", "composite (C1) - metric privacy", "standard 11", "T-A", t, c1, mp,
                      pub(c1j["matched"]["metric_privacy"]["all"][k]["difference"]), c1))
    z1 = dgj["z1"]
    items.append(("D-4", "EuroSAT", "composite (P3) - metric privacy", "every-round schedule-aware", "T-B", 0.74,
                  every_known, mp11, pub(z1["every_round_known"]["vs_mp_11"]), every_known + mp11))
    items.append(("D-4", "EuroSAT", "composite (P3) - metric privacy", "Z1 best blind (mixture LR, true shift) + 11",
                  "T-A", 0.74, blind, mp11, pub(z1["blind_mixture_true_delta+11"]["vs_mp_11"]), blind))
    items += every_round_a3()
    return items


def every_round_a3():
    """Q1 (closed, ROADMAP v4 decision 4): A-3 with both mechanisms scored at all 51 rounds (gated) and at the
    11 standard checkpoints, on Q1's runs plus P3's metric-privacy runs."""
    from results.cia_v4.every_round import analyze as q1

    q1j = json.loads((q1.HERE / "analysis.json").read_text())
    gdp = [load_audit(q1.RESULTS, config=n) for n in q1j["configs"]["global_dp"]]
    mp = [load_audit(q1.P3_RESULTS if n in q1.MP_P3 else q1.RESULTS, config=n)
          for n in q1j["configs"]["metric_privacy"]]
    s51 = {a.config: p3.scored(a) for a in gdp + mp}
    s11 = {a.config: p3.scored(p3.standard_checkpoints(a)) for a in gdp + mp}
    items = []
    for t in (0.74, 0.66):
        for view, scored, attacker in (("51_vs_51_all", s51, "every round (51), both"),
                                       ("11_vs_11_all", s11, "standard 11, Q1 runs")):
            m, g = [scored[a.config] for a in mp], [scored[a.config] for a in gdp]
            gate = q1j["matched"][view][f"{t:.3f}"]["gate"]
            items.append(("A-3", "EuroSAT", "metric privacy - global DP", attacker, "-", t, m, g,
                          (gate["estimate"], gate["low"], gate["high"]), m + g))
    return items


def cifar10():
    from results.cia_v3.cifar10 import analyze as p2

    root = R / "cia_v3/cifar10/results"
    pj = json.loads((R / "cia_v3/cifar10/analysis.json").read_text())
    gdp = [p2.scored(load_audit(root, config=n)) for n in p2.GDP_LEVELS]
    mp = [p2.scored(load_audit(root, config=n)) for n in p2.MP_LEVELS]
    every = [rz.load_config(root, n) for n in p2.COMPOSITE_LEVELS]
    comp_cfg = [replace(c, audit=p2.standard_checkpoints(c.audit)) for c in every]
    comp = [p2.scored(c.audit) for c in comp_cfg]
    aware = [rz.sampling_aware(c) for c in comp_cfg]
    items = []
    for key in pj["g_a1"]["all"]:
        t = float(key)
        d = pj["g_a1"]["all"][key]["difference"]
        items.append(("A-3", "CIFAR-10", "metric privacy - global DP", "standard 11", "-", t, mp, gdp,
                      (d["estimate"], d["low"], d["high"]), mp + gdp))
        d = pj["g_c1_standard"]["all"][key]["difference"]
        items.append(("D-4", "CIFAR-10", "composite - metric privacy", "standard 11", "T-A", t, comp, mp,
                      (d["estimate"], d["low"], d["high"]), comp))
        d = pj["g_c1_sampling_aware"][key]["gate"]
        items.append(("D-4", "CIFAR-10", "composite - metric privacy", "sampling-aware 5-round", "T-B", t, aware, mp,
                      (d["estimate"], d["low"], d["high"]), aware))
    return items


def frozen_head():
    from experiments.frozen_head import formal_cia as fc

    runs = R / "cia_v3/formal_cia/results/runs"
    fj = json.loads((R / "cia_v3/formal_cia/analysis.json").read_text())
    records = [json.loads(p.read_text()) for p in sorted(runs.glob("*.json"))]
    configs = fc.load_configs(records)
    items = []
    for n in (48, 480):
        cand = next(r["candidates"] for r in records if r["job"]["clients"] == n)

        def curve(mech, attacker="calibrated"):
            keys = ["vanilla"] + [f"{mech}-mu{lv:g}" for lv in fc.levels(n, mech)]
            return [fc.Point(fc.scores(configs[(n, k)], attacker if k != "vanilla" else "calibrated", cand),
                             configs[(n, k)].membership, configs[(n, k)].accuracy) for k in keys]

        gdp, mp, ss, ssa = curve("gdp"), curve("mp"), curve("ss"), curve("ss", "sampling-aware")
        spec = {"mp-gdp": ("A-3", "metric privacy - global DP", "standard", "-", mp, gdp),
                "ss-gdp": ("D-4", "subsampling - global DP", "standard", "T-A", ss, gdp),
                "ss_sa-gdp": ("D-4", "subsampling - global DP", "schedule-aware", "T-B", ssa, gdp),
                "ss-mp": ("D-4", "subsampling - metric privacy", "standard", "T-A", ss, mp),
                "ss_sa-mp": ("D-4", "subsampling - metric privacy", "schedule-aware", "T-B", ssa, mp)}
        for key, (group, comp, attacker, threat, a, b) in spec.items():
            for entry in fj["matched"][str(n)][key]["all"]:
                g = entry["gate"]
                items.append((group, f"frozen head n={n}", comp, attacker, threat, entry["target"], a, b,
                              (g["estimate"], g["low"], g["high"]) if entry["testability"] == "testable" else None,
                              a if key != "mp-gdp" else a + b))
    return items


def a7():
    from results.cia_v3.paper_setting import analyze as p1

    root = R / "cia_v3/paper_setting/results"
    pj = json.loads((R / "cia_v3/paper_setting/analysis.json").read_text())
    rows = []
    for config, published in pj["configs"].items():
        losses, _, membership, _ = p1.load_config(root, config)
        scores = calibrated_scores(losses, membership)
        iv = pair_jackknife(scores, membership, roc_auc, level=p1.LEVEL)
        check = tuple(round(x, 3) for x in (iv.estimate, iv.low, iv.high))
        want = tuple(round(published["calibrated"][k], 3) for k in ("estimate", "low", "high"))
        if check != want:
            raise SystemExit(f"A-7 reproduction failed for {config}: {check} != {want}")
        rows.append({"config": config, "auc": iv.estimate, "published_normal_low": iv.low,
                     "published_normal_high": iv.high,
                     "clipped_pair_bootstrap_95": clipped_pair_bootstrap(scores, membership, level=0.95),
                     "tpr1": tpr_at_fpr(scores, membership, 0.01), "tpr5": tpr_at_fpr(scores, membership, 0.05),
                     "paper_statistic_median": published["paper_statistic"]["median"]})
    return rows


def a2():
    fj = json.loads((R / "cia_v2/frontier/analysis.json").read_text())
    rows = []
    for name in ("vanilla", "gdp-r1x", "gdp-r2x", "gdp-r4x", "gdp-r8x", "gdp-r16x"):
        point = p3.scored(load_audit(R / "cia_v2/frontier/results", config=name))
        row = level_row(name, point)
        published = next(c for c in fj["configs"] if c["config"] == name) if "configs" in fj else None
        if published is not None:
            want = round(published["all"]["auc"]["estimate"], 3)
            if round(row["auc"], 3) != want:
                raise SystemExit(f"A-2 reproduction failed for {name}: {row['auc']:.3f} != {want}")
            row["published_auc"] = want
        rows.append(row)
    return rows


# ---------------------------------------------------------------- main

def main():
    TABLES.mkdir(exist_ok=True)
    items = eurosat() + cifar10() + frozen_head()
    matched_rows = []
    for group, setting, comparison, attacker, threat, target, mech, ref, published, levels in items:
        if published is not None and any(x is None or (isinstance(x, float) and math.isnan(x)) for x in published):
            published = None  # committed as not testable (NaN stored as null)
        auc = matched_metric(mech, ref, target, two_way=True)
        got = tuple(round(auc[k], 3) for k in ("estimate", "low", "high"))
        status = "not testable"
        if published is not None:
            want = tuple(round(x, 3) for x in published)
            if got != want:
                raise SystemExit(f"reproduction failed: {setting} {comparison} {attacker} at {target}: {got} != {want}")
            status = "reproduced"
        elif not math.isnan(auc["low"]):
            raise SystemExit(f"{setting} {comparison} at {target}: testable here but not in the committed analysis")
        row = {"group": group, "setting": setting, "comparison": comparison, "attacker": attacker, "threat": threat,
               "target": target, "status": status, "auc_mech": auc["mechanism"], "auc_ref": auc["reference"],
               "auc_diff": auc["estimate"], "auc_low": auc["low"], "auc_high": auc["high"],
               "two_way_low": auc["two_way"][0], "two_way_high": auc["two_way"][1],
               "dprime_ratio": (dprime(auc["mechanism"]) / dprime(auc["reference"])
                                if not math.isnan(auc["estimate"]) else math.nan)}
        for fpr in FPRS:
            d = matched_metric(mech, ref, target, tpr(fpr))
            tag = f"tpr{int(fpr * 100)}"
            row.update({f"{tag}_mech": d["mechanism"], f"{tag}_ref": d["reference"], f"{tag}_diff": d["estimate"],
                        f"{tag}_low": d["low"], f"{tag}_high": d["high"]})
        matched_rows.append(row)
        print(f"{status:12s} {setting:18s} {comparison:36s} {attacker:28s} {target:.3f} {got}", flush=True)
    a7_rows, a2_rows = a7(), a2()
    _write(TABLES / "matched_v4.csv", matched_rows)
    _write(TABLES / "a7_clipped.csv", a7_rows)
    _write(TABLES / "a2_levels_v4.csv", a2_rows)
    (HERE / "analysis.json").write_text(json.dumps({"matched": matched_rows, "a7": a7_rows, "a2": a2_rows},
                                                   indent=1, default=float, allow_nan=True) + "\n")


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
