"""Roadmap v4 Q1: the every-round global DP leg of A-3 (``PROTOCOL.md`` in this folder).

Metric privacy minus global DP at matched accuracy (A1's statistic) with the 51-checkpoint calibrated attacker for both
mechanisms, and the 11-checkpoint attacker on the same runs alongside. Reproduces P3's metric privacy 1x AUC 0.706 and
Z2's +0.025 [-0.000, 0.051] first.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.every_round.analyze            # full analysis
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.every_round.analyze trigger    # Section 3, accuracies only

Needs the committed run folders results/cia_v3/robustness/results/ (P3) and results/cia_v2/frontier/results/ (M2).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from experiments.cia.audit_attacks import (
    GATE_LEVEL, _complementary_pairs, _jackknife_interval, pair_jackknife, roc_auc, tpr_at_fpr,
)
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.frontier.a1.analyze import curve_value
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE / "results"
P3_RESULTS = REPO / "results/cia_v3/robustness/results"
M2_RESULTS = REPO / "results/cia_v2/frontier/results"
TARGETS = (0.740, 0.660)
EQUIVALENCE = 0.03
GDP = {"q1-gdp-r1x": 0.001546, "q1-gdp-r2x": 0.003092, "q1-gdp-r4x": 0.006184}
EXTENSION = {"q1-gdp-r8x": 0.012368}
MP_NEW = {"q1-mp-r4x": 0.006184}
MP_P3 = {"p3-mp-r1x": 0.001546, "p3-mp-r2x": 0.003092}
M2_OF = {"q1-gdp-r1x": "gdp-r1x", "q1-gdp-r2x": "gdp-r2x", "q1-gdp-r4x": "gdp-r4x", "q1-gdp-r8x": "gdp-r8x"}
PUBLISHED = {"p3_mp_1x_auc_11": 0.706, "z2_gain_1x": (0.025, -0.000, 0.051),
             "a3_eurosat_0.740": (-0.000, -0.019, 0.018)}


def _triple(d):
    return tuple(round(float(d[k]), 3) for k in ("estimate", "low", "high"))


def reproduce():
    """PROTOCOL.md Section 2: stop unless both published numbers come back to 3 decimals."""
    audit = load_audit(P3_RESULTS, config="p3-mp-r1x")
    s11, s51 = p3.scored(p3.standard_checkpoints(audit)), p3.scored(audit)
    auc11 = round(float(roc_auc(s11.scores.ravel(), s11.membership.ravel())), 3)
    gain = _triple(rz.paired_auc_difference(s51, s11))
    got = {"p3_mp_1x_auc_11": auc11, "z2_gain_1x": gain}
    for key, value in got.items():
        if value != PUBLISHED[key]:
            raise SystemExit(f"reproduction failed for {key}: {value} != {PUBLISHED[key]}")
    return got


def dprime(auc):
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


# ---------------------------------------------------------------- Section 3: accuracy-only extension trigger

def accuracy_range_check(audits, target=TARGETS[1]):
    """Is ``target`` inside the curve's accuracy range for the full design and every leave-one-pair-out subset?
    Reads accuracies only (no attack score)."""
    membership = audits[0].membership
    replicates = np.arange(membership.shape[1])
    subsets = [replicates] + [np.setdiff1d(replicates, p) for p in _complementary_pairs(membership)]
    ranges = [(min(float(a.final_accuracy[s].mean()) for a in audits),
               max(float(a.final_accuracy[s].mean()) for a in audits)) for s in subsets]
    inside = [low <= target <= high for low, high in ranges]
    return {"target": target, "full_range": ranges[0], "leave_one_pair_out_min_of_max": min(h for _, h in ranges[1:]),
            "leave_one_pair_out_max_of_min": max(lo for lo, _ in ranges[1:]), "all_inside": all(inside),
            "subsets_outside": int(len(inside) - sum(inside))}


def trigger():
    gdp = [load_audit(RESULTS, config=name) for name in GDP if _complete(name)]
    if not any(a.config == "q1-gdp-r4x" for a in gdp):
        raise SystemExit("q1-gdp-r4x is not complete")
    out = accuracy_range_check(gdp)
    out["levels"] = {a.config: float(a.final_accuracy.mean()) for a in gdp}
    out["extension_needed"] = not out["all_inside"]
    return out


def _complete(config, root=RESULTS):
    try:
        load_audit(root, config=config)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------- scoring and summaries

def subset(scored, mask):
    return rz.Scored(scored.scores[mask], scored.membership[mask], scored.accuracy)


def level_summary(audit):
    s11, s51 = p3.scored(p3.standard_checkpoints(audit)), p3.scored(audit)
    top = np.isin(audit.candidates, audit.top_decile)
    out = {"config": audit.config, "accuracy": float(audit.final_accuracy.mean()),
           "min_client_accuracy": float(np.mean(audit.min_client_accuracy)), "checkpoints": len(audit.rounds)}
    for name, s in (("11", s11), ("51", s51)):
        for sub, mask in (("all", np.ones(len(top), bool)), ("top_decile", top)):
            iv = pair_jackknife(s.scores[mask], s.membership[mask], roc_auc, level=GATE_LEVEL)
            out[f"auc_{name}_{sub}"] = {"estimate": iv.estimate, "low": iv.low, "high": iv.high}
        out[f"tpr_1pct_{name}"] = tpr_at_fpr(s.scores, s.membership, 0.01)
        out[f"tpr_5pct_{name}"] = tpr_at_fpr(s.scores, s.membership, 0.05)
        out[f"tpr_1pct_{name}_interval"] = _tpr_interval(s, 0.01)
        out[f"tpr_5pct_{name}_interval"] = _tpr_interval(s, 0.05)
    out["gain_51_minus_11"] = rz.paired_auc_difference(s51, s11)
    return out, s11, s51


def _tpr_interval(s, fpr):
    iv = pair_jackknife(s.scores, s.membership, lambda x, y: tpr_at_fpr(x, y, fpr), level=GATE_LEVEL)
    return {"estimate": iv.estimate, "low": iv.low, "high": iv.high}


def clipped_bootstrap(s, resamples=2000, seed=2026):
    """Standard v4 item 4: pair bootstrap of the AUC clipped to [0, 1] (used only where an AUC exceeds 0.95)."""
    rng = np.random.default_rng(seed)
    pairs = _complementary_pairs(s.membership)
    draws = []
    for _ in range(resamples):
        keep = np.concatenate([pairs[i] for i in rng.integers(0, len(pairs), len(pairs))])
        draws.append(roc_auc(s.scores[:, keep].ravel(), s.membership[:, keep].ravel()))
    low, high = np.percentile(draws, [1.25, 98.75])
    return {"low": float(np.clip(low, 0, 1)), "high": float(np.clip(high, 0, 1))}


def g_q1(gate):
    """PROTOCOL.md Section 5."""
    if any(math.isnan(gate[k]) for k in ("estimate", "low", "high")):
        return "not testable"
    if -EQUIVALENCE <= gate["low"] and gate["high"] <= EQUIVALENCE:
        return "equivalent at every round"
    return "no detectable difference" if gate["low"] <= 0 <= gate["high"] else "different"


def comparison(mech, ref, target, mech_audits, ref_audits):
    result = rz.matched(mech, ref, target)
    m, r = result["mechanism_auc"], result["reference_auc"]
    result["dprime_ratio"] = dprime(m) / dprime(r) if not (math.isnan(m) or math.isnan(r)) else math.nan
    result["outcome"] = g_q1(result["gate"])
    result["lowest_client"] = {"metric_privacy": p3.lowest_client_at(mech_audits, target),
                               "global_dp": p3.lowest_client_at(ref_audits, target)}
    return result


def analyze():
    reproduced = reproduce()
    gdp_names = list(GDP) + [n for n in EXTENSION if _complete(n)]
    gdp = [load_audit(RESULTS, config=n) for n in gdp_names]
    mp = [load_audit(P3_RESULTS, config=n) for n in MP_P3] + [load_audit(RESULTS, config=n) for n in MP_NEW]
    for a in gdp + mp:
        if len(a.rounds) != 51:
            raise ValueError(f"{a.config}: {len(a.rounds)} checkpoints, expected 51")
    levels, s11, s51 = {}, {}, {}
    for a in gdp + mp:
        levels[a.config], s11[a.config], s51[a.config] = level_summary(a)
    high = {k: clipped_bootstrap(s51[k]) for k, v in levels.items() if v["auc_51_all"]["estimate"] > 0.95}
    mpn, gdpn = [a.config for a in mp], [a.config for a in gdp]
    top = np.isin(gdp[0].candidates, gdp[0].top_decile)
    views = {"51_vs_51": (s51, s51), "11_vs_11": (s11, s11), "mp51_vs_gdp11": (s51, s11), "mp11_vs_gdp51": (s11, s51)}
    matched = {}
    for view, (ms, gs) in views.items():
        for sub in ("all", "top_decile"):
            pick = (lambda s: s) if sub == "all" else (lambda s: subset(s, top))
            matched[f"{view}_{sub}"] = {
                f"{t:.3f}": comparison([pick(ms[n]) for n in mpn], [pick(gs[n]) for n in gdpn], t, mp, gdp)
                for t in TARGETS}
    gate = {f"{t:.3f}": {"outcome": matched["51_vs_51_all"][f"{t:.3f}"]["outcome"],
                         **matched["51_vs_51_all"][f"{t:.3f}"]["gate"]} for t in TARGETS}
    m2 = {}
    for name in gdpn:
        try:
            ref = load_audit(M2_RESULTS, config=M2_OF[name])
        except ValueError:
            continue
        a = next(x for x in gdp if x.config == name)
        sub = p3.standard_checkpoints(a)
        m2[name] = {"m2_auc_11": float(roc_auc(p3.scored(ref).scores.ravel(), ref.membership.ravel())),
                    "q1_auc_11": levels[name]["auc_11_all"]["estimate"],
                    "m2_accuracy": float(ref.final_accuracy.mean()), "q1_accuracy": levels[name]["accuracy"],
                    "max_abs_loss_diff_at_11": float(np.max(np.abs(sub.losses - ref.losses)))}
    a3 = matched["11_vs_11_all"]["0.740"]["gate"]
    out = {"reproduced": reproduced, "targets": list(TARGETS), "gate_g_q1": gate, "levels": levels,
           "clipped_bootstrap_above_0.95": high, "matched": matched, "m2_determinism": m2,
           "a3_published_vs_q1_11": {"published": PUBLISHED["a3_eurosat_0.740"], "q1_11": _triple(a3)},
           "configs": {"global_dp": gdpn, "metric_privacy": mpn}}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


def main():
    if sys.argv[1:] == ["trigger"]:
        print(json.dumps(trigger(), indent=1))
        return
    out = analyze()
    print(json.dumps({"reproduced": out["reproduced"], "gate_g_q1": out["gate_g_q1"],
                      "a3_published_vs_q1_11": out["a3_published_vs_q1_11"]}, indent=1))


if __name__ == "__main__":
    main()
