"""Roadmap v5 A0 analysis (``STATE.md``): reproduction, alignment plus loss, class-resolved and sample-size attackers.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.attackers.analyze

Needs the committed run folders of Q1 (``results/cia_v4/every_round/results/``), P3 (``results/cia_v3/robustness/
results/``), Q5 (``results/cia_v4/personalization/results/``), P5 (``results/cia_v3/formal_cia/results/``) and this
package's head re-runs (``head_runs.py``).
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from experiments.cia.audit_attacks import (
    GATE_LEVEL, calibrated_scores, class_resolved_summary, class_share_weights, combined_scores, pair_jackknife,
    roc_auc, sample_size_feature, tpr_at_fpr,
)
from research.cia_roadmap_v3.reanalysis import reanalyze as rz

HERE = Path(__file__).resolve().parent
PUBLISHED_Q1 = (0.008, -0.010, 0.027)
PUBLISHED_P5_GDP_MU2 = 0.639
HEAD_TARGETS = (0.843, 0.714)
VANILLA_THRESHOLD = 0.65
EQUIVALENCE = 0.03


def _triple(d) -> tuple[float, float, float]:
    return tuple(round(float(d[k]), 3) for k in ("estimate", "low", "high"))


def dprime(auc: float) -> float:
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


def reproduce_q1() -> tuple[float, float, float]:
    """Q1's every-round metric privacy minus global DP at 0.740 (ROADMAP v5 Section 8: before any new number)."""
    from results.cia_v2.randomized_inclusion.analysis import load_audit
    from results.cia_v3.robustness import analyze as p3
    from results.cia_v4.every_round import analyze as q1

    gdp = [load_audit(q1.RESULTS, config=n) for n in (*q1.GDP, *q1.EXTENSION)]
    mp = [load_audit(q1.P3_RESULTS, config=n) for n in q1.MP_P3] + [load_audit(q1.RESULTS, config=n) for n in q1.MP_NEW]
    got = _triple(rz.matched([p3.scored(a) for a in mp], [p3.scored(a) for a in gdp], 0.740)["gate"])
    if got != PUBLISHED_Q1:
        raise SystemExit(f"Q1 reproduction failed: {got} != {PUBLISHED_Q1}")
    return got


# ------------------------------------------------------------------ item 1: alignment plus loss (Q5 vanilla runs)

def alignment_plus_loss() -> dict:
    from results.cia_v4.personalization import analyze as q5

    def get(key):
        return q5.load(config=q5.ALIGN_VANILLA, replicates=q5.ALIGN_REPLICATES, loss_key=key,
                       accuracy_key="full_test_accuracy", first_round=1 if key.endswith("alignment") else 0)

    loss, align = get("full_shadow_loss"), get("full_shadow_alignment")
    member = loss["membership"]
    s_loss, s_align = calibrated_scores(loss["losses"], member), calibrated_scores(align["losses"], member)
    s_sum = combined_scores([loss["losses"], align["losses"]], member)

    def z(x):
        return (x - x.mean(axis=(0, 1), keepdims=True)) / x.std(axis=(0, 1), keepdims=True)

    s_joint = calibrated_scores(np.concatenate([z(loss["losses"]), z(align["losses"])], axis=2), member)
    scored = {name: rz.Scored(s, member, np.zeros(member.shape[1]))
              for name, s in (("loss", s_loss), ("alignment", s_align), ("sum", s_sum), ("joint", s_joint))}
    out = {"replicates": len(q5.ALIGN_REPLICATES), "config": q5.ALIGN_VANILLA,
           "note": "R = 16: pair-jackknife intervals reported without a gate (liberal at R = 16)"}
    for name, s in scored.items():
        iv = pair_jackknife(s.scores, member, roc_auc, level=GATE_LEVEL)
        out[f"auc_{name}"] = {"estimate": iv.estimate, "low": iv.low, "high": iv.high}
        out[f"tpr_1pct_{name}"] = tpr_at_fpr(s.scores, member, 0.01)
        out[f"tpr_5pct_{name}"] = tpr_at_fpr(s.scores, member, 0.05)
    out["sum_minus_loss"] = rz.paired_auc_difference(scored["sum"], scored["loss"])
    out["joint_minus_loss"] = rz.paired_auc_difference(scored["joint"], scored["loss"])
    out["score_correlation_loss_alignment"] = float(np.corrcoef(s_loss.ravel(), s_align.ravel())[0, 1])
    gain = out["sum_minus_loss"]
    out["reading"] = ("adds leakage" if gain["low"] > 0 else "no detectable gain over the loss attacker")
    return out


# ------------------------------------------------------------------ item 2-3 on the frozen head

@lru_cache(maxsize=1)
def class_totals() -> np.ndarray:
    from experiments.frozen_head import audit, formal_cia as fc, runner

    fed = runner.federation(48, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    return np.sum([np.bincount(y, minlength=10) for _, y in fed["train"]], axis=0)


def head_arrays(records: list[dict]) -> dict:
    """Arrays of one configuration (replicate order): pooled and per-class losses after rounds 1..T, probe logits."""
    records = sorted(records, key=lambda r: r["job"]["replicate"])
    member = np.array([r["membership"] for r in records], dtype=bool).T
    pooled = np.transpose(np.array([r["shadow_losses"] for r in records], dtype=float), (1, 0, 2))
    per_class = np.array([[[[np.nan if v is None else v for v in row] for row in cand]
                           for cand in r["per_class_shadow_losses"]] for r in records], dtype=float)
    per_class = np.transpose(per_class, (1, 0, 2, 3))  # (C, R, T + 1, K)
    probe = np.array([r["probe_class_logits"] for r in records], dtype=float)  # (R, T + 1, K)
    counts = np.array(records[0]["shadow_class_counts"])
    return {"member": member, "pooled": pooled[..., 1:], "per_class": per_class[:, :, 1:], "probe": probe,
            "counts": counts, "top5": np.isin(records[0]["candidates"], records[0]["top5"]),
            "accuracy": np.array([r["final_server_test"] for r in records]),
            "min_client": np.array([r["per_client_local_test"]["min"] for r in records])}


def head_scores(arrays: dict) -> dict[str, np.ndarray]:
    """Every attacker's scores on one configuration."""
    member = arrays["member"]
    weights = class_share_weights(arrays["counts"], class_totals())
    resolved = class_resolved_summary(arrays["per_class"], weights)
    size = sample_size_feature(arrays["probe"], weights)
    return {"standard_2d": calibrated_scores(arrays["pooled"], member),
            "class_resolved_2a": calibrated_scores(resolved, member),
            "sample_size_2c": calibrated_scores(size, member),
            "resolved_plus_standard": combined_scores([resolved, arrays["pooled"]], member),
            "all_three": combined_scores([resolved, arrays["pooled"], size], member)}


def metrics(scores: np.ndarray, member: np.ndarray, top5: np.ndarray) -> dict:
    out = {}
    for subset, mask in (("all", np.ones(len(top5), bool)), ("top5", top5)):
        iv = pair_jackknife(scores[mask], member[mask], roc_auc, level=GATE_LEVEL)
        out[f"auc_{subset}"] = {"estimate": iv.estimate, "low": iv.low, "high": iv.high}
    out["tpr_1pct"] = tpr_at_fpr(scores, member, 0.01)
    out["tpr_5pct"] = tpr_at_fpr(scores, member, 0.05)
    return out


def head_analysis() -> dict:
    from experiments.frozen_head import formal_cia as fc
    from results.cia_v5.attackers import head_runs

    configs = {"gdp": [f"gdp-mu{lv:g}" for lv in head_runs.LEVELS], "mp": [f"mp-mu{lv:g}" for lv in head_runs.LEVELS]}
    arrays = {c: head_arrays(head_runs.load_records(c)) for c in ["vanilla", *configs["gdp"], *configs["mp"]]}
    p5_auc = round(float(roc_auc(calibrated_scores(arrays["gdp-mu2"]["pooled"], arrays["gdp-mu2"]["member"]),
                                 arrays["gdp-mu2"]["member"])), 3)
    if p5_auc != PUBLISHED_P5_GDP_MU2:
        raise SystemExit(f"P5 reproduction failed: {p5_auc} != {PUBLISHED_P5_GDP_MU2}")
    scores = {c: head_scores(a) for c, a in arrays.items()}
    attackers = list(scores["vanilla"])
    levels = {c: {"accuracy": float(a["accuracy"].mean()), "min_client": float(a["min_client"].mean()),
                  **{k: metrics(scores[c][k], a["member"], a["top5"]) for k in attackers}}
              for c, a in arrays.items()}
    gains = {c: {k: rz.paired_auc_difference(rz.Scored(scores[c][k], arrays[c]["member"], arrays[c]["accuracy"]),
                                             rz.Scored(scores[c]["standard_2d"], arrays[c]["member"],
                                                       arrays[c]["accuracy"]))
                 for k in attackers if k != "standard_2d"} for c in arrays}

    def curve(mech, attacker):
        return [fc.Point(scores[c][attacker], arrays[c]["member"], arrays[c]["accuracy"]) for c in configs[mech]]

    matched = {}
    for attacker in attackers:
        for target in HEAD_TARGETS:
            r = fc.matched(curve("mp", attacker), curve("gdp", attacker), target)
            m, ref = r["mechanism_auc"], r["reference_auc"]
            r["dprime_ratio"] = dprime(m) / dprime(ref) if ref >= 0.55 and not math.isnan(m) else None
            g = r["gate"]
            r["outcome"] = ("not testable" if r["testability"] != "testable" else
                            "equivalent" if -EQUIVALENCE <= g["low"] and g["high"] <= EQUIVALENCE else
                            "no detectable difference" if g["low"] <= 0 <= g["high"] else "different")
            matched[f"{attacker}@{target:.3f}"] = r
    # Does the new attacker raise global DP and metric privacy equally? Gain at matched accuracy, new minus standard.
    raised = {}
    for attacker in attackers:
        if attacker == "standard_2d":
            continue
        for target in HEAD_TARGETS:
            for mech in ("gdp", "mp"):
                raised[f"{mech}:{attacker}@{target:.3f}"] = fc.matched(curve(mech, attacker), curve(mech, "standard_2d"),
                                                                     target)["gate"]
    vanilla = levels["vanilla"]["standard_2d"]["auc_all"]["estimate"]
    return {"reproduced_p5_gdp_mu2_auc": p5_auc, "class_totals": class_totals().tolist(), "levels": levels,
            "gain_over_standard_per_config": gains, "mp_minus_gdp_matched": matched,
            "attacker_gain_at_matched_accuracy": raised,
            "vanilla_check": {"auc": vanilla, "threshold": VANILLA_THRESHOLD, "passed": vanilla >= VANILLA_THRESHOLD}}


def main() -> dict:
    out = {"reproduced_q1_0.740": reproduce_q1(), "alignment_plus_loss": alignment_plus_loss(), "head": head_analysis()}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, default=float, allow_nan=True) + "\n")
    return out


if __name__ == "__main__":
    out = main()
    h = out["head"]
    print(json.dumps({"q1": out["reproduced_q1_0.740"], "p5": h["reproduced_p5_gdp_mu2_auc"],
                      "alignment": {k: out["alignment_plus_loss"][k] for k in ("sum_minus_loss", "reading")},
                      "vanilla": h["vanilla_check"],
                      "auc": {c: {k: round(v[k]["auc_all"]["estimate"], 3) for k in v if isinstance(v[k], dict)}
                              | {"acc": round(v["accuracy"], 3)} for c, v in h["levels"].items()},
                      "mp_minus_gdp": {k: (_triple(v["gate"]) if v["testability"] == "testable" else v["testability"],
                                           v["outcome"]) for k, v in h["mp_minus_gdp_matched"].items()},
                      "raised": {k: _triple(v) if not math.isnan(v["estimate"]) else None
                                 for k, v in h["attacker_gain_at_matched_accuracy"].items()}}, indent=1))
