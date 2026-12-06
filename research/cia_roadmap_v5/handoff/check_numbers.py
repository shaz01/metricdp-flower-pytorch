"""Check the v5 results handoff's headline numbers against their committed sources.

    git fetch origin && python3 research/cia_roadmap_v5/handoff/check_numbers.py

v5 sources are read with `git show origin/<branch>:<path>` from each package branch. Part B's numbers are checked by
v4's own `check_numbers.checks()`, re-pointed at `origin/master` (v4 is merged and its branches are deleted). A number
matches when the source value rounded to the quoted precision equals the quoted value and the quote occurs verbatim
in `RESULTS_HANDOFF.md`. Writes `tables/handoff_v5_number_check.csv`; exits non-zero on any mismatch.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
V5 = HERE.parent
HANDOFF = V5 / "RESULTS_HANDOFF.md"
OUT = V5 / "tables" / "handoff_v5_number_check.csv"

LSMA = ("feature/cia-v5-lsma", "results/cia_v5/lsma/analysis.json")
V1 = ("feature/cia-v5-release-policy", "results/cia_v5/release_policy/analysis.json")
V2 = ("feature/cia-v5-secret-submodels", "results/cia_v5/secret_submodels/analysis.json")
X1H = ("feature/cia-v5-dispersion-inflation", "results/cia_v5/dispersion_inflation/head_analysis.json")
X10 = ("feature/cia-v5-dispersion-inflation", "results/cia_v5/dispersion_inflation/prediction.json")
X1E = ("feature/cia-v5-dispersion-inflation", "results/cia_v5/dispersion_inflation/eurosat_analysis.json")
A5 = ("feature/cia-v5-attackers", "results/cia_v5/attackers/item5.json")
X2 = ("feature/cia-v5-canary-audit", "results/cia_v5/canary_audit/analysis.json")
S2P = ("feature/cia-v5-lsma-cnn", "results/cia_v5/lsma_cnn/pilot.json")
Q3T = ("feature/cia-v5-q3t", "results/cia_v5/q3t/analysis.json")
S2W = ("feature/cia-v5-lsma-cnn", "results/cia_v5/lsma_cnn/warm_start/analysis.json")
S4 = ("feature/cia-v5-premise", "results/cia_v5/premise/analysis.json")


@lru_cache(maxsize=None)
def _text(branch: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"origin/{branch}:{path}"], text=True)


def js(source, *keys):
    value = json.loads(_text(*source))
    for k in keys:
        value = value[k]
    return value


def interval(quote, get):
    e, rest = quote.split(" [")
    lo, hi = rest.rstrip("]").split(", ")
    return [(quote, e, lambda: get("estimate")), (quote, lo, lambda: get("low")), (quote, hi, lambda: get("high"))]


def listed(quote, values):
    """An 'e [l, h]' quote against a [estimate, low, high] list."""
    return interval(quote, lambda k: values()[("estimate", "low", "high").index(k)])


def checks():
    out = []
    add = out.append
    # S1
    for t, c, q in (("0.843", "lsma-gdp", "-0.101 [-0.136, -0.065]"), ("0.843", "lsma-mp", "-0.107 [-0.141, -0.072]"),
                    ("0.843", "lsma-pn", "-0.069 [-0.106, -0.033]"), ("0.843", "lsma-ctrl", "-0.088 [-0.122, -0.053]"),
                    ("0.714", "lsma-gdp", "+0.015 [-0.030, +0.059]"), ("0.714", "lsma-ctrl", "+0.042 [+0.013, +0.072]")):
        out += interval(q, lambda k, t=t, c=c: js(LSMA, "gate", t, "comparisons", c, "gate", k))
    for t, c, q in (("0.843", "lsma-gdp", "-0.112 [-0.165, -0.059]"), ("0.843", "lsma-mp", "-0.120 [-0.172, -0.068]"),
                    ("0.843", "lsma-pn", "-0.077 [-0.135, -0.018]"), ("0.843", "lsma-ctrl", "-0.076 [-0.134, -0.019]"),
                    ("0.714", "lsma-gdp", "-0.055 [-0.109, -0.001]"), ("0.714", "lsma-ctrl", "-0.012 [-0.075, +0.052]")):
        out += interval(q, lambda k, t=t, c=c: js(LSMA, "gate_block1_R32", t, "comparisons", c, "gate", k))
    add(("S1 vanilla check", "0.926", lambda: js(LSMA, "vanilla_check", "auc")))
    add(("S1 LSMA AUC at 0.843", "0.537", lambda: js(LSMA, "gate", "0.843", "comparisons", "lsma-gdp", "mechanism_auc")))
    add(("S1 global DP AUC at 0.843", "0.638",
         lambda: js(LSMA, "gate", "0.843", "comparisons", "lsma-gdp", "reference_auc")))
    add(("P5 reproduction", "0.639", lambda: js(LSMA, "reproduction", "p5_gdp_mu2_auc", "got")))
    # V1
    for key, t, q in (("global_dp: final minus all51", "0.740", "-0.095 [-0.138, -0.053]"),
                      ("metric_privacy: final minus all51", "0.740", "-0.105 [-0.142, -0.067]"),
                      ("composite: final minus all51", "0.740", "-0.022 [-0.065, +0.020]"),
                      ("final: metric_privacy minus global_dp", "0.740", "-0.001 [-0.020, +0.019]"),
                      ("all51: metric_privacy minus global_dp", "0.740", "+0.008 [-0.010, +0.027]"),
                      ("final: composite (T-A) minus metric_privacy", "0.740", "-0.078 [-0.129, -0.027]"),
                      ("all51: composite (T-A) minus metric_privacy", "0.740", "-0.160 [-0.213, -0.107]"),
                      ("all51: composite (T-B) minus metric_privacy", "0.740", "+0.069 [+0.019, +0.118]")):
        out += interval(q, lambda k, key=key, t=t: js(V1, "matched", key, t, "gate", k))
    # V2
    for key, mech, q in (("d2|0.843", "gdp", "+0.009 [-0.010, +0.027]"), ("d2|0.843", "mp", "+0.001 [-0.012, +0.014]"),
                         ("d2|0.714", "gdp", "-0.006 [-0.017, +0.005]"), ("d2|0.714", "mp", "-0.001 [-0.010, +0.009]"),
                         ("d4|0.843", "gdp", "-0.004 [-0.034, +0.026]"), ("d4|0.843", "mp", "-0.012 [-0.037, +0.013]"),
                         ("d4|0.714", "gdp", "-0.033 [-0.054, -0.013]"), ("d4|0.714", "mp", "-0.028 [-0.047, -0.009]")):
        out += interval(q, lambda k, key=key, mech=mech: js(V2, "gate", key, "comparisons", mech, "gate", k))
    for key, q in (("d2|0.843", "+0.065 [+0.030, +0.100]"), ("d2|0.714", "+0.039 [-0.015, +0.092]"),
                   ("d4|0.843", "+0.153 [+0.105, +0.201]"), ("d4|0.714", "+0.105 [+0.043, +0.166]")):
        out += interval(q, lambda k, key=key: js(V2, "reported_TB", f"{key}|TB-gdp", "gate", k))
    # X1 head
    for c, auc, acc in (("mp-mu2", "0.631", "0.830"), ("mpinf-mu2", "0.810", "0.916"), ("mpalt-mu2", "0.747", "0.854"),
                        ("mpclipinf-mu2", "0.592", "0.740"), ("pmedinf-mu2", "0.560", "0.736"),
                        ("mp-mu4", "0.708", "0.888"), ("mpinf-mu4", "0.865", "0.920"), ("mpalt-mu4", "0.802", "0.899"),
                        ("mpclipinf-mu4", "0.665", "0.864"), ("pmedinf-mu4", "0.633", "0.839")):
        add((f"{c} AUC", auc, lambda c=c: js(X1H, "levels", c, "auc")[0]))
        add((f"{c} accuracy", acc, lambda c=c: js(X1H, "levels", c, "accuracy")))
    add(("X1 vanilla", "0.921", lambda: js(X1H, "vanilla_auc")[0]))
    for key, q in (("0.843|mpinf-gdp", "+0.024 [-0.001, +0.050]"), ("0.843|mpalt-gdp", "+0.099 [+0.051, +0.148]"),
                   ("0.714|mpalt-gdp", "+0.083 [+0.038, +0.128]"), ("0.843|mpclipinf-gdp", "+0.012 [+0.001, +0.023]"),
                   ("0.843|pmedinf-gdp", "+0.004 [-0.046, +0.054]")):
        out += interval(q, lambda k, key=key: js(X1H, "matched_vs_gdp", key, k))
    add(("X1-0 predicted 1x", "0.703", lambda: js(X10, "metric_privacy", "p3-mp-r1x", "validation", "auc_11")))
    add(("X1-0 predicted 2x", "0.678", lambda: js(X10, "metric_privacy", "p3-mp-r2x", "validation", "auc_11")))
    add(("X1-0 observed 2x", "0.679", lambda: js(X10, "metric_privacy", "p3-mp-r2x", "observed", "auc_11")))
    # X1 EuroSAT
    add(("X1E vanilla", "0.723", lambda: js(X1E, "vanilla_auc")))
    for c, acc, auc, ratio, q in (("x1-mp-r2x-inf10", "0.794", "0.719", "0.15", "-0.005 [-0.026, +0.016]"),
                                  ("x1-mp-r4x-inf10", "0.783", "0.719", "0.18", "-0.005 [-0.031, +0.022]"),
                                  ("x1-mpclip-r4x-inf10", "0.676", "0.671", "0.58", "-0.052 [-0.086, -0.018]")):
        add((f"{c} accuracy", acc, lambda c=c: js(X1E, "configs", c, "accuracy")))
        add((f"{c} AUC", auc, lambda c=c: js(X1E, "configs", c, "auc_11")[0]))
        add((f"{c} noise ratio", ratio, lambda c=c: js(X1E, "configs", c, "noise_ratio")))
        out += listed(q, lambda c=c: js(X1E, "configs", c, "attacked_minus_vanilla"))
    for c, acc in (("x1-mp-r2x-inf10", "0.678"), ("x1-mp-r4x-inf10", "0.606")):
        add((f"{c} unattacked accuracy", acc, lambda c=c: js(X1E, "configs", c, "unattacked_accuracy")))
    # Q3-T
    for c, lv, m in (("q3t-comp-r0.000773", "0.537 [0.492, 0.581]", "0.562"), ("q3t-comp-r0.003092", "0.534 [0.501, 0.567]", "0.549")):
        out += listed(lv, lambda c=c: [js(Q3T, "gate", c, "auc", k) for k in ("estimate", "low", "high")])
        add((f"{c} model", m, lambda c=c: js(Q3T, "gate", c, "model_blind_auc")))
    add(("Q3T T-B 1", "0.885", lambda: js(Q3T, "levels", "known_schedule_TB", "q3t-comp-r0.000773", "estimate")))
    add(("Q3T T-B 2", "0.852", lambda: js(Q3T, "levels", "known_schedule_TB", "q3t-comp-r0.003092", "estimate")))
    add(("Q3T acc 1", "0.841", lambda: js(Q3T, "accuracy", "q3t-comp-r0.000773")))
    add(("Q3T acc 2", "0.798", lambda: js(Q3T, "accuracy", "q3t-comp-r0.003092")))
    # S4 part (i)
    out += listed("-0.051 [-0.078, -0.025]", lambda: js(S4, "feature_skewed", "surrogate_minus_real"))
    out += listed("-0.009 [-0.028, +0.009]", lambda: js(S4, "unskewed_m2", "surrogate_minus_real"))
    add(("S4 surrogate", "0.699", lambda: js(S4, "feature_skewed", "d1_surrogate", "auc")[0]))
    add(("S4 real", "0.750", lambda: js(S4, "feature_skewed", "real_shadow", "auc")[0]))
    # S2 warm start
    for c, q in (("s2-warm-free", "0.136"), ("s2-warm-r0.003092", "0.144")):
        add((f"{c} final", q, lambda c=c: js(S2W, "levels", c, "final")))
    add(("warm free at switch", "0.589", lambda: js(S2W, "levels", "s2-warm-free", "at_switch")))
    add(("warm noisy at switch", "0.535", lambda: js(S2W, "levels", "s2-warm-r0.003092", "at_switch")))
    # S2 pilot
    for k, q in (("sliced|r0.003092", "0.114"), ("onestep|r0.003092", "0.113"), ("sliced|free", "0.151"),
                 ("onestep|free", "0.139")):
        add((f"S2 pilot {k}", q, lambda k=k: js(S2P, "accuracy", k)))
    # X2
    for c, r in (("x2-gdp-r1x", "0.91"), ("x2-gdp-r2x", "0.97"), ("x2-gdp-r4x", "0.99")):
        add((f"{c} validation ratio", r, lambda c=c: js(X2, "validation", c, "ratio")))
    for c, f in (("x2-gdp-r1x", "142.9"), ("x2-gdp-r2x", "71.5"), ("x2-gdp-r4x", "35.7")):
        add((f"{c} formal mu", f, lambda c=c: js(X2, "configs", c, "formal_gdp_mu")))
    for t, arm, v in (("0.740", "gdp", "90.8"), ("0.740", "mpin", "83.0"), ("0.660", "gdp", "37.5"),
                      ("0.660", "mp", "33.6"), ("0.660", "mpin", "33.4")):
        add((f"X2 matched {t} {arm}", v, lambda t=t, arm=arm: js(X2, "matched", t, arm, "all_iterates_mu")))
    add(("X2 mp 1x", "79.0", lambda: js(X2, "configs", "x2-mp-r1x", "all_iterates_mu")))
    add(("X2 mpin 1x", "91.0", lambda: js(X2, "configs", "x2-mpin-r1x", "all_iterates_mu")))
    # A0 item 5
    out += listed("+0.052 [+0.016, +0.088]", lambda: js(A5, "configs", "vanilla", "wlia_minus_d1"))
    out += listed("-0.105 [-0.172, -0.039]", lambda: js(A5, "configs", "gdp-mu2", "wlia_minus_d1"))
    add(("WLIA vanilla", "0.747", lambda: js(A5, "configs", "vanilla", "wlia", "auc")[0]))
    add(("virtual-client vanilla", "0.709", lambda: js(A5, "configs", "vanilla", "virtual_client", "auc")[0]))
    return out


def v4_checks():
    path = V5.parent / "cia_roadmap_v4" / "handoff" / "check_numbers.py"
    spec = importlib.util.spec_from_file_location("v4_check_numbers", path)
    v4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v4)
    v4._text = lru_cache(maxsize=None)(lambda branch, p: subprocess.check_output(
        ["git", "show", f"origin/master:{p}"], text=True))
    return v4.checks()


def main():
    text = HANDOFF.read_text()
    rows, bad = [], 0
    for part, items in (("v5", checks()), ("v2-v4", v4_checks())):
        for quote, value, get in items:
            places = len(value.split(".")[1])
            source = round(float(get()), places)
            in_text = quote in text if " [" in quote else value in text
            ok = abs(source - float(value)) < 0.5 * 10 ** -places and in_text
            bad += not ok
            rows.append({"part": part, "claim": quote, "quoted": value, "source_rounded": f"{source:+.{places}f}",
                         "in_handoff": in_text, "match": ok})
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows) - bad} of {len(rows)} match")
    for r in rows:
        if not r["match"]:
            print("MISMATCH", r)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
