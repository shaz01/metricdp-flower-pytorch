"""Check the v4 results handoff's headline numbers against their committed sources.

    python3 research/cia_roadmap_v4/handoff/check_numbers.py

Every source is read with `git show origin/<branch>:<path>`, so the check runs from `docs/cia-v4-handoff` without
merging any package branch (fetch first). A number matches when the source value rounded to the quoted precision (3 decimals; 2 for `d'`
ratios) equals the value quoted in `RESULTS_HANDOFF.md`, and the quoted text must occur in the handoff verbatim. Writes
`tables/handoff_v4_number_check.csv` and exits non-zero on any mismatch.
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
HANDOFF = V4 / "RESULTS_HANDOFF.md"
OUT = V4 / "tables" / "handoff_v4_number_check.csv"

ROUND = "feature/cia-v4-every-round"
PAPER = "feature/cia-v4-paper"
PFL = "feature/cia-v4-personalization"
COHORT = "feature/cia-v4-cohort"
LABEL = "feature/cia-v4-label-channel"
NOISE = "feature/cia-v4-noise-channel"
MASTER = "master"


@lru_cache(maxsize=None)
def _text(branch: str, path: str) -> str:
    return subprocess.check_output(["git", "show", f"origin/{branch}:{path}"], text=True)


def js(branch, path, *keys):
    value = json.loads(_text(branch, path))
    for k in keys:
        value = value[k]
    return value


def matched(setting, comparison, attacker, target, column="auc_diff"):
    rows = [r for r in csv.DictReader(io.StringIO(_text(PAPER, "results/cia_v4/paper/tables/matched_v4.csv")))
            if r["setting"] == setting and r["comparison"] == comparison and r["attacker"] == attacker
            and abs(float(r["target"]) - target) < 1e-3]
    assert len(rows) == 1, (setting, comparison, attacker, target, len(rows))
    return float(rows[0][column])


def table(path, key_column, key, column, branch=MASTER):
    rows = [r for r in csv.DictReader(io.StringIO(_text(branch, path))) if r[key_column] == key]
    assert len(rows) >= 1, (path, key)
    return float(rows[0][column])


Q1 = "results/cia_v4/every_round/analysis.json"
Q5A = "results/cia_v4/personalization/analysis.json"
Q5C = "results/cia_v4/personalization/control_analysis.json"
Q5S = "results/cia_v4/personalization/alignment_analysis.json"
Q6 = "results/cia_v4/cohort/head/analysis.json"
Q4 = "results/cia_v4/label_channel/analysis.json"
Q70 = "results/cia_v4/noise_channel/analysis.json"
Q7 = "results/cia_v4/noise_channel/q7_analysis.json"
Z1 = "research/cia_roadmap_v4/tables/z1_schedule_blind.csv"
Z1L = "research/cia_roadmap_v4/tables/z1_attacker_levels.csv"
Z1S = "research/cia_roadmap_v4/tables/z1_per_round_signal.csv"
Z2 = "research/cia_roadmap_v4/tables/z2_every_round_full_participation.csv"


def interval(quote, get):
    """Three checks (estimate, low, high) from one quoted 'e [l, h]' string."""
    e, rest = quote.split(" [")
    lo, hi = rest.rstrip("]").split(", ")
    return [(quote, e, lambda: get("estimate")), (quote, lo, lambda: get("low")), (quote, hi, lambda: get("high"))]


def checks():
    out = []
    add = out.append
    # A-3, Q1 every round (gate) and Q1 runs at 11 checkpoints
    out += interval("+0.008 [-0.010, +0.027]", lambda k: js(ROUND, Q1, "gate_g_q1", "0.740", k))
    out += interval("+0.015 [+0.000, +0.030]", lambda k: js(ROUND, Q1, "gate_g_q1", "0.660", k))
    out += interval("+0.002 [-0.018, +0.022]", lambda k: js(ROUND, Q1, "matched", "11_vs_11_all", "0.740", "gate", k))
    out += interval("+0.010 [-0.023, +0.043]", lambda k: js(ROUND, Q1, "matched", "11_vs_11_all", "0.660", "gate", k))
    out += interval("+0.044 [+0.004, +0.083]",
                    lambda k: js(ROUND, Q1, "matched", "mp51_vs_gdp11_all", "0.660", "gate", k))
    add(("Q1 two-way at 0.660", "-0.010", lambda: js(ROUND, Q1, "matched", "51_vs_51_all", "0.660", "two_way", "low")))
    add(("Q1 two-way at 0.660", "+0.042", lambda: js(ROUND, Q1, "matched", "51_vs_51_all", "0.660", "two_way", "high")))
    add(("Q1 d' ratio 0.740", "1.04", lambda: js(ROUND, Q1, "matched", "51_vs_51_all", "0.740", "dprime_ratio")))
    add(("Q1 gain, gdp 8x", "+0.007", lambda: js(ROUND, Q1, "levels", "q1-gdp-r8x", "gain_51_minus_11", "estimate")))
    add(("Q1 gain, mp 2x", "+0.041", lambda: js(ROUND, Q1, "levels", "p3-mp-r2x", "gain_51_minus_11", "estimate")))
    add(("Q1 gain, gdp 4x", "+0.029", lambda: js(ROUND, Q1, "levels", "q1-gdp-r4x", "gain_51_minus_11", "estimate")))
    # A-3, published rows through Q2's table
    add(("A-3 EuroSAT 0.740", "-0.000", lambda: matched("EuroSAT", "metric privacy - global DP", "standard 11", 0.74)))
    add(("A-3 EuroSAT 0.660", "+0.015", lambda: matched("EuroSAT", "metric privacy - global DP", "standard 11", 0.66)))
    add(("A-3 CIFAR-10 0.547", "-0.002",
         lambda: matched("CIFAR-10", "metric privacy - global DP", "standard 11", 0.547)))
    add(("A-3 frozen head 0.843", "+0.008",
         lambda: matched("frozen head n=48", "metric privacy - global DP", "standard", 0.843)))
    add(("A-3 frozen head 0.714", "-0.005",
         lambda: matched("frozen head n=48", "metric privacy - global DP", "standard", 0.714)))
    add(("A-3 frozen head 0.714 d' ratio", "0.93",
         lambda: matched("frozen head n=48", "metric privacy - global DP", "standard", 0.714, "dprime_ratio")))
    add(("A-3 480 at 0.921", "+0.239",
         lambda: matched("frozen head n=480", "metric privacy - global DP", "standard", 0.921)))
    # D-3/D-4 per threat model
    add(("Z1 standard 11", "-0.122", lambda: table(Z1, "attacker", "standard_11", "vs_mp11_estimate")))
    out += interval("+0.097 [+0.042, +0.151]",
                    lambda k: matched("EuroSAT", "composite (P3) - metric privacy", "every-round schedule-aware", 0.74,
                                      {"estimate": "auc_diff", "low": "auc_low", "high": "auc_high"}[k]))
    out += interval("-0.113 [-0.151, -0.075]",
                    lambda k: matched("EuroSAT", "composite (P3) - metric privacy",
                                      "Z1 best blind (mixture LR, true shift) + 11", 0.74,
                                      {"estimate": "auc_diff", "low": "auc_low", "high": "auc_high"}[k]))
    add(("C1 at 0.740", "-0.095", lambda: matched("EuroSAT", "composite (C1) - metric privacy", "standard 11", 0.74)))
    add(("C1 at 0.660", "-0.108", lambda: matched("EuroSAT", "composite (C1) - metric privacy", "standard 11", 0.66)))
    add(("CIFAR composite 0.547", "-0.017",
         lambda: matched("CIFAR-10", "composite - metric privacy", "standard 11", 0.547)))
    add(("CIFAR composite 0.319", "-0.055",
         lambda: matched("CIFAR-10", "composite - metric privacy", "standard 11", 0.319)))
    add(("frozen subsampling - MP 0.843", "+0.073",
         lambda: matched("frozen head n=48", "subsampling - metric privacy", "standard", 0.843)))
    add(("frozen subsampling - GDP T-B 0.714", "+0.090",
         lambda: matched("frozen head n=48", "subsampling - global DP", "schedule-aware", 0.714)))
    add(("Z1 sampled-round drop", "+0.329", lambda: table(Z1S, "level", "p3-comp-r0.000773", "mean_sampled")))
    add(("Z1 unsampled IN drop", "-0.109", lambda: table(Z1S, "level", "p3-comp-r0.000773", "mean_in_unsampled")))
    add(("Z2 MP 1x gain", "+0.025", lambda: table(Z2, "config", "p3-mp-r1x", "diff_estimate")))
    add(("Z2 MP 2x gain", "+0.041", lambda: table(Z2, "config", "p3-mp-r2x", "diff_estimate")))
    # Q6a-0
    add(("Q6a-0 median d'", "0.495", lambda: js(COHORT, Q6, "gate_statistic")))
    add(("Q6a-0 no-noise d'", "0.605", lambda: js(COHORT, Q6, "levels", "ss-free", "realized_dprime", "median")))
    out += interval("0.594 [0.557, 0.630]",
                    lambda k: js(COHORT, Q6, "levels", "ss-mu4", "attackers", "decoded schedule (CDA)",
                                 {"estimate": "auc"}.get(k, k)))
    out += interval("0.693 [0.661, 0.726]",
                    lambda k: js(COHORT, Q6, "levels", "ss-mu4", "attackers", "sampling-aware (known schedule)",
                                 {"estimate": "auc"}.get(k, k)))
    # Q4
    out += interval("-0.032 [-0.079, +0.015]", lambda k: js(LABEL, Q4, "comparisons", "0.843", "pn-gdp", "gate", k))
    out += interval("+0.007 [-0.028, +0.043]", lambda k: js(LABEL, Q4, "comparisons", "0.714", "pn-gdp", "gate", k))
    out += interval("-0.026 [-0.077, +0.025]",
                    lambda k: js(LABEL, Q4, "comparisons", "0.843", "pn presence-shadow", "gate", k))
    out += interval("-0.038 [-0.055, -0.022]", lambda k: js(LABEL, Q4, "comparisons", "0.843", "la-gdp", "gate", k))
    out += interval("-0.038 [-0.059, -0.017]", lambda k: js(LABEL, Q4, "comparisons", "0.714", "la-gdp", "gate", k))
    # Q5
    out += interval("0.470 [0.396, 0.544]", lambda k: js(PFL, Q5A, "attacker_51", "auc_all", k))
    out += interval("0.505 [0.320, 0.689]", lambda k: js(PFL, Q5C, "control_probe", "attacker_51", "auc_all", k))
    out += interval("0.663 [0.580, 0.747]",
                    lambda k: js(PFL, Q5C, "control_full_model", "attacker_51", "auc_all", k))
    vanilla = ("attackers", "q5b-vanilla")
    out += interval("0.521 [0.489, 0.554]",
                    lambda k: js(PFL, Q5S, *vanilla, "shadow_alignment", "all_rounds", "auc_all", k))
    out += interval("0.702 [0.655, 0.750]",
                    lambda k: js(PFL, Q5S, *vanilla, "full_shadow_loss", "all_rounds", "auc_all", k))
    out += interval("0.703 [0.626, 0.780]",
                    lambda k: js(PFL, Q5S, *vanilla, "full_shadow_alignment", "all_rounds", "auc_all", k))
    out += interval("-0.014 [-0.098, +0.070]",
                    lambda k: js(PFL, Q5S, "paired", "effect_E_pfl_minus_vanilla_body_alignment", k))
    add(("Q5 full alignment every 5th", "0.501",
         lambda: js(PFL, Q5S, *vanilla, "full_shadow_alignment", "every_5th_round", "auc_all", "estimate")))
    add(("Q5 personalized accuracy", "0.894", lambda: js(PFL, Q5S, "accuracy", "pfl_personalized")))
    add(("Q5 vanilla accuracy", "0.802", lambda: js(PFL, Q5S, "accuracy", "vanilla_full_model_global")))
    # Q7-0 and Q7
    add(("Q7-0 blind noise top decile", "0.669",
         lambda: js(NOISE, Q70, "q7-mp-r1x", "blind_noise", "top_decile", "estimate")))
    add(("Q7-0 oracle noise top decile", "0.668",
         lambda: js(NOISE, Q70, "q7-mp-r1x", "oracle_noise", "top_decile", "estimate")))
    for i, (comb, loss) in enumerate((("+0.012 [-0.029, +0.053]", "+0.009 [-0.004, +0.023]"),
                                      ("+0.000 [-0.039, +0.039]", "+0.007 [-0.008, +0.022]"))):
        out += interval(comb, lambda k, i=i: js(NOISE, Q7, "combined", i, "gate", k))
        out += interval(loss, lambda k, i=i: js(NOISE, Q7, "loss", i, "gate", k))
    out += interval("+0.117 [-0.153, +0.387]", lambda k: js(NOISE, Q7, "noise_top_decile", 0, "gate", k))
    out += interval("+0.096 [-0.199, +0.391]", lambda k: js(NOISE, Q7, "noise_top_decile", 1, "gate", k))
    add(("Q7 target 1", "0.614", lambda: js(NOISE, Q7, "targets", 0)))
    add(("Q7 target 2", "0.660", lambda: js(NOISE, Q7, "targets", 1)))
    return out


def main():
    text = HANDOFF.read_text()
    rows, bad = [], 0
    for quote, value, get in checks():
        places = len(value.split(".")[1])
        source = round(float(get()), places)
        quoted = float(value)
        in_text = quote in text if " [" in quote else value in text
        ok = abs(source - quoted) < 0.5 * 10 ** -places and in_text
        bad += not ok
        rows.append({"claim": quote, "quoted": value, "source_rounded": f"{source:+.{places}f}", "in_handoff": in_text,
                     "match": ok})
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
