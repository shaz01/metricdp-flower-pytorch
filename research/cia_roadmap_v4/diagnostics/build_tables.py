"""Build research/cia_roadmap_v4/tables/ from committed analysis files and diagnostics/analysis.json.

1. handoff_v3_number_check.csv: every headline number of research/cia_roadmap_v3/RESULTS_HANDOFF.md (Sections 2-4),
   looked up in the named field of its committed analysis file and compared to 3 decimals.
2. matched_accuracy_evidence.csv: the matched-accuracy differences drawn in figures/matched_accuracy_evidence.png.
3. z1_*.csv, z2_*.csv, z3 tables: flat views of diagnostics/analysis.json (run diagnostics.py first).

    PYTHONPATH="$PWD" uv run --no-sync python research/cia_roadmap_v4/diagnostics/build_tables.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
REPO = V4.parents[1]
TABLES = V4 / "tables"

SOURCES = {
    "a1": "results/cia_v2/frontier/a1/analysis.json", "c1": "results/cia_v2/composite/analysis.json",
    "b1": "results/cia_v2/mechanisms/b1_subsampling/analysis.json",
    "re": "research/cia_roadmap_v3/reanalysis/analysis.json", "cf": "results/cia_v3/cifar10/analysis.json",
    "fc": "results/cia_v3/formal_cia/analysis.json", "p1": "results/cia_v3/paper_setting/analysis.json",
    "p3": "results/cia_v3/robustness/analysis.json",
}


def _near(d, target):
    keys = [k for k in d if k.replace(".", "", 1).isdigit()]
    return d[min(keys, key=lambda k: abs(float(k) - target))]


def _nearest(rows, target):
    return min(rows, key=lambda r: abs(r.get("target", r.get("target_accuracy", 9)) - target))


def _tri(d):
    return (d["estimate"], d["low"], d["high"])


def claims(j):
    """(section, claim, panel, attacker, handoff triple, source triple, source key)."""
    mp = j["a1"]["mechanisms"]
    fc = lambda n, cmp, t: _tri(_nearest(j["fc"]["matched"][n][cmp]["all"], t)["gate"])  # noqa: E731
    b1 = lambda q, t: _tri(_near(_near(j["b1"]["rates"], q)["matched"]["all"], t)["difference"])  # noqa: E731
    out = [
        ("A-3", "EuroSAT CNN, 0.740", "A", "standard", (-0.000, -0.019, 0.018), _tri(_near(mp["metric-privacy"]["matched"]["all"], .74)["difference"]), "a1"),
        ("A-3", "EuroSAT CNN, 0.660", "A", "standard", (0.015, -0.016, 0.045), _tri(_near(mp["metric-privacy"]["matched"]["all"], .66)["difference"]), "a1"),
        ("A-3", "CIFAR-10 CNN, 0.547", "A", "standard", (-0.002, -0.008, 0.005), _tri(_near(j["cf"]["g_a1"]["all"], .547)["difference"]), "cf"),
        ("A-3", "CIFAR-10 CNN, 0.319 (two-way)", "A", "standard", (-0.004, -0.041, 0.026), _tri(_near(j["cf"]["g_a1"]["all"], .319)["difference_two_way"]), "cf"),
        ("A-3", "Frozen head, 48 clients, 0.843", "A", "standard", (0.008, -0.001, 0.017), fc("48", "mp-gdp", .843), "fc"),
        ("A-3", "Frozen head, 48 clients, 0.714", "A", "standard", (-0.005, -0.015, 0.004), fc("48", "mp-gdp", .714), "fc"),
        ("A-3", "Frozen head, 480 pseudo, 0.910", "A", "standard", (-0.004, -0.043, 0.035), fc("480", "mp-gdp", .910), "fc"),
        ("A-3", "EuroSAT private median, 0.740", "A", "standard", (-0.006, -0.042, 0.031), _tri(_near(mp["private-median"]["matched"]["all"], .74)["difference"]), "a1"),
        ("A-3", "EuroSAT private median, 0.660", "A", "standard", (-0.011, -0.051, 0.029), _tri(_near(mp["private-median"]["matched"]["all"], .66)["difference"]), "a1"),
        ("D-4", "EuroSAT, 0.740", "B", "standard", (-0.095, -0.137, -0.053), _tri(_near(j["c1"]["g_c1"], .74)["difference"]), "c1"),
        ("D-4", "EuroSAT, 0.660", "B", "standard", (-0.108, -0.163, -0.053), _tri(_near(j["c1"]["g_c1"], .66)["difference"]), "c1"),
        ("D-4", "EuroSAT, 0.740 (P3 rerun)", "B", "standard", (-0.122, -0.158, -0.086), _tri(_near(j["p3"]["matched"]["standard_11"], .74)["gate"]), "p3"),
        ("D-4", "EuroSAT, 0.740", "B", "defense-aware", (-0.096, -0.136, -0.057), _tri(_near(j["c1"]["adaptive"]["defense_aware_vs_metric_privacy"]["all"], .74)["difference"]), "c1"),
        ("D-4", "EuroSAT, 0.660", "B", "defense-aware", (-0.094, -0.143, -0.044), _tri(_near(j["c1"]["adaptive"]["defense_aware_vs_metric_privacy"]["all"], .66)["difference"]), "c1"),
        ("D-4", "EuroSAT, 0.740", "B", "5-round schedule", (-0.071, -0.113, -0.030), _tri(_nearest(j["re"]["sampling_aware"]["c1_vs_mp"], .74)["gate"]), "re"),
        ("D-4", "EuroSAT, 0.660", "B", "5-round schedule", (-0.082, -0.135, -0.030), _tri(_nearest(j["re"]["sampling_aware"]["c1_vs_mp"], .66)["gate"]), "re"),
        ("D-4", "EuroSAT, 0.740 (P3 rerun)", "B", "5-round schedule", (-0.065, -0.120, -0.009), _tri(_near(j["p3"]["matched"]["sampling_aware_11"], .74)["gate"]), "p3"),
        ("D-4", "EuroSAT, 0.740", "B", "every-round schedule", (0.097, 0.042, 0.151), _tri(_near(j["p3"]["matched"]["every_round"], .74)["gate"]), "p3"),
        ("D-4", "EuroSAT, 0.740, all 51 checkpoints", "-", "standard", (-0.132, -0.186, -0.079), _tri(_near(j["p3"]["matched"]["all_51"], .74)["gate"]), "p3"),
        ("D-4", "EuroSAT, 0.740, 51 checkpoints plus z", "-", "every-round schedule", (0.082, 0.024, 0.140), _tri(_near(j["p3"]["matched"]["all_51_plus_z"], .74)["gate"]), "p3"),
        ("D-4", "CIFAR-10, 0.547", "B", "standard", (-0.017, -0.027, -0.007), _tri(_near(j["cf"]["g_c1_standard"]["all"], .547)["difference"]), "cf"),
        ("D-4", "CIFAR-10, 0.319", "B", "standard", (-0.055, -0.086, -0.025), _tri(_near(j["cf"]["g_c1_standard"]["all"], .319)["difference"]), "cf"),
        ("D-4", "CIFAR-10, 0.547", "B", "5-round schedule", (-0.007, -0.013, -0.001), _tri(_near(j["cf"]["g_c1_sampling_aware"], .547)["gate"]), "cf"),
        ("D-4", "CIFAR-10, 0.319", "B", "5-round schedule", (-0.040, -0.076, -0.003), _tri(_near(j["cf"]["g_c1_sampling_aware"], .319)["gate"]), "cf"),
        ("D-3", "EuroSAT q=0.25, 0.740", "C", "standard", (-0.102, -0.164, -0.040), b1(.25, .74), "b1"),
        ("D-3", "EuroSAT q=0.25, 0.660", "C", "standard", (-0.059, -0.096, -0.022), b1(.25, .66), "b1"),
        ("D-3", "EuroSAT q=0.5, 0.740", "C", "standard", (-0.036, -0.064, -0.008), b1(.5, .74), "b1"),
        ("D-3", "EuroSAT q=0.5, 0.660", "C", "standard", (-0.023, -0.054, 0.009), b1(.5, .66), "b1"),
        ("D-4", "Frozen head q=0.25, 0.714", "C", "standard", (-0.007, -0.050, 0.036), fc("48", "ss-gdp", .714), "fc"),
        ("D-4", "Frozen head q=0.25, 0.714", "C", "every-round schedule", (0.090, 0.040, 0.140), fc("48", "ss_sa-gdp", .714), "fc"),
        ("P5", "Head 48 clients, global DP mu=2, AUC", "-", "standard", (0.639, 0.598, 0.680), (j["fc"]["gate"]["48"]["auc"], *j["fc"]["gate"]["48"]["jackknife_975"]), "fc"),
        ("P5", "Head 480 pseudo-clients, global DP mu=2, AUC", "-", "standard", (0.480, 0.438, 0.523), (j["fc"]["gate"]["480"]["auc"], *j["fc"]["gate"]["480"]["jackknife_975"]), "fc"),
        ("P3", "IN count 8 vs 24, active differs", "-", "standard", (0.040, 0.009, 0.072), _tri(j["p3"]["in_count"]["difference"]), "p3"),
    ]
    for key, h in (("vanilla", (0.637, 0.474, 0.801)), ("gdp-z0.01", (1.0, 1.0, 1.0)), ("mp-z0.01", (1.0, 1.0, 1.0)),
                   ("gdp-z0.024", (0.973, 0.927, 1.018)), ("mp-z0.024", (0.985, 0.956, 1.014))):
        out.append(("A-7", f"Paper setting {key}, calibrated AUC", "-", "calibrated", h,
                    _tri(j["p1"]["configs"][key]["calibrated"]), "p1"))
    return out


def _write(name, rows):
    with open(TABLES / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    TABLES.mkdir(exist_ok=True)
    j = {k: json.loads((REPO / v).read_text()) for k, v in SOURCES.items()}
    check, evidence = [], []
    for sec, claim, panel, attacker, h, s, key in claims(j):
        match = all(abs(round(float(a), 3) - b) <= 0.0011 for a, b in zip(s, h))
        check.append({"section": sec, "claim": claim, "attacker": attacker, "handoff_estimate": h[0],
                      "handoff_low": h[1], "handoff_high": h[2], "source_estimate": s[0], "source_low": s[1],
                      "source_high": s[2], "source_file": SOURCES[key], "match": match})
        if panel != "-":
            evidence.append({"panel": panel, "row": claim, "attacker": attacker, "estimate": s[0], "low": s[1],
                             "high": s[2], "source_file": SOURCES[key]})
    _write("handoff_v3_number_check.csv", check)
    _write("matched_accuracy_evidence.csv", evidence)
    print(f"handoff numbers: {sum(r['match'] for r in check)} of {len(check)} match")

    a = json.loads((HERE / "analysis.json").read_text())
    z1, levels = [], []
    for name, v in a["z1"].items():
        z1.append({"attacker": name, "schedule_known": name in ("every_round_known", "sampling_aware_11"),
                   **{f"vs_mp11_{k}": v["vs_mp_11"][k] for k in ("estimate", "low", "high")},
                   **{f"vs_mp51_{k}": v["vs_mp_51"][k] for k in ("estimate", "low", "high")}})
        for level, s in v["levels"].items():
            levels.append({"attacker": name, "level": level, **s})
    _write("z1_schedule_blind.csv", z1)
    _write("z1_attacker_levels.csv", levels)
    _write("z1_per_round_signal.csv", [{k: v for k, v in s.items() if k != "histogram"} for s in a["z1_signal"]])
    _write("z1_analytic_model.csv", a["z1_analytic"])
    z2 = [{"config": k, "accuracy": v["accuracy"], "auc_11": v["auc_11"]["estimate"], "auc_51": v["auc_51"]["estimate"],
           **{f"diff_{x}": v["difference"][x] for x in ("estimate", "low", "high")},
           "tpr1_11": v["auc_11"]["tpr_at_1pct_fpr"], "tpr1_51": v["auc_51"]["tpr_at_1pct_fpr"]}
          for k, v in a["z2"]["metric_privacy_51_minus_11"].items()]
    _write("z2_every_round_full_participation.csv", z2)
    _write("z3_dprime_scale_check.csv", a["z3"]["dprime"])
    _write("z3_correlated_noise_screen.csv", a["z3"]["correlated_noise"])
    _write("z3_signal_persistence.csv", a["z3"]["persistence"])
    print("tables written to", TABLES.relative_to(REPO))


if __name__ == "__main__":
    main()
