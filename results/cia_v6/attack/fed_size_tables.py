"""Derived tables for items 11, 13, 14 from fed_size_analysis*.json (tables/fed_size_*.csv)."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def write(level: str, name: str) -> None:
    d = json.loads((HERE / name).read_text())
    rows = []
    for n, arms in d["by_n"].items():
        for arm, v in arms.items():
            if v.get("all_rounds_rejected"):
                rows.append({"mu": level, "n": n, "arm": arm, "auc": "", "minus_vanilla": "", "low": "", "high": "", "minus_mp": "", "removed": "",
                             "accuracy": v["accuracy"], "noise_ratio_vs_mp": "", "note": "every round rejected: no model released"})
                continue
            rows.append({"mu": level, "n": n, "arm": arm, "auc": round(v["auc"][0], 4), "minus_vanilla": round(v["minus_vanilla"][0], 4),
                         "low": round(v["minus_vanilla"][1], 4), "high": round(v["minus_vanilla"][2], 4), "minus_mp": round(v["minus_mp"][0], 4),
                         "removed": v["removed"], "accuracy": round(v["accuracy"], 4),
                         "noise_ratio_vs_mp": "" if v["noise_ratio_vs_mp"] is None else round(v["noise_ratio_vs_mp"], 4), "note": ""})
    with (HERE / "tables" / f"fed_size_mu{level}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    write("8", "fed_size_analysis.json")
    write("2", "fed_size_analysis_mu2.json")
