"""Appendix D: in how many IN/OUT pairs is the IN world's final-round shadow loss the higher one?

    uv run --no-sync python research/cia_paper_combined/check_appendix_d.py

Reads the committed 3-client runs: count readable (Table a7, ``results/cia_v3/paper_setting``) and count hidden
(Table a7fd, ``results/cia_v6/a7_fixed_denominator``). Writes ``appendix_d_pairs.json`` beside this file.
"""
from collections import defaultdict
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROOTS = {"count readable": "results/cia_v3/paper_setting/results",
         "count hidden": "results/cia_v6/a7_fixed_denominator/results"}

rows = []
for design, root in ROOTS.items():
    pairs = defaultdict(dict)
    for manifest in sorted((ROOT / root).glob("*-pair*/manifest.json")):
        m = json.loads(manifest.read_text())
        if m["config"].startswith("fdcheck"):  # one-world reproduction check, not part of either table
            continue
        last = max(json.loads((manifest.parent / "measurements.json").read_text()), key=lambda r: r["round"])
        pairs[m["config"], m["pair"]][m["world"].lower()] = last
    for config in sorted({c for c, _ in pairs}):
        worlds = [w for (c, _), w in pairs.items() if c == config]
        assert all(set(w) == {"in", "out"} for w in worlds), config
        row = {"design": design, "config": config, "pairs": len(worlds), "round": worlds[0]["in"]["round"]}
        for loss in ("noisy_shadow_loss", "shadow_loss"):
            row[f"{loss}_in_higher"] = sum(w["in"][loss] > w["out"][loss] for w in worlds)
            row[f"{loss}_mean_in_out"] = [round(sum(w[s][loss] for w in worlds) / len(worlds), 3) for s in ("in", "out")]
        rows.append(row)
        print(row)
(HERE / "appendix_d_pairs.json").write_text(json.dumps(rows, indent=1) + "\n")
