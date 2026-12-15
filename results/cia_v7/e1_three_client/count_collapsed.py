"""Count worlds with at least one collapsed round (every update zero-norm; aggregation skipped) per level and world.

Run from the repo root: python -m results.cia_v7.e1_three_client.count_collapsed. Reads item 16's committed worlds
(pairs 0-43) and E1's (pairs 44 onward); writes collapsed.json beside this file.
"""
import glob
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = ["results/cia_v6/a7_matched", "results/cia_v7/e1_three_client/results"]
CONFIGS = ["m-gdp-z0.01", "m-gdp-z0.024", "m-mp-z0.024", "m-mp-z0.05"]


def collapsed_rounds(obj):
    if isinstance(obj, dict):
        return sum((v == 1.0) if k == "metric-dp-aggregation-collapsed" else collapsed_rounds(v) for k, v in obj.items())
    if isinstance(obj, list):
        return sum(collapsed_rounds(v) for v in obj)
    return 0


def main():
    out = {}
    for config in CONFIGS:
        found = {}
        for root in ROOTS:
            for f in glob.glob(f"{root}/**/paper-{config}-d1-pair*__*.json", recursive=True):
                if f.endswith(".evaluation.json"):
                    continue
                m = re.search(r"pair(\d+)-(in|out)__", f)
                key = (int(m.group(1)), m.group(2))
                if key in found:
                    raise ValueError(f"duplicate world {config} {key}")
                found[key] = collapsed_rounds(json.loads(Path(f).read_text()))
        res = {}
        for world in ("in", "out"):
            for name, lo, hi in (("pairs_0_43", 0, 44), ("pairs_44_83", 44, 84), ("pairs_0_83", 0, 84)):
                keys = [k for k in found if k[1] == world and lo <= k[0] < hi]
                res[f"{world}_{name}"] = {"worlds": len(keys), "with_collapse": sum(found[k] > 0 for k in keys)}
        out[config] = res
    (HERE / "collapsed.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({c: {k: v["with_collapse"] for k, v in r.items()} for c, r in out.items()}, indent=1))


if __name__ == "__main__":
    main()
