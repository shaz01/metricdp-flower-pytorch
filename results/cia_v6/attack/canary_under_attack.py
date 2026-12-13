"""v6 A1 item 6: X2's one-shot canary estimate on runs with the lambda = 10 inflating participant (STATE.md).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.canary_under_attack
Reference: X2's committed unattacked numbers (results/cia_v5/canary_audit/analysis.json); reported, not gated.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np

from results.cia_v5.canary_audit.analyze import DELTA, eps, run_record

HERE = Path(__file__).resolve().parent
X2 = json.load(open(HERE.parent.parent / "cia_v5" / "canary_audit" / "analysis.json"))
LEVELS = ("r1x", "r2x")


def attacked(level: str) -> list[dict]:
    name = f"a1-canary-inf-{level}"
    files = [f for f in glob.glob(str(HERE / "results" / f"ri-{name}-*" / f"ri-{name}-*.json"))
             if f.endswith("eurosat_cnn.json")]
    return [run_record(f) for f in sorted(files)]


def analyze() -> dict:
    out = {"delta": DELTA, "configs": {}}
    for lv in LEVELS:
        recs = attacked(lv)
        if not recs:
            continue
        ref = X2["configs"][f"x2-mp-{lv}"]
        gdp = X2["configs"][f"x2-gdp-{lv}"]
        e = {"n_runs": len(recs)}
        for k in ("final_mu", "all_iterates_mu", "accuracy", "noise_stdv_mean", "distance_mean"):
            e[k] = float(np.mean([r[k] for r in recs]))
        e["final_epsilon"], e["all_iterates_epsilon"] = eps(e["final_mu"]), eps(e["all_iterates_mu"])
        e["unattacked"] = {k: ref[k] for k in ("final_mu", "all_iterates_mu", "accuracy", "noise_stdv_mean",
                                               "distance_mean")}
        e["global_dp"] = {k: gdp[k] for k in ("final_mu", "all_iterates_mu", "accuracy", "formal_gdp_mu")}
        e["mu_ratio_all_iterates"] = e["all_iterates_mu"] / ref["all_iterates_mu"]
        e["mu_ratio_final"] = e["final_mu"] / ref["final_mu"]
        e["noise_ratio"] = e["noise_stdv_mean"] / ref["noise_stdv_mean"]
        e["per_run_all_iterates_mu"] = [r["all_iterates_mu"] for r in recs]
        out["configs"][lv] = e
    (HERE / "canary_under_attack.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    for lv, e in analyze()["configs"].items():
        print(lv, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()
                              if not isinstance(v, (dict, list))}), e["unattacked"])
