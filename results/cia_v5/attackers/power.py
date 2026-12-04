"""Roadmap v5 A0 item 4: can S1's and S2's designs read a planted 0.05 AUC difference at R = 32?

The gate interval is A1's matched difference with the leave-one-pair-out jackknife at 97.5% (t quantile, 15 df at
R = 32). Its width is set by how differently the two compared arms train: arms that share seeds and nearly the same
update (metric privacy against global DP) have narrow intervals; arms that train on different data or objectives
(PN, RR-Label, data minimization, logit adjustment against global DP; the composite against metric privacy) have wide
ones. LSMA trains a different objective on the same seeds, so its intervals against global DP are expected to be
like the second group. This script reads the committed gate intervals of every such comparison at S1's design (Q4,
P5) and S2's design (Q1, P3), converts each half-width ``h`` into a jackknife standard error ``h / t``, and gives the
power of the gate's "interval below 0" for a true difference of -0.05,

    power = P(estimate + t SE < 0 | true -0.05) = Phi((0.05 - t SE) / SE),

at R = 32 and, assuming the standard error scales as ``1 / sqrt(R)``, at R = 64 and 96.

A first, synthetic version (Gaussian trajectories, independent arms) was stopped after one design: its planted -0.05
came out as -0.024 on average (the AUC-to-effect calibration was biased), so its power numbers were not usable; its
mean half-width at S1's 0.843 target, 0.042, agrees with the committed comparisons below. Recorded in STATE.md.

Readable (pre-stated in STATE.md): power at least 0.8 for the median comparison of the different-training group.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.attackers.power
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm, t as student

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EFFECT = 0.05
LEVEL = 0.975


def t_quantile(pairs: int) -> float:
    return float(student.ppf(0.5 + LEVEL / 2, pairs - 1))


def power(half_width: float, pairs: int = 16, scale: float = 1.0) -> float:
    q = t_quantile(16)
    se = half_width / q * scale
    return float(norm.cdf((EFFECT - t_quantile(pairs) * se) / se))


def committed() -> dict:
    q4 = json.loads((REPO / "results/cia_v4/label_channel/analysis.json").read_text())["comparisons"]
    q1 = json.loads((REPO / "results/cia_v4/every_round/analysis.json").read_text())["matched"]["51_vs_51_all"]
    p5 = json.loads((REPO / "results/cia_v3/formal_cia/analysis.json").read_text())
    rows = []
    for target, comparisons in q4.items():
        for key in ("pn-gdp", "rr-gdp", "dm-gdp", "la-gdp", "pn-dm"):
            g = comparisons[key]["gate"]
            rows.append({"design": "S1 head", "source": "v4 Q4", "comparison": key, "target": target,
                         "group": "different training", "half_width": (g["high"] - g["low"]) / 2})
    for result in p5["matched"]["48"]["mp-gdp"]["all"]:
        g = result["gate"]
        rows.append({"design": "S1 head", "source": "v3 P5", "comparison": "mp-gdp", "target": f"{result['target']:.3f}",
                     "group": "near-identical training", "half_width": (g["high"] - g["low"]) / 2})
    for target, result in q1.items():
        g = result["gate"]
        rows.append({"design": "S2 CNN", "source": "v4 Q1", "comparison": "mp-gdp every round", "target": target,
                     "group": "near-identical training", "half_width": (g["high"] - g["low"]) / 2})
    # v3 P3 / Q3 write-up (results/cia_v4/sampling/WRITEUP.md, RESULTS_HANDOFF D-3/D-4): the composite against metric
    # privacy on S2's design (design seed 2, R = 32), every round, schedule known: +0.097 [+0.042, +0.151];
    # standard attacker -0.122 [-0.158, -0.086]; all 51 rounds blind -0.132 [-0.186, -0.079].
    for name, low, high in (("composite-mp every round T-B", 0.042, 0.151), ("composite-mp standard T-A", -0.158, -0.086),
                            ("composite-mp 51 rounds blind T-A", -0.186, -0.079)):
        rows.append({"design": "S2 CNN", "source": "v3 P3 / v4 Q3", "comparison": name, "target": "0.740",
                     "group": "different training", "half_width": (high - low) / 2})
    return rows


def main() -> dict:
    rows = committed()
    for r in rows:
        r["power_R32"] = power(r["half_width"])
        r["power_R64"] = power(r["half_width"], pairs=32, scale=1 / math.sqrt(2))
        r["power_R96"] = power(r["half_width"], pairs=48, scale=1 / math.sqrt(3))
    summary = {}
    for design in ("S1 head", "S2 CNN"):
        group = [r for r in rows if r["design"] == design and r["group"] == "different training"]
        hw = float(np.median([r["half_width"] for r in group]))
        summary[design] = {"comparisons": len(group), "median_half_width_R32": hw,
                           "power_R32": power(hw), "power_R64": power(hw, 32, 1 / math.sqrt(2)),
                           "power_R96": power(hw, 48, 1 / math.sqrt(3)),
                           "readable_R32": power(hw) >= 0.8,
                           "readable_R64": power(hw, 32, 1 / math.sqrt(2)) >= 0.8}
    out = {"effect": EFFECT, "level": LEVEL, "rows": rows, "summary": summary}
    (HERE / "power.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(main()["summary"], indent=1))
