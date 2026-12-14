"""Forest plot: attack AUC, metric privacy minus global DP at matched accuracy, standard attacker, one row per cell
of Table tab:a3 (the two EuroSAT "every round" rows are left out).

    PYTHONPATH="$PWD" uv run --no-sync --with matplotlib python research/cia_paper_combined/make_summary_figure.py

Writes figures/summary_matched.pdf. Every plotted value is read from the committed analysis JSON named in ROWS; the
table strings in `expected` are used only to assert that the JSON value, rounded to three decimals, is the table's.
To add a setting, append a row to ROWS (a second EuroSAT partition, the 3-client setting, ...).

ROWS fields: group (separator block), label (y label), json (path from the repo root), select (path into the JSON: a key,
or a dict {field: value} that picks the one list element whose fields match), keys (names of the estimate, low and high
fields at the end of the path; for a nested {"estimate","low","high"} object give one key and the three sub-keys are
used), expected (table text for estimate, low, high).
"""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "figures" / "summary_matched.pdf"
MARGIN = 0.03

V4 = "results/cia_v4/paper/analysis.json"
HEAD6 = "results/cia_v6/attack/small_head_analysis.json"
FEM = "results/cia_v6/femnist/analysis_full.json"
FLAT = ("auc_diff", "auc_low", "auc_high")  # flat fields of a row of results/cia_v4/paper/analysis.json "matched"
NEST = ("estimate", "low", "high")


def v4(setting, target, attacker="standard 11", comparison="metric privacy - global DP"):
    return [
        "matched",
        {"group": "A-3", "setting": setting, "comparison": comparison, "attacker": attacker, "target": target},
    ]


ROWS = [
    dict(group="EuroSAT", label="EuroSAT, acc. 0.740", json=V4, select=v4("EuroSAT", 0.74), keys=FLAT,
         expected=("-0.000", "-0.019", "+0.018")),
    dict(group="EuroSAT", label="EuroSAT, acc. 0.660", json=V4, select=v4("EuroSAT", 0.66), keys=FLAT,
         expected=("+0.015", "-0.016", "+0.045")),
    dict(group="CIFAR-10", label="CIFAR-10, acc. 0.547", json=V4, select=v4("CIFAR-10", 0.54725625), keys=FLAT,
         expected=("-0.002", "-0.008", "+0.005")),
    dict(group="Frozen head, 48 clients", label="Frozen head 48, acc. 0.843", json=V4,
         select=v4("frozen head n=48", 0.843, attacker="standard"), keys=FLAT,
         expected=("+0.008", "-0.001", "+0.017")),
    dict(group="Frozen head, 48 clients", label="Frozen head 48, acc. 0.714", json=V4,
         select=v4("frozen head n=48", 0.714, attacker="standard"), keys=FLAT,
         expected=("-0.005", "-0.015", "+0.004")),
    dict(group="Frozen head, 6 clients", label="Frozen head 6, acc. 0.619", json=HEAD6,
         select=["matched_mp_minus_gdp", "0.619"], keys=NEST, expected=("+0.007", "+0.002", "+0.012")),
    dict(group="Frozen head, 6 clients", label="Frozen head 6, acc. 0.807", json=HEAD6,
         select=["matched_mp_minus_gdp", "0.807"], keys=NEST, expected=("-0.013", "-0.017", "-0.009")),
    dict(group="FEMNIST by writer", label="FEMNIST, acc. 0.318", json=FEM,
         select=["matched", {"target": 0.3178557670357265}, "difference"], keys=NEST, expected=("-0.003", "-0.016", "+0.011")),
    dict(group="FEMNIST by writer", label="FEMNIST, acc. 0.063", json=FEM,
         select=["matched", {"target": 0.06343275596393105}, "difference"], keys=NEST, expected=("-0.033", "-0.064", "-0.002")),
]

# Okabe-Ito colours, one per group; grey for neutral elements
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
GREY = "#6b6b6b"


def fmt(v):
    return f"{v:+.3f}"


def resolve(row, cache={}):
    path = row["json"]
    if path not in cache:
        cache[path] = json.loads((ROOT / path).read_text())
    node = cache[path]
    for step in row["select"]:
        if isinstance(step, dict):
            hits = [x for x in node if all(x.get(k) == v for k, v in step.items())]
            assert len(hits) == 1, f"{row['label']}: {len(hits)} rows match {step} in {path}"
            node = hits[0]
        else:
            node = node[step]
    if row["keys"] == NEST:
        vals = [node[k] for k in NEST]
        used = "/".join(str(s) if not isinstance(s, dict) else str(s) for s in row["select"]) + "/{estimate,low,high}"
    else:
        vals = [node[k] for k in row["keys"]]
        used = "/".join(str(s) for s in row["select"]) + "/{" + ",".join(row["keys"]) + "}"
    got = tuple(fmt(v) for v in vals)
    assert got == tuple(row["expected"]), f"{row['label']}: JSON gives {got}, table says {row['expected']} ({path})"
    return vals, used


def main():
    data = []
    for r in ROWS:
        vals, used = resolve(r)
        data.append((r, vals))
        print(f"OK {r['label']:30s} {r['expected']}  {r['json']}  {used}")

    n = len(data)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.axvspan(-MARGIN, MARGIN, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=0.8, zorder=1)
    groups = list(dict.fromkeys(r["group"] for r, _ in data))
    ypos, y, prev = [], 0.0, None
    for r, _ in data:
        if prev is not None and r["group"] != prev:
            y += 0.6
        ypos.append(y)
        y += 1.0
        prev = r["group"]
    for (r, (e, lo, hi)), yy in zip(data, ypos):
        c = PALETTE[groups.index(r["group"]) % len(PALETTE)]
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot([e], [yy], "o", color=c, ms=4, mec="white", mew=0.5, zorder=3)
    # light separators between groups
    for i in range(1, n):
        if data[i][0]["group"] != data[i - 1][0]["group"]:
            ax.axhline((ypos[i] + ypos[i - 1]) / 2, color="#bdbdbd", lw=0.5, zorder=0)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r["label"] for r, _ in data], fontsize=6.5)
    ax.set_ylim(ypos[-1] + 0.7, ypos[0] - 0.7)
    lim = max(abs(v) for _, vals in data for v in vals)
    lim = lim + 0.012
    ax.set_xlim(-lim, lim)
    ax.set_xticks([t * MARGIN for t in range(-int(lim / MARGIN), int(lim / MARGIN) + 1)])
    ax.set_xlabel("AUC difference, metric privacy − global DP\n(negative: leaks less)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.text(0.0, 1.0, "±0.03", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color=GREY)
    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print("wrote", OUT.relative_to(ROOT), "; all", n, "rows match the table")


if __name__ == "__main__":
    main()
