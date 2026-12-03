"""Roadmap v4 Q2 figures (R1 part 2), from committed tables only.

    PYTHONPATH="$PWD" uv run --no-sync --with matplotlib python -m results.cia_v4.paper.figures

(matplotlib is not a project dependency; `--with` adds it for this run only.)

Figure 1 (A-3): attack AUC against mean final accuracy for metric privacy and global DP on EuroSAT, with the
standard 11-checkpoint attacker and the every-round 51-checkpoint attacker (Q1), pair-jackknife 97.5% intervals.
Figure 2 (D-4): subsampling (composite on EuroSAT and CIFAR-10, plain subsampling on the frozen head) minus metric
privacy at matched accuracy, by threat model, pair-jackknife 97.5% intervals.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "figures"

# Reference palette (dataviz skill, references/palette.md), light mode: slots 1-2 pass every check all-pairs.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TARGETS = (0.740, 0.660)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.labelcolor": INK2, "savefig.dpi": 200, "figure.facecolor": "white",
})


def _style_marks(ax, x, y, low, high, color, label):
    order = sorted(range(len(x)), key=lambda i: x[i])
    xs, ys = [x[i] for i in order], [y[i] for i in order]
    ax.plot(xs, ys, color=color, linewidth=2, zorder=2, label=label)
    ax.errorbar(xs, ys, yerr=[[ys[k] - low[i] for k, i in enumerate(order)], [high[i] - ys[k] for k, i in enumerate(order)]],
                fmt="o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.2,
                capsize=0, zorder=3)


def figure_a3():
    q1 = json.loads((REPO / "results/cia_v4/every_round/analysis.json").read_text())
    levels, configs = q1["levels"], q1["configs"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for ax, (key, title) in zip(axes, (("11", "Standard attacker (11 checkpoints)"),
                                       ("51", "Every round (51 checkpoints)"))):
        for name, color, label in ((configs["metric_privacy"], BLUE, "Metric privacy"),
                                   (configs["global_dp"], ORANGE, "Global DP")):
            pts = [levels[c] for c in name]
            _style_marks(ax, [p["accuracy"] for p in pts], [p[f"auc_{key}_all"]["estimate"] for p in pts],
                         [p[f"auc_{key}_all"]["low"] for p in pts], [p[f"auc_{key}_all"]["high"] for p in pts],
                         color, label)
        for t in TARGETS:
            ax.axvline(t, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
            d = q1["matched"][f"{key}_vs_{key}_all"][f"{t:.3f}"]["gate"]
            ax.text(t - 0.003 if t < 0.7 else t + 0.003, 0.553, f"{d['estimate']:+.3f}\n[{d['low']:+.3f}, {d['high']:+.3f}]",
                    ha="right" if t < 0.7 else "left", va="bottom", fontsize=6.5, color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Mean final accuracy")
        ax.set_xlim(0.52, 0.82)
    axes[0].set_ylabel("Client-inference AUC")
    axes[0].set_ylim(0.55, 0.80)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.005, "EuroSAT, R = 32, design seed 2. Bars: pair jackknife 97.5%. Dashed: targets 0.740 and 0.660; "
             "labels: metric privacy minus global DP at the target.", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def figure_d4():
    rows = list(csv.DictReader((HERE / "tables/matched_v4.csv").open()))

    def pick(setting, comparison, attacker, target):
        r = [x for x in rows if x["setting"] == setting and x["comparison"] == comparison
             and x["attacker"] == attacker and abs(float(x["target"]) - target) < 1e-3]
        assert len(r) == 1, (setting, comparison, attacker, target)
        return r[0]

    items = [
        ("EuroSAT, composite, 0.740", "standard 11", "EuroSAT", "composite (C1) - metric privacy", "standard 11", 0.74),
        ("EuroSAT, composite, 0.740", "best blind, every round", "EuroSAT", "composite (P3) - metric privacy",
         "Z1 best blind (mixture LR, true shift) + 11", 0.74),
        ("EuroSAT, composite, 0.740", "schedule known, every round", "EuroSAT", "composite (P3) - metric privacy",
         "every-round schedule-aware", 0.74),
        ("CIFAR-10, composite, 0.547", "standard 11", "CIFAR-10", "composite - metric privacy", "standard 11", 0.547),
        ("CIFAR-10, composite, 0.547", "sampling-aware, 5-round", "CIFAR-10", "composite - metric privacy",
         "sampling-aware 5-round", 0.547),
        ("Frozen head, subsampling, 0.843", "standard", "frozen head n=48", "subsampling - metric privacy",
         "standard", 0.843),
        ("Frozen head, subsampling, 0.843", "schedule-aware", "frozen head n=48", "subsampling - metric privacy",
         "schedule-aware", 0.843),
        ("Frozen head, subsampling, 0.714", "standard", "frozen head n=48", "subsampling - metric privacy",
         "standard", 0.714),
        ("Frozen head, subsampling, 0.714", "schedule-aware", "frozen head n=48", "subsampling - metric privacy",
         "schedule-aware", 0.714),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    lab = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    y, ticks, labels, current = 0, [], [], None
    for group, label, *key in items:
        if group != current:
            ax.text(-0.01, y, group, transform=lab, fontsize=8, color=INK, ha="right", va="center", weight="bold")
            current, y = group, y - 1
        r = pick(*key)
        threat = r["threat"]
        color = BLUE if threat == "T-A" else ORANGE
        est, low, high = float(r["auc_diff"]), float(r["auc_low"]), float(r["auc_high"])
        ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot([est], [y], "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.text(1.01, y, f"{est:+.3f} [{low:+.3f}, {high:+.3f}]", transform=lab, va="center", ha="left", fontsize=7,
                color=INK2)
        ticks.append(y)
        labels.append(f"{label} ({threat})")
        y -= 1
    ax.axvline(0, color=INK2, linewidth=1)
    ax.axvline(-0.05, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(-0.05, 0.55, "-0.05 bar", fontsize=7, color=INK2, ha="center", va="bottom")
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.20, 0.20)
    ax.set_ylim(y + 0.5, 1.0)
    ax.set_xlabel("AUC difference: subsampling minus metric privacy at matched accuracy (negative: subsampling leaks less)")
    ax.plot([], [], "o", color=BLUE, label="T-A: schedule secret")
    ax.plot([], [], "o", color=ORANGE, label="T-B: schedule known")
    ax.legend(loc="upper right", fontsize=8)
    fig.text(0.01, 0.005, "Pair jackknife 97.5%. Settings and sources as in reports/cia_v4_paper_tables.md (D-4 rows); "
             "frozen head: 48 clients (P5).", fontsize=6.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    for name, make in (("a3_every_round", figure_a3), ("d4_threat_models", figure_d4)):
        fig = make()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
        plt.close(fig)
        print(OUT / f"{name}.png")


if __name__ == "__main__":
    main()
