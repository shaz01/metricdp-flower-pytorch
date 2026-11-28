"""Draw research/cia_roadmap_v4/figures/ from tables/ and diagnostics/analysis.json (run build_tables.py first).

    uv run --with matplotlib --with numpy python research/cia_roadmap_v4/diagnostics/make_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
FIG = V4 / "figures"
ATTACKER_COLOR = {"standard": "#4C72B0", "defense-aware": "#8172B3", "5-round schedule": "#DD8452",
                  "every-round schedule": "#C44E52"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})


def read(name):
    with open(V4 / "tables" / name) as f:
        return list(csv.DictReader(f))


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


def evidence_figure():
    rows = read("matched_accuracy_evidence.csv")
    panels = {p: [r for r in rows if r["panel"] == p] for p in "ABC"}
    titles = {"A": "Metric privacy and its repair leak like global DP at matched accuracy",
              "B": "The composite beats metric privacy only against attackers without the schedule",
              "C": "Subsampling alone versus global DP"}
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 9.2), sharex=True,
                             gridspec_kw={"height_ratios": [len(panels[p]) for p in "ABC"], "hspace": 0.35})
    for ax, p in zip(axes, "ABC"):
        ax.axvspan(-0.03, 0.03, color="0.92", zorder=0)
        ax.axvline(0, color="0.4", lw=0.8)
        ax.axvline(-0.05, color="0.4", lw=0.8, ls="--")
        n = len(panels[p])
        for i, r in enumerate(panels[p]):
            y = n - 1 - i
            col = "#333333" if p == "A" else ATTACKER_COLOR[r["attacker"]]
            e, lo, hi = float(r["estimate"]), float(r["low"]), float(r["high"])
            ax.plot([lo, hi], [y, y], color=col, lw=1.6)
            ax.plot(e, y, "o", color=col, ms=5, mfc="white" if "two-way" in r["row"] else col)
        ax.set_yticks(range(n))
        ax.set_yticklabels([r["row"] for r in panels[p]][::-1])
        ax.set_title(titles[p], loc="left")
        ax.margins(y=0.06)
    axes[-1].set_xlabel("AUC difference at matched accuracy (negative = less leakage)")
    axes[1].legend(handles=[Line2D([], [], color=c, marker="o", lw=1.6, label=k) for k, c in ATTACKER_COLOR.items()],
                   loc="lower right", frameon=False, title="attacker")
    axes[0].legend(handles=[Line2D([], [], color="0.4", ls="--", lw=0.8, label='"beats" threshold (-0.05)'),
                            Patch(color="0.92", label="equivalence band (+-0.03)")], loc="center left", frameon=False)
    fig.savefig(FIG / "matched_accuracy_evidence.png", bbox_inches="tight")
    plt.close(fig)


def ladder_figure(a):
    order = [("standard_11", "Standard (11 checkpoints)"), ("all_51", "All 51 rounds"),
             ("blind_top_k+11", "Blind: top-k drops"), ("blind_variance+11", "Blind: drop variance"),
             ("blind_mixture_true_delta+11", "Blind: mixture LR at true effect"),
             ("sampling_aware_11", "Known schedule, 5-round windows"),
             ("every_round_known", "Known schedule, every round")]
    mp = {k: (v["auc_11"]["estimate"], v["auc_11"]["low"], v["auc_11"]["high"])
          for k, v in a["z2"]["metric_privacy_51_minus_11"].items()}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.32})
    a1.axvspan(min(v[1] for v in mp.values()), max(v[2] for v in mp.values()), color="0.9", zorder=0)
    for v in mp.values():
        a1.axvline(v[0], color="0.45", lw=0.8, ls="--")
    for y, (key, label) in enumerate(order[::-1]):
        col = "#C44E52" if key == "every_round_known" else "#DD8452" if key == "sampling_aware_11" else "#4C72B0"
        for k, (level, s) in enumerate(a["z1"][key]["levels"].items()):
            yy = y + (0.13 if k == 0 else -0.13)
            a1.plot([s["low"], s["high"]], [yy, yy], color=col, lw=1.4)
            a1.plot(s["estimate"], yy, "o" if k == 0 else "s", color=col, ms=4)
    a1.set_yticks(range(len(order)))
    a1.set_yticklabels([lab for _, lab in order][::-1])
    a1.set_xlabel("Attack AUC on the composite")
    a1.set_title("Only an attacker given the schedule recovers the leak", loc="left")
    a1.text(max(v[0] for v in mp.values()) + 0.005, len(order) - 0.55, "metric privacy\n(0.706, 0.679)", fontsize=7,
            color="0.3", va="top")
    a1.plot([], [], "o", color="0.3", ms=4, label="r 0.000773 (acc 0.776)")
    a1.plot([], [], "s", color="0.3", ms=4, label="r 0.003092 (acc 0.724)")
    a1.set_xlim(0.505, 0.885)
    a1.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.55), handletextpad=0.3)
    h = a["z1_signal"][0]["histogram"]
    edges = np.array(h["edges"])
    for key, label, col, mean_key in (("out", "OUT world", "0.55", "mean_out"),
                                      ("in_unsampled", "IN, round not sampled", "#4C72B0", "mean_in_unsampled"),
                                      ("sampled", "IN, round sampled", "#C44E52", "mean_sampled")):
        a2.stairs(h[key], edges, color=col, lw=1.3,
                  label=f"{label} (mean {a['z1_signal'][0][mean_key]:+.2f})")
    a2.set_xlabel("Per-round shadow-loss drop (SD units)")
    a2.set_ylabel("Density")
    a2.set_title("Per-round shift is about 0.3 SD", loc="left")
    a2.legend(frameon=False, loc="upper left")
    a2.set_ylim(0, a2.get_ylim()[1] * 1.35)
    letter(a1, "a")
    letter(a2, "b")
    fig.savefig(FIG / "schedule_knowledge_ladder.png", bbox_inches="tight")
    plt.close(fig)


def every_round_figure(a):
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.75})
    for i, (cfg, v) in enumerate(a["z2"]["metric_privacy_51_minus_11"].items()):
        y11, y51 = v["auc_11"]["estimate"], v["auc_51"]["estimate"]
        b1.plot([0, 1], [y11, y51], "-o", color="#333333", ms=4)
        b1.text(-0.08, y11, f"acc {v['accuracy']:.2f}", fontsize=7, ha="right", va="center", color="0.3")
        d = v["difference"]
        b1.text(0.3 if i == 0 else 0.78, y11 + (0.0165 if i == 0 else 0.013),
                f"+{d['estimate']:.3f}\n[{d['low']:.3f}, {d['high']:.3f}]", fontsize=7, ha="center", va="center")
    b1.set_xticks([0, 1])
    b1.set_xticklabels(["11 checkpoints", "all 51 rounds"])
    b1.set_xlim(-0.45, 1.15)
    b1.set_ylabel("Attack AUC, metric privacy")
    b1.set_title("Seeing every round adds leakage", loc="left")
    rows = [("mp11", "Metric privacy, 11 ckpt", "#333333"), ("mp51", "Metric privacy, 51 rounds", "#333333"),
            ("standard_11", "Composite, standard", "#4C72B0"),
            ("blind_mixture_true_delta+11", "Composite, blind (best)", "#4C72B0"),
            ("sampling_aware_11", "Composite, known 5-round", "#DD8452"),
            ("every_round_known", "Composite, known every round", "#C44E52")]
    mp = a["z2"]["metric_privacy_51_minus_11"]
    for y, (key, label, col) in enumerate(rows):
        if key == "mp11":
            v = [m["auc_11"]["tpr_at_1pct_fpr"] for m in mp.values()]
        elif key == "mp51":
            v = [m["auc_51"]["tpr_at_1pct_fpr"] for m in mp.values()]
        else:
            v = [s["tpr_at_1pct_fpr"] for s in a["z1"][key]["levels"].values()]
        yy = len(rows) - 1 - y
        b2.plot([min(v), max(v)], [yy, yy], color=col, lw=1)
        b2.plot(v, [yy] * len(v), "o", color=col, ms=4, mfc="white" if key == "mp11" else col)
    b2.axvline(0.01, color="0.5", ls=":", lw=0.8)
    b2.text(0.012, -0.45, "chance", fontsize=7, color="0.4")
    b2.set_yticks(range(len(rows)))
    b2.set_yticklabels([lab for _, lab, _ in rows][::-1])
    b2.set_xlabel("TPR at 1% FPR (both noise levels)")
    b2.set_title("Low-FPR view agrees with AUC", loc="left")
    b2.margins(x=0.06, y=0.1)
    letter(b1, "a")
    letter(b2, "b")
    fig.savefig(FIG / "every_round_full_participation.png", bbox_inches="tight")
    plt.close(fig)


def direction_figure():
    rows = read("direction_scores_v4.csv")
    crit = [("goal_fit", "goal fit", "#4C72B0"), ("novelty", "novelty", "#8172B3"),
            ("feasibility", "feasibility", "#55A868"), ("low_risk", "low risk", "#DD8452")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True,
                                  gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.08})
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for key, label, col in crit:
        vals = np.array([float(r[key]) for r in rows])
        ax.barh(y, vals, left=left, color=col, height=0.62, label=label, edgecolor="white", lw=0.6)
        left += vals
    for yy, s in zip(y, left):
        ax.text(s + 0.15, yy, f"{s:.0f}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['id']}  {r['name'].replace(chr(10), ' ')}" for r in rows])
    ax.set_xlabel("Score (sum of four 1-3 criteria)")
    ax.set_xlim(0, 13.5)
    ax.legend(ncol=4, frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.set_title("Ranked v4 directions: the audit leg first, two defense screens next", loc="left", pad=20)
    for yy, r in zip(y, rows):
        lo, hi = float(r["gpu_h_low"]), float(r["gpu_h_high"])
        ax2.plot([lo, hi], [yy, yy], color="#333333", lw=2)
        ax2.plot([lo, hi], [yy, yy], "|", color="#333333", ms=7)
        if r["cpu_only"] == "True":
            ax2.text(hi + 1.5, yy, "CPU screen first; GPU only if it passes", fontsize=6.5, va="center", color="0.35")
    ax2.set_xlabel("GPU-h, low to high estimate")
    ax2.set_xlim(-2, 75)
    fig.savefig(FIG / "direction_scores_v4.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    a = json.loads((HERE / "analysis.json").read_text())
    evidence_figure()
    ladder_figure(a)
    every_round_figure(a)
    direction_figure()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
