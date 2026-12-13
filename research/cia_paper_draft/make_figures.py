"""W2: paper figures 3-5 and their derived tables, from committed analysis files only (no new numbers).

    PYTHONPATH="$PWD" uv run --no-sync --with matplotlib python research/cia_paper_draft/make_figures.py

Fig 3 (A-7): calibrated attacker against the paper's statistic in the 3-client setting.
Fig 4 (X1, T-C): one inflating participant on EuroSAT: AUC and noise, attacked against unattacked.
Fig 5 (LSMA, head): attack AUC against accuracy for global DP, metric privacy, PN, LSMA (strongest standard attacker).
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT, TAB = Path(__file__).parent / "figures", Path(__file__).parent / "tables"
INK, GRID = "#222222", "#dddddd"
C = {"a": "#0072B2", "b": "#D55E00", "c": "#009E73", "d": "#CC79A7", "g": "#777777"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "savefig.dpi": 200})


def table(name, header, rows):
    with open(TAB / name, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def fig3():
    a = json.load(open(ROOT / "results/cia_v3/paper_setting/analysis.json"))["configs"]
    names = [("vanilla", "vanilla"), ("gdp-z0.01", "global DP\nz = 0.01"), ("mp-z0.01", "metric privacy\nz = 0.01"),
             ("gdp-z0.024", "global DP\nz = 0.024"), ("mp-z0.024", "metric privacy\nz = 0.024")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rows = []
    for i, (k, label) in enumerate(names):
        cal, med = a[k]["calibrated"], a[k]["paper_statistic"]
        ax.errorbar(i - 0.12, cal["estimate"], yerr=[[cal["estimate"] - cal["low"]], [cal["high"] - cal["estimate"]]],
                    fmt="o", color=C["a"], capsize=3, ms=6, label="calibrated attacker (95% interval)" if i == 0 else None)
        ax.errorbar(i + 0.12, med["median"], yerr=[[med["median"] - med["p05"]], [med["p95"] - med["median"]]],
                    fmt="s", color=C["b"], capsize=3, ms=6, label="paper's statistic (median, 5th-95th pct over pairs)" if i == 0 else None)
        rows.append([k, round(cal["estimate"], 3), round(cal["low"], 3), round(cal["high"], 3),
                     round(med["median"], 3), round(med["p05"], 3), round(med["p95"], 3)])
    ax.axhline(0.5, color=C["g"], lw=0.8, ls="--")
    ax.text(4.45, 0.51, "chance", color=INK, ha="right", fontsize=8)
    ax.set_xticks(range(5), [l for _, l in names])
    ax.set_ylabel("attack AUC"); ax.set_ylim(0.1, 1.08); ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("The paper's statistic can fall to 0.5 while a calibrated attacker identifies the client", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "a7_three_client.png"); fig.savefig(OUT / "a7_three_client.pdf"); plt.close(fig)
    table("fig3_a7.csv", ["config", "calibrated", "low95", "high95", "paper_median", "paper_p05", "paper_p95"], rows)


def fig4():
    e = json.load(open(ROOT / "results/cia_v5/dispersion_inflation/eurosat_analysis.json"))
    cf, van = e["configs"], e["vanilla_auc"]
    items = [("x1-mp-r2x-inf10", "metric privacy 2x"), ("x1-mp-r4x-inf10", "metric privacy 4x"),
             ("x1-mpclip-r4x-inf10", "repair (a), 4x")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    rows = []
    for i, (k, label) in enumerate(items):
        c = cf[k]; lo, est, hi = c["auc_11"][1], c["auc_11"][0], c["auc_11"][2]
        ax.errorbar(i + 0.1, est, yerr=[[est - lo], [hi - est]], fmt="o", color=C["b"], capsize=3, ms=6,
                    label="attacked" if i == 0 else None)
        ax.plot(i - 0.1, c["unattacked_auc_11"], "o", color=C["a"], ms=6, label="unattacked" if i == 0 else None)
        bx.bar(i, c["noise_ratio"], color=C["b"], width=0.55)
        bx.text(i, c["noise_ratio"] + 0.02, f"{c['noise_ratio']:.2f}", ha="center", fontsize=8)
        rows.append([k, round(est, 3), round(lo, 3), round(hi, 3), round(c["unattacked_auc_11"], 3),
                     round(c["noise_ratio"], 3), round(c["accuracy"], 3), round(c["unattacked_accuracy"], 3)])
    ax.axhline(van, color=C["g"], lw=0.8, ls="--"); ax.text(2.45, van + 0.004, "vanilla", ha="right", fontsize=8)
    ax.set_xticks(range(3), [l for _, l in items], fontsize=7.5); ax.set_ylabel("attack AUC (11 checkpoints)")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); ax.set_ylim(0.64, 0.79)
    ax.set_title("AUC with one inflating participant", fontsize=9, loc="left")
    bx.set_xticks(range(3), ["2x", "4x", "repair (a)"], fontsize=7.5); bx.set_ylim(0, 0.8)
    bx.set_title("noise, share of unattacked", fontsize=9, loc="left")
    fig.suptitle("One participant cuts metric privacy's noise to 15-18% and lifts the AUC to vanilla's level (T-C)",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "x1_eurosat.png"); fig.savefig(OUT / "x1_eurosat.pdf"); plt.close(fig)
    table("fig4_x1.csv", ["config", "auc_attacked", "low", "high", "auc_unattacked", "noise_ratio", "acc_attacked", "acc_unattacked"], rows)


def fig5():
    s = json.load(open(ROOT / "results/cia_v5/lsma/analysis.json"))["levels"]
    arms = [("gdp", "global DP", C["a"], "o"), ("mp", "metric privacy", C["b"], "s"), ("pn", "prior-neutral", C["g"], "^"),
            ("lsma", "LSMA", C["c"], "D")]
    fig, ax = plt.subplots(figsize=(6.0, 3.6)); rows = []
    for arm, label, col, mk in arms:
        pts = sorted((v["accuracy"], v["2d_standard"]["auc"][0]) for k, v in s.items() if k.split("-")[0] == arm and "mu8" not in k and "mu0.25" not in k)
        ax.plot(*zip(*pts), color=col, marker=mk, ms=4.5, lw=1.2, label=label)
        rows += [[arm, round(x, 3), round(y, 3)] for x, y in pts]
    ax.set_xlabel("mean final accuracy"); ax.set_ylabel("attack AUC (standard attacker)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("On a frozen head LSMA leaks less than global DP at 0.843 (not at 0.714)", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "lsma_head.png"); fig.savefig(OUT / "lsma_head.pdf"); plt.close(fig)
    table("fig5_lsma_head.csv", ["arm", "accuracy", "auc_standard"], rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)
    fig3(); fig4(); fig5(); print("figures written")
