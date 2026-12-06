"""C1-0: what can be measured at 3 clients, from the committed P1 runs only (no training).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.cross_silo.c1_0

1. Reproduces A-7 (P1's calibrated AUCs and the paper's statistic) from the committed runs to three decimals.
2. Observation-limited attackers: the calibrated attacker on the first ``k`` rounds only (``k`` = 1..20).
3. Resolution: the pair-jackknife half-width at 20 pairs and the pairs needed for +-0.03 (scaling as 1/sqrt(pairs)).
4. The noise-level channel under the paper's law: noise standard deviation per round in the IN (3 clients) and OUT
   (2 clients) worlds for both mechanisms, and the AUC of a noise-level-only attacker.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import calibrated_scores, pair_jackknife, roc_auc
from results.cia_v3.paper_setting import analyze as p1

HERE = Path(__file__).resolve().parent
RUNS = p1.REPO / "results/cia_v3/paper_setting/results"
CONFIGS = ("vanilla", "gdp-z0.01", "mp-z0.01", "gdp-z0.024", "mp-z0.024")
PARAMETERS = 6_517_476  # dp-parameter-count of the paper CNN (logged in every run)


def noise_std_by_round(worlds):
    """Per world, the realised noise standard deviation per round (expected l2 norm / sqrt(parameters))."""
    out = []
    for folder, manifest in worlds:
        metrics = json.loads((folder / f"{manifest['run_name']}.json").read_text())["train_metrics"]
        out.append([metrics[str(r)]["dp-expected-noise-l2-norm"] / np.sqrt(PARAMETERS) for r in p1.ROUNDS])
    return np.array(out)


def main() -> dict:
    committed = json.loads((p1.HERE / "analysis.json").read_text())
    out = {"reproduction": {}, "by_rounds": {}, "resolution": {}, "noise_channel": {}}
    for config in CONFIGS:
        losses, clean, member, worlds = p1.load_config(RUNS, config)
        scores = calibrated_scores(losses, member)
        iv = pair_jackknife(scores, member, roc_auc, level=p1.LEVEL)
        ref = committed["configs"][config]["calibrated"]
        out["reproduction"][config] = {"got": [round(iv.estimate, 3), round(iv.low, 3), round(iv.high, 3)],
                                       "committed": [round(ref[k], 3) for k in ("estimate", "low", "high")]}
        paper = p1.paper_statistic(losses, member)
        out["reproduction"][config]["paper_statistic_median"] = [round(float(np.median(paper)), 3),
                                                                  round(committed["configs"][config]["paper_statistic"]["median"], 3)]
        # observation-limited attackers
        by_k = {}
        for k in (1, 2, 3, 5, 10, 20):
            sk = calibrated_scores(losses[..., :k], member)
            ik = pair_jackknife(sk, member, roc_auc, level=p1.LEVEL)
            by_k[k] = [ik.estimate, ik.low, ik.high]
        out["by_rounds"][config] = by_k
        half = (iv.high - iv.low) / 2
        out["resolution"][config] = {"auc": iv.estimate, "half_width_95_at_20_pairs": half,
                                     "pairs_for_0.03": float(20 * (half / 0.03) ** 2)}
        if config != "vanilla":
            std = noise_std_by_round(worlds)
            inside = member[0]
            level = np.log(std).mean(axis=1)
            # fixed-denominator law (participant count secret): the std times n_t is what a secret-count mechanism
            # would release; for global DP it is constant, for metric privacy it is 1 / d_t
            n_t = np.where(inside, 3.0, 2.0)[:, None]
            dist = np.log(std * n_t).mean(axis=1)
            iv_d = pair_jackknife(-dist[None], inside[None], roc_auc, level=p1.LEVEL) if config.startswith("mp") else None
            out["noise_channel"][config] = {
                "distance_factor_only_auc": None if iv_d is None else [iv_d.estimate, iv_d.low, iv_d.high],
                "mean_std_in": float(std[inside].mean()), "mean_std_out": float(std[~inside].mean()),
                "ratio_out_over_in": float(std[~inside].mean() / std[inside].mean()),
                "noise_only_auc": float(roc_auc(-level, inside)),  # IN worlds have less noise (3 clients)
                "within_world_cv_of_level": float(np.std(level[inside]) / abs(np.mean(level[inside])))}
    out["reproduction_ok"] = all(v["got"] == v["committed"] for v in out["reproduction"].values())
    (HERE / "c1_0_analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    with open(HERE / "tables" / "c1_0_by_rounds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "rounds_observed", "auc", "low95", "high95"])
        for config, by_k in out["by_rounds"].items():
            for k, (a, lo, hi) in by_k.items():
                w.writerow([config, k, round(a, 3), round(lo, 3), round(hi, 3)])
    return out


if __name__ == "__main__":
    o = main()
    print("reproduction ok:", o["reproduction_ok"])
    print(json.dumps({k: o[k] for k in ("reproduction", "resolution", "noise_channel")}, indent=1, default=float))
    for c, v in o["by_rounds"].items():
        print(c, {k: round(x[0], 3) for k, x in v.items()})
