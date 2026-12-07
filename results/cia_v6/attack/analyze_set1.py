"""A1 set 1 analysis: dispersion inflation in the paper's 3-client Alzheimer setting (T-C; STATE.md).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.analyze_set1

Reproduces P1's committed calibrated AUCs first (and refuses to continue otherwise). Reports, per attacked
configuration and its unattacked reference (same seeds): calibrated AUC with 95% and 97.5% pair jackknife intervals,
the paper's statistic (median, 5th-95th percentile over pairs), IN accuracy (Table 13's definition), mean noise
standard deviation against the unattacked run, TPR at 5% FPR, and attacked minus vanilla (97.5%).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import (
    calibrated_scores, pair_jackknife, pair_jackknife_difference, roc_auc, tpr_at_fpr,
)
from results.cia_v3.paper_setting import analyze as p1

HERE = Path(__file__).resolve().parent
P1_RUNS = p1.REPO / "results/cia_v3/paper_setting/results"
A1_RUNS = HERE / "paper_setting" / "results"
PAIRS = {"mpinf-z0.01": "mp-z0.01", "mpinf-z0.024": "mp-z0.024",
         "mpclipinf-z0.01": "mp-z0.01", "mpclipinf-z0.024": "mp-z0.024"}
WITHIN = 0.02
PARAMETERS = 6_517_476  # dp-parameter-count of the paper CNN (as C1-0)


def noise_std_by_round(worlds):
    """Realised noise standard deviation per round (expected l2 norm / sqrt(parameters)); as C1-0."""
    out = []
    for folder, manifest in worlds:
        metrics = json.loads((folder / f"{manifest['run_name']}.json").read_text())["train_metrics"]
        out.append([metrics[str(r)].get("dp-expected-noise-l2-norm", 0.0) / np.sqrt(PARAMETERS) for r in p1.ROUNDS])
    return np.array(out)


def summarize(root, config):
    losses, clean, member, worlds = p1.load_config(root, config)
    acc, low = p1.table13_accuracy(worlds)
    scores = calibrated_scores(losses, member)
    out = p1.summarize(losses, clean, member, acc, low)
    out["interval_975"] = list(map(float, (lambda r: (r.estimate, r.low, r.high))(
        pair_jackknife(scores, member, roc_auc, level=0.975))))
    std = noise_std_by_round(worlds)
    out["mean_noise_std"] = float(std.mean())
    return out, scores, member


def main():
    committed = json.loads((p1.HERE / "analysis.json").read_text())
    ref, ref_scores = {}, {}
    for c in ("vanilla", "gdp-z0.01", "mp-z0.01", "gdp-z0.024", "mp-z0.024"):
        ref[c], s, m = summarize(P1_RUNS, c)
        ref_scores[c] = (s, m)
        got, want = ref[c]["calibrated"], committed["configs"][c]["calibrated"]
        if round(got["estimate"], 3) != round(want["estimate"], 3):
            raise SystemExit(f"P1 reproduction failed for {c}: {got['estimate']:.3f} != {want['estimate']:.3f}")
    out = {"reproduced_p1": True, "reference": ref, "attacked": {}}
    for config, base in PAIRS.items():
        if len(list(A1_RUNS.glob(f"paper-{config}-d1-*/complete.json"))) != 40:
            continue
        a, s, m = summarize(A1_RUNS, config)
        vs, vm = ref_scores["vanilla"]
        diff = pair_jackknife_difference(s, m, vs, vm, roc_auc, level=0.975)
        a["unattacked"] = base
        a["noise_ratio_vs_unattacked"] = a["mean_noise_std"] / ref[base]["mean_noise_std"]
        a["attacked_minus_vanilla_975"] = [diff.estimate, diff.low, diff.high]
        a["configured_protection_removed_rule"] = bool(diff.low >= -WITHIN)
        a["ceiling_note"] = "unattacked metric privacy already above vanilla: the rule is vacuous here"
        out["attacked"][config] = a
    (HERE / "analysis_set1.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = main()
    for c, a in o["attacked"].items():
        print(c, "AUC", round(a["calibrated"]["estimate"], 3), "acc_in", round(a["accuracy"]["in"]["mean"], 3),
              "noise ratio", round(a["noise_ratio_vs_unattacked"], 3), "paper median", round(a["paper_statistic"]["median"], 3))
