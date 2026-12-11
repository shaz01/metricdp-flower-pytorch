"""Item 16 analysis: A-7 with a secret count at matched accuracy (STATE.md has the design and the reading).

Primary target: global DP at z = 0.024 (IN accuracy 0.672) against metric privacy at the pilot-matched z_mp, 60 pairs.
Secondary target: global DP and metric privacy at z = 0.01 (item 15's runs, 20 pairs). The reading is applied to metric privacy
minus global DP in calibrated AUC with the pair jackknife at 97.5%.

    uv run --no-sync python -m results.cia_v6.a7_matched.analyze_matched --z-mp 0.045 \
        --out results/cia_v6/a7_matched/analysis.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import calibrated_scores, pair_jackknife, pair_jackknife_difference, roc_auc, tpr_at_fpr
from results.cia_v3.paper_setting import analyze as p1
from results.cia_v6.a7_fixed_denominator import analyze_fd as fd

HERE = Path(__file__).resolve().parent
NEW = HERE / "results"
FD_ROOT = fd.HERE / "results"
LEVEL = 0.975
PRIMARY_GDP_Z = "0.024"
LEAKS, WITHIN = 0.05, 0.05


def _worlds(root, config, world):
    return fd._runs(root, config, world)


def load_combined(sources):
    """``sources``: list of (root, config_in, config_out, pairs) pieces; returns the arrays of p1.load_config for all pairs."""
    ordered = []
    for root_in, cfg_in, root_out, cfg_out in sources:
        ins, outs = _worlds(root_in, cfg_in, "in"), _worlds(root_out, cfg_out, "out")
        for pair in sorted(set(ins) & set(outs)):
            ordered.append((pair, ins[pair], outs[pair]))
    ordered.sort(key=lambda t: t[0])
    pairs = [t[0] for t in ordered]
    if pairs != list(range(len(pairs))):
        raise ValueError(f"pairs are not 0..n-1: {pairs}")
    noisy, clean, membership, worlds, noise = [], [], [], [], []
    for _, inside, outside in ordered:
        for world, (folder, manifest) in (("in", inside), ("out", outside)):
            rows = {r["round"]: r for r in json.loads((folder / "measurements.json").read_text())}
            noisy.append([rows[r]["noisy_shadow_loss"] for r in p1.ROUNDS])
            clean.append([rows[r]["shadow_loss"] for r in p1.ROUNDS])
            membership.append(world == "in")
            worlds.append((folder, manifest))
            metrics = json.loads((folder / f"{manifest['run_name']}.json").read_text())["train_metrics"]
            noise.append(float(np.mean([metrics[str(r)][fd.NOISE_KEY[manifest["privacy"]]] for r in p1.ROUNDS])))
    return np.array(noisy)[None], np.array(clean)[None], np.array(membership)[None], worlds, np.array(noise)[None]


def summarize(arrays, level=LEVEL):
    losses, clean, membership, worlds, noise = arrays
    accuracy, lowest = p1.table13_accuracy(worlds)
    out = p1.summarize(losses, clean, membership, accuracy, lowest)
    scores = calibrated_scores(losses, membership)
    out["calibrated_97.5"] = p1._interval(pair_jackknife(scores, membership, roc_auc, level=level))
    out["noise_level_attacker"] = fd.noise_level_attacker(noise, membership)
    return out, scores, membership


def difference(mp, gdp):
    (_, s_mp, m_mp), (_, s_g, m_g) = mp, gdp
    return p1._interval(pair_jackknife_difference(s_mp, m_mp, s_g, m_g, roc_auc, level=LEVEL))


def verdict(diff):
    if diff["low"] > 0 and diff["estimate"] >= LEAKS:
        return "metric privacy leaks more"
    if diff["low"] >= -WITHIN and diff["high"] <= WITHIN:
        return "equivalent"
    return "inconclusive"


def primary_sources(z_mp):
    gdp = [(fd.P1_ROOT, "gdp-z0.024", FD_ROOT, "fd-gdp-z0.024"),
           (NEW, f"m-gdp-z{PRIMARY_GDP_Z}", NEW, f"m-gdp-z{PRIMARY_GDP_Z}")]
    mp = [(NEW, f"m-mp-z{z_mp}", NEW, f"m-mp-z{z_mp}")]
    return gdp, mp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--z-mp", required=True, help="metric privacy's matched level, as in the run names")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reproduced = p1.reproduce_m2()
    if round(reproduced, 3) != p1.M2_VANILLA_AUC:
        raise SystemExit(f"reproduction failed: {reproduced:.4f} != {p1.M2_VANILLA_AUC}")
    # item 15's four AUCs from its committed runs (95% level, as reported there)
    item15 = {}
    for config, (p1_config, _, _) in fd.CONFIGS.items():
        losses, clean, membership, worlds, noise = fd.load_fd(config, p1_config, FD_ROOT)
        item15[config] = p1._interval(pair_jackknife(calibrated_scores(losses, membership), membership, roc_auc, level=p1.LEVEL))
    gdp_src, mp_src = primary_sources(args.z_mp)
    gdp = summarize(load_combined(gdp_src))
    mp = summarize(load_combined(mp_src))
    primary = {"global_dp": gdp[0], "metric_privacy": mp[0], "difference_mp_minus_gdp": difference(mp, gdp)}
    primary["reading"] = verdict(primary["difference_mp_minus_gdp"])
    primary["accuracy_gap_in"] = mp[0]["accuracy"]["in"]["mean"] - gdp[0]["accuracy"]["in"]["mean"]
    # secondary: item 15's z = 0.01 runs, 20 pairs
    sec = {}
    for mech, config, p1_config in (("global_dp", "fd-gdp-z0.01", "gdp-z0.01"), ("metric_privacy", "fd-mp-z0.01", "mp-z0.01")):
        arrays = fd.load_fd(config, p1_config, FD_ROOT)
        sec[mech] = summarize(arrays)
    secondary = {"global_dp": sec["global_dp"][0], "metric_privacy": sec["metric_privacy"][0],
                 "difference_mp_minus_gdp": difference(sec["metric_privacy"], sec["global_dp"])}
    secondary["reading"] = verdict(secondary["difference_mp_minus_gdp"])
    secondary["accuracy_gap_in"] = sec["metric_privacy"][0]["accuracy"]["in"]["mean"] - sec["global_dp"][0]["accuracy"]["in"]["mean"]
    out = {"reproduction_m2_vanilla_auc": reproduced, "level": LEVEL, "z_mp": args.z_mp, "item15_reproduced_95": item15,
           "primary": primary, "secondary": secondary}
    text = json.dumps(out, indent=1, default=float)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
