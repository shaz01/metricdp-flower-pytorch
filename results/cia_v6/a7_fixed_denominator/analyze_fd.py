"""Item 15 analysis: P1's 3-client setting with a fixed noise denominator (STATE.md has the design and the reading).

IN and OUT worlds are both the laptop's runs (STATE.md Amendment 1). The first reading, which took P1's IN worlds from the
compute server, is kept as ``mixed_machine`` for comparison only. Reuses P1's statistics (``results.cia_v3.paper_setting.analyze``). Refuses to run unless P1's reproduction check passes.

    uv run --no-sync python -m results.cia_v6.a7_fixed_denominator.analyze_fd \
        --out results/cia_v6/a7_fixed_denominator/analysis.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import pair_jackknife, roc_auc
from results.cia_v3.paper_setting import analyze as p1

HERE = Path(__file__).resolve().parent
P1_ROOT = p1.HERE / "results"
CONFIGS = {  # new config -> (P1 config supplying the IN worlds, mechanism, z)
    "fd-gdp-z0.01": ("gdp-z0.01", "global-dp", 0.01), "fd-mp-z0.01": ("mp-z0.01", "metric-privacy", 0.01),
    "fd-gdp-z0.024": ("gdp-z0.024", "global-dp", 0.024), "fd-mp-z0.024": ("mp-z0.024", "metric-privacy", 0.024),
}
NOISE_KEY = {"global-dp": "global-dp-noise-stdv", "metric-privacy": "metric-dp-noise-stdv"}
STANDS, CHANNEL = 0.65, 0.5


def _runs(root, config, world):
    found = {}
    for path in sorted(Path(root).glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        if manifest["config"] == config and manifest["world"] == world:
            if not (path.parent / "complete.json").exists():
                raise ValueError(f"{config!r}: incomplete run {manifest['run_name']}")
            found[manifest["pair"]] = (path.parent, manifest)
    return found


def load_fd(config, p1_config, root, p1_in=False):
    """IN and OUT worlds, ordered pair 0 IN, pair 0 OUT, ...; also each world's mean noise std. ``p1_in`` (comparison
    only) takes the IN worlds from P1's compute-server runs."""
    ins, outs = _runs(P1_ROOT, p1_config, "in") if p1_in else _runs(root, config, "in"), _runs(root, config, "out")
    pairs = sorted(outs)
    if pairs != sorted(ins):
        raise ValueError(f"{config!r}: OUT pairs {pairs} differ from P1's IN pairs {sorted(ins)}")
    noisy, clean, membership, worlds, noise = [], [], [], [], []
    for pair in pairs:
        for world, (folder, manifest) in (("in", ins[pair]), ("out", outs[pair])):
            rows = {r["round"]: r for r in json.loads((folder / "measurements.json").read_text())}
            noisy.append([rows[r]["noisy_shadow_loss"] for r in p1.ROUNDS])
            clean.append([rows[r]["shadow_loss"] for r in p1.ROUNDS])
            membership.append(world == "in")
            worlds.append((folder, manifest))
            metrics = json.loads((folder / f"{manifest['run_name']}.json").read_text())["train_metrics"]
            noise.append(float(np.mean([metrics[str(r)][NOISE_KEY[manifest["privacy"]]] for r in p1.ROUNDS])))
    return (np.array(noisy)[None], np.array(clean)[None], np.array(membership)[None], worlds, np.array(noise)[None])


def noise_level_attacker(noise, membership):
    """AUC of 'lower noise std means IN' (a count-reading attacker), with the pair jackknife."""
    return p1._interval(pair_jackknife(-noise, membership, roc_auc, level=p1.LEVEL))


def reading(summaries, level):
    """The pre-registered reading (STATE.md) on the two mechanisms at one noise level."""
    low = {m: summaries[f"fd-{m}-z{level}"]["calibrated"] for m in ("gdp", "mp")}
    if all(v["low"] > STANDS for v in low.values()):
        return "A-7 stands without the count channel"
    if all(v["low"] <= CHANNEL <= v["high"] for v in low.values()):
        return "A-7 is the count channel"
    return "no verdict (numbers reported per mechanism)"


def machine_check(root):
    """Pair 0's IN world at z = 0.01: twice on the laptop (``fdcheck-*`` and ``fd-*``), and laptop against P1's server run."""
    out = {}
    for mech in ("gdp", "mp"):
        runs = {"laptop_a": _runs(root, f"fdcheck-{mech}-z0.01", "in").get(0), "laptop_b": _runs(root, f"fd-{mech}-z0.01", "in").get(0),
                "server": _runs(P1_ROOT, f"{mech}-z0.01", "in").get(0)}
        rows = {k: json.loads((v[0] / "measurements.json").read_text()) for k, v in runs.items()}
        out[mech] = {f"{a} vs {b}": {str(r): {k: rows[a][r][k] - rows[b][r][k] for k in ("test_loss", "shadow_loss", "noisy_shadow_loss")}
                                      for r in (1, 5, 20)} for a, b in (("laptop_a", "laptop_b"), ("laptop_a", "server"))}
    return out


def in_world_shift(root):
    """Laptop minus server over the 20 IN worlds of one configuration (same seeds): mean paired difference and its standard error."""
    out = {}
    for config, (p1_config, _, _) in CONFIGS.items():
        new, old = _runs(root, config, "in"), _runs(P1_ROOT, p1_config, "in")
        pairs, out[config] = sorted(new), {}
        for r in (1, 20):
            for key in ("test_loss", "shadow_loss", "noisy_shadow_loss"):
                d = np.array([json.loads((new[p][0] / "measurements.json").read_text())[r][key]
                              - json.loads((old[p][0] / "measurements.json").read_text())[r][key] for p in pairs])
                out[config][f"round{r}_{key}"] = {"mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d)))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reproduced = p1.reproduce_m2()
    if round(reproduced, 3) != p1.M2_VANILLA_AUC:
        raise SystemExit(f"reproduction failed: {reproduced:.4f} != {p1.M2_VANILLA_AUC}")
    summaries, noise_attackers = {}, {}
    for config, (p1_config, _, _) in CONFIGS.items():
        losses, clean, membership, worlds, noise = load_fd(config, p1_config, args.root)
        accuracy, lowest = p1.table13_accuracy(worlds)
        summaries[config] = p1.summarize(losses, clean, membership, accuracy, lowest)
        noise_attackers[config] = noise_level_attacker(noise, membership)
        summaries[config]["noise_level_attacker"] = noise_attackers[config]
        mixed = load_fd(config, p1_config, args.root, p1_in=True)
        summaries[config]["mixed_machine"] = p1.summarize(mixed[0], mixed[1], mixed[2])["calibrated"]
        summaries[config]["mean_noise_std"] = {"in": float(noise[0][membership[0]].mean()),
                                              "out": float(noise[0][~membership[0]].mean())}
    # P1's own numbers beside the new ones (committed analysis.json)
    p1_summaries = json.loads((p1.HERE / "analysis.json").read_text())["configs"]
    out = {"reproduction_m2_vanilla_auc": reproduced, "level": p1.LEVEL, "configs": summaries,
           "p1_calibrated": {c: p1_summaries[v[0]]["calibrated"] for c, v in CONFIGS.items()},
           "p1_accuracy": {c: p1_summaries[v[0]]["accuracy"] for c, v in CONFIGS.items()},
           "reading_z0.024": reading(summaries, "0.024"), "reading_z0.01": reading(summaries, "0.01"),
           "machine_check": machine_check(args.root), "in_world_shift_laptop_minus_server": in_world_shift(args.root)}
    text = json.dumps(out, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
