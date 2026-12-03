"""Zero-GPU diagnostic for the noise-channel memo: how metric privacy's noise level reveals a client as the federation
shrinks, read from committed runs.

    python3 research/cia_roadmap_v4/proposals/noise_channel/diagnostic.py

Metric privacy's noise std is `z C / (n d_t)` with `d_t` the maximum pairwise distance between the round's client
models. At a fixed, public active count `n`, the noise level tells an observer `d_t`. The committed EuroSAT runs of
metric privacy (P3 at 1x and 2x, Q1 at 4x; `design_seed = 2`, `R = 32`, 32 active clients) log every pairwise
distance in every round, with client ids. For a sub-federation size `k`, this script recomputes `d_t` over random
`k`-client subsets of a run's active clients:
- IN trial for candidate `c`: a replicate where `c` is IN; subset = `c` plus `k - 1` other active clients;
- OUT trial: a replicate where `c` is OUT; subset = `k` active clients.
The feature is the mean over rounds 1-50 of `log d_t` (an oracle: the noise std itself; a blind observer estimates it
from one update to about `1/sqrt(2D)`, 0.13% for this CNN, far below the spread of `d_t`). Per candidate the direction
and scale are fitted on one half of the replicates (0-15 or 16-31) and applied to the other (two-fold cross-fitting);
the pooled AUC over all candidates (and over the 5 top-decile candidates, the largest clients) and both folds is
reported, with 20 subsets per (candidate, replicate).

**Counterfactual caveat.** The client models were trained in a 32-client federation; a real `k`-client federation
trains different models. The diagnostic measures how much the maximum-distance statistic depends on one client when
fewer clients enter it, not the end-to-end attack. At `k = 32` it is the end-to-end oracle on the real runs.

Writes `diagnostic.json` next to this file.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIGS = {  # config: (branch, folder)
    "p3-mp-r1x": ("feature/cia-v4-every-round", "results/cia_v3/robustness/results"),
    "p3-mp-r2x": ("feature/cia-v4-every-round", "results/cia_v3/robustness/results"),
    "q1-mp-r4x": ("feature/cia-v4-every-round", "results/cia_v4/every_round/results"),
}
SIZES = (3, 4, 6, 8, 12, 16, 24, 32)
DRAWS = 20
SEED = 20261203


def _git(*args) -> str:
    return subprocess.check_output(["git", *args], text=True)


def load(config):
    branch, folder = CONFIGS[config]
    names = sorted({line.split("/")[-2] for line in _git("ls-tree", "-r", "--name-only", f"origin/{branch}", folder)
                    .splitlines() if f"ri-{config}-d2-rep" in line})
    assert len(names) == 32, (config, len(names))
    runs, sizes = [], {}
    for name in names:
        manifest = json.loads(_git("show", f"origin/{branch}:{folder}/{name}/manifest.json"))
        result = json.loads(_git("show", f"origin/{branch}:{folder}/{name}/{name}.json"))
        active = manifest["active"]
        rounds = []
        for t in range(1, 51):
            m = result["train_metrics"][str(t)]
            assert m["client-ids"] == list(range(len(active)))
            for local, n in zip(m["client-ids"], m["per-client-num-examples"]):
                assert sizes.setdefault(active[local], n) == n, "local index does not map to active[i]"
            d = np.zeros((len(active), len(active)))
            for i, j, v in zip(m["metric-dp-pairwise-client-i"], m["metric-dp-pairwise-client-j"],
                               m["metric-dp-pairwise-distances"]):
                d[i, j] = d[j, i] = v
            rounds.append(d)
        runs.append({"replicate": manifest["replicate"], "active": active, "included": set(manifest["included"]),
                     "candidates": manifest["candidates"], "top_decile": manifest["top_decile"],
                     "d": np.stack(rounds)})
    return runs


def feature(d, members):
    sub = d[:, members][:, :, members]
    return float(np.mean(np.log(sub.reshape(sub.shape[0], -1).max(axis=1))))


def trials(runs, k, rng):
    candidates = runs[0]["candidates"]
    out = {c: {"in": [], "out": []} for c in candidates}
    for run in runs:
        n = len(run["active"])
        for c in candidates:
            if c in run["included"]:
                own = run["active"].index(c)
                others = [i for i in range(n) if i != own]
                draws = 1 if k == n else DRAWS
                for _ in range(draws):
                    members = [own] + list(rng.choice(others, size=k - 1, replace=False))
                    out[c]["in"].append((run["replicate"], feature(run["d"], members)))
            else:
                draws = 1 if k == n else DRAWS
                for _ in range(draws):
                    members = list(rng.choice(n, size=k, replace=False))
                    out[c]["out"].append((run["replicate"], feature(run["d"], members)))
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cross_fitted(per_candidate):
    pos, neg, shifts = [], [], []
    for c, t in per_candidate.items():
        for fit, test in ((range(0, 16), range(16, 32)), (range(16, 32), range(0, 16))):
            fin = [v for r, v in t["in"] if r in fit]
            fout = [v for r, v in t["out"] if r in fit]
            if not fin or not fout:
                continue
            sign = 1.0 if np.mean(fin) >= np.mean(fout) else -1.0
            scale = np.std(fin + fout) or 1.0
            centre = np.mean(fin + fout)
            pos += [sign * (v - centre) / scale for r, v in t["in"] if r in test]
            neg += [sign * (v - centre) / scale for r, v in t["out"] if r in test]
        all_in = [v for _, v in t["in"]]
        all_out = [v for _, v in t["out"]]
        shifts.append(abs(np.mean(all_in) - np.mean(all_out)))
    a = auc(pos, neg)
    return {"auc": a, "dprime": math.sqrt(2) * float(_probit(a)),
            "median_abs_noise_shift_percent": 100 * float(np.median(np.expm1(shifts))),
            "max_abs_noise_shift_percent": 100 * float(np.max(np.expm1(shifts)))}


def _probit(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(min(max(p, 1e-9), 1 - 1e-9))


def main():
    rng = np.random.default_rng(SEED)
    report = {"sizes": list(SIZES), "draws": DRAWS, "seed": SEED, "configs": {}}
    for config in CONFIGS:
        runs = load(config)
        top = set(runs[0]["top_decile"])
        rows = {}
        for k in SIZES:
            t = trials(runs, k, rng)
            rows[str(k)] = {"all": cross_fitted(t), "top_decile": cross_fitted({c: v for c, v in t.items() if c in top})}
        report["configs"][config] = rows
        print(config, {k: (round(v["all"]["auc"], 3), round(v["top_decile"]["auc"], 3)) for k, v in rows.items()})
    (HERE / "diagnostic.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
