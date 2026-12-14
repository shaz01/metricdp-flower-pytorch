"""A1 items 11, 13, 14 (CPU): the frozen head at n = 6, 12, 24, 48 clients. STATE.md (log 2026-12-09) has the protocol.

Design (item 7's, generalized): clients 0-4 are the candidates (random inclusion, complementary pairs), clients 5 .. n-2 are
always active honest clients, client n-1 is the (possibly inflating) participant; the denominator stays n. Metric privacy at
mu = 8 (item 7's matched level; B4's public selection).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.fed_size run --n 12 --arms vanilla,gdp,mp --workers 4
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.fed_size analyze
Arms: vanilla, gdp, mp, mpinf2, mpinf10, mpadapt (item 13: adaptive lambda_t at 0.95 x 3 x honest median, oracle),
mpfilt{k} (item 14a: lambda 10 always on, the server rejects rounds with d_t above k x median pairwise distance),
pmed (private median), pmedinf10c{m} (item 14b: m colluders at lambda 10 against the private median).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import time

import numpy as np

from experiments.frozen_head import audit, formal_cia as fc, runner

HERE = Path(__file__).resolve().parent
import os
LEVEL = float(os.environ.get("FED_SIZE_LEVEL", "8"))  # amendment 1 (STATE.md): mu 2 as well, because mu 8 saturates the attacker at n >= 12
RUNS = HERE / ("fed_size" if LEVEL == 8.0 else f"fed_size_mu{LEVEL:g}")
CANDIDATES = 5
REPLICATES = 512
DESIGN_SEED = 20261208
STEALTH_LIMIT = 3.0 * 0.95
for _n in (6, 12, 24, 48):
    runner.SPLIT_FACTOR.setdefault(_n, 1)


@dataclass(frozen=True)
class Job:
    n: int
    arm: str
    replicate: int

    @property
    def path(self) -> Path:
        return RUNS / f"n{self.n}_{self.arm}_r{self.replicate:03d}.json"


def design_pairs(replicates: int = REPLICATES) -> np.ndarray:
    rng = np.random.default_rng(DESIGN_SEED)
    d = np.zeros((CANDIDATES, replicates), dtype=bool)
    for p in range(replicates // 2):
        while True:
            half = rng.random(CANDIDATES) < 0.5
            if half.any() and not half.all():
                break
        d[:, 2 * p], d[:, 2 * p + 1] = half, ~half
    return d


def replicate_seeds(replicate: int) -> tuple[int, int]:
    a, b = np.random.SeedSequence([DESIGN_SEED, replicate]).generate_state(2)
    return int(a), int(b)


@lru_cache(maxsize=8)
def context(n: int) -> dict:
    from experiments.frozen_head.features import load_split_features
    from metricdp_pytorch.utils.split_data import split_stratified

    fed = runner.federation(n, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    layout = fed["layout"]
    _, train_y = load_split_features("train")
    shadows = []
    for c in range(CANDIDATES):
        records = layout.client_train[c].tolist()
        count = max(audit.MIN_SHADOW, int(audit.SHADOW_FRACTION * len(records)))
        pos, _ = split_stratified([int(train_y[i]) for i in records], list(range(len(records))), count / len(records),
                                  seed=runner.EVALUATION_LAYOUT)
        shadows.append(np.asarray([records[p] for p in pos], dtype=np.int64))
    return {"fed": fed, "shadows": shadows, "design": design_pairs()}


@lru_cache(maxsize=8)
def median_parameters(n: int) -> dict:
    """Public (A-5): median round-0 client distance on the tuning layout from the public-only head; bounds /10 and x3."""
    from experiments.frozen_head.fedavg import HeadConfig, layer_distance, local_update
    from metricdp_pytorch.private_metric_strategy import bit_noise_for_share

    chosen = fc.selection(48, "mp", LEVEL)
    fed = runner.federation(n, runner.TUNING_LAYOUT, fc.PUBLIC_SIZE, runner.TUNING_SUBSET)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=1.0, server_lr=chosen["server_lr"], noise_multiplier=0.0, num_slots=n)
    theta = fed["public"].theta
    d = [layer_distance(fed["head"], local_update(fed["head"], theta, x, y, config, np.random.default_rng([0, i])),
                        np.zeros_like(theta)) for i, (x, y) in enumerate(fed["train"])]
    q0 = float(np.median(d))
    z = fc.noise_multiplier("mp", LEVEL)
    return {"initial": q0, "minimum": q0 / 10, "maximum": 3 * q0, "bit_noise_std": bit_noise_for_share(z, 3 * q0),
            "target": 0.5, "learning_rate": 0.2}


def options_for(arm: str, n: int, client_seed: int) -> tuple[dict, str]:
    attacker = n - 1
    seed = int(np.random.SeedSequence([client_seed, 7]).generate_state(1)[0])
    mech = "gdp" if arm == "gdp" else "mp"
    if arm in ("vanilla", "gdp"):
        return {}, mech
    if arm == "mp":
        return {"calibration": "metric"}, mech
    if m := re.fullmatch(r"mpinf(\d+)", arm):
        return {"calibration": "metric", "adversary": {"clients": [attacker], "lambda": float(m[1]), "mode": "always", "seed": seed}}, mech
    if arm == "mpadapt":
        return {"calibration": "metric", "adversary": {"clients": [attacker], "mode": "adaptive", "limit": STEALTH_LIMIT, "seed": seed}}, mech
    if m := re.fullmatch(r"mpfilt(\d+)", arm):
        return {"calibration": "metric", "round_filter": float(m[1]),
                "adversary": {"clients": [attacker], "lambda": 10.0, "mode": "always", "seed": seed}}, mech
    if arm == "pmed":
        return {"calibration": "private-median", "median": median_parameters(n)}, mech
    if m := re.fullmatch(r"pmedinf10c(\d+)", arm):
        k = int(m[1])
        return {"calibration": "private-median", "median": median_parameters(n),
                "adversary": {"clients": list(range(n - k, n)), "lambda": 10.0, "mode": "always", "seed": seed}}, mech
    raise ValueError(arm)


def execute(job: Job) -> str:
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, run

    if job.path.exists():
        return f"skip {job.n} {job.arm} r{job.replicate}"
    started = time.time()
    n = job.n
    ctx = context(n)
    fed = ctx["fed"]
    client_seed, noise_seed = replicate_seeds(job.replicate)
    options, mech = options_for(job.arm, n, client_seed)
    chosen = fc.selection(48, mech, LEVEL)
    member = ctx["design"][:, job.replicate]
    active = [c for c in range(n) if c >= CANDIDATES or member[c]]  # honest others (and the participants at the end) always take part
    clip = chosen["clip_multiplier"] * runner.base_clip(n, chosen["local_epochs"], chosen["local_lr"], fc.PUBLIC_SIZE)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"],
                        noise_multiplier=0.0 if job.arm == "vanilla" else fc.noise_multiplier(mech, LEVEL), num_slots=n)
    out = run(fed["head"], fed["public"].theta, fed["train"], config, client_seed=client_seed, noise_seed=noise_seed,
              active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True, **options)
    head = fed["head"]
    train_x, train_y = load_split_features("train")
    scale = audit._scale(48, fc.PUBLIC_SIZE)
    thetas = [fed["public"].theta, *out["thetas"]]
    losses = [[head.loss_and_grad(t, scale(train_x[s]), train_y[s])[0] for t in thetas] for s in ctx["shadows"]]
    record = {"job": {"n": n, "arm": job.arm, "replicate": job.replicate}, "membership": member.astype(int).tolist(), "active": active,
              "shadow_losses": losses, "final_server_test": out["accuracy"]["server_test"][-1], "noise_std": out["noise_std"],
              "noise_std_by_round": out.get("noise_std_by_round"), "distance_by_round": out.get("distance_by_round"),
              "filtered_by_round": out.get("filtered_by_round"), **({"excluded_by_round": out["excluded_by_round"]} if "excluded_by_round" in out else {}),
              "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done n{n} {job.arm} r{job.replicate} {record['final_server_test']:.3f} {record['seconds']}s"


def load(n: int, arm: str, replicates: int = REPLICATES) -> dict:
    from experiments.cia.audit_attacks import calibrated_scores

    recs = [json.loads((RUNS / f"n{n}_{arm}_r{j:03d}.json").read_text()) for j in range(replicates)]
    member = np.array([r["membership"] for r in recs], dtype=bool).T
    losses = np.transpose(np.array([r["shadow_losses"] for r in recs], dtype=float), (1, 0, 2))[..., 1:]
    std = [float(np.nanmean(r["noise_std_by_round"])) if r.get("noise_std_by_round") and not all(x != x for x in r["noise_std_by_round"])
           else (float("nan") if r.get("noise_std_by_round") else r["noise_std"]) for r in recs]  # nan: every round rejected by the filter
    flt = [np.mean(r["filtered_by_round"]) for r in recs if r.get("filtered_by_round") is not None]
    return {"scores": calibrated_scores(losses, member), "member": member, "accuracy": np.array([r["final_server_test"] for r in recs]),
            "mean_noise_std": float(np.nanmean(std)) if not all(x != x for x in std) else float("nan"), "rejected_share": float(np.mean(flt)) if flt else None}


def available(n: int, arm: str, replicates: int) -> bool:
    return all((RUNS / f"n{n}_{arm}_r{j:03d}.json").exists() for j in range(replicates))


def analyze(replicates: int = REPLICATES) -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc

    out = {"replicates": replicates, "level": LEVEL, "by_n": {}}
    for n in (6, 12, 24, 48):
        arms = sorted({re.fullmatch(rf"n{n}_(.+)_r\d+\.json", p.name)[1] for p in RUNS.glob(f"n{n}_*_r000.json")})
        arms = [a for a in arms if available(n, a, replicates)]
        if "vanilla" not in arms or "mp" not in arms:
            continue
        van, mp = load(n, "vanilla", replicates), load(n, "mp", replicates)
        entry = {}
        for arm in arms:
            d = load(n, arm, replicates)
            if d["rejected_share"] == 1.0:  # the server rejected every round: no model is released, the head stays at the public-only start
                entry[arm] = {"all_rounds_rejected": True, "accuracy": float(d["accuracy"].mean()), "rejected_share": 1.0}
                continue
            iv = pair_jackknife(d["scores"], d["member"], roc_auc, level=GATE_LEVEL)
            vd = pair_jackknife_difference(d["scores"], d["member"], van["scores"], van["member"], roc_auc, level=GATE_LEVEL)
            md = pair_jackknife_difference(d["scores"], d["member"], mp["scores"], mp["member"], roc_auc, level=GATE_LEVEL)
            entry[arm] = {"auc": [iv.estimate, iv.low, iv.high], "minus_vanilla": [vd.estimate, vd.low, vd.high],
                          "minus_mp": [md.estimate, md.low, md.high], "removed": bool(vd.low >= -0.02),
                          "accuracy": float(d["accuracy"].mean()), "mean_noise_std": d["mean_noise_std"],
                          "noise_ratio_vs_mp": d["mean_noise_std"] / mp["mean_noise_std"] if mp["mean_noise_std"] and d["mean_noise_std"] == d["mean_noise_std"] else None,
                          "rejected_share": d["rejected_share"]}
        out["by_n"][str(n)] = entry
    (HERE / ("fed_size_analysis.json" if LEVEL == 8.0 else f"fed_size_analysis_mu{LEVEL:g}.json")).write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, required=True)
    r.add_argument("--arms", required=True)
    r.add_argument("--replicates", type=int, default=REPLICATES)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=0)
    a2 = sub.add_parser("analyze")
    a2.add_argument("--replicates", type=int, default=REPLICATES)
    a = ap.parse_args()
    if a.command == "run":
        RUNS.mkdir(parents=True, exist_ok=True)
        todo = [Job(a.n, arm, j) for arm in a.arms.split(",") for j in range(a.replicates)]
        todo = [j for j in todo if not j.path.exists()]
        todo = todo[:a.limit] if a.limit else todo
        print(json.dumps({"pending": len(todo)}), flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for m in pool.map(execute, todo, chunksize=4):
                print(m, flush=True)
    else:
        print(json.dumps(analyze(a.replicates), indent=1, default=float))
