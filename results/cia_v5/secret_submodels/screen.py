"""Roadmap v5 V2: secret submodel assignment on the frozen head (``STATE.md`` in this folder).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.secret_submodels.screen tune --workers 12
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.secret_submodels.screen run --workers 12
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.secret_submodels.screen analyze
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "runs"
TUNE = HERE / "results" / "tune"
P5_RUNS = HERE.parents[1] / "cia_v3" / "formal_cia" / "results" / "runs"
CLIENTS, REPLICATES, ROUNDS = 48, 32, 10
BLOCKS = (2, 4)
FREE = "free"
LEVELS = (1.0, 2.0, 4.0, FREE)
PARTITION_SEED = 2026120405
ASSIGNMENT_PURPOSE = 8
TARGETS = (0.843, 0.714)
MULTIPLIERS = ("1", "d")


def level_key(level) -> str:
    return FREE if level == FREE else f"mu{level:g}"


@lru_cache(maxsize=4)
def partition(d: int, size: int) -> np.ndarray:
    """Public random partition of the head's coordinates into ``d`` blocks: block id per coordinate."""
    order = np.random.default_rng(PARTITION_SEED).permutation(size)
    block = np.empty(size, dtype=int)
    for b, part in enumerate(np.array_split(order, d)):
        block[part] = b
    return block


def z_of(level) -> float:
    from experiments.frozen_head import formal_cia as fc

    return 0.0 if level == FREE else fc.noise_multiplier("gdp", float(level))


def hyper(level) -> dict:
    from experiments.frozen_head import formal_cia as fc

    return fc.selection(CLIENTS, "vanilla" if level == FREE else "gdp", 1.0 if level == FREE else float(level))


def train(head, init, clients, active, *, d, level, multiplier, client_seed, noise_seed, assignment_seed, evaluate):
    from experiments.frozen_head import formal_cia as fc, runner
    from experiments.frozen_head.fedavg import HeadConfig, clip_update, local_update

    chosen = hyper(level)
    clip = chosen["clip_multiplier"] * runner.base_clip(CLIENTS, chosen["local_epochs"], chosen["local_lr"],
                                                        fc.PUBLIC_SIZE)
    config = HeadConfig(rounds=ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip,
                        server_lr=chosen["server_lr"] * (d if multiplier == "d" else 1),
                        noise_multiplier=z_of(level), num_slots=len(active))
    block = partition(d, head.size)
    assignment = np.random.default_rng([assignment_seed, ASSIGNMENT_PURPOSE]).integers(0, d, size=(ROUNDS, CLIENTS))
    noise_rng = np.random.default_rng(noise_seed)
    std = config.noise_multiplier * config.clip / config.num_slots
    theta = np.asarray(init, dtype=float).copy()
    thetas, accuracy = [], {k: [] for k in evaluate}
    for t in range(ROUNDS):
        total = np.zeros(head.size)
        for k in active:
            x, y = clients[k]
            u = local_update(head, theta, x, y, config, np.random.default_rng([client_seed, k, t]))
            total += clip_update(np.where(block == assignment[t, k], u, 0.0), config.clip)
        noise = noise_rng.normal(0.0, std, head.size) if std > 0 else np.zeros(head.size)
        theta = theta + config.server_lr * (total / config.num_slots + noise)
        thetas.append(theta.copy())
        for name, (fx, fy) in evaluate.items():
            accuracy[name].append(head.accuracy(theta, fx, fy))
    return thetas, accuracy, assignment, config


# ---------------------------------------------------------------------------------------------- tuning

@dataclass(frozen=True)
class TuneJob:
    d: int
    level: object
    multiplier: str
    seed: int

    @property
    def path(self) -> Path:
        return TUNE / f"d{self.d}_{level_key(self.level)}_m{self.multiplier}_s{self.seed}.json"


def tune_jobs():
    return [TuneJob(d, lv, m, s) for d in BLOCKS for lv in LEVELS for m in MULTIPLIERS for s in (0, 1)]


def execute_tune(job: TuneJob) -> str:
    from experiments.frozen_head import formal_cia as fc, runner

    fed = runner.federation(CLIENTS, runner.TUNING_LAYOUT, fc.PUBLIC_SIZE, runner.TUNING_SUBSET)
    _, acc, _, _ = train(fed["head"], fed["public"].theta, fed["train"], list(range(CLIENTS)), d=job.d,
                         level=job.level, multiplier=job.multiplier, client_seed=1000 + job.seed,
                         noise_seed=2000 + job.seed, assignment_seed=3000 + job.seed,
                         evaluate={"pooled": fed["pooled_local_test"]})
    runner._atomic_json(job.path, {"d": job.d, "level": job.level, "multiplier": job.multiplier, "seed": job.seed,
                                   "final_pooled_local_test": acc["pooled"][-1]})
    return f"tune d{job.d} {level_key(job.level)} m{job.multiplier} s{job.seed} {acc['pooled'][-1]:.3f}"


def select() -> dict:
    out = {}
    for d in BLOCKS:
        for lv in LEVELS:
            score = {m: np.mean([json.loads(TuneJob(d, lv, m, s).path.read_text())["final_pooled_local_test"]
                                 for s in (0, 1)]) for m in MULTIPLIERS}
            out[f"d{d}|{level_key(lv)}"] = {"multiplier": max(MULTIPLIERS, key=lambda m: (score[m], m == "1")),
                                            "scores": score}
    (HERE / "tuning.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- screen runs

@dataclass(frozen=True)
class Job:
    d: int
    level: object
    replicate: int

    @property
    def config(self) -> str:
        return f"ssm{self.d}-{level_key(self.level)}"

    @property
    def path(self) -> Path:
        return RUNS / f"{self.config}_n{CLIENTS}_r{self.replicate:02d}.json"


def jobs():
    return [Job(d, lv, j) for d in BLOCKS for lv in LEVELS for j in range(REPLICATES)]


def execute(job: Job) -> str:
    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features

    if job.path.exists():
        return f"skip {job.config} r{job.replicate}"
    started = time.time()
    multiplier = json.loads((HERE / "tuning.json").read_text())[f"d{job.d}|{level_key(job.level)}"]["multiplier"]
    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    info = audit.panel(CLIENTS)
    member = fc.design()[:, job.replicate]
    included = {c for c, m in zip(info["candidates"], member) if m}
    active = [t for t in range(CLIENTS) if t not in info["candidates"] or t in included]
    client_seed, noise_seed, _ = fc.replicate_seeds(job.replicate)
    head = fed["head"]
    thetas, acc, assignment, config = train(head, fed["public"].theta, fed["train"], active, d=job.d,
                                            level=job.level, multiplier=multiplier, client_seed=client_seed,
                                            noise_seed=noise_seed, assignment_seed=client_seed,
                                            evaluate={"server_test": fed["server_test"]})
    train_x, train_y = load_split_features("train")
    scale = audit._scale(CLIENTS, fc.PUBLIC_SIZE)
    block = partition(job.d, head.size)
    all_thetas = [fed["public"].theta, *thetas]
    losses, block_drops = [], []
    for shadow in info["shadows"]:
        x, y = scale(train_x[shadow]), train_y[shadow]
        row = [head.loss_and_grad(t, x, y)[0] for t in all_thetas]
        losses.append(row)
        drops = []
        for t in range(1, ROUNDS + 1):
            delta = all_thetas[t] - all_thetas[t - 1]
            drops.append([row[t - 1] - head.loss_and_grad(all_thetas[t - 1] + np.where(block == b, delta, 0.0), x, y)[0]
                          for b in range(job.d)])
        block_drops.append(drops)
    per_client = [head.accuracy(thetas[-1], x, y) for x, y in fed["local_test"]]
    record = {"job": {"d": job.d, "level": job.level, "replicate": job.replicate}, "config_key": job.config,
              "candidates": list(info["candidates"]), "top5": list(info["top"]),
              "membership": member.astype(int).tolist(), "active": active, "config": config.as_dict(),
              "multiplier": multiplier, "shadow_losses": losses, "block_drops": block_drops,
              "candidate_assignment": assignment[:, info["candidates"]].T.tolist(),
              "final_server_test": acc["server_test"][-1], "server_test_by_round": acc["server_test"],
              "per_client_local_test": {"min": float(np.min(per_client)), "median": float(np.median(per_client))},
              "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done {job.config} r{job.replicate} {record['final_server_test']:.3f} {record['seconds']}s"


# ---------------------------------------------------------------------------------------------- analysis

def load(config: str, root: Path = RUNS) -> list[dict]:
    recs = sorted((json.loads(p.read_text()) for p in root.glob(f"{config}_n{CLIENTS}_r*.json")),
                  key=lambda r: r["job"]["replicate"])
    if len(recs) != REPLICATES:
        raise ValueError(f"{config}: {len(recs)} runs")
    return recs


def features(recs: list[dict]) -> dict:
    member = np.array([r["membership"] for r in recs], dtype=bool).T
    out = {"member": member, "accuracy": np.array([r["final_server_test"] for r in recs]),
           "min_client": float(np.mean([r["per_client_local_test"]["min"] for r in recs])),
           "standard": np.transpose(np.array([r["shadow_losses"] for r in recs], dtype=float), (1, 0, 2))[..., 1:]}
    if "block_drops" in recs[0]:
        drops = np.transpose(np.array([r["block_drops"] for r in recs], dtype=float), (1, 0, 2, 3))  # C,R,T,d
        assign = np.transpose(np.array([r["candidate_assignment"] for r in recs]), (1, 0, 2))  # C,R,T
        out["decoding_TA"] = drops.max(axis=-1)
        out["known_TB"] = np.take_along_axis(drops, assign[..., None], axis=-1)[..., 0]
    return out


def dprime(a):
    return math.sqrt(2) * norm.ppf(min(max(a, 1e-6), 1 - 1e-6))


def analyze() -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, calibrated_scores, pair_jackknife, roc_auc, tpr_at_fpr
    from experiments.frozen_head import formal_cia as fc

    ref = {c: features(load(c, P5_RUNS)) for c in ["vanilla"] + [f"{m}-mu{x:g}" for m in ("gdp", "mp")
                                                                 for x in (0.5, 1, 2, 4)]}
    for v in ref.values():
        v["scores"] = {"standard": calibrated_scores(v["standard"], v["member"])}
    published = round(float(roc_auc(ref["gdp-mu2"]["scores"]["standard"].ravel(), ref["gdp-mu2"]["member"].ravel())), 3)
    if published != 0.639:
        raise SystemExit(f"P5 reproduction failed: {published}")
    vanilla_auc = float(roc_auc(ref["vanilla"]["scores"]["standard"].ravel(), ref["vanilla"]["member"].ravel()))
    mine = {}
    for d in BLOCKS:
        for lv in LEVELS:
            c = f"ssm{d}-{level_key(lv)}"
            f = features(load(c))
            f["scores"] = {k: calibrated_scores(f[k], f["member"]) for k in ("standard", "decoding_TA", "known_TB")}
            mine[c] = f
    levels = {}
    for c, f in {**ref, **mine}.items():
        levels[c] = {"accuracy": float(f["accuracy"].mean()), "min_client": f["min_client"]}
        for k, s in f["scores"].items():
            iv = pair_jackknife(s, f["member"], roc_auc, level=GATE_LEVEL)
            levels[c][k] = {"auc": [iv.estimate, iv.low, iv.high], "tpr_1pct": tpr_at_fpr(s, f["member"], 0.01),
                            "tpr_5pct": tpr_at_fpr(s, f["member"], 0.05)}

    def curve(configs, attacker, data):
        return [fc.Point(data[c]["scores"][attacker], data[c]["member"], data[c]["accuracy"]) for c in configs]

    gdp_c = [f"gdp-mu{x:g}" for x in (0.5, 1, 2, 4)] + ["vanilla"]
    mp_c = [f"mp-mu{x:g}" for x in (0.5, 1, 2, 4)]
    data = {**ref, **mine}
    gate, reported = {}, {}
    for d in BLOCKS:
        cs = [f"ssm{d}-{level_key(lv)}" for lv in LEVELS]
        for t in TARGETS:
            key = f"d{d}|{t:.3f}"
            # T-A: the stronger of the standard and decoding attackers on V2 at this target.
            at = {k: fc.curve_at(curve(cs, k, data), t) for k in ("standard", "decoding_TA")}
            finite = {k: v for k, v in at.items() if not math.isnan(v)}
            if not finite:
                gate[key] = {"testable": False, "pass": False}
                continue
            strongest = max(finite, key=finite.get)
            comps = {}
            for name, rc in (("gdp", gdp_c), ("mp", mp_c)):
                r = fc.matched(curve(cs, strongest, data), curve(rc, "standard", data), t, resamples=500)
                m, f_ = r["mechanism_auc"], r["reference_auc"]
                r["dprime_ratio"] = dprime(m) / dprime(f_) if f_ == f_ and m == m and f_ >= 0.55 else None
                comps[name] = r
            testable = all(c["testability"] == "testable" for c in comps.values())
            ok = testable and all(c["gate"]["estimate"] <= -0.05 and c["gate"]["high"] < 0 for c in comps.values())
            gate[key] = {"testable": testable, "strongest_TA": strongest, "auc_by_attacker": at,
                         "comparisons": comps, "pass": bool(ok and vanilla_auc >= 0.65)}
            tb = fc.matched(curve(cs, "known_TB", data), curve(gdp_c, "standard", data), t, resamples=500)
            reported[f"{key}|TB-gdp"] = tb
    any_testable = any(g["testable"] for g in gate.values())
    outcome = ("attacker blind" if vanilla_auc < 0.65 else "pass" if any(g["pass"] for g in gate.values())
               else "fail" if any_testable else "not testable")
    out = {"reproduced_p5_gdp_mu2_auc": published, "vanilla_auc": vanilla_auc, "outcome": outcome, "gate": gate,
           "reported_TB": reported, "levels": levels}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for n in ("tune", "run"):
        p = sub.add_parser(n)
        p.add_argument("--workers", type=int, default=12)
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command in ("tune", "run"):
        items = tune_jobs() if args.command == "tune" else jobs()
        fn = execute_tune if args.command == "tune" else execute
        (TUNE if args.command == "tune" else RUNS).mkdir(parents=True, exist_ok=True)
        pending = [j for j in items if not j.path.exists()]
        print(json.dumps({"pending": len(pending)}), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for m in pool.map(fn, pending, chunksize=2):
                print(m, flush=True)
        if args.command == "tune":
            print(json.dumps(select(), indent=1, default=float))
    else:
        out = analyze()
        print(json.dumps({"outcome": out["outcome"], "vanilla": out["vanilla_auc"],
                          "gate": {k: {"testable": g["testable"], "pass": g["pass"],
                                       **({"strongest": g["strongest_TA"],
                                           "est": {n: [round(c["gate"]["estimate"], 3), round(c["gate"]["low"], 3),
                                                       round(c["gate"]["high"], 3)]
                                                   for n, c in g["comparisons"].items()}} if g.get("comparisons") else {})}
                                   for k, g in out["gate"].items()}}, indent=1, default=float))


if __name__ == "__main__":
    main()
