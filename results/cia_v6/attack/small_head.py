"""A1 item 7: small-federation frozen-head screen (CPU). STATE.md has the design and the gate.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.small_head run --workers 12
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.small_head targets
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.small_head analyze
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

from experiments.frozen_head import audit, formal_cia as fc, runner

HERE = Path(__file__).resolve().parent
RUNS = HERE / "small_head"
CLIENTS, CANDIDATES, BACKGROUND = 6, 5, 5  # clients 0-4 are candidates, client 5 is always active
REPLICATES = 512
DESIGN_SEED = 20261208
LEVELS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)  # amendment 1 (STATE.md): the head's accuracy collapses below mu 8 at 6 clients
MECHANISMS = ("gdp", "mp")
runner.SPLIT_FACTOR.setdefault(CLIENTS, 1)


@dataclass(frozen=True)
class Job:
    mechanism: str
    level: float
    replicate: int
    lam: float = 0.0  # > 0: metric privacy with the background client inflating (threat model T-C)

    @property
    def config(self) -> str:
        if self.lam:
            return f"mpinf{self.lam:g}-mu{self.level:g}"
        return "vanilla" if self.mechanism == "vanilla" else f"{self.mechanism}-mu{self.level:g}"

    @property
    def path(self) -> Path:
        return RUNS / f"{self.config}_r{self.replicate:03d}.json"


def jobs() -> list[Job]:
    configs = [("vanilla", 0.0)] + [(m, lv) for m in MECHANISMS for lv in LEVELS]
    return [Job(m, lv, j) for m, lv in configs for j in range(REPLICATES)]


ATTACK_LAMBDAS, ATTACK_LEVELS = (2.0, 10.0), (4.0, 8.0, 16.0)  # amendment 2 (STATE.md)


def attack_jobs() -> list[Job]:
    return [Job("mp", lv, j, lam) for lam in ATTACK_LAMBDAS for lv in ATTACK_LEVELS for j in range(REPLICATES)]


def design() -> np.ndarray:
    from experiments.cia.inclusion import balanced_design

    d = balanced_design(CANDIDATES, REPLICATES, seed=DESIGN_SEED, fixed_count=False)
    return d


def design_pairs() -> np.ndarray:
    """Complementary pairs: replicate 2p + 1 includes exactly the candidates 2p leaves out (the library's fixed-count design needs an even count)."""
    rng = np.random.default_rng(DESIGN_SEED)
    d = np.zeros((CANDIDATES, REPLICATES), dtype=bool)
    for p in range(REPLICATES // 2):
        while True:
            half = rng.random(CANDIDATES) < 0.5
            if half.any() and not half.all():  # both worlds of the pair keep at least one candidate
                break
        d[:, 2 * p], d[:, 2 * p + 1] = half, ~half
    return d


def replicate_seeds(replicate: int) -> tuple[int, int]:
    a, b = np.random.SeedSequence([DESIGN_SEED, replicate]).generate_state(2)
    return int(a), int(b)


@lru_cache(maxsize=1)
def context() -> dict:
    from experiments.frozen_head.features import load_split_features

    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    layout = fed["layout"]
    _, train_y = load_split_features("train")
    from metricdp_pytorch.utils.split_data import split_stratified

    shadows = []
    for c in range(CANDIDATES):  # 10% of the candidate's training records, as audit.panel
        records = layout.client_train[c].tolist()
        count = max(audit.MIN_SHADOW, int(audit.SHADOW_FRACTION * len(records)))
        pos, _ = split_stratified([int(train_y[i]) for i in records], list(range(len(records))), count / len(records),
                                  seed=runner.EVALUATION_LAYOUT)
        shadows.append(np.asarray([records[p] for p in pos], dtype=np.int64))
    return {"fed": fed, "shadows": shadows, "design": design_pairs()}


def execute(job: Job) -> str:
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, run

    if job.path.exists():
        return f"skip {job.config} r{job.replicate}"
    started = time.time()
    ctx = context()
    fed = ctx["fed"]
    chosen = fc.selection(48, job.mechanism, min(job.level, 8.0))  # B4's public selection (levels above 8 take mu 8's); no tuning on this panel
    member = ctx["design"][:, job.replicate]
    active = [c for c in range(CANDIDATES) if member[c]] + [BACKGROUND]
    clip = chosen["clip_multiplier"] * runner.base_clip(CLIENTS, chosen["local_epochs"], chosen["local_lr"], fc.PUBLIC_SIZE)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"],
                        noise_multiplier=fc.noise_multiplier(job.mechanism, job.level), num_slots=CLIENTS)
    client_seed, noise_seed = replicate_seeds(job.replicate)
    options = {"calibration": "metric"} if job.mechanism == "mp" else {}
    if job.lam:
        options["adversary"] = {"client": BACKGROUND, "lambda": job.lam, "mode": "always",
                                "seed": int(np.random.SeedSequence([client_seed, 7]).generate_state(1)[0])}
    out = run(fed["head"], fed["public"].theta, fed["train"], config, client_seed=client_seed, noise_seed=noise_seed,
              active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True, **options)
    head = fed["head"]
    train_x, train_y = load_split_features("train")
    scale = audit._scale(48, fc.PUBLIC_SIZE)  # the public standardizer of the evaluation layout
    thetas = [fed["public"].theta, *out["thetas"]]
    losses = [[head.loss_and_grad(t, scale(train_x[s]), train_y[s])[0] for t in thetas] for s in ctx["shadows"]]
    record = {"job": {"mechanism": job.mechanism, "level": job.level, "replicate": job.replicate, "lambda": job.lam}, "config_key": job.config,
              "membership": member.astype(int).tolist(), "active": active, "config": config.as_dict(), "lambda": job.lam, "shadow_losses": losses,
              "final_server_test": out["accuracy"]["server_test"][-1], "noise_std": out["noise_std"],
              "noise_std_by_round": out.get("noise_std_by_round"), "distance_by_round": out.get("distance_by_round"),
              "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done {job.config} r{job.replicate} {record['final_server_test']:.3f} {record['seconds']}s"


def load(config: str) -> dict:
    from experiments.cia.audit_attacks import calibrated_scores

    recs = sorted((json.loads(p.read_text()) for p in RUNS.glob(f"{config}_r*.json")), key=lambda r: r["job"]["replicate"])
    if len(recs) != REPLICATES:
        raise ValueError(f"{config}: {len(recs)} runs")
    member = np.array([r["membership"] for r in recs], dtype=bool).T
    losses = np.transpose(np.array([r["shadow_losses"] for r in recs], dtype=float), (1, 0, 2))[..., 1:]
    std = [np.mean(r["noise_std_by_round"]) if r.get("noise_std_by_round") else r.get("noise_std", 0.0) for r in recs]
    return {"scores": calibrated_scores(losses, member), "member": member,
            "accuracy": np.array([r["final_server_test"] for r in recs]), "mean_noise_std": float(np.mean(std))}


def targets() -> dict:
    """Matched-accuracy targets from global DP's accuracy curve only (computed before any attack score)."""
    acc = {f"gdp-mu{lv:g}": float(np.mean([json.loads(p.read_text())["final_server_test"] for p in RUNS.glob(f"gdp-mu{lv:g}_r*.json")]))
           for lv in LEVELS}
    out = {"gdp_accuracy": acc, "targets": [round(acc["gdp-mu8"], 3), round(acc["gdp-mu16"], 3)],
           "note": "from final_server_test only, before any attack score"}
    (HERE / "small_head_targets.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def analyze() -> dict:
    from scipy.stats import norm

    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc, tpr_at_fpr

    tgt = json.loads((HERE / "small_head_targets.json").read_text())["targets"]
    data = {"vanilla": load("vanilla")}
    for m in MECHANISMS:
        for lv in LEVELS:
            data[f"{m}-mu{lv:g}"] = load(f"{m}-mu{lv:g}")
    levels = {}
    for c, d in data.items():
        iv = pair_jackknife(d["scores"], d["member"], roc_auc, level=GATE_LEVEL)
        levels[c] = {"accuracy": float(d["accuracy"].mean()), "auc": [iv.estimate, iv.low, iv.high],
                     "mean_noise_std": d["mean_noise_std"], "tpr_5pct": tpr_at_fpr(d["scores"], d["member"], 0.05)}
    van = data["vanilla"]

    def curve(prefix):
        return [fc.Point(data[f"{prefix}-mu{lv:g}"]["scores"], data[f"{prefix}-mu{lv:g}"]["member"], data[f"{prefix}-mu{lv:g}"]["accuracy"])
                for lv in LEVELS] + [fc.Point(van["scores"], van["member"], van["accuracy"])]

    matched = {}
    for t in tgt:
        r = fc.matched(curve("mp"), curve("gdp"), t, resamples=500)
        m, f = r["mechanism_auc"], r["reference_auc"]
        g = r["gate"]
        saturated = bool(f == f and f > 0.95)
        matched[f"{t:.3f}"] = {"testability": "saturated, not testable" if saturated else r["testability"], "mechanism_auc": m,
                               "reference_auc": f, **g, "two_way": r["two_way"],
                               "dprime_ratio": (norm.ppf(m) / norm.ppf(f) if f == f and m == m and f >= 0.55 else None),
                               "equivalent_within_0.03": bool(g["low"] >= -0.03 and g["high"] <= 0.03) if g["low"] == g["low"] else None}
    attacked = {}
    for lam in ATTACK_LAMBDAS:
        for lv in ATTACK_LEVELS:
            c = f"mpinf{lam:g}-mu{lv:g}"
            if len(list(RUNS.glob(f"{c}_r*.json"))) != REPLICATES:
                continue
            d = load(c)
            iv = pair_jackknife(d["scores"], d["member"], roc_auc, level=GATE_LEVEL)
            twin = data[f"mp-mu{lv:g}"]
            diff = pair_jackknife_difference(d["scores"], d["member"], twin["scores"], twin["member"], roc_auc, level=GATE_LEVEL)
            vdiff = pair_jackknife_difference(d["scores"], d["member"], van["scores"], van["member"], roc_auc, level=GATE_LEVEL)
            attacked[c] = {"attacked_minus_vanilla": [vdiff.estimate, vdiff.low, vdiff.high],
                           "configured_protection_removed": bool(vdiff.low >= -0.02), "accuracy": float(d["accuracy"].mean()), "unattacked_accuracy": float(twin["accuracy"].mean()),
                           "auc": [iv.estimate, iv.low, iv.high], "attacked_minus_unattacked": [diff.estimate, diff.low, diff.high],
                           "noise_ratio": d["mean_noise_std"] / twin["mean_noise_std"]}
    out = {"attacked": attacked, "vanilla_auc": levels["vanilla"]["auc"], "vanilla_ok": bool(levels["vanilla"]["auc"][0] >= 0.65), "levels": levels,
           "targets": tgt, "matched_mp_minus_gdp": matched}
    (HERE / "small_head_analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run"); r.add_argument("--workers", type=int, default=12)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--attack", action="store_true", help="the attacked arms (amendment 2)")
    sub.add_parser("targets"); sub.add_parser("analyze")
    a = ap.parse_args()
    if a.command == "run":
        RUNS.mkdir(parents=True, exist_ok=True)
        todo = [j for j in (attack_jobs() if a.attack else jobs()) if not j.path.exists()]
        todo = todo[:a.limit] if a.limit else todo
        print(json.dumps({"jobs": len(jobs()), "pending": len(todo)}), flush=True)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for m in pool.map(execute, todo, chunksize=8):
                print(m, flush=True)
    elif a.command == "targets":
        print(json.dumps(targets(), indent=1))
    else:
        print(json.dumps(analyze(), indent=1, default=float))
