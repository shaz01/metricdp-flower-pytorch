"""Roadmap v5 X1 frozen-head stage (CPU): dispersion inflation against metric privacy and its two repairs.

P5's design (48 clients, 32 candidates, R = 32 complementary pairs, P5's seeds and B4's hyperparameters). The attacker
(T-C) is the lowest-numbered non-candidate client, active in every replicate; ``lambda = 10`` as on the CNN. New runs:

- ``mpinf`` metric privacy with the attacker inflating every round; ``mpalt`` inflating in alternate rounds;
- ``mpclip`` repair (a), distance on clipped models, without and (``mpclipinf``) with the attacker;
- ``pmed`` repair (b), the private median (A-5), without and (``pmedinf``) with the attacker;
- ``gdpinf`` global DP with the attacker (its noise cannot move: a check that the attack itself adds nothing there).

Unattacked metric privacy, global DP and vanilla are P5's committed runs (same seeds). All T-C numbers stand apart
from every passive gate (ROADMAP Section 2, item 7).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.dispersion_inflation.head run --workers 14
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.dispersion_inflation.head analyze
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
RUNS = HERE / "results" / "head_runs"
P5_RUNS = HERE.parents[1] / "cia_v3" / "formal_cia" / "results" / "runs"
CLIENTS, REPLICATES = 48, 32
LEVELS = (0.5, 1.0, 2.0, 4.0)
LAMBDA = 10.0
ARMS = ("mpinf", "mpalt", "mpclip", "mpclipinf", "pmed", "pmedinf", "gdpinf")
TARGETS = (0.843, 0.714)
WITHIN = 0.02


@dataclass(frozen=True)
class Job:
    arm: str
    level: float
    replicate: int

    @property
    def config(self) -> str:
        return f"{self.arm}-mu{self.level:g}"

    @property
    def path(self) -> Path:
        return RUNS / f"{self.config}_n{CLIENTS}_r{self.replicate:02d}.json"


def jobs() -> list[Job]:
    return [Job(a, lv, j) for a in ARMS for lv in LEVELS for j in range(REPLICATES)]


def attacker_client() -> int:
    from experiments.frozen_head import audit

    return min(set(range(CLIENTS)) - set(audit.panel(CLIENTS)["candidates"]))


@lru_cache(maxsize=8)
def median_parameters(level: float) -> dict:
    """Public: the median round-0 client distance on the tuning layout from the public-only head, bounds /10 and x3."""
    from experiments.frozen_head import formal_cia as fc, runner
    from experiments.frozen_head.fedavg import HeadConfig, layer_distance, local_update
    from metricdp_pytorch.private_metric_strategy import bit_noise_for_share

    chosen = fc.selection(CLIENTS, "mp", level)
    fed = runner.federation(CLIENTS, runner.TUNING_LAYOUT, fc.PUBLIC_SIZE, runner.TUNING_SUBSET)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=1.0, server_lr=chosen["server_lr"], noise_multiplier=0.0,
                        num_slots=CLIENTS)
    theta = fed["public"].theta
    d = [layer_distance(fed["head"], local_update(fed["head"], theta, x, y, config, np.random.default_rng([0, i])),
                        np.zeros_like(theta)) for i, (x, y) in enumerate(fed["train"])]
    q0 = float(np.median(d))
    z = fc.noise_multiplier("mp", level)
    return {"initial": q0, "minimum": q0 / 10, "maximum": 3 * q0, "bit_noise_std": bit_noise_for_share(z, 3 * q0),
            "target": 0.5, "learning_rate": 0.2}


def execute(job: Job) -> str:
    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, run

    if job.path.exists():
        return f"skip {job.config} r{job.replicate}"
    started = time.time()
    mechanism = "gdp" if job.arm == "gdpinf" else "mp"
    chosen = fc.selection(CLIENTS, mechanism, job.level)
    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    info = audit.panel(CLIENTS)
    member = fc.design()[:, job.replicate]
    included = {c for c, m in zip(info["candidates"], member) if m}
    active = [t for t in range(CLIENTS) if t not in info["candidates"] or t in included]
    clip = chosen["clip_multiplier"] * runner.base_clip(CLIENTS, chosen["local_epochs"], chosen["local_lr"],
                                                        fc.PUBLIC_SIZE)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"],
                        noise_multiplier=fc.noise_multiplier(mechanism, job.level), num_slots=len(active))
    client_seed, noise_seed, _ = fc.replicate_seeds(job.replicate)
    options: dict = {}
    if job.arm in ("mpinf", "mpalt", "mpclip", "mpclipinf"):
        options["calibration"] = "metric"
    if job.arm in ("pmed", "pmedinf"):
        options.update(calibration="private-median", median=median_parameters(job.level))
    if job.arm in ("mpclip", "mpclipinf"):
        options["distance_on_clipped"] = True
    if job.arm in ("mpinf", "mpalt", "mpclipinf", "pmedinf", "gdpinf"):
        options["adversary"] = {"client": attacker_client(), "lambda": LAMBDA,
                                "mode": "alternate" if job.arm == "mpalt" else "always",
                                "seed": int(np.random.SeedSequence([client_seed, 7]).generate_state(1)[0])}
    out = run(fed["head"], fed["public"].theta, fed["train"], config, client_seed=client_seed, noise_seed=noise_seed,
              active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True, **options)
    head = fed["head"]
    train_x, train_y = load_split_features("train")
    scale = audit._scale(CLIENTS, fc.PUBLIC_SIZE)
    thetas = [fed["public"].theta, *out["thetas"]]
    losses = [[head.loss_and_grad(t, scale(train_x[s]), train_y[s])[0] for t in thetas] for s in info["shadows"]]
    per_client = [head.accuracy(out["theta"], x, y) for x, y in fed["local_test"]]
    record = {"job": {"arm": job.arm, "level": job.level, "replicate": job.replicate}, "config_key": job.config,
              "candidates": list(info["candidates"]), "top5": list(info["top"]),
              "membership": member.astype(int).tolist(), "active": active, "config": config.as_dict(),
              "options": {k: v for k, v in options.items() if k != "adversary"},
              "adversary": options.get("adversary"), "shadow_losses": losses,
              "final_server_test": out["accuracy"]["server_test"][-1],
              "server_test_by_round": out["accuracy"]["server_test"],
              "per_client_local_test": {"min": float(np.min(per_client)), "median": float(np.median(per_client))},
              "noise_std": out["noise_std"], "noise_std_by_round": out.get("noise_std_by_round"),
              "distance_by_round": out.get("distance_by_round"), "quantile_by_round": out.get("quantile_by_round"),
              "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done {job.config} r{job.replicate} {record['final_server_test']:.3f} {record['seconds']}s"


# ---------------------------------------------------------------------------------------------- analysis

def load(config: str, root: Path = RUNS) -> dict:
    from experiments.cia.audit_attacks import calibrated_scores

    recs = sorted((json.loads(p.read_text()) for p in root.glob(f"{config}_n{CLIENTS}_r*.json")),
                  key=lambda r: r["job"]["replicate"])
    if len(recs) != REPLICATES:
        raise ValueError(f"{config}: {len(recs)} runs")
    member = np.array([r["membership"] for r in recs], dtype=bool).T
    losses = np.transpose(np.array([r["shadow_losses"] for r in recs], dtype=float), (1, 0, 2))[..., 1:]
    std = [np.mean(r["noise_std_by_round"]) if r.get("noise_std_by_round") else r.get("noise_std", 0.0) for r in recs]
    return {"scores": calibrated_scores(losses, member), "member": member,
            "accuracy": np.array([r["final_server_test"] for r in recs]), "mean_noise_std": float(np.mean(std)),
            "min_client": float(np.mean([r["per_client_local_test"]["min"] for r in recs]))}


def analyze() -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, _complementary_pairs, _jackknife_interval, pair_jackknife, roc_auc, tpr_at_fpr
    from experiments.frozen_head import formal_cia as fc

    published = round(float(roc_auc(load("gdp-mu2", P5_RUNS)["scores"].ravel(), load("gdp-mu2", P5_RUNS)["member"].ravel())), 3)
    if published != 0.639:
        raise SystemExit(f"P5 reproduction failed: {published}")
    data = {"vanilla": load("vanilla", P5_RUNS)}
    for lv in LEVELS:
        data[f"gdp-mu{lv:g}"] = load(f"gdp-mu{lv:g}", P5_RUNS)
        data[f"mp-mu{lv:g}"] = load(f"mp-mu{lv:g}", P5_RUNS)
        for a in ARMS:
            data[f"{a}-mu{lv:g}"] = load(f"{a}-mu{lv:g}")
    van = data["vanilla"]
    levels, outcome = {}, {}
    for c, d in data.items():
        iv = pair_jackknife(d["scores"], d["member"], roc_auc, level=GATE_LEVEL)
        levels[c] = {"accuracy": float(d["accuracy"].mean()), "min_client": d["min_client"],
                     "mean_noise_std": d["mean_noise_std"], "auc": [iv.estimate, iv.low, iv.high],
                     "tpr_1pct": tpr_at_fpr(d["scores"], d["member"], 0.01),
                     "tpr_5pct": tpr_at_fpr(d["scores"], d["member"], 0.05)}
    # Outcome rule: attacked AUC minus vanilla AUC (both on P5's design, the same replicate pairs).
    pairs = _complementary_pairs(van["member"])
    for c, d in data.items():
        if c in ("vanilla",) or c.startswith(("gdp-", "mp-")):
            continue
        est = roc_auc(d["scores"].ravel(), d["member"].ravel()) - roc_auc(van["scores"].ravel(), van["member"].ravel())
        vals = []
        for p in pairs:
            keep = np.setdiff1d(np.arange(REPLICATES), p)
            vals.append(roc_auc(d["scores"][:, keep].ravel(), d["member"][:, keep].ravel())
                        - roc_auc(van["scores"][:, keep].ravel(), van["member"][:, keep].ravel()))
        iv = _jackknife_interval(est, np.array(vals), GATE_LEVEL)
        removed = bool(iv.low >= -WITHIN)
        outcome[c] = {"auc_minus_vanilla": [iv.estimate, iv.low, iv.high], "configured_protection_removed": removed}

    def curve(prefix):
        return [fc.Point(data[f"{prefix}-mu{lv:g}"]["scores"], data[f"{prefix}-mu{lv:g}"]["member"],
                         data[f"{prefix}-mu{lv:g}"]["accuracy"]) for lv in LEVELS] + \
            [fc.Point(van["scores"], van["member"], van["accuracy"])]

    matched = {}
    for t in TARGETS:
        for a in ("mp", *ARMS):
            r = fc.matched(curve(a), curve("gdp"), t, resamples=500)
            g = r["gate"]
            m, f = r["mechanism_auc"], r["reference_auc"]
            matched[f"{t:.3f}|{a}-gdp"] = {"testability": r["testability"], "mechanism_auc": m, "reference_auc": f,
                                           **g, "dprime_ratio": (norm.ppf(m) / norm.ppf(f) if f == f and m == m
                                                                 and f >= 0.55 else None)}
    out = {"reproduced_p5_gdp_mu2_auc": published, "vanilla_auc": levels["vanilla"]["auc"], "levels": levels,
           "outcome_rule": outcome, "matched_vs_gdp": matched, "lambda": LAMBDA, "attacker_client": attacker_client(),
           "median_parameters": {f"{lv:g}": median_parameters(lv) for lv in LEVELS}}
    (HERE / "head_analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--workers", type=int, default=14)
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command == "run":
        RUNS.mkdir(parents=True, exist_ok=True)
        pending = [j for j in jobs() if not j.path.exists()]
        print(json.dumps({"jobs": len(jobs()), "pending": len(pending)}), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for message in pool.map(execute, pending, chunksize=4):
                print(message, flush=True)
    else:
        out = analyze()
        for c, v in out["levels"].items():
            print(f"{c:14s} acc {v['accuracy']:.3f} auc {v['auc'][0]:.3f} noise {v['mean_noise_std']:.4g}",
                  out["outcome_rule"].get(c, {}).get("configured_protection_removed", ""))
        for k, v in out["matched_vs_gdp"].items():
            print(k, v["testability"], round(v["estimate"], 3) if v["estimate"] == v["estimate"] else None,
                  [round(v["low"], 3), round(v["high"], 3)] if v["low"] == v["low"] else None)


if __name__ == "__main__":
    main()
