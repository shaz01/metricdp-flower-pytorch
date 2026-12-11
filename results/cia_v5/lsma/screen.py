"""Roadmap v5 S1: the LSMA frozen-head screen (``PROTOCOL.md`` in this folder).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma.screen tune --execute --workers 16
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma.screen select       # writes tuning.json
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma.screen run --execute --workers 16
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma.screen trigger      # accuracy-only extension check
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.lsma.screen analyze
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm

from metricdp_pytorch import lsma

from experiments.frozen_head import dataset as _dataset

HERE = Path(__file__).resolve().parent
# CIA v6 L1: the same screen on other panels (FROZEN_HEAD_DATASET); EuroSAT (S1) paths and arms are unchanged.
L1 = HERE.parents[1] / "cia_v6" / "lsma_fixed"
PANEL = _dataset.NAME
if PANEL == "eurosat":
    RUNS_DIR, TUNE_DIR = HERE / "results" / "runs", HERE / "results" / "tune"
    TUNING_JSON, ANALYSIS_JSON = HERE / "tuning.json", HERE / "analysis.json"
else:
    RUNS_DIR, TUNE_DIR = L1 / "results" / PANEL / "runs", L1 / "results" / PANEL / "tune"
    TUNING_JSON, ANALYSIS_JSON = L1 / f"tuning_{PANEL}.json", L1 / f"analysis_{PANEL}.json"
TARGETS_JSON = L1 / f"targets_{PANEL}.json"
P5_RUNS = HERE.parents[1] / "cia_v3" / "formal_cia" / "results" / "runs"
Q4_RUNS = HERE.parents[1] / "cia_v4" / "label_channel" / "results" / "runs"
CLIENTS, CLASSES, ROUNDS = 48, 10, 10
REPLICATES, BLOCK = 64, 32
BLOCK2_SEED = 2026120402
FREE = "free"
LEVELS = (0.5, 1.0, 2.0, 4.0)
EXTENSION_LEVELS = {"above": 8.0, "below": 0.25}
ARMS = ("gdp", "mp", "pn", "la", "ldpm", "lsma", "ctrl", "ig") if PANEL == "eurosat" else \
    ("gdp", "mp", "pn", "la", "lsma", "ctrl")  # L1: LDPM and the median filter were reported-only in S1
NO_FREE = ("mp",)
TARGETS_EUROSAT = (0.843, 0.714, 0.900)
IG_FACTOR = 1.5


def targets() -> tuple[float, ...]:
    """S1's targets on EuroSAT; on an L1 panel the mean final accuracy of global DP at ``mu`` 2 and 1 (``targets``
    command, from accuracy fields only, written before any attack score)."""
    if PANEL == "eurosat":
        return TARGETS_EUROSAT
    return tuple(json.loads(TARGETS_JSON.read_text())["targets"])

PURPOSE = {"histogram": 1, "subset": 2, "dm": 3, "rr": 4, "ldpm": 5, "counts": 6}
LOSS_TOLERANCE = 1e-4
ACCURACY_TOLERANCE = 1 / 1350 + 1e-12
PUBLISHED_PN_ROW = {"0.843": (-0.032, -0.079, 0.015), "0.714": (0.007, -0.028, 0.043)}
PUBLISHED_P5_GDP_MU2 = 0.639
VANILLA_THRESHOLD = 0.65
# Tuning (PROTOCOL.md Section 3).
TUNING_SEEDS = (0, 1)
TUNING_SETTINGS = (FREE, 1.0, 2.0, 4.0)
GRIDS = {
    "lsma1": [dict(k=1, local_lr=0.0, server_lr=s, clip_multiplier=c) for s in (1.0, 3.0, 10.0, 30.0, 100.0)
              for c in (0.5, 1.0)],
    "lsmak": [dict(k=k, local_lr=lr, server_lr=s, clip_multiplier=c) for k in (2, 8) for lr in (0.05, 0.2)
              for s in (1.0, 3.0, 10.0) for c in (0.5, 1.0)],
}
EXTRA_LEVELS: dict[str, tuple[float, ...]] = {}
# Post-gate diagnostic (reported, never gated): LSMA with exact holder counts (no count noise), same tuning as lsma.
DIAGNOSTIC_ARMS = ("lsmax",)  # declared extension, filled only by PROTOCOL.md Section 2's rule


# ---------------------------------------------------------------------------------------------- design and seeds

@lru_cache(maxsize=1)
def design() -> np.ndarray:
    from experiments.cia.inclusion import balanced_design
    from experiments.frozen_head import formal_cia as fc

    second = balanced_design(32, BLOCK, seed=BLOCK2_SEED)
    if any((second[:, 2 * p] == second[:, 2 * p + 1]).any() for p in range(BLOCK // 2)):
        raise RuntimeError("block 2 must have complementary pairs")
    return np.concatenate([fc.design(), second], axis=1)


def replicate_seeds(j: int) -> tuple[int, int]:
    from experiments.frozen_head import formal_cia as fc

    if j < BLOCK:
        client, noise, _ = fc.replicate_seeds(j)
        return client, noise
    client, noise, _ = (int(s) for s in np.random.SeedSequence([BLOCK2_SEED, j - BLOCK]).generate_state(3))
    return client, noise


def mechanism_rng(j: int, client: int, purpose: str) -> np.random.Generator:
    from experiments.frozen_head.formal_cia import P5_DESIGN_SEED

    base = (np.random.SeedSequence([P5_DESIGN_SEED, j, 4]) if j < BLOCK
            else np.random.SeedSequence([BLOCK2_SEED, j - BLOCK, 4]))
    return np.random.default_rng([int(base.generate_state(1)[0]), client, PURPOSE[purpose]])


def levels(arm: str) -> list:
    out = list(LEVELS) + list(EXTRA_LEVELS.get(arm, ()))
    out = sorted(out)
    return out if arm in NO_FREE else out + [FREE]


def config_key(arm: str, level) -> str:
    return f"{arm}-{FREE}" if level == FREE else f"{arm}-mu{level:g}"


def configs(arm: str) -> list[str]:
    return [config_key(arm, lv) for lv in levels(arm)]


def z_of(level) -> float:
    from experiments.frozen_head import formal_cia as fc

    return 0.0 if level == FREE else fc.noise_multiplier("gdp", float(level))


@dataclass(frozen=True)
class Job:
    arm: str
    level: float | str
    replicate: int

    @property
    def config(self) -> str:
        return config_key(self.arm, self.level)

    @property
    def name(self) -> str:
        return f"{self.config}_n{CLIENTS}_r{self.replicate:02d}"

    @property
    def path(self) -> Path:
        return RUNS_DIR / f"{self.name}.json"


def jobs() -> list[Job]:
    return [Job(a, lv, j) for a in ARMS for lv in levels(a) for j in range(REPLICATES)]


# ---------------------------------------------------------------------------------------------- LSMA training

def class_gradient(head, theta, x, y):
    return head.loss_and_grad(theta, x, y)[1]


def sliced_update(head, theta, x, y, k, local_lr, rng, batch=32):
    local = theta.copy()
    order = rng.permutation(len(y))
    position = 0
    for _ in range(k):
        if position >= len(order):
            order, position = rng.permutation(len(y)), 0
        b = order[position:position + batch]
        position += batch
        local -= local_lr * head.loss_and_grad(local, x[b], y[b])[1]
    return local - theta


def contribution(head, theta, x, y, variant, params, rng):
    if variant == "lsma1":
        return -class_gradient(head, theta, x, y)
    return sliced_update(head, theta, x, y, params["k"], params["local_lr"], rng)


def holders_of(clients, active) -> dict[int, list[int]]:
    return {i: [c for c in range(CLASSES) if int(np.sum(clients[i][1] == c)) >= lsma.HOLDER_THRESHOLD] for i in active}


def lsma_train(head, init, clients, active, *, variant, params, clip, z, client_seed, noise_seed, count_rng,
               control: bool, evaluate=None, record_thetas=False, count_noise=lsma.COUNT_NOISE):
    """LSMA (``control=False``) or the arm-5 control (class sums over the fixed slot count ``len(active)``)."""
    holders = holders_of(clients, active)
    matrix = np.array([[c in holders[i] for c in range(CLASSES)] for i in active], dtype=bool)
    released = lsma.release_counts(matrix, count_rng, noise=count_noise)
    noise_rng = np.random.default_rng(noise_seed)
    theta = np.asarray(init, dtype=float).copy()
    history = {name: [] for name in (evaluate or {})}
    thetas, clipped = [], []
    for t in range(ROUNDS):
        contributions: dict[int, list[np.ndarray]] = {}
        norms = []
        for i in active:
            x, y = clients[i]
            for c in holders[i]:
                mask = y == c
                u = contribution(head, theta, x[mask], y[mask], variant, params,
                                 np.random.default_rng([client_seed, i, t, c]))
                norms.append(float(np.linalg.norm(u)))
                contributions.setdefault(c, []).append(u)
        update = lsma.aggregate(contributions, released, clip_bound=clip, noise_multiplier=z, rng=noise_rng,
                                size=head.size, denominator=float(len(active)) if control else None)
        theta = theta + params["server_lr"] * update
        clipped.append(float(np.mean(np.array(norms) > clip)) if norms else float("nan"))
        if record_thetas:
            thetas.append(theta.copy())
        for name, (fx, fy) in (evaluate or {}).items():
            history[name].append(head.accuracy(theta, fx, fy))
    return {"theta": theta, "thetas": thetas, "accuracy": history, "released_counts": released.tolist(),
            "true_counts": matrix.sum(axis=0).tolist(), "clipped_fraction": clipped,
            "holders_per_client": [len(holders[i]) for i in active]}


@lru_cache(maxsize=16)
def lsma_base_clip(variant: str, k: int, local_lr: float) -> float:
    """Median round-0 per-class contribution norm on the tuning layout from the public-only head (public)."""
    from experiments.frozen_head import formal_cia as fc, runner

    fed = runner.federation(CLIENTS, runner.TUNING_LAYOUT, fc.PUBLIC_SIZE, runner.TUNING_SUBSET)
    head, theta = fed["head"], fed["public"].theta
    params = {"k": k, "local_lr": local_lr}
    norms = []
    holders = holders_of(fed["train"], range(CLIENTS))
    for i in range(CLIENTS):
        x, y = fed["train"][i]
        for c in holders[i]:
            mask = y == c
            norms.append(np.linalg.norm(contribution(head, theta, x[mask], y[mask], variant, params,
                                                     np.random.default_rng([0, i, 0, c]))))
    return float(np.median(norms))


# ---------------------------------------------------------------------------------------------- tuning

@dataclass(frozen=True)
class TuneJob:
    arm: str  # lsma | ctrl
    variant: str
    setting: float | str
    point: int
    seed: int

    @property
    def params(self) -> dict:
        return GRIDS[self.variant][self.point]

    @property
    def name(self) -> str:
        s = FREE if self.setting == FREE else f"mu{self.setting:g}"
        return f"{self.arm}_{self.variant}_{s}_p{self.point:02d}_s{self.seed}"

    @property
    def path(self) -> Path:
        return TUNE_DIR / f"{self.name}.json"


def tune_jobs() -> list[TuneJob]:
    return [TuneJob(a, v, s, p, seed) for a in ("lsma", "ctrl") for v in GRIDS for s in TUNING_SETTINGS
            for p in range(len(GRIDS[v])) for seed in TUNING_SEEDS]


def execute_tune(job: TuneJob) -> str:
    from experiments.frozen_head import formal_cia as fc, runner

    if job.path.exists():
        return f"skip {job.name}"
    started = time.time()
    fed = runner.federation(CLIENTS, runner.TUNING_LAYOUT, fc.PUBLIC_SIZE, runner.TUNING_SUBSET)
    p = job.params
    clip = p["clip_multiplier"] * lsma_base_clip(job.variant, p["k"], p["local_lr"])
    out = lsma_train(fed["head"], fed["public"].theta, fed["train"], list(range(CLIENTS)), variant=job.variant,
                     params=p, clip=clip, z=z_of(job.setting), client_seed=1000 + job.seed,
                     noise_seed=2000 + job.seed, count_rng=np.random.default_rng([3000 + job.seed, 6]),
                     control=job.arm == "ctrl", evaluate={"pooled_local_test": fed["pooled_local_test"],
                                                          "server_test": fed["server_test"]})
    record = {"job": {"arm": job.arm, "variant": job.variant, "setting": job.setting, "point": job.point,
                      "seed": job.seed, **p}, "clip": clip,
              "final_pooled_local_test": out["accuracy"]["pooled_local_test"][-1],
              "final_server_test": out["accuracy"]["server_test"][-1],
              "clipped_fraction": out["clipped_fraction"], "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done {job.name} {record['final_pooled_local_test']:.3f} {record['seconds']}s"


def select() -> dict:
    """PROTOCOL.md Section 3: per arm, variant and setting the best grid point; the variant by mean best accuracy."""
    records = [json.loads(p.read_text()) for p in sorted(TUNE_DIR.glob("*.json"))]
    expected = len(tune_jobs())
    if len(records) != expected:
        raise ValueError(f"tuning incomplete: {len(records)} of {expected}")
    best: dict = {}
    for arm in ("lsma", "ctrl"):
        for variant in GRIDS:
            for setting in TUNING_SETTINGS:
                scores = {}
                for r in records:
                    j = r["job"]
                    if (j["arm"], j["variant"], j["setting"]) == (arm, variant, setting):
                        scores.setdefault(j["point"], []).append(r["final_pooled_local_test"])
                # runner.select's tie order: smaller server step, fewer steps, smaller local lr, smaller clip
                def key(point):
                    g = GRIDS[variant][point]
                    return (-np.mean(scores[point]), g["server_lr"], g["k"], g["local_lr"], g["clip_multiplier"])
                point = min(scores, key=key)
                best[(arm, variant, setting)] = {"point": point, "score": float(np.mean(scores[point])),
                                                 **GRIDS[variant][point]}
    mean = {v: float(np.mean([best[("lsma", v, s)]["score"] for s in TUNING_SETTINGS])) for v in GRIDS}
    variant = max(GRIDS, key=lambda v: (mean[v], v == "lsma1"))
    chosen = {arm: {str(s): {**best[(arm, variant, s)],
                             "clip": best[(arm, variant, s)]["clip_multiplier"]
                             * lsma_base_clip(variant, best[(arm, variant, s)]["k"], best[(arm, variant, s)]["local_lr"])}
                    for s in TUNING_SETTINGS} for arm in ("lsma", "ctrl")}
    out = {"variant": variant, "mean_best_accuracy": mean, "chosen": chosen,
           "all_best": {f"{a}|{v}|{s}": b for (a, v, s), b in best.items()}}
    TUNING_JSON.write_text(json.dumps(out, indent=1) + "\n")
    return out


def tuned(arm: str, level) -> tuple[str, dict]:
    data = json.loads(TUNING_JSON.read_text())
    key = FREE if level == FREE else str(max(float(level), 1.0) if float(level) <= 4.0 else 4.0)
    return data["variant"], data["chosen"][arm][key]


# ---------------------------------------------------------------------------------------------- one screen run

def ig_train(head, init, clients, active, config, client_seed, noise_seed, evaluate):
    from experiments.frozen_head.fedavg import clip_update, local_update

    noise_rng = np.random.default_rng(noise_seed)
    std = config.noise_multiplier * config.clip / config.num_slots
    theta = np.asarray(init, dtype=float).copy()
    thetas, accuracy, scaled = [], [], []
    for t in range(config.rounds):
        updates = []
        for k in active:
            x, y = clients[k]
            u = local_update(head, theta, x, y, config, np.random.default_rng([client_seed, k, t]))
            updates.append(clip_update(u, config.clip))
        updates = np.stack(updates)
        bound = IG_FACTOR * float(np.linalg.norm(np.median(updates, axis=0)))
        norms = np.linalg.norm(updates, axis=1)
        factor = np.minimum(1.0, bound / np.maximum(norms, 1e-12))
        scaled.append(float(np.mean(factor < 1)))
        total = (updates * factor[:, None]).sum(axis=0)
        noise = noise_rng.normal(0.0, std, head.size) if std > 0 else np.zeros(head.size)
        theta = theta + config.server_lr * (total / config.num_slots + noise)
        thetas.append(theta.copy())
        accuracy.append(head.accuracy(theta, *evaluate))
    return thetas, accuracy, {"scaled_fraction": scaled}


def execute(job: Job) -> str:
    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, clip_update, run
    from results.cia_v4.label_channel import screen as q4
    from results.cia_v5.attackers.head_runs import class_counts, observe, probe_features

    if job.path.exists():
        return f"skip {job.name}"
    started = time.time()
    free = job.level == FREE
    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    info = audit.panel(CLIENTS)
    member = design()[:, job.replicate]
    included = {c for c, m in zip(info["candidates"], member) if m}
    active = [t for t in range(CLIENTS) if t not in info["candidates"] or t in included]
    client_seed, noise_seed = replicate_seeds(job.replicate)
    head = fed["head"]
    clients = list(fed["train"])
    stats: dict = {}
    arm, z = job.arm, z_of(job.level)
    if arm in ("lsma", "ctrl", "lsmax"):
        variant, chosen = tuned("ctrl" if arm == "ctrl" else "lsma", job.level)
        out = lsma_train(head, fed["public"].theta, clients, active, variant=variant, params=chosen,
                         clip=chosen["clip"], z=z, client_seed=client_seed, noise_seed=noise_seed,
                         count_rng=mechanism_rng(job.replicate, 0, "counts"), control=arm == "ctrl",
                         evaluate={"server_test": fed["server_test"]}, record_thetas=True,
                         count_noise=0.0 if arm == "lsmax" else lsma.COUNT_NOISE)
        thetas, accuracy = out["thetas"], out["accuracy"]["server_test"]
        stats = {k: out[k] for k in ("released_counts", "true_counts", "clipped_fraction", "holders_per_client")}
        stats["mu_lsma_worst_case"] = lsma.lsma_mu(CLASSES, z, ROUNDS)
        config_record = {"variant": variant, **chosen, "noise_multiplier": z, "num_slots": len(active)}
    else:
        chosen = fc.selection(CLIENTS, "vanilla" if free else ("mp" if arm == "mp" else "gdp"),
                              0.0 if free else float(job.level))
        clip = chosen["clip_multiplier"] * runner.base_clip(CLIENTS, chosen["local_epochs"], chosen["local_lr"],
                                                            fc.PUBLIC_SIZE)
        config = HeadConfig(rounds=ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                            batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"],
                            noise_multiplier=(fc.noise_multiplier("mp", float(job.level)) if arm == "mp" else z),
                            num_slots=len(active))
        config_record = config.as_dict()
        if arm == "pn":
            per = []
            for k in active:
                x, y = clients[k]
                subset, s = q4.pn_subset(y, mechanism_rng(job.replicate, k, "histogram"),
                                         mechanism_rng(job.replicate, k, "subset"))
                clients[k] = (x[subset], y[subset])
                per.append({"client": k, **s})
            stats["clients"] = per
        if arm in ("gdp", "mp", "pn"):
            options = {"calibration": "metric"} if arm == "mp" else {}
            out = run(head, fed["public"].theta, clients, config, client_seed=client_seed, noise_seed=noise_seed,
                      active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True, **options)
            thetas, accuracy = list(out["thetas"]), out["accuracy"]["server_test"]
            if arm == "mp":
                stats["noise_std_by_round"] = out.get("noise_std_by_round")
        elif arm == "ig":
            thetas, accuracy, stats = ig_train(head, fed["public"].theta, clients, active, config, client_seed,
                                               noise_seed, fed["server_test"])
        else:  # la, ldpm: Q4's loop
            if arm == "ldpm":
                test_x_, test_y_ = load_split_features("test")
                px = audit._scale(CLIENTS, fc.PUBLIC_SIZE)(test_x_[fed["public_indices"]])
                py = test_y_[fed["public_indices"]]
                clip_l = float(np.median(q4.row_norms(head, fed["public"].theta, px, py)))
                iterations = math.ceil(config.local_epochs / q4.LDPM_Q)
                sigma_l = q4.ldpm_sigma(q4.gamma_star(), ROUNDS * iterations)
                stats.update({"clip_l": clip_l, "sigma_l": sigma_l, "iterations_per_round": iterations})
            noise_rng = np.random.default_rng(noise_seed)
            std = config.noise_multiplier * config.clip / config.num_slots
            theta = np.asarray(fed["public"].theta, dtype=float).copy()
            thetas, accuracy = [], []
            ldpm_rngs = {k: mechanism_rng(job.replicate, k, "ldpm") for k in active}
            for t in range(ROUNDS):
                total = np.zeros(head.size)
                for k in active:
                    x, y = clients[k]
                    rng = np.random.default_rng([client_seed, k, t])
                    if arm == "la":
                        prior = (np.bincount(y, minlength=CLASSES) + 1) / (len(y) + CLASSES)
                        update = q4.la_update(head, theta, x, y, config, rng, q4.LA_TAU * np.log(prior))
                    else:
                        update = q4.ldpm_update(head, theta, x, y, config, ldpm_rngs[k], stats["clip_l"],
                                                stats["sigma_l"], stats["iterations_per_round"])
                    total += clip_update(update, config.clip)
                noise = noise_rng.normal(0.0, std, head.size) if std > 0 else np.zeros(head.size)
                theta = theta + config.server_lr * (total / config.num_slots + noise)
                thetas.append(theta.copy())
                accuracy.append(head.accuracy(theta, *fed["server_test"]))
    train_x, train_y = load_split_features("train")
    test_x, test_y = load_split_features("test")
    scale = audit._scale(CLIENTS, fc.PUBLIC_SIZE)
    all_thetas = [fed["public"].theta, *thetas]
    observed = observe(head, all_thetas, scale, train_x, train_y, info["shadows"], probe_features(fed, fc.PUBLIC_SIZE),
                       fed["server_test"])
    sets = q4.surrogate_sets(info, train_y, test_y, fed["public_indices"])

    def losses(indices, features, labels):
        return [[head.loss_and_grad(th, scale(features[i]), labels[i])[0] for th in all_thetas] for i in indices]

    final = thetas[-1]
    per_client = [head.accuracy(final, x, y) for x, y in fed["local_test"]]
    record = {"job": {"arm": arm, "level": job.level, "clients": CLIENTS, "replicate": job.replicate},
              "name": job.name, "config_key": job.config, "block": 1 if job.replicate < BLOCK else 2,
              "candidates": list(info["candidates"]), "top5": list(info["top"]),
              "membership": member.astype(int).tolist(), "active": active, "active_count": len(active),
              "config": config_record, "client_seed": client_seed, "noise_seed": noise_seed, **observed,
              "presence_losses": losses(sets["presence"], test_x, test_y),
              "labelmix_losses": losses(sets["labelmix"], test_x, test_y),
              "shadow_class_counts": class_counts(info["shadows"], train_y).tolist(),
              "loss_rounds": list(range(ROUNDS + 1)), "server_test_by_round": accuracy,
              "final_server_test": accuracy[-1],
              "per_client_local_test": {"min": float(np.min(per_client)), "p10": float(np.quantile(per_client, 0.1)),
                                        "median": float(np.median(per_client))},
              "sampled_by_round": None, "mechanism_stats": stats, "seconds": None}
    record["seconds"] = round(time.time() - started, 2)
    runner._atomic_json(job.path, record)
    return f"done {job.name} {record['final_server_test']:.3f} {record['seconds']}s"


def _run(fn, items, workers):
    if not items:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for message in pool.map(fn, items, chunksize=4):
            print(message, flush=True)


# ---------------------------------------------------------------------------------------------- analysis

def load_records(config: str) -> list[dict]:
    records = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob(f"{config}_n{CLIENTS}_r*.json"))]
    if sorted(r["job"]["replicate"] for r in records) != list(range(REPLICATES)):
        raise ValueError(f"{config}: incomplete ({len(records)} runs)")
    return sorted(records, key=lambda r: r["job"]["replicate"])


def trigger() -> dict:
    """PROTOCOL.md Section 2's declared extension, from accuracies only."""
    from experiments.cia.audit_attacks import _complementary_pairs

    member = design()
    subsets = [np.arange(REPLICATES)] + [np.setdiff1d(np.arange(REPLICATES), p) for p in _complementary_pairs(member)]
    out = {}
    for arm in ("lsma", "ctrl"):
        acc = {c: np.array([r["final_server_test"] for r in load_records(c)]) for c in configs(arm)}
        ranges = [(min(a[s].mean() for a in acc.values()), max(a[s].mean() for a in acc.values())) for s in subsets]
        low, high = max(r[0] for r in ranges), min(r[1] for r in ranges)
        need = {t: ("below" if t < low else "above" if t > high else None) for t in targets()}
        out[arm] = {"levels": {c: float(a.mean()) for c, a in acc.items()}, "inside_all_subsets": [low, high],
                    "extension": sorted({v for v in need.values() if v}), "per_target": need}
    return out


def arrays(records: list[dict]) -> dict:
    from results.cia_v5.attackers.analyze import head_arrays

    a = head_arrays(records)
    a["labelmix"] = np.transpose(np.array([r["labelmix_losses"] for r in records], dtype=float), (1, 0, 2))[..., 1:]
    a["per_class_accuracy"] = np.array([r["final_per_class_accuracy"] for r in records])
    return a


@lru_cache(maxsize=1)
def _class_totals() -> np.ndarray:
    from results.cia_v5.attackers.analyze import class_totals

    return class_totals()


def attack_scores(a: dict) -> dict[str, np.ndarray]:
    from experiments.cia.audit_attacks import (
        calibrated_scores, class_resolved_summary, class_share_weights, sample_size_feature,
    )

    member = a["member"]
    w = class_share_weights(a["counts"], _class_totals())
    return {"2a_class_resolved": calibrated_scores(class_resolved_summary(a["per_class"], w), member),
            "2b_label_mix": calibrated_scores(a["labelmix"], member),
            "2c_sample_size": calibrated_scores(sample_size_feature(a["probe"], w), member),
            "2d_standard": calibrated_scores(a["pooled"], member)}


def dprime(auc: float) -> float:
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


def reproduction_check(data) -> dict:
    """PROTOCOL.md Section 6 on block 1."""
    from experiments.cia.audit_attacks import calibrated_scores, roc_auc
    from experiments.frozen_head import formal_cia as fc

    out, worst, bad = {}, 0.0, []
    sources = {"gdp": (P5_RUNS, lambda c: "vanilla" if c.endswith(FREE) else c), "mp": (P5_RUNS, lambda c: c),
               "pn": (Q4_RUNS, lambda c: c), "la": (Q4_RUNS, lambda c: c), "ldpm": (Q4_RUNS, lambda c: c)}
    for arm, (root, rename) in sources.items():
        for config in configs(arm):
            if config.endswith(tuple(f"mu{x:g}" for x in EXTENSION_LEVELS.values())):
                continue
            for j in range(BLOCK):
                mine = json.loads((RUNS_DIR / f"{config}_n{CLIENTS}_r{j:02d}.json").read_text())
                ref = json.loads((root / f"{rename(config)}_n{CLIENTS}_r{j:02d}.json").read_text())
                diff = float(np.max(np.abs(np.array(mine["shadow_losses"]) - np.array(ref["shadow_losses"]))))
                gap = abs(mine["final_server_test"] - ref["final_server_test"])
                worst = max(worst, diff)
                if diff > LOSS_TOLERANCE or gap > ACCURACY_TOLERANCE:
                    bad.append({"run": mine["name"], "loss_diff": diff, "gap": gap})
    out["runs_failing"] = bad
    out["max_shadow_loss_diff"] = worst
    b1 = np.arange(BLOCK)

    def point(config):
        a = data[config]
        s = calibrated_scores(a["pooled"][:, b1], a["member"][:, b1])
        return fc.Point(s, a["member"][:, b1], a["accuracy"][b1])

    auc = round(float(roc_auc(point("gdp-mu2").scores, point("gdp-mu2").membership)), 3)
    out["p5_gdp_mu2_auc"] = {"got": auc, "published": PUBLISHED_P5_GDP_MU2}
    row = {}
    for t in ("0.843", "0.714"):
        g = fc.matched([point(c) for c in configs("pn") if "mu8" not in c and "mu0.25" not in c],
                       [point(c) for c in configs("gdp") if "mu8" not in c and "mu0.25" not in c], float(t))["gate"]
        row[t] = tuple(round(float(g[k]), 3) for k in ("estimate", "low", "high"))
    out["q4_pn_row"] = {"got": row, "published": PUBLISHED_PN_ROW}
    out["passed"] = (not bad and auc == PUBLISHED_P5_GDP_MU2
                     and all(tuple(row[t]) == PUBLISHED_PN_ROW[t] for t in row))
    return out


def analyze() -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, roc_auc, tpr_at_fpr
    from experiments.frozen_head import formal_cia as fc

    data = {c: arrays(load_records(c)) for arm in ARMS for c in configs(arm)}
    if PANEL == "eurosat":
        check = reproduction_check(data)
    else:  # L1: the refactored pipeline's reproduction of S1's published numbers (``reproduce`` command)
        check = json.loads((L1 / "reproduction_eurosat.json").read_text())
    if not check["passed"]:
        ANALYSIS_JSON.write_text(json.dumps({"reproduction": check}, indent=1, default=float) + "\n")
        raise SystemExit(f"reproduction check failed: {json.dumps(check, default=float)[:2000]}")
    scores = {c: attack_scores(a) for c, a in data.items()}
    attackers = list(next(iter(scores.values())))
    info_top = data["gdp-free"]["top5"]
    vanilla = float(roc_auc(scores["gdp-free"]["2d_standard"], data["gdp-free"]["member"]))
    levels = {}
    for c, a in data.items():
        entry = {"accuracy": float(a["accuracy"].mean()), "min_client": float(a["min_client"].mean()),
                 "per_class_accuracy": a["per_class_accuracy"].mean(axis=0).tolist()}
        for k in attackers:
            iv = pair_jackknife(scores[c][k], a["member"], roc_auc, level=GATE_LEVEL)
            top = pair_jackknife(scores[c][k][info_top], a["member"][info_top], roc_auc, level=GATE_LEVEL)
            entry[k] = {"auc": [iv.estimate, iv.low, iv.high], "auc_top5": [top.estimate, top.low, top.high],
                        "tpr_1pct": tpr_at_fpr(scores[c][k], a["member"], 0.01),
                        "tpr_5pct": tpr_at_fpr(scores[c][k], a["member"], 0.05)}
        levels[c] = entry

    def curve(arm, attacker, reps=None, rows=None):
        out = []
        for c in configs(arm):
            a, s = data[c], scores[c][attacker]
            r = np.arange(REPLICATES) if reps is None else reps
            k = np.arange(s.shape[0]) if rows is None else rows
            out.append(fc.Point(s[np.ix_(k, r)], a["member"][np.ix_(k, r)], a["accuracy"][r]))
        return out

    def lowest(arm, target):
        pts = sorted((levels[c]["accuracy"], levels[c]["min_client"]) for c in configs(arm))
        acc, low = np.array(pts).T
        return float(np.interp(target, acc, low)) if acc[0] <= target <= acc[-1] else None

    def compare(a, b, target, attacker, reps=None, rows=None):
        r = fc.matched(curve(a, attacker, reps, rows), curve(b, attacker, reps, rows), target)
        m, ref = r["mechanism_auc"], r["reference_auc"]
        r["dprime_ratio"] = dprime(m) / dprime(ref) if (not math.isnan(m) and not math.isnan(ref) and ref >= 0.55) \
            else None
        r["lowest_client"] = {a: lowest(a, target), b: lowest(b, target)}
        return r

    def gate_at(target, reps=None):
        lsma_auc = {k: fc.curve_at(curve("lsma", k, reps), target) for k in attackers}
        finite = {k: v for k, v in lsma_auc.items() if not math.isnan(v)}
        if not finite:
            return {"testable": False, "reason": "LSMA curve does not reach the target", "lsma_auc": lsma_auc}
        strongest = max(finite, key=finite.get)
        comps = {f"lsma-{b}": compare("lsma", b, target, strongest, reps) for b in ("gdp", "mp", "pn", "ctrl")}
        testable = all(c["testability"] == "testable" for c in comps.values())
        result = {"strongest_attacker": strongest, "lsma_auc_by_attacker": lsma_auc, "comparisons": comps,
                  "testable": testable}
        if testable:
            g = {k: v["gate"] for k, v in comps.items()}
            c1 = g["lsma-gdp"]["estimate"] <= -0.05 and g["lsma-gdp"]["high"] < 0
            c2 = g["lsma-mp"]["estimate"] <= -0.05 and g["lsma-mp"]["high"] < 0
            c3 = g["lsma-pn"]["estimate"] <= -0.03
            c4 = g["lsma-ctrl"]["estimate"] <= -0.03
            result.update({"below_gdp": c1, "below_mp": c2, "below_pn": c3, "below_ctrl": c4,
                           "pass": c1 and c2 and c3 and c4})
        else:
            result["pass"] = False
        return result

    def decide(gates):
        if vanilla < VANILLA_THRESHOLD:
            return "attacker blind"
        if any(g["pass"] for g in gates.values()):
            return "pass"
        if not any(g["testable"] for g in gates.values()):
            return "not testable"
        return "fail"

    gate = {f"{t:.3f}": gate_at(t) for t in targets()}
    gate_block1 = {f"{t:.3f}": gate_at(t, np.arange(BLOCK)) for t in targets()}
    outcome, outcome_block1 = decide(gate), decide(gate_block1)
    testable_targets = [t for t, g in gate.items() if g["testable"]]
    kill_pn = bool(testable_targets) and all(not gate[t]["below_pn"] for t in testable_targets)
    reported = {}
    rare = rare_class_targets()
    for t in targets():
        key = f"{t:.3f}"
        reported[key] = {}
        for k in attackers:
            for a, b in (("lsma", "gdp"), ("lsma", "mp"), ("lsma", "pn"), ("lsma", "ctrl"), ("lsma", "la"),
                         ("ctrl", "gdp"), ("pn", "gdp"), ("la", "gdp"), ("ldpm", "gdp"), ("ig", "gdp"), ("mp", "gdp")):
                if a in ARMS and b in ARMS:
                    reported[key][f"{a}-{b}|{k}"] = compare(a, b, t, k)
            reported[key][f"lsma-gdp top5|{k}"] = compare("lsma", "gdp", t, k, rows=np.flatnonzero(info_top))
            if len(rare["rare_class_rows"]) >= 2:  # the rare-class row, never folded into the mean (ROADMAP Section 2)
                for b in ("gdp", "mp", "pn", "ctrl"):
                    reported[key][f"lsma-{b} rare|{k}"] = compare("lsma", b, t, k, rows=np.array(rare["rare_class_rows"]))
    mu = {}
    for c in configs("lsma"):
        lv = c.split("-")[1]
        z = 0.0 if lv == FREE else z_of(float(lv[2:]))
        mu[c] = {"z": z, "mu_lsma_worst": lsma.lsma_mu(CLASSES, z, ROUNDS),
                 "mu_gdp_same_z": (math.sqrt(ROUNDS) / z) if z > 0 else math.inf}
    out = {"reproduction": check, "vanilla_check": {"auc": vanilla, "threshold": VANILLA_THRESHOLD},
           "outcome": outcome, "outcome_block1_R32": outcome_block1,
           "readings_agree": (outcome == "pass") == (outcome_block1 == "pass"),
           "kill_lsma_within_0.03_of_pn": kill_pn,
           "rare_class_targets": rare_class_targets(), "gate": gate, "gate_block1_R32": gate_block1,
           "levels": levels, "reported": reported, "formal_mu": mu}
    ANALYSIS_JSON.write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


def rare_class_targets() -> dict:
    from experiments.frozen_head import audit, formal_cia as fc, runner

    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    counts = np.array([np.bincount(y, minlength=CLASSES) for _, y in fed["train"]])  # holders: at least s records
    holders = (counts >= lsma.HOLDER_THRESHOLD).sum(axis=0)
    info = audit.panel(CLIENTS)
    rare = [int(c) for c in info["candidates"] if ((counts[c] >= lsma.HOLDER_THRESHOLD) & (holders <= 3)).any()]
    rows = [i for i, c in enumerate(info["candidates"]) if int(c) in rare]
    return {"holders_per_class": holders.tolist(), "rare_class_candidates": rare, "rare_class_rows": rows}


def write_targets() -> dict:
    """L1: the panel's two targets, global DP's mean final accuracy at ``mu`` 2 and 1, from accuracy fields only."""
    acc = {c: float(np.mean([r["final_server_test"] for r in load_records(c)])) for c in ("gdp-mu2", "gdp-mu1")}
    out = {"panel": PANEL, "targets": [round(acc["gdp-mu2"], 3), round(acc["gdp-mu1"], 3)], "gdp_accuracy": acc,
           "note": "computed from final_server_test only, before any attack score"}
    TARGETS_JSON.write_text(json.dumps(out, indent=1) + "\n")
    return out


def baseline_tune_jobs() -> list:
    """L1: the global DP / FedAvg hyperparameter grid of P5's Part A at 20 public images, 48 clients, 10 rounds."""
    from experiments.frozen_head import runner

    return [runner.Job("tune_public", CLIENTS, ROUNDS, mu, e, lr, slr, c, seed, 20, runner.TUNING_SUBSET)
            for mu, e, lr, slr, c, seed in itertools.product(
                (runner.NO_NOISE, 1.0, 2.0, 4.0), runner.LOCAL_EPOCHS, runner.LOCAL_LRS, runner.SERVER_LRS,
                runner.CLIP_MULTIPLIERS, runner.TUNING_SEEDS)]


def reproduce(workers: int) -> dict:
    """L1's reproduction (PROTOCOL.md Section 6): S1's committed EuroSAT runs reproduce P5's 0.639 and Q4's PN row
    through this (dataset-aware) code, and fresh runs of the refactored pipeline match S1's committed block-1 runs."""
    global RUNS_DIR
    import tempfile

    if PANEL != "eurosat":
        raise SystemExit("run `reproduce` with FROZEN_HEAD_DATASET=eurosat")
    data = {c: arrays(load_records(c)) for arm in ARMS for c in configs(arm)}
    check = reproduction_check(data)
    committed, scratch = RUNS_DIR, Path(tempfile.mkdtemp(prefix="l1_regress_"))
    RUNS_DIR = scratch
    try:
        probe = [Job(a, 2.0, j) for a in ("gdp", "mp", "pn", "la", "lsma", "ctrl") for j in range(4)]
        _run(execute, probe, workers)
        worst, gap = 0.0, 0.0
        for job in probe:
            mine = json.loads((scratch / job.path.name).read_text())
            ref = json.loads((committed / job.path.name).read_text())
            worst = max(worst, float(np.max(np.abs(np.array(mine["shadow_losses"]) - np.array(ref["shadow_losses"])))))
            gap = max(gap, abs(mine["final_server_test"] - ref["final_server_test"]))
    finally:
        RUNS_DIR = committed
    check["regression"] = {"runs": len(probe), "max_shadow_loss_diff": worst, "max_accuracy_gap": gap,
                           "passed": worst <= LOSS_TOLERANCE and gap <= ACCURACY_TOLERANCE}
    check["passed"] = bool(check["passed"] and check["regression"]["passed"])
    (L1 / "reproduction_eurosat.json").write_text(json.dumps(check, indent=1, default=float) + "\n")
    return check


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "run"):
        p = sub.add_parser(name)
        p.add_argument("--execute", action="store_true")
        p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("diagnostic-run")
    p.add_argument("--workers", type=int, default=16)
    for name in ("select", "trigger", "analyze", "targets"):
        sub.add_parser(name)
    p = sub.add_parser("baseline-tune")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("reproduce")
    p.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "tune":
        pending = [j for j in tune_jobs() if not j.path.exists()]
        print(json.dumps({"tune_jobs": len(tune_jobs()), "pending": len(pending)}), flush=True)
        if args.execute:
            TUNE_DIR.mkdir(parents=True, exist_ok=True)
            _run(execute_tune, pending, args.workers)
    elif args.command == "select":
        out = select()
        print(json.dumps({"variant": out["variant"], "mean_best_accuracy": out["mean_best_accuracy"],
                          "chosen": out["chosen"]}, indent=1))
    elif args.command == "run":
        pending = [j for j in jobs() if not j.path.exists()]
        print(json.dumps({"jobs": len(jobs()), "pending": len(pending)}), flush=True)
        if args.execute:
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            _run(execute, pending, args.workers)
    elif args.command == "diagnostic-run":
        pending = [Job(a, lv, j) for a in DIAGNOSTIC_ARMS for lv in levels(a) for j in range(REPLICATES)
                   if not Job(a, lv, j).path.exists()]
        print(json.dumps({"diagnostic_pending": len(pending)}), flush=True)
        _run(execute, pending, args.workers)
    elif args.command == "targets":
        print(json.dumps(write_targets(), indent=1))
    elif args.command == "baseline-tune":
        from experiments.frozen_head import runner

        jobs_ = baseline_tune_jobs()
        pending = [j for j in jobs_ if not j.path.exists()]
        print(json.dumps({"baseline_tune_jobs": len(jobs_), "pending": len(pending)}), flush=True)
        if args.execute:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=runner._worker_init) as pool:
                for n, message in enumerate(pool.map(runner.execute, pending, chunksize=4), start=1):
                    if n % 25 == 0 or n == len(pending):
                        print(f"[{n}/{len(pending)}] {message}", flush=True)
    elif args.command == "reproduce":
        print(json.dumps(reproduce(args.workers), indent=1, default=float))
    elif args.command == "trigger":
        print(json.dumps(trigger(), indent=1))
    else:
        out = analyze()
        print(json.dumps({"outcome": out["outcome"], "outcome_block1_R32": out["outcome_block1_R32"],
                          "vanilla": out["vanilla_check"], "kill_pn": out["kill_lsma_within_0.03_of_pn"],
                          "accuracy": {k: round(v["accuracy"], 3) for k, v in out["levels"].items()}},
                         indent=1, default=float))


if __name__ == "__main__":
    main()
