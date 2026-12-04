"""Roadmap v4 Q4: the label-channel head screen (``PROTOCOL.md`` in this folder).

P5's frozen-head regime with server-side global DP and six local-training arms: global DP (reference), the
prior-neutral update (PN), data minimization (DM), LDPM's Algorithm 1, RR-Label and logit adjustment (LA).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.label_channel.screen run --execute --workers 8
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.label_channel.screen check
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.label_channel.screen analyze
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "results" / "runs"
P5_RUNS = HERE.parents[1] / "cia_v3" / "formal_cia" / "results" / "runs"
CLIENTS, CLASSES, ROUNDS = 48, 10, 10
LEVELS = (0.5, 1.0, 2.0, 4.0)
FREE = "free"
MECHANISMS = ("gdp", "pn", "dm", "ldpm", "rr", "la")
PILOT = "rrb"
PILOT_LEVELS = (2.0, FREE)
PILOT_REPLICATES = 16
TARGETS = (0.843, 0.714)
# PN (DESIGN.md Section 2): m = 10 label changes cost mu_h = 1; tau = 2 sigma_h; s = 25th pct of nonzero class counts.
PN_M, PN_S = 10, 4
SIGMA_H = PN_M * math.sqrt(2)
PN_TAU = 2 * SIGMA_H
RR_Q = 0.3
LA_TAU = 1.0
LDPM_Q, LDPM_M, LDPM_XI = 0.1, 10, 1e-5
LDPM_ALPHAS = np.arange(2, 257)
SURROGATE_SEED = 20261130
PURPOSE = {"histogram": 1, "subset": 2, "dm": 3, "rr": 4, "ldpm": 5}
LOSS_TOLERANCE = 1e-4
ACCURACY_TOLERANCE = 1 / 1350 + 1e-12
P5_PUBLISHED = {"gdp-mu2": 0.639}


@dataclass(frozen=True)
class Job:
    mechanism: str
    level: float | str  # float mu, or FREE
    replicate: int

    @property
    def config(self) -> str:
        return f"{self.mechanism}-{FREE}" if self.level == FREE else f"{self.mechanism}-mu{self.level:g}"

    @property
    def name(self) -> str:
        return f"{self.config}_n{CLIENTS}_r{self.replicate:02d}"

    @property
    def path(self) -> Path:
        return RUNS_DIR / f"{self.name}.json"


def jobs() -> list[Job]:
    out = [Job(m, level, j) for m in MECHANISMS for level in (*LEVELS, FREE) for j in range(32)]
    return out + [Job(PILOT, level, j) for level in PILOT_LEVELS for j in range(PILOT_REPLICATES)]


def mechanism_rng(replicate: int, client: int, purpose: str) -> np.random.Generator:
    from experiments.frozen_head.formal_cia import P5_DESIGN_SEED

    s4 = int(np.random.SeedSequence([P5_DESIGN_SEED, replicate, 4]).generate_state(1)[0])
    return np.random.default_rng([s4, client, PURPOSE[purpose]])


# --- LDPM accountant (Theorem 1 and Proposition 1) ------------------------------------------------------------

def _log_binom(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def ldpm_gamma(sigma: float, q: float, c: int, m: int, iterations: int, xi: float, alphas=LDPM_ALPHAS) -> float:
    """``gamma`` of (m, gamma, xi)-label distributional privacy after ``iterations`` LDPM steps."""
    best = math.inf
    for alpha in alphas:
        a = float(alpha)
        lam = []
        for k in range(m + 1):
            j = np.arange(k + 1)
            terms = (_log_binom(k, j) + j * math.log(2 / c) + (k - j) * math.log(1 - 2 / c)
                     + (a - 1) * a * j ** 2 / (2 * sigma ** 2))
            lam.append(logsumexp(terms) / (a - 1))
        k = np.arange(m + 1)
        inner = _log_binom(m, k) + k * math.log(q) + (m - k) * math.log(1 - q) + (a - 1) * np.array(lam)
        kappa = iterations / (a - 1) * logsumexp(inner)
        gamma = kappa + (math.log(1 / xi) + (a - 1) * math.log(1 - 1 / a) - math.log(a)) / (a - 1)
        best = min(best, gamma)
    return float(best)


@lru_cache(maxsize=16)
def ldpm_sigma(target: float, iterations: int, q: float = LDPM_Q, c: int = CLASSES, m: int = LDPM_M,
               xi: float = LDPM_XI, step: float = 0.05) -> float:
    """Smallest sigma on a ``step`` grid with ``gamma <= target`` (PROTOCOL.md Section 2)."""
    low, high = step, step
    while ldpm_gamma(high, q, c, m, iterations, xi) > target:
        low, high = high, high * 2
    grid = np.arange(math.floor(low / step) * step, high + step / 2, step)
    for sigma in grid:
        if sigma > 0 and ldpm_gamma(float(sigma), q, c, m, iterations, xi) <= target:
            return round(float(sigma), 10)
    return float(high)


def gamma_star() -> float:
    from experiments.frozen_head import formal_cia as fc

    return float(fc.privacy("gdp", 1.0)["epsilon"])


# --- Local training arms --------------------------------------------------------------------------------------

def pn_subset(labels: np.ndarray, rng_hist, rng_subset) -> tuple[np.ndarray, dict]:
    counts = np.bincount(labels, minlength=CLASSES)
    noisy = counts + rng_hist.normal(0.0, SIGMA_H, CLASSES)
    kept = np.flatnonzero(noisy >= PN_S + PN_TAU)
    chosen, failures = [], 0
    for c in kept:
        members = np.flatnonzero(labels == c)
        failures += int(len(members) < PN_S)
        take = min(PN_S, len(members))
        chosen.extend(rng_subset.choice(members, size=take, replace=False).tolist() if take else [])
    return np.array(sorted(chosen), dtype=np.int64), {"classes": len(kept), "size": len(chosen), "failures": failures}


def rr_labels(labels: np.ndarray, rng, flip_probability: float) -> tuple[np.ndarray, int]:
    counts = np.bincount(labels, minlength=CLASSES)
    order = sorted(range(CLASSES), key=lambda c: (-counts[c], c))
    majority, minority = set(order[: CLASSES // 2]), np.array(order[CLASSES // 2:])
    out = labels.copy()
    flip = np.array([y in majority for y in labels]) & (rng.random(len(labels)) < flip_probability)
    out[flip] = rng.choice(minority, size=int(flip.sum()))
    return out, int(flip.sum())


def la_grad(head, theta, features, labels, adjustment):
    logits = head.logits(theta, features) + adjustment
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(labels)), labels] -= 1.0
    probs /= len(labels)
    return head.pack(probs.T @ features, probs.sum(axis=0))


def la_update(head, theta, features, labels, config, rng, adjustment):
    local = theta.copy()
    for _ in range(config.local_epochs):
        order = rng.permutation(len(labels))
        for start in range(0, len(order), config.batch_size):
            batch = order[start:start + config.batch_size]
            local -= config.local_lr * la_grad(head, local, features[batch], labels[batch], adjustment)
    return local - theta


def row_norms(head, theta, features, labels) -> np.ndarray:
    """Per-record, per-class-row gradient norms ``|p_k - y_k| sqrt(||x||^2 + 1)``, shape (records, classes)."""
    logits = head.logits(theta, features)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(labels)), labels] -= 1.0
    return np.abs(probs) * np.sqrt((features ** 2).sum(axis=1) + 1.0)[:, None]


def ldpm_update(head, theta, features, labels, config, rng, clip_l, sigma_l, iterations):
    """LDPM's Algorithm 1 for ``iterations`` steps from ``theta``; returns the unclipped update."""
    local = theta.copy()
    n = len(labels)
    if n == 0:
        return np.zeros_like(theta)
    for _ in range(iterations):
        batch = np.flatnonzero(rng.random(n) < LDPM_Q)
        rows = np.zeros((CLASSES, head.dim + 1))
        if len(batch):
            x, y = features[batch], labels[batch]
            logits = head.logits(local, x)
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(y)), y] -= 1.0
            r = rng.integers(0, CLASSES, len(batch))
            coef = probs[np.arange(len(batch)), r]
            norms = np.abs(coef) * np.sqrt((x ** 2).sum(axis=1) + 1.0)
            coef = coef / np.maximum(1.0, norms / clip_l)
            np.add.at(rows, r, coef[:, None] * np.hstack([x, np.ones((len(batch), 1))]))
        noise = rng.normal(0.0, 2 * clip_l * sigma_l, rows.shape)
        g = (rows + noise) * CLASSES / (LDPM_Q * n)
        local -= config.local_lr * head.pack(g[:, :-1], g[:, -1])
    return local - theta


# --- One run ----------------------------------------------------------------------------------------------------

def surrogate_sets(info, train_y, test_y, public_idx) -> dict[str, list[np.ndarray]]:
    pool = np.setdiff1d(np.arange(len(test_y)), public_idx)
    out = {"presence": [], "labelmix": []}
    for candidate, shadow in zip(info["candidates"], info["shadows"]):
        counts = np.bincount(train_y[shadow], minlength=CLASSES)
        present = np.flatnonzero(counts)
        even = np.zeros(CLASSES, dtype=int)
        even[present] = len(shadow) // len(present)
        even[present[: len(shadow) % len(present)]] += 1
        for kind, want in (("presence", even), ("labelmix", counts)):
            rng = np.random.default_rng([SURROGATE_SEED, int(candidate), 0 if kind == "presence" else 1])
            chosen = [rng.choice(pool[test_y[pool] == c], size=int(want[c]), replace=False) for c in range(CLASSES)
                      if want[c]]
            out[kind].append(np.concatenate(chosen))
    return out


def execute(job: Job) -> str:
    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, clip_update, local_update, run

    if job.path.exists():
        return f"skip {job.name}"
    started = time.time()
    free = job.level == FREE
    chosen = fc.selection(CLIENTS, "vanilla" if free else "gdp", 0.0 if free else job.level)
    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    info = audit.panel(CLIENTS)
    member = fc.design()[:, job.replicate]
    included = {c for c, m in zip(info["candidates"], member) if m}
    active = [t for t in range(CLIENTS) if t not in info["candidates"] or t in included]
    clip = chosen["clip_multiplier"] * runner.base_clip(CLIENTS, chosen["local_epochs"], chosen["local_lr"],
                                                        fc.PUBLIC_SIZE)
    z = 0.0 if free else fc.noise_multiplier("gdp", job.level)
    config = HeadConfig(rounds=ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"], noise_multiplier=z,
                        num_slots=len(active))
    client_seed, noise_seed, _ = fc.replicate_seeds(job.replicate)
    head = fed["head"]
    clients = list(fed["train"])
    stats: dict = {}
    mech = job.mechanism
    if mech in ("pn", "dm"):
        per = []
        for k in active:
            x, y = clients[k]
            subset, s = pn_subset(y, mechanism_rng(job.replicate, k, "histogram"),
                                  mechanism_rng(job.replicate, k, "subset"))
            if mech == "dm":
                subset = np.sort(mechanism_rng(job.replicate, k, "dm").choice(len(y), size=s["size"], replace=False))
            clients[k] = (x[subset], y[subset])
            per.append({"client": k, **s})
        stats["clients"] = per
    elif mech in ("rr", PILOT):
        flips = []
        for k in active:
            x, y = clients[k]
            labels, n = rr_labels(y, mechanism_rng(job.replicate, k, "rr"), RR_Q if mech == "rr" else 1 - RR_Q)
            clients[k] = (x, labels)
            flips.append(n)
        stats["flips"] = flips
    if mech in ("gdp", "pn", "dm", "rr", PILOT):
        out = run(head, fed["public"].theta, clients, config, client_seed=client_seed, noise_seed=noise_seed,
                  active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True)
        thetas, accuracy = list(out["thetas"]), out["accuracy"]["server_test"]
    else:  # la, ldpm: their own local step inside fedavg.run's fixed-calibration server loop
        if mech == "ldpm":
            test_x_, test_y_ = load_split_features("test")
            px = audit._scale(CLIENTS, fc.PUBLIC_SIZE)(test_x_[fed["public_indices"]])
            py = test_y_[fed["public_indices"]]
            clip_l = float(np.median(row_norms(head, fed["public"].theta, px, py)))
            iterations = math.ceil(config.local_epochs / LDPM_Q)
            sigma_l = ldpm_sigma(gamma_star(), ROUNDS * iterations)
            stats.update({"clip_l": clip_l, "sigma_l": sigma_l, "iterations_per_round": iterations,
                          "gamma": ldpm_gamma(sigma_l, LDPM_Q, CLASSES, LDPM_M, ROUNDS * iterations, LDPM_XI),
                          "gamma_target": gamma_star()})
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
                if mech == "la":
                    prior = (np.bincount(y, minlength=CLASSES) + 1) / (len(y) + CLASSES)
                    update = la_update(head, theta, x, y, config, rng, LA_TAU * np.log(prior))
                else:
                    update = ldpm_update(head, theta, x, y, config, ldpm_rngs[k], stats["clip_l"], stats["sigma_l"],
                                         stats["iterations_per_round"])
                total += clip_update(update, config.clip)
            noise = noise_rng.normal(0.0, std, head.size) if std > 0 else np.zeros(head.size)
            theta = theta + config.server_lr * (total / config.num_slots + noise)
            thetas.append(theta.copy())
            accuracy.append(head.accuracy(theta, *fed["server_test"]))
    train_x, train_y = load_split_features("train")
    test_x, test_y = load_split_features("test")
    scale = audit._scale(CLIENTS, fc.PUBLIC_SIZE)
    all_thetas = [fed["public"].theta, *thetas]

    def losses(indices, features, labels):
        return [[head.loss_and_grad(th, scale(features[i]), labels[i])[0] for th in all_thetas] for i in indices]

    sets = surrogate_sets(info, train_y, test_y, fed["public_indices"])
    final = thetas[-1]
    per_client = [head.accuracy(final, x, y) for x, y in fed["local_test"]]
    record = {"job": {"mechanism": mech, "level": job.level, "clients": CLIENTS, "replicate": job.replicate},
              "name": job.name, "config_key": job.config, "mechanism": mech, "design_seed": fc.P5_DESIGN_SEED,
              "candidates": list(info["candidates"]), "top5": list(info["top"]),
              "membership": member.astype(int).tolist(), "active": active, "active_count": len(active),
              "config": config.as_dict(), "selected": chosen, "client_seed": client_seed, "noise_seed": noise_seed,
              "shadow_losses": losses(info["shadows"], train_x, train_y),
              "presence_losses": losses(sets["presence"], test_x, test_y),
              "labelmix_losses": losses(sets["labelmix"], test_x, test_y),
              "loss_rounds": list(range(ROUNDS + 1)), "server_test_by_round": accuracy,
              "final_server_test": accuracy[-1],
              "per_client_local_test": {"min": float(np.min(per_client)), "p10": float(np.quantile(per_client, 0.1)),
                                        "median": float(np.median(per_client))},
              "sampled_by_round": None, "mechanism_stats": stats,
              "feature_fingerprints": fed["fingerprints"], "seconds": None}
    if mech == "la":
        adjusted = []
        for shadow in info["shadows"]:
            prior = np.log((np.bincount(train_y[shadow], minlength=CLASSES) + 1) / (len(shadow) + CLASSES))
            x, y = scale(train_x[shadow]), train_y[shadow]
            row = []
            for th in all_thetas:
                logits = head.logits(th, x) + prior
                logits -= logits.max(axis=1, keepdims=True)
                row.append(float(np.mean(np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(y)), y])))
            adjusted.append(row)
        record["adjusted_shadow_losses"] = adjusted
    record["seconds"] = round(time.time() - started, 2)
    runner._atomic_json(job.path, record)
    return f"done {job.name} {record['seconds']}s"


def _init_worker() -> None:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def run_all(execute_: bool, workers: int, only: str | None = None) -> None:
    pending = [j for j in jobs() if not j.path.exists() and (only is None or j.mechanism == only)]
    print(json.dumps({"jobs": len(jobs()), "pending": len(pending), "execute": execute_}))
    if not execute_ or not pending:
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print(execute(pending[0]), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for message in pool.map(execute, pending[1:]):
            print(message, flush=True)


# --- Analysis ---------------------------------------------------------------------------------------------------

def load_records(config: str, replicates: int = 32) -> list[dict]:
    records = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob(f"{config}_n{CLIENTS}_r*.json"))]
    if [r["job"]["replicate"] for r in records] != list(range(replicates)):
        raise ValueError(f"{config}: incomplete ({len(records)} runs)")
    return records


def configs_of(mechanism: str) -> list[str]:
    return [f"{mechanism}-mu{level:g}" for level in LEVELS] + [f"{mechanism}-{FREE}"]


def reproduction_check() -> dict:
    """PROTOCOL.md Section 6."""
    from experiments.cia.audit_attacks import roc_auc
    from experiments.frozen_head import formal_cia as fc

    out = {"runs": {}, "inexact_accuracy": []}
    worst = 0.0
    for config in configs_of("gdp"):
        p5_config = "vanilla" if config.endswith(FREE) else config
        bad = []
        for record in load_records(config):
            p5 = json.loads((P5_RUNS / f"{p5_config}_n48_r{record['job']['replicate']:02d}.json").read_text())
            diff = float(np.max(np.abs(np.array(record["shadow_losses"]) - np.array(p5["shadow_losses"]))))
            worst = max(worst, diff)
            gap = abs(record["final_server_test"] - p5["final_server_test"])
            if gap:
                out["inexact_accuracy"].append({"run": record["name"], "gap": gap})
            if gap > ACCURACY_TOLERANCE or diff > LOSS_TOLERANCE:
                bad.append({"run": record["name"], "loss_diff": diff, "gap": gap})
        out["runs"][config] = bad
    out["max_shadow_loss_diff"] = worst
    records = load_records("gdp-mu2")
    cfg = fc.load_configs(records)[(CLIENTS, "gdp-mu2")]
    auc = round(float(roc_auc(fc.scores(cfg, "calibrated").ravel(), cfg.membership.ravel())), 3)
    out["p5_gdp_mu2_auc"] = {"got": auc, "published": P5_PUBLISHED["gdp-mu2"]}
    low, high = (ldpm_gamma(15.0, 0.05, 10, 64, t, 1e-5) for t in (1200, 2000))
    out["ldpm_accountant"] = {"gamma_T1200": low, "gamma_T2000": high, "passed": low <= 16 < high}
    out["passed"] = (not any(out["runs"].values()) and auc == P5_PUBLISHED["gdp-mu2"]
                     and out["ldpm_accountant"]["passed"])
    return out


def _config(records: list[dict], losses_key: str = "shadow_losses"):
    from experiments.frozen_head import formal_cia as fc

    cfg = fc.load_configs(records)[(CLIENTS, records[0]["config_key"])]
    if losses_key != "shadow_losses":
        cfg = replace(cfg, losses=np.transpose(np.array([r[losses_key] for r in records]), (1, 0, 2)))
    return cfg


def dprime(auc: float) -> float:
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


def analyze() -> dict:
    from experiments.cia.audit_attacks import roc_auc
    from experiments.frozen_head import formal_cia as fc

    check = reproduction_check()
    if not check["passed"]:
        raise SystemExit(f"reproduction check failed: {json.dumps(check)[:3000]}")
    attackers = {"shadow": "shadow_losses", "presence": "presence_losses", "labelmix": "labelmix_losses"}
    levels, points = {}, {}
    for mechanism in MECHANISMS:
        for config in configs_of(mechanism):
            records = load_records(config)
            entry = {"accuracy": float(np.mean([r["final_server_test"] for r in records])),
                     "min_client": float(np.mean([r["per_client_local_test"]["min"] for r in records]))}
            keys = dict(attackers, **({"defense_aware": "adjusted_shadow_losses"} if mechanism == "la" else {}))
            for name, key in keys.items():
                cfg = _config(records, key)
                score = fc.scores(cfg, "calibrated")
                entry[name] = fc.config_metrics(score, cfg.membership, cfg.top5)
                points[(config, name, "all")] = fc.Point(score, cfg.membership, cfg.accuracy)
                points[(config, name, "top5")] = fc.Point(score[cfg.top5], cfg.membership[cfg.top5], cfg.accuracy)
            if mechanism == "ldpm":
                entry["ldpm"] = {k: records[0]["mechanism_stats"][k] for k in
                                 ("clip_l", "sigma_l", "iterations_per_round", "gamma", "gamma_target")}
            if mechanism == "pn":
                per = [c for r in records for c in r["mechanism_stats"]["clients"]]
                entry["pn"] = {"mean_classes": float(np.mean([c["classes"] for c in per])),
                               "mean_size": float(np.mean([c["size"] for c in per])),
                               "empty_clients_share": float(np.mean([c["classes"] == 0 for c in per])),
                               "failures": int(sum(c["failures"] for c in per))}
            levels[config] = entry

    def curve(mechanism, attacker="shadow", subset="all"):
        return [points[(c, attacker, subset)] for c in configs_of(mechanism)]

    def lowest(mechanism, target):
        pts = sorted((levels[c]["accuracy"], levels[c]["min_client"]) for c in configs_of(mechanism))
        acc, low = np.array(pts).T
        return float(np.interp(target, acc, low)) if acc[0] <= target <= acc[-1] else None

    def compare(a, b, target, attacker_a="shadow", attacker_b="shadow", subset="all"):
        result = fc.matched(curve(a, attacker_a, subset), curve(b, attacker_b, subset), target)
        m, r = result["mechanism_auc"], result["reference_auc"]
        result["dprime_ratio"] = dprime(m) / dprime(r) if not (math.isnan(m) or math.isnan(r)) else math.nan
        result["lowest_client"] = {a: lowest(a, target), b: lowest(b, target)}
        return result

    comparisons, gate = {}, {}
    pairs = [("pn", "gdp"), ("pn", "ldpm"), ("pn", "dm"), ("dm", "gdp"), ("ldpm", "gdp"), ("rr", "gdp"), ("la", "gdp")]
    for target in TARGETS:
        key = f"{target:.3f}"
        comparisons[key] = {f"{a}-{b}": compare(a, b, target) for a, b in pairs}
        comparisons[key].update({f"{a}-{b} top5": compare(a, b, target, subset="top5") for a, b in pairs[:3]})
        comparisons[key]["pn presence-shadow"] = compare("pn", "pn", target, "presence", "shadow")
        comparisons[key]["pn labelmix-shadow"] = compare("pn", "pn", target, "labelmix", "shadow")
        c = comparisons[key]
        testable = all(c[k]["testability"] == "testable" for k in ("pn-gdp", "pn-ldpm", "pn-dm"))
        if testable:
            g1 = c["pn-gdp"]["gate"]["estimate"] <= -0.05 and c["pn-gdp"]["gate"]["high"] < 0
            g2 = c["pn-ldpm"]["gate"]["estimate"] <= 0.03
            g3 = c["pn-dm"]["gate"]["estimate"] <= -0.03
            gate[key] = {"testable": True, "below_gdp": g1, "vs_ldpm": g2, "below_dm": g3, "pass": g1 and g2 and g3}
        else:
            gate[key] = {"testable": False, "pass": False}
        p = c["pn presence-shadow"]
        gate[key]["presence_channel_open"] = (p["testability"] == "testable"
                                              and abs(p["gate"]["estimate"]) <= 0.03)
    if any(g["pass"] for g in gate.values()):
        outcome = "pass"
    elif not any(g["testable"] for g in gate.values()):
        outcome = "not testable"
    else:
        outcome = "fail"
    pilot = {}
    for level in PILOT_LEVELS:
        cfg = f"{PILOT}-{FREE}" if level == FREE else f"{PILOT}-mu{level:g}"
        rr_cfg = cfg.replace(PILOT, "rr")
        pilot[cfg] = {"accuracy": float(np.mean([r["final_server_test"] for r in load_records(cfg, PILOT_REPLICATES)])),
                      "rr_accuracy_same_replicates": float(np.mean([r["final_server_test"]
                                                                    for r in load_records(rr_cfg)[:PILOT_REPLICATES]]))}
    out = {"reproduction": check, "outcome": outcome, "gate": gate,
           "presence_channel_open": any(g["presence_channel_open"] for g in gate.values()),
           "levels": levels, "comparisons": comparisons, "rr_reading_pilot": pilot,
           "label_channel": {"pn_mu_h_for_10_changes": 1.0, "pn_delta_F_bound": float(2 * CLASSES * norm.cdf(-2)),
                             "sigma_h": SIGMA_H, "s": PN_S, "tau": PN_TAU}}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--execute", action="store_true")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--only")
    sub.add_parser("check")
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command == "run":
        run_all(args.execute, args.workers, args.only)
    elif args.command == "check":
        print(json.dumps(reproduction_check(), indent=1)[:4000])
    else:
        out = analyze()
        print(json.dumps({"outcome": out["outcome"], "gate": out["gate"],
                          "presence_channel_open": out["presence_channel_open"],
                          "accuracy": {k: round(v["accuracy"], 3) for k, v in out["levels"].items()},
                          "auc": {k: round(v["shadow"]["all_auc"]["estimate"], 3) for k, v in out["levels"].items()}},
                         indent=1))


if __name__ == "__main__":
    main()
