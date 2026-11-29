"""Roadmap v4 Q6a-0: the cohort-decoding attack (CDA) on P5's frozen head (``PROTOCOL.md`` in this folder).

P5's subsampled mechanism (``ss``, ``q = 0.25``) at its four levels plus a noise-free reference, with the same seeds,
recording per-class probe losses of every released head. CDA decodes, from each round's per-class probe-loss drops,
whether a candidate was in the round's cohort; the gate is the median realized per-round ``d'`` at ``ss-mu4``.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.cohort.head.cda_head run --execute --workers 8
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.cohort.head.cda_head check
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.cohort.head.cda_head analyze
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "results" / "runs"
P5_RUNS = HERE.parents[3] / "results" / "cia_v3" / "formal_cia" / "results" / "runs"
CLIENTS = 48
LEVELS = (0.5, 1.0, 2.0, 4.0)
FREE = "ss-free"
GATED = "ss-mu4"
GATE_DPRIME = 0.8
LOSS_TOLERANCE = 1e-4  # P5 Amendment 1
ACCURACY_TOLERANCE = 1 / 1350 + 1e-12  # PROTOCOL.md Amendment 1: one server-test record
P5_PUBLISHED = {"ss-mu2": {"calibrated": 0.554, "sampling-aware": 0.648}}  # results/cia_v3/formal_cia/tables/configs.csv
CLASSES = 10


@dataclass(frozen=True)
class Job:
    config: str  # "ss-mu{level}" or "ss-free"
    replicate: int

    @property
    def level(self) -> float:
        return 0.0 if self.config == FREE else float(self.config.removeprefix("ss-mu"))

    @property
    def name(self) -> str:
        return f"{self.config}_n{CLIENTS}_r{self.replicate:02d}"

    @property
    def path(self) -> Path:
        return RUNS_DIR / f"{self.name}.json"


def configs() -> list[str]:
    return [f"ss-mu{level:g}" for level in LEVELS] + [FREE]


def jobs() -> list[Job]:
    from experiments.frozen_head import audit

    return [Job(c, j) for c in configs() for j in range(audit.AUDIT_REPLICATES)]


def class_losses(head, theta: np.ndarray, features: np.ndarray, labels: np.ndarray) -> list[float]:
    """Mean cross-entropy of ``theta`` on the records of each class (NaN for an absent class)."""
    logits = head.logits(theta, features)
    logits = logits - logits.max(axis=1, keepdims=True)
    per_record = np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(labels)), labels]
    return [float(per_record[labels == c].mean()) if np.any(labels == c) else math.nan for c in range(CLASSES)]


def execute(job: Job) -> str:
    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, run

    if job.path.exists():
        return f"skip {job.name}"
    started = time.time()
    mechanism = "vanilla" if job.config == FREE else "ss"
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
                        noise_multiplier=0.0 if job.config == FREE else fc.noise_multiplier("ss", job.level),
                        num_slots=len(active))
    client_seed, noise_seed, sampling_seed = fc.replicate_seeds(job.replicate)
    out = run(fed["head"], fed["public"].theta, fed["train"], config, client_seed=client_seed, noise_seed=noise_seed,
              active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True,
              sampling_rate=fc.SAMPLING_RATE, sampling_seed=sampling_seed)
    head = fed["head"]
    train_x, train_y = load_split_features("train")
    scale = audit._scale(CLIENTS, fc.PUBLIC_SIZE)
    thetas = [fed["public"].theta, *out["thetas"]]
    losses = [[head.loss_and_grad(theta, scale(train_x[shadow]), train_y[shadow])[0] for theta in thetas]
              for shadow in info["shadows"]]
    probe_x, probe_y = fed["server_test"]
    per_client = [head.accuracy(out["theta"], x, y) for x, y in fed["local_test"]]
    record = {"job": {"mechanism": "ss", "level": job.level, "clients": CLIENTS, "replicate": job.replicate},
              "name": job.name, "config_key": job.config, "design_seed": fc.P5_DESIGN_SEED,
              "candidates": list(info["candidates"]), "top5": list(info["top"]),
              "membership": member.astype(int).tolist(), "active": active, "active_count": len(active),
              "config": config.as_dict(), "selected": chosen, "client_seed": client_seed, "noise_seed": noise_seed,
              "sampling_seed": sampling_seed, "shadow_losses": losses, "loss_rounds": list(range(fc.ROUNDS + 1)),
              "shadow_class_counts": [np.bincount(train_y[s], minlength=CLASSES).tolist() for s in info["shadows"]],
              "client_class_counts": [np.bincount(y, minlength=CLASSES).tolist() for _, y in fed["train"]],
              "probe_class_losses": [class_losses(head, theta, probe_x, probe_y) for theta in thetas],
              "probe_class_counts": np.bincount(probe_y, minlength=CLASSES).tolist(),
              "server_test_by_round": out["accuracy"]["server_test"],
              "final_server_test": out["accuracy"]["server_test"][-1],
              "per_client_local_test": {"min": float(np.min(per_client)), "p10": float(np.quantile(per_client, 0.1)),
                                        "median": float(np.median(per_client))},
              "noise_std": out["noise_std"], "noise_std_by_round": out.get("noise_std_by_round"),
              "distance_by_round": None, "sampled_by_round": out["sampled_by_round"],
              "median_update_norm": out["median_update_norm"], "clipped_fraction": out["clipped_fraction"],
              "public_size": len(fed["public_indices"]), "feature_fingerprints": fed["fingerprints"],
              "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done {job.name} {record['seconds']}s"


def _init_worker() -> None:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def run_all(execute_: bool, workers: int) -> None:
    pending = [j for j in jobs() if not j.path.exists()]
    print(json.dumps({"jobs": len(jobs()), "pending": len(pending), "execute": execute_}))
    if not execute_ or not pending:
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    execute(pending[0])  # warm the feature cache and the lru caches once before forking
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for message in pool.map(execute, pending[1:]):
            print(message, flush=True)


# --- Loading and reproduction ----------------------------------------------------------------------

def load_records(config: str) -> list[dict]:
    records = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob(f"{config}_n{CLIENTS}_r*.json"))]
    if [r["job"]["replicate"] for r in records] != list(range(32)):
        raise ValueError(f"{config}: incomplete ({len(records)} runs)")
    return records


def reproduction_check() -> dict:
    """PROTOCOL.md Section 2 item 2: every ``ss-mu*`` run against its committed P5 run, then P5's ss-mu2 AUCs."""
    from experiments.frozen_head import formal_cia as fc

    out = {"runs": {}, "published": {}}
    worst = 0.0
    for level in LEVELS:
        config = f"ss-mu{level:g}"
        mismatches = []
        for record in load_records(config):
            p5 = json.loads((P5_RUNS / f"{record['name']}.json").read_text())
            diff = float(np.max(np.abs(np.array(record["shadow_losses"]) - np.array(p5["shadow_losses"]))))
            worst = max(worst, diff)
            exact = record["final_server_test"] == p5["final_server_test"]
            if not exact:
                out.setdefault("inexact_accuracy", []).append(
                    {"run": record["name"], "accuracy": [record["final_server_test"], p5["final_server_test"]]})
            if (abs(record["final_server_test"] - p5["final_server_test"]) > ACCURACY_TOLERANCE or diff > LOSS_TOLERANCE
                    or record["sampled_by_round"] != p5["sampled_by_round"]):
                mismatches.append({"run": record["name"], "loss_diff": diff,
                                   "accuracy": [record["final_server_test"], p5["final_server_test"]]})
        out["runs"][config] = {"mismatches": mismatches}
    out["max_shadow_loss_diff"] = worst
    configs_ = fc.load_configs(load_records("ss-mu2"))
    cfg = configs_[(CLIENTS, "ss-mu2")]
    candidates = load_records("ss-mu2")[0]["candidates"]
    for attacker in ("calibrated", "sampling-aware"):
        from experiments.cia.audit_attacks import roc_auc

        auc = roc_auc(fc.scores(cfg, attacker, candidates).ravel(), cfg.membership.ravel())
        out["published"][attacker] = {"got": round(float(auc), 3), "published": P5_PUBLISHED["ss-mu2"][attacker]}
    out["passed"] = (all(not v["mismatches"] for v in out["runs"].values())
                     and all(v["got"] == v["published"] for v in out["published"].values()))
    return out


# --- CDA ------------------------------------------------------------------------------------------------

@dataclass
class Cohorts:
    """One configuration: probe drops ``(R, T, 10)``, candidate schedules ``(C, R, T)``, membership ``(C, R)``,
    candidate label-mix estimates ``(C, 10)``, shadow losses ``(C, R, T + 1)``."""
    drops: np.ndarray
    schedules: np.ndarray
    membership: np.ndarray
    mixes: np.ndarray
    losses: np.ndarray
    top5: np.ndarray
    accuracy: np.ndarray
    rate: float


def cohorts(records: list[dict], rate: float = 0.25) -> Cohorts:
    candidates = records[0]["candidates"]
    position = {c: i for i, c in enumerate(candidates)}
    probe = np.array([r["probe_class_losses"] for r in records])  # (R, T + 1, 10)
    rounds = probe.shape[1] - 1
    schedules = np.zeros((len(candidates), len(records), rounds), dtype=bool)
    for j, r in enumerate(records):
        for t, sampled in enumerate(r["sampled_by_round"]):
            for client in sampled:
                if client in position:
                    schedules[position[client], j, t] = True
    counts = np.array(records[0]["shadow_class_counts"], dtype=float)
    return Cohorts(drops=probe[:, :-1] - probe[:, 1:], schedules=schedules,
                   membership=np.array([r["membership"] for r in records], dtype=bool).T,
                   mixes=counts / counts.sum(axis=1, keepdims=True),
                   losses=np.transpose(np.array([r["shadow_losses"] for r in records]), (1, 0, 2)),
                   top5=np.isin(candidates, records[0]["top5"]),
                   accuracy=np.array([r["final_server_test"] for r in records]), rate=rate)


def fit_decoder(drops: np.ndarray, histograms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``D[r, t] = b_t + G h[r, t] + e``: returns ``b`` ``(T, K)``, ``G`` ``(K, K)``, ``S_e`` ``(K, K)``.

    Round intercepts are removed by centring per round; ``G`` by ridge least squares on the centred data."""
    d = drops - drops.mean(axis=0, keepdims=True)
    h = histograms - histograms.mean(axis=0, keepdims=True)
    x, y = h.reshape(-1, h.shape[-1]), d.reshape(-1, d.shape[-1])
    gram = x.T @ x
    ridge = 1e-6 * np.trace(gram) / gram.shape[0]
    g = np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), x.T @ y).T  # (K_out, K_in)
    b = drops.mean(axis=0) - histograms.mean(axis=0) @ g.T
    resid = y - x @ g.T
    s_e = np.cov(resid, rowvar=False)
    s_e = s_e + 1e-9 * np.trace(s_e) / s_e.shape[0] * np.eye(s_e.shape[0])
    return b, g, s_e


def _gauss_logpdf(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (x - mean).T).T if x.ndim > 1 else np.linalg.solve(chol, x - mean)
    return -0.5 * np.sum(z ** 2, axis=-1) - np.log(np.diag(chol)).sum() - 0.5 * cov.shape[0] * np.log(2 * np.pi)


def decode(c: Cohorts) -> np.ndarray:
    """CDA log-likelihood ratio ``(C, R, T)``, fitted leave-one-replicate-out (PROTOCOL.md Section 3)."""
    n_cand, n_rep, n_round = c.schedules.shape
    hist = np.einsum("crt,ck->rtk", c.schedules.astype(float), c.mixes)
    p = c.rate / 2
    total = c.mixes.sum(axis=0)
    outer = np.einsum("ck,cl->ckl", c.mixes, c.mixes)
    llr = np.empty((n_cand, n_rep, n_round))
    for r in range(n_rep):
        keep = np.setdiff1d(np.arange(n_rep), [r])
        b, g, s_e = fit_decoder(c.drops[keep], hist[keep])
        for k in range(n_cand):
            m = p * (total - c.mixes[k])
            v = p * (1 - p) * (outer.sum(axis=0) - outer[k])
            sigma = s_e + g @ v @ g.T
            mu0 = b + m @ g.T  # (T, K)
            mu1 = mu0 + g @ c.mixes[k]
            x = c.drops[r]
            llr[k, r] = np.array([_gauss_logpdf(x[t], mu1[t], sigma) - _gauss_logpdf(x[t], mu0[t], sigma)
                                  for t in range(n_round)])
    return llr


def dprime_from_auc(auc: float) -> float:
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


def realized_dprime(llr: np.ndarray, c: Cohorts) -> dict:
    """Per candidate, over its IN replicates: AUC-based and mean-difference ``d'`` of the LLR, sampled vs not."""
    from experiments.cia.audit_attacks import roc_auc

    auc_d, mean_d = [], []
    for k in range(llr.shape[0]):
        member = c.membership[k]
        values = llr[k, member].ravel()
        sampled = c.schedules[k, member].ravel()
        auc_d.append(dprime_from_auc(roc_auc(values, sampled)))
        a, b = values[sampled], values[~sampled]
        pooled = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1)) / (len(a) + len(b) - 2))
        mean_d.append(float((a.mean() - b.mean()) / pooled))
    auc_d, mean_d = np.array(auc_d), np.array(mean_d)
    return {"per_candidate": auc_d.tolist(), "per_candidate_mean_difference": mean_d.tolist(),
            "median": float(np.median(auc_d)), "p10": float(np.percentile(auc_d, 10)),
            "p90": float(np.percentile(auc_d, 90)), "top5_median": float(np.median(auc_d[c.top5])),
            "median_mean_difference": float(np.median(mean_d))}


def decoded_attacker(llr: np.ndarray, c: Cohorts) -> np.ndarray:
    """Calibrated attacker on the 10 loss features plus P5's schedule statistic with the CDA posterior."""
    from experiments.cia.audit_attacks import calibrated_scores

    posterior = 1 / (1 + np.exp(-(llr + np.log(c.rate / (1 - c.rate)))))
    drops = c.losses[..., :-1] - c.losses[..., 1:]
    drops = drops - drops.mean(axis=1, keepdims=True)
    z = ((posterior - c.rate) * drops).sum(axis=2)
    z = z / z.std()
    return calibrated_scores(np.concatenate([c.losses[..., 1:], z[..., None]], axis=2), c.membership)


def contrast(c: Cohorts) -> float:
    """Sampled-minus-unsampled IN contrast of the centred shadow-loss drops, in OUT SD units (``cohort_decoding``)."""
    d = c.losses[..., :-1] - c.losses[..., 1:]
    d = d - d.mean(axis=1, keepdims=True)
    d = d / (d.std(axis=1, keepdims=True) + 1e-12)
    m = np.repeat(c.membership[..., None], d.shape[2], axis=2)
    return float((d[m & c.schedules].mean() - d[m & ~c.schedules].mean()) / d[~m].std())


def c3_prediction(dprime: float, contrast_: float, rounds: int, rate: float, draws: int = 200_000) -> float:
    """``cohort_decoding.c3``'s Gaussian-model AUC of the decoded-schedule attacker at per-round quality ``d'``."""
    rng = np.random.default_rng(0)
    s = rng.random(draws) < rate
    y = dprime * s + rng.standard_normal(draws)
    post = rate * norm.pdf(y - dprime) / (rate * norm.pdf(y - dprime) + (1 - rate) * norm.pdf(y))
    rho = float(np.corrcoef(post, s)[0, 1])
    return float(norm.cdf(rho * contrast_ * np.sqrt(rounds * rate * (1 - rate)) / np.sqrt(2)))


def analyze() -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, roc_auc, tpr_at_fpr
    from experiments.frozen_head import formal_cia as fc

    check = reproduction_check()
    if not check["passed"]:
        raise SystemExit(f"reproduction check failed: {json.dumps(check)[:2000]}")
    levels = {}
    for config in configs():
        records = load_records(config)
        c = cohorts(records)
        llr = decode(c)
        cfg = fc.load_configs(records)[(CLIENTS, config)]
        attackers = {"calibrated (no schedule)": fc.scores(cfg, "calibrated"),
                     "sampling-aware (known schedule)": fc.scores(cfg, "sampling-aware", records[0]["candidates"]),
                     "decoded schedule (CDA)": decoded_attacker(llr, c)}
        aucs = {}
        for name, s in attackers.items():
            iv = pair_jackknife(s, c.membership, roc_auc, level=GATE_LEVEL)
            aucs[name] = {"auc": iv.estimate, "low": iv.low, "high": iv.high,
                          "tpr_at_1pct_fpr": tpr_at_fpr(s, c.membership, 0.01),
                          "tpr_at_5pct_fpr": tpr_at_fpr(s, c.membership, 0.05)}
        dp = realized_dprime(llr, c)
        k = contrast(c)
        levels[config] = {"accuracy": float(c.accuracy.mean()), "realized_dprime": dp, "attackers": aucs,
                          "shadow_contrast": k,
                          "c3_prediction_at_median": c3_prediction(dp["median"], k, c.drops.shape[1], c.rate),
                          "c3_prediction_known": float(norm.cdf(k * np.sqrt(c.drops.shape[1] * c.rate * (1 - c.rate))
                                                               / np.sqrt(2)))}
    gated = levels[GATED]["realized_dprime"]["median"]
    out = {"reproduction": check, "gated_level": GATED, "gate_threshold": GATE_DPRIME,
           "gate_statistic": gated, "gate": "threat plausible" if gated >= GATE_DPRIME else "bounded",
           "levels": levels}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=False, default=float) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--execute", action="store_true")
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("check")
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command == "run":
        run_all(args.execute, args.workers)
    elif args.command == "check":
        print(json.dumps(reproduction_check(), indent=1)[:4000])
    else:
        out = analyze()
        print(json.dumps({"gate": out["gate"], "gate_statistic": out["gate_statistic"],
                          "levels": {k: {"accuracy": v["accuracy"], "median_dprime": v["realized_dprime"]["median"],
                                         "aucs": {a: round(x["auc"], 3) for a, x in v["attackers"].items()}}
                                     for k, v in out["levels"].items()}}, indent=1))


if __name__ == "__main__":
    main()
