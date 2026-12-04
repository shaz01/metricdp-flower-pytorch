"""Roadmap v5 A0 item 2 on the frozen head: P5's global DP, metric privacy and vanilla runs with per-class logging.

The committed CNN runs store only the pooled shadow loss (``STATE.md`` deviation 1), so the class-resolved attacker
(2a) and the sample-size attacker (2c) are first measured on P5's frozen-head design. Each run repeats
``experiments.frozen_head.formal_cia.execute`` exactly (same federation, panel, design, seeds and server step) and adds
``observe``'s per-class quantities. The pooled shadow losses must match P5's committed runs within 1e-4.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.attackers.head_runs run --execute --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "results" / "runs"
P5_RUNS = HERE.parents[1] / "cia_v3" / "formal_cia" / "results" / "runs"
CLIENTS, CLASSES = 48, 10
LEVELS = (0.5, 1.0, 2.0, 4.0)
LOSS_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Job:
    mechanism: str  # gdp, mp, vanilla (P5's keys)
    level: float  # mu; 0 for vanilla
    replicate: int

    @property
    def config(self) -> str:
        return "vanilla" if self.mechanism == "vanilla" else f"{self.mechanism}-mu{self.level:g}"

    @property
    def name(self) -> str:
        return f"{self.config}_n{CLIENTS}_r{self.replicate:02d}"

    @property
    def path(self) -> Path:
        return RUNS_DIR / f"{self.name}.json"


def jobs() -> list[Job]:
    out = [Job(m, level, j) for m in ("gdp", "mp") for level in LEVELS for j in range(32)]
    return out + [Job("vanilla", 0.0, j) for j in range(32)]


def class_counts(shadows, train_y) -> np.ndarray:
    return np.array([np.bincount(train_y[s], minlength=CLASSES) for s in shadows])


def observe(head, thetas, scale, train_x, train_y, shadows, probe_x, server_test) -> dict:
    """Per-class observables of a run's released heads ``thetas`` (initial head first).

    ``per_class_shadow_losses[i][t][c]``: mean loss of candidate ``i``'s class-``c`` shadow records under ``thetas[t]``
    (None where it has none); ``shadow_losses[i][t]``: their pooled mean (P5's statistic); ``probe_class_logits[t][c]``:
    mean class-``c`` logit over the public probe images; ``final_per_class_accuracy[c]``: server-test accuracy on class
    ``c`` at the last head.
    """
    per_class, pooled = [], []
    for shadow in shadows:
        x, y = scale(train_x[shadow]), train_y[shadow]
        rows, means = [], []
        for theta in thetas:
            logits = head.logits(theta, x)
            logits = logits - logits.max(axis=1, keepdims=True)
            losses = np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(y)), y]
            means.append(float(losses.mean()))
            rows.append([float(losses[y == c].mean()) if (y == c).any() else None for c in range(CLASSES)])
        per_class.append(rows)
        pooled.append(means)
    probe = [head.logits(theta, probe_x).mean(axis=0).tolist() for theta in thetas]
    sx, sy = server_test
    predicted = head.predict(thetas[-1], sx)
    per_class_accuracy = [float(np.mean(predicted[sy == c] == c)) for c in range(CLASSES)]
    return {"shadow_losses": pooled, "per_class_shadow_losses": per_class, "probe_class_logits": probe,
            "final_per_class_accuracy": per_class_accuracy}


def probe_features(fed, public_size: int):
    from experiments.frozen_head import audit
    from experiments.frozen_head.features import load_split_features

    test_x, _ = load_split_features("test")
    return audit._scale(CLIENTS, public_size)(test_x[fed["public_indices"]])


def execute(job: Job) -> str:
    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, run

    if job.path.exists():
        return f"skip {job.name}"
    started = time.time()
    chosen = fc.selection(CLIENTS, job.mechanism, job.level)
    fed = runner.federation(CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    # The laptop's feature cache has other fingerprints than the compute server's (as in Q4, which reproduced P5's
    # losses within 7.3e-5); the check is the pooled shadow losses against P5's runs (``reproduction_check``).
    info = audit.panel(CLIENTS)
    member = fc.design()[:, job.replicate]
    included = {c for c, m in zip(info["candidates"], member) if m}
    active = [t for t in range(CLIENTS) if t not in info["candidates"] or t in included]
    clip = chosen["clip_multiplier"] * runner.base_clip(CLIENTS, chosen["local_epochs"], chosen["local_lr"],
                                                        fc.PUBLIC_SIZE)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"],
                        noise_multiplier=fc.noise_multiplier(job.mechanism, job.level), num_slots=len(active))
    client_seed, noise_seed, _ = fc.replicate_seeds(job.replicate)
    options = {"calibration": "metric"} if job.mechanism == "mp" else {}
    out = run(fed["head"], fed["public"].theta, fed["train"], config, client_seed=client_seed, noise_seed=noise_seed,
              active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True, **options)
    train_x, train_y = load_split_features("train")
    scale = audit._scale(CLIENTS, fc.PUBLIC_SIZE)
    thetas = [fed["public"].theta, *out["thetas"]]
    observed = observe(fed["head"], thetas, scale, train_x, train_y, info["shadows"], probe_features(fed, fc.PUBLIC_SIZE),
                       fed["server_test"])
    per_client = [fed["head"].accuracy(out["theta"], x, y) for x, y in fed["local_test"]]
    record = {"job": {"mechanism": job.mechanism, "level": job.level, "clients": CLIENTS, "replicate": job.replicate},
              "name": job.name, "config_key": job.config, "design_seed": fc.P5_DESIGN_SEED,
              "candidates": list(info["candidates"]), "top5": list(info["top"]),
              "membership": member.astype(int).tolist(), "active": active, "active_count": len(active),
              "config": config.as_dict(), "selected": chosen, "client_seed": client_seed, "noise_seed": noise_seed,
              **observed, "shadow_class_counts": class_counts(info["shadows"], train_y).tolist(),
              "loss_rounds": list(range(fc.ROUNDS + 1)), "server_test_by_round": out["accuracy"]["server_test"],
              "final_server_test": out["accuracy"]["server_test"][-1],
              "per_client_local_test": {"min": float(np.min(per_client)), "p10": float(np.quantile(per_client, 0.1)),
                                        "median": float(np.median(per_client))},
              "noise_std_by_round": out.get("noise_std_by_round"), "sampled_by_round": None,
              "feature_fingerprints": fed["fingerprints"], "seconds": round(time.time() - started, 2)}
    runner._atomic_json(job.path, record)
    return f"done {job.name} {record['seconds']}s"


def _init_worker() -> None:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def run_all(execute_: bool, workers: int) -> None:
    pending = [j for j in jobs() if not j.path.exists()]
    print(json.dumps({"jobs": len(jobs()), "pending": len(pending), "execute": execute_}), flush=True)
    if not execute_ or not pending:
        return
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for message in pool.map(execute, pending):
            print(message, flush=True)


def load_records(config: str) -> list[dict]:
    records = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob(f"{config}_n{CLIENTS}_r*.json"))]
    if [r["job"]["replicate"] for r in records] != list(range(32)):
        raise ValueError(f"{config}: incomplete ({len(records)} runs)")
    return records


def reproduction_check() -> dict:
    """Every re-run's pooled shadow losses against P5's committed run of the same name."""
    worst, bad = 0.0, []
    for job in jobs():
        record = json.loads(job.path.read_text())
        p5 = json.loads((P5_RUNS / job.path.name).read_text())
        diff = float(np.max(np.abs(np.array(record["shadow_losses"]) - np.array(p5["shadow_losses"]))))
        worst = max(worst, diff)
        if diff > LOSS_TOLERANCE:
            bad.append({"run": job.name, "diff": diff})
    return {"runs": len(jobs()), "max_shadow_loss_diff": worst, "failures": bad, "passed": not bad}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--execute", action="store_true")
    r.add_argument("--workers", type=int, default=8)
    sub.add_parser("check")
    args = parser.parse_args()
    if args.command == "run":
        run_all(args.execute, args.workers)
    else:
        print(json.dumps(reproduction_check(), indent=1))


if __name__ == "__main__":
    main()
