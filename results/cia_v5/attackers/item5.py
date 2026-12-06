"""Roadmap v5 A0 item 5: label-channel attackers from the literature on the frozen head (``STATE.md``, item 5).

Re-runs P5's global DP / metric privacy / vanilla configurations (same seeds as the committed A0 re-runs) keeping the
heads, then scores (i) the virtual-client label-distribution attacker and (ii) the classifier-weight-norm attacker
against the D-1 surrogate (label-matched public records).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.attackers.item5 run --workers 12
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.attackers.item5 analyze
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from results.cia_v5.attackers import head_runs as hr

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "item5_runs"
TOLERANCE = 1e-4


def path(job: hr.Job) -> Path:
    return RUNS / f"{job.name}.json"


def execute(job: hr.Job) -> str:
    from scipy.optimize import nnls

    from experiments.frozen_head import audit, formal_cia as fc, runner
    from experiments.frozen_head.features import load_split_features
    from experiments.frozen_head.fedavg import HeadConfig, local_update, run
    from results.cia_v4.label_channel import screen as q4

    if path(job).exists():
        return f"skip {job.name}"
    started = time.time()
    chosen = fc.selection(hr.CLIENTS, job.mechanism, job.level)
    fed = runner.federation(hr.CLIENTS, runner.EVALUATION_LAYOUT, fc.PUBLIC_SIZE, audit.PUBLIC_SUBSET)
    info = audit.panel(hr.CLIENTS)
    member = fc.design()[:, job.replicate]
    included = {c for c, m in zip(info["candidates"], member) if m}
    active = [t for t in range(hr.CLIENTS) if t not in info["candidates"] or t in included]
    clip = chosen["clip_multiplier"] * runner.base_clip(hr.CLIENTS, chosen["local_epochs"], chosen["local_lr"],
                                                        fc.PUBLIC_SIZE)
    config = HeadConfig(rounds=fc.ROUNDS, local_epochs=chosen["local_epochs"], local_lr=chosen["local_lr"],
                        batch_size=runner.BATCH_SIZE, clip=clip, server_lr=chosen["server_lr"],
                        noise_multiplier=fc.noise_multiplier(job.mechanism, job.level), num_slots=len(active))
    client_seed, noise_seed, _ = fc.replicate_seeds(job.replicate)
    options = {"calibration": "metric"} if job.mechanism == "mp" else {}
    out = run(fed["head"], fed["public"].theta, fed["train"], config, client_seed=client_seed, noise_seed=noise_seed,
              active=active, evaluate={"server_test": fed["server_test"]}, record_thetas=True, **options)
    head = fed["head"]
    thetas = [fed["public"].theta, *out["thetas"]]
    train_x, train_y = load_split_features("train")
    test_x, test_y = load_split_features("test")
    scale = audit._scale(hr.CLIENTS, fc.PUBLIC_SIZE)
    pooled = [[head.loss_and_grad(t, scale(train_x[s]), train_y[s])[0] for t in thetas] for s in info["shadows"]]
    sets = q4.surrogate_sets(info, train_y, test_y, fed["public_indices"])
    labelmix = [[head.loss_and_grad(t, scale(test_x[i]), test_y[i])[0] for t in thetas] for i in sets["labelmix"]]
    # Classifier rows and biases.
    weights = [head.unpack(t) for t in thetas]
    row_norms = [np.linalg.norm(w, axis=1).tolist() for w, _ in weights]
    biases = [b.tolist() for _, b in weights]
    # Virtual clients: one per class, the public records of that class, trained from the previous head.
    px, py = scale(test_x[fed["public_indices"]]), test_y[fed["public_indices"]]
    estimates = []
    for t in range(1, len(thetas)):
        columns = []
        for c in range(hr.CLASSES):
            sel = py == c
            columns.append(local_update(head, thetas[t - 1], px[sel], py[sel], config,
                                        np.random.default_rng([client_seed, 9, t, c])) if sel.any()
                           else np.zeros(head.size))
        released = (thetas[t] - thetas[t - 1]) / config.server_lr
        weights_t, _ = nnls(np.stack(columns, axis=1), released)
        estimates.append(weights_t.tolist())
    record = {"job": {"mechanism": job.mechanism, "level": job.level, "replicate": job.replicate},
              "name": job.name, "config_key": job.config, "membership": member.astype(int).tolist(),
              "shadow_losses": pooled, "labelmix_losses": labelmix, "class_row_norms": row_norms,
              "class_biases": biases, "virtual_label_estimates": estimates,
              "shadow_class_counts": hr.class_counts(info["shadows"], train_y).tolist(),
              "final_server_test": out["accuracy"]["server_test"][-1], "seconds": round(time.time() - started, 2)}
    runner._atomic_json(path(job), record)
    return f"done {job.name} {record['seconds']}s"


def load(config: str) -> list[dict]:
    recs = sorted((json.loads(p.read_text()) for p in RUNS.glob(f"{config}_n{hr.CLIENTS}_r*.json")),
                  key=lambda r: r["job"]["replicate"])
    if len(recs) != 32:
        raise ValueError(f"{config}: {len(recs)} runs")
    return recs


def analyze() -> dict:
    from experiments.cia.audit_attacks import (GATE_LEVEL, calibrated_scores, pair_jackknife,
                                               pair_jackknife_difference, roc_auc, tpr_at_fpr,
                                               virtual_client_feature, weight_norm_feature)

    configs = ["vanilla"] + [f"{m}-mu{lv:g}" for m in ("gdp", "mp") for lv in hr.LEVELS]
    # Reproduction: P5's global DP mu 2 at 0.639 and the committed A0 re-runs' pooled losses.
    worst = 0.0
    for c in configs:
        mine, committed = load(c), hr.load_records(c)
        worst = max(worst, float(np.max(np.abs(np.array([r["shadow_losses"] for r in mine])
                                               - np.array([r["shadow_losses"] for r in committed])))))
    if worst > TOLERANCE:
        raise SystemExit(f"re-runs differ from the committed A0 runs by {worst}")
    out = {"max_shadow_loss_difference_vs_A0": worst, "configs": {}}
    for c in configs:
        recs = load(c)
        member = np.array([r["membership"] for r in recs], dtype=bool).T
        counts = np.array(recs[0]["shadow_class_counts"])
        feats = {
            "standard": np.transpose(np.array([r["shadow_losses"] for r in recs]), (1, 0, 2))[..., 1:],
            "d1_surrogate": np.transpose(np.array([r["labelmix_losses"] for r in recs]), (1, 0, 2))[..., 1:],
            "wlia_rows": weight_norm_feature(np.array([r["class_row_norms"] for r in recs]), counts),
            "wlia_bias": weight_norm_feature(np.array([r["class_biases"] for r in recs]), counts),
            "virtual_client": virtual_client_feature(np.array([r["virtual_label_estimates"] for r in recs]), counts),
        }
        feats["wlia"] = np.concatenate([feats["wlia_rows"], feats["wlia_bias"]], axis=2)
        scores = {k: calibrated_scores(v, member) for k, v in feats.items()}
        entry = {"accuracy": float(np.mean([r["final_server_test"] for r in recs]))}
        for k, s in scores.items():
            iv = pair_jackknife(s, member, roc_auc, level=GATE_LEVEL)
            entry[k] = {"auc": [iv.estimate, iv.low, iv.high], "tpr_1pct": tpr_at_fpr(s, member, 0.01),
                        "tpr_5pct": tpr_at_fpr(s, member, 0.05)}
        for k in ("wlia", "virtual_client"):
            d = pair_jackknife_difference(scores[k], member, scores["d1_surrogate"], member, roc_auc, level=GATE_LEVEL)
            entry[f"{k}_minus_d1"] = [d.estimate, d.low, d.high]
        out["configs"][c] = entry
    van = out["configs"]["vanilla"]
    joins = {}
    for k in ("wlia", "virtual_client"):
        validated = van[k]["auc"][0] >= 0.65
        beats = {m: any(out["configs"][f"{m}-mu{lv:g}"][f"{k}_minus_d1"][1] > 0 for lv in hr.LEVELS)
                 for m in ("gdp", "mp")}
        joins[k] = {"validated_on_vanilla": bool(validated), "beats_d1_on_vanilla": van[f"{k}_minus_d1"][1] > 0,
                    "beats_d1_noisy": beats,
                    "joins": bool(validated and van[f"{k}_minus_d1"][1] > 0 and all(beats.values()))}
    out["rule"] = joins
    (HERE / "item5.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run").add_argument("--workers", type=int, default=12)
    sub.add_parser("analyze")
    args = parser.parse_args()
    if args.command == "run":
        RUNS.mkdir(parents=True, exist_ok=True)
        pending = [j for j in hr.jobs() if not path(j).exists()]
        print(json.dumps({"pending": len(pending)}), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for m in pool.map(execute, pending, chunksize=4):
                print(m, flush=True)
    else:
        out = analyze()
        print("max diff vs A0", out["max_shadow_loss_difference_vs_A0"])
        for c, e in out["configs"].items():
            print(f"{c:10s} acc {e['accuracy']:.3f} " + " ".join(
                f"{k} {e[k]['auc'][0]:.3f}" for k in ("standard", "d1_surrogate", "wlia", "virtual_client")),
                  "| wlia-d1 {:+.3f} [{:+.3f},{:+.3f}] vc-d1 {:+.3f} [{:+.3f},{:+.3f}]".format(
                      *e["wlia_minus_d1"], *e["virtual_client_minus_d1"]))
        print(json.dumps(out["rule"], indent=1))


if __name__ == "__main__":
    main()
