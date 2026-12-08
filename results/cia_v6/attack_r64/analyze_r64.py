"""A1 item 9: X1's "configured protection removed" rule at R = 64 (STATE.md).

Replicates 0-31 are the committed R = 32 runs, replicates 32-63 the new runs of the same design (design_seed 2; the 64-replicate design matrix
extends the 32-replicate one by prefix, which is checked here, along with each run's recorded inclusion).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack_r64.analyze_r64
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc, tpr_at_fpr
from results.cia_v2.randomized_inclusion.analysis import Audit, load_audit
from results.cia_v2.randomized_inclusion.runner import design_matrix
from results.cia_v3.robustness import analyze as p3
from results.cia_v4.every_round import analyze as q1
from results.cia_v5.dispersion_inflation import eurosat as x1
from results.cia_v5.dispersion_inflation.predict import noise_rounds, run_files

HERE = Path(__file__).resolve().parent
NEW = HERE / "results"
WITHIN = 0.02
# config -> root of the committed R = 32 replicates 0-31
OLD = {"x1-mp-r2x-inf10": x1.RESULTS, "x1-mp-r4x-inf10": x1.RESULTS, "x1-mpclip-r4x-inf10": x1.RESULTS,
       "p3-mp-r2x": q1.P3_RESULTS, "q1-mp-r4x": q1.RESULTS, "vanilla": q1.M2_RESULTS}
TWIN = {"x1-mp-r2x-inf10": "p3-mp-r2x", "x1-mp-r4x-inf10": "q1-mp-r4x", "x1-mpclip-r4x-inf10": "q1-mp-r4x"}


def complete(root: Path, config: str) -> list[Path]:
    out = []
    for m in sorted(Path(root).glob("*/manifest.json")):
        if json.loads(m.read_text())["config"] == config and (m.parent / "complete.json").exists():
            out.append(m.parent)
    return out


def load_merged(config: str) -> Audit:
    """Replicates 0-31 from the committed 32-run audit, 32-63 from the new runs, assembled into one 64-replicate Audit."""
    old = load_audit(OLD[config], config=config)
    folders = complete(NEW, config)
    design = design_matrix(64, design_seed=2)
    if not np.array_equal(design[:, :32], design_matrix(32, design_seed=2)):
        raise ValueError("design matrix is not prefix-stable")
    if not np.array_equal(old.membership, design[:, :32]):
        raise ValueError(f"{config}: committed membership differs from the design prefix")
    by_rep = {}
    for f in folders:
        man = json.loads((f / "manifest.json").read_text())
        if man["design_seed"] != 2 or man["replicates"] != 64:
            raise ValueError(f"{f}: wrong design")
        by_rep[man["replicate"]] = (f, man)
    missing = [j for j in range(32, 64) if j not in by_rep]
    if missing:
        raise ValueError(f"{config}: replicates {missing} missing")
    rounds, candidates = list(old.rounds), list(old.candidates)
    n = 32
    losses = np.empty((len(candidates), n, len(rounds)))
    surr = None if old.surrogate_losses is None else np.empty_like(losses)
    membership = np.zeros((len(candidates), n), dtype=bool)
    acc, names = np.empty(n), []
    for i, j in enumerate(range(32, 64)):
        f, man = by_rep[j]
        if list(man["checkpoint_rounds"]) != rounds or list(man["candidates"]) != candidates:
            raise ValueError(f"{config} rep {j}: checkpoint/candidate mismatch")
        rows = json.loads((f / "measurements.json").read_text())
        index = {(r["round"], r["candidate"]): r for r in rows}
        names.append(man["run_name"])
        for c, cand in enumerate(candidates):
            membership[c, i] = cand in man["included"]
            for k, t in enumerate(rounds):
                losses[c, i, k] = index[(t, cand)]["shadow_loss"]
                if surr is not None:
                    surr[c, i, k] = index[(t, cand)]["surrogate_loss"]
        acc[i] = index[(rounds[-1], candidates[0])]["test_accuracy"]
    if not np.array_equal(membership, design[:, 32:]):
        raise ValueError(f"{config}: recorded inclusion differs from design seed 2")
    return Audit(config=config, rounds=tuple(rounds), losses=np.concatenate([old.losses, losses], axis=1),
                 membership=np.concatenate([old.membership, membership], axis=1),
                 final_accuracy=np.concatenate([old.final_accuracy, acc]), released_norms=None,
                 surrogate_losses=None if surr is None else np.concatenate([old.surrogate_losses, surr], axis=1),
                 run_names=tuple(old.run_names) + tuple(names), candidates=old.candidates, top_decile=old.top_decile)


def noise_std(config: str) -> float:
    runs = list(run_files(OLD[config], config)) + list(run_files(NEW, config))
    return float(np.mean([noise_rounds(r)[0].mean() for r in runs]))


def analyze() -> dict:
    reproduced = x1.q1.reproduce()
    # R = 32 readings through the same loader, as published (X1 eurosat_analysis.json)
    v32 = p3.scored(load_audit(q1.M2_RESULTS, config="vanilla"))
    out = {"reproduced": reproduced, "vanilla_auc_32": float(roc_auc(v32.scores.ravel(), v32.membership.ravel())), "configs": {}}
    done = [c for c in OLD if len(complete(NEW, c)) == 32]
    out["pending"] = [c for c in OLD if c not in done]
    if "vanilla" not in done:
        return out
    vanilla = p3.scored(p3.standard_checkpoints(load_merged("vanilla")))
    out["vanilla_auc_64"] = float(roc_auc(vanilla.scores.ravel(), vanilla.membership.ravel()))
    for config in TWIN:
        if config not in done:
            continue
        au = load_merged(config)
        s11, s51 = p3.scored(p3.standard_checkpoints(au)), p3.scored(au)
        entry = {"accuracy": float(s11.accuracy.mean())}
        iv = pair_jackknife(s11.scores, s11.membership, roc_auc, level=GATE_LEVEL)
        diff = pair_jackknife_difference(s11.scores, s11.membership, vanilla.scores, vanilla.membership, roc_auc, level=GATE_LEVEL)
        entry.update({"auc_11": [iv.estimate, iv.low, iv.high], "auc_51": float(roc_auc(s51.scores.ravel(), s51.membership.ravel())),
                      "attacked_minus_vanilla": [diff.estimate, diff.low, diff.high],
                      "configured_protection_removed": bool(diff.low >= -WITHIN),
                      "tpr_1pct": tpr_at_fpr(s11.scores, s11.membership, 0.01), "tpr_5pct": tpr_at_fpr(s11.scores, s11.membership, 0.05)})
        # the R = 32 reading from the committed runs only
        old = p3.scored(p3.standard_checkpoints(load_audit(OLD[config], config=config)))
        d32 = pair_jackknife_difference(old.scores, old.membership, v32.scores, v32.membership, roc_auc, level=GATE_LEVEL)
        entry["attacked_minus_vanilla_r32"] = [d32.estimate, d32.low, d32.high]
        twin = TWIN[config]
        if twin in done:
            b = p3.scored(p3.standard_checkpoints(load_merged(twin)))
            entry["unattacked_auc_11"] = float(roc_auc(b.scores.ravel(), b.membership.ravel()))
            entry["noise_ratio"] = noise_std(config) / noise_std(twin)
        out["configs"][config] = entry
    (HERE / "r64_analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=1, default=float))
