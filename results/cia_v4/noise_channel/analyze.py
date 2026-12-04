"""Roadmap v4 Q7-0 analysis (``PROTOCOL.md``): metric privacy's noise level at 8 active clients.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.noise_channel.analyze           # Q7-0 gate
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.noise_channel.analyze interim   # Q7, Section 6.5
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.noise_channel.analyze q7        # Q7, Section 6.4

Stops unless P3's 8-IN follow-up AUC reproduces to 3 decimals (Section 4), then scores the three configurations and
writes ``analysis.json`` with the gate's reading.
"""
from __future__ import annotations

import json
import math
from statistics import NormalDist
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.cia.audit_attacks import GATE_LEVEL, _jackknife_interval, calibrated_scores, roc_auc, tpr_at_fpr
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v2.randomized_inclusion.runner import design_matrix
from results.cia_v3.robustness.analyze import block_jackknife, blocks_of, in_count_summary

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESULTS = HERE / "results"
REPLICATES = tuple(range(32))  # PROTOCOL.md Section 1, deviation 1: all 32, not the memo's 16
IN_COUNT = 8
MP, GDP, VANILLA = "q7-mp-r1x", "q7-gdp-r1x", "q7-vanilla"
NOISE_THRESHOLD = 0.65  # condition 1, top decile
SATURATION = 0.95  # condition 2, all candidates
STANDARD = tuple(range(0, 51, 5))
P3_IN8 = ("p3-gdp-r2x-in8", (0.694, 0.647, 0.742))


@dataclass
class Runs:
    config: str
    candidates: tuple[int, ...]
    top: np.ndarray  # (C,) top-decile mask
    rounds: tuple[int, ...]
    losses: np.ndarray  # (C, R, checkpoints)
    membership: np.ndarray  # (C, R)
    sigma_hat: np.ndarray | None  # (R, 50) blind noise level
    noise_std: np.ndarray | None  # (R, 50) logged metric-privacy noise std
    accuracy: np.ndarray  # (R,)
    lowest_client: np.ndarray  # (R,)


def reproduce(root=REPO / "results/cia_v3/robustness/results"):
    config, expected = P3_IN8
    auc = in_count_summary(load_audit(root, config=config))["all"]["auc"]
    got = tuple(round(auc[k], 3) for k in ("estimate", "low", "high"))
    if got != expected:
        raise SystemExit(f"reproduction failed: {config} {got} != {expected}")
    return dict(zip(("estimate", "low", "high"), got))


def sigma_hat(norms, parameters, collapsed):
    """Blind per-round noise level: released-update norm / sqrt(D); a collapsed round released nothing (0)."""
    s = np.asarray(norms, dtype=float) / np.sqrt(float(parameters))
    return np.where(np.asarray(collapsed, dtype=bool), 0.0, s)


def expected_design(replicates=REPLICATES):
    return design_matrix(32, design_seed=2, in_count=IN_COUNT)[:, list(replicates)]


def load(config, root=RESULTS, replicates=REPLICATES):
    found = {}
    for path in sorted(Path(root).glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["config"] == config and (path.parent / "complete.json").exists():
            found[m["replicate"]] = (path.parent, m)
    if sorted(found) != list(replicates):
        raise ValueError(f"{config}: complete replicates {sorted(found)}, expected {list(replicates)}")
    first = found[replicates[0]][1]
    candidates, rounds = tuple(first["candidates"]), tuple(first["checkpoint_rounds"])
    losses = np.empty((len(candidates), len(replicates), len(rounds)))
    membership = np.zeros((len(candidates), len(replicates)), dtype=bool)
    accuracy, lowest = np.empty(len(replicates)), np.empty(len(replicates))
    sig, std = [], []
    for j, r in enumerate(replicates):
        folder, m = found[r]
        if (m["design_seed"], m["replicates"], m.get("in_count"), len(m["active"])) != (2, 32, IN_COUNT, IN_COUNT):
            raise ValueError(f"{folder.name}: not the Q7-0 design")
        rows = {(x["round"], x["candidate"]): x for x in json.loads((folder / "measurements.json").read_text())}
        for c, cand in enumerate(candidates):
            membership[c, j] = cand in m["included"]
            losses[c, j] = [rows[(t, cand)]["shadow_loss"] for t in rounds]
        accuracy[j] = rows[(rounds[-1], candidates[0])]["test_accuracy"]
        result = json.loads((folder / f"{m['run_name']}.json").read_text())
        train = result["train_metrics"]
        if "dp-released-update-norm" in train["1"]:
            collapsed = [any(v for k, v in train[str(t)].items() if k.endswith("aggregation-collapsed"))
                         for t in range(1, 51)]
            sig.append(sigma_hat([train[str(t)]["dp-released-update-norm"] for t in range(1, 51)],
                                 train["1"]["dp-parameter-count"], collapsed))
        if "metric-dp-noise-stdv" in train["1"]:
            std.append([train[str(t)].get("metric-dp-noise-stdv", 0.0) for t in range(1, 51)])
        clients = result.get("client_evaluate_metrics", {}).get(str(rounds[-1]), {})
        lowest[j] = min(map(float, clients["per-client-eval_acc"])) if "per-client-eval_acc" in clients else np.nan
    if not np.array_equal(membership, expected_design(replicates)):
        raise ValueError(f"{config}: recorded inclusion differs from the 8-IN design")
    return Runs(config, candidates, np.isin(candidates, first["top_decile"]), rounds, losses, membership,
                np.array(sig) if sig else None, np.array(std) if std else None, accuracy, lowest)


def broadcast(run_feature, candidates):
    """A run-level feature (R, K) as every candidate's feature (C, R, K)."""
    x = np.asarray(run_feature, dtype=float)
    return np.broadcast_to(x[None], (candidates,) + x.shape).copy()


def standardized(x):  # kept for reports that standardize feature columns
    """Each column (last axis) standardized over all trials; label-free."""
    flat = x.reshape(-1, x.shape[-1])
    sd = flat.std(axis=0)
    return (x - flat.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def summary(features, membership, top, scores=None):
    """AUC (all candidates, top decile) with P3's block jackknife and TPR at low FPR, of the calibrated attacker on
    ``features`` or of given ``scores``."""
    scores = calibrated_scores(features, membership) if scores is None else scores
    replicates = membership.shape[1]

    def auc(mask):
        return block_jackknife(lambda k: roc_auc(scores[mask][:, k].ravel(), membership[mask][:, k].ravel()),
                               replicates)

    every = np.ones(len(membership), dtype=bool)
    out = {}
    for name, mask in (("all", every), ("top_decile", top)):
        r = auc(mask)
        out[name] = {"estimate": r.estimate, "low": r.low, "high": r.high}
    out["tpr_at_1pct_fpr"] = tpr_at_fpr(scores, membership, 0.01)
    out["tpr_at_5pct_fpr"] = tpr_at_fpr(scores, membership, 0.05)
    return out


def round_mean(run_feature):
    """A2's primary noise feature: the run's mean over rounds, one dimension (R, 1)."""
    return np.asarray(run_feature, dtype=float).mean(axis=1, keepdims=True)


def noise_shift_percent(runs):
    """Per top-decile candidate: 100 (mean sigma_hat IN - mean OUT) / mean OUT, averaged over rounds."""
    shifts = []
    for c in np.flatnonzero(runs.top):
        m = runs.membership[c]
        shifts.append(float(100 * np.mean(runs.sigma_hat[m].mean(axis=0) / runs.sigma_hat[~m].mean(axis=0) - 1)))
    return shifts


def reading(noise_top, gdp_loss_all):
    if noise_top < NOISE_THRESHOLD:
        return "no channel at 8 clients"
    if gdp_loss_all >= SATURATION:
        return "saturated"
    return "pilot passes"


def score(runs):
    c = len(runs.candidates)
    standard = [runs.rounds.index(t) for t in STANDARD]
    out = {"accuracy": float(runs.accuracy.mean()), "lowest_client": float(np.nanmean(runs.lowest_client)),
           "loss_51": summary(runs.losses, runs.membership, runs.top),
           "loss_11": summary(runs.losses[..., standard], runs.membership, runs.top)}
    if runs.sigma_hat is not None:
        noise = broadcast(round_mean(runs.sigma_hat), c)
        out["blind_noise"] = summary(noise, runs.membership, runs.top)
        out["blind_noise_50_rounds"] = summary(broadcast(runs.sigma_hat, c), runs.membership, runs.top)
        combined = calibrated_scores(runs.losses, runs.membership) + calibrated_scores(noise, runs.membership)
        out["combined"] = summary(None, runs.membership, runs.top, scores=combined)
        out["top_decile_noise_shift_percent"] = noise_shift_percent(runs)
    if runs.noise_std is not None:
        out["oracle_noise"] = summary(broadcast(round_mean(runs.noise_std), c), runs.membership, runs.top)
    return out


# ---- Q7: matched accuracy at 8 active clients (PROTOCOL.md Section 6) ----

MP_CURVE = ("q7-mp-r1x", "q7-mp-r2x", "q7-mp-r4x")
GDP_CURVE = ("q7-gdp-r1x", "q7-gdp-r2x", "q7-gdp-r4x", "q7-gdp-r8x")
INTERIM_MP, INTERIM_GDP = MP_CURVE[:2], GDP_CURVE[:2]
MARGIN = 0.03
FUTILITY = 0.01
Q7_PILOT_GATE = (0.669, 0.780)  # reproduce-first: Q7-0's committed gate statistics


def combined(runs, which="combined"):
    """Scored point for one configuration: calibrated loss (51), calibrated blind noise (round mean), or their sum."""
    c = len(runs.candidates)
    loss = calibrated_scores(runs.losses, runs.membership)
    noise = calibrated_scores(broadcast(round_mean(runs.sigma_hat), c), runs.membership)
    scores = {"combined": loss + noise, "loss": loss, "noise": noise}[which]
    return rz.Scored(scores, runs.membership, runs.accuracy)


def targets(mp_acc, gdp_acc, parts=3):
    """Accuracy-only targets at the 1/parts, ..., (parts-1)/parts points of the curves' accuracy overlap."""
    lo, hi = max(min(mp_acc), min(gdp_acc)), min(max(mp_acc), max(gdp_acc))
    if lo >= hi:
        return []
    return [round(lo + k * (hi - lo) / parts, 3) for k in range(1, parts)]


def matched_block(mech, ref, target, subset=None, resamples=2000, seed=20261203):
    """A1's matched statistic with the leave-one-block-out jackknife (the 8-IN design has no complementary pairs)."""
    if subset is not None:
        mech = [rz.Scored(p.scores[subset], p.membership[subset], p.accuracy) for p in mech]
        ref = [rz.Scored(p.scores[subset], p.membership[subset], p.accuracy) for p in ref]
    candidates, replicates = mech[0].scores.shape
    rows = np.arange(candidates)[:, None]
    estimate = rz.curve_at(mech, target) - rz.curve_at(ref, target)
    leave = [(rows, np.setdiff1d(np.arange(replicates), b)[None, :]) for b in blocks_of(replicates)]
    values = np.array([rz.curve_at(mech, target, i) - rz.curve_at(ref, target, i) for i in leave])
    if np.isnan(estimate) or np.isnan(values).any():
        gate = {"estimate": float(estimate), "low": float("nan"), "high": float("nan"), "testable": False}
    else:
        iv = _jackknife_interval(estimate, values, GATE_LEVEL)
        gate = {"estimate": iv.estimate, "low": iv.low, "high": iv.high, "testable": True}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        index = (rng.integers(0, candidates, candidates)[:, None], rng.integers(0, replicates, replicates)[None, :])
        draws.append(rz.curve_at(mech, target, index) - rz.curve_at(ref, target, index))
    draws = np.array(draws)
    finite = draws[np.isfinite(draws)]
    two_way = [float(x) for x in np.percentile(finite, [2.5, 97.5])] if len(finite) else [float("nan")] * 2
    m, r = rz.curve_at(mech, target), rz.curve_at(ref, target)
    ratio = (math.sqrt(2) * NormalDist().inv_cdf(m)) / (math.sqrt(2) * NormalDist().inv_cdf(r)) \
        if r >= 0.55 and np.isfinite(m) else None
    return {"target": target, "mechanism_auc": m, "reference_auc": r, "gate": gate,
            "two_way": {"low": two_way[0], "high": two_way[1], "bracketed": int(len(finite))}, "dprime_ratio": ratio}


def q7_reading(rows):
    testable = [r for r in rows if r["gate"]["testable"]]
    if any(r["gate"]["estimate"] >= MARGIN and r["gate"]["low"] > 0 for r in testable):
        return "metric privacy leaks more than global DP in small federations"
    if len(testable) == len(rows) == 2 and all(-MARGIN <= r["gate"]["low"] and r["gate"]["high"] <= MARGIN
                                               for r in testable):
        return "equivalent"
    return "no detectable difference"


def interim_reading(row):
    if not row["gate"]["testable"]:
        return "continue (interim target not testable)"
    return "stopped: no sign that metric privacy leaks more" if row["gate"]["estimate"] < FUTILITY else "continue"


def reproduce_pilot():
    noise = score(load(MP))["blind_noise"]["top_decile"]["estimate"]
    loss = score(load(GDP))["loss_51"]["all"]["estimate"]
    got = (round(noise, 3), round(loss, 3))
    if got != Q7_PILOT_GATE:
        raise SystemExit(f"reproduction failed: Q7-0 gate {got} != {Q7_PILOT_GATE}")
    return {"noise_top_decile_mp": got[0], "loss_all_gdp": got[1]}


def q7(interim=False):
    out = {"reproduced_p3_in8": reproduce(), "reproduced_q7_0": reproduce_pilot()}
    mp_names, gdp_names = (INTERIM_MP, INTERIM_GDP) if interim else (MP_CURVE, GDP_CURVE)
    runs = {n: load(n) for n in mp_names + gdp_names}
    acc = {n: float(r.accuracy.mean()) for n, r in runs.items()}
    out["accuracy"] = acc
    out["lowest_client"] = {n: float(np.nanmean(r.lowest_client)) for n, r in runs.items()}
    ts = targets([acc[n] for n in mp_names], [acc[n] for n in gdp_names], parts=2 if interim else 3)
    out["targets"] = ts
    top = runs[mp_names[0]].top
    for which in ("combined", "loss", "noise"):
        mech = [combined(runs[n], which) for n in mp_names]
        ref = [combined(runs[n], which) for n in gdp_names]
        out[which] = [matched_block(mech, ref, t) for t in ts]
        out[which + "_top_decile"] = [matched_block(mech, ref, t, subset=top) for t in ts]
    if interim:
        out["reading"] = interim_reading(out["combined"][0]) if ts else "continue (no accuracy overlap)"
        out["futility_threshold"] = FUTILITY
        name = "interim_analysis.json"
    else:
        out["reading"] = q7_reading(out["combined"])
        out["margin"] = MARGIN
        name = "q7_analysis.json"
    (HERE / name).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"targets": ts, "accuracy": acc, "reading": out["reading"],
                      "combined": [r["gate"] for r in out["combined"]]}, indent=1))
    return out


def main():
    result = {"reproduced_p3_in8": reproduce(), "replicates": list(REPLICATES), "active": IN_COUNT}
    for config in (MP, GDP, VANILLA):
        try:
            result[config] = score(load(config))
        except ValueError as error:
            result[config] = {"missing": str(error)}
    noise = result[MP].get("blind_noise", {}).get("top_decile", {}).get("estimate")
    loss = result[GDP].get("loss_51", {}).get("all", {}).get("estimate")
    result["gate"] = {"noise_top_decile_mp": noise, "loss_all_gdp": loss, "noise_threshold": NOISE_THRESHOLD,
                      "saturation": SATURATION,
                      "reading": None if noise is None or loss is None else reading(noise, loss)}
    (HERE / "analysis.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["gate"], indent=1))


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    {"pilot": main, "interim": lambda: q7(interim=True), "q7": q7}[mode]()
