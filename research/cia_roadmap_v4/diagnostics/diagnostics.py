"""Roadmap v4 zero-GPU diagnostics on committed runs (ANALYSIS.md Sections 3-5).

Z1  Can an attacker that does not know the sampling schedule recover the composite's every-round leakage?
    Schedule-blind statistics of the per-round shadow-loss drops, appended to the 11 standard checkpoints and scored
    with the v2 calibrated attacker; A1's matched statistic against metric privacy (P3 runs, design_seed 2, R = 32).
Z2  The every-round view under full participation (metric privacy at 11 against 51 checkpoints, same runs) and
    low-FPR operating points for every attacker.
Z3  Scale and structure checks: AUC differences on the d' scale, an analytic screen of correlated-noise
    factorizations under full participation, and the persistence of the client signal across rounds.

Reproduce-first (measurement standard v3): before anything new is reported, C1's composite minus metric privacy at
0.740 must give -0.095 [-0.137, -0.053], and P3's standard, every-round and 5-round sampling-aware gates
-0.122 [-0.158, -0.086], +0.097 [0.042, 0.151] and -0.065 [-0.120, -0.009], all to 3 decimals.

    PYTHONPATH="$PWD" uv run --no-sync python research/cia_roadmap_v4/diagnostics/diagnostics.py

Needs the committed run folders results/cia_v3/robustness/results/, results/cia_v2/composite/results/ and
results/cia_v2/frontier/a1/results/ (add them to a sparse worktree first). CPU, under a minute.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz
from scipy.special import logsumexp
from scipy.stats import norm

from experiments.cia.audit_attacks import (
    GATE_LEVEL, _jackknife_interval, calibrated_scores, pair_jackknife, roc_auc, tpr_at_fpr,
)
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v3.robustness import analyze as p3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TARGET = 0.740
PUBLISHED = {"c1": (-0.095, -0.137, -0.053), "p3_standard_11": (-0.122, -0.158, -0.086),
             "p3_every_round": (0.097, 0.042, 0.151), "p3_sampling_aware_11": (-0.065, -0.120, -0.009)}
MIXTURE_DELTAS = (1.0, 2.0, 3.0)


def _triple(gate):
    return tuple(round(float(gate[k]), 3) for k in ("estimate", "low", "high"))


def _check(name, got):
    if got != PUBLISHED[name]:
        raise SystemExit(f"reproduction failed for {name}: {got} != {PUBLISHED[name]}")
    return got


# ---------------------------------------------------------------- Z1: schedule-blind every-round attackers

def centered_drops(losses):
    """Per-round drops ``x_{t-1} - x_t``, centred and scaled per candidate and round over all replicates.

    Label-free: both the mean and the scale pool IN and OUT replicates. The schedule is never read."""
    d = losses[..., :-1] - losses[..., 1:]
    d = d - d.mean(axis=1, keepdims=True)
    return d / (d.std(axis=1, keepdims=True) + 1e-12)


def mixture_statistic(drops, rate, delta):
    """Log-likelihood ratio of a Bernoulli(rate) mixture of N(delta, 1) shifts against N(0, 1), summed over rounds."""
    terms = np.stack([np.full(drops.shape, np.log(1 - rate)), np.log(rate) + delta * drops - delta ** 2 / 2])
    return logsumexp(terms, axis=0).sum(axis=2)


def blind_statistics(losses, rate):
    """(candidates, replicates) statistics that use the per-round drops but not the schedule."""
    d = centered_drops(losses)
    k = int(round(rate * d.shape[2]))
    out = {"top_k": np.sort(d, axis=2)[..., -k:].sum(axis=2), "positive_mass": np.clip(d, 0, None).sum(axis=2),
           "variance": d.var(axis=2)}
    for delta in MIXTURE_DELTAS:
        out[f"mixture_lr_{delta:g}"] = mixture_statistic(d, rate, delta)
    return out


def with_feature(audit, feature, only=False):
    f = (feature - feature.mean()) / feature.std()  # one constant per configuration, membership-free
    x = f[..., None] if only else np.concatenate([p3.standard_checkpoints(audit).losses, f[..., None]], axis=2)
    return rz.Scored(calibrated_scores(x, audit.membership), audit.membership, audit.final_accuracy)


def per_round_signal(config):
    """Diagnostic only (reads the real schedule): mean centred drop in sampled IN rounds, unsampled IN rounds, OUT."""
    d = centered_drops(config.audit.losses)
    member = np.repeat(config.audit.membership[..., None], d.shape[2], axis=2)
    s = config.schedules
    sampled, unsampled, out = d[member & s], d[member & ~s], d[~member]
    edges = np.linspace(-4, 4, 61)
    histogram = {k: np.histogram(v, bins=edges, density=True)[0].tolist()
                 for k, v in (("sampled", sampled), ("in_unsampled", unsampled), ("out", out))}
    return {"level": config.name, "mean_sampled": float(sampled.mean()), "mean_in_unsampled": float(unsampled.mean()),
            "mean_out": float(out.mean()), "sd_out": float(out.std()),
            "delta_per_round": float((sampled.mean() - out.mean()) / out.std()),
            "realized_q": float(s[config.audit.membership].mean()),
            "histogram": {"edges": edges.tolist(), **histogram}}


def analytic_model(signal, rate, rounds=(50, 100, 200, 500, 1000)):
    """Gaussian model of Z1: known schedule d' = c sqrt(T q (1-q)); blind variance test d' = q (1-q) c^2 sqrt(T/2),
    with c the sampled-minus-unsampled contrast in SD units, held fixed across T (an extrapolation)."""
    rows = []
    for s in signal:
        c = s["mean_sampled"] - s["mean_in_unsampled"]
        for t in rounds:
            known = c * np.sqrt(t * rate * (1 - rate))
            blind = rate * (1 - rate) * c ** 2 * np.sqrt(t / 2)
            rows.append({"level": s["level"], "contrast": c, "T": t, "known_auc": float(norm.cdf(known / np.sqrt(2))),
                         "blind_auc": float(norm.cdf(blind / np.sqrt(2)))})
    return rows


def level_auc(scored):
    iv = pair_jackknife(scored.scores, scored.membership, roc_auc)
    return {"estimate": iv.estimate, "low": iv.low, "high": iv.high,
            "tpr_at_1pct_fpr": tpr_at_fpr(scored.scores, scored.membership, 0.01),
            "tpr_at_5pct_fpr": tpr_at_fpr(scored.scores, scored.membership, 0.05)}


def gate(points, reference, target=TARGET):
    g = rz.matched(points, reference, target, resamples=1)["gate"]
    return {"estimate": g["estimate"], "low": g["low"], "high": g["high"]}


# ---------------------------------------------------------------- Z2: every round under full participation

def paired_difference(a, b):
    """AUC(a) - AUC(b) on the same runs; leave-one-complementary-pair-out jackknife at GATE_LEVEL."""
    pairs = rz._complementary_pairs(a.membership)
    replicates = np.arange(a.scores.shape[1])

    def diff(kept):
        return (roc_auc(a.scores[:, kept].ravel(), a.membership[:, kept].ravel())
                - roc_auc(b.scores[:, kept].ravel(), b.membership[:, kept].ravel()))

    values = np.array([diff(np.setdiff1d(replicates, p)) for p in pairs])
    iv = _jackknife_interval(diff(replicates), values, GATE_LEVEL)
    return {"estimate": iv.estimate, "low": iv.low, "high": iv.high}


# ---------------------------------------------------------------- Z3: scale and structure

def dprime(auc):
    return float(np.sqrt(2) * norm.ppf(np.clip(auc, 1e-6, 1 - 1e-6)))


def _near(d, target):
    keys = [k for k in d if k.replace(".", "", 1).isdigit()]
    return d[min(keys, key=lambda k: abs(float(k) - target))]


def dprime_check():
    """Matched-accuracy AUCs from committed analysis files, re-expressed on the d' scale."""
    def load(path):
        return json.loads((REPO / path).read_text())

    re_ = load("research/cia_roadmap_v3/reanalysis/analysis.json")
    cf = load("results/cia_v3/cifar10/analysis.json")
    a1 = load("results/cia_v2/frontier/a1/analysis.json")
    rows = []

    def add(setting, target, mech, ref):
        rows.append({"setting": setting, "target": target, "mechanism_auc": mech, "reference_auc": ref,
                     "auc_diff": mech - ref, "dprime_mech": dprime(mech), "dprime_ref": dprime(ref),
                     "dprime_ratio": dprime(mech) / dprime(ref)})

    for t in (0.74, 0.66):
        d = _near(re_["reproduction_c1_vs_mp"], t)
        add("EuroSAT composite vs MP", t, d["mechanism_auc"], d["reference_auc"])
        d = _near(a1["mechanisms"]["metric-privacy"]["matched"]["all"], t)
        add("EuroSAT MP vs GDP", t, d["mechanism_auc"], d["gdp_auc"])
    for t in (0.547, 0.319):
        d = _near(cf["g_c1_standard"]["all"], t)
        add("CIFAR-10 composite vs MP", t, d["mechanism_auc"], d["gdp_auc"])
        d = _near(cf["g_a1"]["all"], t)
        add("CIFAR-10 MP vs GDP", t, d["mechanism_auc"], d["gdp_auc"])
    return rows


def _sqrt_coefficients(t):
    c = np.ones(t)
    for k in range(1, t):
        c[k] = c[k - 1] * (2 * k - 1) / (2 * k)
    return c


def correlated_noise_screen(horizons=(50, 10), bands=(2, 4, 8, 16)):
    """Factorizations A = B C of the prefix-sum workload under full participation (every client every round).

    C has non-negative entries, so the worst-case client (unit contribution every round, aligned) gives
    sens^2 = ||C 1||^2 and mu = sens / sigma. Reported: the noise multiple needed at equal mu to match DP-FedAvg's
    model error (all prefixes, and the final model), and the ratio of realized leakage SNR at matched prefix error for
    an aligned client signal (x_t = 1) and a fully decorrelated one (independent unit directions)."""
    rows = []
    for t in horizons:
        a = np.tril(np.ones((t, t)))
        c = _sqrt_coefficients(t)
        facts = {"identity (DP-FedAvg)": np.eye(t), "sqrt Toeplitz (full)": np.tril(toeplitz(c))}
        for b in bands:
            if b < t:
                cb = c.copy()
                cb[b:] = 0
                facts[f"banded sqrt, b={b}"] = np.tril(toeplitz(cb))
        base = None
        for name, cm in facts.items():
            bm = a @ np.linalg.inv(cm)
            one = cm @ np.ones(t)
            sens2 = float(one @ one)
            mse_prefix = float(np.sum(bm ** 2) * sens2 / t)
            mse_final = float(np.sum(bm[-1] ** 2) * sens2)
            scale = np.sum(bm ** 2) / np.sum(a ** 2)  # sigma_I^2 / sigma_C^2 at matched prefix error
            row = {"T": t, "factorization": name, "sens2": sens2, "mse_prefix": mse_prefix, "mse_final": mse_final,
                   "leak_snr_ratio_aligned": float(sens2 / t * scale),
                   "leak_snr_ratio_decorrelated": float(np.trace(cm.T @ cm) / t * scale)}
            base = base or row
            row["noise_ratio_prefix"] = float(np.sqrt(mse_prefix / base["mse_prefix"]))
            row["noise_ratio_final"] = float(np.sqrt(mse_final / base["mse_final"]))
            rows.append(row)
    return rows


def signal_persistence(audit):
    """Per-round IN-minus-OUT gap in raw shadow-loss drop (SD units of OUT), per candidate: is the signal in the
    round-by-round drops or in a persistent level offset?"""
    d = audit.losses[..., :-1] - audit.losses[..., 1:]
    m = audit.membership
    gap = np.array([[(d[c, m[c], t].mean() - d[c, ~m[c], t].mean()) / d[c, ~m[c], t].std()
                     for t in range(d.shape[2])] for c in range(d.shape[0])])
    lag1 = np.nanmean([np.corrcoef(g[:-1], g[1:])[0, 1] for g in gap])
    return {"config": audit.config, "mean_gap_sd": float(gap.mean()),
            "share_rounds_positive": float((gap.mean(axis=0) > 0).mean()),
            "share_candidate_rounds_positive": float((gap > 0).mean()), "lag1_autocorr": float(lag1),
            "early_gap": float(gap[:, :10].mean()), "late_gap": float(gap[:, 40:].mean())}


# ---------------------------------------------------------------- main

def main():
    reproduced = {"c1": _check("c1", tuple(round(x, 3) for x in p3.reproduce_c1()))}
    root = p3.HERE / "results"
    every = [rz.load_config(root, name) for name in p3.COMPOSITE]
    comp11 = [replace(c, audit=p3.standard_checkpoints(c.audit)) for c in every]
    mp_full = [load_audit(root, config=name) for name in p3.METRIC_PRIVACY]
    ref11 = [p3.scored(p3.standard_checkpoints(a)) for a in mp_full]
    ref51 = [p3.scored(a) for a in mp_full]

    attackers = {"standard_11": [p3.scored(c.audit) for c in comp11],
                 "every_round_known": [p3.every_round_scored(c) for c in every],
                 "sampling_aware_11": [rz.sampling_aware(c) for c in comp11],
                 "all_51": [p3.scored(c.audit) for c in every]}
    for name, published in (("standard_11", "p3_standard_11"), ("every_round_known", "p3_every_round"),
                            ("sampling_aware_11", "p3_sampling_aware_11")):
        reproduced[published] = _check(published, _triple(gate(attackers[name], ref11)))

    blind = [blind_statistics(c.audit.losses, c.sampling_rate) for c in every]
    for key in blind[0]:
        attackers[f"blind_{key}+11"] = [with_feature(c.audit, b[key]) for c, b in zip(every, blind)]
        attackers[f"blind_{key}_only"] = [with_feature(c.audit, b[key], only=True) for c, b in zip(every, blind)]
    signal = [per_round_signal(c) for c in every]
    attackers["blind_mixture_true_delta+11"] = [
        with_feature(c.audit, mixture_statistic(centered_drops(c.audit.losses), c.sampling_rate, s["delta_per_round"]))
        for c, s in zip(every, signal)]

    z1 = {name: {"vs_mp_11": gate(points, ref11), "vs_mp_51": gate(points, ref51),
                 "levels": {c.name: level_auc(p) for c, p in zip(every, points)}}
          for name, points in attackers.items()}
    z2 = {"metric_privacy_51_minus_11": {
              a.config: {"accuracy": float(a.final_accuracy.mean()), "auc_11": level_auc(r11),
                         "auc_51": level_auc(r51), "difference": paired_difference(r51, r11)}
              for a, r11, r51 in zip(mp_full, ref11, ref51)},
          "global_dp_rounds_logged": {n: len(load_audit(root, config=n).rounds)
                                      for n in ("p3-gdp-r2x-in8", "p3-gdp-r2x-in24", "p3-gdp-r2x-in24-a0")}}
    z3 = {"dprime": dprime_check(), "correlated_noise": correlated_noise_screen(),
          "persistence": [signal_persistence(a) for a in mp_full]}
    out = {"reproduced": reproduced, "target": TARGET, "z1": z1, "z1_signal": signal,
           "z1_analytic": analytic_model(signal, every[0].sampling_rate), "z2": z2, "z3": z3}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=False, default=float) + "\n")
    summary = {k: _triple(v["vs_mp_11"]) for k, v in z1.items()}
    print(json.dumps({"reproduced": reproduced, "z1_vs_mp_11": summary}, indent=1))


if __name__ == "__main__":
    main()
