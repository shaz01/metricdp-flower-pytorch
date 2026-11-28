"""Zero-GPU evidence for the cohort-decoding threat and the histogram-balanced cohort defense (PROPOSAL.md).

C1  Contrastive schedule inference from shadow losses only: does removing the cross-candidate common mode, or pooling
    the drops of label-similar candidates, raise the per-round contrast between sampled and unsampled IN rounds?
    (P3 composite runs; the real schedule is read only to measure the contrast.)
C2  Upper bound for decoding one client's participation from a round's aggregate cohort label histogram, if that
    histogram were observed (with relative noise 0, 5% or 20%), given every other client's random participation
    (seed-42 layout, q = 0.25).
C3  The schedule-aware attacker's AUC if it uses a decoded schedule of per-round quality d' instead of the true one
    (the Gaussian model of ANALYSIS.md Z1; Monte Carlo for the decoded-truth correlation).

    PYTHONPATH="$PWD" uv run --no-sync python research/cia_roadmap_v4/diagnostics/cohort_decoding.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v3.robustness import analyze as p3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RATE = 0.25
ACTIVE_OTHERS = 31 / 47  # chance that another of the 48 slots is active (32 active)
KNOWN_CONTRAST = 0.438  # sampled-minus-unsampled contrast at r 0.000773 (analysis.json z1_signal)


def _stdz(d):
    d = d - d.mean(axis=1, keepdims=True)
    return d / (d.std(axis=1, keepdims=True) + 1e-12)


def _drops(losses):
    return _stdz(losses[..., :-1] - losses[..., 1:])


def contrast(config, drops):
    """Sampled IN, unsampled IN (both relative to OUT, in OUT SD units) and their difference."""
    s = config.schedules
    m = np.repeat(config.audit.membership[..., None], drops.shape[2], axis=2)
    a, b, o = drops[m & s], drops[m & ~s], drops[~m]
    return {"sampled": float((a.mean() - o.mean()) / o.std()), "unsampled": float((b.mean() - o.mean()) / o.std()),
            "contrast": float((a.mean() - b.mean()) / o.std())}


def layout():
    path = next((REPO / "results/cia_frontier/consensus_kl/results/step3").glob("*/*-in-r0.001546*/partitions.json"))
    clients = json.loads(path.read_text())["clients"]
    return {c["target"]: np.array(c["class_counts"], float) for c in clients}


def c1(configs, counts):
    rows = []
    for c in configs:
        d = _drops(c.audit.losses)
        common = np.broadcast_to(d.mean(axis=0, keepdims=True), d.shape)
        rows.append({"level": c.name, "variant": "own centering (Z1)", **contrast(c, d)})
        rows.append({"level": c.name, "variant": "minus cross-candidate common mode",
                     **contrast(c, _stdz(d - d.mean(axis=0, keepdims=True)))})
        mix = np.array([counts[int(k)] / counts[int(k)].sum() for k in c.audit.candidates])
        unit = mix / np.linalg.norm(mix, axis=1, keepdims=True)
        cos = unit @ unit.T
        np.fill_diagonal(cos, 0)
        for power in (1, 4, 16):
            w = np.clip(cos, 0, None) ** power
            w = w / w.sum(axis=1, keepdims=True)
            pooled = _stdz(np.einsum("cj,jrt->crt", w, d))
            rows.append({"level": c.name, "variant": f"label-similar pool alone, p={power}", **contrast(c, pooled)})
            rows.append({"level": c.name, "variant": f"own + 0.5 pool, p={power}",
                         **contrast(c, _stdz(d + 0.5 * pooled))})
        rows[-1]["common_mode_share"] = float(np.var(common) / np.var(d))
    return rows


def c2(candidates, counts, noise_levels=(0.0, 0.05, 0.2)):
    ids = sorted(counts)
    n = np.array([counts[i] for i in ids])
    pi = RATE * ACTIVE_OTHERS
    rows = []
    for cand in candidates:
        i = ids.index(int(cand))
        others = np.delete(n, i, axis=0)
        sigma = pi * (1 - pi) * others.T @ others
        mass = (pi * others.sum(axis=0)).mean()
        for rel in noise_levels:
            s = sigma + np.eye(n.shape[1]) * (rel * mass) ** 2 + 1e-9 * np.eye(n.shape[1])
            rows.append({"candidate": int(cand), "records": float(n[i].sum()), "relative_noise": rel,
                         "dprime_round": float(np.sqrt(n[i] @ np.linalg.solve(s, n[i])))})
    return rows


def c3(dprimes=(0.45, 0.8, 1.2, 2.0, 2.7, 3.1), rounds=50, draws=200_000, seed=0):
    rng = np.random.default_rng(seed)
    known = KNOWN_CONTRAST * np.sqrt(rounds * RATE * (1 - RATE))
    rows = [{"dprime_round": "known schedule", "corr_decoded_true": 1.0, "attack_auc_model": float(norm.cdf(known / np.sqrt(2)))}]
    for d in dprimes:
        s = rng.random(draws) < RATE
        y = d * s + rng.standard_normal(draws)
        post = RATE * norm.pdf(y - d) / (RATE * norm.pdf(y - d) + (1 - RATE) * norm.pdf(y))
        rho = float(np.corrcoef(post, s)[0, 1])
        rows.append({"dprime_round": d, "corr_decoded_true": rho, "attack_auc_model": float(norm.cdf(rho * known / np.sqrt(2)))})
    return rows


def main():
    root = p3.HERE / "results"
    configs = [rz.load_config(root, name) for name in p3.COMPOSITE]
    counts = layout()
    bound = c2(configs[0].audit.candidates, counts)
    out = {"c1_contrastive": c1(configs, counts), "c2_decoding_bound": bound, "c3_projection": c3()}
    summary = {}
    for rel in (0.0, 0.05, 0.2):
        d = np.array([r["dprime_round"] for r in bound if r["relative_noise"] == rel])
        summary[str(rel)] = {"p10": float(np.percentile(d, 10)), "median": float(np.median(d)),
                             "p90": float(np.percentile(d, 90)), "max": float(d.max())}
    out["c2_summary"] = summary
    (HERE / "cohort_decoding.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"c2_summary": summary,
                      "c3": [(r["dprime_round"], round(r["attack_auc_model"], 3)) for r in out["c3_projection"]],
                      "c1": [(r["level"][-8:], r["variant"], round(r["contrast"], 3)) for r in out["c1_contrastive"]]},
                     indent=1))


if __name__ == "__main__":
    main()
