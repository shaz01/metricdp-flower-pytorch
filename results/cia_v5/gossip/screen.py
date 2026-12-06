"""Roadmap v5 V0: analytic screen of gossip training with local noise against a curious non-neighbour (``STATE.md``).

Linear-Gaussian model along the target's signal direction. Node ``i`` holds a scalar model ``x_i``; each round it
takes one local step towards its optimum ``theta_i*`` and adds local noise, then the nodes average with a doubly
stochastic gossip matrix ``W``:

    x_t = W ((1 - a) x_{t-1} + a theta* - xi_t),   xi_t ~ N(0, s^2 I),   x_0 = 0.

Central DP-FedAvg is ``W = J = 11^T / n`` with noise on the mean (``s = sqrt(n) s_c``). IN gives the target node the
optimum ``delta``, OUT the population optimum 0; the other nodes' optima are independent ``N(0, tau^2)`` unknown to the
attacker (its own is known). The attacker observes the models of its closed neighbourhood every round (central: the
global model every round) and uses the optimal likelihood ratio, so ``d'^2 = Dmu^T Sigma^-1 Dmu``.

Calibration: ``delta`` such that the central attacker's AUC equals Q1's global-DP every-round AUC at 0.740 accuracy
(0.721, ``results/cia_v4/every_round/analysis.json``); gossip noise ``s`` such that the mean final squared error of
the node models equals central DP's (matched consensus accuracy).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v5.gossip.screen
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
N, T = 32, 50
STEP = 0.2  # a = eta h: the signal's level offset builds up over about 10 rounds (v4 Z3: rounds 1-10)
CENTRAL_NOISE = 1.0  # s_c, the unit
GATE_REDUCTION = 0.05
TAU_RATIOS = (0.0, 0.1)  # attacker-unknown spread of others' optima along the target's direction / delta (0: primary)
# Data heterogeneity for the accuracy match: the other clients' optima are fixed (the attacker's reference runs share
# them, so they are not unknown to it) but spread like the target's, so a graph that mixes slowly pays in accuracy.
HETEROGENEITY_RATIOS = (1.0, 0.5, 0.0)  # spread of all optima / delta in the accuracy (1: primary; 0: homogeneous)
STEPS = (0.1, 0.2, 0.4)  # sensitivity of the step size
GRAPH_SEED = 2026120403


# ------------------------------------------------------------------------------------------------ graphs

def metropolis(adjacency: np.ndarray) -> np.ndarray:
    a = np.asarray(adjacency, dtype=bool)
    np.fill_diagonal(a, False)
    deg = a.sum(axis=1)
    w = np.zeros(a.shape)
    for i, j in zip(*np.nonzero(a)):
        w[i, j] = 1.0 / (1 + max(deg[i], deg[j]))
    w[np.diag_indices_from(w)] = 1.0 - w.sum(axis=1)
    return w


def ring(n: int, k: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for d in range(1, k // 2 + 1):
            a[i, (i + d) % n] = a[(i + d) % n, i] = True
    return a


def random_regular(n: int, d: int, seed: int) -> np.ndarray:
    """Configuration model with restarts until simple and connected."""
    rng = np.random.default_rng(seed)
    while True:
        stubs = rng.permutation(np.repeat(np.arange(n), d)).reshape(-1, 2)
        a = np.zeros((n, n), dtype=bool)
        ok = True
        for i, j in stubs:
            if i == j or a[i, j]:
                ok = False
                break
            a[i, j] = a[j, i] = True
        if ok and np.isfinite(distances(a, 0)).all():
            return a


def exponential(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    k = 1
    while k < n:
        for i in range(n):
            a[i, (i + k) % n] = a[(i + k) % n, i] = True
        k *= 2
    return a


def distances(adjacency: np.ndarray, source: int) -> np.ndarray:
    a = np.asarray(adjacency, dtype=bool)
    dist = np.full(len(a), np.inf)
    dist[source] = 0
    frontier = [source]
    while frontier:
        nxt = []
        for i in frontier:
            for j in np.flatnonzero(a[i]):
                if dist[j] == np.inf:
                    dist[j] = dist[i] + 1
                    nxt.append(j)
        frontier = nxt
    return dist


def graphs() -> dict[str, np.ndarray]:
    return {"ring (degree 2)": ring(N, 2), "ring lattice (degree 4)": ring(N, 4),
            "random 4-regular": random_regular(N, 4, GRAPH_SEED), "exponential (degree 9)": exponential(N),
            "complete": ~np.eye(N, dtype=bool)}


# ------------------------------------------------------------------------------------------------ the model

def propagators(w: np.ndarray, step: float, rounds: int = T) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """``P[t][u] = M^{t-u} W`` contributions: returns ``G_t = sum_{u<=t} M^{t-u} W`` and the list of ``M^k W``."""
    m = (1 - step) * w
    powers = [w]
    for _ in range(rounds - 1):
        powers.append(m @ powers[-1])
    g, acc = [], np.zeros_like(w)
    for t in range(rounds):
        acc = m @ acc + w
        g.append(acc.copy())
    return g, powers


def noise_covariance(w, step, noise, rounds=T) -> list[list[np.ndarray]]:
    """``C[t][u] = Cov(x_t, x_u)`` (n x n, ``u >= t``) of the noise part, by the recursion ``x_t = M x_{t-1} + W xi``."""
    m = (1 - step) * w
    q = noise ** 2 * w @ w.T
    diag = []
    c = np.zeros_like(w)
    for _ in range(rounds):
        c = m @ c @ m.T + q
        diag.append(c)
    out = [[None] * rounds for _ in range(rounds)]
    for t in range(rounds):
        block = diag[t]
        out[t][t] = block
        for u in range(t + 1, rounds):
            block = block @ m.T
            out[t][u] = block
    return out


def observation_moments(w, observed, target, attacker, *, step, noise, tau, rounds=T, cache=None):
    """IN-minus-OUT mean difference per unit ``delta`` and covariance of the stacked observations."""
    key = (id(w), tuple(observed), step, noise, rounds)
    if cache is not None and key in cache:
        stacked, base = cache[key]
    else:
        g, _ = propagators(w, step, rounds)
        s = np.zeros((len(observed), len(w)))
        s[np.arange(len(observed)), observed] = 1.0
        k = len(observed)
        stacked = np.vstack([step * s @ g[t] for t in range(rounds)])
        blocks = noise_covariance(w, step, noise, rounds)
        base = np.zeros((rounds * k, rounds * k))
        for t in range(rounds):
            for u in range(t, rounds):
                b = s @ blocks[t][u] @ s.T
                base[t * k:(t + 1) * k, u * k:(u + 1) * k] = b
                base[u * k:(u + 1) * k, t * k:(t + 1) * k] = b.T
        if cache is not None:
            cache[key] = (stacked, base)
    dmu = stacked[:, target]
    cov = base.copy()
    if tau > 0:
        p = np.full(len(w), tau ** 2)
        p[[target, attacker]] = 0.0
        cov += (stacked * p) @ stacked.T
    return dmu, cov


def dprime_per_delta2(dmu, cov) -> float:
    return float(dmu @ np.linalg.solve(cov + 1e-12 * np.eye(len(cov)), dmu))


def auc_from_dprime(d: float) -> float:
    return float(norm.cdf(d / math.sqrt(2)))


def central_d(delta, *, step, tau_ratio, rounds=T) -> float:
    w = np.full((N, N), 1.0 / N)
    dmu, cov = observation_moments(w, [0], 1, 0, step=step, noise=CENTRAL_NOISE * math.sqrt(N),
                                   tau=tau_ratio * delta, rounds=rounds)
    return delta * math.sqrt(dprime_per_delta2(dmu, cov))


def calibrate_delta(target_auc: float, *, step, tau_ratio) -> float:
    d_target = math.sqrt(2) * norm.ppf(target_auc)
    f = lambda x: central_d(x, step=step, tau_ratio=tau_ratio) - d_target  # noqa: E731
    return brentq(f, 1e-6, 1e4) if f(1e4) > 0 else math.nan


def final_mse(w, noise, tau, step, rounds=T) -> float:
    """Mean over nodes of E[(x_{i,T} - mean theta*)^2], all optima iid N(0, tau^2), noise s per node."""
    g, powers = propagators(w, step, rounds)
    variance = noise ** 2 * np.mean(np.sum([np.sum(p ** 2, axis=1) for p in powers], axis=0))
    bias = step * g[-1] - np.full_like(w, 1.0 / len(w))
    return float(variance + tau ** 2 * np.mean(np.sum(bias ** 2, axis=1)))


def matched_noise(w, spread, step) -> float | None:
    central = final_mse(np.full((N, N), 1.0 / N), CENTRAL_NOISE * math.sqrt(N), spread, step)
    floor = final_mse(w, 0.0, spread, step)
    unit = final_mse(w, 1.0, spread, step) - floor
    return None if floor >= central else math.sqrt((central - floor) / unit)


# ------------------------------------------------------------------------------------------------ the screen

def screen(target_auc: float, step: float, tau_ratio: float, heterogeneity: float) -> dict:
    delta = calibrate_delta(target_auc, step=step, tau_ratio=tau_ratio)
    if math.isnan(delta):
        return {"delta": None, "calibration": "central attacker cannot reach the target AUC", "graphs": {}, "rows": [],
                "central_auc": None}
    tau = tau_ratio * delta
    central = central_d(delta, step=step, tau_ratio=tau_ratio)
    rows, summary = [], {}
    attacker = 0
    for name, adj in graphs().items():
        w = metropolis(adj)
        noise = matched_noise(w, heterogeneity * delta, step)
        if noise is None:
            summary[name] = {"testable": False}
            continue
        dist = distances(adj, attacker)
        observed = [attacker] + [int(j) for j in np.flatnonzero(adj[attacker])]
        aucs, cache = {}, {}
        for target in range(N):
            if target == attacker:
                continue
            dmu, cov = observation_moments(w, observed, target, attacker, step=step, noise=noise, tau=tau, cache=cache)
            d = delta * math.sqrt(dprime_per_delta2(dmu, cov))
            aucs[target] = auc_from_dprime(d)
            rows.append({"graph": name, "step": step, "tau_ratio": tau_ratio, "heterogeneity": heterogeneity,
                         "target": target,
                         "distance": int(dist[target]), "auc": aucs[target], "dprime": d,
                         "dprime_ratio": d / central, "central_auc": auc_from_dprime(central),
                         "tpr_1pct": float(norm.sf(norm.isf(0.01) - d)), "tpr_5pct": float(norm.sf(norm.isf(0.05) - d)),
                         "matched_noise_per_node": noise})
        far = [aucs[t] for t in aucs if dist[t] >= 2]
        near = [aucs[t] for t in aucs if dist[t] == 1]
        median_far = float(np.median(far)) if far else float("nan")
        summary[name] = {"testable": True, "matched_noise_per_node": noise,
                         "noise_relative_to_central_local_equivalent": noise / (CENTRAL_NOISE * math.sqrt(N)),
                         "median_auc_distance_ge_2": median_far,
                         "median_auc_neighbours": float(np.median(near)) if near else None,
                         "max_distance": int(dist.max()),
                         "reduction_vs_central": auc_from_dprime(central) - median_far if far else None}
    return {"delta": delta, "tau": tau, "central_auc": auc_from_dprime(central), "graphs": summary, "rows": rows}


def main() -> dict:
    q1 = json.loads((REPO / "results/cia_v4/every_round/analysis.json").read_text())
    target_auc = float(q1["matched"]["51_vs_51_all"]["0.740"]["reference_auc"])
    results = {f"step{step:g}_tau{r:g}_het{h:g}": screen(target_auc, step, r, h)
               for step in STEPS for r in TAU_RATIOS for h in HETEROGENEITY_RATIOS}
    primary_key = f"step{STEP:g}_tau{TAU_RATIOS[0]:g}_het{HETEROGENEITY_RATIOS[0]:g}"
    primary = results[primary_key]
    testable = {g: s for g, s in primary["graphs"].items() if s["testable"] and g != "complete"}
    reductions = {g: s["reduction_vs_central"] for g, s in testable.items()}
    passed = any(r is not None and r >= GATE_REDUCTION for r in reductions.values())
    outcome = "not testable" if not testable else ("pass" if passed else "fail")
    rows = [r for res in results.values() for r in res.pop("rows")]
    tables = HERE / "tables"
    tables.mkdir(exist_ok=True)
    with (tables / "gossip_screen.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = {"calibration_central_auc_q1_gdp_0.740": target_auc, "primary": primary_key,
           "gate": {"rule": "median AUC over targets at distance >= 2 at least 0.05 below central, any graph",
                    "reductions": reductions, "outcome": outcome}, "results": results}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    out = main()
    print(json.dumps(out["gate"], indent=1))
    for key, res in out["results"].items():
        if not res["graphs"]:
            print(key, res.get("calibration"))
            continue
        print(key, round(res["central_auc"], 3), {g: (round(s["median_auc_distance_ge_2"], 3),
                                                       round(s["noise_relative_to_central_local_equivalent"], 2))
                                                   if s["testable"] else "nt" for g, s in res["graphs"].items()})
