"""Toy, zero-GPU check of label-stratified mean aggregation (LSMA) for roadmap v5, Section 4.3.

Idealized setting, not the repository's runner: softmax regression on synthetic class-conditional Gaussians
(10 classes, 10 features), 48 clients from a label-Dirichlet(0.3) split, records iid within class, FedSGD with a
50% per-round minibatch, 50 rounds, per-item clipping C = 1, Gaussian server noise z*C.

Aggregation rules:
  fedavg : each client's record-weighted mean gradient, clipped, summed over active clients, / 48 slots
  cbal   : each client's class-balanced gradient (1/K) * sum_{c held} g_ic, clipped, summed, / 48 slots
           (within-client balancing, the family of logit adjustment and PN; it keeps the presence channel)
  lsma   : per (client, class) clipped g_ic; per-class sums + noise, divided by a once-noised holder count;
           classes combined with uniform weights (across-client normalization)

Attack: removal adjacency (48 vs 47 clients), 8 targets spread over client size, 24 IN and 24 OUT runs per target
with independent randomness; statistic = mean shadow-sample loss over checkpoints 5..50 (shadow = fresh records with
the target's label mix, 10% of its size); AUC = P(loss_IN < loss_OUT), averaged over targets. Matched-accuracy
values interpolate each target's AUC linearly in mean balanced test accuracy; intervals bootstrap the 8 targets.

Outputs: tables/toy_lsma_sweep.csv, tables/toy_lsma_matched.csv. Runtime about 7 minutes on one CPU core.
"""
import numpy as np
import pandas as pd

K, D, NCL, SLOTS = 10, 10, 48, 48
C_CLIP, LR, T, FRAC, R = 1.0, 3.0, 50, 0.5, 24
CKPT = list(range(5, 51, 5))

rng0 = np.random.default_rng(42)
MU = rng0.normal(0, 1.0, size=(K, D)) * 0.9
sizes = np.clip(rng0.lognormal(np.log(80), 0.6, NCL).astype(int), 20, 400)
mix = rng0.dirichlet(np.full(K, 0.3), NCL)


def draw(n_per_class, rng):
    ys = np.repeat(np.arange(K), n_per_class)
    return MU[ys] + rng.normal(size=(len(ys), D)), ys


def aug(X):
    return np.hstack([X, np.ones((len(X), 1))])


cl_X, cl_Y, sh_X, sh_Y = [], [], [], []
for i in range(NCL):
    x, y = draw(rng0.multinomial(sizes[i], mix[i]), rng0); cl_X.append(x); cl_Y.append(y)
    x, y = draw(rng0.multinomial(max(4, sizes[i] // 10), mix[i]), rng0); sh_X.append(x); sh_Y.append(y)
te_X, te_Y = draw(np.full(K, 300), rng0)

Xall = np.vstack([aug(x) for x in cl_X]).astype(np.float32)
Yall = np.concatenate(cl_Y)
Call = np.concatenate([np.full(len(y), i) for i, y in enumerate(cl_Y)])
gid = Call * K + Yall
order = np.argsort(gid, kind="stable")
Xall, Yall, Call, gid = Xall[order], Yall[order], Call[order], gid[order]
ug, starts, gcnt = np.unique(gid, return_index=True, return_counts=True)
g_cl, g_c = ug // K, ug % K
OH = np.eye(K, dtype=np.float32)[Yall]
teXa = aug(te_X).astype(np.float32)


def softmax(Z):
    Z = Z - Z.max(-1, keepdims=True); E = np.exp(Z); return E / E.sum(-1, keepdims=True)


def ce(W, X, y):
    P = softmax(np.einsum('nd,bkd->bnk', X, W))
    return -np.log(P[:, np.arange(len(y)), y] + 1e-12).mean(1)


def clip(v, C):
    nrm = np.sqrt((v ** 2).sum((-1, -2), keepdims=True)); return v * np.minimum(1, C / (nrm + 1e-12))


def run_batch(mech, z, active, seeds, shX, shY):
    B = len(seeds); rngs = [np.random.default_rng(s) for s in seeds]
    W = np.zeros((B, K, D + 1), np.float32)
    act_g = active[:, g_cl]
    if mech == "lsma":
        nc = np.stack([np.bincount(g_c, weights=act_g[b], minlength=K) for b in range(B)])
        nc_noisy = np.maximum(1.0, nc + np.stack([r.normal(0, 1.0, K) for r in rngs]))
    traj = np.zeros((B, len(CKPT)))
    for t in range(1, T + 1):
        M = np.stack([r.random(len(Yall)) < FRAC for r in rngs]).astype(np.float32)
        P = softmax(np.einsum('nd,bkd->bnk', Xall, W))
        Eg = ((P - OH[None]) * M[..., None])[..., None] * Xall[None, :, None, :]
        S = np.add.reduceat(Eg, starts, axis=1)
        cnt = np.add.reduceat(M, starts, axis=1)
        gmean = S / np.maximum(cnt, 1)[:, :, None, None]
        if mech in ("fedavg", "cbal"):
            if mech == "fedavg":
                ni = np.zeros((B, NCL), np.float32)
                for gi in range(len(ug)): ni[:, g_cl[gi]] += cnt[:, gi]
                w = (cnt / np.maximum(ni[:, g_cl], 1))[:, :, None, None]
            else:
                w = np.full((1, len(ug), 1, 1), 1.0 / K, np.float32)
            contrib = gmean * w
            cg = np.zeros((B, NCL, K, D + 1), np.float32)
            for gi in range(len(ug)): cg[:, g_cl[gi]] += contrib[:, gi]
            cg = clip(cg, C_CLIP) * active[:, :, None, None]
            noise = np.stack([r.normal(0, z * C_CLIP, (K, D + 1)) for r in rngs]).astype(np.float32)
            upd = (cg.sum(1) + noise) / SLOTS
        else:
            gm = clip(gmean, C_CLIP) * act_g[:, :, None, None]
            Gc = np.zeros((B, K, K, D + 1), np.float32)
            for k in range(K): Gc[:, k] = gm[:, g_c == k].sum(1)
            noise = np.stack([r.normal(0, z * C_CLIP, (K, K, D + 1)) for r in rngs]).astype(np.float32)
            upd = ((Gc + noise) / nc_noisy[:, :, None, None]).mean(1)
        W = W - LR * upd
        if t in CKPT: traj[:, CKPT.index(t)] = ce(W, shX, shY)
    acc = (np.einsum('nd,bkd->bnk', teXa, W).argmax(-1) == te_Y[None]).mean(1)
    return traj, acc


def auc(a_in, a_out):
    a_in, a_out = np.asarray(a_in), np.asarray(a_out)
    return (a_in[:, None] < a_out[None]).mean() + 0.5 * (a_in[:, None] == a_out[None]).mean()


srt = np.argsort(sizes)[::-1]
targets = list(srt[:2]) + [int(srt[int(q * (NCL - 1))]) for q in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9)]
grid = {m: [0, 0.5, 1, 2, 4] for m in ("fedavg", "cbal", "lsma")}
rows = []
for mech, zs in grid.items():
    for z in zs:
        accs, a1 = [], []
        for ti, tg in enumerate(targets):
            shX = aug(sh_X[tg]).astype(np.float32)
            actI = np.ones((R, NCL), bool); actO = actI.copy(); actO[:, tg] = False
            base = 7_000_000 + 10_000 * (ti + 1) + 1000 * zs.index(z) + 100_000 * list(grid).index(mech)
            trI, accI = run_batch(mech, z, actI, [base + r for r in range(R)], shX, sh_Y[tg])
            trO, _ = run_batch(mech, z, actO, [base + 500 + r for r in range(R)], shX, sh_Y[tg])
            accs.append(accI.mean()); a1.append(auc(trI.mean(1), trO.mean(1)))
        rows.append(dict(mech=mech, z=z, acc=float(np.mean(accs)), auc_meanloss=float(np.mean(a1)),
                         auc_meanloss_per_target=[round(float(x), 3) for x in a1]))
sweep = pd.DataFrame(rows)
sweep.to_csv("tables/toy_lsma_sweep.csv", index=False)

rng = np.random.default_rng(0)
out = []
for a_star in (0.60, 0.64, 0.655):
    vals = {}
    for m in grid:
        d = sweep[sweep.mech == m].sort_values("acc")
        A = np.array([np.array(v) for v in d.auc_meanloss_per_target])
        vals[m] = np.array([np.interp(a_star, d.acc.values, A[:, j]) for j in range(A.shape[1])])
        out.append(dict(a_star=a_star, mech=m, auc=vals[m].mean()))
    for a, b in (("lsma", "fedavg"), ("cbal", "fedavg"), ("lsma", "cbal")):
        dlt = vals[a] - vals[b]
        bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(4000)]
        out.append(dict(a_star=a_star, mech=f"{a} - {b}", auc=dlt.mean(),
                        lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
pd.DataFrame(out).to_csv("tables/toy_lsma_matched.csv", index=False)
print(sweep[["mech", "z", "acc", "auc_meanloss"]].round(3).to_string(index=False))
print(pd.DataFrame(out).round(3).to_string(index=False))
