"""S2 diagnostic (2026-12-05): one LSMA round against one FedAvg round from the same initial model, CPU, a few clients.

    PYTHONPATH="$PWD" uv run --no-sync python results/cia_v5/lsma_cnn/one_round_check.py <local steps, 0 = epochs> <clients>
"""
import sys, copy, numpy as np, torch
from results.cia_v2.randomized_inclusion import runner
from experiments.reproduce.eurosat_cnn import create_model
from experiments.reproduce.paper_training import train_with_adam
from experiments.cia.datasets.shadow import _labels_from_dataset
from experiments.reproduce.client import make_indexed_loader, lsma_held_classes
from metricdp_pytorch import lsma
torch.manual_seed(0)
steps = int(sys.argv[1]); K = int(sys.argv[2])
base = runner._base_module("eurosat")
model = create_model()
init = {k: v.clone() for k, v in model.state_dict().items()}
flat = lambda sd: np.concatenate([v.detach().numpy().ravel() for v in sd.values()])
def unflat(x):
    out, s = {}, 0
    for k, v in init.items():
        n = v.numel(); out[k] = torch.tensor(x[s:s+n].reshape(v.shape), dtype=v.dtype); s += n
    return out
f0 = flat(init)
fed, contrib = [], {}
for k in range(K):
    loader, _ = base.client_loaders(k, num_partitions=runner.SLOTS, partition_mode="non-iid", batch_size=32, seed=runner.LAYOUT_SEED)
    model.load_state_dict(init)
    opts = {"local_steps": steps} if steps else {}
    train_with_adam(model, loader, epochs=5, learning_rate=1e-3, device=torch.device("cpu"), **opts)
    fed.append(lsma.clip(flat(model.state_dict()) - f0, 5.0))
    labels = list(_labels_from_dataset(loader.dataset))
    for c in lsma_held_classes(labels, 10, 4):
        idx = [i for i, y in enumerate(labels) if int(y) == c]
        model.load_state_dict(init)
        train_with_adam(model, make_indexed_loader(loader.dataset, idx, batch_size=32, shuffle=True, seed=c), epochs=5, learning_rate=1e-3, device=torch.device("cpu"), **opts)
        contrib.setdefault(c, []).append(flat(model.state_dict()) - f0)
    print("client", k, "fedavg norm", np.linalg.norm(fed[-1]), "class norms", [round(float(np.linalg.norm(v[-1])),2) for v in contrib.values()], flush=True)
counts = np.array([max(len(contrib.get(c, [])), 1) for c in range(10)], float)
u_lsma = lsma.aggregate(contrib, counts, clip_bound=5.0, noise_multiplier=0.0, rng=None, size=f0.size)
u_fed = np.mean(fed, axis=0)
print("norms fedavg", np.linalg.norm(u_fed), "lsma", np.linalg.norm(u_lsma), "cos", u_fed @ u_lsma / np.linalg.norm(u_fed) / np.linalg.norm(u_lsma))
_, test = base.client_loaders(0, num_partitions=runner.SLOTS, partition_mode="non-iid", batch_size=256, seed=runner.LAYOUT_SEED)
def acc(sd):
    model.load_state_dict(sd); model.eval(); ok = n = 0; preds = []
    with torch.no_grad():
        for x, y in test:
            p = model(x).argmax(1); ok += (p == y).sum().item(); n += len(y); preds += p.tolist()
    return ok / n, np.bincount(preds, minlength=10)
for name, u in (("init", 0 * f0), ("fedavg", u_fed), ("lsma", u_lsma)):
    print(name, *acc(unflat(f0 + u)))
