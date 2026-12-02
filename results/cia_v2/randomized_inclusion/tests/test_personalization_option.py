"""CIA v4 Q5: the --personalization option is default-off and the body probe scores checkpoints."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from results.cia_v2.randomized_inclusion import runner


def _runs(**kw):
    return runner.build_runs(config="t", privacy="vanilla", noise_ratio=0.0, replicates=32, design_seed=2,
                             replicate_subset=[0], **kw)


def test_default_off_leaves_args_and_manifest_unchanged():
    base, fedrep = _runs()[0], _runs(personalization="fedrep")[0]
    args = base.runner_args(output_dir=Path("/x"), max_parallel_clients=4, client_cpus=1.0)
    assert "--personalization" not in args
    assert "personalization" not in runner.manifest(base, False)
    fargs = fedrep.runner_args(output_dir=Path("/x"), max_parallel_clients=4, client_cpus=1.0)
    assert fargs[: len(args)] == args
    assert fargs[len(args):] == ("--personalization", "fedrep", "--head-epochs", "1",
                                 "--personal-state-dir", str(Path("/x") / runner.PERSONAL_HEADS))
    assert runner.manifest(fedrep, False)["personalization"]["method"] == "fedrep"


def test_committed_p3_manifests_unchanged():
    root = Path(runner.PROJECT_ROOT) / "results/cia_v3/robustness/results"
    folders = sorted(root.glob("ri-p3-mp-r1x-d2-rep0[0-3]*"))
    if not folders:
        import pytest

        pytest.skip("P3 runs not in this checkout")
    import json

    for folder in folders:
        committed = json.loads((folder / "manifest.json").read_text())
        run = runner.build_runs(config="p3-mp-r1x", privacy="metric-privacy", noise_ratio=0.001546, replicates=32,
                                design_seed=2, replicate_subset=[committed["replicate"]], checkpoint_every=1)[0]
        assert runner.manifest(run, False) == committed


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(3, 5)
        self.head = torch.nn.Linear(5, 2)

    def forward(self, x):
        return torch.softmax(self.head(torch.relu(self.body(x))), dim=1)


def test_body_features_and_probe():
    torch.manual_seed(0)
    x = torch.randn(200, 3)
    y = (x[:, 0] > 0).long()
    loader = DataLoader(TensorDataset(x, y), batch_size=32)
    net = Net()
    f, labels = runner.body_features(net, loader, "cpu")
    assert f.shape == (200, 5) and np.array_equal(labels, y.numpy())
    probe = runner.fit_probe(f[:100], labels[:100])
    loss, acc = runner.probe_loss_and_accuracy(probe, f[100:], labels[100:])
    assert loss > 0 and 0.5 < acc <= 1.0


def test_scoring_probe_is_default_off_and_evaluation_only():
    base, probe = _runs()[0], _runs(scoring="probe")[0]
    assert base.scoring == "loss" and "scoring" not in runner.manifest(base, False)
    kwargs = dict(output_dir=Path("/x"), max_parallel_clients=4, client_cpus=1.0)
    assert probe.runner_args(**kwargs) == base.runner_args(**kwargs)  # training is unchanged
    assert probe.run_name() == base.run_name()
    pinned = runner.manifest(probe, False)
    assert pinned["scoring"]["method"] == "body probe and full model"
    assert {k: v for k, v in pinned.items() if k != "scoring"} == runner.manifest(base, False)
    import pytest

    with pytest.raises(ValueError):
        _runs(scoring="other")


def test_probe_rows_full_adds_full_model_scores():
    from types import SimpleNamespace

    torch.manual_seed(0)
    x = torch.randn(200, 3)
    y = (x[:, 0] > 0).long()
    test_loader = DataLoader(TensorDataset(x, y), batch_size=32)
    shadow = DataLoader(TensorDataset(x[:20], y[:20]), batch_size=8)
    split = (np.arange(0, 200, 2), np.arange(1, 200, 2))
    run = SimpleNamespace(included=(3,))
    net = Net()
    plain = runner.probe_rows(net, test_loader, split, {3: {"shadow": shadow}}, "cpu", 1, run)
    full = runner.probe_rows(net, test_loader, split, {3: {"shadow": shadow}}, "cpu", 1, run, full=True)
    assert "full_shadow_loss" not in plain[0] and "full_test_accuracy" not in plain[0]
    assert full[0]["shadow_loss"] == plain[0]["shadow_loss"]  # the probe's numbers are unchanged
    expected = runner._loss_and_accuracy(net, shadow, "cpu")
    assert (full[0]["full_shadow_loss"], full[0]["full_shadow_accuracy"]) == expected
    assert full[0]["full_test_accuracy"] == runner._loss_and_accuracy(net, test_loader, "cpu")[1]


# ---------------------------------------------------------------- v4 Q5 Section 7: update-alignment attacker

class WideNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(3, 64)
        self.head = torch.nn.Linear(64, 2)

    def forward(self, x):
        return torch.softmax(self.head(torch.relu(self.body(x))), dim=1)


def _toy():
    torch.manual_seed(0)
    x = torch.randn(400, 3)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).long()
    test_loader = DataLoader(TensorDataset(x, y), batch_size=64)
    shadow = DataLoader(TensorDataset(x[:30] + 0.1, y[:30]), batch_size=16)
    split = (np.arange(0, 400, 2), np.arange(1, 400, 2))
    return test_loader, shadow, split


def test_scoring_alignment_is_default_off_and_evaluation_only():
    base, aligned = _runs()[0], _runs(scoring="alignment")[0]
    kwargs = dict(output_dir=Path("/x"), max_parallel_clients=4, client_cpus=1.0)
    assert aligned.runner_args(**kwargs) == base.runner_args(**kwargs)
    pinned = runner.manifest(aligned, False)
    assert pinned["scoring"]["method"].startswith("update alignment")
    assert pinned["scoring"]["surrogate_pool"] == "probe-evaluation half"
    assert {k: v for k, v in pinned.items() if k != "scoring"} == runner.manifest(base, False)


def test_probe_logits_reproduce_sklearn():
    test_loader, _, split = _toy()
    f, y = runner.body_features(WideNet(), test_loader, "cpu")
    probe = runner.fit_probe(f[split[0]], y[split[0]])
    logits = runner.probe_logits(probe, torch.as_tensor(f, dtype=torch.float64))
    assert np.allclose(torch.softmax(logits, dim=1).numpy(), probe.predict_proba(f), atol=1e-8)


def test_update_alignment_finds_the_records_own_descent():
    import copy

    test_loader, shadow, split = _toy()
    previous = WideNet()
    f, y = runner.body_features(previous, test_loader, "cpu")
    probe = runner.fit_probe(f[split[0]], y[split[0]])
    g = runner.probe_gradient(previous, probe, shadow, "cpu")
    body, _ = runner._parameters(previous)
    assert g.numel() == sum(p.numel() for p in body)  # body only: the head is excluded

    def moved(direction):
        current, offset = copy.deepcopy(previous), 0
        with torch.no_grad():
            for p in runner._parameters(current)[0]:
                p -= 0.01 * direction[offset: offset + p.numel()].view_as(p)
                offset += p.numel()
        return current

    sets = {7: {"shadow": shadow}}
    descent = runner.update_alignment(previous, moved(g), test_loader, split, sets, "cpu", full=True)
    assert descent[7]["shadow_alignment"] > 0.999
    assert set(descent[7]) == {"shadow_alignment", "full_shadow_alignment"}
    torch.manual_seed(1)
    unrelated = runner.update_alignment(previous, moved(torch.randn_like(g)), test_loader, split, sets, "cpu")
    assert abs(unrelated[7]["shadow_alignment"]) < 0.2
    assert runner._cosine(torch.zeros(3), torch.ones(3)) == 0.0


def test_pooled_label_matched_draws_from_the_pool_only():
    labels = np.array([0, 1] * 50)
    pool = np.arange(1, 100, 2).tolist() + np.arange(0, 40, 2).tolist()
    chosen = runner.pooled_label_matched(labels, pool, {0: 5, 1: 7}, seed=3)
    assert set(chosen) <= set(pool)
    assert np.bincount(labels[chosen]).tolist() == [5, 7]


def test_probe_logits_reproduce_sklearn_multiclass():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(300, 6))
    y = np.argmax(f[:, :3] + 0.3 * rng.normal(size=(300, 3)), axis=1)
    probe = runner.fit_probe(f, y)
    logits = runner.probe_logits(probe, torch.as_tensor(f))
    assert np.allclose(torch.softmax(logits, dim=1).numpy(), probe.predict_proba(f), atol=1e-8)
