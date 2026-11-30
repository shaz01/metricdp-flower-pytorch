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
