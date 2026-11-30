"""CIA v4 Q5: the FedRep option keeps each client's head local and releases a zero head update."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.reproduce import client


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU())
        self.classifier = torch.nn.Sequential(torch.nn.Linear(6, 3), torch.nn.Softmax(dim=1))

    def forward(self, x):
        return self.classifier(self.features(x))


def _loader():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(40, 4, generator=g)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def test_fedrep_round_keeps_head_local_and_trains_body(tmp_path):
    torch.manual_seed(0)
    model = Tiny()
    received = {k: v.detach().clone() for k, v in model.state_dict().items()}
    config = {"personalization": "fedrep", "personal-state-dir": str(tmp_path), "head-epochs": 1}
    kwargs = {"epochs": 2, "learning_rate": 0.05, "weight_decay": 0.0, "device": torch.device("cpu"),
              "proximal_mu": 0.0}
    client._train_fedrep(model, _loader(), received, config, 7, kwargs, {})
    state = model.state_dict()
    keys = client._head_keys(model)
    assert keys == ["classifier.0.weight", "classifier.0.bias"]
    for k in keys:  # released head unchanged: zero head update
        assert torch.equal(state[k], received[k])
    assert not torch.equal(state["features.0.weight"], received["features.0.weight"])  # body trained
    saved = torch.load(tmp_path / "client-7.pt", weights_only=True)
    assert set(saved) == set(keys) and not torch.equal(saved[keys[0]], received[keys[0]])  # local head trained
    assert all(p.requires_grad for p in model.parameters())


def test_personal_head_is_loaded_next_round(tmp_path):
    torch.manual_seed(1)
    model = Tiny()
    config = {"personalization": "fedrep", "personal-state-dir": str(tmp_path)}
    head = {k: torch.full_like(model.state_dict()[k], 0.5) for k in client._head_keys(model)}
    torch.save(head, tmp_path / "client-3.pt")
    client._load_personal_head(model, config, 3)
    for k, v in head.items():
        assert torch.equal(model.state_dict()[k], v)


def test_fedrep_flag_off_by_default():
    assert not client._fedrep({})
    assert client._fedrep({"personalization": "fedrep"})
