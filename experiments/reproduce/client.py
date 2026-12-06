"""Flower ClientApp for the Alzheimer MRI paper reproduction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
import torch

from experiments.reproduce.paper_loss import evaluate_model
from experiments.reproduce.paper_training import (
    cosine_decayed_lr,
    seed_training,
    train_with_adam,
)
from experiments.reproduce.seeds import run_seeds
from metricdp_pytorch.data_module import load_data_module
from metricdp_pytorch.model_module import load_model
from metricdp_pytorch.strategy_factory import UNIT_WEIGHT_KEY
from metricdp_pytorch.utils.data import make_indexed_loader
from metricdp_pytorch.utils.device import release_device_cache, resolve_device
from metricdp_pytorch.utils.runtime import runtime_config

app = ClientApp()


def _weight_metrics(run_config: Mapping[str, Any]) -> dict[str, int]:
    """Constant FedAvg weight for equal-weighted aggregation (absent by default)."""
    if str(run_config.get("aggregation-weighting", "num-examples")) == "equal":
        return {UNIT_WEIGHT_KEY: 1}
    return {}


def _local_training_options(run_config: Mapping[str, Any]) -> dict[str, Any]:
    """Optional local-training keyword arguments, passed only when the run sets them."""
    options = {}
    if "proximal-normalization" in run_config:
        options["proximal_normalization"] = str(run_config["proximal-normalization"])
    if "consensus-kl-beta" in run_config:
        options["consensus_beta"] = float(run_config["consensus-kl-beta"])
    if "local-steps" in run_config:
        options["local_steps"] = int(run_config["local-steps"])
    return options


def _capped_loader(loader, cap: int, seed: int):
    """CIA v2 B5 contribution cap: at most ``cap`` training records this round, drawn without replacement."""
    if cap <= 0 or len(loader.dataset) <= cap:
        return loader
    chosen = torch.randperm(len(loader.dataset), generator=torch.Generator().manual_seed(seed))[:cap]
    return make_indexed_loader(loader.dataset, sorted(chosen.tolist()), batch_size=loader.batch_size, shuffle=True,
                               seed=seed)


def _num_classes(model) -> int:
    return [module for module in model.modules() if isinstance(module, torch.nn.Linear)][-1].out_features


def _log_label_prior(dataset, num_classes: int) -> torch.Tensor:
    """CIA v2 B5 logit adjustment: the client's own label prior, add-one smoothed."""
    from experiments.cia.datasets.shadow import _labels_from_dataset

    counts = torch.bincount(torch.tensor(_labels_from_dataset(dataset)), minlength=num_classes).float()
    return ((counts + 1) / (counts.sum() + num_classes)).log()


def _client_round_seed(base_seed: int, client_id: int, server_round: int) -> int:
    """Derive a reproducible, distinct RNG seed for one client round."""
    return base_seed + client_id * 100_000 + server_round


def _reseed_loader(loader, seed: int) -> None:
    """Reset an indexed loader's sampler/worker generator without repartitioning."""
    generators = {
        generator
        for generator in (
            getattr(loader, "generator", None),
            getattr(getattr(loader, "sampler", None), "generator", None),
        )
        if generator is not None
    }
    for generator in generators:
        generator.manual_seed(seed)


def _client_weights(config: Mapping[str, Any]) -> Sequence[float] | None:
    """Return optional non-IID quantity weights from run configuration."""
    weights = config.get("client-weights", "")
    if not weights:
        return None
    if isinstance(weights, str):
        return [float(weight.strip()) for weight in weights.split(",") if weight.strip()]
    if not isinstance(weights, (list, tuple)):
        raise TypeError("client-weights must be a list or comma-separated string.")
    return [float(weight) for weight in weights]


def _client_data(context: Context):
    """Load this SuperNode's deterministic local train and test loaders."""
    config = runtime_config(context)
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(config["num-clients"])
    if partition_id >= num_partitions:
        raise ValueError(
            f"Partition {partition_id} is outside the configured "
            f"{num_partitions} data clients. Match num-supernodes to num-clients."
        )
    data_module = load_data_module(str(config["data-module"]), config)
    return data_module.client_loaders(
        partition_id,
        batch_size=int(config["batch-size"]),
        partition_mode=str(config["partition-mode"]),
        num_partitions=num_partitions,
        seed=run_seeds(config).layout,
        partition_profile=str(config.get("partition-profile", "auto")),
        client_weights=_client_weights(config),
        dirichlet_alpha=float(config.get("dirichlet-alpha", 0.5)),
        max_samples=int(config.get("max-client-samples", 0)),
    )


# --- CIA v4 Q5: FedRep-style personalization (default off) ---------------------------------------------------------
# With run config ``personalization = fedrep`` each client keeps the model's last linear layer (the head) in a local
# file across rounds, trains its head with the body frozen and then the body with the head frozen, and returns the
# model with the head reset to the received global head, so the released update carries the client through the body
# only. Client evaluation uses the client's own head. Without the key every path below is skipped.


def _fedrep(run_config: Mapping[str, Any]) -> bool:
    return str(run_config.get("personalization", "none")) == "fedrep"


def _head_keys(model) -> list[str]:
    """State-dict keys of the last linear layer (weight and bias)."""
    name = [n for n, module in model.named_modules() if isinstance(module, torch.nn.Linear)][-1]
    return [f"{name}.weight", f"{name}.bias"]


def _head_path(run_config: Mapping[str, Any], partition_id: int):
    from pathlib import Path

    return Path(str(run_config["personal-state-dir"])) / f"client-{partition_id}.pt"


def _load_personal_head(model, run_config: Mapping[str, Any], partition_id: int) -> None:
    path = _head_path(run_config, partition_id)
    if path.exists():
        state = model.state_dict()
        state.update(torch.load(path, map_location="cpu", weights_only=True))
        model.load_state_dict(state)


def _save_personal_head(model, run_config: Mapping[str, Any], partition_id: int) -> None:
    import os

    path = _head_path(run_config, partition_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    temporary = path.with_suffix(".tmp")
    torch.save({k: state[k].detach().cpu().clone() for k in _head_keys(model)}, temporary)
    os.replace(temporary, path)


def _set_trainable(model, keys: list[str], trainable_head: bool) -> None:
    head = set(keys)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_((name in head) == trainable_head)


def _train_fedrep(model, trainloader, received, run_config, partition_id, train_kwargs, options):
    """One FedRep round: head epochs (body frozen), body epochs (head frozen); returns the body-phase losses."""
    keys = _head_keys(model)
    _load_personal_head(model, run_config, partition_id)
    _set_trainable(model, keys, trainable_head=True)
    train_with_adam(model, trainloader, **(train_kwargs | {"epochs": int(run_config.get("head-epochs", 1))}))
    _set_trainable(model, keys, trainable_head=False)
    losses = train_with_adam(model, trainloader, **train_kwargs, **options)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.cpu()
    _save_personal_head(model, run_config, partition_id)
    state = model.state_dict()
    for k in keys:
        state[k] = received[k].clone()
    model.load_state_dict(state)
    return losses


# --- CIA v5 S2: class-sliced LSMA client (default off) -------------------------------------------------------------
# With run config ``privacy = lsma`` the client trains one copy of the received model on each class it holds (at least
# ``lsma-holder-threshold`` records) and returns each as an ``lsma-class-<c>`` ArrayRecord; ``arrays`` is the received
# model unchanged. The server (``metricdp_pytorch.lsma_strategy``) clips each class delta and averages per class.


def lsma_held_classes(labels: Sequence[int], num_classes: int, threshold: int) -> list[int]:
    counts = torch.bincount(torch.tensor(list(labels), dtype=torch.long), minlength=num_classes)
    return [c for c in range(num_classes) if int(counts[c]) >= threshold]


def _train_lsma(msg, model, trainloader, run_config, partition_id, round_seed, train_kwargs, options):
    from experiments.cia.datasets.shadow import _labels_from_dataset
    from metricdp_pytorch import lsma
    from metricdp_pytorch.lsma_strategy import class_record_name

    received = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    labels = list(_labels_from_dataset(trainloader.dataset))
    threshold = int(run_config.get("lsma-holder-threshold", lsma.HOLDER_THRESHOLD))
    records, losses = {}, []
    for c in lsma_held_classes(labels, _num_classes(model), threshold):
        indices = [i for i, y in enumerate(labels) if int(y) == c]
        loader = make_indexed_loader(trainloader.dataset, indices, batch_size=trainloader.batch_size, shuffle=True,
                                     seed=_client_round_seed(round_seed, c, 0))
        model.load_state_dict(received)
        losses += train_with_adam(model, loader, **train_kwargs, **options)
        model.cpu()
        records[class_record_name(c)] = ArrayRecord(model.state_dict())
    model.load_state_dict(received)
    return records, losses or [0.0]


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train the received global PaperCNN on one MRI client partition."""
    run_config = runtime_config(context)
    partition_id = int(context.node_config["partition-id"])
    train_config = msg.content["config"]
    round_seed = _client_round_seed(
        run_seeds(run_config).client,
        partition_id,
        int(train_config["server-round"]),
    )
    seed_training(round_seed)

    model = load_model(str(run_config["model-module"]))
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    trainloader, _ = _client_data(context)
    _reseed_loader(trainloader, round_seed)
    options = _local_training_options(run_config)
    logit_tau = float(run_config.get("logit-adjustment-tau", 0.0))
    if logit_tau > 0:
        options |= {"logit_tau": logit_tau, "log_prior": _log_label_prior(trainloader.dataset, _num_classes(model))}
    trainloader = _capped_loader(trainloader, int(run_config.get("contribution-cap", 0)), round_seed)
    device = resolve_device()
    base_learning_rate = float(train_config["lr"])
    lr_schedule = str(run_config.get("lr-schedule", "none"))
    if lr_schedule == "cosine":
        effective_learning_rate = cosine_decayed_lr(
            base_learning_rate,
            int(train_config["server-round"]),
            int(run_config["num-server-rounds"]),
        )
    elif lr_schedule == "none":
        effective_learning_rate = base_learning_rate
    else:
        raise ValueError(f"Unknown lr-schedule {lr_schedule!r}; choose 'none' or 'cosine'.")

    train_kwargs = {"epochs": int(run_config.get("local-epochs", 5)), "learning_rate": effective_learning_rate,
                    "weight_decay": float(run_config.get("weight-decay", 0.0)), "device": device,
                    "proximal_mu": float(train_config.get("proximal-mu", 0.0))}
    lsma_records = {}
    if (str(run_config.get("privacy", "")) == "lsma"  # v5 S2; warm start: ordinary training up to the switch
            and int(train_config["server-round"]) > int(run_config.get("lsma-warm-rounds", 0))):
        lsma_records, epoch_losses = _train_lsma(msg, model, trainloader, run_config, partition_id, round_seed,
                                                 train_kwargs, options)
    elif _fedrep(run_config):
        received = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        epoch_losses = _train_fedrep(model, trainloader, received, run_config, partition_id, train_kwargs, options)
    else:
        epoch_losses = train_with_adam(model, trainloader, **train_kwargs, **options)
    model.cpu()
    release_device_cache(device)
    _inflate(model, msg.content["arrays"].to_torch_state_dict(), run_config, partition_id,
             int(train_config["server-round"]))

    return Message(
        content=RecordDict(
            {
                "arrays": ArrayRecord(model.state_dict()),
                **lsma_records,
                "metrics": MetricRecord(
                    {
                        "client-id": partition_id,
                        "train_loss": epoch_losses[-1],
                        "train_loss_mean": sum(epoch_losses) / len(epoch_losses),
                        "num-examples": len(trainloader.dataset),
                        **_weight_metrics(run_config),
                    }
                ),
            }
        ),
        reply_to=msg,
    )


INFLATION_PURPOSE = 7  # CIA v5 X1: the inflating client's direction stream


def _inflate(model, received, run_config, partition_id: int, server_round: int) -> float | None:
    """CIA v5 X1 (threat model T-C), opt-in: the configured client returns ``theta + u + v``.

    ``u`` is its honest local update; ``v`` has a random Gaussian direction per floating-point array and, in the
    strategy's mean layer-wise metric, size ``lambda sqrt(2) s``, where ``s`` is the client's own update size in that
    metric (the client cannot see the others' models; ``sqrt(2) s`` estimates the honest pairwise distance). Mode
    ``alternate`` inflates in odd rounds only. Returns the size of ``v`` (None when not inflating).
    """
    client = run_config.get("inflation-client")
    if client is None or int(client) != partition_id:
        return None
    if str(run_config.get("inflation-mode", "always")) == "alternate" and server_round % 2 == 0:
        return None
    import numpy as np

    lam = float(run_config["inflation-lambda"])
    state = model.state_dict()
    keys = [k for k, v in state.items() if torch.is_floating_point(v)]
    own = float(np.mean([float(torch.linalg.vector_norm(state[k].double() - received[k].double())) for k in state]))
    size = lam * float(np.sqrt(2.0)) * own
    rng = np.random.default_rng([run_seeds(run_config).client, partition_id, server_round, INFLATION_PURPOSE])
    # Every array counts in the metric; only floating-point arrays can move, so scale them to keep the mean at size.
    per_array = size * len(state) / len(keys)
    for k in keys:
        g = rng.standard_normal(tuple(state[k].shape))
        g = g / max(float(np.linalg.norm(g)), 1e-12)
        state[k] = state[k] + torch.as_tensor(per_array * g, dtype=state[k].dtype)
    model.load_state_dict(state)
    return size


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    """Evaluate the global model on one client's held-out split."""
    run_config = runtime_config(context)
    partition_id = int(context.node_config["partition-id"])
    model = load_model(str(run_config["model-module"]))
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    if _fedrep(run_config):  # CIA v4 Q5: personalized accuracy with the client's own head
        _load_personal_head(model, run_config, partition_id)
    _, testloader = _client_data(context)
    device = resolve_device()
    metrics = evaluate_model(model, testloader, device)
    model.cpu()
    release_device_cache(device)

    return Message(
        content=RecordDict(
            {
                "metrics": MetricRecord(
                    {
                        "client-id": partition_id,
                        "eval_loss": metrics["loss"],
                        "eval_acc": metrics["accuracy"],
                        "num-examples": len(testloader.dataset),
                        **_weight_metrics(run_config),
                    }
                )
            }
        ),
        reply_to=msg,
    )
