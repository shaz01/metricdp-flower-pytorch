"""Flower ServerApp for the paper reproduction's utility experiments.

This module deliberately has no client-inference-attack roles, shadow data, or
IN/OUT runs. It selects one paper strategy, starts federated training, and can
optionally persist the Flower metric histories.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import Result

from experiments.reproduce.detailed_evaluation import evaluate_state_dict
from experiments.reproduce.paper_loss import make_evaluate_fn
from experiments.reproduce.paper_strategies import create_paper_strategy

# Optional local-training options (set only by experiments that use them; absent keys
# leave the run config, the strategy and the result metadata unchanged).
LOCAL_TRAINING_KEYS = ("proximal-mu", "proximal-normalization", "consensus-kl-beta", "local-steps")
from experiments.reproduce.paper_training import create_initial_model, seed_training
from experiments.reproduce.seeds import SEED_KEYS, run_seeds
from metricdp_pytorch.data_module import load_data_module
from metricdp_pytorch.dp_diagnostics import LeaveOneOutResidualLogging
from metricdp_pytorch.model_module import load_model
from metricdp_pytorch.seeded_noise import set_noise_seed
from metricdp_pytorch.utils.device import resolve_device
from metricdp_pytorch.utils.runtime import runtime_config

app = ServerApp()



def _plain_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Convert Flower metric values into JSON-compatible Python scalars."""
    return {
        str(key): value.item() if hasattr(value, "item") else value
        for key, value in metrics.items()
    }


def _runtime_metadata() -> dict[str, Any]:
    """Return reproducibility metadata captured by the process doing the run."""
    packages = {}
    for package in ("flwr", "numpy", "scikit-learn", "torch", "torchvision"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "unavailable"
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "unavailable", None

    device = resolve_device()
    device_name = str(device)
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": packages,
        "device": str(device),
        "device_name": device_name,
        "git_commit": commit,
        "git_dirty": dirty,
        "python_executable": sys.executable,
    }


def _require_trained_arrays(result: Result, *, run_name: str) -> None:
    """Raise a clear error if this run never produced a trained model.

    Flower's own Strategy.start() only assigns result.arrays inside its
    aggregation-succeeded branch (`if agg_arrays is not None: result.arrays =
    agg_arrays`) -- it never falls back to initial_arrays. If every single
    round's aggregate_train call is skipped (e.g. Flower's own
    DifferentialPrivacyServerSideFixedClipping.aggregate_train discards the
    whole round on any client error, and every round hits a client error
    under sustained GPU pressure), result.arrays stays at Result()'s bare
    empty default for the entire run -- not even the initial model.
    Downstream code (result.arrays.to_torch_state_dict() then
    model.load_state_dict(state_dict)) would otherwise crash on this with a
    confusing "Missing key(s) in state_dict" RuntimeError that gives no hint
    the real problem is zero successful training rounds, not a code bug.
    """
    if not result.arrays:
        raise RuntimeError(
            f"{run_name}: no round in this run ever successfully aggregated "
            "(result.arrays is empty). This happens when every single "
            "round's aggregation was skipped due to client errors -- check "
            "for sustained client failures (e.g. GPU OOM) throughout the "
            "run rather than retrying blindly."
        )


def checkpoint_model_path(output_dir: Path, run_name: str, round_number: int) -> Path:
    """Return the model-checkpoint path for one aggregated server round."""
    return output_dir / f"{run_name}.round-{round_number}.pt"


def _checkpointing_evaluate_fn(
    evaluate_fn: Callable[[int, ArrayRecord], MetricRecord],
    *,
    output_dir: Path,
    run_name: str,
    checkpoint_rounds: set[int],
) -> Callable[[int, ArrayRecord], MetricRecord]:
    """Decorate server evaluation to persist selected round models."""

    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        if server_round in checkpoint_rounds:
            path = checkpoint_model_path(output_dir, run_name, server_round)
            torch.save(arrays.to_torch_state_dict(), path)
            print(f"Round {server_round} checkpoint written to {path}")
        return evaluate_fn(server_round, arrays)

    return evaluate


def result_to_dict(result: Result, metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize ordinary FL train/evaluation histories; no CIA fields."""

    def history(values: Mapping[int, MetricRecord]) -> dict[str, dict[str, Any]]:
        return {
            str(round_number): _plain_metrics(metrics)
            for round_number, metrics in sorted(values.items())
        }

    return {
        "metadata": dict(metadata),
        "train_metrics": history(result.train_metrics_clientapp),
        "client_evaluate_metrics": history(result.evaluate_metrics_clientapp),
        "server_evaluate_metrics": history(result.evaluate_metrics_serverapp),
    }


RESIDUAL_KEYS = ("num-slots", "residual-center", "residual-rho", "residual-quantile", "residual-rho-min",
                 "residual-rho-max", "residual-bit-noise-std")


def residual_clipping_strategy(config):
    """WP6: residual clipping around the previous released update (``--privacy residual-clipping``)."""
    from metricdp_pytorch.residual_clipping_strategy import ResidualClippingServerSide
    from metricdp_pytorch.strategy_factory import make_base_strategy

    base = make_base_strategy(str(config["aggregation"]), num_clients=int(config["num-clients"]),
                              fraction_evaluate=float(config.get("fraction-evaluate", 1.0)),
                              weighting=str(config.get("aggregation-weighting", "num-examples")))
    adaptive = "residual-quantile" in config
    return ResidualClippingServerSide(
        base, noise_multiplier=float(config["noise-multiplier"]), num_slots=int(config["num-slots"]),
        center=str(config["residual-center"]),
        rho=None if adaptive else float(config["residual-rho"]),
        target_quantile=float(config["residual-quantile"]) if adaptive else None,
        initial_rho=float(config["clipping-norm"]) if adaptive else None,
        minimum_rho=float(config["residual-rho-min"]) if adaptive else None,
        maximum_rho=float(config["residual-rho-max"]) if adaptive else None,
        bit_noise_std=float(config["residual-bit-noise-std"]) if adaptive else None,
        seed=int(config.get("seed", 42)),
    )


def private_median_strategy(config):
    """WP3: metric privacy with a privately tracked median client distance (``--privacy private-median``)."""
    from metricdp_pytorch.private_metric_strategy import PrivateMedianMetricPrivacyServerSideFixedClipping
    from metricdp_pytorch.strategy_factory import make_base_strategy

    base = make_base_strategy(str(config["aggregation"]), num_clients=int(config["num-clients"]),
                              fraction_evaluate=float(config.get("fraction-evaluate", 1.0)),
                              weighting=str(config.get("aggregation-weighting", "num-examples")))
    bit_noise = config.get("median-bit-noise-std")
    return PrivateMedianMetricPrivacyServerSideFixedClipping(
        base, noise_multiplier=float(config["noise-multiplier"]), clipping_norm=float(config["clipping-norm"]),
        num_slots=int(config["num-slots"]), initial_quantile=float(config["median-quantile"]),
        minimum_quantile=float(config["median-quantile-min"]), maximum_quantile=float(config["median-quantile-max"]),
        bit_noise_std=None if bit_noise is None else float(bit_noise), seed=int(config.get("seed", 42)),
    )


def subsampled_strategy(config):
    """CIA v2 B1: global DP with Poisson client sampling (``--privacy subsampled-global-dp``)."""
    from metricdp_pytorch.strategy_factory import make_base_strategy
    from metricdp_pytorch.subsampled_dp_strategy import PoissonSampledGlobalDP

    base = make_base_strategy(str(config["aggregation"]), num_clients=int(config["num-clients"]),
                              fraction_evaluate=float(config.get("fraction-evaluate", 1.0)),
                              weighting=str(config.get("aggregation-weighting", "num-examples")))
    return PoissonSampledGlobalDP(base, noise_multiplier=float(config["noise-multiplier"]),
                                  clipping_norm=float(config["clipping-norm"]), num_clients=int(config["num-clients"]),
                                  sampling_rate=float(config["sampling-rate"]), seed=int(config.get("seed", 42)))


def require_all_clients(strategy, expected: int):
    """Stop the run as soon as a round has a failed client or fewer than ``expected`` replies.

    Flower's strategies aggregate whatever replies arrive, so a client whose training fails (for example out of GPU
    memory on a shared server) silently drops out of that round. For a membership audit that changes who took part.
    """
    aggregate = strategy.aggregate_train

    def checked(server_round, replies):
        replies = list(replies)
        failed = sum(reply.has_error() for reply in replies)
        # A sampling strategy (B1) sends to a subset each round and records its size.
        wanted = getattr(strategy, "sampled_this_round", None)
        wanted = expected if wanted is None else wanted
        if failed or len(replies) != wanted:
            raise RuntimeError(f"round {server_round}: {len(replies) - failed} of {wanted} clients trained "
                               f"({failed} failed); stopping the run instead of aggregating without them")
        return aggregate(server_round, replies)

    strategy.aggregate_train = checked
    return strategy


def lsma_holder_matrix(config: Mapping[str, Any]):
    """CIA v5 S2: which classes each data client holds (at least ``lsma-holder-threshold`` records)."""
    import numpy as np

    from experiments.cia.datasets.shadow import _labels_from_dataset
    from metricdp_pytorch import lsma

    data_module = load_data_module(str(config["data-module"]), config)
    rows = []
    for partition_id in range(int(config["num-clients"])):
        loader, _ = data_module.client_loaders(
            partition_id, batch_size=int(config["batch-size"]), partition_mode=str(config["partition-mode"]),
            num_partitions=int(config["num-clients"]), seed=run_seeds(config).layout,
            partition_profile=str(config.get("partition-profile", "auto")),
            dirichlet_alpha=float(config.get("dirichlet-alpha", 0.5)),
            max_samples=int(config.get("max-client-samples", 0)))
        rows.append(np.bincount(np.asarray(_labels_from_dataset(loader.dataset), dtype=int),
                                minlength=int(config.get("num-classes", 10))))
    return lsma.holder_sets(np.array(rows), int(config.get("lsma-holder-threshold", lsma.HOLDER_THRESHOLD)))


def lsma_strategy(config: Mapping[str, Any]):
    """CIA v5 S2: LSMA with the holder counts released once (noise seed, purpose 6, as on the head)."""
    import numpy as np

    from metricdp_pytorch import lsma
    from metricdp_pytorch.strategy_factory import make_strategy

    noise = float(config.get("lsma-count-noise", lsma.COUNT_NOISE))
    released = lsma.release_counts(lsma_holder_matrix(config), np.random.default_rng([run_seeds(config).noise, 6]),
                                   noise=noise)
    return make_strategy("fedavg", "lsma", num_clients=int(config["num-clients"]),
                         fraction_evaluate=float(config.get("fraction-evaluate", 1.0)),
                         noise_multiplier=float(config.get("noise-multiplier", 0.0)),
                         clipping_norm=float(config.get("clipping-norm", 5.0)), lsma_counts=released)


def lsma_warm_start(lsma_strategy_, config: Mapping[str, Any], warm: int, seeds):
    """CIA v5 S2 warm start: rounds 1..``warm`` run global DP at the same noise multiplier, later rounds LSMA.

    The global DP phase draws its noise from the run's noise seed; the LSMA phase from an independent stream
    (``[noise seed, 8]``), so the phases never reuse noise. Evaluation is LSMA's (FedAvg's) throughout.
    """
    import numpy as np

    gdp = create_paper_strategy(aggregation=str(config["aggregation"]), privacy="global-dp",
                                num_clients=int(config["num-clients"]),
                                fraction_evaluate=float(config.get("fraction-evaluate", 1.0)),
                                noise_multiplier=float(config.get("noise-multiplier", 0.0)),
                                clipping_norm=float(config.get("clipping-norm", 5.0)),
                                weighting=str(config.get("aggregation-weighting", "num-examples")))
    set_noise_seed(gdp, seeds.noise)
    set_noise_seed(lsma_strategy_, int(np.random.SeedSequence([seeds.noise, 8]).generate_state(1)[0]))
    if bool(config.get("log-noise-diagnostics", False)):
        gdp.log_noise_diagnostics = True
    lsma_configure, lsma_aggregate = lsma_strategy_.configure_train, lsma_strategy_.aggregate_train

    def configure_train(server_round, arrays, train_config, grid):
        return (gdp.configure_train if server_round <= warm else lsma_configure)(server_round, arrays, train_config,
                                                                               grid)

    def aggregate_train(server_round, replies):
        return (gdp.aggregate_train if server_round <= warm else lsma_aggregate)(server_round, replies)

    lsma_strategy_.configure_train, lsma_strategy_.aggregate_train = configure_train, aggregate_train
    return lsma_strategy_


def make_run_strategy(config: Mapping[str, Any]):
    """Build the configured strategy, with its server noise seeded and logged as configured."""
    influence = {}
    if str(config["privacy"]) == "influence-noise":
        influence = {
            "influence_fraction": float(config["influence-fraction"]),
            "influence_cap": float(config["influence-cap"]),
            "seed": int(config.get("seed", 42)),
        }
    if "proximal-mu" in config:
        influence["proximal_mu"] = float(config["proximal-mu"])
    if str(config["privacy"]) == "residual-clipping":
        strategy = residual_clipping_strategy(config)
    elif str(config["privacy"]) == "private-median":
        strategy = private_median_strategy(config)
    elif str(config["privacy"]) == "subsampled-global-dp":
        strategy = subsampled_strategy(config)
    elif str(config["privacy"]) == "lsma":  # CIA v5 S2 (opt-in)
        strategy = lsma_strategy(config)
    else:
        strategy = create_paper_strategy(
            **influence,
            aggregation=str(config["aggregation"]),
            privacy=str(config["privacy"]),
            num_clients=int(config["num-clients"]),
            fraction_evaluate=float(config.get("fraction-evaluate", 1.0)),
            noise_multiplier=float(config.get("noise-multiplier", 0.01)),
            clipping_norm=float(config.get("clipping-norm", 5.0)),
            weighting=str(config.get("aggregation-weighting", "num-examples")),
        )
    if int(config.get("noise-denominator", 0)) > 0:  # CIA v6 item 15: secret participant count; absent otherwise
        if str(config["privacy"]) not in ("global-dp", "metric-privacy"):
            raise ValueError("noise-denominator applies to global-dp and metric-privacy only")
        strategy.set_noise_denominator(int(config["noise-denominator"]))
    if bool(config.get("metric-distance-on-clipped", False)):  # CIA v5 X1 repair (a); absent otherwise
        if str(config["privacy"]) != "metric-privacy":
            raise ValueError("metric-distance-on-clipped applies to metric-privacy only")
        strategy.distance_on_clipped = True
    if int(config.get("canary-count", 0)) > 0:  # CIA v5 X2: canary audit; absent otherwise
        from metricdp_pytorch.seeded_noise import Canaries

        if not hasattr(strategy, "_noisy_copy"):
            raise ValueError("canaries need a seeded server-side DP strategy")
        strategy.canaries = Canaries(int(config["canary-count"]), int(config.get("canary-unobserved", 200)),
                                     int(config["canary-seed"]), float(config.get("clipping-norm", 5.0)))
        if bool(config.get("canary-in-distance", False)):
            if str(config["privacy"]) != "metric-privacy":
                raise ValueError("canary-in-distance applies to metric-privacy only")
            strategy.canaries_in_distance = True
    seeds = run_seeds(config)
    if seeds.noise_explicit:
        set_noise_seed(strategy, seeds.noise)
    warm = int(config.get("lsma-warm-rounds", 0))
    if str(config["privacy"]) == "lsma" and warm > 0:  # CIA v5 S2 warm-start pilot (opt-in)
        strategy = lsma_warm_start(strategy, config, warm, seeds)
        if hasattr(strategy, "reseed_sampling"):  # B1: the client sample is private randomness too
            strategy.reseed_sampling(seeds.noise)
    if bool(config.get("log-noise-diagnostics", False)):
        strategy.log_noise_diagnostics = True
    if bool(config.get("log-loo-residuals", False)):
        strategy = LeaveOneOutResidualLogging(strategy)
    if bool(config.get("require-all-clients", False)):
        strategy = require_all_clients(strategy, int(config["num-clients"]))
    return strategy


def run(
        grid: Grid,
        config: Mapping[str, Any],
        *,
        evaluate_fn: Callable[[int, ArrayRecord], MetricRecord] | None = None,
        initial_arrays: ArrayRecord | None = None,
) -> Result:
    """Run one ordinary paper utility/convergence experiment.

    ``main`` supplies the paper's validation-pretrained arrays for FedAvgM,
    FedOpt, and FedYogi. Direct callers may provide their own arrays; otherwise
    this function falls back to a randomly initialized configured model.
    """
    if initial_arrays is None:
        seed_training(run_seeds(config).init)
        initial_arrays = ArrayRecord(
            load_model(str(config["model-module"])).state_dict()
        )

    strategy = make_run_strategy(config)
    return strategy.start(
        grid=grid,
        initial_arrays=initial_arrays,
        train_config=ConfigRecord(
            {
                "lr": float(config["learning-rate"])
            }
        ),
        num_rounds=int(config["num-server-rounds"]),
        evaluate_fn=evaluate_fn,
    )


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run one reproduction server experiment without CIA evaluation."""
    config = runtime_config(context)
    seeds = run_seeds(config)
    data_module = load_data_module(str(config["data-module"]), config)
    validation_loader, final_testloader = data_module.server_loaders(
        batch_size=int(config.get("initialization-batch-size", 32)),
        seed=seeds.layout,
        max_samples=int(config.get("max-test-samples", 0)),
    )
    model_factory = lambda: load_model(str(config["model-module"]))
    initial_model, initialization_losses = create_initial_model(
        str(config["aggregation"]),
        validation_loader,
        seed=seeds.init,
        epochs=int(config.get("initialization-epochs", 20)),
        learning_rate=float(config.get("initialization-learning-rate", 1e-3)),
        model_factory=model_factory,
    )

    output_dir = config.get("output-dir")
    run_name = config.get("run-name")
    save_model = bool(config.get("save-model", False))
    evaluate_fn = make_evaluate_fn(
        final_testloader, model_factory=model_factory
    )
    checkpoint_rounds = {
        int(round_number) for round_number in config.get("checkpoint-rounds", [])
    }
    if checkpoint_rounds:
        if not output_dir or not run_name:
            raise ValueError("Checkpoint rounds require output-dir and run-name.")
        destination = Path(str(output_dir))
        destination.mkdir(parents=True, exist_ok=True)
        evaluate_fn = _checkpointing_evaluate_fn(
            evaluate_fn,
            output_dir=destination,
            run_name=str(run_name),
            checkpoint_rounds=checkpoint_rounds,
        )

    result = run(
        grid,
        config,
        evaluate_fn=evaluate_fn,
        initial_arrays=ArrayRecord(initial_model.state_dict()),
    )

    if output_dir and run_name:
        destination = Path(str(output_dir))
        destination.mkdir(parents=True, exist_ok=True)
        metadata = {
            "run_name": str(run_name),
            "data_module": str(config["data-module"]),
            "model_module": str(config["model-module"]),
            "partition_mode": str(config.get("partition-mode", "unknown")),
            "partition_profile": str(config.get("partition-profile", "auto")),
            "privacy": str(config["privacy"]),
            "aggregation": str(config["aggregation"]),
            "aggregation_weighting": str(config.get("aggregation-weighting", "num-examples")),
            "seed": int(config.get("seed", 0)),
            "num_clients": int(config["num-clients"]),
            "rounds": int(config["num-server-rounds"]),
            "local_epochs": int(config.get("local-epochs", 5)),
            "batch_size": int(config.get("batch-size", 32)),
            "weight_decay": float(config.get("weight-decay", 0.0)),
            "lr_schedule": str(config.get("lr-schedule", "none")),
            "initialization_batch_size": int(
                config.get("initialization-batch-size", 32)
            ),
            "max_client_samples": int(config.get("max-client-samples", 0)),
            "max_test_samples": int(config.get("max-test-samples", 0)),
            "client_weights": str(config.get("client-weights", "")),
            "dirichlet_alpha": float(config.get("dirichlet-alpha", 0.5)),
            "noise_multiplier": float(config.get("noise-multiplier", 0.01)),
            "clipping_norm": float(config.get("clipping-norm", 5.0)),
            **({"influence_fraction": float(config["influence-fraction"]),
                "influence_cap": float(config["influence-cap"])}
               if str(config["privacy"]) == "influence-noise" else {}),
            **({"log_loo_residuals": True}
               if bool(config.get("log-loo-residuals", False)) else {}),
            **({"log_noise_diagnostics": True}
               if bool(config.get("log-noise-diagnostics", False)) else {}),
            **{key.replace("-", "_"): int(config[key]) for key in SEED_KEYS if key in config},
            **{key.replace("-", "_"): config[key] for key in RESIDUAL_KEYS if key in config},
            **{key.replace("-", "_"): config[key] for key in LOCAL_TRAINING_KEYS if key in config},
            "initialization_pretrained": bool(initialization_losses),
            "initialization_epochs": len(initialization_losses),
            "initialization_final_loss": (
                initialization_losses[-1] if initialization_losses else None
            ),
            **_runtime_metadata(),
        }
        path = destination / f"{run_name}.json"
        serialized_result = result_to_dict(result, metadata)
        # allow_nan=True (json's default): a diverged high-noise run can still
        # carry a stray NaN/Inf metric even with the evaluate_model/
        # aggregate_train divergence guards, and json.load/json.loads parse
        # NaN/Infinity back in fine. Refusing to write here would discard the
        # full round-by-round history over one bad value.
        path.write_text(
            json.dumps(serialized_result, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Experiment result written to {path}")

        evaluation_path = destination / f"{run_name}.evaluation.json"
        predictions_path = destination / f"{run_name}.predictions.npz"
        checkpoint_path = destination / f"{run_name}.pt"
        _require_trained_arrays(result, run_name=str(run_name))
        state_dict = result.arrays.to_torch_state_dict()

        # Always checkpoint before evaluating, regardless of --save-model:
        # detailed evaluation runs after training in the same process and
        # can fail for reasons unrelated to training itself (data-loading
        # flakiness, disk errors, ...). Without this, such a failure would
        # force redoing the full -- possibly many-hour -- training run just
        # to retry evaluation. detailed_evaluation.py's evaluate_saved_model
        # (and its `python -m experiments.reproduce.detailed_evaluation` CLI)
        # can resume evaluation alone from this checkpoint instead. Left in
        # place if evaluate_state_dict raises; cleaned up below on success
        # unless the caller explicitly asked to keep it via --save-model.
        torch.save(state_dict, checkpoint_path)

        evaluate_state_dict(
            state_dict=state_dict,
            run=serialized_result,
            run_json_path=path,
            evaluation_json_path=evaluation_path,
            predictions_path=predictions_path,
            data_module=data_module,
            model=model_factory(),
            class_names=getattr(data_module, "class_names", ()),
        )
        print(
            "Detailed evaluation written to "
            f"{evaluation_path} and {predictions_path}"
        )

        if not save_model:
            checkpoint_path.unlink(missing_ok=True)
