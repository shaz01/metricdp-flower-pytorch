"""E4: the runner's --layout-seed flag (planning only, no data, no training)."""

from __future__ import annotations

import json
import sys

import numpy as np

from results.cia_frontier.eurosat_frontier.data import dirichlet_partitions
from results.cia_v2.randomized_inclusion import runner

BASE = ["runner", "--config", "gdp-r2x", "--privacy", "global-dp", "--noise-ratio", "0.003092", "--replicates", "16",
        "--design-seed", "2", "--replicate-subset", "0", "1", "--surrogates"]


def dry_run(monkeypatch, capsys, tmp_path, *extra):
    monkeypatch.setattr(sys, "argv", [*BASE, *extra, "--output", str(tmp_path)])
    runner.main()
    return json.loads(capsys.readouterr().out)


def commands(layout_seed=None):
    kwargs = {} if layout_seed is None else {"layout_seed": layout_seed}
    runs = runner.build_runs(config="gdp-r2x", privacy="global-dp", noise_ratio=0.003092, replicates=16, design_seed=2,
                             **kwargs)
    return [(r.run_name(), r.runner_args(output_dir="out", max_parallel_clients=8, client_cpus=1.0,
                                         checkpoint_rounds=runner.CHECKPOINT_ROUNDS), runner.manifest(r, True))
            for r in runs]


def test_default_and_explicit_42_are_identical(monkeypatch, capsys, tmp_path):
    assert commands() == commands(42)
    default = dry_run(monkeypatch, capsys, tmp_path)
    explicit = dry_run(monkeypatch, capsys, tmp_path, "--layout-seed", "42")
    assert default == explicit
    assert all("seed-42" in r["run_name"] for r in default["plan"])
    run = commands()[0]
    assert "42" in run[1] and "--layout-seed" in run[1]
    assert run[2]["layout_seed"] == run[2]["init_seed"] == 42


def test_43_changes_names_flags_and_partition(monkeypatch, capsys, tmp_path):
    plan42 = dry_run(monkeypatch, capsys, tmp_path)["plan"]
    plan43 = dry_run(monkeypatch, capsys, tmp_path, "--layout-seed", "43")["plan"]
    assert [r["run_name"] for r in plan43] == [r["run_name"].replace("seed-42", "seed-43") for r in plan42]
    assert not {r["run_name"] for r in plan42} & {r["run_name"] for r in plan43}
    # Same replicates, inclusion and noise seeds: only the layout changes.
    assert [(r["included"], r["client_seed"], r["noise_seed"]) for r in plan42] == [
        (r["included"], r["client_seed"], r["noise_seed"]) for r in plan43]
    name, args, manifest = commands(43)[0]
    flags = dict(zip(args, args[1:]))
    assert flags["--layout-seed"] == flags["--init-seed"] == "43"
    assert json.loads(flags["--partition-profile"])["partition_seed"] == 43
    assert manifest["layout_seed"] == manifest["init_seed"] == 43
    # The seed given to the partition function gives different client index sets.
    labels = tuple(np.random.default_rng(0).integers(0, 10, size=6000).tolist())
    a, b = (dirichlet_partitions(labels, 48, runner.ALPHA, seed) for seed in (42, 43))
    assert any(set(x) != set(y) for x, y in zip(a, b))


def test_evaluation_seed_is_a_parameter():
    import inspect

    for function in (runner.evaluation_sets, runner._base_module, runner.probe_halves):
        assert inspect.signature(function).parameters["layout_seed"].default == runner.LAYOUT_SEED
