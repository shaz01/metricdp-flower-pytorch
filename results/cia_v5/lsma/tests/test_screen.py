"""Design checks of the S1 screen (no datasets: the frozen-head features are not loaded)."""

import numpy as np

from results.cia_v5.lsma import screen


def test_design_has_64_replicates_in_complementary_pairs_and_block1_is_p5():
    from experiments.frozen_head import formal_cia as fc

    d = screen.design()
    assert d.shape == (32, 64)
    assert all((d[:, 2 * p] != d[:, 2 * p + 1]).all() for p in range(32))
    np.testing.assert_array_equal(d[:, :32], fc.design())
    assert (d.sum(axis=1) == 32).all()


def test_seeds_are_private_per_replicate():
    seeds = [screen.replicate_seeds(j) for j in range(64)]
    flat = [s for pair in seeds for s in pair]
    assert len(set(flat)) == len(flat)
    a = screen.mechanism_rng(3, 5, "counts").random()
    b = screen.mechanism_rng(35, 5, "counts").random()
    assert a != b


def test_configs_and_levels():
    assert screen.configs("mp") == ["mp-mu0.5", "mp-mu1", "mp-mu2", "mp-mu4"]
    assert screen.configs("lsma")[-1] == "lsma-free"
    assert len(screen.jobs()) == (7 * 5 + 4) * 64
    assert screen.z_of(screen.FREE) == 0.0


def test_tuning_grid_sizes():
    assert len(screen.GRIDS["lsma1"]) == 10 and len(screen.GRIDS["lsmak"]) == 24
    assert len(screen.tune_jobs()) == 2 * 34 * 4 * 2
