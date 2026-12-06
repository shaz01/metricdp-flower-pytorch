from types import SimpleNamespace

import pytest

from experiments.reproduce import server
from results.cia_v2.randomized_inclusion import runner


def test_runs_pass_and_pin_the_warm_start():
    run = runner.build_runs(config="s2-warm-test", privacy="lsma", noise_ratio=0.003092, replicates=32, design_seed=2,
                            replicate_subset=[0], lsma_warm_rounds=10)[0]
    assert run.lsma_warm_rounds == 10
    assert "s2-warm-test" in run.run_name()


def test_lsma_accepts_zero_noise_and_other_modes_do_not():
    assert runner.build_runs(config="t", privacy="lsma", noise_ratio=0.0, replicates=32, design_seed=2,
                             replicate_subset=[0])
    with pytest.raises(ValueError):
        runner.build_runs(config="t", privacy="global-dp", noise_ratio=0.0, replicates=32, design_seed=2,
                          replicate_subset=[0])


def test_warm_start_switches_strategy_at_the_round():
    calls = []

    class Fake:
        def configure_train(self, r, *a):
            calls.append(("lsma", r))

        def aggregate_train(self, r, replies):
            calls.append(("lsma-agg", r))

    class FakeGDP(Fake):
        def configure_train(self, r, *a):
            calls.append(("gdp", r))

        def aggregate_train(self, r, replies):
            calls.append(("gdp-agg", r))

    original = server.create_paper_strategy
    server.create_paper_strategy = lambda **kw: FakeGDP()
    try:
        config = {"aggregation": "fedavg", "num-clients": 32, "noise-multiplier": 0.1}
        s = server.lsma_warm_start(Fake(), config, 2, SimpleNamespace(noise=123))
    finally:
        server.create_paper_strategy = original
    for r in (1, 2, 3):
        s.configure_train(r, None, None, None)
        s.aggregate_train(r, [])
    assert calls == [("gdp", 1), ("gdp-agg", 1), ("gdp", 2), ("gdp-agg", 2), ("lsma", 3), ("lsma-agg", 3)]
