"""CIA v6 item 15: the opt-in fixed noise denominator (a secret participant count)."""
import numpy as np
from flwr.app import Array, ArrayRecord
from flwr.serverapp.strategy import FedAvg

from metricdp_pytorch.globaldp_strategy import LoggedGlobalDPServerSideFixedClipping
from metricdp_pytorch.metricdp_strategy import MetricPrivacyServerSideFixedClipping


def _make(cls, n):
    return cls(strategy=FedAvg(), noise_multiplier=0.01, clipping_norm=5.0, num_sampled_clients=n)


def test_global_dp_default_uses_reply_count_and_override_fixes_it():
    two, three = _make(LoggedGlobalDPServerSideFixedClipping, 2), _make(LoggedGlobalDPServerSideFixedClipping, 3)
    assert np.isclose(two.current_noise_stdv, 0.01 * 5 / 2)
    two.set_noise_denominator(3)
    assert np.isclose(two.current_noise_stdv, three.current_noise_stdv)


def test_metric_privacy_noise_uses_fixed_denominator():
    def stdv(strategy):
        strategy.current_distance = 2.0
        strategy.current_arrays = ArrayRecord({"w": Array(np.zeros(4, dtype=np.float32))})
        strategy._add_noise_to_aggregated_arrays(ArrayRecord({"w": Array(np.zeros(4, dtype=np.float32))}))
        return strategy.current_noise_stdv
    default = _make(MetricPrivacyServerSideFixedClipping, 2)
    fixed = _make(MetricPrivacyServerSideFixedClipping, 2)
    fixed.set_noise_denominator(3)
    assert np.isclose(stdv(default), 0.01 / 2.0 * 5 / 2)
    assert np.isclose(stdv(fixed), 0.01 / 2.0 * 5 / 3)
