"""V1: release views select the right checkpoints."""

from dataclasses import dataclass

import numpy as np

from results.cia_v5.release_policy import analyze as v1


@dataclass
class FakeAudit:
    rounds: tuple
    losses: np.ndarray
    adjusted_losses: np.ndarray | None = None


def test_views_select_checkpoints_by_round():
    losses = np.arange(2 * 3 * 51, dtype=float).reshape(2, 3, 51)
    audit = FakeAudit(tuple(range(51)), losses)
    for name, rounds in v1.VIEWS.items():
        out = v1.view(audit, rounds)
        assert out.rounds == tuple(rounds)
        np.testing.assert_array_equal(out.losses, losses[..., list(rounds)])
    assert v1.VIEWS["final"] == (50,) and len(v1.VIEWS["every10"]) == 6 and len(v1.VIEWS["every5_11"]) == 11


def test_dprime_is_zero_at_chance():
    assert abs(v1.dprime(0.5)) < 1e-12 and v1.dprime(0.76) > 0
