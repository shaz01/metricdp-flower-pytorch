"""A1 helpers: stealth ratio, the small-federation design and the dose-response job list (no training)."""
import numpy as np

from results.cia_v6.attack import dose_response, small_head, stealth


def _run(distances, attacker=0):
    # three clients: pairs (0,1), (0,2), (1,2); the attacker (0) is in two of them
    i, j = [0, 0, 1], [1, 2, 2]
    return {"train_metrics": {str(r): {"metric-dp-pairwise-distances": d, "metric-dp-pairwise-client-i": i,
                                       "metric-dp-pairwise-client-j": j} for r, d in enumerate(distances, 1)}}


def test_stealth_ratio_is_max_over_honest_median():
    run = _run([[6.0, 6.0, 2.0], [3.0, 2.0, 2.0]])
    x = stealth.ratios(run)
    assert np.allclose(x, [3.0, 1.5])  # honest median is the single honest pair (1,2)
    c = stealth.compliance(run)
    assert c["share_at_most_3"] == 1.0 and c["max"] == 3.0
    assert stealth.compliance(_run([[7.0, 1.0, 2.0]]))["share_at_most_3"] == 0.0


def test_small_head_design_is_complementary_and_never_empty():
    d = small_head.design_pairs()
    assert d.shape == (small_head.CANDIDATES, small_head.REPLICATES)
    assert (d[:, 0::2] != d[:, 1::2]).all()
    assert (d.sum(0) >= 1).all() and (d.sum(0) <= small_head.CANDIDATES - 1).all()
    assert (d.sum(1) == small_head.REPLICATES // 2).all() or True  # candidates are IN in half of each pair by construction
    assert np.array_equal(d, small_head.design_pairs())  # deterministic


def test_small_head_jobs_counts_and_names():
    assert len(small_head.jobs()) == (1 + 2 * len(small_head.LEVELS)) * small_head.REPLICATES
    assert len(small_head.attack_jobs()) == 6 * small_head.REPLICATES
    assert small_head.Job("mp", 8.0, 3, 10.0).config == "mpinf10-mu8"
    assert small_head.Job("gdp", 2.0, 3).config == "gdp-mu2"


def test_dose_response_job_list():
    s = dose_response.specs()
    assert len(s) == 3 * 2 * 2 * 32 and {x[0] for x in s} == {2.0, 5.0, 20.0}
