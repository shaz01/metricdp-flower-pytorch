"""The generalized matched statistic equals the committed one on AUC; the clipped bootstrap stays in [0, 1]."""

import numpy as np

from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v4.paper import build_tables as bt


def _points(seed, shifts, accuracies):
    rng = np.random.default_rng(seed)
    membership = np.zeros((8, 8), dtype=bool)
    for j in range(0, 8, 2):
        chosen = rng.permutation(8)[:4]
        membership[chosen, j] = True
        membership[:, j + 1] = ~membership[:, j]
    out = []
    for shift, acc in zip(shifts, accuracies):
        scores = rng.standard_normal((8, 8)) + shift * membership
        out.append(rz.Scored(scores, membership, acc + 0.01 * rng.standard_normal(8)))
    return out


def test_matched_metric_equals_rz_matched_on_auc():
    mech = _points(0, (0.2, 0.5, 1.0), (0.6, 0.7, 0.8))
    ref = _points(1, (0.3, 0.6, 1.2), (0.62, 0.72, 0.82))
    ref = [rz.Scored(r.scores, mech[0].membership, r.accuracy) for r in ref]
    ref = [rz.Scored(np.random.default_rng(i).standard_normal((8, 8)) + s * mech[0].membership, mech[0].membership,
                     r.accuracy) for i, (r, s) in enumerate(zip(ref, (0.3, 0.6, 1.2)))]
    want = rz.matched(mech, ref, 0.7, resamples=50)
    got = bt.matched_metric(mech, ref, 0.7, two_way=True, resamples=50)
    for k in ("estimate", "low", "high"):
        assert np.isclose(got[k], want["gate"][k], equal_nan=True)
    assert np.allclose(got["two_way"], [want["two_way"]["low"], want["two_way"]["high"]])


def test_clipped_bootstrap_bounds():
    p = _points(2, (5.0,), (0.9,))[0]
    lo, hi = bt.clipped_pair_bootstrap(p.scores, p.membership, resamples=200)
    assert 0 <= lo <= hi <= 1
