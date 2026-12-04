import numpy as np

from metricdp_pytorch.seeded_noise import Canaries


def template():
    return [np.zeros((30, 40), dtype=np.float32), np.zeros(40, dtype=np.float32), np.array(3, dtype=np.int64)]


def test_insert_adds_observed_canaries_with_client_sensitivity():
    c = Canaries(5, 10, seed=1, clipping_norm=2.0)
    agg = [a.copy() for a in template()]
    c.insert(agg, template(), denominator=4)
    flat = np.concatenate([agg[0].ravel(), agg[1].ravel()])
    expected = 2.0 * c.directions[:5].sum(axis=0) / 4
    assert np.allclose(flat, expected, atol=1e-6)
    assert agg[2] == 3  # integer buffers untouched


def test_cosines_separate_observed_from_unobserved_without_noise():
    c = Canaries(5, 50, seed=2, clipping_norm=1.0)
    agg = [a.copy() for a in template()]
    c.insert(agg, template(), denominator=1)
    out = c.cosines(agg)
    assert min(out["canary-cos-observed"]) > 0.3
    assert max(abs(x) for x in out["canary-cos-unobserved"]) < 0.2


def test_canary_models_are_at_clipping_norm():
    c = Canaries(3, 3, seed=3, clipping_norm=5.0)
    for m in c.models(template()):
        flat = np.concatenate([m[0].ravel(), m[1].ravel()])
        assert np.isclose(np.linalg.norm(flat), 5.0, rtol=1e-4)


def test_directions_fixed_by_seed():
    a, b = Canaries(2, 2, 7, 1.0), Canaries(2, 2, 7, 1.0)
    a._setup(template()); b._setup(template())
    assert np.array_equal(a.directions, b.directions)
