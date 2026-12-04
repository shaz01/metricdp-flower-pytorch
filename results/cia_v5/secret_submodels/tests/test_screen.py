import numpy as np

from results.cia_v5.secret_submodels import screen as s


def test_partition_covers_every_coordinate_once_and_is_balanced():
    for d in s.BLOCKS:
        block = s.partition(d, 1010)
        assert set(np.unique(block)) == set(range(d))
        counts = np.bincount(block)
        assert counts.max() - counts.min() <= 1


def test_partition_is_public_and_fixed():
    assert np.array_equal(s.partition(4, 500), s.partition(4, 500))


def test_level_keys():
    assert s.level_key(s.FREE) == "free" and s.level_key(2.0) == "mu2"
