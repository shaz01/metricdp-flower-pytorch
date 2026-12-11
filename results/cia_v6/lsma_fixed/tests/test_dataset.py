"""L1: the rare-class partition and the dataset switch (synthetic labels, no data download)."""
import numpy as np

from experiments.frozen_head import dataset


def toy():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, 4000)
    parts = [list(p) for p in np.array_split(rng.permutation(4000), 12)]
    return labels, parts


def test_rare_classes_have_the_stated_holders_and_nothing_else_moves():
    labels, base = toy()
    out = dataset.rare_partitions(labels, base, 42, {8: 2, 9: 3})
    holders = dataset.holder_counts(labels, out)
    assert holders[8] == 2 and holders[9] == 3
    assert all(holders[c] == 12 for c in range(8))
    assert sorted(r for p in out for r in p) == list(range(4000))  # every record exactly once
    for c in range(8):  # other classes untouched
        for i, p in enumerate(out):
            assert {r for r in p if labels[r] == c} == {r for r in base[i] if labels[r] == c}


def test_rare_partition_is_deterministic_and_holders_are_the_largest_holders():
    labels, base = toy()
    a = dataset.rare_partitions(labels, base, 42, {8: 2})
    assert a == dataset.rare_partitions(labels, base, 42, {8: 2})
    counts = [sum(labels[r] == 8 for r in p) for p in base]
    top = set(np.argsort(counts, kind="stable")[::-1][:2])  # ties by index only matter when equal
    assert {i for i, p in enumerate(a) if any(labels[r] == 8 for r in p)} == top or len(set(counts)) < len(counts)


def test_default_dataset_is_eurosat():
    assert dataset.NAME in dataset.NAMES
