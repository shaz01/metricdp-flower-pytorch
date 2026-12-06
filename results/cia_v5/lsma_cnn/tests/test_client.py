from experiments.reproduce.client import lsma_held_classes


def test_held_classes_use_the_threshold():
    labels = [0] * 4 + [1] * 3 + [2] * 10
    assert lsma_held_classes(labels, 4, 4) == [0, 2]
    assert lsma_held_classes(labels, 4, 3) == [0, 1, 2]
    assert lsma_held_classes([], 3, 1) == []
