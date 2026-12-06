import dataclasses

import numpy as np
import torch
from PIL import Image

from experiments.reproduce.dataset.eurosat import IMAGE_SIZE
from results.cia_v5.premise.data import SkewedTransform, client_skew


def test_skew_is_fixed_per_client_and_differs_between_clients():
    assert client_skew(3) == client_skew(3)
    assert client_skew(3) != client_skew(4)
    gains, offset, sigma = client_skew(7)
    assert all(0.7 <= g <= 1.3 for g in gains) and -0.1 <= offset <= 0.1 and 0 <= sigma <= 1.5


def test_transform_applies_gains_and_can_drop_augmentation():
    image = Image.fromarray(np.full((*IMAGE_SIZE[::-1], 3), 128, dtype=np.uint8))
    t = SkewedTransform(IMAGE_SIZE, True, (0.8, 1.0, 1.2), 0.0, 0.0)
    plain = dataclasses.replace(t, augment=False)(image)
    assert plain.shape == (3, *IMAGE_SIZE[::-1])
    means = plain.mean(dim=(1, 2))
    assert torch.allclose(means, torch.tensor([0.8, 1.0, 1.2]) * 128 / 255, atol=1e-3)
