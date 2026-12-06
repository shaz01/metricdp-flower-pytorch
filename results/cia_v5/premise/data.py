"""CIA v5 S4: feature-skewed EuroSAT (label-Dirichlet 0.3 plus a fixed per-client colour and blur transform).

Each canonical client ``k`` gets, drawn once from ``SeedSequence([SKEW_SEED, k])`` (public, part of the layout):
per-channel gains in [0.7, 1.3], a brightness offset in [-0.1, 0.1] and a Gaussian blur sigma in [0, 1.5]. The
transform applies to all of the client's records (training and its held-out shadow records); the server's public test
split, and so the label-matched surrogates, stay untransformed. That is the premise test: signal outside the label mix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torchvision.transforms.functional import gaussian_blur

from experiments.reproduce.dataset.eurosat import IMAGE_SIZE, EurosatDataset, RGBImageTransform
from metricdp_pytorch.utils.data import cap_indices, labels_from_records, make_indexed_loader
from metricdp_pytorch.utils.split_data import split_stratified
from results.cia_frontier.eurosat_frontier.data import DirichletEuroSAT, dirichlet_partitions

SKEW_SEED = 2026120407


def client_skew(partition_id: int) -> tuple[tuple[float, float, float], float, float]:
    rng = np.random.default_rng(np.random.SeedSequence([SKEW_SEED, int(partition_id)]))
    gains = tuple(float(g) for g in rng.uniform(0.7, 1.3, 3))
    return gains, float(rng.uniform(-0.1, 0.1)), float(rng.uniform(0.0, 1.5))


@dataclass(frozen=True)
class SkewedTransform:
    """``RGBImageTransform`` followed by the client's fixed skew (a dataclass, so augmentation can be switched off)."""

    image_size: tuple[int, int]
    augment: bool
    gains: tuple[float, float, float]
    offset: float
    sigma: float

    def __call__(self, image) -> torch.Tensor:
        x = RGBImageTransform(self.image_size, augment=self.augment)(image)
        x = x * torch.tensor(self.gains, dtype=x.dtype)[:, None, None] + self.offset
        if self.sigma > 0.05:
            x = gaussian_blur(x, kernel_size=5, sigma=self.sigma)
        return x.clamp(0.0, 1.0)


class FeatureSkewEuroSAT(DirichletEuroSAT):
    def client_loaders(self, partition_id, *, num_partitions, partition_mode, batch_size, seed,
                       partition_profile="auto", client_weights=None, dirichlet_alpha=None, max_samples=0):
        del dirichlet_alpha
        if partition_mode != "non-iid" or client_weights is not None:
            raise ValueError("This experiment requires label-Dirichlet non-IID without weights")
        layout = self._layout_seed(seed)
        split = self.dataset["train"]
        labels = labels_from_records(split, label_column="label")
        parts = dirichlet_partitions(tuple(labels), num_partitions, self.alpha, layout)
        selected = cap_indices(parts[partition_id], max_samples)
        train, test = split_stratified(labels, selected, self.train_fraction, seed=layout + partition_id)
        gains, offset, sigma = client_skew(partition_id)
        loaders = []
        for indices, augment in ((train, True), (test, False)):
            dataset = EurosatDataset(split, augment=augment)
            dataset.transform = SkewedTransform(IMAGE_SIZE, augment, gains, offset, sigma)
            loaders.append(make_indexed_loader(dataset, indices, batch_size=batch_size, shuffle=augment,
                                               seed=seed + partition_id))
        return tuple(loaders)
