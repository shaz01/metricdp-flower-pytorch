"""CNN model plugin for the FEMNIST-by-writer experiment (CIA roadmap v6, item 10): 62 classes, 28x28 grayscale.

GroupNorm blocks as the EuroSAT model (no batch statistics, so the clipped-update DP mechanisms apply unchanged).
"""

from __future__ import annotations

import torch
from torch import nn


class FemnistCNN(nn.Module):
    """62-class CNN for grayscale 28x28 handwritten characters."""

    def __init__(self) -> None:
        super().__init__()

        def block(in_c: int, out_c: int) -> nn.Sequential:
            groups = 8 if out_c % 8 == 0 else 1
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.GroupNorm(groups, out_c),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Dropout2d(0.3),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 62), nn.Softmax(dim=1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return 62-class probabilities for grayscale 28x28 images."""
        return self.classifier(self.features(inputs))


def create_model() -> FemnistCNN:
    """Create the 62-class FEMNIST model."""
    return FemnistCNN()
