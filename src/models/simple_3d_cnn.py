"""Simple 3D CNN for skeleton-based action recognition.

Input:  (N, 1, 64, 33, 3)
Output: (N, 3) logits

Notes:
- Treats the skeleton sequence as a 3D volume: (T, V, C) = (64, 33, 3)
  where V is the landmark index and C are xyz channels.
- Uses small kernels and adaptive pooling to avoid hard-coding flatten sizes.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Simple3DCNN(nn.Module):
    def __init__(self, num_classes: int = 3, dropout: float = 0.2) -> None:
        super().__init__()

        self.features = nn.Sequential(
            # (N, 1, 64, 33, 3)
            nn.Conv3d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 1), stride=(2, 2, 1)),
            # -> (N, 16, 32, 16, 3)

            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 1), stride=(2, 2, 1)),
            # -> (N, 32, 16, 8, 3)

            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            # pool across xyz too, to reduce to a compact representation
            nn.MaxPool3d(kernel_size=(2, 2, 3), stride=(2, 2, 3)),
            # -> (N, 64, 8, 4, 1)
        )

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),  # (N, 64)
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x
