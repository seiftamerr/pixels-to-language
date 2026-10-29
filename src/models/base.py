"""The Encoder interface: the single abstraction shared by ALL three tasks.

  * classification  -> uses `forward` (pooled vector)  + a linear head
  * colorization    -> uses `forward_stages` (multi-scale maps) as U-Net skip connections
  * captioning      -> uses `forward_map` (spatial grid) or `forward` (vector) for the decoder

Any class implementing this interface can be swapped in through the registry without touching
the trainer, the evaluation code or the CLI (Open/Closed + Liskov + Dependency Inversion).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module, ABC):
    #: channels of each tensor returned by `forward_stages` (coarsest last)
    stage_channels: list[int]

    @abstractmethod
    def forward_stages(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Feature maps at strides 2, 4, 8, 16, 32 (finest first)."""

    @property
    @abstractmethod
    def gradcam_layer(self) -> nn.Module:
        """Module whose OUTPUT is the last convolutional feature map (Grad-CAM target)."""

    @property
    def out_dim(self) -> int:
        return self.stage_channels[-1]

    def forward_map(self, x: torch.Tensor) -> torch.Tensor:
        """Last (coarsest) feature map, shape (B, C, H/32, W/32)."""
        return self.forward_stages(x)[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Global-average-pooled feature vector, shape (B, out_dim)."""
        return F.adaptive_avg_pool2d(self.forward_map(x), 1).flatten(1)

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)
