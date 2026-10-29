"""CNN encoder written from scratch (random init, no pretrained weights): the BASELINE.

Layout (ResNet-style, but our own code and sizes):
    stem  : conv3x3 s2 -> BN -> ReLU                        (stride 2)
    stage1: blocks at width w,   stride 2                   (stride 4)
    stage2: blocks at width 2w,  stride 2                   (stride 8)
    stage3: blocks at width 4w,  stride 2                   (stride 16)
    stage4: blocks at width 8w,  stride 2                   (stride 32)
`residual=False` turns every block into a plain conv-BN-ReLU stack (no skip connection) so the
effect of residual connections can be measured as an architecture experiment.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.base import Encoder
from src.models.registry import register_encoder


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, residual: bool = True, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=False)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.residual = residual
        self.shortcut = nn.Identity()
        if residual and (stride != 1 or in_ch != out_ch):
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(self.drop(out)))
        if self.residual:
            out = out + self.shortcut(x)
        return self.act(out)


class ScratchCNN(Encoder):
    def __init__(
        self,
        width: int = 32,
        blocks: tuple[int, int, int, int] = (1, 2, 2, 1),
        residual: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=False)
        )
        chans = [w, 2 * w, 4 * w, 8 * w]
        stages, in_ch = [], w
        for out_ch, n in zip(chans, blocks):
            layers = [ConvBlock(in_ch, out_ch, stride=2, residual=residual, dropout=dropout)]
            layers += [ConvBlock(out_ch, out_ch, 1, residual, dropout) for _ in range(n - 1)]
            stages.append(nn.Sequential(*layers))
            in_ch = out_ch
        self.stage1, self.stage2, self.stage3, self.stage4 = stages
        self.stage_channels = [w] + chans
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_stages(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.stem(x)
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return [s0, s1, s2, s3, s4]

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.stage4


@register_encoder("scratch_cnn")
def _scratch(width: int = 32, blocks=(1, 2, 2, 1), residual: bool = True, dropout: float = 0.0, **_):
    return ScratchCNN(width=width, blocks=tuple(blocks), residual=residual, dropout=dropout)
