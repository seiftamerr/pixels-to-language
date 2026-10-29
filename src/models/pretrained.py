"""torchvision ResNet encoders. `pretrained=True` -> ImageNet weights (transfer learning),
`pretrained=False` -> same architecture with random init (a fair "same network, no transfer" control).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from src.models.base import Encoder
from src.models.registry import register_encoder

_SPECS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, [64, 64, 128, 256, 512]),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1, [64, 64, 128, 256, 512]),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, [64, 256, 512, 1024, 2048]),
}


class TorchvisionResNetEncoder(Encoder):
    def __init__(self, arch: str = "resnet50", pretrained: bool = True):
        super().__init__()
        ctor, weights, channels = _SPECS[arch]
        net = ctor(weights=weights if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = net.conv1, net.bn1, net.relu, net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.stage_channels = list(channels)
        self.arch, self.pretrained = arch, pretrained

    def forward_stages(self, x: torch.Tensor) -> list[torch.Tensor]:
        s0 = self.relu(self.bn1(self.conv1(x)))  # stride 2
        s1 = self.layer1(self.maxpool(s0))       # stride 4
        s2 = self.layer2(s1)                     # stride 8
        s3 = self.layer3(s2)                     # stride 16
        s4 = self.layer4(s3)                     # stride 32
        return [s0, s1, s2, s3, s4]

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.layer4


def _register(arch: str):
    @register_encoder(arch)
    def _build(pretrained: bool = True, **_):
        return TorchvisionResNetEncoder(arch, pretrained)

    return _build


for _arch in _SPECS:
    _register(_arch)
