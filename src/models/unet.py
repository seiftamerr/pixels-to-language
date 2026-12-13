"""Task 2.1 model: U-Net colorizer whose ENCODER is the Task 1.2 encoder.

                 input (gray, 3ch) --------------------------------------------.
                       |                                                       |
   encoder stages:   s0 (/2) --------------------------------------.         |
                       s1 (/4) ---------------------------.        |         |
                         s2 (/8) ------------------.      |        |         |
                           s3 (/16) ---------.     |      |        |         |
                             s4 (/32) -> up -> cat -> up -> cat -> up -> cat -> up -> cat -> up -> cat -> head -> ab
Decoder blocks: bilinear x2 upsample -> concat skip -> (conv3x3-BN-ReLU) x 2.
Bilinear upsampling + conv is used instead of transposed convolutions to avoid checkerboard artefacts.
The head predicts 2 channels (a, b) with tanh, i.e. ab / 110 in [-1, 1]; L is copied from the input.

Because it only relies on `Encoder.forward_stages` + `stage_channels`, any registered encoder
(scratch CNN, ResNet-18/34/50) plugs in unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base import Encoder
from src.models.loading import build_encoder_from_cfg, set_trainable


def conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
                         nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.convs = nn.Sequential(conv_bn_relu(in_ch + skip_ch, out_ch), conv_bn_relu(out_ch, out_ch))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convs(torch.cat([x, skip], dim=1))


class UNetColorizer(nn.Module):
    def __init__(self, encoder: Encoder, decoder_channels=(256, 128, 64, 48, 32), freeze_encoder: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        if len(decoder_channels) != 5:
            raise ValueError("decoder_channels needs 5 values (strides 16, 8, 4, 2, 1)")
        self.encoder = encoder
        ch = list(encoder.stage_channels)          # [s0, s1, s2, s3, s4]
        skips = [ch[3], ch[2], ch[1], ch[0], 3]     # the last skip is the gray input image itself
        blocks, in_ch = [], ch[4]
        for skip_ch, out_ch in zip(skips, decoder_channels):
            blocks.append(UpBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch
        self.decoder = nn.ModuleList(blocks)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(in_ch, 2, 1)
        self.freeze_encoder = freeze_encoder
        set_trainable(self.encoder, not freeze_encoder)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()  # a frozen encoder must keep its BatchNorm statistics
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0, s1, s2, s3, s4 = self.encoder.forward_stages(x)
        y = self.drop(s4)
        for block, skip in zip(self.decoder, [s3, s2, s1, s0, x]):
            y = block(y, skip)
        return torch.tanh(self.head(y))

    def decoder_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]


def build_colorizer(model_cfg: dict) -> tuple[UNetColorizer, dict]:
    encoder, info = build_encoder_from_cfg(model_cfg)
    model = UNetColorizer(encoder, tuple(model_cfg.get("decoder_channels", (256, 128, 64, 48, 32))),
                          freeze_encoder=bool(model_cfg.get("freeze_encoder", False)),
                          dropout=float(model_cfg.get("dropout", 0.0)))
    return model, info
