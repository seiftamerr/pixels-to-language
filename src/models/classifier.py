"""Classifier = Encoder + small linear head. Also builds a model from a config dict."""
from __future__ import annotations

import torch
import torch.nn as nn

import src.models.pretrained  # noqa: F401  (registers the torchvision encoders)
import src.models.scratch_cnn  # noqa: F401  (registers scratch_cnn)
from src.models.base import Encoder
from src.models.registry import build_encoder


class Classifier(nn.Module):
    def __init__(self, encoder: Encoder, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.out_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = trainable


def build_classifier(model_cfg: dict, num_classes: int) -> Classifier:
    enc_args = dict(model_cfg.get("encoder_args", {}) or {})
    if "pretrained" in model_cfg:
        enc_args.setdefault("pretrained", model_cfg["pretrained"])
    encoder = build_encoder(model_cfg["encoder"], **enc_args)
    return Classifier(encoder, num_classes, dropout=model_cfg.get("dropout", 0.2))
