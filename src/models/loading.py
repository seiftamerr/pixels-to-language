"""Build an Encoder for Milestone 2 from a config, optionally re-using a Milestone 1 checkpoint.

`model.encoder_checkpoint` points at a classification `best.pt`. The encoder architecture and its
arguments are read from that checkpoint's own config and the `encoder.*` weights are loaded, so the
SAME encoder trained in Task 1.2 becomes the backbone of colorization and captioning.
Without a checkpoint, `model.encoder` (+ `pretrained`, `encoder_args`) builds one from the registry.
"""
from __future__ import annotations

import torch

import src.models.pretrained  # noqa: F401  (registers the torchvision encoders)
import src.models.scratch_cnn  # noqa: F401  (registers scratch_cnn)
from src.models.base import Encoder
from src.models.registry import build_encoder


def encoder_from_classifier_checkpoint(path: str) -> tuple[Encoder, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ckpt["cfg"]["model"]
    args = dict(mcfg.get("encoder_args", {}) or {})
    args["pretrained"] = False  # the weights come from the checkpoint, never download them again
    encoder = build_encoder(mcfg["encoder"], **args)
    state = {k[len("encoder."):]: v for k, v in ckpt["model"].items() if k.startswith("encoder.")}
    encoder.load_state_dict(state, strict=True)
    info = {"source": "checkpoint", "checkpoint": str(path), "encoder": mcfg["encoder"],
            "encoder_args": mcfg.get("encoder_args", {}), "pretrained_imagenet": mcfg.get("pretrained"),
            "classifier_val_accuracy": (ckpt.get("val_metrics") or {}).get("accuracy")}
    return encoder, info


def build_encoder_from_cfg(model_cfg: dict) -> tuple[Encoder, dict]:
    """Return (encoder, description dict for logging)."""
    ckpt = model_cfg.get("encoder_checkpoint")
    if ckpt:
        return encoder_from_classifier_checkpoint(ckpt)
    args = dict(model_cfg.get("encoder_args", {}) or {})
    if "pretrained" in model_cfg:
        args.setdefault("pretrained", model_cfg["pretrained"])
    enc = build_encoder(model_cfg["encoder"], **args)
    return enc, {"source": "registry", "encoder": model_cfg["encoder"], "encoder_args": args}


def set_trainable(module: torch.nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad = trainable


def encoder_arch(info: dict) -> dict:
    """The part of `info` needed to rebuild the encoder ARCHITECTURE (weights come from a checkpoint)."""
    args = {k: v for k, v in (info.get("encoder_args") or {}).items() if k != "pretrained"}
    return {"encoder": info["encoder"], "encoder_args": args}


def encoder_arch_cfg(arch: dict) -> dict:
    """Model-config overrides that rebuild `arch` with random init (used when loading a M2 checkpoint)."""
    return {"encoder": arch["encoder"], "encoder_args": dict(arch["encoder_args"]), "pretrained": False,
            "encoder_checkpoint": None}
