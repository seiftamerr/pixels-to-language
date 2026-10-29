"""Tiny registry/factory so encoders are chosen by NAME from a YAML config."""
from __future__ import annotations

from typing import Callable

_ENCODERS: dict[str, Callable] = {}


def register_encoder(name: str):
    def deco(fn: Callable):
        if name in _ENCODERS:
            raise KeyError(f"Encoder {name!r} already registered")
        _ENCODERS[name] = fn
        return fn

    return deco


def available_encoders() -> list[str]:
    return sorted(_ENCODERS)


def build_encoder(name: str, **kwargs):
    if name not in _ENCODERS:
        raise KeyError(f"Unknown encoder {name!r}. Available: {available_encoders()}")
    return _ENCODERS[name](**kwargs)
