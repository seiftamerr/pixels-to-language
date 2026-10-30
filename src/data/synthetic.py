"""Synthetic stand-in for CUB-200-2011 with the SAME schema (image, label, description, file_name, id).

Only meant for smoke tests, CI and dry runs on a machine without internet. Each class has a
signature colour/shape so a CNN can actually learn it. Some images are grayscale and some
captions contain typos, mirroring real CUB quirks, so the cleaning code is exercised.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

_COLOURS = ["black", "white", "brown", "red", "yellow", "blue", "grey", "orange"]
_PALETTE = {
    "black": (30, 30, 30), "white": (240, 240, 240), "brown": (130, 80, 40), "red": (200, 30, 30),
    "yellow": (230, 210, 40), "blue": (40, 80, 200), "grey": (130, 130, 130), "orange": (240, 140, 30),
}


def _make_image(cls: int, rng: np.random.Generator, size: int = 96) -> Image.Image:
    body = _PALETTE[_COLOURS[cls % len(_COLOURS)]]
    bg = tuple(int(v) for v in rng.integers(100, 200, size=3))
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    cx, cy = rng.integers(size // 3, 2 * size // 3, size=2)
    r = int(rng.integers(size // 6, size // 3))
    if (cls // len(_COLOURS)) % 2 == 0:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=body)
    else:
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=body)
    arr = np.asarray(img).astype(np.int16) + rng.integers(-12, 12, size=(size, size, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_synthetic_split(num_classes: int = 6, per_class: int = 10, seed: int = 0, size: int = 96):
    """Return a `datasets.Dataset` with the CUB schema."""
    from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value

    rng = np.random.default_rng(seed)
    names = [f"Synthetic bird {i:03d}" for i in range(num_classes)]
    images, labels, descs, files, ids = [], [], [], [], []
    k = 0
    for c in range(num_classes):
        colour = _COLOURS[c % len(_COLOURS)]
        for j in range(per_class):
            img = _make_image(c, rng, size)
            if k % 9 == 0:
                img = img.convert("L")  # real CUB contains a few grayscale photos
            caps = [
                f"this bird is {colour} with a small beak.",
                f"A {colour} bird with short wings and a long tail!",
                f"the {colour} bird has a round body",
                "bird",  # noisy: too short
                # exact duplicate of caption 1 (removed by de-duplication), with a RARE typo
                # ("wiht") in only a couple of images, like real misspellings
                f"this bird is {colour} {'wiht' if k % 40 == 0 else 'with'} a small beak.",
            ]
            images.append(img)
            labels.append(c)
            descs.append("\n".join(caps))
            files.append(f"{names[c].replace(' ', '_')}_{j:04d}.jpg")
            ids.append(k)
            k += 1
    feats = Features(
        {
            "image": HFImage(),
            "label": ClassLabel(names=names),
            "description": Value("string"),
            "file_name": Value("string"),
            "id": Value("int64"),
        }
    )
    return Dataset.from_dict(
        {"image": images, "label": labels, "description": descs, "file_name": files, "id": ids}, features=feats
    )
