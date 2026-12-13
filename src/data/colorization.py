"""Task 2.1 data: grayscale/colour pairs built on the fly from CUB (Section 3 of the brief).

For every photo: RGB -> Lab. The model input is the achromatic image with the same lightness
(L, a=0, b=0) rendered back to RGB and ImageNet-normalised, i.e. exactly the kind of 3-channel
input the Task 1.2 encoder was trained on. The target is ab / 110 in [-1, 1].

Augmentation is geometric only (crop + horizontal flip). Colour jitter is NOT used: it would
change the target colours themselves.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.color import AB_SCALE, gray_rgb_from_L, rgb_to_lab
from src.data.cub import load_raw_with_split, open_rgb, raw_for
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

_NORM = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)


def colorization_transform(image_size: int, train: bool) -> T.Compose:
    bicubic = T.InterpolationMode.BICUBIC
    if train:
        ops = [T.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.8, 1.25), interpolation=bicubic),
               T.RandomHorizontalFlip()]
    else:
        ops = [T.Resize(image_size, interpolation=bicubic), T.CenterCrop(image_size)]
    return T.Compose(ops + [T.ToTensor()])


def make_pair(rgb01: torch.Tensor) -> dict:
    """rgb01: (3,H,W) in [0,1] -> model input + Lab targets."""
    lab = rgb_to_lab(rgb01)
    L = lab[:1]
    ab = (lab[1:] / AB_SCALE).clamp(-1, 1)
    gray = gray_rgb_from_L(L)
    return {"x": _NORM(gray), "L": L, "ab": ab, "rgb": rgb01}


class ColorizationDataset(Dataset):
    def __init__(self, hf_ds, indices: list[int], transform, drop_grayscale: bool = True):
        self.ds = hf_ds.select_columns(["image"])
        self.transform = transform
        self.indices = list(indices)
        self.dropped: list[int] = []
        if drop_grayscale:
            # a grayscale source photo has no colour target: training on it teaches "predict gray"
            keep = []
            for i in self.indices:
                (keep if self.ds[i]["image"].mode not in ("L", "LA", "1") else self.dropped).append(i)
            self.indices = keep

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        real = self.indices[i]
        rgb = self.transform(open_rgb(self.ds[real]["image"]))
        item = make_pair(rgb)
        item["index"] = real
        return item


def build_colorization_loaders(cfg: dict) -> dict:
    d = cfg["data"]
    b = load_raw_with_split(cfg)
    size = d.get("image_size", 224)
    drop = d.get("drop_grayscale", True)
    max_items = d.get("max_items")  # optional cap per split for quick experiments
    datasets = {}
    for name in ("train", "val", "test"):
        idx = b["indices"][name][: max_items or None]
        datasets[name] = ColorizationDataset(raw_for(b, name), idx, colorization_transform(size, name == "train"),
                                             drop)
    bs, nw = d.get("batch_size", 32), d.get("num_workers", 2)
    common = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    loaders = {
        "train": DataLoader(datasets["train"], bs, shuffle=True, drop_last=len(datasets["train"]) > bs, **common),
        "val": DataLoader(datasets["val"], bs, shuffle=False, **common),
        "test": DataLoader(datasets["test"], bs, shuffle=False, **common),
    }
    return {"loaders": loaders, "datasets": datasets, "split": b["split"]}
