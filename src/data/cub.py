"""CUB-200-2011 loading, label space, stratified splits and dataloaders.

Records have the fields: image, label, description, file_name, id (see the project brief).
The official CUB *test* split is NEVER used for tuning: a validation set is carved out of the
official train split with a stratified, seeded split that is saved to disk for reproducibility.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import build_eval_transform, build_train_transform
from src.utils import ensure_dir, load_json, save_json

IMAGE_COLUMN, LABEL_COLUMN = "image", "label"


# ----------------------------------------------------------------- loading ---
def load_raw_splits(data_cfg: dict, include_test: bool = True):
    """Return (train_ds, test_ds) as Hugging Face datasets according to `data.source`."""
    source = data_cfg.get("source", "hf")
    if source == "synthetic":
        from src.data.synthetic import make_synthetic_split

        n_cls = int(data_cfg.get("synthetic_classes", 6))
        per = int(data_cfg.get("synthetic_per_class", 10))
        train = make_synthetic_split(n_cls, per, seed=0)
        test = make_synthetic_split(n_cls, max(4, per // 2), seed=1) if include_test else None
        return train, test
    if source != "hf":
        raise ValueError(f"Unknown data.source {source!r} (use 'hf' or 'synthetic')")

    from datasets import load_dataset

    cache = data_cfg.get("cache_dir")
    train = load_dataset(data_cfg["hf_train"], split="train", cache_dir=cache)
    test = load_dataset(data_cfg["hf_test"], split="test", cache_dir=cache) if include_test else None
    return train, test


def _label_names(ds) -> list[str] | None:
    feat = ds.features.get(LABEL_COLUMN)
    return list(feat.names) if hasattr(feat, "names") else None


def _labels_as_names(ds) -> list[str]:
    """Labels as strings, whether the column is a ClassLabel (ints) or already strings."""
    raw = ds[LABEL_COLUMN]
    names = _label_names(ds)
    if names is not None:
        return [names[i] for i in raw]
    return [str(x) for x in raw]


def build_label_space(train_ds, test_ds) -> list[str]:
    """Sorted class-name list shared by every split (indices are stable across splits)."""
    return sorted(set(_labels_as_names(train_ds)) | set(_labels_as_names(test_ds)))


def labels_as_indices(ds, class_names: list[str]) -> list[int]:
    lookup = {n: i for i, n in enumerate(class_names)}
    return [lookup[n] for n in _labels_as_names(ds)]


# ----------------------------------------------------------------- splits ---
from sklearn.model_selection import train_test_split

def stratified_split(
    labels: list[int],
    val_fraction: float,
    seed: int
) -> tuple[list[int], list[int]]:

    indices = list(range(len(labels)))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=seed,
        stratify=labels
    )

    return sorted(train_idx), sorted(val_idx)


def get_or_create_split(labels: list[int], val_fraction: float, seed: int, path: str | Path) -> dict:
    """Load a saved split if it matches the data, else create and save it."""
    path = Path(path)
    if path.exists():
        split = load_json(path)
        if split.get("n_items") == len(labels) and split.get("val_fraction") == val_fraction \
                and split.get("seed") == seed:
            return split
    train_idx, val_idx = stratified_split(labels, val_fraction, seed)
    split = {
        "seed": seed,
        "val_fraction": val_fraction,
        "n_items": len(labels),
        "train": train_idx,
        "val": val_idx,
    }
    save_json(split, path)
    return split


# --------------------------------------------------------------- datasets ---
class CUBClassificationDataset(Dataset):
    """Wraps a Hugging Face split (optionally a subset of indices) for image classification."""

    def __init__(self, hf_ds, labels: list[int], indices: list[int] | None = None, transform=None):
        # select_columns avoids decoding/reading the other columns on every access
        self.ds = hf_ds.select_columns([IMAGE_COLUMN])
        self.labels = labels
        self.indices = list(range(len(labels))) if indices is None else list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        real = self.indices[i]
        img = self.ds[real][IMAGE_COLUMN]
        if not isinstance(img, Image.Image):  # path / bytes fallback
            img = Image.open(img)
        img = img.convert("RGB")  # CUB contains a few grayscale photos
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[real]

    @property
    def targets(self) -> list[int]:
        return [self.labels[j] for j in self.indices]


def build_dataloaders(cfg: dict) -> dict:
    """Build train/val/test loaders and return them with the metadata the trainer needs."""
    d = cfg["data"]
    seed = cfg.get("seed", 42)
    train_raw, test_raw = load_raw_splits(d)
    class_names = build_label_space(train_raw, test_raw)
    train_labels = labels_as_indices(train_raw, class_names)
    test_labels = labels_as_indices(test_raw, class_names)

    split_path = Path(d.get("split_dir", "outputs/splits")) / f"split_seed{seed}_val{d.get('val_fraction', 0.15)}.json"
    split = get_or_create_split(train_labels, d.get("val_fraction", 0.15), seed, split_path)

    size = d.get("image_size", 224)
    train_tf = build_train_transform(size, d.get("augmentation", "standard"))
    eval_tf = build_eval_transform(size)

    train_ds = CUBClassificationDataset(train_raw, train_labels, split["train"], train_tf)
    val_ds = CUBClassificationDataset(train_raw, train_labels, split["val"], eval_tf)
    test_ds = CUBClassificationDataset(test_raw, test_labels, None, eval_tf)

    bs, nw = d.get("batch_size", 64), d.get("num_workers", 2)
    common = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    loaders = {
        "train": DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs, **common),
        "val": DataLoader(val_ds, batch_size=bs, shuffle=False, **common),
        "test": DataLoader(test_ds, batch_size=bs, shuffle=False, **common),
    }
    return {
        "loaders": loaders,
        "datasets": {"train": train_ds, "val": val_ds, "test": test_ds},
        "class_names": class_names,
        "split": split,
        "raw": {"train": train_raw, "test": test_raw},
    }


def build_eval_loader_for_split(cfg: dict, split_name: str):
    """Convenience for evaluate/gradcam: only the loader and class names for one split."""
    bundle = build_dataloaders(cfg)
    return bundle["loaders"][split_name], bundle["datasets"][split_name], bundle["class_names"]


def make_dir_for(path: str | Path) -> Path:
    return ensure_dir(Path(path).parent)


def load_raw_with_split(cfg: dict, include_test: bool = True) -> dict:
    """Load the saved train/validation split, optionally without loading the official test set."""
    d = cfg["data"]
    seed = cfg.get("seed", 42)
    train_raw, test_raw = load_raw_splits(d, include_test=include_test)

    if test_raw is not None:
        class_names = build_label_space(train_raw, test_raw)
    else:
        class_names = sorted(set(_labels_as_names(train_raw)))

    train_labels = labels_as_indices(train_raw, class_names)
    split_path = Path(d.get("split_dir", "outputs/splits")) / f"split_seed{seed}_val{d.get('val_fraction', 0.15)}.json"
    split = get_or_create_split(train_labels, d.get("val_fraction", 0.15), seed, split_path)
    test_indices = list(range(len(test_raw))) if test_raw is not None else []
    return {"train_raw": train_raw, "test_raw": test_raw, "class_names": class_names, "split": split,
            "indices": {"train": split["train"], "val": split["val"], "test": test_indices}}


def raw_for(bundle: dict, split_name: str):
    if split_name == "test":
        if bundle["test_raw"] is None:
            raise ValueError("The test split was not loaded. Call with include_test=True for final evaluation.")
        return bundle["test_raw"]
    return bundle["train_raw"]


def open_rgb(img) -> Image.Image:
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    return img.convert("RGB")
