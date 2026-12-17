"""Task 2.2 data: images + cleaned captions.

Captions are cleaned with the SAME code as the EDA (src/data/captions.py): split on newlines,
normalise, typo fixes, length filter, per-image de-duplication. The typo map is re-checked on load
(real English words and inflections are dropped: the Milestone 1 map "corrected" bald -> band and
grab -> gray). Typos the map misses end up as <unk> through the vocabulary (min_freq).

Training items: one image and `captions_per_image` of its captions sampled at random each epoch.
The (frozen) encoder then runs ONCE per image and its features are shared by those captions,
which is ~k times cheaper than iterating over (image, caption) pairs.
"""
from __future__ import annotations

import random
from functools import partial

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data.captions import clean_captions, filter_typo_map, load_english_dictionary, split_description
from src.data.cub import load_raw_with_split, open_rgb, raw_for
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform
from src.data.vocab import Vocabulary
from src.utils import load_json


def caption_train_transform(image_size: int) -> T.Compose:
    # NO horizontal flip: captions can mention left/right; NO colour jitter: captions name colours.
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.85, 1.18),
                          interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_clean_captions(hf_ds, indices: list[int], typo_map: dict | None = None, min_words: int = 3,
                        max_words: int = 50) -> dict[int, list[str]]:
    descs = hf_ds.select_columns(["description"])
    out = {}
    for i in indices:
        caps = clean_captions(split_description(descs[i]["description"]), typo_map, min_words, max_words)
        out[i] = caps
    return out


class CaptionDataset(Dataset):
    def __init__(self, hf_ds, captions: dict[int, list[str]], vocab: Vocabulary, transform, max_len: int = 30,
                 captions_per_image: int = 0, seed: int = 0):
        """captions_per_image = 0 -> evaluation mode (image + index only; references via `references`)."""
        self.ds = hf_ds.select_columns(["image"])
        self.indices = [i for i in captions if captions[i]]  # images that kept no caption are skipped
        self.captions, self.vocab, self.transform = captions, vocab, transform
        self.max_len, self.k = max_len, captions_per_image
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def references(self, idx: int) -> list[str]:
        return self.captions[idx]

    def __getitem__(self, i: int):
        real = self.indices[i]
        img = self.transform(open_rgb(self.ds[real]["image"]))
        if self.k <= 0:
            return img, real
        caps = self.captions[real]
        chosen = self.rng.sample(caps, self.k) if len(caps) >= self.k else [self.rng.choice(caps) for _ in range(self.k)]
        return img, [torch.tensor(self.vocab.encode(c, self.max_len)) for c in chosen], real


def collate_train(batch, pad_id: int):
    imgs = torch.stack([b[0] for b in batch])
    caps = [c for b in batch for c in b[1]]
    tokens = torch.nn.utils.rnn.pad_sequence(caps, batch_first=True, padding_value=pad_id)
    return {"images": imgs, "tokens": tokens, "k": len(batch[0][1]), "index": [b[2] for b in batch]}


def collate_eval(batch):
    return {"images": torch.stack([b[0] for b in batch]), "index": [b[1] for b in batch]}


def build_caption_data(
    cfg: dict,
    vocab: Vocabulary | None = None,
    include_test: bool = True,
) -> dict:
    """Build caption datasets; set include_test=False for training/tuning without test access."""
    d = cfg["data"]
    b = load_raw_with_split(cfg, include_test=include_test)
    typo_map = None
    if d.get("fix_typos") and d.get("typo_map"):
        typo_map = filter_typo_map(load_json(d["typo_map"]), load_english_dictionary())

    max_items = d.get("max_items")
    split_names = ["train", "val"] + (["test"] if include_test else [])
    caps = {}
    for name in split_names:
        idx = b["indices"][name][: max_items or None]
        caps[name] = load_clean_captions(
            raw_for(b, name), idx, typo_map,
            d.get("min_words", 3), d.get("max_words", 50)
        )

    if vocab is None:
        vocab = Vocabulary.build(
            (c for cs in caps["train"].values() for c in cs),
            d.get("min_freq", 5), d.get("max_vocab")
        )

    size, max_len = d.get("image_size", 224), d.get("max_len", 30)
    k = int(d.get("captions_per_image", 5))
    datasets = {
        "train": CaptionDataset(
            raw_for(b, "train"), caps["train"], vocab,
            caption_train_transform(size), max_len, k, cfg.get("seed", 42)
        ),
        "val": CaptionDataset(
            raw_for(b, "val"), caps["val"], vocab,
            build_eval_transform(size), max_len
        ),
    }

    if include_test:
        datasets["test"] = CaptionDataset(
            raw_for(b, "test"), caps["test"], vocab,
            build_eval_transform(size), max_len
        )

    bs, nw = d.get("batch_size", 32), d.get("num_workers", 2)
    common = dict(
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=nw > 0
    )
    loaders = {
        "train": DataLoader(
            datasets["train"], bs, shuffle=True,
            drop_last=len(datasets["train"]) > bs,
            collate_fn=partial(collate_train, pad_id=vocab.pad), **common
        ),
        "val": DataLoader(
            datasets["val"], bs, shuffle=False,
            collate_fn=collate_eval, **common
        ),
    }

    if include_test:
        loaders["test"] = DataLoader(
            datasets["test"], bs, shuffle=False,
            collate_fn=collate_eval, **common
        )

    return {
        "loaders": loaders,
        "datasets": datasets,
        "vocab": vocab,
        "split": b["split"]
    }
