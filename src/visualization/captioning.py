"""Captioning figures: image + generated caption + reference captions, and attention maps."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

from src.data.transforms import denormalize
from src.utils import ensure_dir


def plot_caption_examples(examples: list[dict], path, title: str = "Captions", ncols: int = 3) -> str:
    """examples: {'image': normalised tensor (3,H,W), 'pred': str, 'refs': [str], 'score': float|None}."""
    if not examples:
        return ""
    n = len(examples)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 5.4 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, ex in zip(axes.ravel(), examples):
        ax.imshow(denormalize(ex["image"]).permute(1, 2, 0).numpy())
        lines = [textwrap.fill("GEN: " + ex["pred"], 48)]
        for r in ex["refs"][:2]:
            lines.append(textwrap.fill("REF: " + r, 48))
        if ex.get("score") is not None:
            lines.append(f"CIDEr-D {ex['score']:.2f}")
        ax.text(0, 1.02, "\n".join(lines), transform=ax.transAxes, va="bottom", fontsize=7.5)
    fig.suptitle(title, fontweight="bold", y=1.0)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_attention(image, words: list[str], att, grid_hw: tuple[int, int], path, max_words: int = 15) -> str:
    """Show-Attend-Tell style figure: where the decoder looked when it produced each word.
    image: normalised (3,H,W); att: (T, N) attention weights; grid_hw: encoder feature-map size."""
    words = words[: min(max_words, att.shape[0])]
    img = denormalize(image).permute(1, 2, 0).numpy()
    h, w = img.shape[:2]
    ncols = 5
    nrows = int(np.ceil((len(words) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.7 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("input", fontsize=8)
    for k, word in enumerate(words):
        a = att[k].reshape(1, 1, *grid_hw).float()
        a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        ax = axes.ravel()[k + 1]
        ax.imshow(img)
        ax.imshow(a, cmap="jet", alpha=0.45)
        ax.set_title(word, fontsize=9)
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)
