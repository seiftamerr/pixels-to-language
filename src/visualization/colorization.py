"""Colorization figures: grayscale input | prediction | ground truth."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils import ensure_dir


def plot_colorization_grid(examples: list[dict], path, title: str = "Colorization") -> str:
    """examples: dicts with 'gray', 'pred', 'gt' tensors (3,H,W) in [0,1]; 'gt' may be None."""
    if not examples:
        return ""
    cols = ["gray", "pred", "gt"]
    names = {"gray": "grayscale input", "pred": "prediction", "gt": "ground truth"}
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.5 * n), squeeze=False)
    for r, ex in enumerate(examples):
        for c, key in enumerate(cols):
            ax = axes[r, c]
            ax.axis("off")
            if ex.get(key) is not None:
                ax.imshow(ex[key].permute(1, 2, 0).numpy())
            if r == 0:
                ax.set_title(names[key], fontsize=9)
    fig.tight_layout()
    fig.suptitle(title, fontweight="bold", y=1.0 + 0.12 / n)
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return str(path)
