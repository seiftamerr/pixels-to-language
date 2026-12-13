"""All report figures (Matplotlib). Every function saves a PNG and returns the path.

Style: one muted, colour-blind-friendly palette, thin lines, light grid, labelled axes and
the units/meaning in titles so each figure can go straight into the report.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import ensure_dir

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#7F7F7F", "#F0E442"]
INK, MUTED = "#222222", "#6b6b6b"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
    "font.size": 9,
})


def _save(fig, path) -> str:
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path)
    plt.close(fig)
    return str(path)


# ------------------------------------------------------------------- data ---
def plot_class_distribution(train_counts: np.ndarray, test_counts: np.ndarray | None, path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [3, 1]})
    order = np.argsort(-train_counts)
    x = np.arange(len(train_counts))
    axes[0].bar(x, train_counts[order], color=PALETTE[0], width=0.85, label="train")
    if test_counts is not None:
        axes[0].plot(x, test_counts[order], color=PALETTE[1], lw=1.2, label="test (same class order)")
    axes[0].set_xlabel("class (sorted by train count)")
    axes[0].set_ylabel("images")
    axes[0].set_title("Images per class")
    axes[0].legend()
    axes[1].hist(train_counts, bins=range(int(train_counts.min()), int(train_counts.max()) + 2),
                 color=PALETTE[0], rwidth=0.85)
    axes[1].set_xlabel("images in a class")
    axes[1].set_ylabel("number of classes")
    axes[1].set_title("Class-size histogram")
    return _save(fig, path)


def plot_sample_grid(images: list, titles: list[str], path, ncols: int = 4, suptitle: str | None = None,
                     title_wrap: int = 38) -> str:
    import textwrap

    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.3 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")
    for ax, img, t in zip(axes, images, titles):
        ax.imshow(img)
        ax.set_title(textwrap.fill(t, title_wrap), fontsize=7.5, fontweight="normal")
    if suptitle:
        fig.suptitle(suptitle, fontweight="bold")
    return _save(fig, path)


def plot_image_stats(widths, heights, modes: dict[str, int], channel_mean, channel_std, path) -> str:
    w, h = np.asarray(widths), np.asarray(heights)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    axes[0].scatter(w, h, s=4, alpha=0.35, color=PALETTE[0])
    axes[0].set_xlabel("width (px)")
    axes[0].set_ylabel("height (px)")
    axes[0].set_title("Image sizes")
    axes[1].hist(w / h, bins=40, color=PALETTE[2], rwidth=0.9)
    axes[1].set_xlabel("aspect ratio (w/h)")
    axes[1].set_title("Aspect ratios")
    names = list(modes)
    axes[2].bar(names, [modes[k] for k in names], color=PALETTE[1])
    axes[2].set_yscale("log")
    axes[2].set_title("Colour modes (log scale)")
    axes[2].set_ylabel("images")
    xs = np.arange(3)
    axes[3].bar(xs - 0.2, channel_mean, 0.4, color=["#D55E00", "#009E73", "#0072B2"], label="mean")
    axes[3].bar(xs + 0.2, channel_std, 0.4, color=["#D55E00", "#009E73", "#0072B2"], alpha=0.45, label="std")
    axes[3].set_xticks(xs, ["R", "G", "B"])
    axes[3].set_title("Pixel mean (solid) / std (light)")
    return _save(fig, path)


def plot_caption_stats(lengths: list[int], counter, path, top: int = 25) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    axes[0].hist(lengths, bins=range(0, max(lengths) + 2, 1), color=PALETTE[0], rwidth=0.9)
    axes[0].set_xlabel("caption length (words)")
    axes[0].set_ylabel("captions")
    axes[0].set_title("Caption length")
    top = min(top, len(counter))
    words, freqs = zip(*counter.most_common(top))
    axes[1].barh(range(top)[::-1], freqs, color=PALETTE[2])
    axes[1].set_yticks(range(top)[::-1], words, fontsize=7)
    axes[1].set_xlabel("occurrences")
    axes[1].set_title(f"Top {top} words")
    ranked = np.array(sorted(counter.values(), reverse=True))
    axes[2].loglog(np.arange(1, len(ranked) + 1), ranked, color=PALETTE[3])
    axes[2].set_xlabel("word rank")
    axes[2].set_ylabel("frequency")
    axes[2].set_title(f"Rank-frequency (vocab={len(ranked):,})")
    return _save(fig, path)


def plot_augmentation_examples(pil_images: list, transforms: dict, path, n_aug: int = 4) -> str:
    """Rows = source images, columns = original + n_aug random draws per augmentation level."""
    from src.data.transforms import denormalize
    import torchvision.transforms.functional as TF

    levels = [lv for lv in transforms if lv != "none"]
    fig, axes = plt.subplots(len(pil_images) * len(levels), n_aug + 1,
                             figsize=(2.2 * (n_aug + 1), 2.2 * len(pil_images) * len(levels)), squeeze=False)
    row = 0
    for img in pil_images:
        for lv in levels:
            axes[row, 0].imshow(img.convert("RGB"))
            axes[row, 0].set_ylabel(lv, fontsize=9, fontweight="bold")
            for j in range(n_aug):
                t = transforms[lv](img.convert("RGB"))
                axes[row, j + 1].imshow(TF.to_pil_image(denormalize(t)))
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
            row += 1
    axes[0, 0].set_title("original")
    for j in range(n_aug):
        axes[0, j + 1].set_title(f"augmented #{j + 1}")
    return _save(fig, path)


# --------------------------------------------------------------- training ---
def plot_training_curves(histories: dict[str, dict], path, title: str = "Training vs validation") -> str:
    """histories: run name -> {train_loss, val_loss, train_acc, val_acc}. Solid=val, dashed=train."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, (name, h) in enumerate(histories.items()):
        c = PALETTE[i % len(PALETTE)]
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], "--", color=c, lw=1.2, alpha=0.75)
        axes[0].plot(ep, h["val_loss"], "-", color=c, lw=1.8, label=name)
        axes[1].plot(ep, h["train_acc"], "--", color=c, lw=1.2, alpha=0.75)
        axes[1].plot(ep, h["val_acc"], "-", color=c, lw=1.8, label=name)
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss (solid = validation, dashed = train)")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy (solid = validation, dashed = train)")
    axes[1].legend()
    fig.suptitle(title, fontweight="bold", y=1.03)
    return _save(fig, path)


def plot_model_comparison(rows: list[dict], metrics: list[str], path, title: str = "Model comparison",
                          ylim: tuple | None = (0, 1.05)) -> str:
    """rows: [{'name': ..., 'accuracy': ..., 'f1_macro': ...}, ...] -> grouped bars."""
    fig, ax = plt.subplots(figsize=(1.6 * len(rows) + 3, 4))
    width = 0.8 / len(metrics)
    x = np.arange(len(rows))
    for i, m in enumerate(metrics):
        vals = [r.get(m, 0) for r in rows]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92, color=PALETTE[i], label=m)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [r["name"] for r in rows], rotation=15, ha="right")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.legend(ncol=len(metrics))
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path, title: str = "Confusion matrix (row-normalised)") -> str:
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlabel("predicted class index")
    ax.set_ylabel("true class index")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of true class")
    return _save(fig, path)


def plot_tuning_comparison(summaries: list[dict], path) -> str:
    """Best-so-far score vs trial number and vs wall-clock time, one line per search method."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for i, s in enumerate(summaries):
        c = PALETTE[i % len(PALETTE)]
        ok = [t for t in s["trials"] if t["error"] is None]
        scores = np.array([t["score"] for t in ok])
        best = np.maximum.accumulate(scores)
        axes[0].plot(np.arange(1, len(best) + 1), best, "-o", ms=4, color=c, label=s["method"])
        axes[1].plot(np.array([t["elapsed_total"] for t in ok]) / 60, best, "-o", ms=4, color=c, label=s["method"])
        axes[2].scatter(np.full(len(scores), i) + np.random.default_rng(0).uniform(-0.12, 0.12, len(scores)),
                        scores, s=22, color=c, alpha=0.8)
    axes[0].set(xlabel="trial", ylabel="best validation accuracy so far", title="Search efficiency (trials)")
    axes[1].set(xlabel="wall-clock minutes", ylabel="best validation accuracy so far",
                title="Search efficiency (time)")
    axes[2].set_xticks(range(len(summaries)), [s["method"] for s in summaries])
    axes[2].set(ylabel="validation accuracy", title="Score of every trial")
    axes[0].legend()
    return _save(fig, path)


def plot_tuning_param_effects(summary: dict, path) -> str:
    """Scatter of each tuned parameter vs score for one search (shows which knobs matter)."""
    trials = [t for t in summary["trials"] if t["error"] is None]
    keys = sorted({k for t in trials for k in t["params"]})
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.2), squeeze=False)
    for ax, k in zip(axes[0], keys):
        xs = [t["params"].get(k) for t in trials]
        ys = [t["score"] for t in trials]
        numeric = all(isinstance(v, (int, float)) for v in xs)
        if numeric:
            ax.scatter(xs, ys, color=PALETTE[0], s=24)
            if min(xs) > 0 and max(xs) / max(min(xs), 1e-12) > 20:
                ax.set_xscale("log")
        else:
            cats = sorted(set(map(str, xs)))
            ax.scatter([cats.index(str(v)) for v in xs], ys, color=PALETTE[0], s=24)
            ax.set_xticks(range(len(cats)), cats)
        ax.set_xlabel(k.split(".")[-1])
        ax.set_ylabel("val accuracy")
    fig.suptitle(f"Parameter effects ({summary['method']} search)", fontweight="bold", y=1.04)
    return _save(fig, path)


# ------------------------------------------------------- milestone 2 ---
def plot_metric_curves(history: dict[str, list[float]], panels: list[tuple[str, ...]], path,
                       title: str = "Training curves") -> str:
    """One panel per tuple of history keys, e.g. [("train_loss", "val_loss"), ("val_bleu4",)].
    Keys missing from the history are skipped, so the same call works for every task."""
    panels = [tuple(k for k in p if k in history) for p in panels]
    panels = [p for p in panels if p]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.6), squeeze=False)
    for ax, keys in zip(axes[0], panels):
        for i, k in enumerate(keys):
            ep = np.arange(1, len(history[k]) + 1)
            ax.plot(ep, history[k], "--" if k.startswith("train") else "-", color=PALETTE[i % len(PALETTE)],
                    lw=1.6, label=k)
        ax.set(xlabel="epoch", title=" / ".join(keys))
        ax.legend()
    fig.suptitle(title, fontweight="bold", y=1.03)
    return _save(fig, path)
