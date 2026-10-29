"""Grad-CAM (Selvaraju et al., 2017) implemented from scratch with hooks.

    alpha_k = mean over (h, w) of  d score_c / d A_k          (channel importance)
    CAM     = ReLU( sum_k alpha_k * A_k )                     (class-discriminative heat-map)

A_k are the activations of `encoder.gradcam_layer` (last conv stage). The CAM is upsampled
to the input size and normalised to [0, 1] per image. Works for ANY Encoder that implements
`gradcam_layer`, so scratch and pretrained models are explained with identical code.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.transforms import denormalize
from src.utils import ensure_dir


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None):
        self.model = model
        self.layer = target_layer if target_layer is not None else model.encoder.gradcam_layer
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        self._handle = self.layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self._acts = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor, target: torch.Tensor | int | None = None):
        """Return (cams [B,H,W] in [0,1], logits [B,C], used_targets [B])."""
        was_training = self.model.training
        self.model.eval()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)  # guarantees a graph even if all params are frozen
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            elif isinstance(target, int):
                target = torch.full((x.size(0),), target, device=x.device, dtype=torch.long)
            score = logits.gather(1, target.view(-1, 1)).sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        mn, mx = flat.min(1)[0].view(-1, 1, 1), flat.max(1)[0].view(-1, 1, 1)
        cam = (cam - mn) / (mx - mn + 1e-8)
        self.model.train(was_training)
        return cam.detach().cpu().numpy(), logits.detach(), target.detach()


def overlay(img01: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """img01: HxWx3 in [0,1]; cam: HxW in [0,1] -> blended heat-map image."""
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * img01 + alpha * heat, 0, 1)


def collect_examples(model, loader, device, n_correct: int = 6, n_wrong: int = 6, max_batches: int = 50):
    """Gather normalised image tensors for correct and wrong predictions from a loader."""
    model.eval()
    correct, wrong = [], []
    with torch.no_grad():
        for b, (x, y) in enumerate(loader):
            logits = model(x.to(device))
            pred = logits.argmax(1).cpu()
            prob = logits.softmax(1).max(1)[0].cpu()
            for i in range(x.size(0)):
                item = {"x": x[i], "true": int(y[i]), "pred": int(pred[i]), "prob": float(prob[i])}
                (correct if item["true"] == item["pred"] else wrong).append(item)
            if (len(correct) >= n_correct and len(wrong) >= n_wrong) or b + 1 >= max_batches:
                break
    # most confident mistakes are the most informative ones
    wrong.sort(key=lambda d: -d["prob"])
    return correct[:n_correct], wrong[:n_wrong]


def plot_gradcam_grid(model, items: list[dict], class_names: list[str], device, path, title: str,
                      ncols: int = 6) -> str:
    """Two rows per item group: image and Grad-CAM overlay (w.r.t. the PREDICTED class)."""
    if not items:
        return ""
    cam_engine = GradCAM(model)
    try:
        x = torch.stack([it["x"] for it in items]).to(device)
        cams, _, _ = cam_engine(x)
    finally:
        cam_engine.remove()
    imgs = denormalize(x.cpu()).permute(0, 2, 3, 1).numpy()

    n = len(items)
    ncols = min(ncols, n)
    nrows_groups = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(2 * nrows_groups, ncols, figsize=(2.7 * ncols, 2.9 * 2 * nrows_groups), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, it in enumerate(items):
        g, c = divmod(k, ncols)
        axes[2 * g, c].imshow(imgs[k])
        t, p = class_names[it["true"]], class_names[it["pred"]]
        ok = it["true"] == it["pred"]
        axes[2 * g, c].set_title(f"true: {t}\npred: {p} ({it['prob']:.2f})", fontsize=7,
                                 color="#007a4d" if ok else "#c0392b", fontweight="normal")
        axes[2 * g + 1, c].imshow(overlay(imgs[k], cams[k]))
    fig.suptitle(title, fontweight="bold")
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)
