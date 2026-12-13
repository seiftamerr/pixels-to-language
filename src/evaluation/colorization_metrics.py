"""Colorization metrics (explained in docs/metrics.md). All images are RGB in [0, 1], shape (B,3,H,W).

* PSNR  (dB, higher = better): 10 log10(1 / MSE) per image, averaged. Pixel fidelity to the ground truth.
* MAE   (lower = better): mean |pred - gt| over RGB pixels (reported x255 for readability).
* MAE_ab (lower = better): mean |pred_ab - gt_ab| in Lab units: error in the COLOUR channels only.
* SSIM  (higher = better, max 1): structural similarity (Wang et al., 2004), 11x11 Gaussian window.
* Colourfulness (Hasler & Suesstrunk, 2003): how saturated the image is. PSNR/MAE reward grayish
  "safe" outputs, so we report colourfulness(pred) / colourfulness(gt): ~1 means natural saturation,
  << 1 means the model is playing safe with desaturated (brownish/gray) colours.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    mse = ((pred - gt) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / (mse + eps))


def mae(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return (pred - gt).abs().flatten(1).mean(1)


def _gaussian_window(size: int = 11, sigma: float = 1.5, channels: int = 3, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()
    return w


def ssim(pred: torch.Tensor, gt: torch.Tensor, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    c = pred.shape[1]
    w = _gaussian_window(size, sigma, c, pred.device).to(pred.dtype)
    mu_x = F.conv2d(pred, w, groups=c)
    mu_y = F.conv2d(gt, w, groups=c)
    sxx = F.conv2d(pred * pred, w, groups=c) - mu_x ** 2
    syy = F.conv2d(gt * gt, w, groups=c) - mu_y ** 2
    sxy = F.conv2d(pred * gt, w, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


def colourfulness(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = (rgb * 255).unbind(1)
    rg = (r - g).flatten(1)
    yb = (0.5 * (r + g) - b).flatten(1)
    std = torch.sqrt(rg.std(1) ** 2 + yb.std(1) ** 2)
    mean = torch.sqrt(rg.mean(1) ** 2 + yb.mean(1) ** 2)
    return std + 0.3 * mean


class ColorizationMeter:
    """Accumulates per-image metrics over a loader; `compute()` returns dataset averages."""

    KEYS = ("psnr", "ssim", "mae", "mae_ab", "colourfulness_pred", "colourfulness_gt")

    def __init__(self):
        self.sums = {k: 0.0 for k in self.KEYS}
        self.n = 0

    @torch.no_grad()
    def update(self, pred_rgb, gt_rgb, pred_ab, gt_ab, ab_scale: float = 110.0) -> None:
        pred_rgb, gt_rgb = pred_rgb.float(), gt_rgb.float()
        vals = {
            "psnr": psnr(pred_rgb, gt_rgb),
            "ssim": ssim(pred_rgb, gt_rgb),
            "mae": mae(pred_rgb, gt_rgb) * 255,
            "mae_ab": mae(pred_ab.float(), gt_ab.float()) * ab_scale,
            "colourfulness_pred": colourfulness(pred_rgb),
            "colourfulness_gt": colourfulness(gt_rgb),
        }
        for k, v in vals.items():
            self.sums[k] += float(v.sum())
        self.n += pred_rgb.shape[0]

    def compute(self) -> dict:
        out = {k: v / max(self.n, 1) for k, v in self.sums.items()}
        out["colourfulness_ratio"] = out["colourfulness_pred"] / max(out["colourfulness_gt"], 1e-8)
        out["n_images"] = self.n
        return out
