"""sRGB <-> CIE Lab conversion in pure PyTorch (D65 white point), differentiable and batched.

Why Lab for colorization: L (lightness) is exactly what a grayscale photo contains, while a and b
hold all the colour. The model therefore only has to predict 2 channels (a, b) and the input
lightness is copied to the output unchanged, so the predicted image can never lose detail.

Ranges: L in [0, 100], a and b roughly in [-110, 110]. The model works with ab / AB_SCALE in [-1, 1].
"""
from __future__ import annotations

import torch

AB_SCALE = 110.0
_M_RGB2XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                           [0.212671, 0.715160, 0.072169],
                           [0.019334, 0.119193, 0.950227]])
_WHITE = torch.tensor([0.950456, 1.0, 1.088754])
_EPS = 0.008856  # (6/29)^3
_KAPPA = 7.787


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c > 0.04045, ((c + 0.055) / 1.055).clamp(min=1e-8) ** 2.4, c / 12.92)


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    return torch.where(c > 0.0031308, 1.055 * c.clamp(min=1e-8) ** (1 / 2.4) - 0.055, 12.92 * c)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """rgb: (..., 3, H, W) in [0, 1] -> lab: (..., 3, H, W)."""
    lin = _srgb_to_linear(rgb.clamp(0, 1))
    m = _M_RGB2XYZ.to(rgb)
    xyz = torch.einsum("ij,...jhw->...ihw", m, lin) / _WHITE.to(rgb).view(3, 1, 1)
    f = torch.where(xyz > _EPS, xyz.clamp(min=1e-8) ** (1 / 3), _KAPPA * xyz + 16 / 116)
    fx, fy, fz = f.unbind(-3)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return torch.stack([L, a, b], dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """lab: (..., 3, H, W) -> rgb in [0, 1] (out-of-gamut values are clipped)."""
    L, a, b = lab.unbind(-3)
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    f = torch.stack([fx, fy, fz], dim=-3)
    xyz = torch.where(f ** 3 > _EPS, f ** 3, (f - 16 / 116) / _KAPPA) * _WHITE.to(lab).view(3, 1, 1)
    m_inv = torch.linalg.inv(_M_RGB2XYZ.double()).to(lab)
    lin = torch.einsum("ij,...jhw->...ihw", m_inv, xyz)
    return _linear_to_srgb(lin.clamp(min=0)).clamp(0, 1)


def l_ab_to_rgb(L: torch.Tensor, ab_scaled: torch.Tensor) -> torch.Tensor:
    """L: (B,1,H,W) in [0,100]; ab_scaled: (B,2,H,W) in [-1,1] -> RGB (B,3,H,W) in [0,1]."""
    return lab_to_rgb(torch.cat([L, ab_scaled * AB_SCALE], dim=1))


def gray_rgb_from_L(L: torch.Tensor) -> torch.Tensor:
    """The achromatic image with the same lightness (a = b = 0), as RGB in [0,1]: the model input."""
    zeros = torch.zeros_like(L).repeat_interleave(2, dim=-3)
    return lab_to_rgb(torch.cat([L, zeros], dim=-3))
