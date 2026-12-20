"""Photometric losses: L1 and SSIM (11x11 Gaussian window), as in 3DGS."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_window(size: int = 11, sigma: float = 1.5, device: torch.device | None = None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def _check_valid(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor) -> None:
    if (
        a.shape != b.shape
        or a.ndim != 3
        or valid.shape != a.shape[:2]
        or valid.dtype != torch.bool
        or a.device != b.device
        or valid.device != a.device
    ):
        raise ValueError("Expected matching images and a Boolean H × W validity mask on the same device")


def _difference(a: torch.Tensor, b: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    if valid is None:
        return a - b
    _check_valid(a, b, valid)
    # Select before arithmetic. Zero times an excluded NaN is still NaN.
    delta = a[valid] - b[valid]
    if not delta.numel():
        raise ValueError("No valid pixels")
    return delta


def ssim_support(valid: torch.Tensor, size: int = 11) -> torch.Tensor:
    """Every in-image neighbour must be valid. Keep the flat scorer's padding at image edges."""
    if valid.ndim != 2 or valid.dtype != torch.bool or size <= 0 or size % 2 == 0:
        raise ValueError("Expected Boolean H × W validity and a positive odd SSIM window")
    touches_hole = F.max_pool2d((~valid).float()[None, None], size, stride=1, padding=size // 2)
    return touches_hole[0, 0] == 0


def ssim(a: torch.Tensor, b: torch.Tensor, size: int = 11, *, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Mean SSIM over supported centres of H × W × 3 images in [0, 1]."""
    if valid is not None:
        _check_valid(a, b, valid)
        a = a.masked_fill(~valid[..., None], 0)
        b = b.masked_fill(~valid[..., None], 0)
    x = a.permute(2, 0, 1)[None]
    y = b.permute(2, 0, 1)[None]
    c = x.shape[1]
    w = _gaussian_window(size, device=x.device).expand(c, 1, size, size).contiguous()
    pad = size // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x**2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y**2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    if valid is not None:
        s = s[0, :, ssim_support(valid, size)]
        if not s.numel():
            raise ValueError("No valid SSIM support")
    return s.mean()


def photometric_loss(
    render: torch.Tensor, target: torch.Tensor, ssim_weight: float = 0.2, *, valid: torch.Tensor | None = None
) -> torch.Tensor:
    l1 = _difference(render, target, valid).abs().mean()
    if ssim_weight <= 0:
        return l1
    return (1 - ssim_weight) * l1 + ssim_weight * (1 - ssim(render, target, valid=valid))


def psnr(render: torch.Tensor, target: torch.Tensor, *, valid: torch.Tensor | None = None) -> float:
    mse = (_difference(render, target, valid) ** 2).mean().clamp_min(1e-10)
    return float(10 * torch.log10(1.0 / mse))
