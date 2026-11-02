"""Frame-wise metrics between two videos (PSNR, SSIM, optional LPIPS)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world2.recon.losses import psnr, ssim


def video_metrics(a: np.ndarray, b: np.ndarray, use_lpips: bool = False) -> dict[str, Any]:
    """a, b: (T, H, W, 3) uint8 or float. Returns means over frames."""
    fa = torch.from_numpy(a.astype(np.float32) / (255.0 if a.dtype == np.uint8 else 1.0))
    fb = torch.from_numpy(b.astype(np.float32) / (255.0 if b.dtype == np.uint8 else 1.0))
    t = min(fa.shape[0], fb.shape[0])
    ps = [psnr(fa[i], fb[i]) for i in range(t)]
    ss = [float(ssim(fa[i], fb[i])) for i in range(t)]
    out: dict[str, Any] = {"n_frames": t, "psnr": float(np.mean(ps)), "ssim": float(np.mean(ss))}
    if use_lpips:
        try:
            import lpips  # type: ignore[import-not-found]

            fn = lpips.LPIPS(net="alex", verbose=False)
            with torch.no_grad():
                vals = [
                    float(fn(fa[i].permute(2, 0, 1)[None] * 2 - 1, fb[i].permute(2, 0, 1)[None] * 2 - 1))
                    for i in range(t)
                ]
            out["lpips"] = float(np.mean(vals))
        except Exception:
            out["lpips"] = None
    return out
