"""Novel-view metrics (PSNR / SSIM / optional LPIPS) on held-out cameras."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.io import write_image
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import GaussianSet
from world2.recon.losses import psnr, ssim
from world2.render.backend import SplatRenderer


def _lpips_fn() -> Any:
    try:
        import lpips  # type: ignore[import-not-found]

        return lpips.LPIPS(net="alex", verbose=False)
    except Exception:
        return None


def evaluate_nvs(
    gs: GaussianSet,
    ds: ColmapDataset,
    renderer: SplatRenderer,
    out_dir: Path | None = None,
    use_lpips: bool = False,
    max_views: int | None = None,
) -> dict[str, Any]:
    if ds.view_split is not None and ds.split != "val":
        raise ValueError("Score only held-out panorama views")
    if any(gs.meta.get(k) != ds.checkpoint_meta.get(k) for k in ("split_sha256", "inputs_sha256")):
        raise ValueError("The reconstruction and the scoring split or inputs differ")
    fn = _lpips_fn() if use_lpips else None
    rows = []
    n = len(ds) if max_views is None else min(len(ds), max_views)
    for i in range(n):
        item = ds[i]
        out = renderer.render(gs, item.camera)
        render = torch.from_numpy(out.rgb).clamp(0, 1)
        target = item.image
        row: dict[str, Any] = {
            "view": item.camera.name,
            "psnr": psnr(render, target),
            "ssim": float(ssim(render, target)),
        }
        if fn is not None:
            with torch.no_grad():
                a = render.permute(2, 0, 1)[None] * 2 - 1
                b = target.permute(2, 0, 1)[None] * 2 - 1
                row["lpips"] = float(fn(a, b))
        rows.append(row)
        if out_dir is not None:
            write_image(Path(out_dir) / f"{item.camera.name}_render.png", out.rgb)
            write_image(Path(out_dir) / f"{item.camera.name}_target.png", target.numpy())
    metrics: dict[str, Any] = {"n_views": len(rows), "per_view": rows}
    for k in ("psnr", "ssim", "lpips"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            metrics[k] = float(np.mean(vals))
    return metrics
