"""Novel-view metrics (PSNR / SSIM / optional LPIPS) on held-out cameras."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.io import write_image
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import GaussianSet
from world2.recon.losses import psnr, ssim, ssim_support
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
    masked = ds.view_split is not None
    fn = _lpips_fn() if use_lpips and not masked else None
    rows = []
    n = len(ds) if max_views is None else min(len(ds), max_views)
    for i in range(n):
        item = ds[i]
        out = renderer.render(gs, item.camera)
        render = torch.from_numpy(out.rgb).clamp(0, 1)
        target, valid = item.image, item.valid
        if masked and valid is None:
            raise ValueError("Missing spherical validity mask")
        row: dict[str, Any] = {
            "view": item.camera.name,
            "psnr": psnr(render, target, valid=valid),
            "ssim": float(ssim(render, target, valid=valid)),
        }
        if valid is not None:
            row.update(n_valid_pixels=int(valid.sum()), n_ssim_pixels=int(ssim_support(valid).sum()))
        if fn is not None:
            with torch.no_grad():
                a = render.permute(2, 0, 1)[None] * 2 - 1
                b = target.permute(2, 0, 1)[None] * 2 - 1
                row["lpips"] = float(fn(a, b))
        rows.append(row)
        if out_dir is not None:
            rgb = out.rgb
            if valid is not None:
                rgb = np.where(valid.numpy()[..., None], rgb, 0)
                target = target.masked_fill(~valid[..., None], 0)
            write_image(Path(out_dir) / f"{item.camera.name}_render.png", rgb)
            write_image(Path(out_dir) / f"{item.camera.name}_target.png", target.numpy())
    metrics: dict[str, Any] = {"n_views": len(rows), "per_view": rows}
    if masked:
        if not rows:
            raise ValueError("No valid held-out support")
        for key in ("n_valid_pixels", "n_ssim_pixels"):
            metrics[key] = sum(r[key] for r in rows)
        metrics["unavailable"] = {"lpips": "Masked LPIPS support has not been verified"}
    for k in ("psnr", "ssim", "lpips"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            metrics[k] = float(np.mean(vals))
    return metrics
