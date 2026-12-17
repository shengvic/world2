"""Verify saved camera-frame equivalence before authorising learning on living_room."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from world2.common.io import load_json, save_json, sha256_file
from world2.kaggle.artifacts import find_input
from world2.proxy.program import SceneProgram
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import WORLD_SH_FRAME, GaussianSet
from world2.recon.losses import psnr
from world2.render.backend import GsplatRenderer


def validate_bake(raw: GaussianSet, proxy: GaussianSet, T: np.ndarray) -> None:
    if proxy.meta.get("sh_frame") != WORLD_SH_FRAME or not raw.sh_degree:
        raise ValueError("missing directional colour or proxy frame")
    expected = raw.aligned_to_world(T)
    for key in ("means", "quats", "scales_log", "opacities_logit", "sh0", "shN"):
        if not torch.allclose(getattr(expected, key), getattr(proxy, key), rtol=1e-5, atol=2e-6):
            raise ValueError(f"incorrectly baked {key}")


def inspect(output: Path) -> None:
    capture, recon, proxy = (
        find_input(stage, "living_room", require_done=True) for stage in ("capture", "recon", "proxy")
    )
    if capture is None or recon is None or proxy is None:
        raise RuntimeError("missing phone input")
    program = SceneProgram.load(proxy / "scene_program.json")
    transform = np.asarray(program.world_T_recon)
    ratio = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    raw = GaussianSet.load_pt(recon / "splats.pt")
    aligned = GaussianSet.load_pt(proxy / "splats.pt")
    validate_bake(raw, aligned, transform)
    old = raw.transformed(transform, rotate_sh=False)
    cfg = load_json(recon / "manifest.json")["config"]
    views = ColmapDataset(
        capture / "cameras.json",
        capture / "frames/images",
        "val",
        downscale=cfg["downscale"],
        max_image_side=cfg["max_image_side"],
    )
    renderer = GsplatRenderer()
    rows = []
    for i, view in enumerate(views.cameras):
        cam = view.transformed(transform)
        target = views[i].image
        ref = renderer.render(raw, view)
        out = renderer.render(aligned, cam)
        control = renderer.render(old, cam)
        mask = (out.alpha > 0.1) & (ref.alpha > 0.1)
        if not mask.any():
            raise ValueError("no overlapping pixels in a validation view")
        rows.append(
            dict(
                view=view.name,
                rgb_mae=float(np.abs(ref.rgb - out.rgb).mean()),
                depth_mae=float(np.abs(ref.depth[mask] - out.depth[mask] / ratio).mean()),
                control_mae=float(np.abs(ref.rgb - control.rgb).mean()),
                original_psnr=psnr(torch.from_numpy(ref.rgb).clamp(0, 1), target),
                proxy_psnr=psnr(torch.from_numpy(out.rgb).clamp(0, 1), target),
                control_psnr=psnr(torch.from_numpy(control.rgb).clamp(0, 1), target),
            )
        )
        views._cache.clear()
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "view"}
    save_json(
        output,
        dict(
            frame=WORLD_SH_FRAME,
            source=sha256_file(recon / "splats.pt"),
            proxy=sha256_file(proxy / "splats.pt"),
            n_views=len(rows),
            mean=means,
            views=rows,
        ),
    )
    print("held-out frame change", len(rows), means, flush=True)
    # Original and reframed render should agree within a mean of one 8-bit level.
    if not means["rgb_mae"] < min(1 / 255, means["control_mae"]):
        raise RuntimeError("world-frame render differs from original or fails to improve the negative control")


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
