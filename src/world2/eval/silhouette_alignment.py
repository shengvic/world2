"""M3 direct SimRoom review. Compare the saved segmentation to an ID pass on the proxy.

Run with --artifacts PATH/TO/artifacts --out FILE. The result is evidence for the owner,
never an automatic attestation. No boxes from the analytic SimRoom reference are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json, load_npz, read_mp4, save_json, sha256_file
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer, SplatRenderer, seg_from_channels
from world2.render.compositor import ROBOT_ID, SceneAssets, poses_from_rollout
from world2.sim.rollout import Rollout


def object_counts(saved: np.ndarray, proxy: np.ndarray, ids: list[int]) -> list[dict[str, int]]:
    """Count every object with a nonempty union, including one-sided appearances."""
    if saved.ndim != 2 or saved.shape != proxy.shape:
        raise ValueError("segmentation and proxy must have the same 2D shape")
    unknown = (set(np.unique(saved)) | set(np.unique(proxy))) - {-1, ROBOT_ID, *ids}
    if unknown:
        raise ValueError(f"unknown object ids {sorted(unknown)}")
    rows = []
    for oid in ids:
        a, b = saved == oid, proxy == oid
        union = int(np.count_nonzero(a | b))
        if union:
            rows.append(
                dict(id=oid, saved=int(a.sum()), proxy=int(b.sum()), intersection=int((a & b).sum()), union=union)
            )
    return rows


def _summary(rows: list[dict[str, int]]) -> dict[str, Any]:
    ious = [r["intersection"] / r["union"] for r in rows]
    return {
        "object_frames": len(rows),
        "missed": sum(r["saved"] == 0 for r in rows),
        "spurious": sum(r["proxy"] == 0 for r in rows),
        "pooled_iou": sum(r["intersection"] for r in rows) / sum(r["union"] for r in rows) if rows else None,
        "median_iou": float(np.median(ious)) if rows else None,
        "worst_iou": min(ious, default=None),
        "exact": sum(i == 1 for i in ious),
    }


def compare_saved(directory: Path, assets: SceneAssets, renderer: SplatRenderer) -> dict[str, Any]:
    rollout = Rollout.load(directory)
    ids = [o.id for o in assets.program.objects]
    if len(set(rollout.object_ids)) != len(rollout.object_ids) or set(rollout.object_ids) != set(ids):
        raise ValueError("rollout and program object ids differ")
    meta = load_json(directory / "render_meta.json")
    n = rollout.n_frames
    if n == 0 or n != len(rollout.cameras) or n != meta["n_frames"]:
        raise ValueError("frame counts differ or empty rollout")
    saved = load_npz(directory / "seg.npz")["seg"]
    video = read_mp4(directory / "proxy.mp4")
    shape = (n, meta["h"], meta["w"])
    if saved.dtype.kind not in "iu" or saved.shape != shape or video.shape != (*shape, 3):
        raise ValueError("unexpected saved shape or noninteger segmentation")
    files = ("rollout.npz", "cameras.json", "render_meta.json", "proxy.mp4", "seg.npz")
    rows: list[dict[str, int]] = []
    mae = []
    for k, cam in enumerate(rollout.cameras):
        if (cam.h, cam.w) != shape[1:]:
            raise ValueError("camera and render dimensions differ")
        objects, robot = poses_from_rollout(rollout, k)
        # The same proxy geometry provides the colour pass and the ID pass. Do not infer
        # labels from compressed colours or re-render the reconstruction that supplied seg.
        gp = assets._assemble(True, objects, robot)
        rgb = renderer.render(gp, cam, background=np.array([0.19, 0.2, 0.23])).rgb
        mae.append(float(np.abs(rgb - video[k].astype(np.float32) / 255).mean()))
        channels = renderer.render(gp, cam, colors=assets._onehot(gp))
        proxy = seg_from_channels(channels.rgb, [-1, *assets.channel_ids], channels.alpha)
        rows.extend({"frame": k, **r} for r in object_counts(saved[k], proxy, ids))
    return {
        "rollout": directory.name,
        "sha256": {name: sha256_file(directory / name) for name in files},
        "frames": n,
        "proxy_mae": mae,
        "max_proxy_mae": max(mae),
        **_summary(rows),
        "counts": rows,
    }


def review_simroom(artifacts: Path) -> dict[str, Any]:
    proxy = artifacts / "proxy" / "simroom"
    program = SceneProgram.load(proxy / "scene_program.json")
    gs = GaussianSet.load_pt(proxy / "splats.pt")
    spacing = float(gs.meta.get("spacing", 0.1))
    assets = SceneAssets.from_program(program, gs, spacing=spacing)
    renderer = CpuSplatRenderer()
    root = artifacts / "rollouts" / "simroom"
    runs = [compare_saved(p, assets, renderer) for p in sorted((root / "rollouts").glob("r*")) if p.is_dir()]
    if not runs:
        raise ValueError("no saved SimRoom rollouts")
    rows = [row for run in runs for row in run["counts"]]
    return {
        "schema": "world2.silhouette-review/1",
        "scene": "simroom",
        "renderer": "CpuSplatRenderer",
        "reference": "one-hot ID render of proxy geometry at saved poses, checked against proxy.mp4",
        "excluded_ids": [-1, ROBOT_ID],
        "spacing": spacing,
        "sha256": {name: sha256_file(proxy / name) for name in ("scene_program.json", "splats.pt")},
        "frames": sum(run["frames"] for run in runs),
        "max_proxy_mae": max(run["max_proxy_mae"] for run in runs),
        **_summary(rows),
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review = review_simroom(args.artifacts)
    save_json(args.out, review)
    print({key: value for key, value in review.items() if key != "runs"})
