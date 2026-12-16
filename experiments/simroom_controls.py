"""Controls for the direct M3 review. Preserve the original cameras, states and segmentation files."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json, load_npz, save_json, sha256_file
from world2.eval.silhouette_alignment import _summary, compare_saved
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer
from world2.render.compositor import SceneAssets, compose, poses_from_rollout, render_rollout
from world2.sim.rollout import Rollout


def replay_saved(site: Path, assets: SceneAssets, renderer: CpuSplatRenderer) -> int:
    """Positive control for timing/decoding only. This deliberately draws the *original* geometry."""
    ro = Rollout.load(site)
    saved = load_npz(site / "seg.npz")["seg"]
    if len(saved) != ro.n_frames or len(ro.cameras) != ro.n_frames:
        raise ValueError("replay frame count differs")
    for k, cam in enumerate(ro.cameras):
        objects, robot = poses_from_rollout(ro, k)
        pred = compose(assets, objects, robot, cam, renderer, modes=("seg",))
        if not np.array_equal(pred.seg, saved[k]):
            raise ValueError(f"seg replay mismatch at {site.name} frame {k}")
    return ro.n_frames


def controls(artifacts: Path, review: Path, out: Path) -> dict[str, Any]:
    ref = load_json(review)
    proxy = artifacts / "proxy/simroom"
    for name, expected in ref["sha256"].items():
        if sha256_file(proxy / name) != expected:
            raise ValueError("original assets have changed")
    out.mkdir(parents=True, exist_ok=False)
    program = SceneProgram.load(proxy / "scene_program.json")
    gs = GaussianSet.load_pt(proxy / "splats.pt")
    renderer = CpuSplatRenderer()
    real = SceneAssets.from_program(program, gs, spacing=ref["spacing"])
    boxes = SceneAssets.from_program(program, spacing=ref["spacing"], textured=False)
    report: dict[str, Any] = {
        "schema": "world2.silhouette-controls/1",
        "scene": "simroom",
        "review_sha256": sha256_file(review),
        "spacing": ref["spacing"],
        "renderer": type(renderer).__name__,
        "replayed_frames_exact": 0,
        "variants": {},
    }
    for run in ref["runs"]:
        site = artifacts / "rollouts/simroom/rollouts" / run["rollout"]
        for name, expected in run["sha256"].items():
            if sha256_file(site / name) != expected:
                raise ValueError("original rollout changed")
        report["replayed_frames_exact"] += replay_saved(site, real, renderer)
        ro = Rollout.load(site)
        if any((cam.w, cam.h) != (64, 48) for cam in ro.cameras):
            raise ValueError("expected the 64 x 48 CPU end-to-end panel")
        for key, scale, assets in (("same_boxes", 1, boxes), ("same_poses_256", 4, real)):
            dest = out / key / site.name
            scaled = replace(ro, cameras=[cam.resized(scale) for cam in ro.cameras])
            scaled.save(dest)
            render_rollout(scaled, assets, renderer, dest, modes=("seg", "proxy"))
            result = compare_saved(dest, assets, renderer)
            save_json(dest / "diagnostic.json", result)
            print(key, site.name, result["median_iou"], result["missed"], flush=True)
    for key in ("same_boxes", "same_poses_256"):
        paths = sorted((out / key).glob("*/diagnostic.json"))
        runs = [load_json(p) for p in paths]
        rows = [x for run in runs for x in run["counts"]]
        report["variants"][key] = {
            **_summary(rows),
            "frames": sum(run["frames"] for run in runs),
            "max_proxy_mae": max(run["max_proxy_mae"] for run in runs),
            "run_sha256": {p.parent.name: sha256_file(p) for p in paths},
        }
    save_json(out / "controls.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifacts", type=Path, required=True)
    cli.add_argument("--review", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(controls(args.artifacts, args.review, args.out))
