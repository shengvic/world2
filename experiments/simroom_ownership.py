"""SimRoom-only attribution experiment. Never substitute these assisted labels for seg.npz."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.io import load_json, load_npz, save_json_strict, sha256_file
from world2.eval.silhouette_alignment import _summary, object_counts
from world2.proxy.planes import architecture_mask
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer, seg_from_channels
from world2.render.compositor import SceneAssets, compose, poses_from_rollout
from world2.sim.rollout import Rollout


def control_ids(
    original: np.ndarray, saved: np.ndarray, matches: list[dict[str, Any]], excluded: np.ndarray, dynamic_ids: set[int]
) -> dict[str, np.ndarray]:
    """Translate synthetic IDs via the measured object matching, preserving background and IDs of zero."""
    mapping = {r["gt_id"]: r["pred_id"] for r in matches if r["class_match"]}
    if (
        len(matches) != len(mapping)
        or len(set(mapping.values())) != len(mapping)
        or set(mapping) != set(np.unique(original)) - {-1}
        or set(mapping.values()) != set(np.unique(saved)) - {-1}
    ):
        raise ValueError("incomplete or ambiguous reference mapping")
    if np.any(saved[excluded] != -1):
        raise ValueError("an excluded Gaussian already has an owner")
    reference = np.full_like(saved, -1)
    for old, new in mapping.items():
        reference[original == old] = new
    static = ~np.isin(reference, sorted(dynamic_ids))
    return {
        "band_static": np.where(excluded & static, reference, saved),
        "band_all": np.where(excluded, reference, saved),
        "reference": reference,
    }


def static_control(recovered: SceneProgram, original: SceneProgram, matches: list[dict[str, Any]]) -> SceneProgram:
    """Keep the recovered IDs, room and moving geometry. Substitute the original fixed boxes."""
    control = recovered.model_copy(deep=True)
    for row in matches:
        obj = control.object_by_id(row["pred_id"])
        if obj.mobility == "static":
            truth = original.object_by_id(row["gt_id"])
            obj.pose, obj.shape = truth.pose, truth.shape
    return control


def mask_errors(rows: list[dict[str, int]]) -> int:
    """Count the symmetric difference across all object masks, including implicit empty pairs."""
    return sum(row["union"] - row["intersection"] for row in rows)


def measure(artifacts: Path, review: Path) -> dict[str, Any]:
    record = load_json(review)
    root = artifacts / "proxy/simroom"
    for name, digest in record["sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("proxy differs from review")
    raw_path = artifacts / "recon/simroom/splats.pt"
    raw = GaussianSet.load_pt(raw_path)
    gs = GaussianSet.load_pt(root / "splats.pt")
    program = SceneProgram.load(root / "scene_program.json")
    if (
        program.name != "simroom"
        or not torch.equal(gs.means, raw.means)
        or not np.array_equal(program.world_T_recon, np.eye(4))
    ):
        raise ValueError("requires unchanged SimRoom point order and world frame")
    spacing = record["spacing"]
    matches = load_json(root / "metrics.json")["gt_match"]["per_object"]
    excluded = architecture_mask(gs.means.numpy(), program.room, spacing)
    current = gs.object_ids.numpy()
    dynamic = {o.id for o in program.dynamic_objects()}
    labels = control_ids(raw.object_ids.numpy(), current, matches, excluded, dynamic)
    reference = labels["reference"]
    objects = [o.id for o in program.objects]
    variants = {
        name: SceneAssets.from_program(
            program, replace(gs, object_ids=torch.from_numpy(ids)), spacing=spacing, proxy=False
        )
        for name, ids in labels.items()
    }
    base = SceneAssets.from_program(program, gs, spacing=spacing)
    gt_path = artifacts / "capture/simroom/gt/scene_program.json"
    gt_static = static_control(program, SceneProgram.load(gt_path), matches)
    geometry = SceneAssets.from_program(gt_static, spacing=spacing, textured=False)
    renderer = CpuSplatRenderer()
    counts: dict[str, list[dict[str, int]]] = {
        k: [] for k in ["saved", *variants, "static_boxes", "static_boxes_with_reference"]
    }
    mask_pixels = 0
    for run in record["runs"]:
        folder = artifacts / "rollouts/simroom/rollouts" / run["rollout"]
        if any(sha256_file(folder / key) != digest for key, digest in run["sha256"].items()):
            raise ValueError("rollout differs from review")
        ro = Rollout.load(folder)
        saved = load_npz(folder / "seg.npz")["seg"]
        mask_pixels += saved.size * len(objects)
        original = []
        for i, cam in enumerate(ro.cameras):
            poses, robot = poses_from_rollout(ro, i)
            boxes = base._assemble(True, poses, robot)
            view = renderer.render(boxes, cam, colors=base._onehot(boxes))
            proxy = seg_from_channels(view.rgb, [-1, *base.channel_ids], view.alpha)
            original.extend({"frame": i, **r} for r in object_counts(saved[i], proxy, objects))
            fixed = compose(geometry, poses, robot, cam, renderer, modes=("seg",)).seg
            counts["static_boxes"].extend(object_counts(saved[i], fixed, objects))
            for key, assets in variants.items():
                seg = compose(assets, poses, robot, cam, renderer, modes=("seg",)).seg
                counts[key].extend(object_counts(seg, proxy, objects))
                if key == "reference":
                    counts["static_boxes_with_reference"].extend(object_counts(seg, fixed, objects))
        if original != run["counts"]:
            raise ValueError("saved object counts changed")
        counts["saved"].extend(original)

    def breakdown(oid: int) -> dict[str, Any]:
        target = reference == oid
        return {
            "synthetic": int(target.sum()),
            "excluded": int((target & excluded).sum()),
            "assigned_correctly": int((target & (current == oid)).sum()),
            "assigned_other_points": int((~target & (current == oid)).sum()),
            "overlap": {k: _summary([r for r in rows if r["id"] == oid]) for k, rows in counts.items()},
        }

    return {
        "schema": "world2.simroom-ownership/1",
        "diagnostic_only": True,
        "review_sha256": sha256_file(review),
        "recon_sha256": sha256_file(raw_path),
        "gt_program_sha256": sha256_file(gt_path),
        "metrics_sha256": sha256_file(root / "metrics.json"),
        "dynamic_ids": sorted(dynamic),
        "frames": record["frames"],
        "spacing_m": spacing,
        "synthetic_object_points": int((reference >= 0).sum()),
        "excluded_object_points": int(((reference >= 0) & excluded).sum()),
        "assigned_correctly": int(((reference >= 0) & (current == reference)).sum()),
        "restored": {k: int((ids != current).sum()) for k, ids in labels.items()},
        "mask_pixels": mask_pixels,
        "overlap": {k: {**_summary(v), "mask_errors": mask_errors(v)} for k, v in counts.items()},
        "objects": {str(o.id): {"name": o.name, **breakdown(o.id)} for o in program.objects},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifacts", type=Path, required=True)
    cli.add_argument("--review", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = measure(args.artifacts, args.review)
    save_json_strict(args.out, result)
    print(result["overlap"])
