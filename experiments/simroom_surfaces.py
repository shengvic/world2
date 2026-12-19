"""Attribute the SimRoom silhouette change on paired poses and independent views.

Run with python -m experiments.simroom_surfaces. Each input directory holds its
own artifacts/ and review.json from world2.eval.silhouette_alignment. The direct
reviews stand on their own. These replays never supply acceptance evidence.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.simroom_controls import replay_saved
from experiments.simroom_ownership import mask_errors
from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json, load_npz, save_json_strict, sha256_file, sha256_json
from world2.eval.proxy_metrics import box_iou_3d, match_objects
from world2.eval.silhouette_alignment import _summary, object_counts, review_simroom
from world2.proxy.planes import architecture_mask
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer, seg_from_channels
from world2.render.compositor import SceneAssets, poses_from_rollout
from world2.sim.rollout import Rollout


def check_pair(a: SceneProgram, x: GaussianSet, b: SceneProgram, y: GaussianSet) -> None:
    """A label swap is meaningful only for the same points, world frame and IDs."""
    if a.name != "simroom" or b.name != a.name or a.room != b.room or a.robots != b.robots:
        raise ValueError("different rooms or robots")
    if a.world_T_recon != b.world_T_recon or not np.array_equal(a.world_T_recon, np.eye(4)):
        raise ValueError("expected the original SimRoom frame")
    if [(o.id, o.name, o.cls) for o in a.objects] != [(o.id, o.name, o.cls) for o in b.objects]:
        raise ValueError("object identities changed")
    if x.meta["spacing"] != y.meta["spacing"]:
        raise ValueError("different spacings")
    for key, tensor in x.tensors().items():
        if key != "object_ids" and not torch.equal(tensor, y.tensors()[key]):
            raise ValueError(f"reconstruction changed at {key}")


def held_out_views() -> list[Camera]:
    """Two independent sweeps, inward from above and outward from near the centre."""
    views = []
    for k in range(12):
        a = (k + 0.5) * np.pi / 6
        direction = np.array([np.cos(a), np.sin(a), 0.0])
        outer = direction * [2.4, 2.0, 0.0]
        views.append(Camera.look_at(f"in_{k}", outer + [0, 0, 2.15], np.array([0, 0, 0.45]), 96, 72, 80))
        views.append(Camera.look_at(f"out_{k}", 0.2 * direction + [0, 0, 1.25], outer + [0, 0, 0.65], 96, 72, 80))
    return views


def _summary_with_errors(rows: list[dict[str, int]]) -> dict[str, Any]:
    return {**_summary(rows), "mask_errors": mask_errors(rows)}


def _verified(root: Path, renderer: CpuSplatRenderer) -> tuple[SceneAssets, GaussianSet, dict[str, Any]]:
    record = load_json(root / "review.json")
    proxy = root / "artifacts/proxy/simroom"
    if review_simroom(root / "artifacts") != record:
        raise ValueError("artifacts or counts no longer match the direct review")
    p = SceneProgram.load(proxy / "scene_program.json")
    g = GaussianSet.load_pt(proxy / "splats.pt")
    if not np.array_equal(g.object_ids.numpy(), np.load(proxy / "object_ids.npy")):
        raise ValueError("the two ownership exports differ")
    assets = SceneAssets.from_program(p, g, spacing=record["spacing"])
    for run in record["runs"]:
        folder = root / "artifacts/rollouts/simroom/rollouts" / run["rollout"]
        replay_saved(folder, assets, renderer)
    return assets, g, record


def _restore_geometry(old: SceneProgram, new: SceneProgram, classes: set[str] | None = None) -> SceneProgram:
    # Keep the original mobility classification and object IDs throughout the paired comparison.
    out = old.copy_with()
    for obj in out.objects:
        if classes is None or obj.cls in classes:
            replacement = new.object_by_id(obj.id)
            obj.shape, obj.pose = replacement.shape, replacement.pose
    return out


def _ownership(truth: np.ndarray, current: np.ndarray, excluded: np.ndarray) -> dict[str, int]:
    obj = truth >= 0
    correct = obj & (current == truth)
    return {
        "correct": int(correct.sum()),
        "unassigned": int((obj & (current < 0)).sum()),
        "wrong_object": int((obj & (current >= 0) & ~correct).sum()),
        "architecture_assigned": int((~obj & (current >= 0)).sum()),
        "recovered_in_excluded_band": int((correct & excluded).sum()),
    }


def _score_objects(
    root: Path, before: SceneProgram, after: SceneProgram, x: GaussianSet, y: GaussianSet
) -> dict[str, Any]:
    # The reference is opened only for evaluation, after both runs have completed.
    gt = root / "artifacts/capture/simroom/gt"
    original = GaussianSet.load_pt(gt / "splats.pt")
    raw = GaussianSet.load_pt(root / "artifacts/recon/simroom/splats.pt")
    ref = SceneProgram.load(gt / "scene_program.json")
    check_pair(after, y, after, raw)
    if raw.meta.get("init") != "gt" or not torch.equal(raw.object_ids, original.object_ids):
        raise ValueError("no verified correspondence to the original surface samples")
    pairs = match_objects(after, ref)["per_object"]
    if len(pairs) != len(before.objects) or not all(r["class_match"] for r in pairs):
        raise ValueError("reference matching is incomplete")
    truth = np.full(len(x), -1, dtype=np.int64)
    old_ids, new_ids = x.object_ids.numpy(), y.object_ids.numpy()
    excluded = architecture_mask(y.means.numpy(), after.room, y.meta["spacing"])
    objects = {}
    for row in pairs:
        oid = row["pred_id"]
        a, b = before.object_by_id(oid), after.object_by_id(oid)
        target = ref.object_by_id(row["gt_id"])
        points = original.object_ids.numpy() == target.id
        truth[points] = oid
        objects[b.cls] = {
            "id": oid,
            "points": int(points.sum()),
            "excluded": int((points & excluded).sum()),
            "before_correct": int((points & (old_ids == oid)).sum()),
            "after_correct": int((points & (new_ids == oid)).sum()),
            "before_size_m": a.bbox_size(),
            "after_size_m": b.bbox_size(),
            "reference_size_m": target.bbox_size(),
            "before_iou_3d": box_iou_3d(a, target),
            "after_iou_3d": box_iou_3d(b, target),
        }
    return {
        "objects": objects,
        "object_samples": int((truth >= 0).sum()),
        "room_samples": int((truth < 0).sum()),
        "changed_labels": int((old_ids != new_ids).sum()),
        "before": _ownership(truth, old_ids, excluded),
        "after": _ownership(truth, new_ids, excluded),
    }


def _draw(
    renderer: CpuSplatRenderer,
    cam: Camera,
    poses: dict[int, tuple[np.ndarray, np.ndarray]],
    robot: tuple[np.ndarray, np.ndarray] | None,
    assets: SceneAssets,
    proxy: bool,
) -> np.ndarray:
    gs = assets._assemble(proxy, poses, robot)
    view = renderer.render(gs, cam, colors=assets._onehot(gs))
    return seg_from_channels(view.rgb, [-1, *assets.channel_ids], view.alpha)


def measure(before: Path, after: Path, samples: Path | None = None) -> dict[str, Any]:
    renderer = CpuSplatRenderer()
    old, x, base = _verified(before, renderer)
    new, y, direct = _verified(after, renderer)
    a, b = old.program, new.program
    check_pair(a, x, b, y)
    ids = [o.id for o in a.objects]
    spacing = base["spacing"]
    pair = _restore_geometry(a, b, {"cabinet", "desk"})
    first = SceneAssets.from_program(pair, spacing=spacing, textured=False)
    reshaped = SceneAssets.from_program(_restore_geometry(a, b), y, spacing=spacing)
    relabelled = SceneAssets.from_program(a, y, spacing=spacing, proxy=False)
    buckets: dict[str, list[dict[str, int]]] = defaultdict(list)
    pixels = 0
    examples: dict[str, tuple[int, str, int, np.ndarray]] = {}

    for run in base["runs"]:
        folder = before / "artifacts/rollouts/simroom/rollouts" / run["rollout"]
        ro = Rollout.load(folder)
        saved = load_npz(folder / "seg.npz")["seg"]
        pixels += saved.size * len(ids)
        rows = []
        for k, cam in enumerate(ro.cameras):
            poses, robot = poses_from_rollout(ro, k)

            draw = partial(_draw, renderer, cam, poses, robot)
            original = draw(old, True)
            boxes = draw(reshaped, True)
            both = draw(reshaped, False)
            variants = {
                "original": (saved[k], original),
                "cabinet_desk_only": (saved[k], draw(first, True)),
                "all_geometry": (saved[k], boxes),
                "ownership_only": (draw(relabelled, False), original),
                "both": (both, boxes),
            }
            for key, (observed, projected) in variants.items():
                counts = object_counts(observed, projected, ids)
                if key == "original":
                    rows.extend({"frame": k, **r} for r in counts)
                buckets[key].extend(counts)
            for obj in pair.objects:
                if obj.cls in {"cabinet", "desk"}:
                    error = int(np.count_nonzero((saved[k] == obj.id) ^ (original == obj.id)))
                    if obj.cls not in examples or error > examples[obj.cls][0]:
                        masks = np.stack([v == obj.id for v in (saved[k], original, boxes, both)])
                        examples[obj.cls] = error, run["rollout"], k, masks
        if rows != run["counts"]:
            raise ValueError("original counts differ from the direct review")

    holdout = held_out_views()
    known = load_cameras(after / "artifacts/capture/simroom/cameras.json")
    for path in (before, after):
        for directory in sorted((path / "artifacts/rollouts/simroom/rollouts").glob("r*")):
            known.extend(Rollout.load(directory).cameras)
    if any(np.allclose(c.viewmat, k.viewmat) for c in holdout for k in known):
        raise ValueError("held-out view was already used")
    held: dict[str, Any] = {}
    for label, scene in (("before", old), ("after", new)):
        rows = []
        for cam in holdout:
            draw = partial(_draw, renderer, cam, {}, None)
            rows.extend(object_counts(draw(scene, False), draw(scene, True), ids))
        held[label] = _summary_with_errors(rows)
    if samples is not None:
        np.savez_compressed(samples, **{key: value[3] for key, value in examples.items()})
    rows = [r for run in direct["runs"] for r in run["counts"]]
    return {
        "schema": "world2.simroom-surfaces/1",
        "before_review_sha256": sha256_file(before / "review.json"),
        "before_runs_sha256": sha256_json(base["runs"]),
        "before_program_sha256": base["sha256"]["scene_program.json"],
        "after_review_sha256": sha256_file(after / "review.json"),
        "ownership": _score_objects(after, a, b, x, y),
        "proxy": {
            label: {
                key: metrics[key]
                for key in (
                    "recovered_frac",
                    "mask_agreement_median_before",
                    "mask_agreement_median",
                    "mask_agreement_median_exported",
                    "sim_sanity",
                    "n_dynamic",
                )
            }
            for label, metrics in (
                ("before", load_json(before / "artifacts/proxy/simroom/metrics.json")),
                ("after", load_json(after / "artifacts/proxy/simroom/metrics.json")),
            )
        },
        "original_poses": {
            "frames": base["frames"],
            "binary_mask_pixels": pixels,
            "results": {key: _summary_with_errors(lines) for key, lines in buckets.items()},
            "by_class": {
                o.cls: {
                    key: _summary_with_errors([r for r in lines if r["id"] == o.id]) for key, lines in buckets.items()
                }
                for o in a.objects
            },
            "largest_original_errors": {
                key: {"mask_errors": error, "rollout": rollout, "frame": frame}
                for key, (error, rollout, frame, _) in examples.items()
            },
        },
        "held_out": {"n_views": len(holdout), "camera_sha256": sha256_json([c.to_dict() for c in holdout]), **held},
        "fresh": _summary_with_errors(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=Path, help="optional original-pose binary arrays for the comparison plot")
    args = parser.parse_args()
    result = measure(args.before, args.after, args.samples)
    save_json_strict(args.out, result)
    print(result["original_poses"]["results"])
    print(result["held_out"])
