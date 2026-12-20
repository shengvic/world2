"""T4 replay of R2b on the saved orbit. The two single-operation controls share the original mask.

Run with the original proxy and edit/demo directories. JSON contains only measurements and
file hashes. An optional private NPZ holds the float images for visual inspection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json, sha256_file
from world2.eval import edit_metrics as em
from world2.proxy.edit import EditFile, apply_edits, edited_ids, placement_report
from world2.proxy.program import SceneProgram
from world2.proxy.refine import box_silhouette
from world2.recon.gaussians import GaussianSet
from world2.render import edit_clips as ec
from world2.render.backend import GsplatRenderer
from world2.render.edit import edit_splats
from world2.render.mesh2splat import program_to_gaussians


def controls(before: GaussianSet, after: GaussianSet, move: int, remove: int) -> tuple[GaussianSet, GaussianSet]:
    """Reverse each operation separately and require exact equality of all untouched rows."""
    removed_only = before.subset(before.object_ids != remove)
    moved_only = before.clone()
    for name, source in removed_only.tensors().items():
        dest = after.tensors()[name]
        fixed = removed_only.object_ids != move
        if name not in ("means", "quats"):
            if not torch.equal(source, dest):
                raise ValueError(f"unexpected change in {name}")
        elif not torch.equal(source[fixed], dest[fixed]):
            raise ValueError(f"unexpected change outside moved rows of {name}")
        else:
            moved_only.tensors()[name][before.object_ids == move] = dest[~fixed]
    return moved_only, removed_only


def silhouette(program: SceneProgram, ids: list[int], cam: Camera) -> np.ndarray:
    """Diagnostic projection without occlusion. Never used for scoring."""
    mask = np.zeros((cam.h, cam.w), bool)
    for oid in ids:
        obj = program.object_by_id(oid)
        box = box_silhouette(cam, np.asarray(obj.bbox_size()), np.asarray(obj.pose.pos), obj.pose.yaw)
        if box is not None:
            mask |= box
    return mask


def coverage(program: SceneProgram, splats: GaussianSet, oid: int) -> dict[str, Any]:
    obj = program.object_by_id(oid)
    xyz = splats.means[splats.object_ids == oid].cpu().numpy()
    local = (xyz - obj.pose.pos) @ obj.pose.matrix()[:3, :3]
    distance = np.linalg.norm(np.maximum(np.abs(local) - np.asarray(obj.bbox_size()) / 2, 0), axis=1)
    return {
        "rows": len(xyz),
        "inside_box": int((distance == 0).sum()),
        "outside_distance_p95_m": float(np.percentile(distance, 95)),
        "box_height_m": float(obj.bbox_size()[2]),
    }


def inspect_view(
    i: int,
    rgb: np.ndarray,
    changed: np.ndarray,
    excluded: np.ndarray,
    projected: np.ndarray,
    labels: np.ndarray,
    before_mask: np.ndarray,
    after_mask: np.ndarray,
) -> dict[str, Any]:
    """Where is the squared error contributing to the measured PSNR?"""
    energy = np.square(rgb.astype(float) - changed.astype(float)).sum(axis=-1)
    energy[excluded] = 0.0
    total = float(energy.sum())
    y, x = np.nonzero(energy > 0.01)
    weights = {int(k): float(energy[labels == k].sum()) for k in np.unique(labels)}
    dominant = max(weights, key=weights.__getitem__)
    return {
        "view": i,
        "outside_pixels": int((~excluded).sum()),
        "squared_error": total,
        "before_visible_px": int(before_mask.sum()),
        "after_visible_px": int(after_mask.sum()),
        "fraction_in_projected_box": float(energy[projected].sum() / total) if total else None,
        "fraction_near_projected_box": float(energy[em.dilate(projected)].sum() / total) if total else None,
        "dominant_before_proxy_id": dominant if total else None,
        "dominant_fraction": weights[dominant] / total if total else None,
        "rgb_distance_gt_0_1_px": len(x),
        "bounds_xyxy": [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if len(x) else None,
    }


@torch.no_grad()
def replay(proxy: Path, demo: Path, frames: Path | None = None, refitted: Path | None = None) -> dict[str, Any]:
    files = {
        "manifest": proxy / "manifest.json",
        "source": proxy / "splats.pt",
        "edited": demo / "splats_after.pt",
        "edits": demo / "edits.json",
        "metrics": demo / "metrics.json",
        "before": demo / "program_before.json",
        "after": demo / "program_after.json",
        "cameras": demo / "orbit/before/cameras.json",
    }
    hashes = {k: sha256_file(p) for k, p in files.items()}
    if hashes["cameras"] != sha256_file(demo / "orbit/after/cameras.json"):
        raise ValueError("different cameras")
    historic = load_json(files["metrics"])
    before, after = SceneProgram.load(files["before"]), SceneProgram.load(files["after"])
    ids = edited_ids(before, after)
    if ids["moved"] != [26] or ids["removed"] != [18] or ids["created"]:
        raise ValueError("expected the R2b demo")
    cams = load_cameras(files["cameras"])
    a, b = GaussianSet.load_pt(files["source"]), GaussianSet.load_pt(files["edited"])
    generated, _ = edit_splats(a, before, after)
    if any(not torch.equal(generated.tensors()[k], tensor) for k, tensor in b.tensors().items()):
        raise ValueError("the saved edit does not reproduce")
    moved, removed = controls(a, b, 26, 18)
    spacing = float(a.meta["spacing"])
    renderer = GsplatRenderer()

    def render(g: GaussianSet) -> tuple[np.ndarray, np.ndarray]:
        gs = g.to(renderer.device)
        views = [renderer.render(gs, c, background=np.array([0.9, 0.9, 0.9])) for c in cams]
        return np.stack([v.rgb for v in views]), np.stack([v.alpha for v in views])

    rgb, _ = render(a)
    changed, alpha = render(b)
    mb = ec.proxy_masks(before, ids, cams, renderer, spacing)
    ma = ec.proxy_masks(after, ids, cams, renderer, spacing)
    masks = em.dilate(mb | ma)
    score = em.locality_psnr(rgb, changed, masks)
    original = historic["locality_psnr_db"]
    diff = np.abs(np.asarray(score["per_view"]) - original["per_view"])
    if len(cams) != 24 or not np.all(np.isfinite(diff)):
        raise ValueError("incomplete orbit")
    diagnostics = []
    proxy_before = program_to_gaussians(before, spacing, mode="proxy", textured=False, seed=0)
    failed = [i for i, value in enumerate(original["per_view"]) if value < em.LOCALITY_MIN_DB]
    seg = ec.render_views(before, proxy_before, [cams[i] for i in failed], renderer).seg
    for i, labels in zip(failed, seg, strict=True):
        projected = silhouette(before, [18, 26], cams[i]) | silhouette(after, [26], cams[i])
        diagnostics.append(inspect_view(i, rgb[i], changed[i], masks[i], projected, labels, mb[i], ma[i]))
    if frames:
        np.savez_compressed(
            frames,
            indices=failed,
            before=rgb[failed],
            after=changed[failed],
            excluded=masks[failed],
            proxy_labels=seg,
            before_mask=mb[failed],
            after_mask=ma[failed],
        )
    result: dict[str, Any] = {
        "inputs_sha256": hashes,
        "spacing_m": spacing,
        "views": len(cams),
        "unchanged_rows_equal": True,
        "locality_psnr_db": score,
        "max_abs_replay_difference_db": float(diff.max()),
        "hole_fraction": em.hole_fraction(mb, alpha),
        "failed_views": diagnostics,
        "controls_same_mask": {
            "move_26_only": em.locality_psnr(rgb, render(moved)[0], masks),
            "remove_18_only": em.locality_psnr(rgb, render(removed)[0], masks),
            "clip_rgb_0_1": em.locality_psnr(rgb.clip(0, 1), changed.clip(0, 1), masks),
        },
        "object_geometry": {str(i): coverage(before, a, i) for i in (18, 26, 66, 12, 10)},
    }
    if refitted is not None:
        # An independent refit of the complete room on its original capture masks.
        # Bind the unmodified operations to that new geometry, leaving the archived demo intact.
        revised = SceneProgram.load(refitted)
        if [o.id for o in revised.objects] != [o.id for o in before.objects]:
            raise ValueError("refitted room has different object IDs")
        edits = EditFile.load(files["edits"]).model_copy(update={"base_program_sha": revised.sha()})
        new = apply_edits(revised, edits)
        if edited_ids(revised, new) != ids:
            raise ValueError("refit changed the operations")
        edited, _ = edit_splats(a, revised, new)
        other, new_alpha = render(edited)
        rb = ec.proxy_masks(revised, ids, cams, renderer, spacing)
        ra = ec.proxy_masks(new, ids, cams, renderer, spacing)
        result["refit_diagnostic"] = {
            "input_sha256": sha256_file(refitted),
            "before_sha": revised.sha(),
            "after_sha": new.sha(),
            "edits_sha": edits.sha(),
            "placement": placement_report(new, ids["moved"]),
            "locality_psnr_db": em.locality_psnr(rgb, other, em.dilate(rb | ra)),
            "original_masks_psnr_db": em.locality_psnr(rgb, other, masks),
            "hole_fraction": em.hole_fraction(rb, new_alpha),
            "residue_ratio": em.residue_ratio(a, edited, revised, [18, 26]),
            "visible_pixels_at_original_worst": {
                "before": int(rb[original["worst_view"]].sum()),
                "after": int(ra[original["worst_view"]].sum()),
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proxy", type=Path)
    parser.add_argument("demo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--refitted", type=Path, help="optional separate control from experiments.refit_boxes")
    args = parser.parse_args()
    result = replay(args.proxy, args.demo, args.frames, args.refitted)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(result["failed_views"], flush=True)
