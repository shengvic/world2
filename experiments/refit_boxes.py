"""Paired mask and support checks on an archived proxy. All outputs stay in the chosen private folder.

Replay the exact assignment, fit from the lifted boxes and check the same objects after export.
The optional camera split hides every fifth camera from fitting AND support selection. The original
lift saw all masks, so this is a check of refinement only, not independent scene validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from experiments.mask_support import MaskReplay, recover
from world2.common.io import save_json_strict, sha256_file
from world2.eval.sim_sanity import sim_sanity
from world2.proxy.objects import settle_mobility
from world2.proxy.program import SceneProgram
from world2.proxy.refine import GeometricRefiner, box_silhouette, mask_iou, proxy_mask_agreement, settle_with_masks


def evaluate(data: MaskReplay, program: SceneProgram, names: set[str]) -> dict[str, Any]:
    views = [v for v in data.views if v.name in names]
    cmap, vmap = {c.name: c for c in data.cams}, {v.name: v for v in views}
    ref = GeometricRefiner()
    scores = proxy_mask_agreement(program, views, data.cams, data.membership)
    fixed = {}
    pairs = 0
    for obj in program.objects:
        masks = ref._targets(data.membership.get(obj.id, []), vmap)
        if not masks:
            continue
        pairs += len(masks)
        total = 0.0
        for key, m in masks.items():
            image = box_silhouette(cmap[key], np.asarray(obj.bbox_size()), np.asarray(obj.pose.pos), obj.pose.yaw)
            if image is not None:
                total += mask_iou(m, image)
        fixed[obj.id] = total / len(masks)
    if not scores or scores.keys() != fixed.keys():
        raise ValueError("missing object scores")
    return {
        "objects": len(scores),
        "object_views": pairs,
        "median": float(np.median(list(scores.values()))),
        "mean": float(np.mean(list(scores.values()))),
        "at_least_half": sum(s >= 0.5 for s in scores.values()),
        "median_count_invalid_zero": float(np.median(list(fixed.values()))),
        "by_id": scores,
        "by_id_count_invalid_zero": fixed,
    }


def refit(data: MaskReplay, out: Path, *, held_out: bool) -> dict[str, Any]:
    cfg = data.config
    names = {c.name for c in (data.cams[4::5] if held_out else data.cams)}
    train = [v for v in data.views if not held_out or v.name not in names]
    result: dict[str, Any] = {
        "scene": data.initial.name,
        "matched_gaussians": data.n_gaussians,
        "fit_cameras": len(train),
        "score_cameras": len(names),
        "held_out_from_refinement": held_out,
        "initial": evaluate(data, data.initial, names),
    }
    for method in ("legacy", "bounded"):
        if method == "legacy" and not held_out:
            fit, exported = data.fitted, data.exported
        else:
            engine = GeometricRefiner(
                max_iter=cfg["refine_iters"],
                max_views=cfg["refine_max_views"],
                max_fev=cfg["refine_max_fev"],
                max_shift=cfg.get("refine_max_shift", 0.5),
                max_scale=cfg.get("refine_max_scale", 0.5),
                max_yaw=cfg.get("refine_max_yaw", np.pi / 4),
                fit_bottom=method == "bounded",
            )
            fit, _ = engine.refine(data.initial, train, data.cams, data.membership)
            snapped, _ = settle_mobility(fit.objects)
            exported = fit.copy_with(objects=snapped)
        for key, scene in (("fit", fit), ("export", exported)):
            result[f"{method}_{key}"] = evaluate(data, scene, names)
        result[f"{method}_sanity"] = sim_sanity(exported)
    settled, counts, checks = settle_with_masks(fit, train, data.cams, data.membership)
    guarded = fit.copy_with(objects=settled)
    guarded.save(out / "scene_program.json")
    result["guarded_export"] = evaluate(data, guarded, names)
    result["guarded_sanity"] = sim_sanity(guarded)
    result["support_counts"] = counts
    result["support_checks"] = checks
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("proxy", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    data = recover(args.capture, args.proxy)
    report = refit(data, args.out, held_out=args.held_out)
    report["inputs_sha256"] = {
        p.name: sha256_file(p)
        for p in (
            args.capture / "cameras.json",
            args.proxy / "splats.pt",
            args.proxy / "scene_program.json",
            args.proxy / "masks.npz",
            args.proxy / "masks.json",
            args.proxy / "metrics.json",
            args.proxy / "manifest.json",
        )
    }
    save_json_strict(args.out / "comparison.json", report)
