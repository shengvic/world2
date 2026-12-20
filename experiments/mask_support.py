"""Measure mask fit before and after snapping boxes to supports. Keep the registered M2 reading intact.

Replay lifting on the downloaded masks. Recover the bottom heights that the refiner preserves,
check the original scores and replay the support pass before attributing any change to it.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json, save_json, sha256_file
from world2.proxy.lift import LiftResult, lift_masks
from world2.proxy.objects import objects_from_lift, prune_objects, settle_mobility
from world2.proxy.planes import architecture_mask
from world2.proxy.program import SceneObject, SceneProgram
from world2.proxy.refine import GeometricRefiner, box_silhouette, mask_iou, proxy_mask_agreement
from world2.proxy.segment import ViewMasks, load_masks
from world2.recon.gaussians import GaussianSet


def match_ids(replay: np.ndarray, saved: np.ndarray, n: int) -> np.ndarray:
    """Group ordering may change. Never settle for an approximate association."""
    if replay.shape != saved.shape or n <= 0 or any(set(a[a >= 0].tolist()) != set(range(n)) for a in (replay, saved)):
        raise ValueError("incomplete object assignment")
    cross = np.zeros((n, n), dtype=int)
    valid = (saved >= 0) & (replay >= 0)
    np.add.at(cross, (replay[valid], saved[valid]), 1)
    _, perm = linear_sum_assignment(cross, maximize=True)
    if not np.array_equal(np.where(replay < 0, replay, perm[replay.clip(min=0)]), saved):
        raise ValueError("Gaussian assignment differs")
    return perm


def undo_support(final: SceneObject, initial: SceneObject) -> SceneObject:
    z = initial.pose.pos[2] + (final.bbox_size()[2] - initial.bbox_size()[2]) / 2
    pose = final.pose.model_copy(update={"pos": [*final.pose.pos[:2], z]})
    return final.model_copy(update={"pose": pose, "mobility": initial.mobility})


def choose_views(areas: np.ndarray, directions: np.ndarray, cap: int) -> tuple[list[int], list[int], list[int]] | None:
    """Hold out every fifth observation, then compare two equal-sized selections for fitting."""
    held = list(range(4, len(areas), 5))
    pool = [i for i in range(len(areas)) if i not in held]
    if not held or len(pool) <= cap:
        return None
    norm = np.linalg.norm(directions, axis=1)
    if not np.all(np.isfinite(norm)) or min(norm) <= 0:
        raise ValueError("expected nonzero viewing directions")
    unit = directions / norm[:, None]
    largest = sorted(pool, key=lambda i: -float(areas[i]))[:cap]
    diverse = largest[:1]
    while len(diverse) < cap:
        rest = [i for i in pool if i not in diverse]
        gap = np.linalg.norm(unit[rest, None] - unit[diverse], axis=-1).min(axis=1)
        diverse.append(rest[int(np.argmax(gap * np.sqrt(areas[rest])))])
    return largest, diverse, held


def compare_sampling(
    before: SceneProgram,
    initial: dict[int, SceneObject],
    views: list[ViewMasks],
    cams: list[Camera],
    membership: dict[int, list[tuple[str, int]]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """One paired CPU comparison. The test views participated in lifting, but never either Powell fit."""
    from world2.sim.world import World

    engine = GeometricRefiner(
        max_iter=cfg["refine_iters"],
        max_views=cfg["refine_max_views"],
        max_fev=cfg["refine_max_fev"],
        max_shift=cfg.get("refine_max_shift", 0.5),
        max_scale=cfg.get("refine_max_scale", 0.5),
        max_yaw=cfg.get("refine_max_yaw", np.pi / 4),
    )
    vmap = {v.name: v for v in views}
    cmap = {c.name: c for c in cams}
    train: dict[str, dict[int, list[tuple[str, int]]]] = {"area": {}, "direction": {}}
    held: dict[int, dict[str, np.ndarray]] = {}
    starts = []
    for obj in before.objects:
        oid = obj.id
        masks = engine._targets(membership[oid], vmap)
        names = [name for name in cmap if name in masks]
        area = np.array([masks[k].sum() for k in names], dtype=float)
        pos = initial[oid].pose.pos
        rays = np.array([cmap[k].position - pos for k in names])
        selected = choose_views(area, rays, cfg["refine_max_views"])
        if selected is None:
            starts.append(obj)
            continue
        starts.append(initial[oid].model_copy(update={"id": oid, "name": obj.name}))
        left, right, test = selected
        held[oid] = {names[i]: masks[names[i]] for i in test}
        for key, subset in zip(train, (left, right), strict=True):
            selected_names = {names[i] for i in subset}
            train[key][oid] = [pair for pair in membership[oid] if pair[0] in selected_names]
    if not held:
        raise ValueError("no objects have enough views")
    start = before.copy_with(objects=starts)

    def evaluate(program: SceneProgram) -> np.ndarray:
        # Fixed denominator. A projected box behind the camera earns zero on that view.
        scores = []
        for oid, masks in held.items():
            obj = program.object_by_id(oid)
            size = np.array(obj.bbox_size())
            scores.append(
                np.mean(
                    [
                        mask_iou(projected, mask)
                        if (projected := box_silhouette(cmap[name], size, np.array(obj.pose.pos), obj.pose.yaw))
                        is not None
                        else 0.0
                        for name, mask in masks.items()
                    ]
                )
            )
        return np.array(scores)

    scores: dict[str, np.ndarray] = {}
    result: dict[str, Any] = {
        "schema": "world2.fit-selection/1",
        "diagnostic_only": True,
        "fit_cap": cfg["refine_max_views"],
        "eligible_objects": len(held),
        "test_object_views": sum(map(len, held.values())),
        "initial_median": float(np.median(evaluate(start))),
    }
    for key, sample in train.items():
        boxes, reports = engine.refine(start, views, cams, sample)
        if len(reports) != len(held) or any(r.n_views != cfg["refine_max_views"] for r in reports):
            raise ValueError("unequal fit budget")
        fixed, support = settle_mobility(boxes.objects)
        exported = boxes.copy_with(objects=fixed)
        settle = World.from_program(exported).settle(2.0)
        scores[key] = evaluate(exported)
        result[key] = {
            "fitted_median": float(np.median(evaluate(boxes))),
            "exported_median": float(np.median(scores[key])),
            "exported_at_least_half": int((scores[key] >= 0.5).sum()),
            "n_dynamic": len(exported.dynamic_objects()),
            "support": support,
            "max_displacement_m": max(settle.moved.values(), default=None),
            "max_penetration_m": settle.max_penetration,
        }
    delta = scores["direction"] - scores["area"]
    result["paired_exported"] = {
        "median_change": float(np.median(delta)),
        "mean_change": float(np.mean(delta)),
        "direction_better": int((delta > 0).sum()),
        "area_better": int((delta < 0).sum()),
        "tied": int((delta == 0).sum()),
        "object_differences": {str(oid): float(x) for oid, x in zip(held, delta, strict=True)},
    }
    return result


def observations(
    capture: Path, proxy: Path, program: SceneProgram, gs: GaussianSet, cfg: dict[str, Any]
) -> tuple[list[Camera], list[ViewMasks], LiftResult]:
    """Replay the original frame selection and mask lifting in this program's coordinates."""
    spacing = gs.meta.get("spacing", cfg.get("spacing", 0.05))
    cameras = load_cameras(capture / "cameras.json")
    transform = np.asarray(program.world_T_recon)
    selected = np.unique(np.linspace(0, len(cameras) - 1, cfg["max_views"]).round().astype(int))
    cams = [cameras[i] for i in selected]
    if cfg.get("max_image_side"):
        cams = [c.resized(min(1.0, cfg["max_image_side"] / max(c.w, c.h))) for c in cams]
    cams = [c.transformed(transform) for c in cams]
    views = load_masks(proxy / "masks.npz")
    if [v.name for v in views] != [c.name for c in cams]:
        raise ValueError("wrong mask cameras")
    result = lift_masks(
        gs,
        views,
        cams,
        None,
        depth_tol=cfg["depth_tol"],
        exclude=architecture_mask(gs.means.numpy(), program.room, spacing),
        min_views=cfg["min_views"],
    )
    return cams, views, result


@dataclass
class MaskReplay:
    initial: SceneProgram
    fitted: SceneProgram
    exported: SceneProgram
    views: list[ViewMasks]
    cams: list[Camera]
    membership: dict[int, list[tuple[str, int]]]
    config: dict[str, Any]
    n_gaussians: int


def recover(
    capture: Path,
    proxy: Path,
    *,
    export_rule: Callable[[list[SceneObject]], tuple[list[SceneObject], dict[str, int]]] = settle_mobility,
) -> MaskReplay:
    """Recover a bottom-preserving fit. Validate with the overlap rule from the original exporter."""
    cfg = load_json(proxy / "manifest.json")["config"]
    if cfg.get("mask_guided_support"):
        raise ValueError("the bottom of a vertically refined box cannot be reconstructed from the initial lift")
    metrics = load_json(proxy / "metrics.json")
    program = SceneProgram.load(proxy / "scene_program.json")
    room = program.room
    gs = GaussianSet.load_pt(proxy / "splats.pt")
    spacing = gs.meta.get("spacing", cfg.get("spacing", 0.05))
    cams, views, result = observations(capture, proxy, program, gs, cfg)
    objects, remap = objects_from_lift(
        gs,
        result.object_ids,
        result.groups,
        room.bounds(),
        room.ceiling_height or 2.8,
        spacing=spacing,
        min_points=cfg["min_points"],
    )
    if len(result.groups) != metrics["n_groups"] or len(objects) != metrics["n_boxes_raw"]:
        raise ValueError("different lifted groups")
    objects, remap, _ = prune_objects(objects, remap, room)
    saved = gs.object_ids.cpu().numpy()
    perm = match_ids(remap, saved, len(objects))
    lifted = {int(perm[o.id]): o for o in objects}
    before = program.copy_with(objects=[undo_support(o, lifted[o.id]) for o in program.objects])
    check, counts = export_rule(before.objects)
    if counts != metrics["mobility"]:
        raise ValueError("different mobility")
    for obj in check:
        final = program.object_by_id(obj.id)
        if obj.mobility != final.mobility or not np.allclose(obj.pose.pos, final.pose.pos, atol=1e-5, rtol=0):
            raise ValueError("support replay differs")
    membership: dict[int, list[tuple[str, int]]] = {}
    for index, group in enumerate(result.groups):
        ids = saved[result.object_ids == index]
        if (ids >= 0).any():
            membership.setdefault(int(np.argmax(np.bincount(ids[ids >= 0]))), []).extend(group.members)
    pre = proxy_mask_agreement(before, views, cams, membership)
    post = proxy_mask_agreement(program, views, cams, membership)
    expected = {int(k): v for k, v in metrics["per_object_iou"].items()}
    if (
        pre.keys() != expected.keys()
        or post.keys() != expected.keys()
        or any(abs(v - expected[k]) > 0.000501 for k, v in pre.items())
    ):
        raise ValueError("cannot reproduce recorded object scores at published precision")
    if not np.isclose(np.median(list(pre.values())), metrics["mask_agreement_median"], atol=1e-6, rtol=0):
        raise ValueError("recorded median differs")
    initial = program.copy_with(
        objects=[lifted[o.id].model_copy(update={"id": o.id, "name": o.name}) for o in program.objects]
    )
    return MaskReplay(initial, before, program, views, cams, membership, cfg, len(gs))


def analyse(root: Path, *, sampling: bool = False) -> dict[str, Any]:
    capture = root / "phone/artifacts/capture/living_room"
    proxy = root / "remote/build/artifacts/proxy/living_room"
    replay = recover(capture, proxy)
    before, program = replay.fitted, replay.exported
    cams, views, membership, cfg = replay.cams, replay.views, replay.membership, replay.config
    if sampling:
        lifted = {obj.id: obj for obj in replay.initial.objects}
        return compare_sampling(before, lifted, views, cams, membership, cfg)
    pre = proxy_mask_agreement(before, views, cams, membership)
    post = proxy_mask_agreement(program, views, cams, membership)
    cam_map, view_map = {c.name: c for c in cams}, {v.name: v for v in views}
    scorer = GeometricRefiner()
    changed, fitted, remaining = [], [], []
    for obj in program.objects:
        oid = obj.id
        shift = obj.pose.pos[2] - before.object_by_id(oid).pose.pos[2]
        if abs(shift) > 1e-5:
            changed.append({"id": oid, "shift_cm": shift * 100, "before": pre[oid], "after": post[oid]})
        masks = scorer._targets(membership[oid], view_map)
        fit = scorer._targets(membership[oid], view_map, cfg["refine_max_views"])
        rest = {k: v for k, v in masks.items() if k not in fit}
        if rest:
            params = np.array([*obj.pose.pos[:2], obj.pose.yaw, *obj.bbox_size()])
            fitted.append(scorer._score(params, obj, fit, cam_map))
            remaining.append(scorer._score(params, obj, rest, cam_map))
    return {
        "schema": "world2.mask-support/1",
        "input_sha256": {
            p.name: sha256_file(p)
            for p in (
                capture / "cameras.json",
                proxy / "scene_program.json",
                proxy / "splats.pt",
                proxy / "masks.json",
                proxy / "masks.npz",
                proxy / "metrics.json",
            )
        },
        "matched_gaussians": replay.n_gaussians,
        "objects": len(pre),
        "before_median": float(np.median(list(pre.values()))),
        "exported_median": float(np.median(list(post.values()))),
        "before_at_least_half": sum(v >= 0.5 for v in pre.values()),
        "exported_at_least_half": sum(v >= 0.5 for v in post.values()),
        "changes": changed,
        "exported_view_groups": {
            "cap": cfg["refine_max_views"],
            "objects_over_cap": len(fitted),
            "fit_views_median": float(np.median(fitted)) if fitted else None,
            "remaining_views_median": float(np.median(remaining)) if remaining else None,
            "lower_on_remaining": sum(x > y for x, y in zip(fitted, remaining, strict=True)),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--sampling", action="store_true", help="compare equal-budget camera selection for box fitting")
    args = cli.parse_args()
    if not args.root.resolve().is_relative_to(Path("out").resolve()):
        cli.error("use a private evidence folder under out/")
    output = "fit-selection.json" if args.sampling else "mask-support-audit.json"
    save_json(args.root / output, analyse(args.root, sampling=args.sampling))
