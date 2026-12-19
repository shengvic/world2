"""Diagnose the two SimRoom residuals without modifying the fitted scene or the scoring rules.

Inputs are the two CPU workspaces with review.json used by experiments.simroom_surfaces.
Report only controls. No output of this experiment is an acceptance source.
"""

from __future__ import annotations

import argparse
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.overrides import TorchFunctionMode

from experiments.simroom_surfaces import _draw, _restore_geometry, _summary_with_errors, _verified, check_pair
from world2.capture.synthetic import id_colors
from world2.capture.synthetic_clip import _slab
from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json, load_npz, load_torch, save_json_strict, sha256_file, sha256_json
from world2.eval.proxy_metrics import match_objects
from world2.eval.silhouette_alignment import object_counts
from world2.proxy.lift import lift_masks
from world2.proxy.planes import architecture_mask
from world2.proxy.program import SceneObject, SceneProgram
from world2.proxy.refine import GeometricRefiner, box_silhouette, mask_iou
from world2.proxy.segment import load_masks
from world2.recon.dataset import ColmapDataset, PosedImage
from world2.recon.gaussians import GaussianSet
from world2.recon.losses import photometric_loss
from world2.recon.train import ReconConfig, _make_optimizers, train_cpu
from world2.render.backend import CpuSplatRenderer, seg_from_channels
from world2.render.compositor import SceneAssets, poses_from_rollout
from world2.render.mesh2splat import program_to_gaussians
from world2.sim.rollout import Rollout


def ray_depth(obj: SceneObject, cam: Camera) -> np.ndarray:
    """Box entry distance in metres, before occlusion, for each pixel centre."""
    rotation = obj.pose.matrix()[:3, :3]
    origin = rotation.T @ (cam.position - obj.pose.pos)
    directions = rotation.T @ cam.ray_dirs().reshape(-1, 3).T
    near, far = _slab(origin, directions, np.asarray(obj.bbox_size()) / 2)
    return np.where((near > 1e-6) & (near <= far), near, np.inf).reshape(cam.h, cam.w)


def visible_box_ids(depths: dict[int, np.ndarray]) -> np.ndarray:
    """Return the first box on each ray, with -1 for room and program order for ties."""
    rays = np.stack(list(depths.values()))
    ids = np.array(list(depths))
    return np.where(np.isfinite(rays.min(axis=0)), ids[rays.argmin(axis=0)], -1)


def hull_errors(
    target: np.ndarray, old: np.ndarray, new: np.ndarray, hit: np.ndarray, visible: np.ndarray
) -> dict[str, int]:
    """One unit is one object, camera and pixel. A target pixel can lie outside its physical box."""
    lost = target & old & ~new
    extra = new & ~target
    return {
        "target": int(target.sum()),
        "old_fp": int((old & ~target).sum()),
        "old_fn": int((target & ~old).sum()),
        "new_fp": int(extra.sum()),
        "new_fn": int((target & ~new).sum()),
        "lost": int(lost.sum()),
        "lost_outside": int((lost & ~hit).sum()),
        "gained": int((target & new & ~old).sum()),
        "new_fp_hidden": int((extra & hit & ~visible).sum()),
        "new_fp_outside": int((extra & ~hit).sum()),
        "new_fp_visible": int((extra & visible).sum()),
        "new_fn_outside": int((target & ~new & ~hit).sum()),
    }


def pixel_trace(
    gs: GaussianSet, cam: Camera, ids: list[int], oid: int, x: int, y: int, *, weights: bool = True, eps2d: float = 0.3
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Differentiate one premultiplied channel w.r.t. row colours to get actual compositing weights."""
    colours = id_colors(gs, ids).requires_grad_(weights)
    rgb, _, alpha = CpuSplatRenderer(eps2d=eps2d).render_torch(gs, cam, colors=colours)
    scores = rgb[y, x].detach().numpy()
    labels = seg_from_channels(rgb.detach().numpy(), [-1, *ids], alpha.detach().numpy())
    obj = float(scores[1 + ids.index(oid)])
    bg = float(scores[0])
    contributions = None
    if weights:
        contributions = (
            torch.autograd.grad(rgb[y, x, 0], colours)[0][:, 0].numpy() if rgb.requires_grad else np.zeros(len(gs))
        )
        if not np.allclose(contributions @ colours.detach().numpy(), scores, atol=1e-6):
            raise ValueError("row weights do not reproduce the ID render")
    return {
        "object_weight": obj,
        "room_weight": bg,
        "margin": obj - bg,
        "alpha": float(alpha[y, x]),
        "winner": int(labels[y, x]),
        "object_pixels": int((labels == oid).sum()),
    }, contributions


def scale_effects(
    before: GaussianSet, scales_log: torch.Tensor, cam: Camera, ids: list[int], oid: int, x: int, y: int
) -> dict[str, float | int]:
    """Apply step changes to one owner or one contributing row, preserving all other parameter groups."""
    after = replace(before, scales_log=scales_log)
    start, w0 = pixel_trace(before, cam, ids, oid, x, y)
    end, w1 = pixel_trace(after, cam, ids, oid, x, y)
    if w0 is None or w1 is None:
        raise ValueError("missing scale probe weights")
    rows = np.flatnonzero((w0 > 0) | (w1 > 0))
    labels = before.object_ids.numpy()
    if set(labels[rows]) != {-1, oid}:
        raise ValueError("expected two owners at the scale transition")

    def substitute(indices: np.ndarray) -> float:
        scales = before.scales_log.clone()
        scales[indices] = scales_log[indices]
        part = replace(before, scales_log=scales)
        return float(pixel_trace(part, cam, ids, oid, x, y, weights=False)[0]["margin"])

    return {
        "before": start["margin"],
        "after": end["margin"],
        "room_only": substitute(labels == -1),
        "object_only": substitute(labels == oid),
        "contributors": len(rows),
        "max_individual": max(substitute(np.array([i])) for i in rows),
    }


class _LockProjectionLimits(TorchFunctionMode):
    """Substitute only the two field-of-view limits in CpuSplatRenderer's covariance projection."""

    def __init__(self, wide: Camera, base: Camera) -> None:
        self.limits = [
            (1.3 * (wide.w / (2 * wide.fx)), 1.3 * (base.w / (2 * base.fx))),
            (1.3 * (wide.h / (2 * wide.fy)), 1.3 * (base.h / (2 * base.fy))),
        ]

    def __torch_function__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
    ) -> Any:
        if func is torch.Tensor.clamp and self.limits and len(args) == 3:
            limit, original = self.limits[0]
            if args[1:] == (-limit, limit):
                self.limits.pop(0)
                return func(args[0], -original, original)
        return func(*args, **(kwargs or {}))


def viewport_probe(
    gs: GaussianSet,
    cam: Camera,
    ids: list[int],
    oid: int,
    x: int,
    y: int,
    *,
    pad: int = 0,
    scale: int = 1,
    lock_limits: bool = False,
) -> dict[str, float | int]:
    """Revisit the original pixel area, cropping away any added border before counting."""
    wide = replace(cam, w=cam.w + 2 * pad, h=cam.h + 2 * pad, cx=cam.cx + pad, cy=cam.cy + pad)
    if not np.allclose(wide.ray_dirs()[pad : pad + cam.h, pad : pad + cam.w], cam.ray_dirs(), atol=1e-12, rtol=0):
        raise ValueError("padding changed camera rays")
    camera = wide.resized(scale)
    guard = _LockProjectionLimits(camera, cam) if lock_limits else None
    with guard if guard is not None else nullcontext():
        view = CpuSplatRenderer().render(gs, camera, colors=id_colors(gs, ids))
    if guard is not None and guard.limits:
        raise ValueError("expected both projection clamps in the CPU renderer")
    labels = seg_from_channels(view.rgb, [-1, *ids], view.alpha)
    left, top = (x + pad) * scale, (y + pad) * scale
    area = np.s_[top : top + scale, left : left + scale]
    crop = np.s_[pad * scale : (pad + cam.h) * scale, pad * scale : (pad + cam.w) * scale]
    margins = view.rgb[area][..., 1 + ids.index(oid)] - view.rgb[area][..., 0]
    return {
        "pixel_samples": int(margins.size),
        "object_samples": int((labels[area] == oid).sum()),
        "mean_margin": float(margins.mean()),
        "frame_pixels": int((labels[crop] == oid).sum()),
    }


def _membership(
    root: Path, cameras: list[Camera], old: SceneProgram, before: GaussianSet, after: SceneProgram
) -> dict[int, dict[str, np.ndarray]]:
    """Reconstruct the pre-fit grouping. Object IDs change owners after this stage."""
    proxy = root / "artifacts/proxy/simroom"
    masks = load_masks(proxy / "masks.npz")
    excluded = architecture_mask(before.means.numpy(), old.room, before.meta["spacing"])
    lift = lift_masks(before, masks, cameras, depth_tol=0.2, min_views=2, exclude=excluded)
    membership = defaultdict(list)
    for i, group in enumerate(lift.groups):
        labels = before.object_ids.numpy()[lift.object_ids == i]
        labels = labels[labels >= 0]
        if labels.size:
            membership[int(np.argmax(np.bincount(labels)))].extend(group.members)
    views = {m.name: m for m in masks}
    for program in [old, after]:
        if set(membership) != {o.id for o in program.objects}:
            raise ValueError("unmatched lifted group")
    return {oid: GeometricRefiner()._targets(group, views) for oid, group in membership.items()}


def _hull(cam: Camera, pose: SceneObject, shape: SceneObject) -> np.ndarray | None:
    # Preserve floor contact for the two independent substitutions.
    size = np.array(shape.bbox_size())
    pos = np.array(pose.pose.pos)
    pos[2] += (size[2] - pose.bbox_size()[2]) / 2
    return box_silhouette(cam, size, pos, pose.pose.yaw)


def _capture(
    before: Path,
    after: Path,
    old: SceneProgram,
    new: SceneProgram,
    ref: SceneProgram,
    x: GaussianSet,
    y: GaussianSet,
    initial: GaussianSet,
    mapping: dict[int, int],
) -> dict[str, Any]:
    cap = after / "artifacts/capture/simroom"
    cameras = load_cameras(cap / "cameras.json")
    saved = load_npz(cap / "gt/masks.npz")
    targets = _membership(before, cameras, old, x, new)
    spacing = initial.meta["spacing"]
    ids = [o.id for o in old.objects]
    # These changes apply only to the synthetic control targets. Keep sample positions and room fixed.
    narrow = initial.clone()
    narrow.scales_log[narrow.object_ids >= 0, :2] += np.log(0.7)
    samples = {
        "reference": initial,
        "proxy_old": program_to_gaussians(old, spacing),
        "proxy_new": program_to_gaussians(new, spacing),
        "labels_old": x,
        "labels_new": y,
        "narrow": narrow,
        "zero_eps": initial,
    }
    colours = {name: id_colors(gs, ids) for name, gs in samples.items()}
    scores: dict[int, list[dict[str, float]]] = defaultdict(list)
    skipped = []
    errors: Counter[str] = Counter()
    outside: Counter[str] = Counter()
    records = []
    for cam in cameras:
        # The room encloses both the cameras and all objects. Compare box hits before and after occlusion.
        depths = {i: ray_depth(ref.object_by_id(i), cam) for i in ids}
        nearest = visible_box_ids(depths)
        front = {
            key: visible_box_ids({o.id: ray_depth(o, cam) for o in program.objects})
            for key, program in (("old", old), ("new", new))
        }
        maps = {}
        for name, gs in samples.items():
            view = CpuSplatRenderer(eps2d=0 if name == "zero_eps" else 0.3).render(gs, cam, colors=colours[name])
            maps[name] = seg_from_channels(view.rgb, [-1, *ids], view.alpha)
        for i in ids:
            observed = saved[cam.name] == mapping[i]
            if not np.array_equal(maps["reference"] == i, observed):
                raise ValueError(f"capture replay changed for {i} in {cam.name}")
            if cam.name not in targets[i]:
                continue
            if not np.array_equal(targets[i][cam.name], observed):
                raise ValueError(f"lifted mask differs from the true segment in {cam.name}")
            a, b, t = old.object_by_id(i), new.object_by_id(i), ref.object_by_id(i)
            hulls = [_hull(cam, pose, shape) for pose, shape in [(a, a), (b, b), (t, t), (a, b), (b, a)]]
            valid = [h for h in hulls if h is not None]
            if not valid:
                skipped.append([b.cls, cam.name])
                continue
            if len(valid) != len(hulls):
                raise ValueError("a box substitution changed the set of valid projections")
            u, v, truth, resized, moved = valid
            hit = np.isfinite(depths[i])
            visible = nearest == i
            counts = hull_errors(observed, u, v, hit, visible)
            errors.update(counts)
            k = {
                "old": mask_iou(u, observed),
                "new": mask_iou(v, observed),
                "reference": mask_iou(truth, observed),
                "size_only": mask_iou(resized, observed),
                "pose_only": mask_iou(moved, observed),
                "hull_old_vs_reference": mask_iou(u, truth),
                "hull_new_vs_reference": mask_iou(v, truth),
                "old_vs_visible": mask_iou(u, visible),
                "new_vs_visible": mask_iou(v, visible),
            }
            for key, labels in front.items():
                k["visible_" + key + "_vs_mask"] = mask_iou(labels == i, observed)
                k["visible_" + key + "_vs_visible"] = mask_iou(labels == i, visible)
            for name in ("proxy_old", "proxy_new", "labels_old", "labels_new"):
                k[name] = mask_iou(maps[name] == i, observed)
            for name in ("reference", "narrow", "zero_eps"):
                control = maps[name] == i
                outside[name] += int((control & ~hit).sum())
                k["old_vs_" + name] = mask_iou(u, control)
                k["new_vs_" + name] = mask_iou(v, control)
            scores[i].append(k)
            records.append(
                dict(
                    obj=b.cls,
                    view=cam.name,
                    old=k["old"],
                    new=k["new"],
                    lost=counts["lost"],
                    lost_outside=counts["lost_outside"],
                )
            )
    if set(scores) != set(ids):
        raise ValueError("missing score for an object")
    objects = {
        new.object_by_id(i).cls: {
            "n_views": len(rows),
            **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
        }
        for i, rows in scores.items()
    }
    medians = {k: float(np.median([r[k] for r in objects.values()])) for k in scores[ids[0]][0]}
    for root, key in [(before, "old"), (after, "new")]:
        metrics = load_json(root / "artifacts/proxy/simroom/metrics.json")
        per_obj = {str(i): round(objects[new.object_by_id(i).cls][key], 3) for i in ids}
        for suffix in ("", "_exported"):
            if (
                per_obj != metrics["per_object_iou" + suffix]
                or abs(metrics["mask_agreement_median" + suffix] - medians[key]) > 1e-12
            ):
                raise ValueError("capture scores differ from the fitted or exported proxy")
    return {
        "cameras": len(cameras),
        "member_pairs": sum(map(len, targets.values())),
        "skipped": skipped,
        "objects": objects,
        "medians": medians,
        "errors": dict(errors),
        "target_outside": dict(outside),
        "scored_pairs": records,
    }


def _replay(
    before: Path, assets: SceneAssets
) -> tuple[dict[str, Any], list[tuple[str, Rollout, int, int, np.ndarray]]]:
    """Search every union at the earlier camera and robot poses. Do not assume which frame to inspect."""
    renderer = CpuSplatRenderer()
    rows, extra = [], []
    ids = [o.id for o in assets.program.objects]
    for folder in sorted((before / "artifacts/rollouts/simroom/rollouts").glob("r*")):
        ro = Rollout.load(folder)
        for k, cam in enumerate(ro.cameras):
            poses, robot = poses_from_rollout(ro, k)
            rendered = _draw(renderer, cam, poses, robot, assets, False)
            proxy = _draw(renderer, cam, poses, robot, assets, True)
            for row in object_counts(rendered, proxy, ids):
                rows.append(row)
                if row["proxy"] == 0:
                    extra.append((folder.name, ro, k, row["id"], np.argwhere(rendered == row["id"])))
    return _summary_with_errors(rows), extra


def _single_extra(before: Path, assets: SceneAssets) -> tuple[dict[str, Any], Rollout]:
    summary, extra = _replay(before, assets)
    if len(extra) != 1 or len(extra[0][-1]) != 1:
        raise ValueError("expected the isolated one-pixel appearance in the paired replay")
    run, ro, k, oid, coordinates = extra[0]
    y, x = coordinates[0]
    return dict(rollout=run, frame=k, x=int(x), y=int(y), id=oid, original_poses=summary), ro


def _ray_check(cam: Camera, x: int, y: int, cabinet: SceneObject) -> dict[str, Any]:
    direction = cam.ray_dirs()[y, x]
    distance = -cam.position[2] / direction[2]
    if distance <= 0:
        raise ValueError("the corner ray does not point to the floor")

    def separation(t: float) -> float:
        offset = (cam.position + direction * t - cabinet.pose.pos) @ cabinet.pose.matrix()[:3, :3]
        return float(np.linalg.norm(np.maximum(np.abs(offset) - np.array(cabinet.bbox_size()) / 2, 0)))

    closest = minimize_scalar(separation, bounds=(0, distance), method="bounded")
    return {
        "floor_hit_m": (cam.position + distance * direction).tolist(),
        "min_distance_m": float(closest.fun),
        "all_rays_hitting_box": int(np.isfinite(ray_depth(cabinet, cam)).sum()),
    }


def _corner(
    root: Path,
    old: SceneProgram,
    fixed: SceneProgram,
    ref: SceneProgram,
    x: GaussianSet,
    y: GaussianSet,
    initial: GaussianSet,
) -> tuple[dict[str, Any], Rollout]:
    spacing = y.meta["spacing"]
    scene = SceneAssets.from_program(fixed, y, spacing=spacing)
    record, ro = _single_extra(root, scene)
    k, oid, u, v = (record[name] for name in ("frame", "id", "x", "y"))
    cam = ro.cameras[k]
    poses, robot = poses_from_rollout(ro, k)
    ids = scene.channel_ids
    if fixed.object_by_id(oid).mobility != "static":
        raise ValueError("need a static object to trace rows back through the background")
    actual = scene._assemble(False, poses, robot)
    start = SceneAssets.from_program(fixed, initial, spacing=spacing, proxy=False)._assemble(False, poses, robot)
    legacy = SceneAssets.from_program(old, x, spacing=spacing)
    proxy = scene._assemble(True, poses, robot)
    reference = SceneAssets.from_program(ref, spacing=spacing, textured=False)._assemble(True, poses, robot)

    def measure(gs: GaussianSet) -> dict[str, Any]:
        return pixel_trace(gs, cam, ids, oid, u, v, weights=False)[0]

    record["trained"], end_weights = pixel_trace(actual, cam, ids, oid, u, v)
    record["initial"], start_weights = pixel_trace(start, cam, ids, oid, u, v)
    record.update(
        object=fixed.object_by_id(oid).cls,
        camera=cam.name,
        proxy=measure(proxy),
        reference=measure(reference),
        old_labels=measure(legacy._assemble(False, poses, robot)),
        old_proxy=measure(legacy._assemble(True, poses, robot)),
        physical=_ray_check(cam, u, v, ref.object_by_id(oid)),
        viewport={
            label: {
                "pad_2": viewport_probe(gs, cam, ids, oid, u, v, pad=2),
                "pad_2_fixed_limits": viewport_probe(gs, cam, ids, oid, u, v, pad=2, lock_limits=True),
                "scale_4": viewport_probe(gs, cam, ids, oid, u, v, scale=4),
            }
            for label, gs in (("trained", actual), ("proxy", proxy), ("initial", start))
        },
        zero_eps=pixel_trace(actual, cam, ids, oid, u, v, weights=False, eps2d=0)[0],
    )
    if end_weights is None or start_weights is None or not torch.equal(actual.object_ids, start.object_ids):
        raise ValueError("no sample correspondence at the pixel")
    labels = actual.object_ids.numpy()
    if not set(labels[end_weights > 0]).issubset({oid, -1}):
        raise ValueError("expected just room and one object")
    # The compositor appends moving parts after the static scene. Recover the raw row index.
    static = np.flatnonzero(~np.isin(y.object_ids.numpy(), [obj.id for obj in fixed.dynamic_objects()]))
    if not torch.equal(y.means[static], actual.means[: len(static)]):
        raise ValueError("unexpected static ordering")
    rows = np.flatnonzero((labels == oid) & ((end_weights > 0) | (start_weights > 0)))
    j = int(rows[np.argmax((end_weights - start_weights)[rows])])
    raw = int(static[j])
    uv, _ = cam.project(actual.means.numpy())
    excluded = architecture_mask(y.means.numpy(), fixed.room, spacing)
    record["contributors"] = {
        "room": int(np.count_nonzero((labels == -1) & (end_weights > 0))),
        "object": int(np.count_nonzero((labels == oid) & (end_weights > 0))),
        "from_outside_image": int(np.count_nonzero((labels == oid) & (end_weights > 0) & ~cam.in_image(uv))),
        "largest_gain_row": raw,
        "rows": [
            dict(
                index=int(static[i]),
                old_id=int(x.object_ids[static[i]]),
                excluded=bool(excluded[static[i]]),
                pixel_centre=uv[i].tolist(),
                before=float(start_weights[i]),
                after=float(end_weights[i]),
            )
            for i in rows
        ],
    }
    record["position_m"] = {"initial": start.means[j].tolist(), "trained": actual.means[j].tolist()}
    resets = {}
    for field in ("means", "scales_log", "quats", "opacities_logit"):
        restored = actual.clone()
        getattr(restored, field)[rows] = getattr(start, field)[rows]
        resets["contributing_rows_" + field] = measure(restored)
    for axis, name in enumerate("xyz"):
        restored = actual.clone()
        restored.means[j, axis] = start.means[j, axis]
        resets["single_row_" + name] = measure(restored)
    restored = actual.clone()
    restored.means[j] = start.means[j]
    resets["single_row_xyz"] = measure(restored)
    record["resets"] = resets
    return record, ro


def first_step(cfg: ReconConfig, target: PosedImage, initial: GaussianSet, scene_scale: float) -> dict[str, float]:
    """Check for an update even on an exactly matched image, using the CPU trainer's loss and Adam settings."""
    params = initial.param_dict()
    means = params["means"]
    optimizer = _make_optimizers(params, cfg, scene_scale)["means"]
    render = CpuSplatRenderer().render_torch(
        GaussianSet.from_params(params, initial.object_ids), target.camera, background=torch.tensor(cfg.background)
    )[0]
    loss = photometric_loss(render, target.image, cfg.ssim_weight)
    loss.backward()
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "max_image_error": float((render.detach() - target.image).abs().max()),
        "max_gradient": float(means.grad.abs().max()),
        "max_coordinate_step_mm": float(((means.detach() - initial.means) * 1000).abs().max()),
    }


def _controls(
    before: Path,
    cfg: ReconConfig,
    ds: ColmapDataset,
    initial: GaussianSet,
    result: GaussianSet,
    fixed: SceneProgram,
    margin: Callable[[GaussianSet], float],
) -> dict[str, Any]:
    # write_simroom composites on light grey then quantizes to PNG. Reproduce those exact
    # bytes before varying image precision and training background independently.
    if cfg.background != [0.0, 0.0, 0.0]:
        raise ValueError("expected the original CPU training background")
    grey = cfg.model_copy(update={"background": [0.9] * 3})
    continuous = copy(ds)
    continuous._cache = {}
    renderer = CpuSplatRenderer()
    for i, cam in enumerate(ds.cameras):
        rgb = renderer.render_torch(initial, cam, background=torch.tensor(grey.background))[0]
        if not torch.equal((rgb * 255 + 0.5).clamp(0, 255).byte().float() / 255, ds[i].image):
            raise ValueError(f"capture colours differ in {cam.name}")
        continuous._cache[i] = rgb
    index = int(np.random.default_rng(cfg.seed).integers(len(ds)))
    scale = ds.scene_scale()
    records: dict[str, Any] = {
        "first_view": ds.cameras[index].name,
        "matched_l1": first_step(grey.model_copy(update={"ssim_weight": 0.0}), continuous[index], initial, scale),
    }
    for fmt, data in [("png", ds), ("float", continuous)]:
        for bg, config in [("black", cfg), ("matched", grey)]:
            key = f"{fmt}_{bg}"
            if key == "png_black":
                trained = result
            else:
                with tempfile.TemporaryDirectory(prefix="simroom-input-") as run:
                    trained = train_cpu(config, data, initial, Path(run))
            scene = SceneAssets.from_program(
                fixed, replace(trained, object_ids=result.object_ids), spacing=initial.meta["spacing"]
            )
            records[key] = {
                "first": first_step(config, data[index], initial, scale),
                "margin": margin(trained),
                "replay": _replay(before, scene)[0],
            }
    return records


def _training(
    before: Path,
    root: Path,
    corner: dict[str, Any],
    ro: Rollout,
    fixed: SceneProgram,
    initial: GaussianSet,
    result: GaussianSet,
) -> dict[str, Any]:
    """Advance the CPU trainer one checkpoint at a time. Only the pixel probe sees the corrected IDs."""
    cap = root / "artifacts/capture/simroom"
    recon = root / "artifacts/recon/simroom"
    cfg = ReconConfig.model_validate(load_json(recon / "manifest.json")["config"])
    ds = ColmapDataset(
        cap / "cameras.json", cap / "frames/images", "train", downscale=cfg.downscale, max_image_side=cfg.max_image_side
    )
    rng = np.random.default_rng(cfg.seed)
    k, oid, x, y = (corner[name] for name in ("frame", "id", "x", "y"))
    poses, robot = poses_from_rollout(ro, k)

    def assemble(gs: GaussianSet) -> tuple[GaussianSet, list[int]]:
        scene = SceneAssets.from_program(
            fixed, replace(gs, object_ids=result.object_ids), spacing=initial.meta["spacing"], proxy=False
        )
        return scene._assemble(False, poses, robot), scene.channel_ids

    def margin(gs: GaussianSet) -> float:
        frame, ids = assemble(gs)
        scores = pixel_trace(frame, ro.cameras[k], ids, oid, x, y, weights=False)[0]
        if scores["alpha"] < 0.2 or abs(scores["object_weight"] + scores["room_weight"] - scores["alpha"]) > 1e-6:
            raise ValueError("expected a two-channel contest above the alpha cutoff")
        return scores["margin"]

    previous = initial
    margins = [margin(initial)]
    crossings = []
    with tempfile.TemporaryDirectory(prefix="simroom-corner-") as scratch:
        for step in range(1, cfg.max_steps + 1):
            current = train_cpu(cfg, ds, initial, Path(scratch), steps=step)
            view = ds.cameras[int(rng.integers(len(ds)))].name
            margins.append(margin(current))
            if (margins[-2] > 0) != (margins[-1] > 0):
                # Each group has an independent Adam optimizer. The checkpoint stores them
                # in the iteration order of train_cpu, which differs from the learning rate table.
                checkpoint = load_torch(Path(scratch) / "ckpt_latest.pt")
                order = list(checkpoint["training"]["optimizers"])
                if checkpoint["step"] != step or set(order) != set(current.tensors()) - {"object_ids"}:
                    raise ValueError("incomplete optimizer trace")
                partial = previous
                accumulated, alone, scales = {}, {}, {}
                for field in order:
                    update = {field: getattr(current, field)}
                    updated = replace(partial, **update)
                    if field == "scales_log":
                        start, ids = assemble(partial)
                        scales = scale_effects(start, assemble(updated)[0].scales_log, ro.cameras[k], ids, oid, x, y)
                    partial = updated
                    accumulated[field] = margin(partial)
                    alone[field] = margin(replace(previous, **update))
                crossings.append(
                    dict(step=step, view=view, order=order, cumulative=accumulated, one_at_a_time=alone, scales=scales)
                )
            previous = current
    raw = GaussianSet.load_pt(recon / "splats.pt")
    if not all(torch.equal(v, previous.tensors()[k]) for k, v in raw.tensors().items()):
        raise ValueError("replay of training differs from the saved tensors")
    if margins[-1] != corner["trained"]["margin"] or margins[0] != corner["initial"]["margin"]:
        raise ValueError("pixel margins disagree at an endpoint")
    return {
        "first_positive": next(i for i, m in enumerate(margins) if m > 0),
        "crossings": crossings,
        "controls": _controls(before, cfg, ds, initial, result, fixed, margin),
        "margins": margins,
        "threads": torch.get_num_threads(),
        "config": sha256_json(cfg.model_dump()),
        "images": sha256_json({c.name: sha256_file(ds.image_path(c)) for c in ds.cameras}),
    }


def diagnose(before: Path, after: Path) -> dict[str, Any]:
    renderer = CpuSplatRenderer()
    a, x, prior = _verified(before, renderer)
    b, y, latest = _verified(after, renderer)
    old, new = a.program, b.program
    check_pair(old, x, new, y)
    inputs = {
        "before_runs": sha256_json(prior["runs"]),
        "before_program": prior["sha256"]["scene_program.json"],
        "after_review": sha256_file(after / "review.json"),
        "after_runs": sha256_json(latest["runs"]),
    }
    for name in (
        "capture/simroom/gt/masks.npz",
        "capture/simroom/gt/scene_program.json",
        "capture/simroom/cameras.json",
        "proxy/simroom/masks.npz",
    ):
        digest = sha256_file(after / "artifacts" / name)
        if sha256_file(before / "artifacts" / name) != digest:
            raise ValueError(f"unpaired input {name}")
        inputs[name] = digest
    cap = after / "artifacts/capture/simroom/gt"
    original = SceneProgram.load(cap / "scene_program.json")
    init = GaussianSet.load_pt(cap / "splats.pt")
    raw = GaussianSet.load_pt(after / "artifacts/recon/simroom/splats.pt")
    check_pair(new, y, new, raw)
    if raw.meta.get("init") != "gt" or not torch.equal(raw.object_ids, init.object_ids):
        raise ValueError("missing sample correspondence to initial state")
    match = match_objects(new, original)["per_object"]
    mapping = {r["pred_id"]: r["gt_id"] for r in match if r["class_match"]}
    if len(mapping) != len(new.objects) or len(set(mapping.values())) != len(original.objects):
        raise ValueError("incomplete identity map")
    labels = torch.full_like(init.object_ids, -1)
    ref = old.copy_with()
    for obj in ref.objects:
        gt = original.object_by_id(mapping[obj.id])
        obj.shape, obj.pose = gt.shape, gt.pose
        labels[init.object_ids == gt.id] = obj.id
    if not torch.equal(y.object_ids, labels):
        raise ValueError("corrected labels differ from original owners")
    fixed = _restore_geometry(old, new)
    initial = replace(init, object_ids=labels)
    capture = _capture(before, after, old, new, ref, x, y, initial, mapping)
    corner, rollout = _corner(before, old, fixed, ref, x, y, initial)
    training = _training(before, after, corner, rollout, fixed, init, y)
    return {
        "schema": "world2.simroom-diagnosis/1",
        "inputs": inputs,
        "capture": capture,
        "corner": corner,
        "training": training,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", type=Path, required=True)
    cli.add_argument("--after", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("choose a fresh output file")
    report = diagnose(args.before, args.after)
    save_json_strict(args.out, report)
    print(report["capture"]["medians"])
    print(report["training"]["crossings"])
