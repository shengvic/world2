"""Analysis-by-synthesis refinement of box proxies (ADR-007).

``GeometricRefiner`` optimises each object's (x, y, yaw, sx, sy, sz) and optionally its bottom height
so the projected box silhouette matches the lifted 2D masks across views (mean IoU).
``VlmRefiner`` is the interface for a semantic
agent (missing objects, wrong classes) and is intentionally not implemented in v1.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from world2.common.camera import Camera
from world2.proxy.objects import SUPPORT_TOL, settle_mobility
from world2.proxy.program import Pose, SceneObject, SceneProgram, box_corners
from world2.proxy.segment import ViewMasks


def box_silhouette(cam: Camera, size: np.ndarray, pos: np.ndarray, yaw: float) -> np.ndarray | None:
    """Convex hull of the projected box corners rasterised into a bool (H, W) mask."""
    from world2.common.se3 import quat_from_yaw

    corners = box_corners(size, pos, quat_from_yaw(yaw))
    uv, z = cam.project(corners)
    if (z <= 0.05).any():
        return None
    pts = uv.astype(np.float64)
    try:
        hull = ConvexHull(pts)
    except Exception:
        return None
    poly = pts[hull.vertices].astype(np.int32)
    mask = np.zeros((cam.h, cam.w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, poly.reshape(-1, 1, 2), 1)
    return mask.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(np.logical_and(a, b)))
    union = int(np.count_nonzero(np.logical_or(a, b)))
    return float(inter / union) if union else 0.0


@dataclass
class RefineReport:
    object_id: int
    iou_before: float
    iou_after: float
    n_views: int


class Refiner(Protocol):
    def refine(
        self,
        program: SceneProgram,
        views: list[ViewMasks],
        cams: list[Camera],
        membership: dict[int, list[tuple[str, int]]],
    ) -> tuple[SceneProgram, list[RefineReport]]: ...


class GeometricRefiner:
    """``max_views`` caps the views the objective sees (the largest masks are kept) and ``max_fev``
    bounds Powell's function evaluations: on a real scene (hundreds of views, dozens of objects)
    every evaluation rasterises one silhouette per view."""

    def __init__(
        self,
        max_iter: int = 60,
        min_views: int = 1,
        max_shift: float = 0.5,
        max_scale: float = 0.5,
        max_views: int | None = 16,
        max_fev: int | None = 400,
        max_yaw: float = np.pi / 4,
        fit_bottom: bool = False,
    ) -> None:
        self.max_iter = max_iter
        self.min_views = min_views
        self.max_shift = max_shift
        self.max_scale = max_scale
        self.max_views = max_views
        self.max_fev = max_fev
        self.max_yaw = max_yaw
        self.fit_bottom = fit_bottom

    def _targets(
        self, obj_members: list[tuple[str, int]], views: dict[str, ViewMasks], max_views: int | None = None
    ) -> dict[str, np.ndarray]:
        targets: dict[str, np.ndarray] = {}
        for view_name, seg_id in obj_members:
            vm = views.get(view_name)
            if vm is None:
                continue
            m = vm.labels == seg_id
            if vm.valid is not None:
                m = np.ma.array(m, mask=~vm.valid)
            targets[view_name] = np.logical_or(targets[view_name], m) if view_name in targets else m
        if max_views is not None and len(targets) > max_views:
            keep = sorted(targets, key=lambda k: -int(targets[k].sum()))[:max_views]
            targets = {k: targets[k] for k in keep}
        return targets

    def _score(
        self, params: np.ndarray, obj: SceneObject, targets: dict[str, np.ndarray], cams: dict[str, Camera]
    ) -> float:
        x, y, yaw, sx, sy, sz = params[:6]
        size = np.array([sx, sy, sz])
        z = params[6] + sz / 2 if self.fit_bottom else obj.pose.pos[2] + (sz - obj.bbox_size()[2]) / 2
        pos = np.array([x, y, z])
        ious = _view_ious(size, pos, yaw, targets, cams)
        # An adjustable bottom must not improve the fit by moving a corner behind a camera.
        if self.fit_bottom and targets:
            return sum(ious) / len(targets)
        return _mean_iou(ious)

    def _neg_score(
        self,
        p: np.ndarray,
        obj: SceneObject,
        targets: dict[str, np.ndarray],
        cams: dict[str, Camera],
        lo: np.ndarray,
        hi: np.ndarray,
    ) -> float:
        return -self._score(np.clip(p, lo, hi), obj, targets, cams)

    def refine(
        self,
        program: SceneProgram,
        views: list[ViewMasks],
        cams: list[Camera],
        membership: dict[int, list[tuple[str, int]]],
    ) -> tuple[SceneProgram, list[RefineReport]]:
        vmap = {v.name: v for v in views}
        cmap = {c.name: c for c in cams}
        reports: list[RefineReport] = []
        new_objects: list[SceneObject] = []
        for obj in program.objects:
            targets = self._targets(membership.get(obj.id, []), vmap, self.max_views)
            if len(targets) < self.min_views:
                new_objects.append(obj)
                continue
            size0 = np.asarray(obj.bbox_size())
            p0 = np.array([obj.pose.pos[0], obj.pose.pos[1], obj.pose.yaw, *size0])
            lo = np.array(
                [p0[0] - self.max_shift, p0[1] - self.max_shift, p0[2] - self.max_yaw, *(size0 * (1 - self.max_scale))]
            )
            hi = np.array(
                [p0[0] + self.max_shift, p0[1] + self.max_shift, p0[2] + self.max_yaw, *(size0 * (1 + self.max_scale))]
            )
            bounds = None
            if self.fit_bottom:
                # Floor contacts stay put. An elevated fit may move within one support
                # tolerance but cannot enter the floor band and be left floating there.
                bottom = obj.pose.pos[2] - size0[2] / 2
                shift = min(self.max_shift, SUPPORT_TOL, max(0.0, bottom - SUPPORT_TOL - 1e-6))
                p0, lo, hi = np.append(p0, bottom), np.append(lo, bottom - shift), np.append(hi, bottom + shift)
                # Tell Powell where the bounds are. Clipping alone creates flat regions
                # in the line search and can strand it on a poor face of the box.
                bounds = list(zip(lo, hi, strict=True))
            before = self._score(p0, obj, targets, cmap)
            objective = functools.partial(self._neg_score, obj=obj, targets=targets, cams=cmap, lo=lo, hi=hi)
            options: dict[str, float] = {
                "maxiter": self.max_iter,
                "xtol": 1e-3 if self.fit_bottom else 1e-2,
                "ftol": 1e-3,
            }
            if self.max_fev is not None:
                options["maxfev"] = self.max_fev
            res = minimize(objective, p0, method="Powell", bounds=bounds, options=options)
            p1 = np.clip(res.x, lo, hi)
            after = self._score(p1, obj, targets, cmap)
            if after <= before + 1e-4:
                p1, after = p0, before
            sz_new = float(p1[5])
            z_new = p1[6] + sz_new / 2 if self.fit_bottom else obj.pose.pos[2] + (sz_new - size0[2]) / 2
            new_obj = obj.model_copy(
                update={
                    "pose": Pose.from_yaw([float(p1[0]), float(p1[1]), float(z_new)], float(p1[2])),
                    "shape": obj.shape.model_copy(update={"size": [float(p1[3]), float(p1[4]), sz_new]}),
                    "source": "lift+refine",
                }
            )
            new_objects.append(new_obj)
            reports.append(RefineReport(obj.id, before, after, len(targets)))
        return program.copy_with(objects=new_objects), reports


class VlmRefiner:
    """Interface for a VLM agent that proposes semantic edits (not implemented in v1)."""

    def refine(
        self,
        program: SceneProgram,
        views: list[ViewMasks],
        cams: list[Camera],
        membership: dict[int, list[tuple[str, int]]],
    ) -> tuple[SceneProgram, list[RefineReport]]:
        raise NotImplementedError("VlmRefiner is a v2 item: see docs/04-roadmap-and-risks.md")


def _view_ious(
    size: np.ndarray, pos: np.ndarray, yaw: float, targets: dict[str, np.ndarray], cams: dict[str, Camera]
) -> list[float]:
    ious = []
    for name, target in targets.items():
        sil = box_silhouette(cams[name], size, pos, yaw)
        if sil is not None:
            if np.ma.isMaskedArray(target):
                # Unobserved area contributes to neither the intersection nor the union.
                observed = ~np.ma.getmaskarray(target)
                ious.append(mask_iou(sil[observed], np.asarray(target)[observed]))
            else:
                ious.append(mask_iou(sil, target))
    return ious


def _mean_iou(ious: list[float]) -> float:
    return float(np.mean(ious)) if ious else 0.0


def settle_with_masks(
    program: SceneProgram, views: list[ViewMasks], cams: list[Camera], membership: dict[int, list[tuple[str, int]]]
) -> tuple[list[SceneObject], dict[str, int], list[dict[str, float | bool]]]:
    """Check proposed supports against every member view, including ones outside the fit cap."""
    ref = GeometricRefiner()
    vmap = {v.name: v for v in views}
    cmap = {c.name: c for c in cams}
    checks: list[dict[str, float | bool]] = []

    def accept(fitted: SceneObject, proposed: SceneObject) -> bool:
        targets = ref._targets(membership.get(fitted.id, []), vmap)
        if not targets:
            return True
        size = np.asarray(fitted.bbox_size())
        before = _view_ious(size, np.asarray(fitted.pose.pos), fitted.pose.yaw, targets, cmap)
        after = _view_ious(size, np.asarray(proposed.pose.pos), proposed.pose.yaw, targets, cmap)
        a, b = _mean_iou(before), _mean_iou(after)
        # Check the registered metric and the same denominator on both sides.
        accepted = b >= a and sum(after) >= sum(before)
        checks.append(
            {
                "object_id": fitted.id,
                "dz_m": proposed.pose.pos[2] - fitted.pose.pos[2],
                "fitted_iou": a,
                "proposed_iou": b,
                "accepted": accepted,
            }
        )
        return accepted

    objects, counts = settle_mobility(program.objects, accept_support=accept)
    return objects, counts, checks


def proxy_mask_agreement(
    program: SceneProgram, views: list[ViewMasks], cams: list[Camera], membership: dict[int, list[tuple[str, int]]]
) -> dict[int, float]:
    """Per-object mean IoU between the projected proxy box and the lifted masks (eval metric)."""
    ref = GeometricRefiner()
    vmap = {v.name: v for v in views}
    cmap = {c.name: c for c in cams}
    out: dict[int, float] = {}
    for obj in program.objects:
        targets = ref._targets(membership.get(obj.id, []), vmap)
        if not targets:
            continue
        p = np.array([obj.pose.pos[0], obj.pose.pos[1], obj.pose.yaw, *obj.bbox_size()])
        out[obj.id] = ref._score(p, obj, targets, cmap)
    return out
