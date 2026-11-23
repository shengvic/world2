"""Independent ray/box reference for rectangular SimRoom geometry, without splat rendering."""

from __future__ import annotations

from typing import Any

import numpy as np

from world2.common.camera import Camera
from world2.common.se3 import quat_from_yaw, quat_to_rotmat
from world2.proxy.program import SceneProgram


def reference_frame(
    program: SceneProgram,
    cam: Camera,
    obj_poses: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact surface camera-z depth and object IDs; room geometry follows the box proxy contract.

    No ceiling is invented. Non-box objects and nonrectangular floors are rejected rather
    than silently approximated. The floor top is z=0, with the proxy's 12 cm thickness.
    """
    xy = np.asarray(program.room.floor_polygon)
    low, high = xy.min(0), xy.max(0)
    corners = {(float(x), float(y)) for x in (low[0], high[0]) for y in (low[1], high[1])}
    if set(map(tuple, xy)) != corners:
        raise ValueError("ray-box reference requires a rectangular floor")
    boxes = [(np.array([*(high - low), 0.12]), np.array([*((low + high) / 2), -0.06]), np.eye(3), -1)]
    for wall in program.room.walls:
        a, b = np.asarray(wall.p0), np.asarray(wall.p1)
        delta = b - a
        boxes.append(
            (
                np.array([np.linalg.norm(delta), wall.thickness, wall.height]),
                np.array([*((a + b) / 2), wall.height / 2]),
                quat_to_rotmat(quat_from_yaw(float(np.arctan2(delta[1], delta[0])))),
                -1,
            )
        )
    for obj in program.objects:
        if obj.shape.type != "box":
            raise ValueError("ray-box reference requires box objects")
        pos, quat = (obj_poses or {}).get(obj.id, (np.asarray(obj.pose.pos), np.asarray(obj.pose.quat)))
        boxes.append((np.asarray(obj.bbox_size()), pos, quat_to_rotmat(quat), obj.id))
    rays, origin = cam.ray_dirs(), cam.position
    nearest = np.full((cam.h, cam.w), np.inf)
    seg = np.full((cam.h, cam.w), -1, dtype=np.int32)
    for size, pos, rotation, oid in boxes:
        local_origin = (origin - pos) @ rotation
        directions = rays @ rotation
        parallel = np.abs(directions) < 1e-12
        half = size / 2
        a = np.divide(-half - local_origin, directions, out=np.full_like(directions, -np.inf), where=~parallel)
        b = np.divide(half - local_origin, directions, out=np.full_like(directions, np.inf), where=~parallel)
        enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        distance = np.where(enter > 1e-8, enter, leave)
        outside = (parallel & (np.abs(local_origin) > half)).any(-1)
        hit = ~outside & (leave >= np.maximum(enter, 0)) & (distance > 1e-8) & (distance < nearest)
        nearest[hit], seg[hit] = distance[hit], oid
    depth = np.where(np.isfinite(nearest), nearest, 0) * (rays @ cam.R.T)[..., 2]
    return depth, seg


def alignment_metrics(
    depth: np.ndarray, seg: np.ndarray, reference_depth: np.ndarray, reference_seg: np.ndarray
) -> dict[str, Any]:
    """Score all reference surfaces; missing/nonfinite predictions count as infinite error."""
    if not (depth.shape == seg.shape == reference_depth.shape == reference_seg.shape):
        raise ValueError("alignment arrays must have matching shapes")
    valid = np.isfinite(reference_depth) & (reference_depth > 0)
    present = np.isfinite(depth) & (depth > 0)
    errors = np.where(present, np.abs(depth - reference_depth), np.inf)[valid]
    median = float(np.median(errors)) if errors.size else float("inf")
    ids = sorted(set(np.unique(reference_seg).tolist()) | set(np.unique(seg).tolist()))
    ious = {}
    for oid in ids:
        if oid < 0:
            continue
        a, b = seg == oid, reference_seg == oid
        ious[str(oid)] = float((a & b).sum() / max(1, (a | b).sum()))
    return {
        "n_reference_pixels": int(valid.sum()),
        "depth_coverage": float(present[valid].mean()) if valid.any() else 0.0,
        "median_depth_error_m": median if np.isfinite(median) else None,
        "depth_gate_m": 0.02,
        "depth_gate_ok": bool(median < 0.02),
        "object_iou": ious,
        "seg_pixel_agreement": float((seg[valid] == reference_seg[valid]).mean()) if valid.any() else None,
    }
