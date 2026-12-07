"""Synthetic phone clips of SimRoom for the pre-flight tests (S4 §6.2, S4-A1; plan ruling 12).

Splat renders of SimRoom are too slow, too soft and too featureless on CPU to drive the overlap and
parallax checks, so this helper ray-casts the SimRoom program geometry instead: the room box seen
from inside plus every object's oriented box, coloured with a seeded blocky value-noise texture in
each face's own coordinates. It is analytic, sharp, rich in features and has true parallax.
numpy and cv2 only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from world2.common.camera import Camera
from world2.common.se3 import quat_to_rotmat
from world2.proxy.program import SceneProgram

FOV_X_DEG = 70.0
EYE_HEIGHT_M = 1.4
# Texture cells in metres, in the hit face's own two coordinates (fine and coarse value noise).
FINE_CELL_M = 0.05
COARSE_CELL_M = 0.2
_TABLE_SIZE = 1 << 16
_FACES_PER_BOX = 6


def _slab(o: np.ndarray, d: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entry and exit distances of rays ``o + t d`` (o: (3,), d: (3, N), one row per axis) through a box
    centred at 0 with half extents ``half``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-half - o)[:, None] * inv
        t2 = (half - o)[:, None] * inv
    lo = np.minimum(t1, t2)
    hi = np.maximum(t1, t2)
    return np.maximum(np.maximum(lo[0], lo[1]), lo[2]), np.minimum(np.minimum(hi[0], hi[1]), hi[2])


def _noise(u: np.ndarray, v: np.ndarray, face: np.ndarray, cell: float, table: np.ndarray, salt: int) -> np.ndarray:
    """Blocky value noise: one table value per (cell, face), looked up through an integer hash."""
    iu = np.floor(u / cell).astype(np.int64)
    iv = np.floor(v / cell).astype(np.int64)
    h = (iu * 73856093) ^ (iv * 19349663) ^ ((face.astype(np.int64) + salt) * 83492791)
    return table[h & (_TABLE_SIZE - 1)]


def render_frame(program: SceneProgram, cam: Camera, texture_seed: int) -> np.ndarray:
    """One H × W × 3 uint8 BGR frame of the program's room box and object boxes seen by ``cam``."""
    dirs = cam.ray_dirs().reshape(-1, 3)
    dirs_t = np.ascontiguousarray(dirs.T)  # (3, N): per-axis rows keep the slab reductions fast
    origin = cam.position
    x0, x1, y0, y1 = program.room.bounds()
    z1 = program.room.ceiling_height or 2.8
    # Box 0 is the room, seen from inside (rays leave through its far face); boxes 1.. are the objects.
    frames = [(np.eye(3), np.array([(x0 + x1) / 2, (y0 + y1) / 2, z1 / 2]), np.array([x1 - x0, y1 - y0, z1]) / 2)]
    for obj in program.objects:
        rot = quat_to_rotmat(np.asarray(obj.pose.quat))
        frames.append((rot, np.asarray(obj.pose.pos, dtype=np.float64), np.asarray(obj.bbox_size()) / 2))
    best_t = np.full(dirs.shape[0], np.inf)
    owner = np.zeros(dirs.shape[0], dtype=np.int64)
    for k, (rot, pos, half) in enumerate(frames):
        t_in, t_out = _slab(rot.T @ (origin - pos), rot.T @ dirs_t, half)
        if k == 0:
            best_t = np.where(t_out > 0, t_out, np.inf)
            continue
        closer = (t_in <= t_out) & (t_in > 1e-6) & (t_in < best_t)
        best_t = np.where(closer, t_in, best_t)
        owner = np.where(closer, k, owner)
    hit = np.isfinite(best_t)
    face = np.zeros(dirs.shape[0], dtype=np.int64)
    u = np.zeros(dirs.shape[0])
    v = np.zeros(dirs.shape[0])
    for k, (rot, pos, half) in enumerate(frames):
        sel = np.flatnonzero((owner == k) & hit)
        if sel.size == 0:
            continue
        local = (origin - pos + best_t[sel, None] * dirs[sel]) @ rot  # hit points in the box's own frame
        axis = np.argmax(np.abs(local) / half, axis=1)  # the face the point lies on
        face[sel] = k * _FACES_PER_BOX + axis * 2 + (np.take_along_axis(local, axis[:, None], 1)[:, 0] > 0)
        keep = np.array([[1, 2], [0, 2], [0, 1]])[axis]  # the face's own two coordinates
        u[sel] = np.take_along_axis(local, keep[:, :1], 1)[:, 0]
        v[sel] = np.take_along_axis(local, keep[:, 1:], 1)[:, 0]
    rng = np.random.default_rng(texture_seed)
    table = rng.random(_TABLE_SIZE)
    tint = 0.45 + 0.55 * rng.random((len(frames) * _FACES_PER_BOX, 3))
    fine = _noise(u, v, face, FINE_CELL_M, table, 0)
    coarse = _noise(u, v, face, COARSE_CELL_M, table, 7919)
    shade = 0.15 + 0.55 * fine + 0.3 * coarse
    bgr = np.clip(tint[face] * shade[:, None] * 255.0, 0, 255).astype(np.uint8)
    bgr[~hit] = 0
    return bgr.reshape(cam.h, cam.w, 3)


def write_clip(path: Path | str, frames: Sequence[np.ndarray], fps: float) -> Path:
    """Write BGR frames to an ``mp4v`` file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    vw = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    try:
        for f in frames:
            vw.write(np.ascontiguousarray(f))
    finally:
        vw.release()
    return path


def walk_loop(
    n: int,
    w: int = 320,
    h: int = 240,
    radius: tuple[float, float] = (1.5, 1.1),
    target: Sequence[float] = (0.0, 0.0, 0.8),
) -> list[Camera]:
    """A closed ellipse at eye height looking inward at the room centre; the last pose equals the first."""
    cams: list[Camera] = []
    for i in range(n):
        a = 2 * np.pi * i / (n - 1) if n > 1 else 0.0
        eye = np.array([radius[0] * np.cos(a), radius[1] * np.sin(a), EYE_HEIGHT_M])
        cams.append(Camera.look_at(f"walk_{i:04d}", eye, np.asarray(target), w, h, FOV_X_DEG))
    return cams


def turn_only(n: int, w: int = 320, h: int = 240) -> list[Camera]:
    """A fixed eye at the room centre, yawing through 360 degrees: rotation and no travel."""
    cams: list[Camera] = []
    eye = np.array([0.0, 0.0, EYE_HEIGHT_M])
    for i in range(n):
        a = 2 * np.pi * i / n
        target = eye + np.array([np.cos(a), np.sin(a), -0.3])
        cams.append(Camera.look_at(f"turn_{i:04d}", eye, target, w, h, FOV_X_DEG))
    return cams
