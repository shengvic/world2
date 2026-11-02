"""Floor and room-rectangle estimation from background points (gravity alignment, Mundo-style layout)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from world2.proxy.program import Room


@dataclass
class Plane:
    normal: np.ndarray  # unit
    offset: float  # n·x + offset = 0
    inliers: int

    def distance(self, pts: np.ndarray) -> np.ndarray:
        return pts @ self.normal + self.offset


def fit_floor(
    points: np.ndarray,
    up_hint: np.ndarray | None = None,
    tol: float = 0.03,
    n_iter: int = 300,
    seed: int = 0,
    max_tilt_deg: float = 30.0,
) -> Plane:
    """RANSAC plane whose normal is near ``up_hint``; among good planes prefer the lowest (floor)."""
    pts = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    up = np.array([0.0, 0.0, 1.0]) if up_hint is None else np.asarray(up_hint) / np.linalg.norm(up_hint)
    best: Plane | None = None
    best_score = -1.0
    n = pts.shape[0]
    if n < 3:
        raise ValueError("fit_floor needs >= 3 points")
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(n_iter):
        i = rng.choice(n, 3, replace=False)
        p = pts[i]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(nrm)
        if nn < 1e-9:
            continue
        nrm /= nn
        if nrm @ up < 0:
            nrm = -nrm
        if nrm @ up < cos_max:
            continue
        off = -nrm @ p[0]
        d = np.abs(pts @ nrm + off)
        inl = int((d < tol).sum())
        # prefer planes with many inliers but penalise height: floor is the lowest big plane
        height = -(off)  # signed height of plane along up (approx when nrm ≈ up)
        score = inl - 0.5 * n * max(0.0, (height - pts[:, 2].min())) / max(np.ptp(pts[:, 2]), 1e-6)
        if inl >= 0.05 * n and score > best_score:
            best_score = score
            best = Plane(nrm, off, inl)
    if best is None:  # fallback: lowest 10% of points along up
        z = pts @ up
        low = pts[z <= np.quantile(z, 0.1)]
        c = low.mean(0)
        best = Plane(up.copy(), float(-up @ c), low.shape[0])
    # refine with least squares on inliers
    d = np.abs(best.distance(pts))
    inl_pts = pts[d < tol]
    if inl_pts.shape[0] >= 3:
        c = inl_pts.mean(0)
        _u, _s, vt = np.linalg.svd(inl_pts - c, full_matrices=False)
        nrm = vt[-1]
        if nrm @ up < 0:
            nrm = -nrm
        best = Plane(nrm, float(-nrm @ c), int(inl_pts.shape[0]))
    return best


def floor_alignment(plane: Plane) -> np.ndarray:
    """4x4 transform that maps the plane normal to +z and the plane to z=0."""
    n = plane.normal / np.linalg.norm(plane.normal)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s = np.linalg.norm(v)
    c = float(n @ z)
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    T = np.eye(4)
    T[:3, :3] = R
    # point on plane: p0 = -offset * n ; after rotation its z must be 0
    p0 = -plane.offset * n
    T[:3, 3] = -(R @ p0)
    return T


def min_area_rectangle(
    xy: np.ndarray, step_deg: float = 1.0, lo: float = 1.0, hi: float = 99.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """Robust minimum-area bounding rectangle in XY. Returns (yaw, centre, size)."""
    xy = np.asarray(xy, dtype=np.float64)
    best = (np.inf, 0.0, np.zeros(2), np.zeros(2))
    for deg in np.arange(0.0, 90.0, step_deg):
        th = np.radians(deg)
        c, s = np.cos(th), np.sin(th)
        rot = xy @ np.array([[c, s], [-s, c]]).T  # rotate by -th
        lo_v = np.percentile(rot, lo, axis=0)
        hi_v = np.percentile(rot, hi, axis=0)
        size = hi_v - lo_v
        area = float(size[0] * size[1])
        if area < best[0]:
            centre_r = (lo_v + hi_v) / 2
            centre = centre_r @ np.array([[c, -s], [s, c]]).T
            best = (area, th, centre, size)
    _, yaw, centre, size = best
    return float(yaw), centre, size


def estimate_room(
    background_xyz: np.ndarray, height: float | None = None, wall_thickness: float = 0.1
) -> tuple[Room, float]:
    """Axis-aligned rectangle room after rotating by -yaw. Returns (room, yaw) — callers rotate
    the world by -yaw so Mundo-style axis-aligned boxes fit."""
    pts = np.asarray(background_xyz, dtype=np.float64)
    yaw, centre, size = min_area_rectangle(pts[:, :2], lo=0.5, hi=99.5)
    h = float(height if height is not None else max(2.4, np.percentile(pts[:, 2], 99.0)))
    c, s = np.cos(yaw), np.sin(yaw)
    cr = centre @ np.array([[c, s], [-s, c]]).T  # centre in the rotated frame
    room = Room.rectangle(
        cr[0] - size[0] / 2, cr[0] + size[0] / 2, cr[1] - size[1] / 2, cr[1] + size[1] / 2, h, wall_thickness
    )
    return room, yaw


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def architecture_mask(points: np.ndarray, room: Room, spacing: float = 0.1, floor_z: float = 0.0) -> np.ndarray:
    """True for points lying on the floor or on a wall (within ~spacing), i.e. never object Gaussians."""
    pts = np.asarray(points, dtype=np.float64)
    tol = 0.5 * spacing + 0.02
    on_floor = pts[:, 2] <= floor_z + tol
    on_wall = np.zeros(pts.shape[0], dtype=bool)
    for w in room.walls:
        p0, p1 = np.asarray(w.p0, dtype=np.float64), np.asarray(w.p1, dtype=np.float64)
        d = p1 - p0
        length = max(float(np.linalg.norm(d)), 1e-9)
        d = d / length
        rel = pts[:, :2] - p0
        along = rel @ d
        perp = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        on_wall |= (perp <= w.thickness / 2 + tol) & (along >= -tol) & (along <= length + tol)
    if room.ceiling_height:
        on_floor |= pts[:, 2] >= room.ceiling_height - tol
    return on_floor | on_wall
