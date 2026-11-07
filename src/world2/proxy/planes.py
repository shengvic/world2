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
    max_points: int = 60_000,
    min_inlier_frac: float = 0.05,
    support_frac: float = 0.25,
    above: np.ndarray | None = None,
    above_margin: float = 0.3,
    cluster_height: float = 0.2,
) -> Plane:
    """RANSAC plane whose normal is near ``up_hint``; among good planes prefer the lowest (floor).

    Hypotheses come from a point and two of its near neighbours (a local plane), so the floor is
    hit often even when it holds a small fraction of a large cloud. A candidate needs at least
    ``min_inlier_frac`` of the points and ``support_frac`` of the best candidate's inliers; among
    those the lowest plane along the up hint wins (table tops lie above the floor, however large),
    or the best-supported plane within ``cluster_height`` of it (the floor's own thickness / noise).
    ``above`` (e.g. camera positions) must lie ``above_margin`` above the plane. Clouds larger than
    ``max_points`` are subsampled for the search; the final least-squares fit uses all points."""
    from scipy.spatial import cKDTree

    pts_all = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(seed)
    up = np.array([0.0, 0.0, 1.0]) if up_hint is None else np.asarray(up_hint) / np.linalg.norm(up_hint)
    if pts_all.shape[0] < 3:
        raise ValueError("fit_floor needs >= 3 points")
    pts = (
        pts_all if pts_all.shape[0] <= max_points else pts_all[rng.choice(pts_all.shape[0], max_points, replace=False)]
    )
    n = pts.shape[0]
    h_all = pts @ up
    k_nn = int(min(30, n - 1))
    tree = cKDTree(pts)
    above_pts = None if above is None else np.asarray(above, dtype=np.float64).reshape(-1, 3)
    candidates: list[tuple[float, int, Plane]] = []  # (height, inliers, plane)
    cos_max = np.cos(np.radians(max_tilt_deg))
    for it in range(n_iter):
        if it % 2 == 0 and k_nn >= 2:  # local hypothesis: a point and two of its neighbours
            i0 = int(rng.integers(n))
            _, nb = tree.query(pts[i0], k=k_nn + 1)
            i = np.concatenate([[i0], rng.choice(np.asarray(nb)[1:], 2, replace=False)])
        else:  # global hypothesis
            i = rng.choice(n, 3, replace=False)
        p = pts[i]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        nn = np.linalg.norm(nrm)
        if nn < 1e-12:
            continue
        nrm /= nn
        if nrm @ up < 0:
            nrm = -nrm
        if nrm @ up < cos_max:
            continue
        off = -nrm @ p[0]
        if above_pts is not None and not np.all(above_pts @ nrm + off > above_margin):
            continue
        d = np.abs(pts @ nrm + off)
        inl = int((d < tol).sum())
        if inl >= min_inlier_frac * n:
            candidates.append((float(-off), inl, Plane(nrm, off, inl)))  # -off: height along the normal
    best: Plane | None = None
    if candidates:
        top = max(c[1] for c in candidates)
        eligible = [c for c in candidates if c[1] >= support_frac * top]
        # lowest plane first; among planes within one tolerance of each other the better-supported one
        eligible.sort(key=lambda c: (c[0], -c[1]))
        lowest = eligible[0][0]
        best = max((c for c in eligible if c[0] <= lowest + cluster_height), key=lambda c: c[1])[2]
    if best is None:  # fallback: lowest 10% of points along up
        low = pts[h_all <= np.quantile(h_all, 0.1)]
        c = low.mean(0)
        best = Plane(up.copy(), float(-up @ c), low.shape[0])
    # refine with least squares on inliers
    pts = pts_all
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


def estimate_room_from_floor(
    aligned_xyz: np.ndarray,
    floor_tol: float = 0.05,
    min_floor_points: int = 1000,
    max_height: float = 6.0,
    height: float | None = None,
    wall_thickness: float = 0.1,
) -> tuple[Room, float]:
    """Room rectangle from the *floor* Gaussians of a floor-aligned cloud (z = 0 on the floor): the
    floor stops at the walls, whereas the whole cloud reaches through doorways and windows (the
    first real-scene run gave a 17 m × 8 m rectangle for a 6 m living room). The ceiling height is
    the 99.5th height percentile of the points inside that rectangle (at least 2.4 m). Falls back to
    ``estimate_room`` on the indoor points when too few floor points exist. Returns (room, yaw) with
    the room expressed in the frame rotated by ``-yaw``, like ``estimate_room``."""
    pts = np.asarray(aligned_xyz, dtype=np.float64)
    floor = pts[np.abs(pts[:, 2]) <= floor_tol]
    if floor.shape[0] < min_floor_points:
        indoor = pts[(pts[:, 2] > -0.3) & (pts[:, 2] < 2.5)]
        return estimate_room(indoor, height=height, wall_thickness=wall_thickness)
    yaw, centre, size = min_area_rectangle(floor[:, :2], lo=0.5, hi=99.5)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    cr = centre @ rot.T
    xmin, xmax, ymin, ymax = cr[0] - size[0] / 2, cr[0] + size[0] / 2, cr[1] - size[1] / 2, cr[1] + size[1] / 2
    if height is None:
        xy = pts[:, :2] @ rot.T
        inside = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
        z = pts[inside & (pts[:, 2] > 0) & (pts[:, 2] < max_height), 2]
        height = float(max(2.4, np.percentile(z, 99.5))) if z.size else 2.4
    return Room.rectangle(xmin, xmax, ymin, ymax, float(height), wall_thickness), float(yaw)


def _peak(
    values: np.ndarray, lo: float, hi: float, bin_w: float, min_count: float, mode: str = "sharp"
) -> float | None:
    """Plane position from a histogram of ``values`` in [lo, hi) with ``bin_w`` bins, or None.
    ``sharp``: the fullest bin, if it holds ≥ ``min_count`` samples and ≥ 3× any non-adjacent bin
    (a ceiling plane; a wall's flat height distribution is rejected). ``outermost``: the last bin
    holding ≥ ``min_count`` and ≥ half the fullest bin (a wall lies beyond the furniture in front of it)."""
    if hi <= lo:
        return None
    edges = np.arange(lo, hi + bin_w, bin_w)
    if edges.size < 3:
        return None
    h, e = np.histogram(values, bins=edges)
    if h.size == 0 or h.max() < min_count:
        return None
    if mode == "outermost":
        ok = np.nonzero(h >= max(min_count, 0.5 * h.max()))[0]
        i = int(ok[-1])
    else:
        i = int(np.argmax(h))
        others = np.concatenate([h[: max(i - 1, 0)], h[i + 2 :]])
        if others.size and h[i] < 3 * max(float(others.max()), 1.0):
            return None
    return float((e[i] + e[i + 1]) / 2)


def dense_floor_cells(
    floor_xy: np.ndarray, cell: float = 0.2, min_cell_points: int = 5, min_cell_frac: float = 0.1
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rasterise floor points into ``cell`` cells and return ``(origin, cells, cell)``: the ``(i, j)``
    indices of the largest connected patch of *dense* cells and the cell size actually used (grown
    for sparse clouds). A cell counts as floor when it holds at
    least ``min_cell_points`` and ``min_cell_frac`` of the typical (median) occupied cell: the sparse
    strip of floor seen through a doorway would otherwise connect a hallway patch to the room, and
    on open ground the thin scatter of floor Gaussians beyond the captured lawn would stretch the
    polygon to the horizon. Cell ``(i, j)`` spans ``origin + (i, j) · cell`` to ``+ cell``."""
    from scipy.ndimage import label
    from scipy.spatial import cKDTree

    fxy = np.asarray(floor_xy, dtype=np.float64)
    # a cloud sparser than the cell (synthetic splats sampled at 0.25 m; a thin real floor) would
    # leave every cell nearly empty and the patch fragmented: grow the cell to a few point spacings
    sample = fxy if fxy.shape[0] <= 20_000 else fxy[np.random.default_rng(0).choice(fxy.shape[0], 20_000, False)]
    if sample.shape[0] >= 2:
        nn = cKDTree(sample).query(sample, k=2)[0][:, 1]
        cell = max(cell, 2.5 * float(np.median(nn)))
    origin = fxy.min(0) - cell
    ij = np.floor((fxy - origin) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 2, dtype=np.int32)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
    typical = float(np.median(grid[grid >= min_cell_points])) if (grid >= min_cell_points).any() else 0.0
    # a sparse cloud (typical occupied cell below 2 × min_cell_points) cannot meet the absolute
    # minimum: the threshold then follows the typical cell so the patch is not reduced to the few
    # cells under object bottoms (SimRoom at 0.25 m spacing); dense real floors keep the old rule
    nonzero = float(np.median(grid[grid > 0])) if (grid > 0).any() else 0.0
    min_abs = min(min_cell_points, max(1.0, 0.5 * nonzero))
    occ = grid >= max(min_abs, min_cell_frac * typical)
    labels, n_lab = label(occ, structure=np.ones((3, 3), dtype=int))
    if n_lab == 0:
        occ = grid > 0
        labels, n_lab = label(occ, structure=np.ones((3, 3), dtype=int))
    main = int(np.argmax(np.bincount(labels[labels > 0]))) if n_lab > 0 else 0
    cells = np.argwhere(labels == main) if main > 0 else np.argwhere(occ)
    return origin, cells, cell


def estimate_open_layout(
    aligned_xyz: np.ndarray,
    *,
    floor_tol: float = 0.05,
    cell: float = 0.2,
    min_cell_points: int = 5,
    min_cell_frac: float = 0.1,
    outline: str = "hull",
) -> tuple[Room, float]:
    """Open-ground layout (ADR-009) for a floor-aligned, metric cloud: no walls, no ceiling, and a
    floor polygon that outlines the *dense* floor cells (the captured lawn), not the extent of every
    Gaussian (trees and the horizon). ``outline`` is the convex hull of the main dense patch
    (``hull``) or its minimum-area rectangle (``rect``). The yaw is the floor's minimum-area
    rectangle like ``estimate_room_layout``, so the polygon lives in the frame rotated by ``-yaw``.
    Falls back to the floor points' own rectangle when fewer than 200 floor points exist."""
    pts = np.asarray(aligned_xyz, dtype=np.float64)
    floor = pts[np.abs(pts[:, 2]) <= floor_tol]
    if floor.shape[0] < 3:
        floor = pts[pts[:, 2] <= np.quantile(pts[:, 2], 0.1)]
    if floor.shape[0] >= 200:
        # the yaw comes from the dense patch, not from the scatter of far-away floor Gaussians
        origin0, cells0, cell0 = dense_floor_cells(floor[:, :2], cell, min_cell_points, min_cell_frac)
        yaw, centre, size = min_area_rectangle(origin0 + (cells0 + 0.5) * cell0, lo=0.0, hi=100.0)
    else:
        yaw, centre, size = min_area_rectangle(floor[:, :2], lo=0.5, hi=99.5)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    fxy = floor[:, :2] @ rot.T
    if floor.shape[0] < 200:
        cr = centre @ rot.T
        poly = [
            [cr[0] - size[0] / 2, cr[1] - size[1] / 2],
            [cr[0] + size[0] / 2, cr[1] - size[1] / 2],
            [cr[0] + size[0] / 2, cr[1] + size[1] / 2],
            [cr[0] - size[0] / 2, cr[1] + size[1] / 2],
        ]
        return Room(floor_polygon=poly, walls=[], ceiling_height=None, layout="open"), float(yaw)
    origin, cells, cell = dense_floor_cells(fxy, cell, min_cell_points, min_cell_frac)
    # the four corners of every dense cell, so the outline encloses the cells themselves
    corners = np.concatenate([origin + (cells + np.array(d)) * cell for d in ((0, 0), (1, 0), (1, 1), (0, 1))])
    if outline == "rect" or cells.shape[0] < 3:
        lo, hi = corners.min(0), corners.max(0)
        poly_arr = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    else:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(corners)
        poly_arr = corners[hull.vertices]  # scipy returns 2-D hull vertices in counter-clockwise order
    return Room(floor_polygon=poly_arr.tolist(), walls=[], ceiling_height=None, layout="open"), float(yaw)


def estimate_room_layout(
    aligned_xyz: np.ndarray,
    *,
    floor_tol: float = 0.05,
    cell: float = 0.2,
    min_cell_points: int = 5,
    min_cell_frac: float = 0.1,
    wall_search: float = 2.5,
    wall_bin: float = 0.05,
    wall_min_frac: float = 0.003,
    wall_margin: float = 0.3,
    ceiling_min_frac: float = 0.01,
    default_height: float = 2.6,
    min_height: float = 2.2,
    max_height: float = 4.5,
    wall_thickness: float = 0.1,
    height: float | None = None,
) -> tuple[Room, float]:
    """Room rectangle for a floor-aligned, *metric* cloud (z = 0 on the floor).

    1. Floor Gaussians → yaw of their minimum-area rectangle; the rotated floor is rasterised into
       ``cell`` cells and only the largest connected patch counts (a hallway floor seen through a
       doorway is a separate patch). Its bounding box is the visible floor.
    2. Each side is pushed outward to the strongest vertical plane (a peak of the horizontal
       coordinate of the points at 0.3–2.2 m height) found within ``wall_search`` beyond the visible
       floor, else by ``wall_margin`` (furniture against the wall hides the floor edge).
    3. Ceiling = the strongest horizontal plane between ``min_height`` and ``max_height`` inside the
       rectangle, else ``default_height`` (hand-held captures rarely see the ceiling).
    Returns (room, yaw) in the frame rotated by ``-yaw``, like ``estimate_room``."""
    pts = np.asarray(aligned_xyz, dtype=np.float64)
    n = pts.shape[0]
    floor = pts[np.abs(pts[:, 2]) <= floor_tol]
    if floor.shape[0] < 200:
        indoor = pts[(pts[:, 2] > -0.3) & (pts[:, 2] < 2.5)]
        return estimate_room(indoor, height=height, wall_thickness=wall_thickness)
    yaw, _centre, _size = min_area_rectangle(floor[:, :2], lo=0.5, hi=99.5)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    xy = pts[:, :2] @ rot.T
    fxy = floor[:, :2] @ rot.T
    # 1. main floor patch
    origin, cells, cell = dense_floor_cells(fxy, cell, min_cell_points, min_cell_frac)
    lo_f = origin + cells.min(0) * cell
    hi_f = origin + (cells.max(0) + 1) * cell
    # 2. walls
    z = pts[:, 2]
    mid = (z > 0.3) & (z < 2.2)
    bounds = [lo_f[0], hi_f[0], lo_f[1], hi_f[1]]  # xmin, xmax, ymin, ymax
    for side in range(4):
        axis, other = (0, 1) if side < 2 else (1, 0)
        outward = -1.0 if side % 2 == 0 else 1.0
        edge = bounds[side]
        band = mid & (xy[:, other] >= lo_f[other] - 0.2) & (xy[:, other] <= hi_f[other] + 0.2)
        coord = outward * xy[band, axis]  # distance grows outward
        peak = _peak(
            coord, outward * edge - 0.1, outward * edge + wall_search, wall_bin, wall_min_frac * n, "outermost"
        )
        bounds[side] = outward * peak if peak is not None else edge + outward * wall_margin
    xmin, xmax, ymin, ymax = bounds
    # 3. ceiling
    if height is None:
        inside = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
        ceiling = _peak(z[inside], min_height, max_height, 0.1, ceiling_min_frac * max(int(inside.sum()), 1))
        height = ceiling if ceiling is not None else default_height
    return Room.rectangle(xmin, xmax, ymin, ymax, float(height), wall_thickness), float(yaw)


def yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def architecture_mask(points: np.ndarray, room: Room, spacing: float = 0.1, floor_z: float = 0.0) -> np.ndarray:
    """True for points lying on the floor or on a wall (within ~spacing), i.e. never object Gaussians.
    An open layout (no walls, no ceiling) excludes only the floor band."""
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
