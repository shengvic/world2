"""Per-object Gaussians → yaw-aligned boxes → SceneObjects (with class priors)."""

from __future__ import annotations

import numpy as np

from world2.proxy.lift import LiftedGroup
from world2.proxy.planes import min_area_rectangle
from world2.proxy.priors import prior_for
from world2.proxy.program import BoxShape, Pose, SceneObject
from world2.recon.gaussians import GaussianSet


def main_cluster(pts: np.ndarray, radius: float) -> np.ndarray:
    """Largest connected component of the radius graph (drops stray Gaussians of other objects)."""
    if pts.shape[0] < 8:
        return pts
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    if pairs.shape[0] == 0:
        return pts
    n = pts.shape[0]
    g = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    best = int(np.argmax(np.bincount(labels)))
    return pts[labels == best]


def trim_outliers(pts: np.ndarray, keep_pct: float = 95.0) -> np.ndarray:
    if pts.shape[0] < 8:
        return pts
    med = np.median(pts, axis=0)
    d = np.linalg.norm(pts - med, axis=1)
    return pts[d <= np.percentile(d, keep_pct)]


def oriented_box(
    points: np.ndarray,
    keep_pct: float = 95.0,
    floor_z: float | None = 0.0,
    snap_deg: float = 4.0,
    axis_prior: float = 0.15,
    cluster_radius: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Robust yaw-only bounding box: (centre xyz, yaw, size xyz). Objects resting on the floor are
    extended down to ``floor_z`` when their bottom is within 0.15 m of it."""
    pts = np.asarray(points, dtype=np.float64)
    if cluster_radius is not None:
        pts = main_cluster(pts, cluster_radius)
    pts = trim_outliers(pts, keep_pct)
    yaw, cxy, sxy = min_area_rectangle(pts[:, :2], step_deg=2.0, lo=1.0, hi=99.0)
    # axis-aligned prior (Mundo-style rooms): keep yaw=0 unless rotating saves > 15% area
    lo0, hi0 = np.percentile(pts[:, :2], 1.0, axis=0), np.percentile(pts[:, :2], 99.0, axis=0)
    area0 = float(np.prod(hi0 - lo0))
    if (
        float(np.prod(sxy)) > (1 - axis_prior) * area0
        or abs(np.degrees(yaw)) < snap_deg
        or abs(np.degrees(yaw) - 90) < snap_deg
    ):
        yaw = 0.0 if (float(np.prod(sxy)) > (1 - axis_prior) * area0 or abs(np.degrees(yaw)) < snap_deg) else np.pi / 2
        c, s = np.cos(yaw), np.sin(yaw)
        rot = pts[:, :2] @ np.array([[c, s], [-s, c]]).T
        lo_v, hi_v = np.percentile(rot, 1.0, axis=0), np.percentile(rot, 99.0, axis=0)
        sxy = hi_v - lo_v
        cxy = ((lo_v + hi_v) / 2) @ np.array([[c, -s], [s, c]]).T
    z0, z1 = float(np.percentile(pts[:, 2], 1.0)), float(np.percentile(pts[:, 2], 99.0))
    snap = max(0.15, 2.0 * cluster_radius / 2.2) if cluster_radius else 0.15
    if floor_z is not None and abs(z0 - floor_z) < snap:
        z0 = floor_z
    size = np.array([max(sxy[0], 0.05), max(sxy[1], 0.05), max(z1 - z0, 0.05)])
    centre = np.array([cxy[0], cxy[1], (z0 + z1) / 2])
    return centre, float(yaw), size


def is_architecture(size: np.ndarray, room_bounds: tuple[float, float, float, float], room_height: float) -> bool:
    xmin, xmax, ymin, ymax = room_bounds
    rw, rd = xmax - xmin, ymax - ymin
    thin_tall = (
        size[2] > 0.8 * room_height and min(size[0], size[1]) < 0.3 and max(size[0], size[1]) > 0.5 * min(rw, rd)
    )
    flat_big = size[2] < 0.12 and size[0] * size[1] > 0.3 * rw * rd
    return bool(thin_tall or flat_big)


def objects_from_lift(
    gs: GaussianSet,
    object_ids: np.ndarray,
    groups: list[LiftedGroup],
    room_bounds: tuple[float, float, float, float],
    room_height: float,
    floor_z: float = 0.0,
    min_points: int = 20,
    spacing: float | None = None,
) -> tuple[list[SceneObject], np.ndarray]:
    """Returns SceneObjects and a remapped per-Gaussian id array (architecture groups → -1)."""
    means = gs.means.detach().cpu().numpy()
    colors = gs.colors_rgb().detach().cpu().numpy()
    out: list[SceneObject] = []
    remap = np.full_like(object_ids, -1)
    next_id = 0
    for gid, group in enumerate(groups):
        sel = object_ids == gid
        if sel.sum() < min_points:
            continue
        centre, yaw, size = oriented_box(
            means[sel], floor_z=floor_z, cluster_radius=(2.2 * spacing) if spacing else None
        )
        if is_architecture(size, room_bounds, room_height):
            continue
        cls = group.names.most_common(1)[0][0] if group.names else "object"
        prior = prior_for(cls, (float(size[0]), float(size[1]), float(size[2])))
        obj = SceneObject(
            id=next_id,
            name=f"{cls}_{next_id}",
            cls=cls,
            shape=BoxShape(size=[float(v) for v in size]),
            pose=Pose.from_yaw(centre, yaw),
            mass=float(prior.mass),
            friction=[float(prior.friction), 0.005, 0.0001],
            mobility=prior.mobility,  # type: ignore[arg-type]
            color=[float(c) for c in colors[sel].mean(0)],
            confidence=float(min(1.0, group.n_views / 4.0)),
            source="lift",
        )
        out.append(obj)
        remap[sel] = next_id
        next_id += 1
    return out, remap
