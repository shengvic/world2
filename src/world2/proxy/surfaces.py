"""Recover floor-standing boxes from SimRoom's oriented surface samples.

The synthetic sampler places local +Z along the *outward* normal. A generic
3DGS reconstruction has no such signed-axis convention. Only the synthetic
profile opts in, and only complete, multi-view-supported boxes use this fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from world2.common.se3 import quat_from_yaw, quat_to_rotmat
from world2.proxy.program import BoxShape, Pose, SceneObject
from world2.recon.gaussians import GaussianSet, quat_to_rotmat_t

_NORMAL_COS = 0.95


@dataclass(frozen=True)
class SurfaceFit:
    obj: SceneObject
    indices: np.ndarray  # samples corroborating the six fitted planes, in input row order


def _side_yaw(normals: np.ndarray) -> float:
    # All four sides vote for the same yaw modulo a quarter turn. Centre the
    # median on the circular mean so noise across the ±45° cut is harmless.
    angles = np.arctan2(normals[:, 1], normals[:, 0])
    centre = np.arctan2(np.sin(4 * angles).sum(), np.cos(4 * angles).sum()) / 4
    yaw = centre + np.median((angles - centre + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    return 0.0 if abs(yaw) < np.deg2rad(1) else float(yaw)


def _grid_size(size: np.ndarray, counts: np.ndarray, spacing: float) -> np.ndarray:
    """Avoid adding a row when plane noise crosses a sampling boundary.

    Opposite faces of the sampled box have identical grids. Their areas in
    samples are ny*nz, nx*nz, nx*ny. Only snap near a boundary confirmed by
    those observed counts. A genuinely wider box keeps its extra column.
    """
    if not np.array_equal(counts[:, 0], counts[:, 1]):
        return size
    areas = counts[:, 0].astype(float)
    steps = np.rint(np.sqrt(areas.prod()) / areas)
    if not np.array_equal(areas, steps[[1, 2, 0]] * steps[[2, 0, 1]]):
        return size
    boundary = steps * spacing
    # box_surface_samples uses ceil(length / spacing), including for non-binary spacings.
    boundary = np.where(boundary / spacing > steps, np.nextafter(boundary, 0.0), boundary)
    return np.where(np.abs(size - boundary) < 0.05 * spacing, boundary, size)


def _fit_box(
    obj: SceneObject, points: np.ndarray, normals: np.ndarray, seeds: np.ndarray, spacing: float
) -> SurfaceFit | None:
    tol = 0.25 * spacing
    up = normals[:, 2] > _NORMAL_COS
    top = seeds & up
    sides = seeds & (np.linalg.norm(normals[:, :2], axis=1) > _NORMAL_COS)
    if top.sum() < 3 or sides.sum() < 3:
        return None

    # Recover occluded rows on the same horizontal patch. A neighbouring
    # object's points can leak into the lift, so select by seed support.
    top &= np.abs(points[:, 2] - np.median(points[top, 2])) < tol
    if top.sum() < 3:
        return None
    height = float(np.median(points[top, 2]))
    if height <= spacing:
        return None
    candidates = np.flatnonzero(up & (np.abs(points[:, 2] - height) < tol))
    tree = cKDTree(points[candidates])
    graph = tree.sparse_distance_matrix(tree, 1.25 * spacing, output_type="coo_matrix")
    _, component = connected_components(graph, directed=False)
    support = np.bincount(component[top[candidates]])
    if np.max(support) < 3:
        return None
    cap = candidates[component == np.argmax(support)]
    yaw = _side_yaw(normals[sides])
    rotation = quat_to_rotmat(quat_from_yaw(yaw))
    local = points @ rotation
    normal = normals @ rotation
    lo, hi = local[cap, :2].min(axis=0), local[cap, :2].max(axis=0)
    if np.any(hi - lo < tol):
        return None

    # The outermost row of cell centres is about half a spacing
    # inside the side plane. Seek each outward-facing side separately.
    bounds = np.empty((2, 2))
    for axis in (0, 1):
        other = 1 - axis
        strip = (local[:, 2] > 0) & (local[:, 2] < height)
        strip &= (local[:, other] >= lo[other] - 0.3 * spacing) & (local[:, other] <= hi[other] + 0.3 * spacing)
        for end, sign in enumerate((-1, 1)):
            edge = (lo, hi)[end][axis]
            delta = sign * (local[:, axis] - edge)
            face = strip & (sign * normal[:, axis] > _NORMAL_COS) & (delta > 0) & (delta < 0.75 * spacing)
            if face.sum() < 2:
                return None
            bounds[axis, end] = np.median(local[face, axis])

    size = np.r_[bounds[:, 1] - bounds[:, 0], height]
    centre = np.r_[bounds.mean(axis=1), height / 2]
    # Test signed distances and both tangential extents. In particular a
    # floor sample points up and a coincident object bottom points down.
    axis = np.abs(normal).argmax(axis=1)
    row = np.arange(len(points))
    component = normal[row, axis]
    offset = local - centre
    outside = np.abs(offset) - size / 2
    # Two adjacent same-height tops can be connected. Interior side planes
    # contradict a single solid primitive even when its exterior looks complete.
    if np.count_nonzero(sides & (outside.max(axis=1) < -tol)) >= 2:
        return None
    outside[row, axis] = 0
    residual = np.sign(component) * offset[row, axis] - size[axis] / 2
    valid = (np.abs(component) > _NORMAL_COS) & (np.abs(residual) < tol) & (outside.max(axis=1) <= 0)
    counts = np.bincount(2 * axis[valid] + (component[valid] > 0), minlength=6).reshape(3, 2)
    if np.any(counts < 2) or (valid & seeds).sum() <= seeds.sum() / 2:
        return None
    size = _grid_size(size, counts, spacing)
    centre[2] = size[2] / 2
    fitted = obj.model_copy(
        update={
            "pose": Pose.from_yaw(rotation @ centre, yaw),
            "shape": BoxShape(size=size.tolist()),
            "source": "lift+faces",
        }
    )
    return SurfaceFit(fitted, np.flatnonzero(valid))


def fit_surface_boxes(
    gs: GaussianSet,
    objects: list[SceneObject],
    lifted_ids: np.ndarray,
    membership: dict[int, list[tuple[str, int]]],
    spacing: float,
) -> dict[int, SurfaceFit]:
    """Return supported fits only. Never use incoming Gaussian IDs, class names or colours."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("surface sampling needs a positive finite spacing")
    points = gs.means.detach().cpu().double().numpy()
    scales = gs.scales.detach().cpu().numpy()
    normals = quat_to_rotmat_t(gs.quats.detach().cpu().double()).numpy()[:, :, 2]
    normals[scales[:, 2] >= 0.5 * scales[:, :2].min(axis=1)] = 0
    eligible = [
        o for o in objects if isinstance(o.shape, BoxShape) and len({v for v, _ in membership.get(o.id, [])}) >= 2
    ]
    fits: dict[int, SurfaceFit] = {}
    free = np.ones(len(points), dtype=bool)
    # A small group can contain more points from a large neighbour than its
    # own. Award each complete face set to its strongest group, then retry
    # unresolved groups once without points already explained by a fit.
    for _ in range(2):
        candidates = []
        for obj in eligible:
            if obj.id in fits:
                continue
            seeds = free & (lifted_ids == obj.id)
            fit = _fit_box(obj, points, normals, seeds, spacing)
            if fit is not None:
                candidates.append((np.count_nonzero(seeds[fit.indices]), fit))
        for _, fit in sorted(candidates, key=lambda item: (-item[0], item[1].obj.id)):
            if free[fit.indices].all():
                fits[fit.obj.id] = fit
                free[fit.indices] = False
    return fits


def surface_fragments(
    lifted_ids: np.ndarray, fits: dict[int, SurfaceFit], membership: dict[int, list[tuple[str, int]]]
) -> dict[int, int]:
    """A second lift can describe the same faces from disjoint cameras.

    Require every seed to lie on one accepted fit. Two separate segments
    in the same camera are evidence against merging those groups.
    """
    owner = np.full_like(lifted_ids, -1)
    for oid, fit in fits.items():
        owner[fit.indices] = oid
    seen = {oid: {view for view, _ in members} for oid, members in membership.items()}
    fragments = {}
    for oid in sorted(membership.keys() - fits.keys()):
        labels = owner[lifted_ids == oid]
        if len(seen[oid]) < 2 or len(labels) < 3:
            continue
        target = int(labels[0])
        if target in fits and np.all(labels == target) and seen[target].isdisjoint(seen[oid]):
            fragments[oid] = target
            seen[target].update(seen[oid])
    return fragments


def surface_ownership(lifted_ids: np.ndarray, fits: dict[int, SurfaceFit]) -> np.ndarray:
    """Reconcile the lift against supported faces without moving any samples.

    A unique claim may recover an excluded point or correct another fitted
    object's label. Keep fallback objects intact. For conflicts retain the
    original owner only if it is one of the contenders.
    """
    result = lifted_ids.copy()
    fitted = np.isin(lifted_ids, list(fits))
    result[fitted] = -1
    eligible = fitted | (lifted_ids == -1)
    claims = np.zeros_like(lifted_ids)
    for fit in fits.values():
        claims[fit.indices] += 1
    for oid, fit in fits.items():
        rows = fit.indices
        keep = eligible[rows] & ((claims[rows] == 1) | (lifted_ids[rows] == oid))
        result[rows[keep]] = oid
    return result
