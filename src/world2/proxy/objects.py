"""Per-object Gaussians → yaw-aligned boxes → SceneObjects (with class priors)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from world2.proxy.lift import LiftedGroup
from world2.proxy.planes import min_area_rectangle
from world2.proxy.priors import prior_for
from world2.proxy.program import BoxShape, Pose, Room, SceneObject
from world2.recon.gaussians import GaussianSet

# Above this many point pairs within the radius the pair list is not built (grid cells instead, bounded memory).
MAIN_CLUSTER_MAX_PAIRS = 5_000_000
SUPPORT_TOL = 0.15


def _main_cluster_bounded(pts: np.ndarray, radius: float) -> np.ndarray:
    """Largest component of the radius graph by grid cells; same labels, order and tie rule as the pair list."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    # Cell diagonal strictly under the radius: all points of one cell are linked, so one cell is one component.
    s = radius / np.sqrt(3.0) * (1.0 - 1e-9)
    cell = np.floor((pts - pts.min(0)) / s).astype(np.int64)
    # Period-5 classes: any 5x5x5 block of cells holds one cell of each class.
    cls = (cell % 5) @ np.array([1, 5, 25])
    _, cid = np.unique(cell, axis=0, return_inverse=True)
    cid = cid.reshape(-1)
    n_cells = int(np.max(cid)) + 1
    comp = np.arange(n_cells)
    # query()'s distance_upper_bound is strict while query_pairs is inclusive: step the bound up by one ulp.
    bound = np.nextafter(radius, np.inf)
    for x in np.unique(cls):
        in_x = np.flatnonzero(cls == x)
        q = np.flatnonzero(cls < x)  # each cell pair is checked once, from the lower class
        if q.size == 0:
            continue
        d, j = cKDTree(pts[in_x]).query(pts[q], k=1, distance_upper_bound=bound)
        hit = np.isfinite(d)
        a = comp[cid[q[hit]]]
        b = comp[cid[in_x[j[hit]]]]
        keep = a != b
        if not keep.any():
            continue
        e = np.unique(a[keep] * n_cells + b[keep])  # distinct component pairs only
        g = coo_matrix((np.ones(e.shape[0], dtype=np.int8), (e // n_cells, e % n_cells)), shape=(n_cells, n_cells))
        _, lab = connected_components(g, directed=False)
        comp = lab[comp]
    labels = comp[cid]
    _, first, inv = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(first.shape[0], dtype=np.int64)
    # Labels ordered by their lowest point index, as scipy's connected_components numbers them: same tie rule.
    rank[np.argsort(first)] = np.arange(first.shape[0])
    labels = rank[inv.reshape(-1)]
    best = int(np.argmax(np.bincount(labels)))
    return pts[labels == best]


def main_cluster(pts: np.ndarray, radius: float, max_pairs: int = MAIN_CLUSTER_MAX_PAIRS) -> np.ndarray:
    """Largest connected component of the radius graph (drops stray Gaussians of other objects).

    Up to ``max_pairs`` point pairs within ``radius`` the pair list is built; above it a grid-cell method with
    bounded memory runs instead. Both return the same points in the same order, with the same tie rule.
    """
    if pts.shape[0] < 8:
        return pts
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = pts.shape[0]
    tree = cKDTree(pts)
    n_pairs = (int(tree.count_neighbors(tree, radius)) - n) // 2
    if n_pairs == 0:
        return pts
    if n_pairs > max_pairs:
        return _main_cluster_bounded(pts, radius)
    pairs = tree.query_pairs(radius, output_type="ndarray")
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
    """Wall-like (tall and thin) or floor-like (flat and room-sized) boxes are not objects. A box
    covering ≥ 30 % of the floor's bounding box counts as floor when it is thinner than 12 cm or than
    a tenth of its narrower side: ground cover such as a lawn or patio segment (garden proxy v1 had a
    5.8 × 5.6 × 0.35 m "object" on the ground that left the robot 2.6 m² of free floor)."""
    xmin, xmax, ymin, ymax = room_bounds
    rw, rd = xmax - xmin, ymax - ymin
    thin = min(size[0], size[1])
    thin_tall = (size[2] > 0.7 * room_height and thin < 0.3) or (size[2] > 0.9 * room_height and thin < 0.6)
    flat_big = size[0] * size[1] > 0.3 * rw * rd and size[2] < max(0.12, 0.1 * thin)
    return bool(thin_tall or flat_big)


def _aabb(obj: SceneObject) -> tuple[np.ndarray, np.ndarray]:
    c = obj.corners()
    return c.min(0), c.max(0)


def _overlap(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b))


def _near_wall(obj: SceneObject, room: Room, dist: float) -> bool:
    c = np.asarray(obj.pose.pos[:2], dtype=np.float64)
    for w in room.walls:
        p0, p1 = np.asarray(w.p0, dtype=np.float64), np.asarray(w.p1, dtype=np.float64)
        d = p1 - p0
        length = max(float(np.linalg.norm(d)), 1e-9)
        d = d / length
        rel = c - p0
        along = float(rel @ d)
        perp = abs(float(rel[0] * d[1] - rel[1] * d[0]))
        if perp <= dist and -dist <= along <= length + dist:
            return True
    return False


def prune_objects(
    objects: list[SceneObject],
    remap: np.ndarray,
    room: Room,
    *,
    margin: float = 0.1,
    min_extent: float = 0.15,
    min_volume: float = 1e-3,
    wall_dist: float = 0.35,
    wall_thin: float = 0.4,
    wall_height: float = 1.0,
    contain_frac: float = 0.7,
) -> tuple[list[SceneObject], np.ndarray, dict[str, int]]:
    """Real-scene clean-up before refinement: drop boxes outside the room (seen through doors and
    windows), tiny boxes, wall-like boxes and wall fixtures (curtains, doors: tall, thin, hugging a
    wall), then absorb boxes mostly contained in a bigger one (SAM 2 parts of the same object).
    Ids are renumbered contiguously; ``remap`` (per-Gaussian id) follows."""
    xmin, xmax, ymin, ymax = room.bounds()
    height = room.ceiling_height or 2.8
    dropped: dict[str, int] = {"outside": 0, "tiny": 0, "architecture": 0, "wall_fixture": 0, "absorbed": 0}
    new_id = np.full(int(np.max(remap)) + 2 if remap.size else 1, -1, dtype=np.int64)
    keep: list[SceneObject] = []
    for o in sorted(objects, key=lambda o: -float(np.prod(o.bbox_size()))):
        size = np.asarray(o.bbox_size())
        x, y = o.pose.pos[0], o.pose.pos[1]
        reason = None
        if not (xmin - margin <= x <= xmax + margin and ymin - margin <= y <= ymax + margin):
            reason = "outside"
        elif float(np.max(size)) < min_extent or float(np.prod(size)) < min_volume:
            reason = "tiny"
        elif is_architecture(size, room.bounds(), height):
            reason = "architecture"
        elif size[2] > wall_height and min(size[0], size[1]) < wall_thin and _near_wall(o, room, wall_dist):
            reason = "wall_fixture"
        if reason is None:
            lo, hi = _aabb(o)
            vol = float(np.prod(hi - lo))
            for k in keep:
                klo, khi = _aabb(k)
                if float(np.prod(_overlap(lo, hi, klo, khi))) >= contain_frac * max(vol, 1e-9):
                    reason = "absorbed"
                    new_id[o.id] = k.id
                    break
        if reason is None:
            keep.append(o)
        else:
            dropped[reason] += 1
    keep.sort(key=lambda o: o.id)
    out: list[SceneObject] = []
    final = np.full_like(new_id, -1)
    for i, o in enumerate(keep):
        final[o.id] = i
        out.append(o.model_copy(update={"id": i, "name": f"{o.cls}_{i}"}))
    for old in range(new_id.size):
        if new_id[old] >= 0:  # absorbed → its absorber's new id
            final[old] = final[new_id[old]]
    remap_out = np.where(remap >= 0, final[np.clip(remap, 0, new_id.size - 1)], -1)
    return out, remap_out, dropped


def settle_mobility(
    objects: list[SceneObject],
    floor_z: float = 0.0,
    *,
    support_tol: float = SUPPORT_TOL,
    overlap_depth: float = 0.03,
    min_dynamic_thickness: float = 0.1,
    accept_support: Callable[[SceneObject, SceneObject], bool] | None = None,
) -> tuple[list[SceneObject], dict[str, int]]:
    """Make the program simulate quietly: an object rests on the floor, rests on another object (its
    bottom is snapped to that top) or is fixed in place (``static``: shelves, wall-mounted and
    ceiling things SAM 2 found floating); a dynamic box that still overlaps a neighbour deeper than
    ``overlap_depth`` on every axis is fixed too instead of being shot out by the solver, and so is
    a slab thinner than ``min_dynamic_thickness`` (cables, papers, rug edges: SAM 2 fragments that
    topple). The overlap rule holds whatever the two sizes and whether the neighbour is fixed or
    dynamic: of two dynamic boxes that overlap deeper than ``overlap_depth`` on every axis, both are fixed.
    A rejected support leaves the fitted pose intact and follows the unsupported-object rule.
    Decide before updating the boxes used by later support and overlap checks."""
    boxes = {o.id: _aabb(o) for o in objects}
    counts = {"on_floor": 0, "supported": 0, "fixed_unsupported": 0, "fixed_overlap": 0, "fixed_thin": 0}
    objects = [
        o.model_copy(update={"mobility": "static"})
        if o.mobility == "dynamic" and min(o.bbox_size()) < min_dynamic_thickness
        else o
        for o in objects
    ]
    counts["fixed_thin"] = sum(
        1 for o in objects if o.mobility == "static" and min(o.bbox_size()) < min_dynamic_thickness
    )
    out: list[SceneObject] = []
    by_volume = sorted(objects, key=lambda o: -float(np.prod(o.bbox_size())))
    for o in by_volume:
        lo, hi = boxes[o.id]
        bottom = float(lo[2])
        area = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
        new = o
        if bottom <= floor_z + support_tol:
            counts["on_floor"] += 1
        else:
            support = None
            for k in objects:
                if k.id == o.id:
                    continue
                klo, khi = boxes[k.id]
                if abs(float(khi[2]) - bottom) <= support_tol:
                    ov = _overlap(lo, hi, klo, khi)
                    if ov[0] * ov[1] >= 0.5 * max(area, 1e-9):
                        support = k if support is None or khi[2] > boxes[support.id][1][2] else support
            if support is not None:
                top = float(boxes[support.id][1][2])
                dz = top - bottom
                new = o.model_copy(
                    update={
                        "pose": o.pose.model_copy(update={"pos": [o.pose.pos[0], o.pose.pos[1], o.pose.pos[2] + dz]})
                    }
                )
                if accept_support is None or accept_support(o, new):
                    boxes[o.id] = (lo + np.array([0, 0, dz]), hi + np.array([0, 0, dz]))
                    counts["supported"] += 1
                else:
                    new = o
                    support = None
            if support is None and o.mobility == "dynamic":
                new = o.model_copy(update={"mobility": "static"})
                counts["fixed_unsupported"] += 1
        out.append(new)
    # a dynamic box deep in any other box is fixed, whatever the sizes or the other's mobility (tested before this
    # pass): fixing only the smaller of a pair leaves the larger dynamic inside a fixed box, and the solver launches it
    final: list[SceneObject] = []
    for o in out:
        if o.mobility == "dynamic":
            lo, hi = boxes[o.id]
            for k in out:
                if k.id == o.id:
                    continue
                if bool(np.all(_overlap(lo, hi, *boxes[k.id]) > overlap_depth)):
                    o = o.model_copy(update={"mobility": "static"})
                    counts["fixed_overlap"] += 1
                    break
        final.append(o)
    final.sort(key=lambda o: o.id)
    return final, counts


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
            cls_source="segmenter" if group.names else "prior",
        )
        out.append(obj)
        remap[sel] = next_id
        next_id += 1
    return out, remap
