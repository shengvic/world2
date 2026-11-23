"""Fixed cameras and view stacks for edit clips (S3 §5.4, rulings 11, 15, 16, 16a, 21).

Orbit cameras ring the edit site; drive candidates are routes through the first reachable site (snapped
endpoints, a waypoint in the absent world) with one fixed external camera shared by the before and after
worlds. ``proxy_masks`` renders the proxy geometry of the edited objects (not their labels), which the locality
check in ``world2.eval.edit_metrics`` excludes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from world2.common.camera import Camera
from world2.proxy.edit import _hull, box_of, edited_ids
from world2.proxy.program import SceneObject, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import SplatRenderer, seg_from_channels
from world2.render.mesh2splat import program_to_gaussians
from world2.sim.cameras import fixed_camera
from world2.sim.occupancy import OccupancyGrid
from world2.sim.rollout import camera_grid, free_eye

DRIVE_DISTANCES_M = (1.5, 2.0, 1.2)
DRIVE_ANGLES = 8
CAMERA_TRIES = 8
# drive camera: degrees from the route direction, tried in order (ruling 16: one side, the opposite side,
# then six more offsets at 22.5° steps around the perpendiculars)
DRIVE_CAMERA_ANGLES_DEG = (90.0, -90.0, 112.5, -112.5, 67.5, -67.5, 135.0, -135.0)
MASK_MIN_ALPHA = 0.2
_RENDERER_KINDS = {"GsplatRenderer": "gsplat", "CpuSplatRenderer": "cpu"}


@dataclass
class ClipConfig:
    orbit_views: int = 24
    image_w: int = 256
    image_h: int = 192
    fov_x_deg: float = 70.0
    orbit_min_radius_m: float = 1.2
    orbit_height_above_m: float = 0.8
    ceiling_clearance_m: float = 0.2
    drive_frames: int = 64
    fps: int = 12
    seed: int = 0


@dataclass
class ViewStack:
    rgb: np.ndarray  # (V, H, W, 3) float32
    seg: np.ndarray  # (V, H, W) int32, -1 = background
    alpha: np.ndarray  # (V, H, W) float32


def renderer_kind(r: SplatRenderer) -> str:
    name = type(r).__name__
    return _RENDERER_KINDS.get(name, name)


def renderer_device(r: SplatRenderer) -> str:
    dev: Any = getattr(r, "device", None)
    return str(dev.type) if isinstance(dev, torch.device) else str(dev)


def _site_ids(ids: dict[str, list[int]]) -> list[int]:
    return sorted({*ids.get("moved", []), *ids.get("removed", []), *ids.get("created", [])})


def edit_site(
    before: SceneProgram, after: SceneProgram, ids: dict[str, list[int]], cfg: ClipConfig | None = None
) -> tuple[np.ndarray, float, float]:
    """Centre (3,), orbit radius and eye height of an edit (ruling 15).

    The centre is the mean of every before and after centre of the moved, removed and created IDs; the radius is
    ``max(1.2, 1.5 × largest half-diagonal + half the largest before–after distance)``; the eye height is
    ``min(top + 0.8, ceiling_height − 0.2)``, or ``top + 0.8`` without a ceiling.
    """
    cfg = cfg or ClipConfig()
    b = {o.id: o for o in before.objects}
    a = {o.id: o for o in after.objects}
    objs: list[SceneObject] = []
    shift = 0.0
    for oid in _site_ids(ids):
        here = [p[oid] for p in (b, a) if oid in p]
        objs += here
        if len(here) == 2:
            shift = max(shift, float(np.linalg.norm(np.subtract(here[1].pose.pos, here[0].pose.pos))))
    if not objs:
        raise ValueError("edit_site: no moved, removed or created object")
    centre = np.mean([np.asarray(o.pose.pos, dtype=np.float64) for o in objs], axis=0)
    half_diag = max(float(np.linalg.norm(o.bbox_size())) / 2 for o in objs)
    radius = max(cfg.orbit_min_radius_m, 1.5 * half_diag + shift / 2)
    top = max(float(o.corners()[:, 2].max()) for o in objs)
    height = top + cfg.orbit_height_above_m
    ceiling = before.room.ceiling_height
    if ceiling is not None:
        height = min(height, float(ceiling) - cfg.ceiling_clearance_m)
    return centre, float(radius), float(height)


def edit_camera_grids(before: SceneProgram, after: SceneProgram, eye_z: float) -> tuple[OccupancyGrid, OccupancyGrid]:
    """Camera grids of both worlds at eye height ``eye_z`` (ruling R2-fix 1): a box counts only when its z range
    meets ``eye_z ± CAMERA_CLEARANCE``; the edit's site objects (moved, removed, created) always count."""
    site = _site_ids(edited_ids(before, after))
    return camera_grid(before, eye_z=eye_z, always=site), camera_grid(after, eye_z=eye_z, always=site)


def orbit_cameras(
    before: SceneProgram, after: SceneProgram, centre: np.ndarray, radius: float, height: float, cfg: ClipConfig
) -> tuple[list[Camera], int]:
    """``cfg.orbit_views`` eyes equally spaced from azimuth 0, pulled onto free cells of the eye-height grids
    (``edit_camera_grids``); an eye whose walk toward the centre finds no free cell, or whose cell is occupied in
    either world, is dropped (never placed on the centre)."""
    gb, ga = edit_camera_grids(before, after, height)
    c = np.asarray(centre, dtype=np.float64)
    cams: list[Camera] = []
    dropped = 0
    for k in range(cfg.orbit_views):
        az = 2.0 * math.pi * k / cfg.orbit_views
        eye0 = np.array([c[0] + radius * math.cos(az), c[1] + radius * math.sin(az), height])
        eye = free_eye(gb, eye0, c, fallback=False)
        if eye is None or not (gb.is_free(eye[:2]) and ga.is_free(eye[:2])):
            dropped += 1
            continue
        cams.append(fixed_camera(eye, c, cfg.image_w, cfg.image_h, cfg.fov_x_deg, name=f"orbit_{k:03d}"))
    return cams, dropped


def _segment_hits_box(p0: np.ndarray, p1: np.ndarray, obj: SceneObject) -> bool:
    """Slab test: does the segment ``p0 -> p1`` pass through ``obj``'s oriented box?"""
    box = box_of(obj)
    a = box.axes.T @ (np.asarray(p0, dtype=np.float64) - box.c)
    d = box.axes.T @ (np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64))
    lo, hi = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(a[i]) > box.half[i]:
                return False
            continue
        t0, t1 = (-box.half[i] - a[i]) / d[i], (box.half[i] - a[i]) / d[i]
        lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
        if lo > hi:
            return False
    return True


def orbit_diagnostics(
    before: SceneProgram, after: SceneProgram, cams: list[Camera], centre: np.ndarray, dropped: int
) -> dict[str, Any]:
    """Diagnostics of an orbit, never a filter (ruling R2-fix 6): views kept and dropped, the smallest eye-to-centre
    distance of a kept view, and how many kept views see the centre through a proxy box that is not a site object
    (in either world)."""
    site = set(_site_ids(edited_ids(before, after)))
    others = [o for p in (before, after) for o in p.objects if o.id not in site]
    c = np.asarray(centre, dtype=np.float64)
    occluded = sum(1 for cam in cams if any(_segment_hits_box(cam.position, c, o) for o in others))
    dists = [float(np.linalg.norm(cam.position - c)) for cam in cams]
    return {
        "orbit_kept": len(cams),
        "orbit_dropped": int(dropped),
        "orbit_min_eye_dist_m": min(dists) if dists else None,
        "orbit_occluded": int(occluded),
    }


def drive_sites(before: SceneProgram, after: SceneProgram) -> list[tuple[np.ndarray, int, str]]:
    """Every op with a site, in op order (ruling 16): move/remove → the target's old place, add/duplicate → the
    survivor's new place. Ops on transient IDs and ``set`` ops have none."""
    edit = after.meta.get("edit") or {}
    transient = {int(t) for t in edit.get("transient", [])}
    b = {o.id: o for o in before.objects}
    a = {o.id: o for o in after.objects}
    out: list[tuple[np.ndarray, int, str]] = []
    for op in edit.get("ops", []):
        kind = str(op["kind"])
        if kind in ("move", "remove"):
            oid = int(op["id"])
            if oid in transient:
                continue
            obj = b.get(oid) or a.get(oid)  # a created survivor moved later has no old place in before
            if obj is not None:
                out.append((np.asarray(obj.pose.pos, dtype=np.float64), oid, kind))
        elif kind in ("add", "duplicate"):
            nid = op.get("new_id")
            if nid is None or int(nid) in transient or int(nid) not in a:
                continue
            out.append((np.asarray(a[int(nid)].pose.pos, dtype=np.float64), int(nid), kind))
    return out


def primary_site(before: SceneProgram, after: SceneProgram) -> tuple[np.ndarray, int, str] | None:
    """The first site of ``drive_sites``; ``None`` means a file with no edit site (e.g. set-only)."""
    sites = drive_sites(before, after)
    return sites[0] if sites else None


def absent_side(kind: str) -> str:
    """Ruling 16a: the world in which the target is not at the site (``after`` for move/remove)."""
    return "after" if kind in ("move", "remove") else "before"


def site_target(before: SceneProgram, after: SceneProgram, site: tuple[np.ndarray, int, str]) -> SceneObject:
    """The object whose footprint is the site's target region (the executed check's object)."""
    _, oid, kind = site
    b = {o.id: o for o in before.objects}
    a = {o.id: o for o in after.objects}
    obj = (b.get(oid) or a.get(oid)) if kind in ("move", "remove") else a.get(oid)
    if obj is None:
        raise ValueError(f"site_target: object {oid} is in neither program")
    return obj


def _nearest_cell(free: np.ndarray, grid: OccupancyGrid, xy: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Centre of the cell in ``free`` (row-major ``argwhere`` order) nearest ``xy``; ties: lowest row, then column."""
    if len(free) == 0:
        return None
    centres = grid.origin[None, :2] + (free[:, ::-1].astype(np.float64) + 0.5) * grid.resolution
    dist = np.linalg.norm(centres - np.asarray(xy, dtype=np.float64)[None, :2], axis=1)
    k = int(np.argmin(dist))  # the first minimum: argwhere is row-major
    return centres[k], float(dist[k])


def site_waypoint(grid: OccupancyGrid, target: SceneObject, site_xy: np.ndarray, radius: float) -> np.ndarray | None:
    """Ruling 16a: the free cell of ``grid`` whose centre lies in the target region (``target``'s xy hull inflated
    by ``radius``) nearest ``site_xy``; ``None`` when the site is unreachable."""
    free = grid.free_cells()
    if len(free) == 0:
        return None
    centres = grid.origin[None, :2] + (free[:, ::-1].astype(np.float64) + 0.5) * grid.resolution
    hull = _hull(target.corners()[:, :2])
    inside = np.array([_dist_to_convex(c, hull) <= radius + 1e-9 for c in centres], dtype=bool)
    found = _nearest_cell(free[inside], grid, site_xy)
    return None if found is None else found[0]


def snap_endpoint(grids: Sequence[OccupancyGrid], xy: np.ndarray, max_dist: float) -> np.ndarray | None:
    """Ruling 16a: the centre of the cell free in every grid nearest ``xy``, or ``None`` when it is further than
    ``max_dist`` (the grids share one frame)."""
    occ = np.zeros(grids[0].shape, dtype=bool)
    for g in grids:
        occ |= g.occupied
    found = _nearest_cell(np.argwhere(~occ), grids[0], xy)
    if found is None or found[1] > max_dist + 1e-9:
        return None
    return found[0]


def drive_endpoints(
    grids: Sequence[OccupancyGrid], site_xy: np.ndarray, seed: int
) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """The 24 candidates of ``drive_candidates`` with snapped endpoints (ruling 16a); ``None`` marks a candidate
    rejected at step 1 (a snap moved an endpoint by more than ``d / 2``, or start and goal share a cell)."""
    out: list[tuple[np.ndarray, np.ndarray] | None] = []
    for i, (s0, g0) in enumerate(drive_candidates(site_xy, seed)):
        d = DRIVE_DISTANCES_M[i // DRIVE_ANGLES]
        start, goal = snap_endpoint(grids, s0, d / 2), snap_endpoint(grids, g0, d / 2)
        if start is None or goal is None or grids[0].world_to_cell(start) == grids[0].world_to_cell(goal):
            out.append(None)
        else:
            out.append((start, goal))
    return out


def drive_candidates(site_xy: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """24 ``(start, goal)`` pairs through ``site_xy``: distance-major, then angle from ``k = seed mod 8``."""
    s = np.asarray(site_xy, dtype=np.float64)[:2]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for d in DRIVE_DISTANCES_M:
        for j in range(DRIVE_ANGLES):
            k = (seed + j) % DRIVE_ANGLES
            th = math.radians(k * 180.0 / DRIVE_ANGLES)
            u = np.array([math.cos(th), math.sin(th)])
            out.append((s - d * u, s + d * u))
    return out


def drive_camera(
    before: SceneProgram,
    after: SceneProgram,
    site: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    radius: float,
    height: float,
    cfg: ClipConfig,
) -> Camera | None:
    """One fixed camera at the orbit radius beside the route, looking at the site; ``None`` after 8 tries.

    The eye stands on cells free in both eye-height grids (``edit_camera_grids``); an eye with no free cell on its
    walk toward the site is not used."""
    gb, ga = edit_camera_grids(before, after, height)
    target = np.array([float(site[0]), float(site[1]), float(site[2]) if len(site) > 2 else 0.0])
    route = np.asarray(goal, dtype=np.float64)[:2] - np.asarray(start, dtype=np.float64)[:2]
    base = math.atan2(route[1], route[0])
    for deg in DRIVE_CAMERA_ANGLES_DEG[:CAMERA_TRIES]:
        th = base + math.radians(deg)
        eye0 = np.array([target[0] + radius * math.cos(th), target[1] + radius * math.sin(th), height])
        eye = free_eye(gb, eye0, target, fallback=False)
        if eye is not None and gb.is_free(eye[:2]) and ga.is_free(eye[:2]):
            return fixed_camera(eye, target, cfg.image_w, cfg.image_h, cfg.fov_x_deg, name="drive")
    return None


def _dist_to_convex(p: np.ndarray, hull: np.ndarray) -> float:
    """0 inside a counter-clockwise convex polygon, else the distance to its boundary."""
    n = len(hull)
    inside = True
    best = math.inf
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        if e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]) < 0:
            inside = False
        t = float(np.clip(np.dot(p - a, e) / max(float(np.dot(e, e)), 1e-18), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * e))))
    return 0.0 if inside else best


def crosses(robot_base: np.ndarray, obj: SceneObject, radius: float) -> np.ndarray:
    """Frame indices whose ``robot_base`` xy lies in the xy convex hull of ``obj``'s corners inflated by ``radius``."""
    hull = _hull(obj.corners()[:, :2])
    xy = np.asarray(robot_base, dtype=np.float64)[:, :2]
    hit = [i for i, p in enumerate(xy) if _dist_to_convex(p, hull) <= radius + 1e-9]
    return np.asarray(hit, dtype=np.int64)


def _one_hot(object_ids: torch.Tensor, ids: list[int]) -> torch.Tensor:
    cols = torch.zeros(len(object_ids), len(ids), dtype=torch.float32, device=object_ids.device)
    for k, oid in enumerate(ids):
        cols[:, k] = (object_ids == oid).float()
    return cols


def render_views(
    program: SceneProgram,
    splats: GaussianSet,
    cams: list[Camera],
    renderer: SplatRenderer,
    *,
    background: np.ndarray | None = None,
) -> ViewStack:
    """RGB, label map (``[-1, *program ids]`` one-hot render, ``min_alpha`` 0.2) and alpha per camera."""
    ids = [-1, *sorted(o.id for o in program.objects)]
    onehot = _one_hot(splats.object_ids, ids)
    rgbs, segs, alphas = [], [], []
    for cam in cams:
        r = renderer.render(splats, cam, background=background)
        s = renderer.render(splats, cam, colors=onehot)
        rgbs.append(np.asarray(r.rgb, dtype=np.float32))
        alphas.append(np.asarray(r.alpha, dtype=np.float32))
        segs.append(seg_from_channels(s.rgb, ids, s.alpha, MASK_MIN_ALPHA).astype(np.int32))
    if not cams:
        empty = np.zeros((0, 0, 0), np.float32)
        return ViewStack(np.zeros((0, 0, 0, 3), np.float32), empty.astype(np.int32), empty)
    return ViewStack(np.stack(rgbs), np.stack(segs), np.stack(alphas))


def _mask_ids(program: SceneProgram, ids: dict[str, list[int]]) -> set[int]:
    """Edited IDs (ruling 11): moved, removed, created and, in an edited program, the roots of created survivors."""
    e = {*ids.get("moved", []), *ids.get("removed", []), *ids.get("created", [])}
    edit = program.meta.get("edit")
    if isinstance(edit, dict):
        for oid, rec in edit.get("created", {}).items():
            e.add(int(oid))
            if rec.get("from") is not None:
                e.add(int(rec["from"]))
            if rec.get("root") is not None:
                e.add(int(rec["root"]))
    return e


def proxy_masks(
    program: SceneProgram, ids: dict[str, list[int]], cams: list[Camera], renderer: SplatRenderer, spacing: float
) -> np.ndarray:
    """(V, H, W) bool: pixels where the proxy geometry of the edited objects of ``program`` shows (undilated)."""
    g = program_to_gaussians(program, spacing, mode="proxy", textured=False, seed=0)
    edited = _mask_ids(program, ids)
    hit = torch.zeros(len(g), dtype=torch.bool)
    for oid in edited:
        hit |= g.object_ids == oid
    h = hit.float()
    cols = torch.stack([1.0 - h, h, torch.zeros_like(h)], 1)
    dev = getattr(renderer, "device", None)
    if isinstance(dev, torch.device):
        cols = cols.to(dev)
    out = []
    for cam in cams:
        r = renderer.render(g, cam, colors=cols)
        out.append(seg_from_channels(np.asarray(r.rgb)[..., :2], [-1, 1], r.alpha, MASK_MIN_ALPHA) == 1)
    if not out:
        return np.zeros((0, 0, 0), dtype=bool)
    return np.stack(out)


def reorder_rows_last(splats: GaussianSet, oid: int) -> GaussianSet:
    """The same Gaussians with ``oid``'s rows moved to the end of every tensor (relative order kept)."""
    sel = splats.object_ids == oid
    order = torch.cat([torch.nonzero(~sel).squeeze(1), torch.nonzero(sel).squeeze(1)])
    out = splats.subset(order)
    out.meta = dict(splats.meta)
    return out
