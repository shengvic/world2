"""2D occupancy grid from a SceneProgram (walls + object footprints), inflated by the robot radius."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from world2.common.io import load_npz, save_npz
from world2.proxy.program import SceneProgram, box_corners


@dataclass
class OccupancyGrid:
    origin: np.ndarray  # world xy of cell (0, 0) corner
    resolution: float
    occupied: np.ndarray  # (rows, cols) bool

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.occupied.shape[0]), int(self.occupied.shape[1])

    def world_to_cell(self, xy: np.ndarray) -> tuple[int, int]:
        c = int(np.floor((xy[0] - self.origin[0]) / self.resolution))
        r = int(np.floor((xy[1] - self.origin[1]) / self.resolution))
        return r, c

    def cell_to_world(self, rc: tuple[int, int]) -> np.ndarray:
        r, c = rc
        return np.array([self.origin[0] + (c + 0.5) * self.resolution, self.origin[1] + (r + 0.5) * self.resolution])

    def in_bounds(self, rc: tuple[int, int]) -> bool:
        r, c = rc
        return 0 <= r < self.occupied.shape[0] and 0 <= c < self.occupied.shape[1]

    def is_free(self, xy: np.ndarray) -> bool:
        rc = self.world_to_cell(np.asarray(xy))
        return self.in_bounds(rc) and not bool(self.occupied[rc])

    def free_cells(self) -> np.ndarray:
        return np.argwhere(~self.occupied)

    def inflated(self, radius: float) -> OccupancyGrid:
        k = int(np.ceil(radius / self.resolution))
        if k <= 0:
            return OccupancyGrid(self.origin.copy(), self.resolution, self.occupied.copy())
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        occ = cv2.dilate(self.occupied.astype(np.uint8), kernel) > 0
        return OccupancyGrid(self.origin.copy(), self.resolution, occ)

    def save(self, path: str) -> None:
        save_npz(path, origin=self.origin, resolution=np.array([self.resolution]), occupied=self.occupied)

    @classmethod
    def load(cls, path: str) -> OccupancyGrid:
        d = load_npz(path)
        return cls(d["origin"], float(d["resolution"][0]), d["occupied"].astype(bool))


def grid_frame(program: SceneProgram, resolution: float = 0.1, margin: float = 0.5) -> tuple[np.ndarray, int, int]:
    """``(origin, rows, cols)`` shared by every grid built over ``program`` at this resolution."""
    xmin, xmax, ymin, ymax = program.bounds()
    origin = np.array([xmin - margin, ymin - margin])
    cols = int(np.ceil((xmax - xmin + 2 * margin) / resolution))
    rows = int(np.ceil((ymax - ymin + 2 * margin) / resolution))
    return origin, rows, cols


DEFAULT_COVERAGE_MIN_FRAC = 0.1


def coverage_cut(cfg: Mapping[str, Any]) -> float:
    """The coverage cut (``coverage_grid``'s ``min_frac``) a stage config asks for. ``coverage_min_frac`` absent or
    null is the default, in every stage that reads it (rollouts, planning, blocked motion)."""
    value = cfg.get("coverage_min_frac")
    return DEFAULT_COVERAGE_MIN_FRAC if value is None else float(value)


def coverage_grid(
    program: SceneProgram,
    points: np.ndarray,
    resolution: float = 0.1,
    cell: float = 0.2,
    smooth: float = 1.0,
    min_frac: float = 0.1,
    z_range: tuple[float, float] = (-0.2, 3.0),
    margin: float = 0.5,
) -> OccupancyGrid:
    """Floor cells the capture did not cover, from the density of reconstructed Gaussians above
    them. The per-``cell`` column counts are box-smoothed over ``smooth`` metres (single floor cells
    hold few Gaussians even in well-seen areas) and a cell is *blocked* where the smoothed density is
    below ``min_frac`` × its 90th percentile. Robots and cameras stay out of such regions because the
    splat renders garbage there (mipnerf360_room: the hallway behind the doorway holds 1–10 % of the
    main room's density; rollouts spawned there gave blurred frames)."""
    origin, rows, cols = grid_frame(program, resolution, margin)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[(pts[:, 2] > z_range[0]) & (pts[:, 2] < z_range[1])]
    k = max(1, int(round(cell / resolution)))
    crow, ccol = int(np.ceil(rows / k)), int(np.ceil(cols / k))
    c = np.floor((pts[:, 0] - origin[0]) / (k * resolution)).astype(np.int64)
    r = np.floor((pts[:, 1] - origin[1]) / (k * resolution)).astype(np.int64)
    ok = (c >= 0) & (c < ccol) & (r >= 0) & (r < crow)
    hist = np.zeros((crow, ccol), dtype=np.float32)
    np.add.at(hist, (r[ok], c[ok]), 1)
    w = max(1, int(round(smooth / (k * resolution))))
    dens = cv2.blur(hist, (w, w), borderType=cv2.BORDER_REPLICATE) if w > 1 else hist
    nonzero = dens[dens > 0]
    thresh = min_frac * float(np.percentile(nonzero, 90)) if nonzero.size else 0.0
    blocked_coarse = dens < max(thresh, 1e-6)
    blocked = np.repeat(np.repeat(blocked_coarse, k, axis=0), k, axis=1)[:rows, :cols]
    return OccupancyGrid(origin, resolution, blocked)


def occupancy_from_program(
    program: SceneProgram,
    resolution: float = 0.1,
    inflate: float = 0.0,
    include_dynamic: bool = True,
    margin: float = 0.5,
    blocked: OccupancyGrid | None = None,
    *,
    z_band: tuple[float, float] | None = None,
    always: Collection[int] = (),
) -> OccupancyGrid:
    """Walls + object footprints (+ ``blocked``: extra cells on the same frame, e.g. ``coverage_grid``).

    ``z_band``: count an object only when its world z range (its 8 box corners) meets ``[lo, hi]``, or
    when its id is in ``always``; ``None`` counts every object. Walls and ``blocked`` are never filtered."""
    origin, rows, cols = grid_frame(program, resolution, margin)
    occ = np.ones((rows, cols), dtype=np.uint8)  # outside the floor polygon is occupied

    def to_px(pts: np.ndarray) -> np.ndarray:
        return np.round((pts - origin) / resolution).astype(np.int32).reshape(-1, 1, 2)

    if program.room.floor_polygon:
        cv2.fillPoly(occ, [to_px(np.asarray(program.room.floor_polygon, dtype=np.float64))], 0)
    else:
        occ[:] = 0
    for w in program.room.walls:
        p0, p1 = np.asarray(w.p0), np.asarray(w.p1)
        d = p1 - p0
        n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * (w.thickness / 2 + resolution / 2)
        quad = np.array([p0 + n, p1 + n, p1 - n, p0 - n])
        cv2.fillPoly(occ, [to_px(quad)], 1)
    for o in program.objects:
        if o.mobility != "static" and not include_dynamic:
            continue
        box = box_corners(np.asarray(o.bbox_size()), np.asarray(o.pose.pos), np.asarray(o.pose.quat))
        if z_band is not None and o.id not in always:
            zs = box[:, 2]
            if float(zs.max()) < z_band[0] or float(zs.min()) > z_band[1]:
                continue
        cv2.fillPoly(occ, [to_px(box[:4, :2])], 1)
    if blocked is not None:
        if blocked.occupied.shape != occ.shape or not np.allclose(blocked.origin, origin):
            raise ValueError("blocked grid must share the program's grid frame (see grid_frame)")
        occ |= blocked.occupied.astype(np.uint8)
    grid = OccupancyGrid(origin, resolution, occ > 0)
    return grid.inflated(inflate) if inflate > 0 else grid
