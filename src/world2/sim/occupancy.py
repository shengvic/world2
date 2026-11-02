"""2D occupancy grid from a SceneProgram (walls + object footprints), inflated by the robot radius."""

from __future__ import annotations

from dataclasses import dataclass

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


def occupancy_from_program(
    program: SceneProgram,
    resolution: float = 0.1,
    inflate: float = 0.0,
    include_dynamic: bool = True,
    margin: float = 0.5,
) -> OccupancyGrid:
    xmin, xmax, ymin, ymax = program.bounds()
    origin = np.array([xmin - margin, ymin - margin])
    cols = int(np.ceil((xmax - xmin + 2 * margin) / resolution))
    rows = int(np.ceil((ymax - ymin + 2 * margin) / resolution))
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
        corners = box_corners(np.asarray(o.bbox_size()), np.asarray(o.pose.pos), np.asarray(o.pose.quat))[:4, :2]
        cv2.fillPoly(occ, [to_px(corners)], 1)
    grid = OccupancyGrid(origin, resolution, occ > 0)
    return grid.inflated(inflate) if inflate > 0 else grid
