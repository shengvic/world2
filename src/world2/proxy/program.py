"""scene_program.json v1 — the contract between proxy, sim, render and eval (ADR-001, ADR-007).

Units are metres, the world is z-up with the floor at z=0, quaternions are ``wxyz``.
``to_mundo_geometry()`` exports Mundo's project-page format (axis-aligned boxes with 8 vertices,
12 triangles, ``layer``/``category``/``color``) for side-by-side comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from world2.common.io import load_json, save_json, sha256_json
from world2.common.se3 import quat_from_yaw, quat_normalize, quat_to_rotmat, yaw_from_quat

Mobility = Literal["static", "dynamic", "articulated"]


class Pose(BaseModel):
    pos: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    quat: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])

    @field_validator("pos")
    @classmethod
    def _pos3(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("pos must have 3 entries")
        return [float(x) for x in v]

    @field_validator("quat")
    @classmethod
    def _quat4(cls, v: list[float]) -> list[float]:
        if len(v) != 4:
            raise ValueError("quat must have 4 entries (wxyz)")
        return [float(x) for x in quat_normalize(np.asarray(v, dtype=np.float64))]

    @property
    def yaw(self) -> float:
        return yaw_from_quat(np.asarray(self.quat))

    @classmethod
    def from_yaw(cls, pos: list[float] | np.ndarray, yaw: float) -> Pose:
        return cls(pos=[float(x) for x in pos], quat=[float(x) for x in quat_from_yaw(yaw)])

    def matrix(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = quat_to_rotmat(np.asarray(self.quat))
        T[:3, 3] = self.pos
        return T


class BoxShape(BaseModel):
    type: Literal["box"] = "box"
    size: list[float]  # full extents (sx, sy, sz)

    @field_validator("size")
    @classmethod
    def _size3(cls, v: list[float]) -> list[float]:
        if len(v) != 3 or any(x <= 0 for x in v):
            raise ValueError("size must be 3 positive extents")
        return [float(x) for x in v]


class MeshShape(BaseModel):
    type: Literal["mesh"] = "mesh"
    visual: str  # path relative to the program file
    collision: list[str] = Field(default_factory=list)  # convex pieces
    size: list[float]  # bounding box extents, used wherever a box proxy is needed


class Joint(BaseModel):
    type: Literal["slide", "hinge"]
    axis: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])
    range: list[float] = Field(default_factory=lambda: [0.0, 0.5])
    damping: float = 1.0


class SceneObject(BaseModel):
    id: int
    name: str
    cls: str
    shape: BoxShape | MeshShape = Field(discriminator="type")
    pose: Pose = Field(default_factory=Pose)
    mass: float = 1.0
    friction: list[float] = Field(default_factory=lambda: [1.0, 0.005, 0.0001])
    mobility: Mobility = "static"
    joint: Joint | None = None
    color: list[float] = Field(default_factory=lambda: [0.8, 0.8, 0.8])
    confidence: float = 1.0
    source: str = "auto"
    layer: str = "objects"  # objects | door | window (Mundo layers for architecture live in Room)
    # how `cls` was decided (ADR-015): "segmenter" (a labelled mask), "prior" (none: `object`),
    # "clip" (the naming pass) or "manual"; cls_confidence = the namer's probability for `cls`
    cls_source: str = "prior"
    cls_confidence: float | None = None

    @field_validator("friction")
    @classmethod
    def _fric3(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("friction must be [slide, spin, roll]")
        return [float(x) for x in v]

    @model_validator(mode="after")
    def _joint_matches(self) -> SceneObject:
        if self.mobility == "articulated" and self.joint is None:
            raise ValueError("articulated objects need a joint")
        return self

    def bbox_size(self) -> list[float]:
        return list(self.shape.size)

    def corners(self) -> np.ndarray:
        """(8,3) world-space corners of the (yaw-rotated) box."""
        return box_corners(np.asarray(self.bbox_size()), np.asarray(self.pose.pos), np.asarray(self.pose.quat))


class Wall(BaseModel):
    p0: list[float]
    p1: list[float]
    height: float = 2.8
    thickness: float = 0.1


class Room(BaseModel):
    """Architecture. ``room``: floor polygon, walls and a ceiling (indoor). ``open``: floor polygon
    only — ``walls`` is empty and ``ceiling_height`` ``None`` (outdoor ground, ADR-009); every
    consumer (MJCF, occupancy, Mundo export, proxy Gaussians) treats an empty wall list and a
    missing ceiling as "nothing there", so the schema stays version 1."""

    floor_polygon: list[list[float]] = Field(default_factory=list)  # (x, y) ccw, convex
    walls: list[Wall] = Field(default_factory=list)
    ceiling_height: float | None = None
    floor_thickness: float = 0.12
    layout: Literal["room", "open"] = "room"

    @classmethod
    def open_ground(cls, floor_polygon: list[list[float]]) -> Room:
        return cls(floor_polygon=floor_polygon, walls=[], ceiling_height=None, layout="open")

    @classmethod
    def rectangle(
        cls, xmin: float, xmax: float, ymin: float, ymax: float, height: float = 2.8, thickness: float = 0.1
    ) -> Room:
        poly = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]
        walls = [
            Wall(p0=[xmin, ymin], p1=[xmax, ymin], height=height, thickness=thickness),
            Wall(p0=[xmax, ymin], p1=[xmax, ymax], height=height, thickness=thickness),
            Wall(p0=[xmax, ymax], p1=[xmin, ymax], height=height, thickness=thickness),
            Wall(p0=[xmin, ymax], p1=[xmin, ymin], height=height, thickness=thickness),
        ]
        return cls(floor_polygon=poly, walls=walls, ceiling_height=height)

    def bounds(self) -> tuple[float, float, float, float]:
        if not self.floor_polygon:
            return (-5.0, 5.0, -5.0, 5.0)
        xs = [p[0] for p in self.floor_polygon]
        ys = [p[1] for p in self.floor_polygon]
        return (min(xs), max(xs), min(ys), max(ys))


class RobotSpec(BaseModel):
    name: str = "robot"
    model: str = "builtin:diffdrive"  # or menagerie:<name>
    pose: Pose = Field(default_factory=Pose)
    radius: float = 0.3  # footprint radius used by the occupancy grid
    camera_height: float = 0.6


class SceneProgram(BaseModel):
    version: int = 1
    units: Literal["m"] = "m"
    up: Literal["z"] = "z"
    name: str = "scene"
    world_T_recon: list[list[float]] = Field(default_factory=lambda: np.eye(4).tolist())
    room: Room = Field(default_factory=Room)
    objects: list[SceneObject] = Field(default_factory=list)
    robots: list[RobotSpec] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_ids(self) -> SceneProgram:
        ids = [o.id for o in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("object ids must be unique")
        if any(i < 0 for i in ids):
            raise ValueError("object ids must be >= 0 (-1 is background)")
        return self

    # ---- access --------------------------------------------------------------------------
    def object_by_id(self, object_id: int) -> SceneObject:
        for o in self.objects:
            if o.id == object_id:
                return o
        raise KeyError(object_id)

    def object_by_name(self, name: str) -> SceneObject:
        for o in self.objects:
            if o.name == name:
                return o
        raise KeyError(name)

    def dynamic_objects(self) -> list[SceneObject]:
        return [o for o in self.objects if o.mobility != "static"]

    def bounds(self) -> tuple[float, float, float, float]:
        return self.room.bounds()

    # ---- IO ------------------------------------------------------------------------------
    def save(self, path: Path | str) -> None:
        save_json(path, self.model_dump(mode="json"))

    @classmethod
    def load(cls, path: Path | str) -> SceneProgram:
        return cls.model_validate(load_json(path))

    def sha(self) -> str:
        return sha256_json(self.model_dump(mode="json"))

    def copy_with(self, **changes: Any) -> SceneProgram:
        return self.model_copy(update=changes, deep=True)

    # ---- Mundo export --------------------------------------------------------------------
    def to_mundo_geometry(self) -> list[dict[str, Any]]:
        """Mundo project-page geometry: boxes (8 vertices / 12 faces) + floor/wall/ceiling surfaces."""
        from world2.render.palette import category_color, layer_color

        out: list[dict[str, Any]] = []
        for o in self.objects:
            verts = o.corners()
            out.append(
                {
                    "name": f"{o.name}/box",
                    "object_id": o.name,
                    "part_id": "box",
                    "label": o.name,
                    "category": o.cls,
                    "semantic_id": o.cls,
                    "semantic_label": o.cls,
                    "parent_id": None,
                    "layer": "objects",
                    "visible": True,
                    "vertices": verts.tolist(),
                    "faces": _BOX_FACES,
                    "color": list(category_color(o.cls)),
                    "opacity": 1.0,
                }
            )
        if self.room.floor_polygon:
            poly = np.asarray(self.room.floor_polygon, dtype=np.float64)
            out.append(
                _surface("architecture_0_floor", "floor", poly, 0.0, -self.room.floor_thickness, layer_color("floor"))
            )
            if self.room.ceiling_height:
                h = self.room.ceiling_height
                out.append(_surface("architecture_0_ceiling", "ceiling", poly, h, h + 0.05, layer_color("ceiling")))
        for i, w in enumerate(self.room.walls):
            p0, p1 = np.asarray(w.p0), np.asarray(w.p1)
            d = p1 - p0
            n = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * (w.thickness / 2)
            quad = np.array([p0 + n, p1 + n, p1 - n, p0 - n])
            out.append(_surface(f"architecture_wall_0_{i}_0", "wall", quad, 0.0, w.height, layer_color("wall")))
        return out


_BOX_FACES = [
    [0, 1, 2],
    [0, 2, 3],
    [4, 6, 5],
    [4, 7, 6],
    [0, 4, 5],
    [0, 5, 1],
    [1, 5, 6],
    [1, 6, 2],
    [2, 6, 7],
    [2, 7, 3],
    [3, 7, 4],
    [3, 4, 0],
]


def box_corners(size: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    h = np.asarray(size, dtype=np.float64) / 2
    local = (
        np.array(
            [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
            dtype=np.float64,
        )
        * h
    )
    R = quat_to_rotmat(np.asarray(quat))
    return local @ R.T + np.asarray(pos, dtype=np.float64)


def _surface(
    name: str, layer: str, poly_xy: np.ndarray, z0: float, z1: float, color: tuple[float, float, float]
) -> dict[str, Any]:
    n = poly_xy.shape[0]
    top = np.concatenate([poly_xy, np.full((n, 1), max(z0, z1))], 1)
    bot = np.concatenate([poly_xy, np.full((n, 1), min(z0, z1))], 1)
    verts = np.concatenate([bot, top]).tolist()
    faces: list[list[int]] = []
    for k in range(1, n - 1):  # fan triangulation (convex polygons)
        faces.append([0, k, k + 1])
        faces.append([n, n + k + 1, n + k])
    for k in range(n):  # sides
        a, b = k, (k + 1) % n
        faces.append([a, b, n + b])
        faces.append([a, n + b, n + a])
    return {
        "name": f"{name}/surface",
        "object_id": name,
        "part_id": "surface",
        "label": layer,
        "category": layer,
        "semantic_id": layer,
        "semantic_label": layer,
        "parent_id": None,
        "layer": layer,
        "visible": True,
        "vertices": verts,
        "faces": faces,
        "color": list(color),
        "opacity": 1.0,
    }
