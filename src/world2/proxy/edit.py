"""Object edits on a scene program: the edit file ``world2.edits/1``, ``apply_edits`` and placement (S3, ADR-029).

An edit file is an ordered list of ``move`` / ``remove`` / ``duplicate`` / ``add`` / ``set`` operations bound to the
``SceneProgram.sha()`` of the program it was written against. ``apply_edits`` is pure: it returns a new
program (schema version 1) whose ``meta.edit`` records the lineage that ``edit_splats`` reads; new IDs
never reuse a retired ID (``meta.edit.max_id``). ``placement_report`` describes, from oriented boxes
alone, whether each edited object overlaps another object or a wall (15-axis SAT), stays inside the
floor polygon and under the ceiling, and is supported; it never changes the program.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from world2.common.io import sha256_json
from world2.common.se3 import quat_from_yaw, quat_multiply
from world2.proxy.program import BoxShape, Pose, SceneObject, SceneProgram, Wall

EDITS_SCHEMA = "world2.edits/1"
OVERLAP_TOL_M = 0.005  # [estimate]
SUPPORT_TOL_M = 0.02
CEILING_TOL_M = 0.005
LEVEL_TOL_RAD = 1e-6
TILTED_NEEDS_FLOOR = "tilted_object_needs_floor"


class EditError(ValueError):
    """An edit file that cannot be applied; the message names the op, the ID or the field."""


# ---- the edit file ------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BoxSpec(_Strict):
    type: Literal["box"]
    size: list[float]

    @field_validator("size")
    @classmethod
    def _size3(cls, v: list[float]) -> list[float]:
        if len(v) != 3 or any(x <= 0 for x in v):
            raise ValueError("size must be 3 positive extents")
        return [float(x) for x in v]

    def to_shape(self) -> BoxShape:
        return BoxShape(size=list(self.size))


class PoseSpec(_Strict):
    pos: list[float]
    yaw_deg: float | None = None
    quat: list[float] | None = None


class DeltaSpec(_Strict):
    dpos: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    dyaw_deg: float = 0.0


class MoveOp(_Strict):
    op: Literal["move"]
    id: int
    to: PoseSpec | None = None
    by: DeltaSpec | None = None


class RemoveOp(_Strict):
    op: Literal["remove"]
    id: int


class DuplicateOp(_Strict):
    op: Literal["duplicate"]
    id: int
    to: PoseSpec | None = None
    by: DeltaSpec | None = None
    name: str | None = None


class AddObject(_Strict):
    name: str
    cls: str
    shape: BoxSpec
    pose: PoseSpec
    mobility: Literal["static", "dynamic"] = "dynamic"
    mass: float = Field(default=1.0, gt=0)
    friction: list[float] | None = None


class AddOp(_Strict):
    op: Literal["add"]
    object: AddObject


class SetOp(_Strict):
    """Change named fields of one object (S3-R10). The splat is untouched; ``color`` is a program field only."""

    op: Literal["set"]
    id: int
    name: str | None = None
    cls: str | None = None
    mobility: Literal["static", "dynamic"] | None = None
    mass: float | None = Field(default=None, gt=0)
    color: list[float] | None = None

    @field_validator("color")
    @classmethod
    def _color3(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and (len(v) != 3 or any(not 0.0 <= x <= 1.0 for x in v)):
            raise ValueError("color must be 3 numbers in [0, 1]")
        return v

    def fields(self) -> list[str]:
        """The names this op sets, in declaration order."""
        return [k for k in ("name", "cls", "mobility", "mass", "color") if getattr(self, k) is not None]


EditOp = Annotated[MoveOp | RemoveOp | DuplicateOp | AddOp | SetOp, Field(discriminator="op")]


class EditFile(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["world2.edits/1"] = Field(alias="schema")
    scene: str
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    base_program_sha: str = Field(pattern=r"^[0-9a-f]{64}$")
    ops: list[EditOp] = Field(min_length=1)

    @classmethod
    def load(cls, path: Path) -> EditFile:
        path = Path(path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise EditError(f"{path}: not valid JSON: {e}") from e
        _reject_mesh_adds(raw)
        try:
            return cls.model_validate(raw)
        except ValidationError as e:
            msgs = "; ".join(f"{'.'.join(str(x) for x in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors())
            raise EditError(f"{path}: {msgs}") from e

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.model_dump(mode="json", by_alias=True), sort_keys=True, indent=2)
        path.write_text(text + "\n", encoding="utf-8")

    def sha(self) -> str:
        return sha256_json(self.model_dump(mode="json", by_alias=True))


def _reject_mesh_adds(raw: Any) -> None:
    """Ruling 8: ``add`` takes path-free primitives only. Checked on the raw file, where a mesh shape is visible."""
    ops = raw.get("ops") if isinstance(raw, dict) else None
    if not isinstance(ops, list):
        return
    for i, op in enumerate(ops):
        obj = op.get("object") if isinstance(op, dict) and op.get("op") == "add" else None
        shape = obj.get("shape") if isinstance(obj, dict) else None
        if isinstance(shape, dict) and shape.get("type") == "mesh":
            raise EditError(
                f"op {i} add: mesh shapes need file paths; an edit file carries none (path-free primitives only)"
            )


# ---- apply_edits --------------------------------------------------------------------------------


@dataclass
class _Plan:
    new_ids: dict[int, int]  # op index -> new ID (duplicate / add)
    ops: list[dict[str, Any]]
    created: dict[str, dict[str, int | None]]
    transient: list[int]
    max_id: int


def _check_pose_spec(pre: str, field: str, spec: PoseSpec, n_pos: tuple[int, ...]) -> None:
    if len(spec.pos) not in n_pos:
        want = " or ".join(str(n) for n in n_pos)
        raise EditError(f"{pre} {field}.pos must have {want} numbers, got {len(spec.pos)}")
    if spec.yaw_deg is not None and spec.quat is not None:
        raise EditError(f"{pre} {field} gives both yaw_deg and quat; give at most one")
    if spec.quat is not None:
        if len(spec.quat) != 4:
            raise EditError(f"{pre} {field}.quat must have 4 numbers (wxyz), got {len(spec.quat)}")
        norm = float(np.linalg.norm(spec.quat))
        if not 0.99 <= norm <= 1.01:
            raise EditError(f"{pre} {field}.quat norm {norm:.6g} is outside [0.99, 1.01]")


def _check_to_by(pre: str, to: PoseSpec | None, by: DeltaSpec | None) -> None:
    if (to is None) == (by is None):
        raise EditError(f"{pre} give exactly one of 'to' and 'by'")
    if to is not None:
        _check_pose_spec(pre, "to", to, (2, 3))
    if by is not None and len(by.dpos) not in (2, 3):
        raise EditError(f"{pre} by.dpos must have 2 or 3 numbers, got {len(by.dpos)}")


def _plan(program: SceneProgram, edits: EditFile) -> _Plan:
    """The lineage pass (ruling 6): replay the ops on ``id -> (from, root)`` with every per-op check."""
    mobility = {o.id: o.mobility for o in program.objects}
    alive = set(mobility)
    retired: set[int] = set()
    lineage_map: dict[int, tuple[int | None, int | None]] = {}  # created ID -> (from, root)
    prior = program.meta.get("edit", {}).get("max_id") if isinstance(program.meta.get("edit"), dict) else None
    last = max([*alive, *([int(prior)] if isinstance(prior, int) else [])], default=-1)
    new_ids: dict[int, int] = {}
    records: list[dict[str, Any]] = []

    def check_id(pre: str, oid: int) -> None:
        if oid in retired:
            raise EditError(f"{pre} ID {oid} was removed earlier in this file")
        if oid not in alive:
            raise EditError(f"{pre} unknown ID {oid}")

    for i, op in enumerate(edits.ops):
        pre = f"op {i} {op.op}:"
        rec: dict[str, Any] = {"index": i, "kind": op.op, "id": None, "new_id": None}
        if isinstance(op, MoveOp):
            check_id(pre, op.id)
            if mobility[op.id] == "articulated":
                raise EditError(f"{pre} ID {op.id} is articulated; articulated objects cannot be moved")
            _check_to_by(pre, op.to, op.by)
            rec["id"] = op.id
        elif isinstance(op, RemoveOp):
            check_id(pre, op.id)
            alive.discard(op.id)
            retired.add(op.id)
            rec["id"] = op.id
        elif isinstance(op, SetOp):
            check_id(pre, op.id)
            if not op.fields():
                raise EditError(f"{pre} nothing to set")
            if op.mobility is not None:
                if mobility[op.id] == "articulated":
                    raise EditError(f"{pre} ID {op.id} is articulated; its mobility cannot be set")
                mobility[op.id] = op.mobility
            rec["id"], rec["fields"] = op.id, op.fields()
        elif isinstance(op, DuplicateOp):
            check_id(pre, op.id)
            _check_to_by(pre, op.to, op.by)
            last += 1
            root = lineage_map[op.id][1] if op.id in lineage_map else op.id
            lineage_map[last] = (op.id, root)
            mobility[last] = mobility[op.id]
            alive.add(last)
            rec["id"], rec["new_id"] = op.id, last
            new_ids[i] = last
        else:
            _check_pose_spec(pre, "object.pose", op.object.pose, (3,))
            if op.object.friction is not None and len(op.object.friction) != 3:
                raise EditError(f"{pre} object.friction must have 3 numbers [slide, spin, roll]")
            last += 1
            lineage_map[last] = (None, None)
            mobility[last] = op.object.mobility
            alive.add(last)
            rec["new_id"] = last
            new_ids[i] = last
        records.append(rec)

    created = {str(k): {"from": f, "root": r} for k, (f, r) in sorted(lineage_map.items()) if k in alive}
    transient = sorted(k for k in lineage_map if k not in alive)
    return _Plan(new_ids=new_ids, ops=records, created=created, transient=transient, max_id=last)


def _pose_to(old: Pose, spec: PoseSpec) -> Pose:
    pos = [*spec.pos, old.pos[2]] if len(spec.pos) == 2 else list(spec.pos)
    if spec.yaw_deg is not None:
        quat = [float(x) for x in quat_from_yaw(np.deg2rad(spec.yaw_deg))]
    elif spec.quat is not None:
        quat = list(spec.quat)
    else:
        quat = list(old.quat)
    return Pose(pos=pos, quat=quat)


def _pose_by(old: Pose, delta: DeltaSpec) -> Pose:
    d = [*delta.dpos, 0.0] if len(delta.dpos) == 2 else list(delta.dpos)
    pos = [p + q for p, q in zip(old.pos, d, strict=True)]
    quat = quat_multiply(quat_from_yaw(np.deg2rad(delta.dyaw_deg)), np.asarray(old.quat))
    return Pose(pos=pos, quat=[float(x) for x in quat])


def _new_pose(old: Pose, to: PoseSpec | None, by: DeltaSpec | None) -> Pose:
    if to is not None:
        return _pose_to(old, to)
    assert by is not None  # _check_to_by guarantees exactly one
    return _pose_by(old, by)


def _add_pose(spec: PoseSpec) -> Pose:
    return _pose_to(Pose(), spec)


def apply_edits(program: SceneProgram, edits: EditFile) -> SceneProgram:
    """Apply ``edits`` to a copy of ``program``; the input is never mutated (S3-R2)."""
    sha = program.sha()
    if edits.base_program_sha != sha:
        raise EditError(
            f"base_program_sha {edits.base_program_sha} does not match the program {sha}: "
            "the edit was written against a different world"
        )
    if edits.scene != program.name:
        raise EditError(f"scene {edits.scene!r} does not match the program name {program.name!r}")
    plan = _plan(program, edits)

    out = program.copy_with()
    objects: dict[int, SceneObject] = {o.id: o for o in out.objects}
    order = [o.id for o in out.objects]
    for i, op in enumerate(edits.ops):
        if isinstance(op, MoveOp):
            objects[op.id].pose = _new_pose(objects[op.id].pose, op.to, op.by)
        elif isinstance(op, RemoveOp):
            del objects[op.id]
            order.remove(op.id)
        elif isinstance(op, SetOp):
            obj = objects[op.id]
            for field in op.fields():
                setattr(obj, field, getattr(op, field))
            if op.cls is not None:  # a class named by hand is a manual class (ADR-015)
                obj.cls_source, obj.cls_confidence = "manual", None
        elif isinstance(op, DuplicateOp):
            nid = plan.new_ids[i]
            src = objects[op.id]
            objects[nid] = src.model_copy(
                update={
                    "id": nid,
                    "name": op.name if op.name is not None else f"{src.name}_{nid}",
                    "pose": _new_pose(src.pose, op.to, op.by),
                    "source": "edit",
                    "confidence": 1.0,
                },
                deep=True,
            )
            order.append(nid)
        else:
            nid = plan.new_ids[i]
            spec = op.object
            extra: dict[str, Any] = {} if spec.friction is None else {"friction": list(spec.friction)}
            objects[nid] = SceneObject(
                id=nid,
                name=spec.name,
                cls=spec.cls,
                shape=spec.shape.to_shape(),
                pose=_add_pose(spec.pose),
                mass=spec.mass,
                mobility=spec.mobility,
                source="edit",
                confidence=1.0,
                cls_source="manual",
                **extra,
            )
            order.append(nid)
    out.objects = [objects[k] for k in order]
    if "cell_pitch_ids" in out.meta:
        # A synthetic addition has its own sampling grid. Duplicating a
        # reconstructed object instead preserves the source splat footprint.
        sampled = set(out.meta["cell_pitch_ids"])
        for key, origin in plan.created.items():
            if origin["root"] is None or origin["root"] in sampled:
                sampled.add(int(key))
        out.meta["cell_pitch_ids"] = sorted(sampled.intersection(objects))
    out.meta["edit"] = {
        "name": edits.name,
        "edits_sha": edits.sha(),
        "base_program_sha": sha,
        "max_id": plan.max_id,
        "ops": plan.ops,
        "created": plan.created,
        "transient": plan.transient,
    }
    return SceneProgram.model_validate(out.model_dump(mode="json"))


def lineage(after: SceneProgram) -> dict[str, Any]:
    """``created`` (survivors: ``{"<id>": {"from", "root"}}``) and ``transient`` of an edited program."""
    edit = after.meta.get("edit")
    if not isinstance(edit, dict) or "created" not in edit or "transient" not in edit:
        raise EditError(f"program {after.name!r} has no meta.edit lineage (not produced by apply_edits)")
    return {"created": {k: dict(v) for k, v in edit["created"].items()}, "transient": list(edit["transient"])}


def edited_ids(before: SceneProgram, after: SceneProgram) -> dict[str, list[int]]:
    b = {o.id: o for o in before.objects}
    a = {o.id: o for o in after.objects}
    both = sorted(set(b) & set(a))
    moved = [k for k in both if b[k].pose.model_dump() != a[k].pose.model_dump()]
    return {
        "moved": moved,
        "removed": sorted(set(b) - set(a)),
        "created": sorted(set(a) - set(b)),
        "untouched": [k for k in both if k not in moved],
    }


# ---- placement ----------------------------------------------------------------------------------

_SIGNS = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
    dtype=np.float64,
)


@dataclass(frozen=True)
class OBox:
    """Oriented box: centre ``c`` (3,), ``axes`` (3, 3) whose columns are the local axes, half-extents ``half``."""

    c: np.ndarray
    axes: np.ndarray
    half: np.ndarray

    def corners(self) -> np.ndarray:
        return self.c + (_SIGNS * self.half) @ self.axes.T

    def is_level(self) -> bool:
        z = self.axes[:, 2]
        return float(np.arctan2(np.hypot(z[0], z[1]), z[2])) <= LEVEL_TOL_RAD


def box_of(obj: SceneObject) -> OBox:
    T = obj.pose.matrix()
    return OBox(c=T[:3, 3].copy(), axes=T[:3, :3].copy(), half=np.asarray(obj.bbox_size(), dtype=np.float64) / 2)


def wall_box(w: Wall) -> OBox:
    p0, p1 = np.asarray(w.p0, dtype=np.float64), np.asarray(w.p1, dtype=np.float64)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    u = d / max(length, 1e-12)
    axes = np.array([[u[0], -u[1], 0.0], [u[1], u[0], 0.0], [0.0, 0.0, 1.0]])
    c = np.array([(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, w.height / 2])
    return OBox(c=c, axes=axes, half=np.array([length / 2, w.thickness / 2, w.height / 2]))


def overlap_depth(a: OBox, b: OBox) -> float:
    """Penetration depth of two oriented boxes by the 15-axis separating-axis test (0.0 when separated)."""
    candidates = [a.axes[:, i] for i in range(3)] + [b.axes[:, j] for j in range(3)]
    candidates += [np.cross(a.axes[:, i], b.axes[:, j]) for i in range(3) for j in range(3)]
    d = b.c - a.c
    depth = np.inf
    for axis in candidates:
        n = float(np.linalg.norm(axis))
        if n < 1e-9:
            continue
        L = axis / n
        o = float(a.half @ np.abs(a.axes.T @ L) + b.half @ np.abs(b.axes.T @ L) - abs(float(d @ L)))
        if o <= 0:
            return 0.0
        depth = min(depth, o)
    return float(depth)


def _hull(pts: np.ndarray) -> np.ndarray:
    """2-D convex hull (monotone chain), counter-clockwise."""
    p = sorted({(float(x), float(y)) for x, y in pts})
    if len(p) < 3:
        return np.asarray(p, dtype=np.float64)

    def half(seq: list[tuple[float, float]]) -> list[tuple[float, float]]:
        h: list[tuple[float, float]] = []
        for q in seq:
            while (
                len(h) >= 2
                and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0
            ):
                h.pop()
            h.append(q)
        return h

    lower, upper = half(p), half(p[::-1])
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _polygons_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """2-D SAT on the edge normals of two convex polygons; touching edges do not count."""
    for poly in (a, b):
        n = len(poly)
        for k in range(n):
            e = poly[(k + 1) % n] - poly[k]
            axis = np.array([-e[1], e[0]])
            if float(np.linalg.norm(axis)) < 1e-12:
                continue
            pa, pb = a @ axis, b @ axis
            if max(pa.min(), pb.min()) >= min(pa.max(), pb.max()):
                return False
    return True


def _inside_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """Even-odd test of one point. The placement report tests the four footprint corners only, which assumes a
    convex floor polygon: on a concave (for example L-shaped) floor a box with every corner inside can still
    cross the notch, and ``inside_floor`` then reads true."""
    inside = False
    n = len(poly)
    for k in range(n):
        x0, y0 = poly[k][0], poly[k][1]
        x1, y1 = poly[(k + 1) % n][0], poly[(k + 1) % n][1]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _object_report(program: SceneProgram, oid: int, boxes: dict[int, OBox], walls: list[OBox]) -> dict[str, Any]:
    box = boxes[oid]
    corners = box.corners()
    overlaps: list[dict[str, Any]] = []
    for k, other in boxes.items():
        if k != oid and (depth := overlap_depth(box, other)) > 0:
            overlaps.append({"with": f"object:{k}", "depth_m": depth})
    for i, wb in enumerate(walls):
        if (depth := overlap_depth(box, wb)) > 0:
            overlaps.append({"with": f"wall:{i}", "depth_m": depth})
    max_overlap = max((o["depth_m"] for o in overlaps), default=0.0)

    poly = program.room.floor_polygon
    inside = not poly or all(_inside_polygon(float(x), float(y), poly) for x, y in corners[:, :2])
    ceiling = program.room.ceiling_height
    below = ceiling is None or float(corners[:, 2].max()) <= ceiling + CEILING_TOL_M

    z_low = float(corners[:, 2].min())
    footprint = _hull(corners[:, :2])
    support_z, support = 0.0, "floor"
    for k, other in sorted(boxes.items()):
        if k == oid or not other.is_level():
            continue
        top = float(other.c[2] + other.half[2])
        if top > z_low + SUPPORT_TOL_M or top <= support_z:
            continue
        if _polygons_overlap(footprint, _hull(other.corners()[:, :2])):
            support_z, support = top, f"object:{k}"
    gap = z_low - support_z
    supported_by: str | None = support if abs(gap) <= SUPPORT_TOL_M else None
    reason: str | None = None
    if supported_by is not None and supported_by != "floor" and not box.is_level():
        supported_by, reason = None, TILTED_NEEDS_FLOOR
    possible = max_overlap <= OVERLAP_TOL_M and inside and below and supported_by is not None
    return {
        "overlaps": overlaps,
        "max_overlap_m": max_overlap,
        "inside_floor": bool(inside),
        "below_ceiling": bool(below),
        "supported_by": supported_by,
        "support_reason": reason,
        "gap_m": gap,
        "possible": bool(possible),
    }


def placement_report(program: SceneProgram, ids: Sequence[int]) -> dict[str, Any]:
    """Overlap, floor, ceiling and support of the objects ``ids``, from boxes alone (spec §5.2, ruling 10)."""
    boxes = {o.id: box_of(o) for o in program.objects}
    walls = [wall_box(w) for w in program.room.walls]
    objects: dict[str, Any] = {}
    for oid in ids:
        if oid not in boxes:
            raise EditError(f"placement: unknown ID {oid}")
        objects[str(oid)] = _object_report(program, oid, boxes, walls)
    return {
        "objects": objects,
        "possible": all(o["possible"] for o in objects.values()),
        "tolerances": {"overlap_m": OVERLAP_TOL_M, "support_m": SUPPORT_TOL_M, "ceiling_m": CEILING_TOL_M},
    }
