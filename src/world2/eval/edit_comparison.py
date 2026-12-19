"""Paired A* drives on independently settled edit worlds (FR-E8, S3-R13)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from world2.common.io import sha256_bytes, sha256_json
from world2.eval.edit_plan import drive_clearance, drive_grids
from world2.eval.navigation_baseline import execute_astar
from world2.proxy.edit import EditFile, apply_edits
from world2.proxy.program import Pose, SceneProgram
from world2.sim.occupancy import OccupancyGrid
from world2.sim.world import World

SETTLE_S = 2.0


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    id: str = Field(min_length=1)
    start: tuple[float, float]
    goal: tuple[float, float]
    yaw: float
    opening_width_m: float | None = Field(default=None, gt=0)


class EditRequests(BaseModel):
    """Frozen independently of the edit. Coordinates in metres, initial heading in radians."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_: Literal["world2.edit-requests/1"] = Field(alias="schema")
    base_program_sha: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    requests: tuple[Request, ...] = Field(min_length=1)

    @field_validator("requests")
    @classmethod
    def _unique_ids(cls, rows: tuple[Request, ...]) -> tuple[Request, ...]:
        if len({r.id for r in rows}) != len(rows):
            raise ValueError("duplicate request ID")
        return rows


@dataclass
class _Side:
    program: SceneProgram
    grid: OccupancyGrid
    evidence: dict[str, Any]


def _settled_side(program: SceneProgram) -> _Side:
    world = World.from_program(program)
    report = world.settle(SETTLE_S)
    # mj_step integrates qpos after the forward pass. Refresh body transforms
    # so the planning grid uses the final pose, including any object that fell.
    mujoco.mj_forward(world.model, world.data)
    settled = program.copy_with()
    for obj in settled.dynamic_objects():
        xyz, quat = world.object_pose(obj.id)
        obj.pose = Pose(pos=xyz.tolist(), quat=quat.tolist())
    grid, _ = drive_grids(settled, None, follow=False)
    return _Side(
        program,
        grid,
        {
            "program_sha": program.sha(),
            "settled_state_sha256": world.state_hash(),
            "settled_poses_sha256": sha256_json([o.pose.model_dump() for o in settled.objects]),
            "max_displacement_m": max(report.moved.values(), default=0.0),
            "displacement_by_id_m": {str(k): v for k, v in report.moved.items()},
            "max_penetration_m": report.max_penetration,
            "grid_origin_xy_m": grid.origin.tolist(),
            "grid_shape": list(grid.shape),
            "occupancy_sha256": sha256_bytes(grid.occupied.tobytes()),
        },
    )


def _drive(side: _Side, req: Request, fps: int, max_frames: int, radius: float) -> dict[str, Any]:
    start, goal = np.asarray(req.start), np.asarray(req.goal)
    invalid = {}
    for name, point in (("start", start), ("goal", goal)):
        if not side.grid.in_bounds(side.grid.world_to_cell(point)):
            invalid[name] = "outside_grid"
        elif not side.grid.is_free(point):
            invalid[name] = "blocked"
    run = execute_astar(
        side.program,
        side.grid,
        start,
        goal,
        req.yaw,
        fps=fps,
        max_frames=max_frames,
        goal_radius=radius,
        settle_s=SETTLE_S,
        record_route=True,
    )
    if run["reachable"]:
        if invalid or run["settled_state_sha256"] != side.evidence["settled_state_sha256"]:
            raise ValueError("execution differs from the settled planning world")
        status = "reached" if run["success"] else "missed"
    else:
        status = "invalid_endpoint" if invalid else "no_route"
    return {
        "status": status,
        "invalid_endpoints": invalid,
        "reached": run["success"],
        **{
            k: run[k]
            for k in (
                "route_xy_m",
                "final_xy_m",
                "path_length_m",
                "frames",
                "travelled_m",
                "final_dist",
                "n_blocked_moves",
                "n_replans",
            )
        },
    }


def _change(a: dict[str, Any], b: dict[str, Any]) -> tuple[str, float | None]:
    before, after = a["route_xy_m"], b["route_xy_m"]
    if before is None:
        return ("gained" if after is not None else "neither"), None
    if after is None:
        return "lost", None
    return ("same" if before == after else "changed"), b["path_length_m"] - a["path_length_m"]


def _counts(drives: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(d["status"] for d in drives)
    reasons = Counter(f"{k}_{v}" for d in drives for k, v in d["invalid_endpoints"].items())
    return {
        "requested": len(drives),
        "planned": counts["reached"] + counts["missed"],
        "refused": counts["invalid_endpoint"] + counts["no_route"],
        **{k: counts[k] for k in ("reached", "missed", "no_route", "invalid_endpoint")},
        "endpoint_reasons": dict(reasons),
    }


def compare_edits(
    before: SceneProgram,
    edits: EditFile,
    frozen: EditRequests,
    *,
    fps: int = 12,
    max_frames: int = 80,
    goal_radius_m: float = 0.5,
) -> dict[str, Any]:
    """Execute the same ordered requests in both worlds. No sampling, snapping or success threshold."""
    if frozen.base_program_sha != before.sha():
        raise ValueError("requests were frozen against a different program")
    if not before.robots or drive_clearance(before) is None:
        raise ValueError("paired A* drives require the builtin diffdrive robot")
    after = apply_edits(before, edits)
    if before.robots != after.robots:
        raise ValueError("comparison requires the same robot")
    sides = {"before": _settled_side(before), "after": _settled_side(after)}
    rows: list[dict[str, Any]] = []
    for req in frozen.requests:
        pair = {key: _drive(side, req, fps, max_frames, goal_radius_m) for key, side in sides.items()}
        change, delta = _change(pair["before"], pair["after"])
        rows.append({"request": req.model_dump(mode="json"), **pair, "route": change, "delta_m": delta})
    changes = Counter(p["route"] for p in rows)
    return {
        "schema": "world2.edit-comparison/1",
        "scene": before.name,
        "edit": edits.name,
        "edits_sha": edits.sha(),
        "requests_sha": sha256_json(frozen.model_dump(mode="json", by_alias=True, exclude_none=True)),
        "source_sha256": frozen.source_sha256,
        "policy": {
            "robot": before.robots[0].model_dump(mode="json"),
            "grid": "S3 drive_grids, follow=False",
            "cell_m": sides["before"].grid.resolution,
            "inflation_m": before.robots[0].radius + 0.05,
            "body_clearance_m": drive_clearance(before),
            "settle_s": SETTLE_S,
            "localization": "gt",
            "max_frames": max_frames,
            "fps": fps,
            "goal_radius_m": goal_radius_m,
            "goal_rule": "distance < goal_radius_m, including the last frame",
            "route_rule": "initial A* waypoints from the exact start, delta = after minus before",
        },
        "worlds": {k: side.evidence for k, side in sides.items()},
        "counts": {k: _counts([r[k] for r in rows]) for k in sides},
        "routes": {k: changes[k] for k in ("same", "changed", "gained", "lost", "neither")},
        "pairs": rows,
        "limitation": "Grid rounding and inflation can close a gap. Refusal alone cannot rule out physical passage.",
    }
