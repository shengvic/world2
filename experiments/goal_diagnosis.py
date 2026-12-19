"""Replay a completed S4 panel, locate A* blocks and test steering in isolation. No scene edits."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from experiments.goal_sampling import verify_drives
from world2.common.io import load_json, save_json_strict
from world2.eval import drive_breakdown as replay
from world2.eval import planning_eval as plan
from world2.eval.planning_eval import carrot
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.actions import Executor, FollowPath, Timeline
from world2.sim.occupancy import OccupancyGrid
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
from world2.sim.world import World
from world2.stages import stage_policy

TURN_DEG = 15.0


def reversals(actions: list[list[float]]) -> int:
    """Count changes of commanded travel direction, ignoring in-place turns and pauses."""
    forward = (v > 0 for v, _ in actions if v != 0)
    return sum(a != b for a, b in pairwise(forward))


class Steering(DiffDriveController):
    """Observe the exact pre-integration velocity. Optionally wait for the heading before advancing."""

    def __init__(self, turn_first: bool) -> None:
        super().__init__()
        self.turn_first = turn_first
        self.velocity = (0.0, 0.0)

    def command(self, pos: np.ndarray, yaw: float, target: np.ndarray) -> tuple[float, float]:
        v, w = super().command(pos, yaw, target)
        if self.turn_first and abs(w) > self.k_heading * math.radians(TURN_DEG):
            v = 0.0
        self.velocity = (v, w)
        return self.velocity


def crosses(grid: OccupancyGrid, a: np.ndarray, b: np.ndarray) -> bool:
    """Test every open interval between grid-line crossings, including sub-cell corners."""
    if not grid.is_free(a) or not grid.is_free(b):
        return True
    u, v = (a - grid.origin) / grid.resolution, (b - grid.origin) / grid.resolution
    cuts = [0.0, 1.0]
    for x, y in zip(u, v, strict=True):
        for wall in range(math.floor(min(x, y)) + 1, math.ceil(max(x, y))):
            cuts.append((wall - x) / (y - x))
    t = np.unique(cuts)
    return any(not grid.is_free(a + k * (b - a)) for k in (t[1:] + t[:-1]) / 2)


def nearer_visible(
    grid: OccupancyGrid, path: Sequence[np.ndarray], xy: np.ndarray, lookahead_m: float
) -> tuple[np.ndarray, float, bool] | None:
    """T4 diagnostic only. Return the farthest visible intermediate target or leave the choice unchanged.

    Keep the original projection, replan rule and terminal target. Work from the estimated pose only.
    Use the path tangent at each candidate and check line of sight against the execution grid.
    """
    if lookahead_m <= 0 or not grid.is_free(xy):
        return None
    target, _, final = carrot(path, xy, lookahead_m)
    if final or not crosses(grid, xy, target):
        return None
    step = grid.resolution / 2
    for i in range(1, math.ceil(lookahead_m / step)):
        candidate = carrot(path, xy, lookahead_m - i * step)
        if not crosses(grid, xy, candidate[0]):
            return candidate
    return None


def _drive(
    program: SceneProgram, grid: OccupancyGrid, row: dict[str, Any], radius: float, *, turn_first: bool
) -> tuple[dict[str, Any], dict[str, Any], list[np.ndarray]]:
    saved = row["astar_execution"]
    fps, budget = saved["fps"], saved["max_frames"]
    start, goal = np.asarray(row["start_full"]), np.asarray(row["goal_full"])
    path = plan_path(grid, start, goal)
    if not grid.is_free(start) or not grid.is_free(goal) or not path:
        raise ValueError("panel contains an unreachable pair")
    world = World.from_program(program)
    world.set_robot_pose(np.array([*start, 0.0]), row["yaw0_full"])
    ctrl = Steering(turn_first)
    action = FollowPath(path[1:] or [goal], tolerance=min(0.15, radius / 2))
    driver = Executor(world, Timeline().add(0, action), fps=fps, grid=grid, controller=ctrl)
    refused: list[np.ndarray] = []
    pos = start
    travel = 0.0
    first = None
    streak = 0

    def until(limit: int) -> dict[str, Any]:
        nonlocal pos, first, travel, streak
        while driver.frame_idx < limit and np.linalg.norm(pos - goal) >= radius:
            before, yaw = world.robot_pose()
            driver.frame()
            pos = world.robot_pose()[0][:2]
            travel += float(np.linalg.norm(pos - before[:2]))
            streak = streak + 1 if driver.last_blocked else 0
            if driver.last_blocked:
                first = first or driver.frame_idx
            if driver.last_blocked and driver.frame_idx <= budget:
                attempted = ctrl.integrate(before, yaw, *ctrl.velocity, 1 / fps)[0][:2]
                if grid.is_free(attempted):
                    raise ValueError("reconstructed a free move at an executor block")
                refused.append(attempted)
        dist = float(np.linalg.norm(pos - goal))
        return {
            "success": dist < radius,
            "frames": driver.frame_idx,
            "final_dist": dist,
            "travelled_m": travel,
            "blocked": driver.n_blocked,
            "replans": driver.n_replans,
            "first_block_frame": first,
            "terminal_blocked_frames": streak,
        }

    original = until(budget)
    extended = original if turn_first else until(2 * budget)
    return original, extended, refused


def compare_astar(
    program: SceneProgram,
    grid: OccupancyGrid,
    row: dict[str, Any],
    radius: float,
    layers: dict[str, OccupancyGrid] | None = None,
    cell_groups: dict[tuple[int, int], int] | None = None,
) -> dict[str, Any]:
    """Require a measured baseline before interpreting the longer drive and steering intervention."""
    baseline, extended, refused = _drive(program, grid, row, radius, turn_first=False)
    saved = row["astar_execution"]
    for field in ("success", "frames", "blocked", "replans", "final_dist", "travelled_m"):
        key = {"blocked": "n_blocked_moves", "replans": "n_replans"}.get(field, field)
        if not math.isclose(baseline[field], saved[key], rel_tol=0, abs_tol=replay.TOL_M):
            raise ValueError(f"A* replay disagrees on {field}")
    if layers is not None:
        # Attribute the would-be end cell. Count a combination once when footprints overlap.
        causes = Counter("+".join(k for k, mask in layers.items() if not mask.is_free(p)) for p in refused)
        if "" in causes:
            raise ValueError("unexplained blocked cell")
        baseline["blocked_by"] = dict(causes)
    if baseline["terminal_blocked_frames"] and cell_groups is not None:
        # Show when two drives stall at the same cell without writing locations.
        cells = {grid.world_to_cell(p) for p in refused[-baseline["terminal_blocked_frames"] :]}
        baseline["terminal_cell_groups"] = [cell_groups.setdefault(c, len(cell_groups)) for c in sorted(cells)]
    steering, _, _ = _drive(program, grid, row, radius, turn_first=True)
    return {"baseline": baseline, "extended": extended, "turn_first": steering}


def verify_trial(
    grid: OccupancyGrid,
    timing: dict[str, Any],
    metrics: dict[str, Any],
    selected: list[int],
    trial: dict[str, Any],
    alternative: str,
) -> dict[str, list[dict[str, Any]]]:
    """Replay both T4 arms, checking the control against the archive and the intervention against its control."""
    runs = trial["runs"]
    if trial["protocol"] != metrics["protocol"] or set(runs) != {"replay", alternative}:
        raise ValueError("unexpected trial protocol or arms")
    if trial["selected"] != selected or any([r["goal"] for r in rows] != selected for rows in runs.values()):
        raise ValueError("trial subset differs from the disconnected routes")
    result: dict[str, list[dict[str, Any]]] = {}
    for arm, rows in runs.items():
        result[arm] = []
        for i, row in enumerate(rows):
            original = metrics["planning"]["per_goal"][row["goal"]]
            if any(row[k] != original[k] for k in ("start_full", "goal_full", "yaw0_full")):
                raise ValueError("trial changed the start, heading or goal")
            replay.check_replay(row, replay.replay_episode(grid, row, **timing))
            reference = original if arm == "replay" else runs["replay"][i]
            actions, other = row["action_trace"], reference["action_trace"]
            summary = {k: row[k] for k in ("goal", "success", "n_blocked_moves", "n_replans", "closest", "final_dist")}
            pairs = zip(actions, other, strict=False)
            prefix = next((j for j, (a, b) in enumerate(pairs) if a != b), min(len(actions), len(other)))
            summary.update(
                reversals=reversals(actions),
                same_actions=actions == other,
                matching_actions=prefix,
            )
            if alternative == "visible":
                events = row["diagnostic"]
                if len(events) != len(actions):
                    raise ValueError("missing target observations")
                changes = []
                for j, event in enumerate(events):
                    if event["available"] and (not event["free"] or event["terminal"] or not event["obstructed"]):
                        raise ValueError("ineligible waypoint for intervention")
                    if event["applied"] != (arm == alternative and event["available"]):
                        raise ValueError("unexpected waypoint intervention")
                    if event["applied"]:
                        changes.append(j)
                summary.update(changes=len(changes), first_change=changes[0] if changes else None)
            result[arm].append(summary)
    return result


def diagnose(
    run: Path, proxy: Path, *, clearance: Path | None = None, visibility: Path | None = None
) -> dict[str, Any]:
    checked = replay.breakdown_dirs(run, proxy)
    if not all(checked["verified"].values()):
        raise ValueError("recorded proxy hashes and execution timing required")
    cfg = load_json(run / "manifest.json")["config"]
    metrics = load_json(run / "metrics.json")
    program = SceneProgram.load(proxy / "scene_program.json")
    means = GaussianSet.load_pt(proxy / "splats.pt").means.cpu().numpy()
    mask = replay.coverage_mask(program, means, cfg)
    grid = plan.planning_grid(program, mask)
    margin = grid.inflated(cfg["collision_margin_m"])
    geometry = plan.planning_grid(program).inflated(cfg["collision_margin_m"])
    timing = checked["replay"]
    panel, info = plan.sample_goal_panel(grid, cfg["n_goals"], cfg.get("seed", 0), stage_policy(cfg)["yaw_noise"])
    hashes = {name: checked["inputs"][key] for key, name in replay.PROXY_FILES.items()}
    verified = verify_drives(metrics, panel, info, hashes)
    bare = program.model_copy(update={"objects": []})
    layers = {"walls_or_coverage": plan.planning_grid(bare, mask)}
    layers.update({str(o.id): plan.planning_grid(program.model_copy(update={"objects": [o]})) for o in program.objects})
    groups: dict[tuple[int, int], int] = {}
    rows = []
    for i, ep in enumerate(panel):
        assert ep is not None
        start, goal = ep.start, ep.goal_xy
        row = metrics["planning"]["per_goal"][i]
        gt = metrics["planning_gt"]["per_goal"][i]
        astar = row["astar_execution"]
        if astar["max_frames"] != timing["tubelet"] * timing["max_steps"] or astar["fps"] != timing["fps"]:
            raise ValueError("A* had a different frame budget or frame rate")
        route = plan_path(margin, start, goal)
        summary = {
            "goal": ep.goal,
            "margin_path": route is not None,
            "margin_start_free": margin.is_free(start),
            "margin_goal_free": margin.is_free(goal),
            "margin_path_without_coverage": plan_path(geometry, start, goal) is not None,
            "success": {k: metrics[k]["per_goal"][i]["success"] for k in verified},
            "reversals": {k: reversals(metrics[k]["per_goal"][i]["action_trace"]) for k in verified},
            "astar": compare_astar(program, grid, row, timing["goal_radius"], layers, groups),
        }
        if not row["success"]:
            drives = {"headline": row, "true_pose": gt}
            tracks = {name: replay.replay_episode(grid, drive, **timing)["positions"] for name, drive in drives.items()}
            halfway = astar["max_frames"] // 2
            for name, drive in drives.items():
                distances = np.linalg.norm(tracks[name] - goal, axis=1)
                summary[name] = {
                    k: drive[k]
                    for k in (
                        "closest",
                        "final_dist",
                        "travelled_m",
                        "n_blocked_moves",
                        "n_replans",
                        "steps",
                        "n_waypoint_steps",
                        "drift_m",
                    )
                }
                summary[name]["closest_frame"] = int(np.argmin(distances))
                summary[name]["after_half_budget_m"] = float(distances[halfway]) if halfway < len(distances) else None
            if not gt["n_replans"]:
                # Planning uses the first pose of the last tubelet, one frame behind the executor here.
                positions = tracks["true_pose"]
                targets, hidden = [], 0
                for step in range(len(gt["goal_pose_trace"])):
                    cur = positions[max(0, 1 + (step - 1) * timing["tubelet"])]
                    target, _, final = plan.carrot(route or ep.path, cur, cfg["lookahead_m"])
                    target = goal if final else target
                    targets.append(target)
                    hidden += int(crosses(grid, cur, target))
                if not np.allclose(targets, gt["goal_pose_trace"], rtol=0, atol=0.000501):
                    raise ValueError("true-pose targets disagree with the recorded trace")
                summary["true_pose"]["obstructed_target_segments"] = hidden
                summary["true_pose"]["targets_in_margin"] = sum(
                    1 for target in targets if grid.is_free(target) and not margin.is_free(target)
                )
        rows.append(summary)
    result = {
        "inputs": checked["inputs"],
        "verified_drives": verified,
        "timing": timing,
        "margin_m": cfg["collision_margin_m"],
        "lookahead_m": cfg["lookahead_m"],
        "coverage_min_frac": replay.cut_of(cfg),
        "turn_first_deg": TURN_DEG,
        "rows": rows,
    }
    selected = [r["goal"] for r in rows if not r["margin_path"]]
    trials = {}
    for label, path in (("executor_grid", clearance), ("visible", visibility)):
        if path is not None:
            trial = load_json(path)
            if label == "visible" and (
                trial["margin_m"] != result["margin_m"]
                or trial["lookahead_m"] != result["lookahead_m"]
                or trial["sample_step_m"] != grid.resolution / 2
            ):
                raise ValueError("different clearance, lookahead or grid in the visibility trial")
            trials[label] = {
                "predictor": trial["predictor"],
                "learn_receipt": trial["learn_receipt"],
                "runs": verify_trial(grid, timing, metrics, selected, trial, label),
            }
    if trials:
        if len({(t["predictor"], t["learn_receipt"]) for t in trials.values()}) != 1:
            raise ValueError("trials used different predictor or learning artifacts")
        result["trials"] = trials
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "proxy", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--clearance", type=Path, help="Optional paired clearance trial (routes.json)")
    parser.add_argument("--visibility", type=Path, help="Optional paired waypoint trial (visible.json)")
    args = parser.parse_args()
    save_json_strict(args.out, diagnose(args.run, args.proxy, clearance=args.clearance, visibility=args.visibility))


if __name__ == "__main__":
    main()
