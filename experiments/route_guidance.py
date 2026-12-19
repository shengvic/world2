"""Check an S4 guided run or a paired intervention on a frozen run. Write aggregate results and goal IDs only."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.goal_sampling import verify_drives
from world2.common.io import load_json, save_json_strict, sha256_file
from world2.eval import drive_breakdown as replay
from world2.eval.planning_eval import planning_grid, sample_goal_panel
from world2.jepa.route import RouteGuide, make_guide
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.occupancy import OccupancyGrid
from world2.sim.planner import plan_path
from world2.sim.robots import DiffDriveController
from world2.stages import stage_policy

EPISODE_FIELDS = ("goal", "start_full", "goal_full", "yaw0_full", "astar_path_m", "path_corners", "astar_execution")


def match_control(trial: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
    """Bind the additional inference-mode baseline to the intervention before comparing any drives."""
    if trial.get("change") != {"route_guidance": True} or control.get("change") != {"route_guidance": False}:
        raise ValueError("expected a guided trial and an unguided control")
    if control.get("training") is not False or trial.get("training", False) is not False:
        raise ValueError("expected inference mode")
    for key in ("matched", "predictor", "learn_receipt", "protocol", "goal_sampling", "replay_inputs"):
        if key not in trial or trial[key] != control.get(key):
            raise ValueError(f"control changed {key}")
    block = control["planning"]
    rows = block["per_goal"]
    if not rows or any("route_guidance" in row for row in rows):
        raise ValueError("expected unguided drives")
    if block["success_rate"] != sum(row["success"] for row in rows) / len(rows) or block["total_blocked_moves"] != sum(
        row["n_blocked_moves"] for row in rows
    ):
        raise ValueError("inconsistent control totals")
    return block


def check_drive(
    grid: OccupancyGrid,
    margin: OccupancyGrid,
    timing: dict[str, Any],
    row: dict[str, Any],
    original: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay commands, recheck admission and try the direct command alone as a kinematic control."""
    if original is not None:
        if any(row[k] != original[k] for k in EPISODE_FIELDS):
            raise ValueError("changed pair, heading, route or A* baseline")
        replay.check_replay(original, replay.replay_episode(grid, original, **timing))
    replay.check_replay(row, replay.replay_episode(grid, row, **timing))
    a, b, yaw = np.asarray(row["start_full"]), np.asarray(row["goal_full"]), row["yaw0_full"]
    path = plan_path(margin, a, b) or plan_path(grid, a, b)
    if not path:
        raise ValueError("no route for a recorded pair")

    def new_guide() -> RouteGuide:
        return make_guide(
            grid,
            a,
            b,
            path,
            yaw,
            DiffDriveController(),
            fps=timing["fps"],
            tubelet=timing["tubelet"],
            budget=timing["max_steps"],
            goal_radius=timing["goal_radius"],
        )

    guide = new_guide()
    record = row["route_guidance"]
    if record["retired"] or guide.retired or row["n_blocked_moves"]:
        raise ValueError("cannot certify an interrupted command track")
    for v, w in row["action_trace"]:
        # Row zero is the recovery option. Row one preserves curvature for an already admitted command.
        command = torch.tensor([[0.0, 0.0], [v, w]], dtype=torch.float32)
        if not torch.isfinite(command).all() or command.abs().max() > 1:
            raise ValueError("invalid command")
        if not (guide.project(command) == command[1]).all(dim=1).any():
            raise ValueError("command did not satisfy its route constraint")
        guide.advance(command[1])
    for k, value in guide.record().items():
        # A trace stores the winner alone. The count of *offered* alternatives is bounded below
        # by the number taken, and above by the number of decisions.
        if k != "decisions_with_choices" and record[k] != value:
            raise ValueError(f"route replay disagrees on {k}")
    if not record["non_reference"] <= record["decisions_with_choices"] <= record["decisions"]:
        raise ValueError("inconsistent number of choices")

    direct = new_guide()
    actions = []
    for _ in range(timing["max_steps"]):
        if np.linalg.norm(direct.xy - b) < timing["goal_radius"]:
            break
        action = direct.project(torch.zeros(1, 2))[0]
        actions.append(action.tolist())
        direct.advance(action)
    control = replay.replay_episode(grid, {**row, "action_trace": actions}, **timing)
    result = {
        **record,
        "goal": row["goal"],
        "reached": row["success"],
        "closest_m": row["closest"],
        "blocked_frames": row["n_blocked_moves"],
        "astar_reached": row["astar_execution"]["success"],
        "direct_reached": control["success"],
        "direct_decisions": control["n_actions"],
        "direct_blocked_frames": control["n_blocked_moves"],
    }
    if original is not None:
        result.update(
            original_reached=original["success"],
            original_closest_m=original["closest"],
            original_decisions=len(original["action_trace"]),
            original_blocked_frames=original["n_blocked_moves"],
        )
    return result


def audit(run: Path, proxy: Path, trial: Path | None = None, control: Path | None = None) -> dict[str, Any]:
    if control is not None and trial is None:
        raise ValueError("a control needs a paired trial")
    verified = replay.breakdown_dirs(run, proxy)
    if not all(verified["verified"].values()):
        raise ValueError("recorded proxy hashes and timing required")
    cfg = load_json(run / "manifest.json")["config"]
    metrics = load_json(run / "metrics.json")
    program = SceneProgram.load(proxy / "scene_program.json")
    means = GaussianSet.load_pt(proxy / "splats.pt").means.cpu().numpy()
    grid = planning_grid(program, replay.coverage_mask(program, means, cfg))
    margin = grid.inflated(cfg["collision_margin_m"])
    panel, info = sample_goal_panel(grid, cfg["n_goals"], cfg.get("seed", 0), stage_policy(cfg)["yaw_noise"])
    hashes = {name: verified["inputs"][k] for k, name in replay.PROXY_FILES.items()}
    arms = verify_drives(metrics, panel, info, hashes)
    if bool(cfg.get("route_guidance")) != (trial is None):
        raise ValueError("provide a paired trial only for an unguided reference run")
    source = sha256_file(run / "metrics.json")
    report: dict[str, Any] = {"source_sha256": source, "replay": verified["replay"], "arms": {}}
    data = metrics
    baseline = None
    if trial is not None:
        data = load_json(trial)
        if data["matched"] != source or data["change"] != {"route_guidance": True}:
            raise ValueError("wrong intervention or source")
        for k in ("protocol", "goal_sampling", "replay_inputs"):
            if data[k] != metrics[k]:
                raise ValueError(f"trial changed {k}")
        arms = {"planning": arms["planning"]}
        report.update(trial_sha256=sha256_file(trial), predictor_sha256=data["predictor"])
        if control is not None:
            baseline = match_control(data, load_json(control))
            report["control_sha256"] = sha256_file(control)
    for name, n in arms.items():
        block, ref = data[name], metrics[name]
        for key in (
            "n_goals",
            "n_requested_goals",
            "n_sampled_goals",
            "n_completed_goals",
            "n_skipped_goals",
            "n_sampling_skipped_goals",
            "n_budget_unexecuted_goals",
            "evaluation_status",
            "cem",
            "localization",
            "yaw_source",
            "backoff_after",
            "collision_margin_m",
            "waypoints",
            "lookahead_m",
            "image",
            "context",
            "clip_len",
            "reloc",
            "goal_clip",
        ):
            if block[key] != ref[key] or (baseline is not None and baseline[key] != ref[key]):
                raise ValueError(f"{name} changed {key}")
        if baseline is not None:
            for old, new in zip(ref["per_goal"], baseline["per_goal"], strict=True):
                if any(old[k] != new[k] for k in EPISODE_FIELDS):
                    raise ValueError("control changed the sampled episode or A* baseline")
            ref = baseline
        rows = [
            check_drive(grid, margin, verified["replay"], row, old if trial is not None else None)
            for row, old in zip(block["per_goal"], ref["per_goal"], strict=True)
        ]
        reached = sum(r["reached"] for r in rows)
        if len(rows) != n or not math.isclose(block["success_rate"], reached / n):
            raise ValueError("wrong count or success rate")
        totals = {
            key: sum(r[key] for r in rows)
            for key in (
                "decisions",
                "decisions_with_choices",
                "non_reference",
                "curves",
                "turns",
                "reverse",
                "blocked_frames",
                "astar_reached",
                "direct_reached",
                "direct_decisions",
                "direct_blocked_frames",
            )
        }
        report["arms"][name] = {"completed": n, "reached": reached, **totals, "per_goal": rows}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "proxy", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--trial", type=Path, help="Paired guide.json from a frozen unguided run")
    parser.add_argument("--control", type=Path, help="Use the matched unguided control.json as the reference")
    args = parser.parse_args()
    save_json_strict(args.out, audit(args.run, args.proxy, args.trial, args.control))


if __name__ == "__main__":
    main()
