"""Where the robot drove in a planning run, against the floor the default coverage cut keeps (ADR-048, C3 B).

A ``jepa_plan_eval`` run stores, per episode, the start, goal and start yaw and the normalised action of every
executed step (``start_full``, ``goal_full``, ``yaw0_full``, ``action_trace``), not the positions. ``breakdown``
rebuilds them offline, on the CPU: it replays each trace with the executor's step rule of ``planning_success``
(scale by ``max_v`` and ``max_w``; ``tubelet`` sub-steps of ``DiffDriveController.integrate`` at ``1 / fps``; a
sub-step whose end is not free on the planning grid keeps the position and applies the rotation; the yaw read
back through the robot's quaternion at the start and after every step) on the planning grid rebuilt from the
run's own config, the scene program and the splats. Every replayed episode must give the stored ``steps``,
``success`` and ``n_blocked_moves`` exactly, one action per stored action, ``pose_final`` within its rounding
and ``travelled_m``, ``final_dist`` and ``closest`` within ``TOL_M``; otherwise the breakdown refuses (wrong
inputs, wrong ``tubelet`` or ``fps``, or an executor that changed).

Positions are the start and the position after every sub-step of every executed step (``1 + tubelet * n_steps``,
where the camera stood for each frame). Each lies on a cell free on the run's grid and falls in one band:

- ``A``: free on the default grid, built the same way from the stage file's own coverage settings
  (``configs/jepa_plan_eval.yaml`` with no scene section; ``blocked_motion.DEFAULTS`` where it sets none);
- ``B``: not free there, but the cell's smoothed coverage density (``coverage_grid``) meets the default cut, so it
  is freed only because it lies within the robot's clearance of thinner floor;
- ``C2``: density under the default cut and at least ``BAND_EDGE`` of its reference (the 90th percentile);
- ``C1``: density under ``BAND_EDGE`` of the reference.

``default_free_step_frac`` is an episode's share of positions in ``A``. An episode is on default floor when every
position is in ``A``, on added floor otherwise. Without a scene override the run's grid is the default grid,
every position is ``A`` and the split is ``trivial``. A block with no completed episode is ``not_measurable``:
its rates and shares are null, never 0.0 (ADR-043).

Reads, never writes: the run's ``metrics.json`` and ``manifest.json`` and the proxy's ``scene_program.json``,
``splats.pt`` (``weights_only=True``) and ``manifest.json``. Run:
``python -m world2.eval.drive_breakdown --run <jepa_plan_eval dir> --proxy <proxy dir> [--out FILE]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.se3 import quat_from_yaw, yaw_from_quat
from world2.eval.blocked_motion import DEFAULTS
from world2.eval.planning_eval import planning_grid
from world2.proxy.program import SceneProgram
from world2.sim.occupancy import OccupancyGrid, coverage_grid
from world2.sim.robots import DiffDriveController

SCHEMA = "world2.drive-breakdown/1"
BANDS = ("A", "B", "C2", "C1")
BAND_EDGE = 0.02  # the C2 / C1 edge, a fraction of the coverage reference (the render check of 2026-12-12)
FPS = 12  # planning_success's default; plan_protocol passes none
TUBELET = 2  # TinyEncoder's and V-JEPA 2's; the run does not store it, and the self-check refuses a wrong one
TOL_M = 1e-6  # replayed distances against stored ones (the replay matched to 1e-15 on 160 room episodes)
TOL_POSE = 1e-4  # pose_final is stored rounded to 4 decimals


class BreakdownRefusedError(ValueError):
    """The inputs do not give a breakdown that can be trusted; the message says why."""


def coverage_mask(program: SceneProgram, means: np.ndarray, cfg: Mapping[str, Any]) -> OccupancyGrid | None:
    """The coverage mask a planning stage with config ``cfg`` joins into its grid (as ``stage_jepa_plan_eval``)."""
    if not cfg.get("coverage_mask", DEFAULTS["coverage_mask"]):
        return None
    return coverage_grid(program, means, min_frac=cut_of(cfg))


def cut_of(cfg: Mapping[str, Any]) -> float:
    return float(cfg.get("coverage_min_frac", DEFAULTS["coverage_min_frac"]))


def stage_file_config() -> dict[str, Any]:
    """The planning stage's own settings: ``configs/jepa_plan_eval.yaml`` without any scene section."""
    from world2.common.config import load_yaml
    from world2.common.paths import configs_dir

    return dict(load_yaml(configs_dir() / "jepa_plan_eval.yaml"))


def replay_episode(
    grid: OccupancyGrid, rec: Mapping[str, Any], *, goal_radius: float, max_steps: int, fps: int, tubelet: int
) -> dict[str, Any]:
    """One stored episode driven again without the world. Returns the executor's scalars and ``positions`` (n, 2)."""
    for key in ("start_full", "goal_full", "yaw0_full", "action_trace"):
        if key not in rec:
            raise BreakdownRefusedError(f"episode {rec.get('goal')!r} stores no {key!r}; this run cannot be replayed")
    ctrl = DiffDriveController()
    goal = np.asarray(rec["goal_full"], np.float64)
    start = np.asarray(rec["start_full"], np.float64)
    pos = np.array([start[0], start[1], 0.0])
    yaw = float(yaw_from_quat(quat_from_yaw(float(rec["yaw0_full"]))))
    if not grid.is_free(pos[:2]):
        raise BreakdownRefusedError(f"episode {rec.get('goal')!r} starts on a cell the rebuilt grid does not hold free")
    actions = rec["action_trace"]
    positions = [pos[:2].copy()]
    poses = [np.array([pos[0], pos[1], yaw])]
    travelled, n_blocked, success, steps, n_actions, last_first = 0.0, 0, False, 0, 0, 0
    closest = float(np.linalg.norm(goal - start))
    dt = 1.0 / fps
    for step in range(max_steps):
        steps = step + 1
        dist = float(np.linalg.norm(pos[:2] - goal))
        closest = min(closest, dist)
        if success or dist < goal_radius:
            success = True
            break
        if step >= len(actions):
            raise BreakdownRefusedError(f"episode {rec.get('goal')!r}: the replay needs an action at step {step}")
        v, w = float(actions[step][0]) * ctrl.max_v, float(actions[step][1]) * ctrl.max_w
        n_actions += 1
        last_first = len(poses)
        for _ in range(tubelet):
            p2, y2 = DiffDriveController.integrate(pos, yaw, v, w, dt)
            if grid.is_free(p2[:2]):
                travelled += float(np.linalg.norm(p2[:2] - pos[:2]))
                pos = p2
            else:
                n_blocked += 1
            yaw = y2
            dist = float(np.linalg.norm(pos[:2] - goal))
            closest = min(closest, dist)
            success = success or dist < goal_radius
            positions.append(pos[:2].copy())
            poses.append(np.array([pos[0], pos[1], yaw]))
        yaw = float(yaw_from_quat(quat_from_yaw(yaw)))  # the executor reads the pose back from the world
    final = float(np.linalg.norm(pos[:2] - goal))
    return {
        "steps": steps,
        "n_actions": n_actions,
        "success": success or final < goal_radius,
        "travelled_m": travelled,
        "n_blocked_moves": n_blocked,
        "final_dist": final,
        "closest": min(closest, final),
        "pose_final": [float(x) for x in poses[last_first]],
        "positions": np.asarray(positions),
    }


def check_replay(rec: Mapping[str, Any], got: Mapping[str, Any]) -> None:
    """Refuse unless the replay gives what the run stored for this episode."""
    goal = rec.get("goal")
    bad = [k for k in ("steps", "success", "n_blocked_moves") if got[k] != rec.get(k)]
    if got["n_actions"] != len(rec["action_trace"]):
        bad.append("action_trace length")
    bad += [k for k in ("travelled_m", "final_dist", "closest") if not abs(got[k] - _number(rec.get(k))) <= TOL_M]
    stored = rec.get("pose_final")
    if not isinstance(stored, Sequence) or len(stored) != 3:
        bad.append("pose_final")
    else:
        diff = np.abs(np.asarray(got["pose_final"]) - np.array([_number(x) for x in stored]))
        diff[2] = abs((diff[2] + np.pi) % (2 * np.pi) - np.pi)  # yaw compared on the circle
        if not np.all(diff <= TOL_POSE):  # a NaN fails here too
            bad.append("pose_final")
    if bad:
        raise BreakdownRefusedError(
            f"episode {goal!r}: the replay does not give the stored {', '.join(bad)} (wrong inputs, tubelet or fps, "
            "or the executor changed)"
        )


def _number(x: Any) -> float:
    """A stored number as a float; anything else (null, a string) as NaN, which fails every tolerance."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else float("nan")


class Bands:
    """The band of every cell of the program's grid frame, from the run's and the default coverage settings."""

    def __init__(
        self, program: SceneProgram, means: np.ndarray, run_cfg: Mapping[str, Any], default_cfg: Mapping[str, Any]
    ) -> None:
        self.run_grid = planning_grid(program, coverage_mask(program, means, run_cfg))
        self.default_grid = planning_grid(program, coverage_mask(program, means, default_cfg))
        self.under_cut = coverage_grid(program, means, min_frac=cut_of(default_cfg)).occupied
        self.under_edge = coverage_grid(program, means, min_frac=BAND_EDGE).occupied
        self.trivial = bool(np.array_equal(self.run_grid.occupied, self.default_grid.occupied))

    def of(self, xy: np.ndarray) -> str:
        if self.default_grid.is_free(xy):
            return "A"
        rc = self.run_grid.world_to_cell(xy)
        if not self.run_grid.in_bounds(rc):
            raise BreakdownRefusedError(f"position {xy.tolist()} lies outside the grid")
        if not self.under_cut[rc]:
            return "B"
        return "C2" if not self.under_edge[rc] else "C1"


def episode_breakdown(rec: Mapping[str, Any], got: Mapping[str, Any], bands: Bands) -> dict[str, Any]:
    pts = got["positions"]
    labels = [bands.of(p) for p in pts]
    counts = {b: labels.count(b) for b in BANDS}
    return {
        "goal": rec.get("goal"),
        "success": bool(rec["success"]),
        "n_steps": len(rec["action_trace"]),
        "n_positions": len(labels),
        "default_free_step_frac": counts["A"] / len(labels),
        "band_positions": counts,
        "on_default_floor": counts["A"] == len(labels),
        "start_band": labels[0],
        "goal_band": bands.of(np.asarray(rec["goal_full"], np.float64)),
    }


def _split(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    wins = sum(1 for e in episodes if e["success"])
    return {"n_episodes": n, "n_success": wins, "success_rate": wins / n if n else None}


def block_breakdown(
    block: Mapping[str, Any], bands: Bands, *, goal_radius: float, max_steps: int, fps: int, tubelet: int
) -> dict[str, Any]:
    """One planning block (``planning`` or an ablation): every episode replayed, checked and banded."""
    records = block.get("per_goal") or []
    n_goals = block.get("n_goals")
    if n_goals is not None and int(n_goals) != len(records):
        raise BreakdownRefusedError(f"the block counts {n_goals} completed goals but stores {len(records)} episodes")
    head = {
        k: block[k] for k in ("evaluation_status", "n_requested_goals", "n_skipped_goals") if block.get(k) is not None
    }
    if not records:
        reason = block.get("not_measurable_reason") or (
            f"no episode completed: {block.get('n_requested_goals')} requested, {block.get('n_skipped_goals')} skipped"
        )
        return {
            **head,
            "measurable": False,
            "not_measurable_reason": reason,
            "n_episodes": 0,
            "default_floor": _split([]),
            "added_floor": _split([]),
            "mean_default_free_step_frac": None,
            "band_positions": dict.fromkeys(BANDS, 0),
            "episodes": [],
        }
    episodes = []
    for rec in records:
        got = replay_episode(
            bands.run_grid, rec, goal_radius=goal_radius, max_steps=max_steps, fps=fps, tubelet=tubelet
        )
        check_replay(rec, got)
        episodes.append(episode_breakdown(rec, got, bands))
    return {
        **head,
        "measurable": True,
        "n_episodes": len(episodes),
        "default_floor": _split([e for e in episodes if e["on_default_floor"]]),
        "added_floor": _split([e for e in episodes if not e["on_default_floor"]]),
        "mean_default_free_step_frac": float(np.mean([e["default_free_step_frac"] for e in episodes])),
        "band_positions": {b: sum(e["band_positions"][b] for e in episodes) for b in BANDS},
        "episodes": episodes,
    }


def planning_blocks(metrics: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """``planning`` and each protocol ablation ``planning_<name>``: the dicts that hold ``per_goal``."""
    blocks = {
        k: v
        for k, v in metrics.items()
        if (k == "planning" or k.startswith("planning_")) and isinstance(v, Mapping) and "per_goal" in v
    }
    if "planning" not in blocks:
        raise BreakdownRefusedError("the run's metrics hold no 'planning' block with per-goal records")
    return dict(sorted(blocks.items()))


def breakdown(
    metrics: Mapping[str, Any],
    run_cfg: Mapping[str, Any],
    program: SceneProgram,
    means: np.ndarray,
    *,
    default_cfg: Mapping[str, Any] | None = None,
    fps: int = FPS,
    tubelet: int = TUBELET,
) -> dict[str, Any]:
    """The drive breakdown of one planning run: its ``metrics``, the config it ran with and its proxy's program and
    splat centres. ``default_cfg`` defaults to the stage file's own settings."""
    default_cfg = stage_file_config() if default_cfg is None else default_cfg
    blocks = planning_blocks(metrics)
    bands = Bands(program, means, run_cfg, default_cfg)
    goal_radius, max_steps = float(run_cfg.get("goal_radius", 0.5)), int(run_cfg.get("max_steps", 40))
    return {
        "schema": SCHEMA,
        "coverage_mask": {
            "run": bool(run_cfg.get("coverage_mask", DEFAULTS["coverage_mask"])),
            "default": bool(default_cfg.get("coverage_mask", DEFAULTS["coverage_mask"])),
        },
        "coverage_min_frac": {"run": cut_of(run_cfg), "default": cut_of(default_cfg)},
        "band_edge": BAND_EDGE,
        "split": "trivial" if bands.trivial else "split",
        "free_floor_m2": {
            "run": float((~bands.run_grid.occupied).sum()) * bands.run_grid.resolution**2,
            "default": float((~bands.default_grid.occupied).sum()) * bands.default_grid.resolution**2,
        },
        "replay": {"fps": fps, "tubelet": tubelet, "goal_radius": goal_radius, "max_steps": max_steps},
        "blocks": {
            name: block_breakdown(b, bands, goal_radius=goal_radius, max_steps=max_steps, fps=fps, tubelet=tubelet)
            for name, b in blocks.items()
        },
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise BreakdownRefusedError(f"missing {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise BreakdownRefusedError(f"{path} is not a JSON object")
    return data


def _proxy_commit(run_manifest: Mapping[str, Any]) -> str | None:
    for entry in run_manifest.get("inputs") or []:
        if isinstance(entry, Mapping) and entry.get("stage") == "proxy":
            return entry.get("commit")
    return None


def breakdown_dirs(run_dir: Path, proxy_dir: Path, *, fps: int = FPS, tubelet: int = TUBELET) -> dict[str, Any]:
    """``breakdown`` over a pulled ``jepa_plan_eval`` artifact folder and the proxy folder it read."""
    import torch

    from world2.common.io import sha256_file

    run_manifest = _read_json(run_dir / "manifest.json")
    proxy_manifest = _read_json(proxy_dir / "manifest.json")
    if run_manifest.get("stage") != "jepa_plan_eval":
        raise BreakdownRefusedError(f"{run_dir} is a {run_manifest.get('stage')!r} artifact, not jepa_plan_eval")
    if proxy_manifest.get("stage") != "proxy":
        raise BreakdownRefusedError(f"{proxy_dir} is a {proxy_manifest.get('stage')!r} artifact, not proxy")
    if run_manifest.get("scene") != proxy_manifest.get("scene"):
        raise BreakdownRefusedError(
            f"run scene {run_manifest.get('scene')!r} != proxy scene {proxy_manifest.get('scene')!r}"
        )
    wanted = _proxy_commit(run_manifest)
    if wanted is None or wanted != proxy_manifest.get("commit"):
        raise BreakdownRefusedError(
            f"the run read a proxy of commit {wanted!r}; this one is {proxy_manifest.get('commit')!r}"
        )
    splats = torch.load(proxy_dir / "splats.pt", map_location="cpu", weights_only=True)
    means = np.asarray(splats["tensors"]["means"].detach().cpu().numpy(), np.float64)
    out = breakdown(
        _read_json(run_dir / "metrics.json"),
        dict(run_manifest.get("config") or {}),
        SceneProgram.load(proxy_dir / "scene_program.json"),
        means,
        fps=fps,
        tubelet=tubelet,
    )
    return {
        "scene": run_manifest.get("scene"),
        **out,
        "inputs": {
            "run_commit": run_manifest.get("commit"),
            "proxy_commit": proxy_manifest.get("commit"),
            "run_metrics_sha256": sha256_file(run_dir / "metrics.json"),
            "scene_program_sha256": sha256_file(proxy_dir / "scene_program.json"),
            "splats_sha256": sha256_file(proxy_dir / "splats.pt"),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Where the robot drove in a planning run (ADR-048, C3 B).")
    parser.add_argument("--run", type=Path, required=True, help="pulled artifacts/jepa_plan_eval/<scene> folder")
    parser.add_argument("--proxy", type=Path, required=True, help="the artifacts/proxy/<scene> folder it read")
    parser.add_argument("--tubelet", type=int, default=TUBELET, help="the encoder's tubelet (checked by the replay)")
    parser.add_argument("--out", type=Path, help="write the JSON here (default: print it)")
    args = parser.parse_args(argv)
    from world2.common.io import finite_report, save_json_strict

    try:
        report = finite_report(breakdown_dirs(args.run, args.proxy, tubelet=args.tubelet))
    except BreakdownRefusedError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    if args.out:
        save_json_strict(args.out, report)
        print(f"{args.out}")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
