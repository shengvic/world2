"""The floor band of every position a planning run's robot passed, and success split by band (ADR-048, C3 B).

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

What the replay cannot check is read from the run's ``replay_inputs`` record (``world2.replay-inputs/1``: the
``fps`` and encoder ``tubelet`` the executor used and the sha256 of the proxy's ``scene_program.json`` and
``splats.pt`` the stage loaded). With it, the replay runs at the recorded ``fps`` and ``tubelet`` (a different
``tubelet`` asked for is refused) and a proxy file whose hash differs is refused: ``verified`` reads ``timing``
and ``proxy_content`` true. A run without it (every run stored before the record) is read as before, at ``FPS``
and ``TUBELET`` (or the ``tubelet`` asked for) with the proxy matched by commit and scene, and says so:
``verified`` reads false and ``caveats`` names what was assumed. Two proxies of one commit can differ in content,
which changes the bands and not the replay, and an episode that never moves replays alike at any tubelet.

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
its rates and shares are null, never 0.0 (ADR-043). The split describes where the episodes drove; it does not say
whether added floor carried a plan. An episode is not placed on a band at random: one that starts on added floor is
on added floor, so where the admissible starts lie decides the two groups, and on a place where nearly every start
lies below the default cut the default-floor group is too small to compare.

The run folder must hold one finished run (``read_run_record``, review finding 6): a manifest that reads ``done``
or ``partial`` and the ``metrics.json`` that run wrote. A manifest that reads ``failed``, ``running`` (a run killed
or still going) or no status is refused, and so is a metrics.json whose sha256 is not the manifest's
``metrics_sha256`` or that differs from a value the manifest copied from it: the config read is always the config
of the run whose metrics are replayed. A manifest that is not a JSON object, or whose ``metrics_sha256`` is not a
sha256, is refused too. ``verified`` reads ``metrics_sha256`` true when the manifest records the hash and it
matches, and ``metrics_scalars`` true when the manifest copied at least one scalar (``manifest_scalars``) and every
copied value matches. A run written before the hash (every run stored before 2026-12-13) is tied by its scalars
alone and says so in ``caveats``; one tied by neither is refused. A ``partial`` run is read, with ``complete``
false and a caveat: the time budget left goals unexecuted or an ablation unrun, and the breakdown covers only what
ran. Since a rerun moves the record before it to ``_history/<n>`` (``preserve_record``), ``--run`` may name such an
entry. The proxy's manifest must read ``done`` or ``partial`` too.

Reads, never writes: the run's ``metrics.json`` and ``manifest.json`` and the proxy's ``scene_program.json``,
``splats.pt`` (``weights_only=True``) and ``manifest.json``; a refusal writes no report. ``--out`` may not lie in
the run's folder, the proxy's, the stage folder above a run read from ``_history``, or any ``_history``. Run:
``python -m world2.eval.drive_breakdown --run <jepa_plan_eval dir> --proxy <proxy dir> [--tubelet N] [--out FILE]``.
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
from world2.kaggle.artifacts import FINISHED, HISTORY, RecordError, RunRecord, read_run_record
from world2.proxy.program import SceneProgram
from world2.sim.occupancy import OccupancyGrid, coverage_grid
from world2.sim.robots import DiffDriveController

SCHEMA = "world2.drive-breakdown/2"  # /2: the run record (run_status, complete, verified metrics_*)
BANDS = ("A", "B", "C2", "C1")
BAND_EDGE = 0.02  # the C2 / C1 edge, a fraction of the coverage reference (the render check of 2026-12-12)
REPLAY_INPUTS = "world2.replay-inputs/1"  # the run's record of what the replay needs and cannot check
PROXY_FILES = {"scene_program_sha256": "scene_program.json", "splats_sha256": "splats.pt"}
FPS = 12  # assumed for a run with no record: planning_success's default; plan_protocol passes none
TUBELET = 2  # assumed likewise: TinyEncoder's and V-JEPA 2's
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
    keep = ("evaluation_status", "n_requested_goals", "n_skipped_goals", "n_budget_unexecuted_goals")
    head = {k: block[k] for k in keep if block.get(k) is not None}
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


def recorded_inputs(metrics: Mapping[str, Any]) -> dict[str, Any] | None:
    """The run's ``replay_inputs`` record, or ``None`` for a run that stores none; a malformed record is refused."""
    rec = metrics.get("replay_inputs")
    if rec is None:
        return None
    proxy = rec.get("proxy") if isinstance(rec, Mapping) else None
    if not (
        isinstance(rec, Mapping)
        and rec.get("schema") == REPLAY_INPUTS
        and all(_positive_int(rec.get(k)) for k in ("fps", "tubelet"))
        and isinstance(proxy, Mapping)
        and all(_sha256_hex(proxy.get(k)) for k in PROXY_FILES)
    ):
        raise BreakdownRefusedError(f"the run's replay_inputs is not a {REPLAY_INPUTS} record: {rec!r}")
    return {"fps": rec["fps"], "tubelet": rec["tubelet"], "proxy": {k: proxy[k] for k in PROXY_FILES}}


def _positive_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _sha256_hex(x: Any) -> bool:
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def breakdown(
    metrics: Mapping[str, Any],
    run_cfg: Mapping[str, Any],
    program: SceneProgram,
    means: np.ndarray,
    *,
    default_cfg: Mapping[str, Any] | None = None,
    fps: int | None = None,
    tubelet: int | None = None,
    proxy_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The replay part of the drive breakdown of one planning run: its ``metrics``, the config it ran with and its
    proxy's program and splat centres. ``default_cfg`` defaults to the stage file's own settings. ``fps`` and
    ``tubelet`` are the replay's timing for a run with no ``replay_inputs`` (default ``FPS`` and ``TUBELET``) and
    must equal the record's otherwise. ``proxy_sha256`` (keys of ``PROXY_FILES``) are the hashes of the files
    ``program`` and ``means`` came from, checked against the record; the caller matches the proxy by commit and
    scene. ``metrics`` and ``run_cfg`` must be of one run: ``breakdown_dirs`` reads them from one run record and
    adds the report's ``schema`` and the record's fields."""
    rec = recorded_inputs(metrics)
    timing_verified = rec is not None
    if rec is None:
        fps, tubelet = FPS if fps is None else fps, TUBELET if tubelet is None else tubelet
    else:
        for name, given in (("fps", fps), ("tubelet", tubelet)):
            if given is not None and given != rec[name]:
                raise BreakdownRefusedError(f"{name} {given} was asked for; the run recorded {name} {rec[name]}")
        fps, tubelet = rec["fps"], rec["tubelet"]
    proxy_verified = rec is not None and proxy_sha256 is not None
    if proxy_verified:
        assert rec is not None and proxy_sha256 is not None
        bad = [name for key, name in PROXY_FILES.items() if proxy_sha256.get(key) != rec["proxy"][key]]
        if bad:
            raise BreakdownRefusedError(
                f"the proxy's {' and '.join(bad)} is not what the run loaded (its sha256 differs from replay_inputs)"
            )
    caveats = []
    if rec is None:
        caveats.append("the run records no proxy hashes, so the proxy is matched by commit and scene only")
    elif not proxy_verified:
        caveats.append("no proxy file hashes were given, so the proxy content is not checked against the run")
    if not timing_verified:
        caveats.append(f"the run records no fps or tubelet, so the replay assumes fps {fps} and tubelet {tubelet}")
        caveats.append("the replay check cannot tell tubelets apart on an episode that never moves")
    default_cfg = stage_file_config() if default_cfg is None else default_cfg
    blocks = planning_blocks(metrics)
    bands = Bands(program, means, run_cfg, default_cfg)
    goal_radius, max_steps = float(run_cfg.get("goal_radius", 0.5)), int(run_cfg.get("max_steps", 40))
    return {
        "verified": {"timing": timing_verified, "proxy_content": proxy_verified},
        "caveats": caveats,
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
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise BreakdownRefusedError(f"{path} is not JSON: {e}") from None
    if not isinstance(data, dict):
        raise BreakdownRefusedError(f"{path} is not a JSON object")
    return data


def _proxy_commit(run_manifest: Mapping[str, Any]) -> str | None:
    for entry in run_manifest.get("inputs") or []:
        if isinstance(entry, Mapping) and entry.get("stage") == "proxy":
            return entry.get("commit")
    return None


def record_terms(record: RunRecord) -> tuple[dict[str, bool], list[str]]:
    """What ties the run's metrics.json to its manifest (the ``verified`` flags ``metrics_sha256`` and
    ``metrics_scalars``) and the caveats the record carries (``read_run_record`` refuses a record tied by nothing)."""
    flags = {"metrics_sha256": record.sha256_bound, "metrics_scalars": record.n_scalars > 0}
    caveats = []
    if record.status != "done":
        caveats.append(
            f"the run is incomplete (status {record.status!r}): the time budget left goals unexecuted or an ablation "
            "unrun, so the breakdown covers only what ran"
        )
    if not record.sha256_bound:
        caveats.append(
            f"the manifest records no sha256 of metrics.json (a run written before 2026-12-13), so metrics.json is "
            f"tied to it only by the {record.n_scalars} scalars it copied, which all match; the per-goal records "
            "are not covered"
        )
    return flags, caveats


def breakdown_dirs(
    run_dir: Path, proxy_dir: Path, *, fps: int | None = None, tubelet: int | None = None
) -> dict[str, Any]:
    """``breakdown`` over a pulled ``jepa_plan_eval`` artifact folder (or one of its ``_history/<n>`` entries) and
    the proxy folder it read. The run folder must hold one finished run (``read_run_record``): its metrics and its
    config come from that one record. The proxy must be finished, of the run's scene and of the commit the run's
    manifest names, and its files are hashed for ``breakdown``."""
    import torch

    from world2.common.io import sha256_file

    try:
        record = read_run_record(run_dir)
    except RecordError as e:
        raise BreakdownRefusedError(str(e)) from None
    run_manifest = record.manifest
    proxy_manifest = _read_json(proxy_dir / "manifest.json")
    if run_manifest.get("stage") != "jepa_plan_eval":
        raise BreakdownRefusedError(f"{run_dir} is a {run_manifest.get('stage')!r} artifact, not jepa_plan_eval")
    if proxy_manifest.get("stage") != "proxy":
        raise BreakdownRefusedError(f"{proxy_dir} is a {proxy_manifest.get('stage')!r} artifact, not proxy")
    if proxy_manifest.get("status") not in FINISHED:
        raise BreakdownRefusedError(
            f"{proxy_dir}: the proxy's manifest reads status {proxy_manifest.get('status')!r}, not done or partial, "
            "so its files are not known to be the ones a finished proxy run wrote"
        )
    if run_manifest.get("scene") != proxy_manifest.get("scene"):
        raise BreakdownRefusedError(
            f"run scene {run_manifest.get('scene')!r} != proxy scene {proxy_manifest.get('scene')!r}"
        )
    wanted = _proxy_commit(run_manifest)
    if wanted is None or wanted != proxy_manifest.get("commit"):
        raise BreakdownRefusedError(
            f"the run read a proxy of commit {wanted!r}; this one is {proxy_manifest.get('commit')!r}"
        )
    flags, caveats = record_terms(record)
    if missing := [name for name in PROXY_FILES.values() if not (proxy_dir / name).is_file()]:
        raise BreakdownRefusedError(f"{proxy_dir} has no {' or '.join(missing)}, which the replay reads")
    hashes = {key: sha256_file(proxy_dir / name) for key, name in PROXY_FILES.items()}
    splats = torch.load(proxy_dir / "splats.pt", map_location="cpu", weights_only=True)
    means = np.asarray(splats["tensors"]["means"].detach().cpu().numpy(), np.float64)
    out = breakdown(
        record.metrics,
        dict(run_manifest.get("config") or {}),
        SceneProgram.load(proxy_dir / "scene_program.json"),
        means,
        fps=fps,
        tubelet=tubelet,
        proxy_sha256=hashes,
    )
    return {
        "schema": SCHEMA,
        "scene": run_manifest.get("scene"),
        "run_status": record.status,
        "complete": record.status == "done",
        **out,
        "verified": {**flags, **out["verified"]},
        "caveats": [*caveats, *out["caveats"]],
        "inputs": {
            "run_commit": run_manifest.get("commit"),
            "proxy_commit": proxy_manifest.get("commit"),
            "run_metrics_sha256": record.metrics_sha256,
            **hashes,
        },
    }


def _check_out(out: Path, run_dir: Path, proxy_dir: Path) -> None:
    """``--out`` may not lie in a folder the breakdown reads (the run's, the proxy's, and the stage folder above a
    run read from ``_history``) nor in any ``_history`` folder: the report would land beside a record."""
    target = out.resolve()
    run, proxy = run_dir.resolve(), proxy_dir.resolve()
    held = [run, proxy, *([run.parent.parent] if run.parent.name == HISTORY else [])]
    inside = next((d for d in held if target.is_relative_to(d)), None)
    if inside is not None or HISTORY in target.parts:
        where = f"inside {inside}, which the breakdown reads" if inside is not None else f"inside a {HISTORY} folder"
        raise BreakdownRefusedError(f"--out {out} lies {where}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="The floor band of every position a planning run's robot passed, and success split by band."
    )
    parser.add_argument("--run", type=Path, required=True, help="pulled artifacts/jepa_plan_eval/<scene> folder")
    parser.add_argument("--proxy", type=Path, required=True, help="the artifacts/proxy/<scene> folder it read")
    parser.add_argument(
        "--tubelet",
        type=int,
        help=f"the encoder's tubelet for a run that records none (default {TUBELET}); refused if it records another",
    )
    parser.add_argument("--out", type=Path, help="write the JSON here (default: print it)")
    args = parser.parse_args(argv)
    from world2.common.io import finite_report, save_json_strict

    try:
        if args.out:
            _check_out(args.out, args.run, args.proxy)
        report = finite_report(breakdown_dirs(args.run, args.proxy, tubelet=args.tubelet))
    except BreakdownRefusedError as exc:
        print(f"refused: {exc}; nothing was written", file=sys.stderr)
        return 2
    if args.out:
        save_json_strict(args.out, report)
        print(f"{args.out}")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
