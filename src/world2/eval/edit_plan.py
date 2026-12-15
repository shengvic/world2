"""The planning path of an edit (S3 §5.4, ruling R2-fix): apply, orbit cameras, drive plan, critic pair plans.

One path serves ``stage_edit``, the critic, the CPU e2e run, ``world2 edit-plan`` (the dry plan) and
``world2 edit-pick``: nothing here renders, loads a splat or encodes a clip. The drive plan runs the MuJoCo
rollouts it needs for the crossing check.

Grids (ruling R2-fix 1-3; the defaults of ``sim/rollout.py`` are unchanged and used by every other stage):

- cameras: a box counts for an eye only when its z range meets the eye height ± ``CAMERA_CLEARANCE``; the edit's
  site objects always count (``edit_clips.edit_camera_grids``);
- robot: a box whose bottom is above the builtin robot's body top + ``BODY_CLEARANCE_M`` is left out of the
  planning grid (``drive_grids``); a robot model other than ``builtin:diffdrive`` keeps today's grid; the rollout
  is given the planner's grid, and MuJoCo still simulates every box;
- follow clips (critic): the planning grid is the body grid OR the occupied cells of the camera grid at the follow
  eye height, and the follow camera reads that camera grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from world2.proxy.edit import EditFile, apply_edits, edited_ids, placement_report
from world2.proxy.program import SceneProgram
from world2.sim.occupancy import OccupancyGrid

EDIT_PLAN_SCHEMA = "world2.edit-plan/1"
BODY_CLEARANCE_M = 0.05  # m: boxes with their bottom above body top + this do not block the base
DRIVE_STEPS = ("unreachable", "no_route", "no_camera", "missed")  # furthest step a site reached, in order
_DRIVE_REASONS = {
    "unreachable": "drive_site_unreachable",
    "no_route": "drive_no_route",
    "no_camera": "drive_no_camera",
    "missed": "drive_missed_site",
}
# checks of a valid critic pair the dry plan cannot make: they need the encoder or the predictor
CRITIC_NOT_INCLUDED = (
    "window: a ghost crossing inside the scored window needs the predictor's context/horizon and the encoder tubelet",
    "n_steps: the clips' latent steps against the window need the encoder tubelet",
    "energies: scoring needs the rendered clips, the encoder and the predictor",
    "encoding: latents need the rendered clips and the encoder",
)


def drive_failure_reason(steps: list[str]) -> str:
    """Ruling 16b: with no (site, candidate) pair chosen, the stage reason is the furthest step any site reached."""
    if not steps:
        raise ValueError("drive_failure_reason: no site was visited")
    return _DRIVE_REASONS[max(steps, key=DRIVE_STEPS.index)]


# ---- grids -----------------------------------------------------------------------------------------------------


def drive_clearance(program: SceneProgram) -> float | None:
    """Builtin robot body top + ``BODY_CLEARANCE_M`` (0.45 m today); ``None`` for another robot model."""
    from world2.proxy.compile_mjcf import builtin_body_top

    top = builtin_body_top(program.robots[0] if program.robots else None)
    return None if top is None else top + BODY_CLEARANCE_M


def drive_grids(program: SceneProgram, rcfg: Any, *, follow: bool) -> tuple[OccupancyGrid, OccupancyGrid | None]:
    """``(planning grid, follow camera grid)`` of one world (ruling R2-fix 2, 3).

    A non-builtin robot: today's ``robot_grid`` and no camera override. Otherwise the body grid; with ``follow``
    and ``rcfg.camera == "follow"`` the occupied cells of the camera grid at ``FOLLOW_UP_M`` are OR-ed in and that
    camera grid is returned for the follow camera. Every other camera mode keeps the default camera grid."""
    from world2.sim.cameras import FOLLOW_UP_M
    from world2.sim.rollout import camera_grid, robot_grid

    c = drive_clearance(program)
    if c is None:
        return robot_grid(program), None
    body = robot_grid(program, clearance=c)
    if not (follow and str(getattr(rcfg, "camera", "")) == "follow"):
        return body, None
    cam = camera_grid(program, eye_z=FOLLOW_UP_M)
    return OccupancyGrid(body.origin, body.resolution, body.occupied | cam.occupied), cam


def drive_rollout(
    program: SceneProgram,
    route: list[np.ndarray],
    cam: Any,
    rcfg: Any,
    settle_s: float,
    *,
    follow: bool = False,
) -> Any:
    """Ruling 16: settle, place the robot at the route start facing its first segment, follow the route.

    ``cam`` is the fixed camera of every frame; ``None`` uses ``camera_fn_for(rcfg, program, rng(rcfg.seed))``
    (the follow camera of the critic pair clips). The rollout is given the planner's grid (``drive_grids``)."""
    from world2.sim.actions import FollowPath, Timeline
    from world2.sim.rollout import camera_fn_for, run_rollout
    from world2.sim.world import World

    grid, fcam = drive_grids(program, rcfg, follow=follow)
    world = World.from_program(program)
    world.settle(settle_s)
    seg = np.asarray(route[1], dtype=np.float64) - np.asarray(route[0], dtype=np.float64)
    start = np.asarray(route[0], dtype=np.float64)
    world.set_robot_pose(np.array([start[0], start[1], 0.0]), float(np.arctan2(seg[1], seg[0])))
    timeline = Timeline().add(0.0, FollowPath([np.asarray(p, dtype=np.float64) for p in route]))
    if cam is None:
        camera_fn = camera_fn_for(rcfg, program, np.random.default_rng(int(rcfg.seed)), follow_grid=fcam)
    else:
        camera_fn = lambda w, k: cam  # noqa: E731
    return run_rollout(world, timeline, rcfg, camera_fn, grid=grid)


# ---- drive -----------------------------------------------------------------------------------------------------


def plan_drive(
    before: SceneProgram,
    after: SceneProgram,
    sites: list[tuple[np.ndarray, int, str]],
    radius: float,
    height: float,
    ccfg: Any,
    rcfg: Any,
    settle_s: float,
    *,
    follow: bool = False,
    require_cross: bool = True,
) -> tuple[str | None, dict[str, Any] | None, Any]:
    """The first (site, candidate) pair, in op order, passing route, camera and crossing (rulings 16, 16a, 16b).

    Critic pair clips pass ``follow=True``: no fixed camera is searched, ``cam`` is ``None`` (each clip uses the
    follow camera) and ``camera_free`` is ``None``. ``require_cross=False`` drops the waypoint: each world plans
    ``start -> goal`` directly and the first candidate passing the route is used (crossing is only recorded).
    Grids: ``drive_grids`` per world; the fixed camera is checked on the eye-height camera grids at ``height``.

    Returns ``(reason, drive record, {"before": Rollout, "after": Rollout, "routes": ..., "cam": ...})``. When no
    pair passes, the clip data are those of the last pair that passed route and camera (``drive_missed_site``),
    else ``None``. Every site visited before the chosen one, or every site when none is chosen, is listed in
    ``sites_skipped`` as ``{id, kind, reason}``. The record is ``None`` only when there is no site.
    """
    from world2.render import edit_clips as ec
    from world2.sim import planner

    if not sites:
        return None, None, None
    grids = {"before": drive_grids(before, rcfg, follow=follow)[0], "after": drive_grids(after, rcfg, follow=follow)[0]}
    cam_grids = None if follow else ec.edit_camera_grids(before, after, height)
    programs = {"before": before, "after": after}
    robot = before.robots[0] if before.robots else None
    rr = robot.radius if robot else 0.3
    empty: dict[str, Any] = {
        "site_id": None,
        "site_kind": None,
        "waypoint": None,
        "candidate": None,
        "start": None,
        "goal": None,
        "routes": None,
        "crosses_edit_site": False,
        "crossing_frames": [],
        "camera_free": False,
        "route_found": False,
    }
    skipped: list[dict[str, Any]] = []
    route_found = False
    last: tuple[dict[str, Any], dict[str, Any]] | None = None  # the last pair, in iteration order, passing 1-2
    for site in sites:
        pos, oid, kind = site
        footprint = ec.site_target(before, after, site)
        cross_side = ec.absent_side(kind)
        other = "before" if cross_side == "after" else "after"
        w = ec.site_waypoint(grids[cross_side], footprint, pos[:2], rr) if require_cross else None
        step = "unreachable"
        if w is not None or not require_cross:
            step = "no_route"
            site_rec = {
                "site_id": int(oid),
                "site_kind": kind,
                "waypoint": None if w is None else [float(w[0]), float(w[1])],
            }
            for i, pair in enumerate(ec.drive_endpoints((grids["before"], grids["after"]), pos[:2], int(rcfg.seed))):
                if pair is None:
                    continue
                start, goal = pair
                if w is not None:
                    leg1 = planner.plan_path(grids[cross_side], start, w)
                    leg2 = planner.plan_path(grids[cross_side], w, goal)
                    direct = planner.plan_path(grids[other], start, goal)
                    if leg1 is None or leg2 is None or direct is None:
                        continue
                    routes = {cross_side: [*leg1, *leg2[1:]], other: direct}  # joined without repeating w
                else:
                    r_cross = planner.plan_path(grids[cross_side], start, goal)
                    r_other = planner.plan_path(grids[other], start, goal)
                    if r_cross is None or r_other is None:
                        continue
                    routes = {cross_side: r_cross, other: r_other}
                if any(len(r) < 2 for r in routes.values()):
                    continue
                route_found = True
                step = max(step, "no_camera", key=DRIVE_STEPS.index)
                cam = None if follow else ec.drive_camera(before, after, pos, start, goal, radius, height, ccfg)
                # the eye as the saved camera gives it back (-R^T t) can fall in the next grid cell
                if cam_grids is not None and (cam is None or not all(g.is_free(cam.position[:2]) for g in cam_grids)):
                    continue
                step = "missed"
                ros = {
                    cross_side: drive_rollout(
                        programs[cross_side], routes[cross_side], cam, rcfg, settle_s, follow=follow
                    )
                }
                frames = ec.crosses(ros[cross_side].robot_base, footprint, rr)
                ros[other] = drive_rollout(programs[other], routes[other], cam, rcfg, settle_s, follow=follow)
                rec = {
                    **empty,
                    **site_rec,
                    "candidate": i,
                    "start": [float(start[0]), float(start[1])],
                    "goal": [float(goal[0]), float(goal[1])],
                    "routes": {s: [[float(p[0]), float(p[1])] for p in r] for s, r in sorted(routes.items())},
                    "crosses_edit_site": bool(len(frames) > 0),
                    "crossing_frames": [int(f) for f in frames],
                    "camera_free": None if follow else True,
                    "route_found": True,
                }
                last = (rec, {**ros, "routes": routes, "cam": cam})
                if len(frames) > 0 or not require_cross:
                    return None, {**rec, "sites_skipped": skipped}, last[1]
        skipped.append({"id": int(oid), "kind": kind, "reason": step})
    reason = drive_failure_reason([e["reason"] for e in skipped])
    if reason == "drive_missed_site" and last is not None:
        return reason, {**last[0], "sites_skipped": skipped}, last[1]
    return reason, {**empty, "route_found": route_found, "sites_skipped": skipped}, None


# ---- configs ---------------------------------------------------------------------------------------------------


def clip_config(cfg: dict[str, Any]) -> Any:
    """The edit's ``ClipConfig`` from the stage config (``configs/edit.yaml`` keys)."""
    from world2.render.edit_clips import ClipConfig

    return ClipConfig(
        orbit_views=int(cfg.get("orbit_views", 24)),
        image_w=int(cfg.get("image_w", 256)),
        image_h=int(cfg.get("image_h", 192)),
        fov_x_deg=float(cfg.get("fov_x_deg", 70.0)),
        drive_frames=int(cfg.get("drive_frames", 64)),
        fps=int(cfg.get("fps", 12)),
        seed=int(cfg.get("seed", 0)),
    )


def demo_rollout_config(ccfg: Any, settle_s: float) -> Any:
    """The demo drive's ``RolloutConfig``: the fixed outside camera, the clip size and length."""
    from world2.sim.rollout import RolloutConfig

    return RolloutConfig(
        fps=ccfg.fps,
        duration_s=ccfg.drive_frames / ccfg.fps,
        camera="fixed",
        image_w=ccfg.image_w,
        image_h=ccfg.image_h,
        fov_x_deg=ccfg.fov_x_deg,
        settle_s=settle_s,
        seed=ccfg.seed,
    )


def orbit_minimum(ccfg: Any) -> int:
    """The orbit's view minimum: half the views, rounded up (S3 §5.4; 12 of 24)."""
    return math.ceil(ccfg.orbit_views / 2)


# ---- the edit plan ---------------------------------------------------------------------------------------------


@dataclass
class OrbitPlan:
    """The site and orbit of an edit; ``site`` is ``None`` for a file with no edit site."""

    site: dict[str, Any] | None
    centre: np.ndarray | None = None
    radius: float = 0.0
    height: float = 0.0
    cams: list[Any] = field(default_factory=list)
    clips: dict[str, Any] | None = None

    @property
    def too_few(self) -> bool:
        return self.clips is not None and self.clips["orbit_kept"] < self.clips["orbit_minimum"]


def plan_orbit(before: SceneProgram, after: SceneProgram, ccfg: Any) -> OrbitPlan:
    """Site record, orbit cameras and the ``clips`` block (with the R2-fix diagnostics) of an applied edit."""
    from world2.render import edit_clips as ec

    site = ec.primary_site(before, after)
    if site is None:
        return OrbitPlan(site=None)
    ids = edited_ids(before, after)
    centre, radius, height = ec.edit_site(before, after, ids, ccfg)
    rec = {
        "centre": [float(x) for x in centre],
        "radius": radius,
        "eye_height": height,
        "primary_op": {"kind": site[2], "id": site[1], "pos": [float(x) for x in site[0]]},
    }
    cams, dropped = ec.orbit_cameras(before, after, centre, radius, height, ccfg)
    clips = {
        "orbit_views": ccfg.orbit_views,
        **ec.orbit_diagnostics(before, after, cams, centre, dropped),
        "orbit_minimum": orbit_minimum(ccfg),
        "drive_frames": ccfg.drive_frames,
        "fps": ccfg.fps,
        "w": ccfg.image_w,
        "h": ccfg.image_h,
    }
    return OrbitPlan(site=rec, centre=centre, radius=radius, height=height, cams=cams, clips=clips)


def plan_edit(before: SceneProgram, edits: EditFile, cfg: dict[str, Any]) -> dict[str, Any]:
    """The dry plan of one edit file: placement, orbit and drive parts as ``world2.edit-plan/1`` records.

    A file with no edit site has ``orbit`` and ``drive`` ``None`` and both parts pass."""
    from world2.render import edit_clips as ec

    ccfg = clip_config(cfg)
    settle_s = float(cfg.get("settle_s", 2.0))
    after = apply_edits(before, edits)
    ids = edited_ids(before, after)
    placement = placement_report(after, [*ids["moved"], *ids["created"]])
    op = plan_orbit(before, after, ccfg)
    orbit: dict[str, Any] | None = None
    drive: dict[str, Any] | None = None
    if op.site is not None and op.clips is not None:
        orbit = {
            "kept": op.clips["orbit_kept"],
            "dropped": op.clips["orbit_dropped"],
            "minimum": op.clips["orbit_minimum"],
            "pass": not op.too_few,
            "min_eye_dist_m": op.clips["orbit_min_eye_dist_m"],
            "occluded": op.clips["orbit_occluded"],
        }
        rcfg = demo_rollout_config(ccfg, settle_s)
        sites = ec.drive_sites(before, after)
        reason, rec, _ = plan_drive(before, after, sites, op.radius, op.height, ccfg, rcfg, settle_s)
        rec = rec or {}
        drive = {
            "reason": reason or "none",
            "pass": reason is None,
            "site": None if rec.get("site_id") is None else {"id": rec["site_id"], "kind": rec["site_kind"]},
            "candidate": rec.get("candidate"),
            "sites_skipped": rec.get("sites_skipped", []),
            "crossing_frames": rec.get("crossing_frames", []),
        }
    return {
        "edits_name": edits.name,
        "edits_sha": edits.sha(),
        "program_after_sha": after.sha(),
        "placement_possible": bool(placement["possible"]),
        "site": op.site,
        "orbit": orbit,
        "drive": drive,
        "pass": (orbit is None or orbit["pass"]) and (drive is None or drive["pass"]),
    }


# ---- the critic plan -------------------------------------------------------------------------------------------


# the rollouts config keys ``pair_rollout_config`` reads: the only ones that change a pair plan
ROLLOUT_PLAN_KEYS = ("cameras", "camera", "fps", "duration_s", "image_w", "image_h", "fov_x_deg", "seed")


def rollouts_config_from_manifest(manifest: Path) -> dict[str, Any]:
    """The ``config`` of a rollouts ``manifest.json`` (a file, or the stage folder holding it), read as the stage
    critic reads it. Raises ``ValueError`` naming the file when it is missing, unreadable or has no ``config``,
    and when the folder holding it has a generation record (``rollouts/generation.json``) made with other
    settings: a rerun that was refused or interrupted leaves its own config in the manifest beside the rollouts of
    the run before, and that config describes no rollout in the folder. A manifest with no record beside it (a
    lone file, or a run made before records existed) is read as it is."""
    import json

    path = manifest / "manifest.json" if manifest.is_dir() else manifest
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"rollouts manifest {path} cannot be read: {e}") from None
    conf = rec.get("config") if isinstance(rec, dict) else None
    if not isinstance(conf, dict) or not conf:
        raise ValueError(f"rollouts manifest {path} has no config")
    _check_generation(path, conf)
    # A lone manifest can be used for a dry plan. With its folder, check the whole generation as the stage does.
    folder = path.parent / "rollouts"
    if folder.is_dir():
        from world2.sim.generation import check_manifest_generation

        try:
            check_manifest_generation(folder, rec)
        except RuntimeError as e:
            raise ValueError(str(e)) from e
    return dict(conf)


def _check_generation(path: Path, conf: dict[str, Any]) -> None:
    import json

    from world2.eval.relocalize_real import key_differences
    from world2.sim.generation import GENERATION_FILE, RolloutSettings

    record = path.parent / "rollouts" / GENERATION_FILE
    if not record.is_file():
        return
    try:
        made = json.loads(record.read_text(encoding="utf-8"))["settings"]
        diffs = key_differences(made, RolloutSettings.from_cfg(conf).identity())
    except (OSError, ValueError, LookupError, TypeError, ArithmeticError, AttributeError, RuntimeError) as e:
        raise ValueError(  # the kind of error only: its text can repeat a value of the config
            f"rollouts manifest {path}: its config cannot be compared with the generation record {record} "
            f"({type(e).__name__})"
        ) from None
    if diffs:
        more = f" and {len(diffs) - 8} more" if len(diffs) > 8 else ""
        raise ValueError(
            f"rollouts manifest {path}: its config is not the one the rollouts beside it were made with "
            f"({', '.join(diffs[:8])}{more} differ from {record.name}); the manifest is that of a later run which "
            "made no rollout there. Run the rollouts stage again with the settings of the record, or use a "
            "rollouts run whose manifest reads done."
        )


def rollouts_config_sha256(rollout_cfg: dict[str, Any]) -> str:
    """SHA-256 of the planning keys of a rollouts config (``ROLLOUT_PLAN_KEYS``), canonical JSON, sorted keys;
    other keys (``scene_meta``, ``n_rollouts`` …) do not change it."""
    from world2.common.io import sha256_json

    return sha256_json({k: rollout_cfg[k] for k in ROLLOUT_PLAN_KEYS if k in rollout_cfg})


def critic_plan_config(
    program: SceneProgram, cfg: dict[str, Any], rollout_cfg: dict[str, Any], ranked: Path | None
) -> tuple[dict[str, Any], Any]:
    """``(pcfg, rcfg)``: the critic part of the edit config as ``_edit_critic`` builds it, from local files:
    ``critic_objects_ids`` (source ``config``), else the ranked sidecar (``ranked_file``), else the fallback list
    (``fallback``; no counts of Gaussians, noted under ``objects_note``); ``rcfg`` is ``pair_rollout_config`` of the
    rollouts config."""
    from world2.eval import edit_critic as crit
    from world2.eval.edit_pick import load_ranked

    pcfg: dict[str, Any] = {
        **cfg,
        "scan": None,
        "objects_source": "fallback",
        "scan_sha256": None,
        "objects_ids": None,
    }
    rcfg = crit.pair_rollout_config(rollout_cfg, cfg)
    if cfg.get("critic_objects_ids") is not None:
        pcfg.update(objects_source="config", objects_ids=crit.config_object_ids(program, cfg["critic_objects_ids"]))
    elif ranked is not None:
        rec = load_ranked(ranked, program.sha())
        pcfg.update(scan={"ranked": rec["ranked"]}, objects_source="ranked_file", scan_sha256=rec.get("scan_sha256"))
    return pcfg, rcfg


DRY_WINDOW = (0, 10**9)  # every frame: the scored window needs the encoder (CRITIC_NOT_INCLUDED)


def plan_critic(program: SceneProgram, cfg: dict[str, Any], rcfg: Any) -> dict[str, Any]:
    """Every slot's tries until its first pair passing the checks a dry plan can make (``critic_pairs`` slots,
    ``critic_max_tries`` tries, as ``run_pairs``). ``cfg`` carries ``scan`` / ``objects_source`` as the stage
    gives them; without counts of Gaussians the fallback list is not filtered by ``critic_min_gaussians``."""
    from world2.eval import edit_critic as crit

    chosen = crit.choose_objects(program, cfg, None)
    objects = chosen["objects"]
    if chosen["objects_source"] == "fallback":
        chosen["objects_note"] = "no ranked list: fallback objects, not filtered by critic_min_gaussians (no splat)"
    out: dict[str, Any] = {**chosen, "min_valid": crit.A11_MIN_VALID, "not_included": list(CRITIC_NOT_INCLUDED)}
    if not objects:
        return {**out, "n_valid": 0, "tries": [], "per_class": {}, "pass": False}
    n_slots = int(cfg.get("critic_pairs", 24))
    slots = crit.pair_specs(n_slots, int(cfg.get("critic_max_tries", 3 * n_slots)), objects)
    settle_s = float(cfg.get("settle_s", 2.0))
    gate_m = float(cfg.get("settle_gate_m", crit.SETTLE_GATE_M))
    rows: list[dict[str, Any]] = []
    for tries in slots:
        for spec in tries:
            res = crit.plan_pair(program, spec, rcfg, settle_s, gate_m, window_frames=DRY_WINDOW)
            rows.append({"pair_id": spec.pair_id, "cls": spec.cls, "object_id": spec.object_id, **res.record()})
            if res.reason is None:
                break
    per_class: dict[str, Any] = {}
    for c in crit.IMPOSSIBLE_CLASSES:
        mine = [r for r in rows if r["cls"] == c]
        reasons: dict[str, int] = {}
        for r in mine:
            if r["reason"] is not None:
                reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        per_class[c] = {
            "tries": len(mine),
            "valid": sum(1 for r in mine if r["reason"] is None),
            "reasons": dict(sorted(reasons.items())),
        }
    n_valid = sum(1 for r in rows if r["reason"] is None)
    return {**out, "n_valid": n_valid, "per_class": per_class, "tries": rows, "pass": n_valid >= crit.A11_MIN_VALID}
