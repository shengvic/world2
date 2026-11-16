"""A small SimRoom workspace with finished proxy and rollouts artifacts (ruling 26), for the viewer
tests and ``world2 viewer synth-workspace``. CPU only, a few seconds. ``make_simroom_edit`` adds an edit
output to it with S3's own edit stage (ruling 30)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from world2.capture.synthetic import SimRoomSpec, make_simroom, simroom_program
from world2.common.budget import TimeBudget
from world2.common.io import load_json
from world2.common.paths import Workspace
from world2.kaggle.artifacts import write_manifest
from world2.sim.rollout import RolloutConfig, camera_fn_for, robot_grid, run_rollout, sample_timeline
from world2.sim.world import World

SCENE = "simroom"
FPS = 8
# S3 Task 4's stage-test values (ruling 24): a CPU renderer and small clips
EDIT_TEST_OVERRIDES = ("renderer=cpu", "image_w=48", "image_h=36", "orbit_views=4", "drive_frames=16", "fps=8")


def make_simroom_workspace(
    root: Path | str,
    n_rollouts: int = 2,
    frames: int = 8,
    spacing: float = 0.25,
    image_w: int = 32,
    image_h: int = 24,
) -> Workspace:
    ws = Workspace(Path(root))
    program = simroom_program()
    spec = SimRoomSpec(spacing=spacing, image_w=image_w, image_h=image_h, n_ring=2, n_corner=0)
    room = make_simroom(spec)

    proxy = ws.artifacts / "proxy" / SCENE
    proxy.mkdir(parents=True, exist_ok=True)
    program.save(proxy / "scene_program.json")
    room.gaussians.save_pt(proxy / "splats.pt")
    write_manifest(proxy, "proxy", SCENE, "done", {"synthetic": True, "spacing": spacing}, [])

    rollouts = ws.artifacts / "rollouts" / SCENE
    grid = robot_grid(program)
    for i in range(n_rollouts):
        rng = np.random.default_rng(i)
        cfg = RolloutConfig(fps=FPS, duration_s=frames / FPS, camera="follow", image_w=image_w, image_h=image_h, seed=i)
        world = World.from_program(program)
        world.settle(cfg.settle_s)
        tl, info = sample_timeline(program, world, cfg, rng, grid=grid)
        ro = run_rollout(world, tl, cfg, camera_fn_for(cfg, program, rng), meta={"index": i, **info}, grid=grid)
        ro.save(rollouts / "rollouts" / f"r{i:05d}")
    write_manifest(rollouts, "rollouts", SCENE, "done", {"n_rollouts": n_rollouts, "frames": frames}, [])
    return ws


def make_simroom_edit(ws: Workspace, edits_path: Path | str) -> Path:
    """Run S3's edit stage (``stage_edit``, as ``world2 edit`` does) on ``ws`` with ``edits_path``; return the
    edit folder ``artifacts/edit/simroom/<name>/``. Refuses (``ValueError``) unless the stage index marks the edit
    complete with its source unchanged."""
    from world2 import stages

    overrides = [f"edits={Path(edits_path).resolve()}", *EDIT_TEST_OVERRIDES]
    stages.run("edit", SCENE, stages.load_stage_config("edit", SCENE, overrides), ws, TimeBudget.unlimited())
    stage_dir = ws.artifacts / "edit" / SCENE
    index = load_json(stage_dir / "metrics.json")
    name = str(load_json(Path(edits_path))["name"])
    entry = index.get("edits", {}).get(name, {})
    if entry.get("complete") is not True or entry.get("source_unchanged") is not True:
        reasons = load_json(stage_dir / name / "metrics.json").get("incomplete_reason")
        raise ValueError(f"edit {name!r} on the SimRoom workspace is not complete and clean: {entry}; {reasons}")
    return stage_dir / name
