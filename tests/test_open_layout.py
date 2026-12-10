"""Open-ground layout (ADR-009): floor polygon only, no walls, no ceiling — the proxy stage's
``layout: open`` for outdoor scenes such as Mip-NeRF 360 garden — plus the recon / proxy image cap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from world2.capture.synthetic import SimRoomSpec, make_simroom, simroom_program
from world2.proxy.compile_mjcf import compile_mjcf
from world2.proxy.planes import architecture_mask, estimate_open_layout
from world2.proxy.program import Room, SceneProgram
from world2.sim.occupancy import coverage_grid, occupancy_from_program
from world2.sim.world import World


def _open_program() -> SceneProgram:
    return simroom_program(SimRoomSpec(layout="open"))


def test_open_room_schema_mjcf_and_mundo_export(tmp_path: Path) -> None:
    prog = _open_program()
    room = prog.room
    assert room.layout == "open" and room.walls == [] and room.ceiling_height is None
    assert prog.version == 1 and prog.bounds() == (-3.0, 3.0, -2.5, 2.5)
    back = SceneProgram.load(tmp_path / "p.json") if prog.save(tmp_path / "p.json") is None else None
    assert back is not None and back.sha() == prog.sha() and back.room.layout == "open"
    # an old program without the field is still a room
    assert Room.model_validate({"floor_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}).layout == "room"
    xml = compile_mjcf(prog, prog.robots[0])
    assert 'name="floor"' in xml and "wall_" not in xml and 'name="obj_2"' in xml
    geo = prog.to_mundo_geometry()
    layers = {g["layer"] for g in geo}
    assert "floor" in layers and "objects" in layers and not ({"wall", "ceiling"} & layers)
    # only the floor band is architecture
    pts = np.array([[0.0, 0.0, 0.01], [2.9, 0.0, 1.0], [0.0, 2.45, 1.5], [0.0, 0.0, 2.75]])
    assert architecture_mask(pts, room, 0.1).tolist() == [True, False, False, False]
    rect = Room.rectangle(-3, 3, -2.5, 2.5, 2.8)
    assert architecture_mask(pts, rect, 0.1).tolist() == [True, True, True, True]


def test_open_layout_mjcf_loads_settles_and_is_deterministic() -> None:
    from world2.eval.sim_sanity import sim_sanity

    prog = _open_program()
    w = World.from_program(prog)
    rep = w.settle(1.0)
    assert rep.max_penetration < 0.005 and rep.max_speed < 0.05 and len(w.obj_body) == 3
    rep2 = sim_sanity(prog, settle_s=0.5)
    assert rep2["ok"] and rep2["deterministic"]


def test_open_layout_occupancy_is_the_floor_patch_minus_objects() -> None:
    prog = _open_program()
    grid = occupancy_from_program(prog, 0.1)
    free_m2 = float((~grid.occupied).sum()) * grid.resolution**2
    footprints = sum(float(o.bbox_size()[0] * o.bbox_size()[1]) for o in prog.objects)
    assert abs(free_m2 - (30.0 - footprints)) < 1.5, (free_m2, footprints)
    # outside the polygon is occupied (the grid frame adds a 0.5 m margin), inside the open floor is free
    assert not grid.is_free(np.array([3.3, 0.0])) and grid.is_free(np.array([0.9, 0.3]))
    # free = floor polygon ∩ coverage: uncovered half blocked, nothing else
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-3, 0.0, 20000), rng.uniform(-2.5, 2.5, 20000), rng.uniform(0, 1, 20000)])
    cov = coverage_grid(prog, pts)
    occ = occupancy_from_program(prog, 0.1, blocked=cov)
    assert not occ.is_free(np.array([2.0, 0.0])) and occ.is_free(np.array([-1.0, 0.0]))


def test_open_layout_rollouts_and_planning_goals_stay_on_the_lawn() -> None:
    from world2.sim.planner import plan_path
    from world2.sim.rollout import (
        RolloutConfig,
        camera_fn_for,
        camera_grid,
        random_free_point,
        robot_grid,
        run_rollout,
        sample_timeline,
    )

    prog = _open_program()
    xmin, xmax, ymin, ymax = prog.bounds()
    grid = robot_grid(prog)
    cgrid = camera_grid(prog)
    for cam_kind, seed in (("follow", 0), ("first", 1), ("orbit", 2), ("fixed", 3), ("follow", 4)):
        rng = np.random.default_rng(seed)
        w = World.from_program(prog)
        cfg = RolloutConfig(fps=4, duration_s=3.0, image_w=32, image_h=24, camera=cam_kind, seed=seed)
        tl, info = sample_timeline(prog, w, cfg, rng, grid=grid)
        ro = run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info, grid=grid)
        assert all(grid.is_free(p[:2]) for p in ro.robot_base), (cam_kind, seed, info)
        for c in ro.cameras:
            assert cgrid.is_free(c.position[:2]) and xmin < c.position[0] < xmax and ymin < c.position[1] < ymax
    # the planning eval's goal sampler: A*-reachable start/goal pairs 1–3 m apart inside the polygon
    rng = np.random.default_rng(0)
    n_ok = 0
    for _ in range(20):
        start, goal = random_free_point(grid, rng), random_free_point(grid, rng)
        d = float(np.linalg.norm(goal - start))
        if 1.0 <= d <= 3.0 and plan_path(grid, start, goal) is not None:
            n_ok += 1
            assert grid.is_free(start) and grid.is_free(goal)
    assert n_ok >= 5


def test_open_layout_planning_eval_runs() -> None:
    from world2.eval.planning_eval import planning_success
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.planner import CemConfig
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0, layout="open"))
    assert room.program.room.layout == "open" and room.gaussians.object_ids.min() == -1
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))
    out = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        m,
        None,
        n_goals=2,
        max_steps=2,
        fps=4,
        image=(32, 24),
        cem=CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1),
        context=2,
        clip_len=4,
    )
    assert out["n_goals"] == 2 and out["astar_reachable_rate"] == 1.0
    assert out["astar_baseline_kind"] == "executed"
    assert out["astar_success_rate"] == sum(g["astar_execution"]["success"] for g in out["per_goal"]) / 2
    for g in out["per_goal"]:
        assert 1.0 <= g["start_dist"] <= 3.0 and g["astar_path_m"] >= g["start_dist"] - 1e-6


def test_estimate_open_layout_outlines_the_dense_lawn_only() -> None:
    """A dense lawn 8 × 6 m with a sparse scatter of floor points out to ±15 m (grass seen far away),
    a table top at 0.75 m, tree canopies and trunks beyond the lawn: the polygon must outline the
    dense patch, not the scatter or the trees; no walls, no ceiling."""
    rng = np.random.default_rng(0)
    lawn = np.column_stack([rng.uniform(-4, 4, 20000), rng.uniform(-3, 3, 20000), rng.normal(0, 0.01, 20000)])
    far = np.column_stack([rng.uniform(-15, 15, 600), rng.uniform(-15, 15, 600), rng.normal(0, 0.01, 600)])
    table = np.column_stack(
        [rng.uniform(-0.8, 0.8, 4000), rng.uniform(-0.5, 0.5, 4000), 0.75 + rng.normal(0, 0.01, 4000)]
    )
    trees = np.column_stack([rng.uniform(5, 9, 5000), rng.uniform(-6, 6, 5000), rng.uniform(1.5, 6.0, 5000)])
    trunks = np.column_stack([6 + rng.normal(0, 0.05, 500), 2 + rng.normal(0, 0.05, 500), rng.uniform(0, 1.5, 500)])
    pts = np.concatenate([lawn, far, table, trees, trunks])
    room, yaw = estimate_open_layout(pts)
    assert room.layout == "open" and room.walls == [] and room.ceiling_height is None
    assert abs(yaw) < 0.05 or abs(abs(yaw) - np.pi / 2) < 0.05
    xmin, xmax, ymin, ymax = room.bounds()
    w, d = xmax - xmin, ymax - ymin
    assert abs(max(w, d) - 8.0) < 0.7 and abs(min(w, d) - 6.0) < 0.7, room.bounds()
    poly = np.asarray(room.floor_polygon)
    assert len(poly) >= 4
    # convex and counter-clockwise (the Mundo export fan-triangulates, the occupancy grid fills it)
    e1 = np.roll(poly, -1, 0) - poly
    e2 = np.roll(poly, -2, 0) - np.roll(poly, -1, 0)
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert np.all(cross >= -1e-9)
    rect, _ = estimate_open_layout(pts, outline="rect")
    assert len(rect.floor_polygon) == 4 and abs(max(np.ptp(np.asarray(rect.floor_polygon), 0)) - 8.0) < 0.7
    # the stage's occupancy over it: free area ≈ the lawn
    prog = SceneProgram(room=room)
    grid = occupancy_from_program(prog, 0.1)
    assert abs(float((~grid.occupied).sum()) * 0.01 - 48.0) < 6.0


@pytest.mark.slow
def test_image_side_cap_in_dataset_and_proxy_images(capture_dir: Path) -> None:
    from world2.common.camera import load_cameras
    from world2.common.io import read_image
    from world2.recon.dataset import ColmapDataset, cap_image_to_camera, side_cap_scale

    assert side_cap_scale(1297, 840, 1024) == pytest.approx(1024 / 1297) and side_cap_scale(779, 519, 1024) == 1.0
    assert side_cap_scale(100, 50, None) == 1.0 and side_cap_scale(100, 50, 0) == 1.0
    cams = load_cameras(capture_dir / "cameras.json")
    assert cams[0].w == 64 and cams[0].h == 48
    ds = ColmapDataset(capture_dir / "cameras.json", capture_dir / "frames" / "images", "all", max_image_side=32)
    assert ds.downscale == 0.5 and all(c.w == 32 and c.h == 24 for c in ds.cameras)
    item = ds[0]
    assert tuple(item.image.shape) == (24, 32, 3) and item.camera.fx == pytest.approx(cams[0].fx * 0.5)
    # a cap above the image size and an explicit downscale leave the cap unused
    assert (
        ColmapDataset(
            capture_dir / "cameras.json", capture_dir / "frames" / "images", "all", max_image_side=1024
        ).downscale
        == 1.0
    )
    assert (
        ColmapDataset(
            capture_dir / "cameras.json", capture_dir / "frames" / "images", "all", downscale=0.25, max_image_side=32
        ).downscale
        == 0.25
    )
    # the proxy stage caps every view's image to its (resized) camera
    img = read_image(next((capture_dir / "frames" / "images").glob(f"{cams[0].name}.*")))
    cam2, img2 = cap_image_to_camera(cams[0], img, 48)
    assert (cam2.w, cam2.h) == (48, 36) and img2.shape[:2] == (36, 48) and cam2.cx == pytest.approx(cams[0].cx * 0.75)
    cam3, img3 = cap_image_to_camera(cams[0], img, 64)
    assert cam3 is cams[0] and img3 is img


def test_ground_cover_slab_is_architecture() -> None:
    """A SAM segment of the lawn / patio lifts to a wide, low box on the floor (garden proxy v1:
    5.8 × 5.6 × 0.35 m); it is ground, not an object. Furniture and thin rugs behave as before."""
    from world2.proxy.objects import is_architecture

    garden = (-6.2, 4.6, -3.0, 5.0)  # 10.8 × 8 m floor bounding box
    assert is_architecture(np.array([5.78, 5.59, 0.35]), garden, 2.8)
    assert not is_architecture(np.array([1.15, 1.19, 0.2]), garden, 2.8)  # the table
    assert not is_architecture(np.array([1.5, 0.61, 0.38]), garden, 2.8)  # a bench
    room = (-3.0, 3.0, -2.5, 2.5)
    assert not is_architecture(np.array([2.0, 1.6, 0.5]), room, 2.8)  # bed
    assert is_architecture(np.array([5.0, 4.0, 0.1]), room, 2.8)  # rug / floor segment (old rule)
    assert not is_architecture(np.array([5.0, 4.0, 0.6]), room, 2.8)  # a room-sized low platform is kept
    assert is_architecture(np.array([7.7, 0.29, 2.57]), room, 2.8)  # a wall
