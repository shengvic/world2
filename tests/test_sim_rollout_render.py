import numpy as np
import pytest

from world2.capture.synthetic import simroom_program
from world2.render.compositor import SceneAssets, compose, render_rollout
from world2.sim.actions import FollowPath, Freeze, Push, Timeline
from world2.sim.cameras import first_person_camera, follow_camera, orbit_path
from world2.sim.occupancy import occupancy_from_program
from world2.sim.planner import plan_path
from world2.sim.rollout import Rollout, RolloutConfig, camera_fn_for, random_navigation_timeline, run_rollout
from world2.sim.world import World


def test_occupancy_and_astar() -> None:
    prog = simroom_program()
    grid = occupancy_from_program(prog, 0.1, inflate=0.35)
    assert grid.occupied.mean() < 0.9 and not grid.is_free(np.array([-1.8, 1.4]))  # bed is occupied
    path = plan_path(grid, np.array([0.0, 1.0]), np.array([2.2, -1.0]))
    assert path is not None and len(path) >= 2
    for p in path:
        assert grid.is_free(p) or np.allclose(p, [2.2, -1.0])


def test_timeline_executor_moves_robot_and_pushes() -> None:
    prog = simroom_program()
    w = World.from_program(prog)
    w.set_robot_pose(np.array([0.0, 1.0, 0.0]), 0.0)
    tl = (
        Timeline()
        .add(0.0, FollowPath([np.array([1.0, 1.0])]))
        .add(0.5, Push(7, np.array([3.0, 0.0, 0.0])))
        .add(1.0, Freeze(0.5))
    )
    cfg = RolloutConfig(fps=8, duration_s=2.0, image_w=32, image_h=24, camera="follow")
    ro = run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, np.random.default_rng(0)))
    assert ro.n_frames == 16 and ro.action.shape == (16, 2) and ro.action[0, 0] > 0.5
    assert ro.robot_base[-1, 0] > ro.robot_base[0, 0] + 0.3
    assert len(ro.events) == 3


def test_rollout_determinism_and_io(tmp_path) -> None:  # type: ignore[no-untyped-def]
    prog = simroom_program()
    outs = []
    for _ in range(2):
        w = World.from_program(prog)
        w.settle(0.5)
        rng = np.random.default_rng(3)
        cfg = RolloutConfig(fps=8, duration_s=1.5, image_w=32, image_h=24, camera="first", seed=3)
        tl, info = random_navigation_timeline(prog, w, cfg, rng)
        outs.append(run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info))
    assert np.array_equal(outs[0].obj_pose, outs[1].obj_pose) and np.array_equal(outs[0].action, outs[1].action)
    outs[0].save(tmp_path / "r")
    back = Rollout.load(tmp_path / "r")
    assert back.n_frames == outs[0].n_frames and back.meta["camera"] == "first" and len(back.cameras) == back.n_frames


def test_rollout_cameras_stay_in_free_space() -> None:
    """Follow / orbit / fixed eyes never sit inside walls or object footprints (real rooms put
    furniture where the naive eye would be), and navigation goals are far enough to keep driving."""
    from world2.sim.rollout import camera_grid, free_eye

    prog = simroom_program()
    grid = camera_grid(prog)
    xmin, xmax, ymin, ymax = prog.bounds()
    for cam_kind in ("orbit", "fixed", "follow"):
        for seed in range(4):
            rng = np.random.default_rng(seed)
            w = World.from_program(prog)
            cfg = RolloutConfig(fps=4, duration_s=3.0, image_w=32, image_h=24, camera=cam_kind, seed=seed)
            tl, info = random_navigation_timeline(prog, w, cfg, rng)
            ro = run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info)
            for c in ro.cameras:
                p = c.position
                assert grid.is_free(p[:2]), (cam_kind, seed, c.name, p)
                assert xmin < p[0] < xmax and ymin < p[1] < ymax
            assert np.linalg.norm(np.asarray(info["goal"]) - np.asarray(info["start"])) >= 1.0
    # pulling an eye out of a wall lands on a free cell on the way to the target
    bad = np.array([xmin - 0.3, (ymin + ymax) / 2, 1.2])
    tgt = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    assert not grid.is_free(bad[:2]) and grid.is_free(free_eye(grid, bad, tgt)[:2])


def test_coverage_mask_keeps_robot_and_cameras_in_covered_space() -> None:
    """Gaussians only over the x < 0 half of SimRoom: navigation and every camera stay there."""
    from world2.sim.occupancy import coverage_grid, occupancy_from_program

    prog = simroom_program()
    xmin, xmax, ymin, ymax = prog.bounds()
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(xmin, 0.0, 20000), rng.uniform(ymin, ymax, 20000), rng.uniform(0, 2, 20000)])
    cov = coverage_grid(prog, pts)
    occ = occupancy_from_program(prog, 0.1, blocked=cov)
    assert not occ.is_free(np.array([xmax - 0.3, 0.0])) and cov.occupied.mean() > 0.4
    for cam_kind in ("follow", "orbit", "first"):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            w = World.from_program(prog)
            cfg = RolloutConfig(fps=4, duration_s=3.0, image_w=32, image_h=24, camera=cam_kind, seed=seed)
            tl, info = random_navigation_timeline(prog, w, cfg, rng, blocked=cov)
            ro = run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng, cov), meta=info)
            assert info["start"][0] < 0.0 and info["goal"][0] < 0.0 and ro.robot_base[:, 0].max() < 0.3
            assert all(c.position[0] < 0.3 for c in ro.cameras), cam_kind


def test_camera_helpers() -> None:
    cams = orbit_path(np.zeros(3), 2.0, 1.5, 5, 32, 24)
    assert len(cams) == 5 and all(np.isclose(np.linalg.norm(c.position[:2]), 2.0) for c in cams)
    f = follow_camera(np.array([1, 1, 0.0]), 0.0, 32, 24)
    assert f.position[0] < 1.0 and f.forward[0] > 0.5
    fp = first_person_camera(np.array([1, 1, 0.0]), np.pi / 2, 32, 24)
    assert fp.forward[1] > 0.9


@pytest.mark.slow
def test_compositor_moves_dynamic_objects(simroom, renderer) -> None:  # type: ignore[no-untyped-def]
    prog = simroom.program
    assets = SceneAssets.from_program(prog, simroom.gaussians, spacing=0.2)
    assert set(assets.dynamic) == {2, 6, 7} and assets.robot is not None
    box = prog.object_by_id(7)
    cam = simroom.cameras[0]
    base = {o.id: (np.asarray(o.pose.pos), np.asarray(o.pose.quat)) for o in prog.objects}
    moved = dict(base)
    moved[7] = (np.asarray(box.pose.pos) + np.array([0.0, 0.0, 1.0]), np.asarray(box.pose.quat))
    f0 = compose(assets, base, None, cam, renderer, modes=("rgb", "seg"))
    f1 = compose(assets, moved, None, cam, renderer, modes=("rgb", "seg", "proxy"))
    assert f0.seg is not None and f1.seg is not None and f1.proxy is not None
    assert (f0.seg == 7).sum() > 0 and not np.array_equal(f0.seg == 7, f1.seg == 7)


@pytest.mark.slow
def test_render_rollout_writes_outputs(tmp_path, simroom, renderer) -> None:  # type: ignore[no-untyped-def]
    prog = simroom.program
    w = World.from_program(prog)
    cfg = RolloutConfig(fps=4, duration_s=1.0, image_w=32, image_h=24, camera="follow")
    ro = run_rollout(w, Timeline(), cfg, camera_fn_for(cfg, prog, np.random.default_rng(0)))
    assets = SceneAssets.from_program(prog, simroom.gaussians, spacing=0.2)
    paths = render_rollout(ro, assets, renderer, tmp_path / "r", modes=("rgb", "depth", "proxy", "seg"))
    assert {"rgb", "proxy", "depth", "seg"} <= set(paths)
    from world2.common.io import load_npz, read_mp4

    assert read_mp4(paths["rgb"]).shape[0] == 4 and load_npz(paths["seg"])["seg"].shape == (4, 24, 32)


def test_drive_segments_replay_open_loop_and_respect_the_grid() -> None:
    """``Drive`` commands run for their duration (frame-aligned) and a grid-checked executor keeps
    the base on free cells while still applying the rotation."""
    from world2.sim.actions import Drive, Executor
    from world2.sim.rollout import robot_grid

    prog = simroom_program()
    grid = robot_grid(prog)
    w = World.from_program(prog)
    w.set_robot_pose(np.array([0.0, 1.0, 0.0]), 0.0)
    tl = Timeline().add(0.0, Drive(0.5, 0.0, 0.5)).add(0.5, Drive(0.0, 1.0, 0.5)).add(1.0, Drive(0.0, 0.0, 0.5))
    ex = Executor(w, tl, fps=4, grid=grid)
    acts = np.stack([ex.frame() for _ in range(6)])
    assert np.allclose(acts[:2], [0.5, 0.0]) and np.allclose(acts[2:4], [0.0, 1.0]) and np.allclose(acts[4:], 0.0)
    assert ex.n_blocked == 0
    # driving straight into the wall: the position stops at the last free cell, the yaw still changes
    w2 = World.from_program(prog)
    w2.set_robot_pose(np.array([0.0, 1.0, 0.0]), 0.0)
    ex2 = Executor(w2, Timeline().add(0.0, Drive(1.0, 0.3, 20.0)), fps=4, grid=grid)
    for _ in range(80):
        ex2.frame()
    pos, yaw = w2.robot_pose()
    assert ex2.n_blocked > 0 and grid.is_free(pos[:2]) and abs(yaw) > 0.5


@pytest.mark.slow
def test_sampled_rollouts_are_diverse_collision_free_and_deterministic() -> None:
    """The policy mix (A* from a random heading + random walks) turns, stops, varies its speed,
    never enters an occupied cell, and replays bit-exactly for a seed; the pure straight-path
    policy the first real rollouts used barely turns."""
    from world2.sim.rollout import action_stats, robot_grid, sample_timeline

    prog = simroom_program()
    grid = robot_grid(prog)
    acts, policies, replays = [], [], []
    for seed in range(12):
        for rep in range(2):
            rng = np.random.default_rng(seed)
            w = World.from_program(prog)
            cfg = RolloutConfig(fps=6, duration_s=4.0, image_w=32, image_h=24, camera="first", seed=seed)
            tl, info = sample_timeline(prog, w, cfg, rng, grid=grid)
            ro = run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info, grid=grid)
            if rep == 0:
                acts.append(ro.action)
                policies.append(info["policy"])
                assert all(grid.is_free(p[:2]) for p in ro.robot_base), (seed, info)
                assert ro.meta["n_blocked_steps"] == 0 or info["policy"] == "astar"
                if info["policy"] == "walk":
                    assert ro.meta["n_blocked_steps"] == 0 and sum(info["segments"].values()) >= 2
            else:
                replays.append(np.array_equal(ro.action, acts[-1]))
    assert all(replays)
    assert {"astar", "walk"} <= set(policies)
    s = action_stats(np.concatenate(acts))
    assert 0.15 <= s["turning_frac"] <= 0.75, s
    assert s["stopped_frac"] > 0.02 and s["full_speed_frac"] < 0.6, s
    assert sum(h > 0 for h in s["speed_hist"]) >= 4 and abs(sum(s["speed_hist"]) - 1) < 1e-3, s
    # the old protocol (A* only, facing the path) for comparison: almost no turning
    old = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        w = World.from_program(prog)
        cfg = RolloutConfig(
            fps=6, duration_s=4.0, image_w=32, image_h=24, camera="first", seed=seed, random_heading=False
        )
        tl, info = random_navigation_timeline(prog, w, cfg, rng, grid=grid)
        old.append(run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info, grid=grid).action)
    assert action_stats(np.concatenate(old))["turning_frac"] < s["turning_frac"]


def test_press_rollouts_record_blocked_steps_and_stand_still_on_them() -> None:
    """``blocked_frac`` 1: every rollout is a press walk whose blocked steps the executor records
    (per-frame ``blocked`` flag, ``n_blocked_steps``), the robot's pose stays put on them (only the
    rotation changes) under a non-zero forward command, the pre-simulation predicts the count exactly,
    the replay is bit-exact, and ``blocked_frac`` 0 reproduces the v5 mix bit-exactly."""
    from world2.sim.rollout import action_stats_for, obstacle_heading, robot_grid, sample_timeline

    prog = simroom_program()
    grid = robot_grid(prog)
    total_blocked = 0
    total_frames = 0
    for seed in range(6):
        outs = []
        for _rep in range(2):
            rng = np.random.default_rng(seed)
            w = World.from_program(prog)
            cfg = RolloutConfig(
                fps=6, duration_s=5.0, image_w=32, image_h=24, camera="first", seed=seed, blocked_frac=1.0
            )
            tl, info = sample_timeline(prog, w, cfg, rng, grid=grid)
            outs.append((run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info, grid=grid), info))
        ro, info = outs[0]
        assert info["policy"] == "press" and info["segments"]["press"] >= 1
        assert ro.blocked is not None and ro.blocked.shape == (ro.n_frames,) and ro.blocked.dtype == bool
        assert ro.blocked.sum() == ro.meta["n_blocked_steps"] == info["blocked_expected"] > 0, (seed, info)
        for k in np.flatnonzero(ro.blocked):
            assert abs(ro.action[k, 0]) > 0.3  # a forward command …
            if k + 1 < ro.n_frames:
                assert np.allclose(ro.robot_base[k + 1, :3], ro.robot_base[k, :3])  # … with no motion
        assert all(grid.is_free(p[:2]) for p in ro.robot_base)
        moved = np.linalg.norm(np.diff(ro.robot_base[:, :2], axis=0), axis=1)
        assert (moved[~ro.blocked[:-1] & (np.abs(ro.action[:-1, 0]) > 0.05)] > 1e-6).all()  # free forward steps move
        assert np.array_equal(ro.action, outs[1][0].action) and np.array_equal(ro.blocked, outs[1][0].blocked)
        assert np.array_equal(ro.robot_base, outs[1][0].robot_base)
        total_blocked += int(ro.blocked.sum())
        total_frames += ro.n_frames
    assert 0.1 <= total_blocked / total_frames <= 0.7, total_blocked / total_frames
    # the v5 mix is untouched: blocked_frac 0 draws the same policies and actions as before
    for seed in range(4):
        acts = []
        for frac in (0.0, None):
            rng = np.random.default_rng(seed)
            w = World.from_program(prog)
            kw = {} if frac is None else {"blocked_frac": frac}
            cfg = RolloutConfig(fps=6, duration_s=3.0, image_w=32, image_h=24, camera="first", seed=seed, **kw)
            tl, info = sample_timeline(prog, w, cfg, rng, grid=grid)
            plain = run_rollout(w, tl, cfg, camera_fn_for(cfg, prog, rng), meta=info, grid=grid)
            assert info["policy"] in ("astar", "walk") and plain.blocked is not None
            acts.append(plain.action)
        assert np.array_equal(acts[0], acts[1])
    # the obstacle heading points at an occupied cell within reach
    xy = np.array([0.0, 1.0])
    psi = obstacle_heading(grid, xy, np.random.default_rng(0))
    assert psi is not None
    u = np.array([np.cos(psi), np.sin(psi)])
    assert any(not grid.is_free(xy + d * u) for d in np.arange(0.05, 3.0, 0.05))
    # save / load round trip and the dataset statistics
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        from pathlib import Path

        d = Path(td) / "r00000"
        ro.save(d)
        back = Rollout.load(d)
        assert back.blocked is not None and np.array_equal(back.blocked, ro.blocked)
        stats = action_stats_for([d])
        assert stats["n_blocked_steps"] == int(ro.blocked.sum()) and stats["n_blocked_rollouts"] == 1
        assert abs(stats["blocked_frac"] - ro.blocked.mean()) < 1e-9 and stats["policies"] == {"press": 1}
