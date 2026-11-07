from pathlib import Path

import numpy as np
import torch

from world2.common.io import save_npz
from world2.jepa.critic import auroc, corrupt_latents, energy
from world2.jepa.data import LatentWindowDataset
from world2.jepa.encoder import TinyEncoder, pool_tokens
from world2.jepa.planner import CemConfig, cem_plan
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig, block_causal_mask, copy_last_baseline
from world2.jepa.train import TrainConfig, load_predictor, train_predictor


def _fake_latents(dir_: Path, n_clips: int = 3, t: int = 12, n: int = 16, d: int = 8, poses: bool = True) -> None:
    rng = np.random.default_rng(0)
    dir_.mkdir(parents=True, exist_ok=True)
    for i in range(n_clips):
        a = rng.uniform(-1, 1, size=(t, 2)).astype(np.float32)
        z = np.zeros((t, n, d), np.float32)
        z[0] = rng.normal(size=(n, d))
        pose = np.zeros((t, 3), np.float32)
        pose[0] = [rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-np.pi, np.pi)]
        for k in range(1, t):  # simple controllable dynamics: latents drift with the action
            z[k] = (
                z[k - 1]
                + 0.3 * np.concatenate([np.tile(a[k - 1], d // 2)] * 1)[None, :d]
                + 0.01 * rng.normal(size=(n, d))
            )
            # the robot drives like a differential drive: 0.2 m per unit speed, 0.3 rad per unit turn
            x, y, yaw = pose[k - 1]
            pose[k] = [
                x + 0.2 * a[k - 1, 0] * np.cos(yaw),
                y + 0.2 * a[k - 1, 0] * np.sin(yaw),
                yaw + 0.3 * a[k - 1, 1],
            ]
        if poses:
            save_npz(dir_ / f"r{i}.npz", z=z.astype(np.float16), action=a, pose=pose)
        else:
            save_npz(dir_ / f"r{i}.npz", z=z.astype(np.float16), action=a)
    from world2.common.io import save_json

    save_json(dir_ / "norm.json", {"mean": [0.0] * d, "std": [1.0] * d})


def test_tiny_encoder_shapes_and_determinism() -> None:
    enc = TinyEncoder(latent_dim=16)
    frames = torch.rand(2, 6, 3, 48, 64)
    z = enc.encode(frames)
    assert z.shape == (2, 3, 16, 16)
    assert torch.allclose(z, TinyEncoder(latent_dim=16).encode(frames))
    pooled = pool_tokens(torch.rand(1, 2, 64, 5), (8, 8), (2, 2))
    assert pooled.shape == (1, 2, 4, 5)


def test_block_causal_mask() -> None:
    m = block_causal_mask(3, 2)
    assert m.shape == (6, 6) and not m[0, 1] and m[0, 2] and not m[5, 0]


def test_predictor_learns_simple_dynamics(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lat = tmp_path / "latents"
    _fake_latents(lat)
    ds = LatentWindowDataset(lat, context=2, horizon=3)
    assert len(ds) > 0 and ds.action_dim == 2 and ds.has_pose
    m = train_predictor(
        TrainConfig(steps=120, batch_size=8, context=2, horizon=3, log_every=60, checkpoint_every=60, lr=1e-3),
        PredictorConfig(d_model=32, n_layers=2, n_heads=4),
        lat,
        tmp_path / "pred",
    )
    assert m["complete"] and len(m["horizon"]["predictor"]) == 3
    assert m["horizon"]["improvement_at_h"][0] > 0.2  # beats copy-last by a wide margin at h=1
    assert (
        m["pose"]["available"]
        and len(m["pose"]["pos_m"]) == 3
        and m["pose"]["pos_m_at_horizon"] < m["pose"]["moved_m"][-1]
    )
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    assert ck["pose_trained"] and model.pose_head is not None
    z, a, _p = ds[0]
    base = copy_last_baseline(z[None, :2], 3)
    assert base.shape == (1, 3, 16, 8)
    plan = cem_plan(model, z[:2], z[-1], CemConfig(horizon=3, n_samples=16, n_elite=4, n_iter=2))
    seq, cost = plan.actions, plan.cost
    assert seq.shape == (3, 2) and np.isfinite(cost) and plan.pose is not None and plan.pose.shape == (3, 4)
    seq2 = cem_plan(
        model, z[:2], z[-1], CemConfig(horizon=3, n_samples=16, n_elite=4, n_iter=2, action_low=[0.0, -1.0])
    ).actions
    assert float(seq2[:, 0].min()) >= 0.0  # per-dimension bounds: forward-only speed
    e_real = energy(model, z, a)
    zc, ac = corrupt_latents(z.numpy(), a.numpy(), "wrong_actions", np.random.default_rng(123))
    e_bad = energy(model, torch.from_numpy(zc), torch.from_numpy(ac))
    assert e_bad > e_real
    assert auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 1.0


def test_predictor_resume(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lat = tmp_path / "latents"
    _fake_latents(lat)
    cfg = TrainConfig(steps=20, batch_size=4, context=2, horizon=2, checkpoint_every=10, log_every=10)
    train_predictor(cfg, PredictorConfig(d_model=16, n_layers=1, n_heads=2), lat, tmp_path / "p")
    m2 = train_predictor(
        cfg.model_copy(update={"steps": 30}), PredictorConfig(d_model=16, n_layers=1, n_heads=2), lat, tmp_path / "p"
    )
    assert m2["steps"] == 30
    model = ActionConditionedPredictor(PredictorConfig(d_model=16, n_layers=1, n_heads=2, latent_dim=8))
    out = model(torch.zeros(1, 4, 16, 8), torch.zeros(1, 4, 2))
    assert out.shape == (1, 4, 16, 8)


def test_cem_uses_past_actions_and_goal_clip_moves() -> None:
    from world2.capture.synthetic import simroom_program
    from world2.eval.planning_eval import goal_frames
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets
    from world2.sim.world import World

    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))
    z_ctx, z_goal = torch.randn(3, 4, 8), torch.randn(4, 8)
    cfg = CemConfig(horizon=2, n_samples=8, n_elite=2, n_iter=1)
    p0 = cem_plan(m, z_ctx, z_goal, cfg)
    p1 = cem_plan(m, z_ctx, z_goal, cfg, past_actions=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    seq0, c0, seq1, c1 = p0.actions, p0.cost, p1.actions, p1.cost
    assert seq0.shape == (2, 2) and seq1.shape == (2, 2) and c0 != c1  # the known history changes the prediction
    seq2 = cem_plan(m, z_ctx, z_goal, cfg, past_actions=torch.tensor([[0.0, 1.0]])).actions  # shorter history: padded
    assert seq2.shape == (2, 2)
    prog = simroom_program()
    from world2.capture.synthetic import SimRoomSpec, make_simroom

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    r = CpuSplatRenderer()
    goal = np.array([0.5, 0.5])
    moving = goal_frames(World.from_program(prog), goal, 0.3, 2, assets, r, (32, 24), step_m=0.2)
    static = goal_frames(World.from_program(prog), goal, 0.3, 2, assets, r, (32, 24), step_m=0.0)
    assert moving.shape == (2, 24, 32, 3) and moving.dtype == np.uint8
    assert np.array_equal(static[0], static[1]) and not np.array_equal(moving[0], moving[1])
    assert np.array_equal(moving[1], static[1])  # both clips end at the goal view


def test_planning_success_runs_closed_loop_with_training_context() -> None:
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0))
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
        n_goals=1,
        max_steps=3,
        fps=4,
        image=(32, 24),
        cem=CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_weight=2.0, heading_weight=0.3),
        context=3,
        goal_clip=True,
        clip_len=8,
    )
    assert out["n_goals"] == 1 and out["context"] == 3 and out["goal_clip"] and out["clip_len"] == 8
    assert out["metric_goal"] and out["cem"]["pose_weight"] == 2.0
    assert out["localization"] == "deadreckon" and out["waypoints"] and out["cem"]["collision_weight"] == 0.0
    g = out["per_goal"][0]
    assert g["steps"] == 3 and len(g["latent_dist_trace"]) == 3 and g["latent_dist_min"] <= g["latent_dist_first"]
    assert g["travelled_m"] + g["n_blocked_moves"] * 0.0 >= 0.0 and "yaw_off" in g
    assert (
        len(g["plan_goal_dist_trace"]) == 3 and g["pose_err_1step_m"] is not None and out["mean_pose_err_1step_m"] >= 0
    )
    # dead reckoning on an untrained pose head drifts; the eval reports it per step and at the end
    assert len(g["drift_trace"]) == 3 and g["drift_m"] >= 0 and g["drift_deg"] >= 0 and out["mean_drift_m"] >= 0
    assert len(g["goal_pose_trace"]) == 3 and len(g["collision_trace"]) == 3 and g["n_replans"] >= 0
    # the ground-truth-pose ablation on the same goal: no drift by construction
    gt = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        m,
        None,
        max_steps=2,
        fps=4,
        image=(32, 24),
        cem=CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_weight=2.0, collision_weight=1.0),
        context=3,
        clip_len=8,
        localization="gt",
        goals=[(np.array(g["start"]), np.array(g["goal_xy"]))],
    )
    assert gt["localization"] == "gt" and gt["per_goal"][0]["drift_m"] == 0.0 and gt["mean_drift_m"] == 0.0
    assert all(d == 0.0 for d in gt["per_goal"][0]["drift_trace"]) and gt["per_goal"][0]["goal_xy"] == g["goal_xy"]
    # anchoring at the current step with a collision margin: same bookkeeping, margin reported
    cur = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        m,
        None,
        max_steps=3,
        fps=4,
        image=(32, 24),
        cem=CemConfig(
            horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_weight=2.0, collision_weight=4.0, pose_anchor="current"
        ),
        context=3,
        clip_len=8,
        collision_margin_m=0.1,
        goals=[(np.array(g["start"]), np.array(g["goal_xy"]))],
    )
    c0 = cur["per_goal"][0]
    assert cur["cem"]["pose_anchor"] == "current" and cur["collision_margin_m"] == 0.1
    assert (
        len(c0["drift_trace"]) == c0["steps"] and c0["pose_err_1step_m"] is not None and len(c0["collision_trace"]) == 3
    )
    import pytest

    with pytest.raises(ValueError):
        planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, n_goals=1, localization="odometry")


def test_compose_pose_inverts_relative_pose_and_dead_reckoning_tracks_the_truth() -> None:
    """Integrating the pose head's label convention step by step recovers the executed trajectory."""
    from world2.eval.planning_eval import compose_pose, relative_goal
    from world2.jepa.predictor import relative_pose
    from world2.sim.robots import DiffDriveController

    pos, yaw = np.array([1.0, -0.5, 0.0]), 0.7
    truth = [np.array([pos[0], pos[1], yaw])]
    for v, w in [(0.8, 0.0), (0.6, 1.2), (0.4, -1.8), (0.8, 0.5), (0.0, 1.0), (0.7, 0.0)]:
        for _ in range(2):
            pos, yaw = DiffDriveController.integrate(pos, yaw, v, w, 1 / 12)
        truth.append(np.array([pos[0], pos[1], yaw]))
    seq = torch.tensor(np.stack(truth), dtype=torch.float64)
    rel = relative_pose(seq).numpy()  # every pose relative to the first, (dx, dy, sin, cos)
    for k in range(len(truth)):
        back = compose_pose(truth[0], rel[k])
        assert np.allclose(back[:2], truth[k][:2], atol=1e-6)
        assert abs((back[2] - truth[k][2] + np.pi) % (2 * np.pi) - np.pi) < 1e-6
    # dead reckoning: compose each one-step relative pose onto the running estimate
    est = truth[0].copy()
    for k in range(1, len(truth)):
        step = relative_pose(seq[k - 1 : k + 1]).numpy()[1]
        est = compose_pose(est, step)
        assert np.allclose(est[:2], truth[k][:2], atol=1e-6)
    # relative_goal is the same transform with the angle instead of (sin, cos)
    g = relative_goal(truth[0], truth[3][:2], float(truth[3][2]))
    assert np.allclose(g[:2], rel[3][:2], atol=1e-5) and abs(np.sin(g[2]) - rel[3][2]) < 1e-5


def test_grid_collision_and_carrot() -> None:
    from world2.eval.planning_eval import carrot, grid_collision
    from world2.sim.occupancy import OccupancyGrid

    occ = np.zeros((20, 20), dtype=bool)
    occ[0:2, 10:12] = True  # x ∈ [1.0, 1.2), y ∈ [0, 0.2)
    grid = OccupancyGrid(np.array([0.0, 0.0]), 0.1, occ)
    coll = grid_collision(grid, np.array([0.0, 0.0, 0.0]))
    pose = torch.tensor(
        [
            [[0.5, 0.05, 0.0, 1.0], [1.05, 0.05, 0.0, 1.0]],  # second step inside the block → 1/2
            [[0.5, 0.05, 0.0, 1.0], [0.6, 0.05, 0.0, 1.0]],  # free → 0
            [[-1.0, 0.05, 0.0, 1.0], [-1.1, 0.05, 0.0, 1.0]],  # out of bounds counts as occupied → 1
        ]
    )
    assert torch.allclose(coll(pose), torch.tensor([0.5, 0.0, 1.0]))
    # the reference frame rotates the predicted poses: facing −y from (1.05, 0.5), 0.45 m ahead is the block
    turned = grid_collision(grid, np.array([1.05, 0.5, -np.pi / 2]))
    ahead = torch.tensor([[[0.45, 0.0, 0.0, 1.0]], [[0.2, 0.0, 0.0, 1.0]]])
    assert torch.allclose(turned(ahead), torch.tensor([1.0, 0.0]))
    path = [np.array([0.0, 0.0]), np.array([2.0, 0.0]), np.array([2.0, 2.0])]
    t, h, final = carrot(path, np.array([0.5, 0.1]), 1.0)
    assert np.allclose(t, [1.5, 0.0]) and abs(h) < 1e-9 and not final
    t, h, final = carrot(path, np.array([1.9, 0.0]), 1.0)  # around the corner: 0.1 m on, 0.9 m up
    assert np.allclose(t, [2.0, 0.9]) and abs(h - np.pi / 2) < 1e-9 and not final
    t, _h, final = carrot(path, np.array([2.0, 1.5]), 1.0)  # within reach: the goal itself
    assert np.allclose(t, [2.0, 2.0]) and final
    assert np.allclose(carrot(path, np.array([0.5, 0.3]), 0.0)[0], [0.5, 0.0])  # lookahead 0 = the projection


def test_waypoints_route_the_goal_pose_around_a_box() -> None:
    """A goal straight behind the table: with waypoints the metric target leaves the straight line and
    stays on free cells; without, the planner is pointed straight through the obstacle."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets
    from world2.sim.occupancy import occupancy_from_program
    from world2.sim.planner import line_free

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0, objects=["table"]))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))
    start, goal = np.array([-1.6, -0.4]), np.array([1.6, -0.4])  # the table (1 × 1 m) sits at (0, −0.4)
    grid = occupancy_from_program(room.program, 0.1, inflate=0.35)
    assert not line_free(grid, grid.world_to_cell(start), grid.world_to_cell(goal))  # straight through the table
    common: dict = dict(
        max_steps=2,
        fps=4,
        image=(32, 24),
        cem=CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_weight=2.0, heading_weight=0.3),
        context=2,
        clip_len=4,
        yaw_noise=0.0,
        localization="gt",
        goals=[(start, goal)],
    )
    with_wp = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, waypoints=True, **common)
    g = with_wp["per_goal"][0]
    assert g["path_corners"] >= 1 and g["n_waypoint_steps"] == 2 and with_wp["waypoints"]
    for t in g["goal_pose_trace"]:
        assert grid.is_free(np.array(t))  # every intermediate goal pose is a free cell of the robot's grid
        assert abs(t[1] + 0.4) > 0.3  # off the straight line through the table
        assert np.linalg.norm(np.array(t) - start) < 1.5  # a carrot ≈ lookahead_m ahead, not the far goal
    without = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, waypoints=False, **common)
    g0 = without["per_goal"][0]
    assert g0["n_waypoint_steps"] == 0 and all(np.allclose(t, goal, atol=1e-3) for t in g0["goal_pose_trace"])


def test_relative_pose_and_errors() -> None:
    from world2.eval.planning_eval import relative_goal
    from world2.jepa.predictor import pose_errors, relative_pose

    # robot at (1, 2) facing +y; one metre ahead is (1, 3) → dx = 1 in its frame; a left turn of 90° → yaw π
    seq = torch.tensor([[1.0, 2.0, np.pi / 2], [1.0, 3.0, np.pi]])
    rel = relative_pose(seq)
    assert torch.allclose(rel[0], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-6)
    assert torch.allclose(rel[1], torch.tensor([1.0, 0.0, 1.0, 0.0]), atol=1e-6)
    g = relative_goal(np.array([1.0, 2.0, np.pi / 2]), np.array([1.0, 3.0]), float(np.pi))
    assert np.allclose(g, [1.0, 0.0, np.pi / 2], atol=1e-6)  # the same goal as the eval expresses it
    pos, yaw = pose_errors(rel[1:], torch.tensor([[1.0, 0.0, 0.0, 1.0]]))
    assert abs(float(pos[0])) < 1e-6 and abs(float(yaw[0]) - np.pi / 2) < 1e-6
    batched = relative_pose(torch.stack([seq, seq]))
    assert batched.shape == (2, 2, 4)


def test_pose_labels_from_rollout_npz_and_pose_gate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from world2.common.se3 import quat_from_yaw
    from world2.eval.jepa_metrics import pose_metrics
    from world2.jepa.data import poses_from_robot_base

    # features without `pose` (the v5 artifact) + rollouts mounted alongside → poses derived at train time
    lat = tmp_path / "latents"
    _fake_latents(lat, poses=False)
    assert not LatentWindowDataset(lat, 2, 3).has_pose
    ro = tmp_path / "rollouts"
    for f in sorted(lat.glob("*.npz")):
        t = 12
        rb = np.zeros((2 * t, 7), np.float32)  # tubelet 2: two frames per latent step
        for k in range(2 * t):
            rb[k, :3] = [0.1 * k, 0.0, 0.0]
            rb[k, 3:] = quat_from_yaw(0.05 * k)
        (ro / f.stem).mkdir(parents=True)
        save_npz(ro / f.stem / "rollout.npz", robot_base=rb, action=np.zeros((2 * t, 2), np.float32))
    p = poses_from_robot_base(rb, t)
    assert p.shape == (t, 3) and np.allclose(p[1], [0.2, 0.0, 0.1], atol=1e-5)  # first frame of each tubelet
    ds = LatentWindowDataset(lat, 2, 3, rollout_dir=ro)
    assert ds.has_pose
    _z, _a, pose = ds[0]
    assert pose.shape == (5, 4) and torch.allclose(pose[0], torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-6)
    # an untrained head misses the 0.3 m gate; the gate reports instead of raising
    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=16, d_model=16, n_layers=1, n_heads=2))
    pm = pose_metrics(m, lat, 2, 3, rollout_dir=ro, gate_m=0.3)
    assert pm["available"] and pm["gate_m"] == 0.3 and isinstance(pm["gate_ok"], bool) and len(pm["pos_m"]) == 3
    assert pose_metrics(m, lat, 2, 3)["gate_ok"] is False  # no poses at all → not available
    m2 = ActionConditionedPredictor(
        PredictorConfig(latent_dim=8, n_tokens=16, d_model=16, n_layers=1, n_heads=2, pose_head=False)
    )
    assert m2.pose_head is None and pose_metrics(m2, lat, 2, 3, rollout_dir=ro)["available"] is False
    assert m2.rollout_with_pose(torch.zeros(1, 2, 16, 8), torch.zeros(1, 3, 2))[1] is None


def test_metric_goal_cost_steers_the_planner(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A predictor whose pose head learned the fake kinematics: with the metric term the planner drives
    toward a goal 0.6 m ahead (positive speed), and away from it when the goal is behind."""
    from world2.jepa.planner import pose_distance

    lat = tmp_path / "latents"
    _fake_latents(lat, n_clips=6, t=16)
    train_predictor(
        TrainConfig(steps=200, batch_size=16, context=2, horizon=3, log_every=100, checkpoint_every=100, lr=2e-3),
        PredictorConfig(d_model=32, n_layers=2, n_heads=4),
        lat,
        tmp_path / "pred",
    )
    model, _ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    ds = LatentWindowDataset(lat, 2, 3)
    z, _a, _p = ds[0]
    cfg = CemConfig(horizon=3, n_samples=64, n_elite=8, n_iter=3, latent_weight=0.0, pose_weight=2.0, action_cost=0.0)
    ahead = cem_plan(model, z[:2], z[-1], cfg, goal_pose=torch.tensor([0.6, 0.0, 0.0]))
    behind = cem_plan(model, z[:2], z[-1], cfg, goal_pose=torch.tensor([-0.6, 0.0, 0.0]))
    assert ahead.parts["metric"] > 0 and ahead.parts["latent"] == 0.0
    assert float(ahead.actions[:, 0].mean()) > 0.3 and float(behind.actions[:, 0].mean()) < -0.3
    assert ahead.pose is not None and float(ahead.pose[-1, 0]) > float(behind.pose[-1, 0])
    # the heading term alone prefers turning toward the goal heading
    turn = cem_plan(
        model,
        z[:2],
        z[-1],
        CemConfig(horizon=3, n_samples=64, n_elite=8, n_iter=3, latent_weight=0.0, heading_weight=1.0, action_cost=0.0),
        goal_pose=torch.tensor([0.0, 0.0, 0.8]),
    )
    assert float(turn.actions[:, 1].mean()) > 0.0
    metric, heading = pose_distance(torch.tensor([[[0.5, 0.0, 0.0, 1.0]]]), torch.tensor([0.5, 0.0, np.pi]))
    assert abs(float(metric[0]) - 0.0) < 1e-6 and abs(float(heading[0]) - 2.0) < 1e-6
    # collision penalty: a wall 0.3 m ahead (predicted dx > 0.3 is "occupied") holds the planner short of
    # the goal it would otherwise drive straight at
    wall_cfg = CemConfig(
        horizon=3,
        n_samples=64,
        n_elite=8,
        n_iter=3,
        latent_weight=0.0,
        pose_weight=2.0,
        action_cost=0.0,
        collision_weight=5.0,
    )
    walled = cem_plan(
        model,
        z[:2],
        z[-1],
        wall_cfg,
        goal_pose=torch.tensor([0.6, 0.0, 0.0]),
        collision=lambda pose: (pose[..., 0] > 0.3).float().mean(dim=1),
    )
    assert "collision" in walled.parts and walled.pose is not None
    assert float(walled.pose[-1, 0]) < float(ahead.pose[-1, 0]) and float(walled.pose[-1, 0]) < 0.45
    assert walled.parts["collision"] <= ahead.parts.get("collision", 0.0) + 5.0 / 3 + 1e-6
    # anchoring at the last context step: the returned poses are the native ones rebased by the head's
    # own estimate of the context motion, and the planner still drives at a goal ahead of *that* frame
    from world2.jepa.planner import context_pose, rebase_pose

    cur_cfg = CemConfig(
        horizon=3,
        n_samples=64,
        n_elite=8,
        n_iter=3,
        latent_weight=0.0,
        pose_weight=2.0,
        action_cost=0.0,
        pose_anchor="current",
    )
    past = _a[:1]
    anchored = cem_plan(model, z[:2], z[-1], cur_cfg, past_actions=past, goal_pose=torch.tensor([0.6, 0.0, 0.0]))
    native = cem_plan(
        model,
        z[:2],
        z[-1],
        cfg,
        past_actions=past,
        prev_actions=anchored.actions,
        goal_pose=torch.tensor([0.6, 0.0, 0.0]),
    )
    ctx_pose = context_pose(model, z[:2], past)
    assert ctx_pose.shape == (4,) and float(anchored.actions[:, 0].mean()) > 0.3
    assert torch.allclose(context_pose(model, z[:1], past[:0]), torch.tensor([0.0, 0.0, 0.0, 1.0]))
    # the same action sequence under both anchors gives poses that differ exactly by the context pose
    _pred, raw = model.rollout_with_pose(z[None, :2], torch.cat([past, anchored.actions], 0)[None])
    assert raw is not None
    assert torch.allclose(rebase_pose(raw[0].float(), ctx_pose), anchored.pose, atol=1e-5)
    assert native.pose is not None and not torch.allclose(native.pose, anchored.pose)
    import pytest

    with pytest.raises(ValueError):
        cem_plan(model, z[:2], z[-1], CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_anchor="start"))


def test_rebase_pose_matches_relative_pose_with_another_reference() -> None:
    from world2.jepa.planner import rebase_pose
    from world2.jepa.predictor import relative_pose

    seq = torch.tensor([[1.0, 2.0, 0.3], [1.5, 2.4, 0.9], [1.2, 3.0, -2.0], [0.4, 2.2, 2.5]], dtype=torch.float64)
    rel0 = relative_pose(seq)  # relative to the first pose
    for j in range(4):
        want = relative_pose(seq, ref=seq[j])
        got = rebase_pose(rel0, rel0[j])
        assert torch.allclose(got, want, atol=1e-9), (j, got, want)
    assert torch.allclose(rebase_pose(rel0, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)), rel0)
