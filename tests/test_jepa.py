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
    g = out["per_goal"][0]
    assert g["steps"] == 3 and len(g["latent_dist_trace"]) == 3 and g["latent_dist_min"] <= g["latent_dist_first"]
    assert g["travelled_m"] + g["n_blocked_moves"] * 0.0 >= 0.0 and "yaw_off" in g
    assert (
        len(g["plan_goal_dist_trace"]) == 3 and g["pose_err_1step_m"] is not None and out["mean_pose_err_1step_m"] >= 0
    )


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
