from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.utils.data import DataLoader

from world2.common.budget import TimeBudget
from world2.common.io import save_npz
from world2.jepa.critic import auroc, corrupt_latents, energy
from world2.jepa.data import LatentWindowDataset
from world2.jepa.encoder import TinyEncoder, pool_tokens
from world2.jepa.planner import CemConfig, cem_plan
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig, block_causal_mask, copy_last_baseline
from world2.jepa.train import TrainConfig, load_predictor, train_predictor


def _fake_latents(
    dir_: Path, n_clips: int = 3, t: int = 12, n: int = 16, d: int = 8, poses: bool = True, blocked: bool = False
) -> None:
    """Controllable fake latents. With ``blocked`` a step is blocked when the robot drives forward
    (speed > 0.4) while the latent's first feature is positive (a "wall ahead" the model can see):
    the pose then keeps its position (rotation applied) and the latent does not drift, as the
    executor's blocked steps behave; the ``blocked`` label is stored next to ``pose``."""
    rng = np.random.default_rng(0)
    dir_.mkdir(parents=True, exist_ok=True)
    for i in range(n_clips):
        a = rng.uniform(-1, 1, size=(t, 2)).astype(np.float32)
        z = np.zeros((t, n, d), np.float32)
        z[0] = rng.normal(size=(n, d))
        pose = np.zeros((t, 3), np.float32)
        blk = np.zeros(t, np.float32)
        pose[0] = [rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-np.pi, np.pi)]
        for k in range(1, t):  # simple controllable dynamics: latents drift with the action
            hit = blocked and a[k - 1, 0] > 0.4 and z[k - 1, :, 0].mean() > 0
            blk[k - 1] = float(hit)
            drift = 0.0 if hit else 1.0
            z[k] = (
                z[k - 1]
                + drift * 0.3 * np.concatenate([np.tile(a[k - 1], d // 2)] * 1)[None, :d]
                + 0.01 * rng.normal(size=(n, d))
            )
            # the robot drives like a differential drive: 0.2 m per unit speed, 0.3 rad per unit turn
            x, y, yaw = pose[k - 1]
            pose[k] = [
                x + drift * 0.2 * a[k - 1, 0] * np.cos(yaw),
                y + drift * 0.2 * a[k - 1, 0] * np.sin(yaw),
                yaw + 0.3 * a[k - 1, 1],
            ]
        if poses and blocked:
            save_npz(dir_ / f"r{i}.npz", z=z.astype(np.float16), action=a, pose=pose, blocked=blk)
        elif poses:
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


@pytest.mark.parametrize("curve", ["horizon_curve", "pose_curve", "blocked_curve"])
@pytest.mark.parametrize("training", [False, True])
def test_heldout_curve_keeps_inference_and_training_modes(tmp_path: Path, curve: str, training: bool) -> None:
    from world2.jepa import train

    _fake_latents(tmp_path, n_clips=1, t=6, n=4, blocked=True)
    data = LatentWindowDataset(tmp_path, context=2, horizon=2)
    model = ActionConditionedPredictor(
        PredictorConfig(latent_dim=8, n_tokens=4, d_model=16, n_layers=1, blocked_head=True, dropout=0.25)
    ).train(training)
    modes = []
    model.in_proj.register_forward_pre_hook(lambda layer, _: modes.append(layer.training))
    getattr(train, curve)(model, DataLoader(data, batch_size=4), 2, 2, "cpu")
    assert modes and not any(modes)
    assert all(part.training is training for part in model.modules())


def test_interrupted_validation_restores_training_mode() -> None:
    from world2.jepa.train import horizon_curve

    model = ActionConditionedPredictor(PredictorConfig()).train()

    def fail(_: Any) -> None:
        assert not model.training
        raise RuntimeError("interrupted validation")

    with pytest.raises(RuntimeError, match="interrupted validation"):
        horizon_curve(model, DataLoader([0], collate_fn=fail), 2, 2, "cpu")
    assert model.training


@pytest.mark.slow
def test_predictor_learns_simple_dynamics(tmp_path) -> None:  # type: ignore[no-untyped-def]
    lat = tmp_path / "latents"
    _fake_latents(lat)
    ds = LatentWindowDataset(lat, context=2, horizon=3)
    assert len(ds) > 0 and ds.action_dim == 2 and ds.has_pose
    m = train_predictor(
        TrainConfig(steps=300, batch_size=8, context=2, horizon=3, log_every=150, checkpoint_every=150, lr=1e-3),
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
    ds.set_normalization(ck["norm"])
    z, a, _p, _b = ds[0]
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


@pytest.mark.slow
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


@contextmanager
def _update_rates() -> Iterator[list[float]]:
    """The learning rate of every optimizer update made inside the block, read from the optimizer itself."""
    seen: list[float] = []
    handle = register_optimizer_step_pre_hook(lambda opt, *_: seen.append(float(opt.param_groups[0]["lr"])))
    try:
        yield seen
    finally:
        handle.remove()


class _StopAfter(TimeBudget):
    """A budget that runs out after a number of updates (the training loop asks once per update)."""

    def __init__(self, updates: int) -> None:
        super().__init__()
        self.left = updates

    def should_stop(self) -> bool:
        self.left -= 1
        return self.left <= 0


def _cosine_reference(lr: float, steps: int) -> list[float]:
    """PyTorch's own cosine annealing from ``lr`` to zero, one value per update."""
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    rates = []
    for _ in range(steps):
        rates.append(float(opt.param_groups[0]["lr"]))
        opt.step()
        schedule.step()
    return rates


_SMALL = PredictorConfig(d_model=16, n_layers=1, n_heads=2)


def _schedule_cfg(**kw: Any) -> TrainConfig:
    return TrainConfig(batch_size=4, context=2, horizon=2, log_every=100, **{"steps": 10, "lr": 1e-3, **kw})


def test_learning_rate_is_constant_by_default(tmp_path: Path) -> None:
    _fake_latents(tmp_path / "latents")
    with _update_rates() as seen:
        train_predictor(_schedule_cfg(), _SMALL, tmp_path / "latents", tmp_path / "p")
    assert seen == [1e-3] * 10


def test_cosine_schedule_lowers_the_learning_rate_to_the_last_step(tmp_path: Path) -> None:
    _fake_latents(tmp_path / "latents")
    with _update_rates() as seen:
        m = train_predictor(_schedule_cfg(lr_schedule="cosine"), _SMALL, tmp_path / "latents", tmp_path / "p")
    assert m["steps"] == 10
    assert seen == pytest.approx(_cosine_reference(1e-3, 10), rel=1e-9)


def test_cosine_schedule_continues_on_the_same_curve_after_an_interruption(tmp_path: Path) -> None:
    _fake_latents(tmp_path / "latents")
    cfg = _schedule_cfg(lr_schedule="cosine")
    with _update_rates() as seen:
        first = train_predictor(cfg, _SMALL, tmp_path / "latents", tmp_path / "p", _StopAfter(4))
        assert first["steps"] == len(seen) == 4
        train_predictor(cfg, _SMALL, tmp_path / "latents", tmp_path / "p")
    assert seen == pytest.approx(_cosine_reference(1e-3, 10), rel=1e-9)


@pytest.mark.parametrize("change", [{"steps": 20}, {"lr": 2e-3}, {"lr_schedule": "constant"}])
def test_cosine_checkpoint_rejects_another_learning_rate_curve(tmp_path: Path, change: dict[str, Any]) -> None:
    _fake_latents(tmp_path / "latents")
    cfg = _schedule_cfg(lr_schedule="cosine")
    train_predictor(cfg, _SMALL, tmp_path / "latents", tmp_path / "p", _StopAfter(4))
    with pytest.raises(ValueError, match="learning-rate schedule"):
        train_predictor(cfg.model_copy(update=change), _SMALL, tmp_path / "latents", tmp_path / "p")


def test_constant_checkpoint_rejects_a_later_cosine_schedule(tmp_path: Path) -> None:
    _fake_latents(tmp_path / "latents")
    train_predictor(_schedule_cfg(), _SMALL, tmp_path / "latents", tmp_path / "p", _StopAfter(4))
    with pytest.raises(ValueError, match="learning-rate schedule"):
        train_predictor(_schedule_cfg(lr_schedule="cosine"), _SMALL, tmp_path / "latents", tmp_path / "p")


def _pool_cfg(**kw: Any) -> TrainConfig:
    return TrainConfig(**{"steps": 4, "batch_size": 4, "context": 2, "horizon": 2, "val_frac": 0.3, "seed": 1, **kw})


def test_added_clips_are_trained_on_and_the_held_out_ones_stay(tmp_path: Path) -> None:
    _fake_latents(tmp_path / "small", n_clips=6, t=8)
    _fake_latents(tmp_path / "grown", n_clips=10, t=8)
    before = train_predictor(_pool_cfg(), _SMALL, tmp_path / "small", tmp_path / "p0")["split_provenance"]
    after = train_predictor(_pool_cfg(val_pool=6), _SMALL, tmp_path / "grown", tmp_path / "p1")["split_provenance"]
    assert after["val_rollouts"] == before["val_rollouts"] and len(before["val_rollouts"]) == 2
    assert len(after["train_rollouts"]) == 8 and after["overlap_rollouts"] == []
    assert after["val_pool"] == 6


def test_checkpoints_from_before_the_held_out_pool_still_resume(tmp_path: Path) -> None:
    """The setting enters the provenance only when a run uses it, so older checkpoints keep matching."""
    _fake_latents(tmp_path / "latents", n_clips=6, t=8)
    m = train_predictor(_pool_cfg(), _SMALL, tmp_path / "latents", tmp_path / "p", _StopAfter(2))
    assert "val_pool" not in m["split_provenance"]
    assert train_predictor(_pool_cfg(), _SMALL, tmp_path / "latents", tmp_path / "p")["steps"] == 4


def test_resume_rejects_another_held_out_pool(tmp_path: Path) -> None:
    _fake_latents(tmp_path / "latents", n_clips=6, t=8)
    train_predictor(_pool_cfg(val_pool=5), _SMALL, tmp_path / "latents", tmp_path / "p", _StopAfter(2))
    for other in (None, 6):
        with pytest.raises(ValueError, match="fresh output"):
            train_predictor(_pool_cfg(val_pool=other), _SMALL, tmp_path / "latents", tmp_path / "p")


def test_evaluation_scores_the_held_out_pool(tmp_path: Path) -> None:
    """Pose, blocked and horizon scores repeat the training split, pool included."""
    from world2.eval.jepa_metrics import blocked_metrics, heldout_metrics, pose_metrics

    lat = tmp_path / "latents"
    _fake_latents(lat, n_clips=12, t=16, blocked=True)
    m = train_predictor(_pool_cfg(val_pool=6, batch_size=32), _SMALL, lat, tmp_path / "p")  # the reader's batch
    model, ck = load_predictor(tmp_path / "p" / "predictor.pt")
    same: dict[str, Any] = {"val_frac": 0.3, "seed": 1, "split": "rollout", "val_pool": 6, "norm": ck["norm"]}
    held = heldout_metrics(model, lat, 2, 2, **same, trained_split="rollout", provenance=ck["split_provenance"])
    assert held["n_val_rollouts"] == 2 and held["independence_verified"] and not held["seen_in_training"]
    assert held["horizon"]["predictor"] == pytest.approx(m["horizon"]["predictor"], rel=1e-5)
    assert pose_metrics(model, lat, 2, 2, **same)["pos_m"] == pytest.approx(m["pose"]["pos_m"], rel=1e-5)
    assert blocked_metrics(model, lat, 2, 2, **same)["n"] == m["blocked"]["n"]


def test_unknown_learning_rate_schedule_is_rejected() -> None:
    with pytest.raises(ValueError, match="lr_schedule"):
        TrainConfig(lr_schedule="cosin")  # type: ignore[arg-type]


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


@pytest.mark.slow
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
    _z, _a, pose, _b = ds[0]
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


@pytest.mark.slow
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
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    ds = LatentWindowDataset(lat, 2, 3)
    ds.set_normalization(ck["norm"])
    z, _a, _p, _b = ds[0]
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


def test_blocked_labels_from_rollout_npz_and_blocked_from_frames(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """``blocked`` per latent step = the share of the tubelet's frames the executor refused; features
    without the array take it from ``rollout.npz`` (``has_blocked``); rollouts without it give zeros."""
    from world2.jepa.data import blocked_from_frames

    assert np.allclose(blocked_from_frames(np.array([0, 0, 1, 1, 1, 0, 0, 0]), 4, 2), [0.0, 1.0, 0.5, 0.0])
    assert np.allclose(blocked_from_frames(np.array([1, 1, 1]), 2), [1.0, 1.0])  # tubelet inferred (1)
    lat = tmp_path / "latents"
    _fake_latents(lat, poses=False)
    ds0 = LatentWindowDataset(lat, 2, 3)
    assert not ds0.has_blocked and float(ds0[0][3].sum()) == 0.0 and ds0.blocked_rate() == 0.0
    ro = tmp_path / "rollouts"
    t = 12
    for j, f in enumerate(sorted(lat.glob("*.npz"))):
        rb = np.zeros((2 * t, 7), np.float32)
        rb[:, 3] = 1.0
        blocked = np.zeros(2 * t, bool)
        blocked[4:8] = True  # frames 4–7 → latent steps 2 and 3
        (ro / f.stem).mkdir(parents=True)
        kw = {"blocked": blocked} if j < 2 else {}
        save_npz(ro / f.stem / "rollout.npz", robot_base=rb, action=np.zeros((2 * t, 2), np.float32), **kw)
    ds1 = LatentWindowDataset(lat, 2, 3, rollout_dir=ro)
    assert not ds1.has_blocked  # one rollout predates the flag → the whole set counts as unlabelled
    save_npz(
        ro / sorted(lat.glob("*.npz"))[2].stem / "rollout.npz",
        robot_base=rb,
        action=np.zeros((2 * t, 2), np.float32),
        blocked=blocked,
    )
    ds2 = LatentWindowDataset(lat, 2, 3, rollout_dir=ro)
    assert ds2.has_pose and ds2.has_blocked
    _z, _a, _p, b = ds2[0]  # window at step 0: steps 0..4 → blocked on 2 and 3
    assert torch.allclose(b, torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0]))
    assert abs(ds2.blocked_rate() - 2 / t) < 1e-6
    # a latents file carrying its own `blocked` array wins over the rollouts
    lat2 = tmp_path / "latents2"
    _fake_latents(lat2, blocked=True)
    ds3 = LatentWindowDataset(lat2, 2, 3)
    assert ds3.has_blocked and ds3.blocked_rate() > 0.05
    # features: encode_rollout stores the array when the rollout has it
    from world2.common.io import write_mp4
    from world2.jepa.features import encode_rollout

    rd = tmp_path / "r_enc"
    rd.mkdir()
    frames = (np.random.default_rng(0).uniform(0, 255, size=(8, 24, 32, 3))).astype(np.uint8)
    write_mp4(rd / "rgb.mp4", list(frames), 4)
    rb = np.zeros((8, 7), np.float32)
    rb[:, 3] = 1.0
    save_npz(
        rd / "rollout.npz",
        robot_base=rb,
        action=np.zeros((8, 2), np.float32),
        blocked=np.array([0, 0, 1, 1, 1, 1, 0, 0], bool),
    )
    enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    d = encode_rollout(enc, rd, clip_len=8)
    assert "blocked" in d and np.allclose(d["blocked"], [0.0, 1.0, 1.0, 0.0]) and d["pose"].shape == (4, 3)


@pytest.mark.slow
def test_blocked_head_learns_blocked_steps_and_pose_stays_put(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """On fake rollouts whose blocked steps are visible (forward action + a latent feature) the blocked
    head reaches a high held-out AUROC, the pose head predicts little translation on them, the
    checkpoint records the head and older checkpoints load without one."""
    from world2.eval.jepa_metrics import blocked_metrics
    from world2.jepa.train import binary_scores

    sc = binary_scores(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1.0, 1.0, 0.0, 0.0]))
    assert sc["auroc"] == 1.0 and sc["precision"] == 1.0 and sc["recall"] == 1.0 and sc["pos_rate"] == 0.5
    sc2 = binary_scores(np.array([0.9, 0.1, 0.9, 0.1]), np.array([1.0, 1.0, 0.0, 0.0]))
    assert abs(sc2["auroc"] - 0.5) < 1e-9 and sc2["precision"] == 0.5 and sc2["recall"] == 0.5
    lat = tmp_path / "latents"
    _fake_latents(lat, n_clips=8, t=16, blocked=True)
    ds = LatentWindowDataset(lat, 2, 3)
    assert ds.has_blocked and 0.05 < ds.blocked_rate() < 0.6
    m = train_predictor(
        TrainConfig(steps=300, batch_size=16, context=2, horizon=3, log_every=100, checkpoint_every=100, lr=2e-3),
        PredictorConfig(d_model=32, n_layers=2, n_heads=4),
        lat,
        tmp_path / "pred",
    )
    b = m["blocked"]
    assert b["available"] and b["n"] > 0 and len(b["auroc_at_h"]) == 3 and 0 < b["pos_rate"] < 1
    assert b["auroc"] > 0.8 and b["teacher_forced"]["auroc"] > 0.8, b
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    assert ck["blocked_trained"] and model.blocked_head is not None
    ds.set_normalization(ck["norm"])
    bm = blocked_metrics(model, lat, 2, 3, gate_auroc=0.8, norm=ck["norm"])
    assert bm["available"] and bm["gate_ok"] and bm["gate_auroc"] == 0.8 and bm["horizon"] == 3
    # the pose head: on labelled-blocked held-out steps the predicted translation is small
    z, a, p, blk = ds[0]
    _pred, pose, logit = model.rollout_heads(z[None, :2], a[None, :4])
    assert pose is not None and logit is not None and logit.shape == (1, 3) and pose.shape == (1, 3, 4)
    tf_pred, tf_pose, tf_logit = model.forward_heads(z[None, :-1], a[None, :-1])
    assert tf_logit is not None and tf_logit.shape == (1, 4)
    probs = torch.sigmoid(tf_logit[0]).detach()
    if bool((blk[:-1] > 0.5).any()) and bool((blk[:-1] <= 0.5).any()):
        assert float(probs[blk[:-1] > 0.5].mean()) > float(probs[blk[:-1] <= 0.5].mean())
    # a checkpoint without the head (pre-2026-11-08) loads without one, and a config can disable it
    from world2.common.io import load_torch, save_torch

    d = load_torch(tmp_path / "pred" / "predictor.pt")
    d["state_dict"] = {k: v for k, v in d["state_dict"].items() if not k.startswith("blocked_head.")}
    save_torch(tmp_path / "old.pt", d)
    old, _ = load_predictor(tmp_path / "old.pt")
    assert old.blocked_head is None and old.rollout_heads(z[None, :2], a[None, :4])[2] is None
    assert blocked_metrics(old, lat, 2, 3)["available"] is False
    m2 = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=16, blocked_head=False))
    assert m2.blocked_head is None
    # latents without labels: the head stays untrained and the metrics say so
    lat0 = tmp_path / "latents0"
    _fake_latents(lat0)
    m0 = train_predictor(
        TrainConfig(steps=20, batch_size=8, context=2, horizon=3, log_every=10, checkpoint_every=10),
        PredictorConfig(d_model=16, n_layers=1, n_heads=2),
        lat0,
        tmp_path / "pred0",
    )
    assert m0["blocked"] == {"available": False}
    assert not load_predictor(tmp_path / "pred0" / "predictor.pt")[1]["blocked_trained"]


def test_blocked_head_gates_dead_reckoning_and_penalises_blocked_samples() -> None:
    """A mocked blocked head: (1) in CEM the blocked term makes forward samples (which the mock calls
    blocked) lose to the others; (2) in the closed-loop eval the dead-reckoning estimate stays at the
    start pose while the head flags every step, and follows the pose head when it does not."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))

    def mocked(flag: float | None, dx: float):  # type: ignore[no-untyped-def]
        def _rollout_heads(z_ctx: torch.Tensor, actions: torch.Tensor):  # type: ignore[no-untyped-def]
            b, c, n, d = z_ctx.shape
            h = actions.shape[1] + 1 - c
            pred = z_ctx[:, -1:].expand(-1, h, -1, -1)
            fut = actions[:, c - 1 :]
            pose = torch.zeros(b, h, 4)
            pose[..., 0] = dx * torch.arange(1, h + 1)  # dx metres per step straight ahead
            pose[..., 3] = 1.0
            logit = 8.0 * fut[..., 0] if flag is None else torch.full((b, h), flag)  # None: forward ⇒ blocked
            return pred, pose, logit

        return _rollout_heads

    z = torch.zeros(2, 4, 8)
    m.rollout_heads = mocked(None, 0.1)  # type: ignore[method-assign]
    cfg = CemConfig(
        horizon=3, n_samples=64, n_elite=8, n_iter=3, latent_weight=0.0, action_cost=0.0, blocked_weight=3.0
    )
    plan = cem_plan(m, z, z[0], cfg)
    assert plan.blocked is not None and plan.blocked.shape == (3,) and "blocked" in plan.parts
    assert float(plan.actions[:, 0].mean()) < -0.3 and plan.parts["blocked"] < 0.5  # reverse: not blocked
    free = cem_plan(
        m, z, z[0], CemConfig(horizon=3, n_samples=64, n_elite=8, n_iter=3, latent_weight=0.0, action_cost=0.0)
    )
    assert free.parts["blocked"] == 0.0  # weight 0: the term is reported as 0 and does not steer
    # closed loop: the head says "blocked" at every step → the estimate never translates
    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    common: dict = dict(max_steps=3, fps=4, image=(32, 24), context=2, clip_len=4, yaw_noise=0.0)
    m.rollout_heads = mocked(6.0, 0.3)  # type: ignore[method-assign]
    cem = CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_weight=2.0, blocked_threshold=0.5)
    held = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, n_goals=1, cem=cem, **common)
    g = held["per_goal"][0]
    common["goals"] = [(np.array(g["start"]), np.array(g["goal_xy"]))]  # the same pair for the other runs
    assert g["n_est_blocked"] == g["steps"] == 3 and held["total_est_blocked"] == 3
    assert np.allclose(g["est_final"][:2], g["start"], atol=1e-3)  # rotation only: no translation integrated
    assert len(g["blocked_pred_trace"]) == 3 and all(p > 0.99 for p in g["blocked_pred_trace"])
    assert len(g["blocked_true_trace"]) == 3 and g["blocked_head_acc"] is not None and "auroc" in held["blocked_head"]
    assert held["cem"]["blocked_threshold"] == 0.5 and held["cem"]["blocked_weight"] == 0.0
    m.rollout_heads = mocked(-6.0, 0.3)  # type: ignore[method-assign]
    moving = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, **common)
    g2 = moving["per_goal"][0]
    assert g2["n_est_blocked"] == 0 and np.linalg.norm(np.array(g2["est_final"][:2]) - np.array(g2["start"])) > 0.25
    # the ground-truth protocol ignores the head for localisation
    gt = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, localization="gt", **common)
    assert gt["per_goal"][0]["n_est_blocked"] == 0 and gt["per_goal"][0]["drift_m"] == 0.0
    # heading from the commanded rotation: the executor applies every commanded rotation in full, so the
    # dead-reckoned heading equals the true one (the mocked head predicts no rotation at all)
    cmd = planning_success(
        room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, yaw_source="command", **common
    )
    c0 = cmd["per_goal"][0]
    assert cmd["yaw_source"] == "command" and moving["yaw_source"] == "head"
    assert abs((c0["est_final"][2] - c0["pose_final"][2] + np.pi) % (2 * np.pi) - np.pi) < 1e-3
    import pytest

    with pytest.raises(ValueError):
        planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, yaw_source="gyro", **common)


def test_rollout_level_split_and_critic_window(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """``split="rollout"`` holds out whole rollouts (no window of a held-out rollout trains); the
    window split is the old protocol; the critic can score the training window of each clip."""
    import pytest

    from world2.eval.jepa_metrics import critic_metrics
    from world2.jepa.train import split_dataset

    lat = tmp_path / "latents"
    _fake_latents(lat, n_clips=10, t=14)
    ds = LatentWindowDataset(lat, 2, 3)
    tr, va = split_dataset(ds, 0.2, 0, "rollout")
    clips_tr = {ds.index[i][0] for i in tr.indices}
    clips_va = {ds.index[i][0] for i in va.indices}
    assert len(clips_va) == 2 and not (clips_tr & clips_va) and len(tr) + len(va) == len(ds)
    assert all(i in va.indices for i, (ci, _s) in enumerate(ds.index) if ci in clips_va)
    trw, vaw = split_dataset(ds, 0.2, 0, "window")
    assert len(vaw) == int(0.2 * len(ds)) and len(trw) + len(vaw) == len(ds)
    assert {ds.index[i][0] for i in vaw.indices} & {ds.index[i][0] for i in trw.indices}  # windows mix rollouts
    with pytest.raises(ValueError):
        split_dataset(ds, 0.2, 0, "frame")
    # a single rollout cannot provide a clean trajectory holdout
    one = tmp_path / "one"
    _fake_latents(one, n_clips=1, t=14)
    with pytest.raises(ValueError, match="at least two rollouts"):
        split_dataset(LatentWindowDataset(one, 2, 3), 0.2, 0, "rollout")
    m = train_predictor(
        TrainConfig(
            steps=20,
            batch_size=8,
            context=2,
            horizon=3,
            log_every=10,
            checkpoint_every=10,
            split="rollout",
            val_frac=0.2,
        ),
        PredictorConfig(d_model=16, n_layers=1, n_heads=2),
        lat,
        tmp_path / "pred",
    )
    assert m["split"] == "rollout" and m["n_val_windows"] == len(va)
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    assert ck["train_cfg"]["split"] == "rollout"
    whole = critic_metrics(model, lat, context=1, max_clips=5, norm=ck["norm"])
    windowed = critic_metrics(model, lat, context=1, max_clips=5, window=5, norm=ck["norm"])
    assert whole["n_clips"] == 5 and windowed["n_clips"] == 5 and np.isfinite(windowed["auroc_mean"])
    assert (
        critic_metrics(model, lat, context=1, max_clips=5, window=99, norm=ck["norm"])["n_clips"] == 0
    )  # clips too short are skipped


@pytest.mark.slow
def test_backoff_reverses_after_consecutive_blocked_steps() -> None:
    """Forced full speed into the table: after ``backoff_after`` consecutive planner steps with a
    blocked move the eval reverses for ``backoff_steps`` steps (``n_backoffs``), then plans again;
    with ``backoff_after`` 0 the robot just keeps pressing."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.jepa.planner import evaluate_sequence
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0, objects=["table"]))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))
    z = torch.zeros(2, 4, 8)
    ev = evaluate_sequence(m, z, torch.tensor([[-0.5, 0.0]] * 3), CemConfig(horizon=3, pose_anchor="current"))
    assert ev.actions.shape == (3, 2) and ev.pose is not None and ev.pose.shape == (3, 4)
    assert ev.blocked is not None and ev.blocked.shape == (3,) and np.isnan(ev.cost)
    full_speed = CemConfig(
        horizon=2,
        n_samples=4,
        n_elite=2,
        n_iter=1,
        action_low=[1.0, 0.0],
        action_high=[1.0, 0.0],
        pose_anchor="current",
    )
    common: dict = dict(
        max_steps=12,
        fps=4,
        image=(32, 24),
        context=2,
        clip_len=4,
        yaw_noise=0.0,
        waypoints=False,
        localization="gt",
        goals=[(np.array([-1.6, -0.4]), np.array([1.6, -0.4]))],  # straight through the table at the origin
    )
    pressed = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, cem=full_speed, **common)
    g0 = pressed["per_goal"][0]
    assert g0["n_blocked_moves"] >= 6 and g0["n_backoffs"] == 0 and pressed["total_backoffs"] == 0
    backed = planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        m,
        None,
        cem=full_speed,
        backoff_after=3,
        backoff_steps=2,
        **common,
    )
    g1 = backed["per_goal"][0]
    assert g1["n_backoffs"] >= 1 and backed["total_backoffs"] == g1["n_backoffs"] and backed["backoff_after"] == 3
    assert g1["n_blocked_moves"] < g0["n_blocked_moves"]  # the reversing steps are not blocked
    assert g1["n_replans"] >= 0 and len(g1["blocked_pred_trace"]) == g1["steps"]


@pytest.mark.slow
def test_relocalize_pulls_a_perturbed_estimate_back_on_simroom() -> None:
    """ADR-014: an estimate 0.2 m / 10° off the true pose is pulled back to within the fine grid step
    (0.1 m / 5°) by matching renders of the explicit world at candidate poses to the observed frame;
    an estimate already at the truth is not moved."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import _observe_at
    from world2.eval.relocalize import RelocConfig, candidate_grid, downsample, relocalize
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets
    from world2.sim.occupancy import occupancy_from_program
    from world2.sim.rollout import random_free_point

    room = make_simroom(SimRoomSpec(spacing=0.2, image_w=64, image_h=48, n_ring=4, n_corner=0))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.2)
    renderer = CpuSplatRenderer()
    obj = {o.id: (np.asarray(o.pose.pos), np.asarray(o.pose.quat)) for o in room.program.objects}

    def render(p: np.ndarray) -> np.ndarray:
        return _observe_at(assets, renderer, obj, np.array([p[0], p[1], 0.0]), float(p[2]), 64, 48)

    grid = occupancy_from_program(room.program, 0.1, inflate=0.5)
    rng = np.random.default_rng(3)
    xy = random_free_point(grid, rng)
    truth = np.array([xy[0], xy[1], 0.4])
    observed = render(truth)
    assert downsample(observed, 2).shape == (24, 32, 3) and len(candidate_grid(truth, 0.3, 0.1, 3)) == 27
    cfg = RelocConfig(every=5, xy_m=0.3, yaw_deg=15.0, steps=3, refine=True, downsample=2)
    est = truth + np.array([0.2 * np.cos(1.1), 0.2 * np.sin(1.1), np.radians(10.0)])
    fixed, rec = relocalize(observed, est, render, cfg)
    assert rec["moved"] and rec["n_renders"] <= 1 + 26 + 27 and rec["score_best"] < rec["score_est"]
    assert np.linalg.norm(fixed[:2] - truth[:2]) < 0.1 + 1e-6, (fixed, truth)
    assert abs((fixed[2] - truth[2] + np.pi) % (2 * np.pi) - np.pi) < np.radians(5.0) + 1e-6
    assert np.linalg.norm(fixed[:2] - truth[:2]) < np.linalg.norm(est[:2] - truth[:2])
    same, rec0 = relocalize(observed, truth, render, cfg)
    assert not rec0["moved"] and rec0["shift_m"] == 0.0 and np.allclose(same, truth)


@pytest.mark.slow
def test_planning_success_relocalises_the_dead_reckoned_estimate() -> None:
    """With a pose head that over-estimates the translation (0.3 m per step straight ahead), the
    dead-reckoned estimate drifts; re-localising every step against the observed frame pulls it back
    (drift after < drift before), is reported per goal, and is off under the true-pose protocol."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=48, image_h=36, n_ring=4, n_corner=0))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    enc = TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2))
    m = ActionConditionedPredictor(PredictorConfig(latent_dim=8, n_tokens=4, d_model=32, n_layers=1, n_heads=4))

    def _rollout_heads(z_ctx: torch.Tensor, actions: torch.Tensor):  # type: ignore[no-untyped-def]
        b, c, _n, _d = z_ctx.shape
        h = actions.shape[1] + 1 - c
        pose = torch.zeros(b, h, 4)
        pose[..., 0] = 0.3 * torch.arange(1, h + 1)
        pose[..., 3] = 1.0
        return z_ctx[:, -1:].expand(-1, h, -1, -1), pose, torch.full((b, h), -6.0)

    m.rollout_heads = _rollout_heads  # type: ignore[method-assign]
    common: dict = dict(
        max_steps=3, fps=4, image=(48, 36), context=2, clip_len=4, yaw_noise=0.0, n_goals=1, yaw_source="command"
    )
    cem = CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1, pose_weight=2.0)
    reloc = RelocConfig(every=1, xy_m=0.3, yaw_deg=15.0, steps=3, refine=True, downsample=1)
    plain = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, **common)
    g0 = plain["per_goal"][0]
    common["goals"] = [(np.array(g0["start"]), np.array(g0["goal_xy"]))]
    common.pop("n_goals")
    assert g0["n_reloc"] == 0 and plain["total_relocs"] == 0 and plain["reloc"] == {"every": 0}
    assert plain["image"] == [48, 36] and plain["mean_drift_deg"] >= 0
    fixed = planning_success(room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, reloc=reloc, **common)
    g = fixed["per_goal"][0]
    assert g["n_reloc"] == g["steps"] == 3 and fixed["total_relocs"] == 3 and fixed["reloc"]["every"] == 1
    assert len(g["reloc_trace"]) == 3 and all(t["n_renders"] >= 27 for t in g["reloc_trace"])
    assert fixed["mean_drift_after_reloc_m"] < fixed["mean_drift_before_reloc_m"]
    assert g["drift_after_reloc_m"] < g["drift_before_reloc_m"] and fixed["mean_reloc_shift_m"] > 0
    assert g["drift_m"] < g0["drift_m"]  # the corrected estimate ends closer to the truth than dead reckoning alone
    gt = planning_success(
        room.program, assets, CpuSplatRenderer(), enc, m, None, cem=cem, reloc=reloc, localization="gt", **common
    )
    assert gt["per_goal"][0]["n_reloc"] == 0 and gt["reloc"] == {"every": 0}


def test_heldout_metrics_report_both_split_protocols(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """ADR-014: the plan eval reports held-out numbers by window (the v1–v8 protocol) and by rollout,
    and says whether the predictor's own training split let it see the held-out rollouts."""
    from world2.eval.jepa_metrics import heldout_metrics

    lat = tmp_path / "latents"
    _fake_latents(lat, n_clips=10, t=14, blocked=True)
    m = train_predictor(
        TrainConfig(steps=10, batch_size=8, context=2, horizon=3, log_every=5, checkpoint_every=5, split="rollout"),
        PredictorConfig(d_model=16, n_layers=1, n_heads=2),
        lat,
        tmp_path / "pred",
    )
    assert m["split"] == "rollout"
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    by_rollout = heldout_metrics(
        model,
        lat,
        2,
        3,
        split="rollout",
        trained_split=ck["train_cfg"]["split"],
        norm=ck["norm"],
        provenance=ck["split_provenance"],
    )
    by_window = heldout_metrics(
        model,
        lat,
        2,
        3,
        split="window",
        trained_split=ck["train_cfg"]["split"],
        norm=ck["norm"],
        provenance=ck["split_provenance"],
    )
    assert by_rollout["n_val_rollouts"] == 1 and by_rollout["n_rollouts"] == 10 and not by_rollout["seen_in_training"]
    assert by_window["seen_in_training"] and by_window["n_val_rollouts"] >= 1 and by_window["split"] == "window"
    for h in (by_rollout, by_window):
        assert len(h["horizon"]["improvement_at_h"]) == 3 and np.isfinite(h["improvement_at_h4"])
        assert h["pose"]["available"] and h["blocked"]["available"] and "auroc" in h["blocked"]
    # a checkpoint trained by window (pre-ADR-014) saw windows of every rollout: both protocols say so
    old = heldout_metrics(model, lat, 2, 3, split="rollout", trained_split=None)
    assert (
        old["seen_in_training"]
        and heldout_metrics(model, lat, 2, 3, split="rollout", trained_split="window")["seen_in_training"]
    )


def test_checkpoint_persists_split_and_rejects_contaminated_resume(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import pytest

    from world2.eval.jepa_metrics import heldout_metrics

    lat = tmp_path / "latents"
    _fake_latents(lat, n_clips=4, t=8)
    cfg = TrainConfig(steps=2, batch_size=4, context=2, horizon=2, checkpoint_every=1, log_every=1)
    pcfg = PredictorConfig(d_model=16, n_layers=1, n_heads=2)
    train_predictor(cfg, pcfg, lat, tmp_path / "pred")
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    provenance = ck["split_provenance"]
    assert not set(provenance["train_rollouts"]) & set(provenance["val_rollouts"])
    assert ck["norm"]["scope"] == "training_frames"
    result = heldout_metrics(model, lat, 2, 2, trained_split="rollout", norm=ck["norm"], provenance=provenance)
    assert result["independence_verified"] and result["seen_in_training"] is False
    unknown = heldout_metrics(model, lat, 2, 2, trained_split="rollout", norm=ck["norm"])
    assert not unknown["independence_verified"]
    with pytest.raises(ValueError, match="fresh output"):
        train_predictor(cfg.model_copy(update={"split": "window"}), pcfg, lat, tmp_path / "pred")
    with pytest.raises(ValueError, match="fresh output"):
        train_predictor(cfg.model_copy(update={"seed": 7}), pcfg, lat, tmp_path / "pred")
