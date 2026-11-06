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


def _fake_latents(dir_: Path, n_clips: int = 3, t: int = 12, n: int = 16, d: int = 8) -> None:
    rng = np.random.default_rng(0)
    dir_.mkdir(parents=True, exist_ok=True)
    for i in range(n_clips):
        a = rng.uniform(-1, 1, size=(t, 2)).astype(np.float32)
        z = np.zeros((t, n, d), np.float32)
        z[0] = rng.normal(size=(n, d))
        for k in range(1, t):  # simple controllable dynamics: latents drift with the action
            z[k] = (
                z[k - 1]
                + 0.3 * np.concatenate([np.tile(a[k - 1], d // 2)] * 1)[None, :d]
                + 0.01 * rng.normal(size=(n, d))
            )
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
    assert len(ds) > 0 and ds.action_dim == 2
    m = train_predictor(
        TrainConfig(steps=120, batch_size=8, context=2, horizon=3, log_every=60, checkpoint_every=60, lr=1e-3),
        PredictorConfig(d_model=32, n_layers=2, n_heads=4),
        lat,
        tmp_path / "pred",
    )
    assert m["complete"] and len(m["horizon"]["predictor"]) == 3
    assert m["horizon"]["improvement_at_h"][0] > 0.2  # beats copy-last by a wide margin at h=1
    model, ck = load_predictor(tmp_path / "pred" / "predictor.pt")
    z, a = ds[0]
    base = copy_last_baseline(z[None, :2], 3)
    assert base.shape == (1, 3, 16, 8)
    seq, cost = cem_plan(model, z[:2], z[-1], CemConfig(horizon=3, n_samples=16, n_elite=4, n_iter=2))
    assert seq.shape == (3, 2) and np.isfinite(cost)
    seq2, _ = cem_plan(
        model, z[:2], z[-1], CemConfig(horizon=3, n_samples=16, n_elite=4, n_iter=2, action_low=[0.0, -1.0])
    )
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
    seq0, c0 = cem_plan(m, z_ctx, z_goal, cfg)
    seq1, c1 = cem_plan(m, z_ctx, z_goal, cfg, past_actions=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    assert seq0.shape == (2, 2) and seq1.shape == (2, 2) and c0 != c1  # the known history changes the prediction
    seq2, _ = cem_plan(m, z_ctx, z_goal, cfg, past_actions=torch.tensor([[0.0, 1.0]]))  # shorter history: padded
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
        cem=CemConfig(horizon=2, n_samples=4, n_elite=2, n_iter=1),
        context=3,
        goal_clip=True,
        clip_len=8,
    )
    assert out["n_goals"] == 1 and out["context"] == 3 and out["goal_clip"] and out["clip_len"] == 8
    g = out["per_goal"][0]
    assert g["steps"] == 3 and len(g["latent_dist_trace"]) == 3 and g["latent_dist_min"] <= g["latent_dist_first"]
    assert g["travelled_m"] + g["n_blocked_moves"] * 0.0 >= 0.0 and "yaw_off" in g
