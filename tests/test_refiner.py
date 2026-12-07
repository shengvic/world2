"""Refiner probe path on CPU with the tiny stand-in backend (ADR-011): LoRA + widened patch
embedding start exactly at the base model, the flow schedule round-trips, the probe writes probe.json
and the sample grid from real mp4 pairs through the stage, and the kernel render carries the pip
extras."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_json, write_mp4
from world2.common.paths import Workspace
from world2.kaggle.artifacts import write_manifest
from world2.refiner.backends import TinyBackend
from world2.refiner.conditioning import build_condition, expand_patch_embedding, with_condition
from world2.refiner.flow import add_noise, inference_sigmas, sample_sigmas, shift_sigma, velocity_target
from world2.refiner.lora import LoRALinear, inject_lora, lora_state_dict, trainable_parameters
from world2.refiner.probe import load_pairs, run_probe, synthetic_pairs


def test_lora_and_widened_patch_embedding_start_at_base_model() -> None:
    be = TinyBackend(z_dim=4)
    tr = be.transformer
    x = torch.randn(1, 4, 5, 16, 16)
    t = torch.tensor([500.0])
    with torch.no_grad():
        ref = tr(hidden_states=x, timestep=t, encoder_hidden_states=be.prompt_embeds, return_dict=False)[0]
    n = inject_lora(tr, r=4, alpha=4)
    assert n == 2 * 2 * 4  # 2 blocks × (attn1, attn2) × (q, k, v, out)
    assert isinstance(tr.blocks[0].attn1.to_q, LoRALinear) and isinstance(tr.blocks[0].attn1.to_out[0], LoRALinear)
    conv = expand_patch_embedding(tr, 8)
    assert conv.in_channels == 12 and conv.weight.dtype == torch.float32
    cond = torch.randn(1, 8, 5, 16, 16)
    with torch.no_grad():
        out = tr(
            hidden_states=with_condition(x, cond), timestep=t, encoder_hidden_states=be.prompt_embeds, return_dict=False
        )[0]
    assert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-5)  # B = 0 and zero cond weights
    params = list(trainable_parameters(tr))
    n_train = sum(p.numel() for p in params)
    assert all(p.dtype == torch.float32 for p in params) and n_train == sum(
        v.numel() for v in lora_state_dict(tr).values()
    ) + sum(p.numel() for p in conv.parameters())
    # a gradient reaches both the adapter and the condition channels
    loss = (
        tr(
            hidden_states=with_condition(x, cond), timestep=t, encoder_hidden_states=be.prompt_embeds, return_dict=False
        )[0]
        .pow(2)
        .mean()
    )
    loss.backward()
    assert tr.blocks[0].attn1.to_q.lora_B.grad is not None and conv.weight.grad[:, 4:].abs().sum() > 0
    assert tr.blocks[0].attn1.to_q.base.weight.grad is None


def test_lora_params_follow_the_base_device() -> None:
    """Kernel v2 of the probe failed with the adapters on the CPU next to a CUDA base layer."""
    base = torch.nn.Linear(8, 4).to("meta")
    lin = LoRALinear(base, r=2)
    assert lin.lora_A.device.type == "meta" and lin.lora_B.device.type == "meta"


def test_flow_schedule_and_condition_shapes() -> None:
    s = sample_sigmas(1000, shift=3.0, generator=torch.Generator().manual_seed(0))
    assert s.min() > 0 and s.max() < 1 and s.mean() > 0.5  # shifted towards high noise
    sig = inference_sigmas(20, 3.0)
    assert sig.shape == (21,) and sig[0] == pytest.approx(1.0) and sig[-1] == 0 and torch.all(sig[:-1] > sig[1:])
    assert shift_sigma(torch.tensor(0.5), 1.0) == pytest.approx(0.5)
    x0, eps = torch.randn(2, 4, 3, 8, 8), torch.randn(2, 4, 3, 8, 8)
    sigma = torch.tensor([0.0, 1.0])
    xt = add_noise(x0, eps, sigma)
    assert torch.allclose(xt[0], x0[0]) and torch.allclose(xt[1], eps[1])
    assert torch.allclose(velocity_target(x0, eps), eps - x0)
    cond = build_condition(torch.randn(1, 4, 5, 8, 8), torch.randn(1, 4, 1, 8, 8))
    assert cond.shape == (1, 8, 5, 8, 8) and torch.equal(cond[:, 4:, 0], cond[:, 4:, 4])


def test_tiny_backend_codec_shapes() -> None:
    be = TinyBackend(z_dim=4)
    v = torch.rand(1, 3, 17, 64, 64) * 2 - 1
    z = be.encode(v)
    assert z.shape == (1, 4, 5, 8, 8)
    assert be.decode(z).shape == (1, 3, 17, 64, 64)


def _write_rollouts(root: Path, n: int, frames: int, h: int = 48, w: int = 64) -> Path:
    rng = np.random.default_rng(0)
    for i in range(n):
        d = root / "rollouts" / f"r{i:05d}"
        d.mkdir(parents=True)
        proxy = np.repeat(rng.integers(0, 255, size=(1, h, w, 3), dtype=np.uint8), frames, axis=0)
        rgb = np.clip(proxy.astype(np.int16) + rng.integers(-20, 20, size=proxy.shape), 0, 255).astype(np.uint8)
        write_mp4(d / "proxy.mp4", proxy, fps=12)
        write_mp4(d / "rgb.mp4", rgb, fps=12)
    return root


@pytest.mark.slow
def test_probe_on_synthetic_and_mp4_pairs(tmp_path: Path) -> None:
    pairs = synthetic_pairs(2, 9, 32)
    assert pairs[0]["proxy"].shape == (9, 32, 32, 3) and pairs[0]["context"].shape == (1, 32, 32, 3)
    ro = _write_rollouts(tmp_path / "ro", 3, 30)
    loaded = load_pairs(ro, 2, 9, 32, context_offset=10)
    assert [p["name"] for p in loaded] == ["r00000", "r00001"] and loaded[0]["target"].shape == (9, 32, 32, 3)
    cfg = {
        "backend": "tiny",
        "frames": 9,
        "size": 32,
        "steps": 4,
        "min_steps": 2,
        "n_pairs": 2,
        "infer_steps": 3,
        "rank": 4,
        "fallback": {"frames": 5, "size": 32},
        "grid_frames": [0, 8],
    }
    out = run_probe(tmp_path / "probe", cfg, TimeBudget.from_timeout(600, 0), rollouts_dir=ro)
    assert out["status"] == "ok" and out["steps"] == 4 and out["attempts"][0]["tag"] == "primary"
    assert out["s_per_step"] > 0 and out["infer_s"] > 0 and len(out["attempts"]) == 1
    assert out["attempts"][0]["latent_shape"] == [4, 3, 4, 4] and out["lora_layers"] == 16
    pj = load_json(tmp_path / "probe" / "probe.json")
    assert pj["pairs"] == ["r00000", "r00001"] and Path(pj["attempts"][0]["grid"]).exists()
    grid = __import__("imageio.v3", fromlist=["imread"]).imread(tmp_path / "probe" / "sample_grid.png")
    assert grid.shape == (2 * 32, 3 * 32, 3)  # 2 frames × (proxy | refined | target)
    assert "go" in pj and isinstance(pj["go"], bool)


def test_probe_fallback_after_oom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first configuration raising CUDA-style OOM is recorded and the fallback runs."""
    import world2.refiner.probe as probe_mod

    real = probe_mod.run_attempt
    calls: list[str] = []

    def flaky(backend, pairs, cfg, device, out_dir, budget, tag):  # type: ignore[no-untyped-def]
        calls.append(tag)
        if tag == "primary":
            raise probe_mod._OOMError("oom: CUDA out of memory (simulated)")
        return real(backend, pairs, cfg, device, out_dir, budget, tag)

    monkeypatch.setattr(probe_mod, "run_attempt", flaky)
    cfg = {"backend": "tiny", "frames": 9, "size": 32, "steps": 2, "min_steps": 1, "n_pairs": 1, "infer_steps": 2}
    out = run_probe(tmp_path, cfg, None, rollouts_dir=None)
    assert calls == ["primary", "fallback"] and out["status"] == "ok(fallback)" and out["go"] is False
    assert out["attempts"][0]["status"].startswith("oom") and out["attempts"][1]["frames"] == 9


def test_refiner_probe_stage_reads_rollouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2 import stages

    ws = Workspace(tmp_path)
    ro = ws.stage_dir("rollouts", "simroom")
    _write_rollouts(ro, 2, 12)
    write_manifest(ro, "rollouts", "simroom", "done", {}, [])
    cfg = {
        "backend": "tiny",
        "frames": 5,
        "size": 32,
        "steps": 2,
        "min_steps": 1,
        "n_pairs": 2,
        "infer_steps": 2,
        "fallback": None,
    }
    m = stages.run("refiner_probe", "simroom", cfg, ws, TimeBudget.from_timeout(600, 0))
    assert m["status"] == "ok" and m["pairs"] == ["r00000", "r00001"] and "loss" not in m
    man = json.loads((ws.stage_dir("refiner_probe", "simroom") / "manifest.json").read_text())
    assert man["status"] == "done" and man["inputs"][0]["stage"] == "rollouts"
    skipped = run_probe(tmp_path / "skip", {"backend": "auto"}, None)
    assert skipped["status"].startswith("skipped") and skipped["go"] is False


def test_refiner_kernel_render_has_pip_extras_and_no_gpu_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.kaggle.cli import render_kernel

    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    f = render_kernel("refiner_probe", "mipnerf360_room", upstream_suffix="rollouts=-v5", out_root=tmp_path)
    meta = json.loads((f / "kernel-metadata.json").read_text())
    assert (
        meta["kernel_sources"] == ["tester/world2-rollouts-mipnerf360-room-v5"]
        and meta["machine_shape"] == "NvidiaTeslaT4"
    )
    script = (f / "run.py").read_text()
    assert "NEEDS_GPU_STACK = False" in script and '"diffusers>=0.33"' in script
    compile(script, "run.py", "exec")
    f2 = render_kernel("fetch_models", "simroom", out_root=tmp_path)
    s2 = (f2 / "run.py").read_text()
    assert "NEEDS_GPU_STACK = False" in s2 and "sentencepiece" in s2
    assert "tester/world2-models" in json.loads((f2 / "kernel-metadata.json").read_text())["dataset_sources"]


@pytest.mark.slow
def test_train_resume_and_eval_stages(tmp_path: Path) -> None:
    """refiner_train on tiny mp4 rollouts (latent cache, checkpoints, state.json), a second run
    that resumes from the first through an input root, then refiner_eval with the stand-in
    perceptual metric and its gate."""
    from world2 import stages
    from world2.refiner.data import clip_starts, split_rollouts

    assert clip_starts(60, 17, 2) == [0, 43] and clip_starts(17, 17, 3) == [0] and clip_starts(10, 17, 2) == []
    ws = Workspace(tmp_path)
    ro = ws.stage_dir("rollouts", "simroom")
    _write_rollouts(ro, 6, 30)
    write_manifest(ro, "rollouts", "simroom", "done", {}, [])
    train, val = split_rollouts(sorted((ro / "rollouts").iterdir()), val_every=3)
    assert [d.name for d in val] == ["r00002", "r00005"] and len(train) == 4
    cfg = {
        "backend": "tiny",
        "frames": 9,
        "width": 32,
        "height": 32,
        "clips_per_rollout": 2,
        "val_split_every": 3,
        "steps": 3,
        "batch": 2,
        "rank": 4,
        "val_every_steps": 2,
        "ckpt_every": 2,
        "log_every": 1,
    }
    m = stages.run("refiner_train", "simroom", cfg, ws, TimeBudget.from_timeout(600, 0))
    out = ws.stage_dir("refiner_train", "simroom")
    assert m["status"] == "ok" and m["step"] == 3 and m["data"]["n_train"] == 8 and m["data"]["n_val"] == 2
    assert m["data"]["context_view"] == "first_frame" and m["data"]["val_rollouts"] == ["r00002", "r00005"]
    assert (out / "lora.pt").exists() and (out / "ckpt_latest.pt").exists()
    assert load_json(out / "state.json")["step"] == 3 and len(list((out / "latents" / "train").glob("*.npz"))) == 8
    assert load_json(out / "latents" / "train" / "meta.json") == m["data"]["signature"]
    assert [v["step"] for v in m["val"]] == [0, 2, 3] and "history" not in m
    hist = load_json(out / "history.json")["loss"]
    assert len(hist) == 3 and hist[0]["lr"] < hist[2]["lr"] <= 1e-4  # warm-up
    # resume: a fresh workspace whose input roots see the first run → latents seeded, step continues
    ws2 = Workspace(tmp_path / "ws2")
    import os

    os.environ["WORLD2_INPUT_ROOTS"] = str(ws.artifacts)
    try:
        m2 = stages.run("refiner_train", "simroom", {**cfg, "steps": 5}, ws2, TimeBudget.from_timeout(600, 0))
        # another recipe (context view) must not inherit the cache or the checkpoint
        m3 = stages.run(
            "refiner_train",
            "simroom",
            {**cfg, "steps": 1, "context_view": "outside_clip"},
            Workspace(tmp_path / "ws3"),
            TimeBudget.from_timeout(600, 0),
        )
    finally:
        os.environ.pop("WORLD2_INPUT_ROOTS", None)
    assert m2["step"] == 5 and m2["steps_this_run"] == 2 and m2["resumed_from"].endswith("(step 3)")
    assert m2["data"]["seeded_train"] == 8 and m2["data"]["encode_train"]["n_new"] == 0
    assert "seeded_train" not in m3["data"] and "resumed_from" not in m3 and m3["data"]["encode_train"]["n_new"] == 8
    # a promoted latent cache (train/ + val/ at a mount's root) seeds a run that has no earlier train output
    import shutil

    flat = tmp_path / "latents_dataset"
    shutil.copytree(out / "latents", flat)
    ws4 = Workspace(tmp_path / "ws4")
    shutil.copytree(ro, ws4.stage_dir("rollouts", "simroom"), dirs_exist_ok=True)  # the same rollouts: same signature
    os.environ["WORLD2_INPUT_ROOTS"] = str(flat)
    try:
        m4 = stages.run(
            "refiner_train",
            "simroom",
            {**cfg, "steps": 1},
            Workspace(tmp_path / "ws4"),
            TimeBudget.from_timeout(600, 0),
        )
    finally:
        os.environ.pop("WORLD2_INPUT_ROOTS", None)
    assert (
        m4["data"]["seeded_train"] == 8 and m4["data"]["seeded_val"] == 2 and m4["data"]["encode_train"]["n_new"] == 0
    )
    assert "resumed_from" not in m4 and m4["env"]["torch"] and m4["first_step_s"] > 0 and m4["steps_requested"] == 1
    # eval against the first run's adapter: headline sampler + one ablation, grids for every clip
    e = stages.run(
        "refiner_eval",
        "simroom",
        {
            "backend": "tiny",
            "val_split_every": 3,
            "n_clips": 2,
            "infer_steps": 2,
            "sampler": "unipc",
            "cfg_scale": 2.0,
            "ablations": [{"name": "euler_nocfg", "sampler": "euler", "cfg_scale": 1.0}],
            "grid_every": 1,
            "grid_frames": [0, 8],
        },
        ws,
        TimeBudget.from_timeout(600, 0),
    )
    eo = ws.stage_dir("refiner_eval", "simroom")
    assert e["status"] == "ok" and e["n_clips"] == 2 and e["metric"] == "mse" and e["train_step"] == 3
    assert e["context_view"] == "first_frame" and e["cond_dropout_trained"] == 0.1
    assert isinstance(e["gate_pass"], bool) and e["lpips_proxy"] > 0 and e["psnr_refined"] > 0
    assert e["lpips_refined_euler_nocfg"] > 0 and "wins_euler_nocfg" in e and e["infer_s_per_clip"] > 0
    assert e["sampler"] in ("unipc", "euler") and e["variants"][1]["sampler"] == "euler"
    assert (eo / "grid_r00002_c0.png").exists() and (eo / "refined_r00002_c0.mp4").exists()
    assert (eo / "refined_r00005_c0_euler_nocfg.mp4").exists()
    grid = __import__("imageio.v3", fromlist=["imread"]).imread(eo / "grid_r00002_c0.png")
    assert grid.shape == (3 * 32, 2 * 32, 3)  # 3 rows (proxy | refined | target) × 2 frames
    assert "clips" not in e and len(load_json(eo / "clips.json")) == 2


def test_adapter_round_trip_and_sampler() -> None:
    from world2.refiner.model import adapter_state_dict, load_adapter, prepare_model, sample_latents

    be = TinyBackend(z_dim=4)
    prepare_model(be, rank=2, alpha=2)
    sd = adapter_state_dict(be.transformer)
    assert all(("lora_" in k) or ("patch_embedding" in k) for k in sd) and sd
    be2 = TinyBackend(z_dim=4, seed=1)
    prepare_model(be2, rank=2, alpha=2)
    assert load_adapter(be2.transformer, sd) == len(sd)
    assert torch.equal(be2.transformer.patch_embedding.weight, be.transformer.patch_embedding.weight)
    cond = torch.randn(1, 8, 3, 8, 8)
    x = sample_latents(be.transformer, cond, be.prompt_embeds, 3.0, steps=2, generator=torch.Generator().manual_seed(0))
    assert x.shape == (1, 4, 3, 8, 8) and torch.isfinite(x).all()
    # classifier-free guidance over the conditioning: scale 1 reproduces the plain sample
    g = torch.Generator().manual_seed(0)
    x1 = sample_latents(be.transformer, cond, be.prompt_embeds, 3.0, 2, g, cfg_scale=1.0)
    xg = sample_latents(be.transformer, cond, be.prompt_embeds, 3.0, 2, torch.Generator().manual_seed(0), cfg_scale=3.0)
    assert torch.allclose(x1, x) and xg.shape == x.shape and torch.isfinite(xg).all() and not torch.allclose(xg, x)
    xu = sample_latents(
        be.transformer, cond, be.prompt_embeds, 3.0, 3, torch.Generator().manual_seed(0), sampler="unipc", cfg_scale=2.0
    )
    assert xu.shape == x.shape and torch.isfinite(xu).all()
    from world2.refiner.model import drop_condition, resolve_sampler, unipc_available

    assert resolve_sampler("euler") == "euler"
    assert resolve_sampler("unipc") == ("unipc" if unipc_available() else "euler")
    with pytest.raises(ValueError):
        resolve_sampler("ddim")
    c = torch.ones(64, 8, 3, 8, 8)
    d = drop_condition(c, 0.5, torch.Generator().manual_seed(0))
    zeroed = (d.flatten(1).abs().sum(1) == 0).float().mean().item()
    assert 0.3 < zeroed < 0.7 and torch.equal(drop_condition(c, 0.0, None), c)


def test_steps_fit_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run whose budget cannot hold the requested steps shortens its schedule after the probe steps
    and still ends complete with the learning rate decayed."""
    import time

    import world2.refiner.train as trainer
    from world2.refiner.train import train_refiner

    # Advance a controlled clock per real training step, rather than relying on
    # an otherwise-idle CPU meeting a four-second wall-clock deadline.
    clock = [1000.0]
    real_loss = trainer.flow_loss

    def timed_loss(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = real_loss(*args, **kwargs)
        clock[0] += 0.1
        return result

    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(trainer, "flow_loss", timed_loss)

    cfg = {
        "backend": "tiny",
        "frames": 5,
        "width": 32,
        "height": 32,
        "steps": 5000,
        "batch": 1,
        "rank": 2,
        "val_every_steps": 0,
        "ckpt_every": 0,
        "probe_steps": 3,
        "budget_reserve_s": 0.5,
        "lr": 1e-3,
        "warmup_steps": 2,
    }
    m = train_refiner(tmp_path / "fit", cfg, TimeBudget(deadline=time.time() + 4.0, margin_s=0.0))
    assert m["complete"] and m["status"] == "ok" and m["steps_requested"] == 5000
    assert 3 <= m["steps_fit"] == m["steps"] == m["step"] < 5000 and m["s_per_step_probe"] > 0
    assert m["history"][-1]["lr"] == pytest.approx(1e-4, rel=0.05)  # cosine reached its floor at the fitted end
    # no deadline → nothing is shortened
    m2 = train_refiner(tmp_path / "nofit", {**cfg, "steps": 4}, TimeBudget.unlimited())
    assert m2["steps"] == 4 and "steps_fit" not in m2


def test_cosine_lr_and_cache_signature(tmp_path: Path) -> None:
    from world2.refiner.data import LatentCache, cache_signature, context_index
    from world2.refiner.train import lr_at

    cfg = {"lr": 1e-3, "warmup_steps": 10, "lr_min_frac": 0.1}
    assert lr_at(0, 100, cfg) == pytest.approx(1e-4) and lr_at(9, 100, cfg) == pytest.approx(1e-3)
    assert lr_at(10, 100, cfg) == pytest.approx(1e-3) and lr_at(100, 100, cfg) == pytest.approx(1e-4)
    assert lr_at(55, 100, cfg) == pytest.approx(1e-3 * (0.1 + 0.9 * 0.5), rel=1e-6)
    assert lr_at(50, 100, {**cfg, "lr_schedule": "constant"}) == 1e-3
    assert context_index(0, 17, 60, "first_frame") == 0 and context_index(43, 17, 60, "first_frame") == 43
    assert context_index(0, 17, 60, "outside_clip") == 59 and context_index(43, 17, 60, "outside_clip") == 0
    with pytest.raises(ValueError):
        context_index(0, 17, 60, "middle")
    sig_a = cache_signature({"frames": 9, "context_view": "first_frame"}, None)
    sig_b = cache_signature({"frames": 9, "context_view": "outside_clip"}, None)
    a = LatentCache(tmp_path / "a", sig_a)
    a.put({"name": "p0", "x0": torch.zeros(1, 4, 3, 4, 4), "cond": torch.zeros(1, 8, 3, 4, 4)})
    assert LatentCache(tmp_path / "b", sig_b).seed_from([tmp_path / "a"]) == 0  # another recipe
    assert LatentCache(tmp_path / "c", sig_a).seed_from([tmp_path / "a"]) == 1
    with pytest.raises(ValueError):
        LatentCache(tmp_path / "a", sig_b)  # an existing cache keeps its signature


def test_refiner_train_eval_kernels_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.kaggle.cli import render_kernel

    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    f = render_kernel("refiner_eval", "mipnerf360_room", upstream_suffix="rollouts=-v5", out_root=tmp_path)
    meta = json.loads((f / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == [
        "tester/world2-rollouts-mipnerf360-room-v5",
        "tester/world2-refiner-train-mipnerf360-room",
    ]
    assert "lpips" in (f / "run.py").read_text() and meta["machine_shape"] == "NvidiaTeslaT4"
    f2 = render_kernel(
        "refiner_train", "mipnerf360_room", out_root=tmp_path, extra_datasets=["world2-refiner-latents-mipnerf360-room"]
    )
    assert "TIMEOUT_S = 7200" in (f2 / "run.py").read_text()
    m2 = json.loads((f2 / "kernel-metadata.json").read_text())
    assert m2["dataset_sources"][-1] == "tester/world2-refiner-latents-mipnerf360-room"
