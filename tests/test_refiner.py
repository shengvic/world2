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
