import json
import os
from pathlib import Path

import numpy as np

from world2 import stages
from world2.common.budget import TimeBudget
from world2.common.io import load_json, save_json
from world2.common.paths import Workspace
from world2.kaggle.artifacts import find_input, write_manifest
from world2.kaggle.cli import kernel_slug, render_kernel, stage_kaggle_config
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import GaussianSet
from world2.recon.train import ReconConfig, train_cpu


def test_recon_cpu_fit_improves_psnr(capture_dir: Path, tmp_path: Path) -> None:
    from world2.recon.eval import evaluate_nvs
    from world2.render.backend import CpuSplatRenderer

    ds = ColmapDataset(capture_dir / "cameras.json", capture_dir / "frames" / "images", "train", val_every=4)
    init = GaussianSet.load_pt(capture_dir / "gt" / "splats.pt")
    noisy = init.clone()
    noisy.sh0 = noisy.sh0 + 0.3 * torch_randn_like(noisy.sh0)
    r = CpuSplatRenderer()
    before = evaluate_nvs(noisy, ds, r, max_views=2)["psnr"]
    out = train_cpu(
        ReconConfig(max_steps=25, checkpoint_every=10, log_every=10, ssim_weight=0.0, lr_sh0=0.05),
        ds,
        noisy,
        tmp_path / "run",
        steps=25,
    )
    after = evaluate_nvs(out, ds, r, max_views=2)["psnr"]
    assert after > before
    assert (tmp_path / "run" / "ckpt_latest.pt").exists() and load_json(tmp_path / "run" / "state.json")["step"] == 25


def torch_randn_like(t):  # type: ignore[no-untyped-def]
    import torch

    return torch.randn_like(t)


def test_stage_config_merging(tmp_path: Path) -> None:
    cfg = stages.load_stage_config("rollouts", "simroom", ["n_rollouts=2", "fps=3"])
    assert cfg["n_rollouts"] == 2 and cfg["fps"] == 3 and cfg["image_w"] == 64  # scene override + defaults
    base = stages.load_stage_config("recon", "mipnerf360_room")
    assert base["max_steps"] == 7000 and base["backend"] == "auto"


def test_manifest_and_find_input(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    d = ws.stage_dir("recon", "x")
    write_manifest(d, "recon", "x", "partial", {}, [])
    assert find_input("recon", "x", ws) == d and find_input("recon", "x", ws, require_done=True) is None
    write_manifest(d, "recon", "x", "done", {}, [], {"psnr": 1.0})
    assert find_input("recon", "x", ws, require_done=True) == d and find_input("proxy", "x", ws) is None


def test_kaggle_input_roots_under_both_layouts(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from world2.common.paths import find_kaggle_input, kaggle_input_roots

    inp = tmp_path / "input"
    (inp / "world2-src").mkdir(parents=True)  # classic: /kaggle/input/<slug>
    (inp / "datasets" / "someone" / "world2-models").mkdir(parents=True)  # newer: /kaggle/input/<kind>/<owner>/<slug>
    up = inp / "notebooks" / "someone" / "world2-recon-x" / "artifacts" / "recon" / "x"
    up.mkdir(parents=True)
    (inp / "stray.txt").write_text("not a mount")
    assert [r.name for r in kaggle_input_roots(inp)] == ["world2-models", "world2-recon-x", "world2-src"]
    assert find_kaggle_input("world2-models", inp) == inp / "datasets" / "someone" / "world2-models"
    assert find_kaggle_input("missing", inp) is None and kaggle_input_roots(tmp_path / "nope") == []
    # find_input sees an upstream kernel output mounted under the newer layout
    write_manifest(up, "recon", "x", "done", {}, [])
    monkeypatch.setattr("world2.common.paths.KAGGLE_INPUT", inp)
    assert find_input("recon", "x", Workspace(tmp_path / "ws")) == up


def test_install_gpu_stack_accepts_str_paths(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # run.py passes plain strings; smoke v2 died on `'str' object has no attribute 'mkdir'`
    from world2.kaggle import bootstrap

    calls: list[list[str]] = []
    monkeypatch.setattr(bootstrap, "pip", lambda *a, check=True: calls.append(list(a)) or 0)
    monkeypatch.setattr(bootstrap.subprocess, "run", lambda cmd, check=True: calls.append(list(cmd)))
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    status = bootstrap.install_gpu_stack(wheel_dir=str(tmp_path / "absent"), build_wheels_to=str(tmp_path / "wheels"))
    assert status["gsplat"] == "ok" and status["sam2"] == "ok" and status["wheels_built"] == str(tmp_path / "wheels")
    assert (tmp_path / "wheels").is_dir() and any("wheel" in c for c in calls) and "wheel_cache" not in status
    # the smoke kernel directs gsplat's JIT build into the wheels folder and records the stack
    assert status["jit_cache"] == "absent"
    assert os.environ["TORCH_EXTENSIONS_DIR"] == str(tmp_path / "wheels" / "torch_extensions")
    assert load_json(tmp_path / "wheels" / "manifest.json") == bootstrap.stack_manifest()
    # a promoted wheel cache: pinned from the filenames, dependencies still from PyPI (no --no-index)
    cache = tmp_path / "cache"
    cache.mkdir()
    for w in ("gsplat-1.5.3-py3-none-any.whl", "sam_2-1.0-py3-none-any.whl", "lpips-0.1.4-py3-none-any.whl"):
        (cache / w).write_bytes(b"")
    calls.clear()
    status = bootstrap.install_gpu_stack(wheel_dir=cache)
    assert status == {"wheel_cache": "ok", "jit_cache": "absent"} and len(calls) == 2  # pinned install + transformers
    assert calls[0] == ["--find-links", str(cache), "--prefer-binary", "gsplat==1.5.3", "lpips==0.1.4", "sam_2==1.0"]


def test_restore_jit_cache_checks_the_manifest(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from world2.kaggle import bootstrap

    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    wheels = tmp_path / "wheels"
    (wheels / "torch_extensions" / "py313_cu128" / "gsplat_cuda").mkdir(parents=True)
    (wheels / "torch_extensions" / "py313_cu128" / "gsplat_cuda" / "gsplat_cuda.so").write_bytes(b"not really")
    dest = tmp_path / "scratch" / "torch_extensions"
    assert bootstrap.restore_jit_cache(wheels, dest) == "absent" and "TORCH_EXTENSIONS_DIR" not in os.environ
    save_json(wheels / "manifest.json", {**bootstrap.stack_manifest(), "torch": "0.0.0+other"})
    assert bootstrap.restore_jit_cache(wheels, dest) == "stale" and not dest.exists()
    save_json(wheels / "manifest.json", bootstrap.stack_manifest())
    assert bootstrap.restore_jit_cache(wheels, dest, sources_root=tmp_path / "no-sources") == "ok(0 outputs)"
    assert os.environ["TORCH_EXTENSIONS_DIR"] == str(dest)
    assert (dest / "py313_cu128" / "gsplat_cuda" / "gsplat_cuda.so").exists()


def test_realign_ninja_cache_restores_logged_mtimes_and_backdates_sources(tmp_path: Path) -> None:
    from world2.kaggle import bootstrap

    build = tmp_path / "gsplat_cuda"
    build.mkdir()
    for name in ("Adam.o", "gsplat_cuda.so"):
        (build / name).write_bytes(b"x")
    (build / ".ninja_log").write_text(
        "# ninja log v7\n"
        "6\t44187\t1793665304379156982\tAdam.o\t556cfbe72dd706b5\n"
        "0\t53009\t1793665304374045399\tmissing.o\teb06304aaef466fc\n"
        "100\t200\t1793665310\tgsplat_cuda.so\tdeadbeef\n"  # seconds, as older ninja logs
    )
    src = tmp_path / "gsplat" / "cuda"
    (src / "csrc").mkdir(parents=True)
    (src / "csrc" / "Adam.cu").write_text("//")
    assert bootstrap.realign_ninja_cache(build, src) == 2
    assert os.stat(build / "Adam.o").st_mtime_ns == 1793665304379156982
    assert os.stat(build / "gsplat_cuda.so").st_mtime_ns == 1793665310 * 10**9
    assert os.stat(src / "csrc" / "Adam.cu").st_mtime == bootstrap.OLD_SOURCE_TIME
    assert os.stat(build / "Adam.o").st_mtime > os.stat(src / "csrc" / "Adam.cu").st_mtime


def test_capture_and_proxy_stages_end_to_end(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    cap = stages.run(
        "capture",
        "simroom",
        {
            "source": {"kind": "simroom", "spacing": 0.25, "image_w": 64, "image_h": 48, "n_ring": 8, "n_corner": 0},
            "renderer": "cpu",
        },
        ws,
        TimeBudget.unlimited(),
    )
    assert cap["n_frames"] == 8
    rec = stages.run(
        "recon",
        "simroom",
        {"backend": "cpu", "max_steps": 5, "checkpoint_every": 5, "init": "gt", "sh_degree": 0, "max_val_views": 1},
        ws,
        TimeBudget.unlimited(),
    )
    assert rec["n_gaussians"] > 0 and (ws.artifacts / "recon" / "simroom" / "splats.ply").exists()
    prox = stages.run(
        "proxy",
        "simroom",
        {"segmenter": "synthetic", "refine": False, "n_render_views": 1, "renderer": "cpu"},
        ws,
        TimeBudget.unlimited(),
    )
    assert prox["n_objects"] >= 3 and (ws.artifacts / "proxy" / "simroom" / "scene.xml").exists()
    geo = load_json(ws.artifacts / "proxy" / "simroom" / "geometry.json")
    assert any(g["layer"] == "objects" for g in geo)
    man = load_json(ws.artifacts / "proxy" / "simroom" / "manifest.json")
    assert man["status"] == "done" and [i["stage"] for i in man["inputs"]] == ["capture", "recon"]


def test_render_kernel_metadata(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    folder = render_kernel("recon", "mipnerf360_room", timeout_s=1234, overrides=["max_steps=10"], out_root=tmp_path)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert (
        meta["id"] == "tester/world2-recon-mipnerf360-room"
        and meta["machine_shape"] == "NvidiaTeslaT4"
        and meta["kernel_type"] == "script"
    )
    assert (
        meta["kernel_sources"] == ["tester/world2-capture-mipnerf360-room"]
        and "tester/world2-src" in meta["dataset_sources"]
    )
    script = (folder / "run.py").read_text()
    assert 'STAGE = "recon"' in script and "TIMEOUT_S = 1234" in script and "max_steps=10" in script
    assert 'find_input("world2-src")' in script and "/kaggle/input/world2-src" not in script  # resolved by slug
    compile(script, "run.py", "exec")
    assert (
        stage_kaggle_config("fetch_data")["accelerator"] is None
        and kernel_slug("jepa_train", "simroom") == "world2-jepa-train-simroom"
    )


def test_time_budget() -> None:
    b = TimeBudget.from_timeout(100.0, margin_s=20 * 60)
    assert 0 < b.remaining() <= 10.5  # margin capped at 90% of the timeout
    assert not TimeBudget.unlimited().should_stop() and np.isinf(TimeBudget.unlimited().remaining())
