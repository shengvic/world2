"""Helpers used by generated Kaggle run.py scripts after world2 is installed: env, models, wheels."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from world2.common.io import load_json, save_json
from world2.common.paths import KAGGLE_WORKING, find_kaggle_input

JIT_CACHE_SUBDIR = "torch_extensions"  # gsplat's JIT-built CUDA ops, next to the wheels in world2-wheels


def kaggle_env() -> dict[str, str]:
    env = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "TOKENIZERS_PARALLELISM": "false",
        "WORLD2_WORKSPACE": str(KAGGLE_WORKING),
    }
    models = find_kaggle_input("world2-models")
    if models is not None:
        env["HF_HOME"] = str(models / "hf")
        env["TORCH_HOME"] = str(models / "torch")
        env["MENAGERIE_CACHE_DIR"] = str(models / "menagerie")
    for k, v in env.items():
        os.environ.setdefault(k, v)
    return env


def pip(*args: str, check: bool = True) -> int:
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *args]
    print("[bootstrap]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check).returncode


def stack_manifest() -> dict[str, str]:
    import torch

    return {"torch": torch.__version__, "cuda": str(torch.version.cuda), "python": platform.python_version()}


def restore_jit_cache(wheel_dir: Path, dest: Path = Path("/kaggle/tmp") / JIT_CACHE_SUBDIR) -> str:
    """Copy a promoted ``torch_extensions/`` cache to a writable place and point TORCH_EXTENSIONS_DIR
    at it, so gsplat skips its ~5 min CUDA JIT build — only when the cache's manifest matches the
    running torch / CUDA / Python (a build from another torch may not load)."""
    src = wheel_dir / JIT_CACHE_SUBDIR
    manifest = wheel_dir / "manifest.json"
    if not src.is_dir() or not manifest.exists():
        return "absent"
    try:
        if load_json(manifest) != stack_manifest():
            return "stale"
    except Exception:
        return "unreadable"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(dest)
    return "ok"


def install_gpu_stack(wheel_dir: str | Path | None = None, build_wheels_to: str | Path | None = None) -> dict[str, str]:
    """gsplat + sam2 (+ lpips, transformers): from cached wheels when present, else from PyPI/git,
    saving the freshly built wheels for the next kernel. Paths may be strings (run.py passes them).
    With ``build_wheels_to`` (the smoke kernel) the gsplat JIT build also lands there, with a
    manifest, so ``make kaggle-promote-wheels`` ships it; later kernels restore it when it matches."""
    wheel_dir = Path(wheel_dir) if wheel_dir is not None else None
    build_wheels_to = Path(build_wheels_to) if build_wheels_to is not None else None
    status: dict[str, str] = {}
    if wheel_dir is not None:
        status["jit_cache"] = restore_jit_cache(wheel_dir)
    if build_wheels_to is not None:
        build_wheels_to.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_EXTENSIONS_DIR"] = str(build_wheels_to / JIT_CACHE_SUBDIR)
        save_json(build_wheels_to / "manifest.json", stack_manifest())
    pkgs = {"gsplat": "gsplat>=1.5", "lpips": "lpips", "transformers": "transformers>=4.53", "einops": "einops"}
    wheels = sorted(wheel_dir.glob("*.whl")) if wheel_dir is not None and wheel_dir.exists() else []
    if wheels:
        # Pin exactly what the cache holds (name-version from the wheel filenames) and let pip fetch
        # their dependencies from PyPI: with --no-index a single missing dependency (jaxtyping,
        # hydra-core, ...) would fail the whole install and fall back to building SAM 2 from git.
        pins = sorted({f"{w.name.split('-')[0]}=={w.name.split('-')[1]}" for w in wheels})
        rc = pip("--find-links", str(wheel_dir), "--prefer-binary", *pins, check=False)
        status["wheel_cache"] = "ok" if rc == 0 else f"failed({rc})"
        if rc == 0:
            pip("transformers>=4.53", check=False)
            return status
    for name, spec in pkgs.items():
        rc = pip(spec, check=False)
        status[name] = "ok" if rc == 0 else f"failed({rc})"
    os.environ.setdefault("SAM2_BUILD_CUDA", "0")
    rc = pip("git+https://github.com/facebookresearch/sam2.git", check=False)
    status["sam2"] = "ok" if rc == 0 else f"failed({rc})"
    if build_wheels_to is not None:
        build_wheels_to.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--quiet",
                "--no-deps",
                "-w",
                str(build_wheels_to),
                "gsplat",
                "git+https://github.com/facebookresearch/sam2.git",
                "lpips",
                "einops",
            ],
            check=False,
        )
        status["wheels_built"] = str(build_wheels_to)
    return status


def snapshot_models(
    out_dir: Path, hf_models: tuple[str, ...] = ("facebook/vjepa2-vitl-fpc64-256", "facebook/sam2.1-hiera-small")
) -> dict[str, str]:
    """Download model weights into a folder that can be promoted to the world2-models dataset."""
    status: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        for m in hf_models:
            try:
                snapshot_download(m, cache_dir=str(out_dir / "hf" / "hub"))
                status[m] = "ok"
            except Exception as e:  # pragma: no cover
                status[m] = f"failed: {e!r}"[:200]
    except Exception as e:  # pragma: no cover
        status["huggingface_hub"] = f"failed: {e!r}"[:200]
    return status
