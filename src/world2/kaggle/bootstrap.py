"""Helpers used by generated Kaggle run.py scripts after world2 is installed: env, models, wheels."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from world2.common.paths import KAGGLE_WORKING, kaggle_mount


def kaggle_env() -> dict[str, str]:
    env = {
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "TOKENIZERS_PARALLELISM": "false",
        "WORLD2_WORKSPACE": str(KAGGLE_WORKING),
    }
    models = kaggle_mount("world2-models")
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
    rc = subprocess.run(cmd, check=check).returncode
    print(f"[bootstrap] -> exit {rc}", flush=True)
    return rc


def install_gpu_stack(wheel_dir: Path | str | None = None, build_wheels_to: Path | str | None = None) -> dict[str, str]:
    """gsplat + sam2 (+ lpips, transformers): from cached wheels when present, else from PyPI/git,
    saving the freshly built wheels for the next kernel."""
    status: dict[str, str] = {}
    wheel_dir = Path(wheel_dir) if wheel_dir is not None else kaggle_mount("world2-wheels")
    build_wheels_to = Path(build_wheels_to) if build_wheels_to is not None else None
    pkgs = {"gsplat": "gsplat>=1.5", "lpips": "lpips", "transformers": "transformers>=4.53", "einops": "einops"}
    os.environ.setdefault("SAM2_BUILD_CUDA", "0")
    if wheel_dir is not None and wheel_dir.exists():
        status["jit_cache"] = restore_jit_cache(wheel_dir)
    if wheel_dir is not None and wheel_dir.exists() and any(wheel_dir.glob("*.whl")):
        # the cache holds sam2 (built from git), lpips, einops and, when the build produced one, gsplat
        rc = pip("--no-index", "--find-links", str(wheel_dir), "sam2", "lpips", "einops", check=False)
        status["wheel_cache"] = "ok" if rc == 0 else f"failed({rc})"
        if rc == 0:
            if pip("--no-index", "--find-links", str(wheel_dir), "gsplat", check=False) != 0:
                status["gsplat"] = _install_gsplat()
            pip("transformers>=4.53", check=False)
            return status
    for name, spec in pkgs.items():
        if name == "gsplat":
            status[name] = _install_gsplat()
            continue
        rc = pip(spec, check=False)
        status[name] = "ok" if rc == 0 else f"failed({rc})"
    rc = pip(SAM2_GIT, check=False)
    status["sam2"] = "ok" if rc == 0 else f"failed({rc})"
    if build_wheels_to is not None:
        build_wheels_to.mkdir(parents=True, exist_ok=True)
        # gsplat is left out on purpose: `pip wheel gsplat` would recompile its CUDA extension from
        # the sdist (10+ min); its PyPI install JIT-compiles at first import instead.
        rc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--quiet",
                "--disable-pip-version-check",
                "--no-deps",
                "-w",
                str(build_wheels_to),
                SAM2_GIT,
                "lpips",
                "einops",
            ],
            check=False,
        ).returncode
        status["wheels_built"] = f"{build_wheels_to} (exit {rc})"
    return status


SAM2_GIT = "git+https://github.com/facebookresearch/sam2.git"
GSPLAT_GIT = "git+https://github.com/nerfstudio-project/gsplat.git"
JIT_CACHE_NAME = "torch_extensions"  # subfolder of the world2-wheels dataset holding gsplat's JIT build


def torch_extensions_dir() -> Path:
    """Where torch.utils.cpp_extension puts JIT builds (gsplat 1.5.x compiles ``gsplat_cuda`` there,
    ~5 min on a T4; a cached ``gsplat_cuda.so`` is loaded without rebuilding)."""
    env = os.environ.get("TORCH_EXTENSIONS_DIR")
    return Path(env) if env else Path.home() / ".cache" / "torch_extensions"


def restore_jit_cache(wheel_dir: Path) -> str:
    src = wheel_dir / JIT_CACHE_NAME
    if not src.is_dir():
        return "none"
    dst = torch_extensions_dir()
    shutil.copytree(src, dst, dirs_exist_ok=True)
    for lock in dst.rglob("lock"):
        lock.unlink(missing_ok=True)
    return f"restored {sum(1 for _ in dst.rglob('*.so'))} .so from {src}"


def save_jit_cache(dest_root: Path | str) -> str:
    """Copy the JIT build directory next to the wheels so ``kaggle-promote-wheels`` ships it."""
    src = torch_extensions_dir()
    if not src.is_dir():
        return "none"
    dst = Path(dest_root) / JIT_CACHE_NAME
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("lock", "*.o"))
    return f"saved {sum(1 for _ in dst.rglob('*.so'))} .so to {dst}"


def _install_gsplat() -> str:
    """PyPI first; if no release fits this torch/Python, build-less install from git (JIT at import)."""
    if pip("gsplat>=1.5", check=False) == 0:
        return "ok(pypi)"
    env_before = os.environ.get("BUILD_NO_CUDA")
    os.environ["BUILD_NO_CUDA"] = "1"
    try:
        rc = pip("--no-build-isolation", GSPLAT_GIT, check=False)
    finally:
        if env_before is None:
            os.environ.pop("BUILD_NO_CUDA", None)
        else:
            os.environ["BUILD_NO_CUDA"] = env_before
    return "ok(git,jit)" if rc == 0 else f"failed({rc})"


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
