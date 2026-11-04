"""Helpers used by generated Kaggle run.py scripts after world2 is installed: env, models, wheels."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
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
        # HF / sam2 model ids are resolved to the flat snapshots in here by `paths.resolve_model`; the
        # cache-style variables are only set when such a cache exists (the mount is read-only, so
        # pointing HF_HOME / TORCH_HOME at an empty folder would break any download).
        env["WORLD2_MODELS_DIR"] = str(models)
        if (models / "hf" / "hub").is_dir():
            env["HF_HOME"] = str(models / "hf")
        if (models / "torch").is_dir():
            env["TORCH_HOME"] = str(models / "torch")
        if (models / "menagerie").is_dir():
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
    try:
        if wheel_dir is not None and wheel_dir.exists() and any(wheel_dir.glob("*.whl")):
            # the cache holds SAM-2 (the sam2 repo's distribution name; wheel `sam_2-*.whl`), lpips,
            # einops and, when the build produced one, gsplat. SAM-2's own dependencies (hydra-core,
            # iopath, …) are not cached, so PyPI stays enabled: `--no-index` made this step fail in
            # every kernel so far and sam2 was rebuilt from git (≈ 2 min) each time.
            rc = pip("--find-links", str(wheel_dir), "SAM-2", "lpips", "einops", check=False)
            status["wheel_cache"] = "ok" if rc == 0 else f"failed({rc})"
            if rc == 0:
                if pip("--no-index", "--find-links", str(wheel_dir), "gsplat", check=False) != 0:
                    status["gsplat"] = _install_gsplat()
                pip("transformers>=4.53", check=False)
                return status
        _install_from_scratch(status, pkgs, build_wheels_to)
        return status
    finally:
        # after the installs: the restored build must be newer than gsplat's freshly installed sources
        if wheel_dir is not None and wheel_dir.exists():
            status["jit_cache"] = restore_jit_cache(wheel_dir)


def _install_from_scratch(status: dict[str, str], pkgs: dict[str, str], build_wheels_to: Path | None) -> None:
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


SAM2_GIT = "git+https://github.com/facebookresearch/sam2.git"
GSPLAT_GIT = "git+https://github.com/nerfstudio-project/gsplat.git"
JIT_CACHE_NAME = "torch_extensions"  # subfolder of the world2-wheels dataset holding gsplat's JIT build


def torch_extensions_dir() -> Path:
    """Where torch.utils.cpp_extension puts JIT builds (gsplat 1.5.x compiles ``gsplat_cuda`` there,
    ~5 min on a T4; a cached ``gsplat_cuda.so`` is loaded without rebuilding)."""
    env = os.environ.get("TORCH_EXTENSIONS_DIR")
    return Path(env) if env else Path.home() / ".cache" / "torch_extensions"


def _ninja_log_entries(log: Path) -> list[tuple[str, int]]:
    """(output path, mtime in ns) per ``.ninja_log`` line (v6 stores ns; older versions ms or s)."""
    out: list[tuple[str, int]] = []
    for line in log.read_text(errors="replace").splitlines():
        parts = line.split("\t")
        if line.startswith("#") or len(parts) < 5:
            continue
        try:
            t = int(parts[2])
        except ValueError:
            continue
        t_ns = t if t > 10**15 else (t * 10**6 if t > 10**11 else t * 10**9)
        out.append((parts[3], t_ns))
    return out


def source_trees_for_jit(names: Iterable[str] = ("gsplat",)) -> list[Path]:
    """Installed packages whose sources feed JIT builds (gsplat's ``cuda/csrc``)."""
    import importlib.util

    trees: list[Path] = []
    for name in names:
        spec = importlib.util.find_spec(name)
        if spec and spec.origin:
            trees.append(Path(spec.origin).parent)
    return trees


def restore_jit_cache(wheel_dir: Path, source_trees: list[Path] | None = None) -> str:
    """Copy the cached build back so ninja finds nothing to do. torch always re-emits build.ninja and
    runs ninja; ninja rebuilds an output when (a) it is older than an input, (b) its ``.ninja_log``
    entry is missing, has another command hash or an mtime older than an input, or (c) its mtime
    differs from the one recorded in ``.ninja_deps`` ("stored deps info out of date"). gsplat's
    sources are reinstalled by pip in every kernel (fresh mtimes), so: every output is stamped with
    the mtime its ``.ninja_log`` entry records (satisfies b and c) and the installed source trees are
    stamped one day older than the oldest entry (satisfies a). Restamping everything to "now", as
    before, broke (c) and rebuilt gsplat for 309 s in recon v1 and proxy v1."""
    src = wheel_dir / JIT_CACHE_NAME
    if not src.is_dir():
        return "none"
    dst = torch_extensions_dir()
    shutil.copytree(src, dst, dirs_exist_ok=True)
    for lock in dst.rglob("lock"):
        lock.unlink(missing_ok=True)
    stamped = 0
    oldest: int | None = None
    for log in dst.rglob(".ninja_log"):
        for out, t_ns in _ninja_log_entries(log):
            p = log.parent / out
            if p.exists():
                os.utime(p, ns=(t_ns, t_ns))
                stamped += 1
            oldest = t_ns if oldest is None else min(oldest, t_ns)
    n_src = 0
    if oldest is not None:
        old = oldest - 86400 * 10**9
        for tree in source_trees if source_trees is not None else source_trees_for_jit():
            for p in tree.rglob("*"):
                if p.is_file():
                    os.utime(p, ns=(old, old))
                    n_src += 1
    else:  # no ninja log in the cache: at least make the outputs newer than the sources
        for p in dst.rglob("*"):
            if p.is_file():
                os.utime(p, None)
    n_obj = sum(1 for _ in dst.rglob("*.o"))
    return (
        f"restored {sum(1 for _ in dst.rglob('*.so'))} .so, {n_obj} .o from {src}; "
        f"{stamped} outputs stamped from .ninja_log, {n_src} source files aged"
    )


def save_jit_cache(dest_root: Path | str) -> str:
    """Copy the JIT build directory next to the wheels so ``kaggle-promote-wheels`` ships it."""
    src = torch_extensions_dir()
    if not src.is_dir():
        return "none"
    dst = Path(dest_root) / JIT_CACHE_NAME
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("lock"))  # keep the .o objects
    return f"saved {sum(1 for _ in dst.rglob('*.so'))} .so, {sum(1 for _ in dst.rglob('*.o'))} .o to {dst}"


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
    """Download model weights into a folder that can be promoted to the world2-models dataset.

    Each repo lands as plain files under ``<out_dir>/hf/<org>/<name>/`` (``local_dir`` mode): the
    Hub cache layout (``hub/models--org--name/blobs`` → shared ``hub/blobs``) uses links that a
    Kaggle kernel-output download drops, which left the 2026-11-04 snapshot without its weights.
    ``original/*`` (the 4.8 GB V-JEPA 2 research checkpoint) and notebooks are skipped.
    """
    status: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        for m in hf_models:
            try:
                snapshot_download(
                    m,
                    local_dir=str(out_dir / "hf" / m),
                    ignore_patterns=["original/*", "*.ipynb", ".gitattributes"],
                )
                local = out_dir / "hf" / m
                shutil.rmtree(local / ".cache", ignore_errors=True)  # download metadata, not needed
                n = sum(p.stat().st_size for p in local.rglob("*") if p.is_file())
                status[m] = f"ok ({n / 1e9:.2f} GB)"
            except Exception as e:  # pragma: no cover
                status[m] = f"failed: {e!r}"[:200]
    except Exception as e:  # pragma: no cover
        status["huggingface_hub"] = f"failed: {e!r}"[:200]
    return status
