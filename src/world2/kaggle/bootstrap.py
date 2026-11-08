"""Helpers used by generated Kaggle run.py scripts after world2 is installed: env, models, wheels."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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


def install_gpu_stack(
    wheel_dir: Path | str | None = None,
    build_wheels_to: Path | str | None = None,
    build_missing_wheel_to: Path | str | None = None,
) -> dict[str, str]:
    """gsplat + sam2 (+ lpips, transformers): from cached wheels when present, else from PyPI/git,
    saving the freshly built wheels for the next kernel (``build_wheels_to``: the smoke kernel copies the
    whole cache there and builds the missing gsplat wheel). ``build_missing_wheel_to`` is the same for
    every other GPU kernel, limited to the one thing that matters: when the cache has no working gsplat
    wheel for this torch/CUDA tag the kernel builds it there (``<dir>/<tag>/gsplat-*.whl``, ≈ 6 min — the
    time the JIT build would have cost anyway) and installs it, so the stage runs with the compiled
    extension and the wheel sits in the kernel output for ``make kaggle-promote-wheels-from`` (Kaggle's
    image pool mixes cu128 and cu130 and three smoke runs in a row landed on cu128 on 2026-11-08)."""
    status: dict[str, str] = {}
    wheel_dir = Path(wheel_dir) if wheel_dir is not None else kaggle_mount("world2-wheels")
    build_wheels_to = Path(build_wheels_to) if build_wheels_to is not None else None
    build_missing = Path(build_missing_wheel_to) if build_missing_wheel_to is not None else None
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
                # a gsplat wheel in the cache carries the compiled `gsplat.csrc` extension (built by the
                # smoke kernel): no JIT build at all. Without one, PyPI's sdist installs JIT-only.
                # Pinned to the wheel's version so pip picks the local binary wheel over PyPI's sdist;
                # PyPI stays enabled for gsplat's dependencies (`--no-index` failed on `jaxtyping`).
                tag = cuda_tag()
                wheel = find_gsplat_wheel(wheel_dir, tag)
                spec = f"gsplat=={wheel.name.split('-')[1]}" if wheel else "gsplat"
                links = str(wheel.parent) if wheel else str(wheel_dir)
                stale_wheel = False
                if pip("--find-links", links, spec, check=False) == 0:
                    ok, info = gsplat_csrc_status()
                    if ok or wheel is None:
                        where = f"wheel {wheel.parent.name}/" if wheel else "cached sdist"
                        status["gsplat"] = f"ok({where}, csrc={ok}, {info}, {tag})"
                    else:
                        # the wheel is on disk but its extension does not import: it was built for
                        # another torch/CUDA tag (2026-11-05: Kaggle's image pool mixes torch cu128 and
                        # cu130 and every cu130 kernel silently fell back to a 330 s JIT build per
                        # process). Drop it, JIT from PyPI now, and let the smoke kernel build a
                        # wheel for this tag.
                        stale_wheel = True
                        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "gsplat"], check=False)
                        status["gsplat"] = (
                            f"stale wheel {wheel.parent.name}/{wheel.name} ({info}) → {_install_gsplat()}"
                        )
                else:
                    status["gsplat"] = _install_gsplat()
                pip("transformers>=4.53", check=False)
                if build_missing is not None and build_wheels_to is None and (stale_wheel or wheel is None):
                    # no working wheel for this tag: build one now and run on it (no JIT in this kernel
                    # either), leaving it in the output for promotion
                    status["gsplat_wheel"] = build_gsplat_wheel(build_missing / tag)
                    built = sorted((build_missing / tag).glob("gsplat-*.whl"))
                    if built:
                        rc = pip(
                            "--find-links",
                            str(built[-1].parent),
                            "--force-reinstall",
                            "--no-deps",
                            f"gsplat=={built[-1].name.split('-')[1]}",
                            check=False,
                        )
                        ok, info = gsplat_csrc_status()
                        status["gsplat"] += f" → built {tag}/{built[-1].name} (install exit {rc}, csrc={ok}, {info})"
                if build_wheels_to is not None:  # the smoke kernel: keep the cache complete for promotion
                    build_wheels_to.mkdir(parents=True, exist_ok=True)
                    for whl in wheel_dir.glob("*.whl"):
                        if whl.name.startswith("gsplat-"):
                            if wheel == whl and not stale_wheel:  # legacy root wheel that works: file it by tag
                                (build_wheels_to / tag).mkdir(exist_ok=True)
                                shutil.copy2(whl, build_wheels_to / tag / whl.name)
                            continue
                        shutil.copy2(whl, build_wheels_to / whl.name)
                    for sub in wheel_dir.glob("cu*/gsplat-*.whl"):  # every other tag's wheel survives
                        if not (stale_wheel and sub == wheel):
                            (build_wheels_to / sub.parent.name).mkdir(exist_ok=True)
                            shutil.copy2(sub, build_wheels_to / sub.parent.name / sub.name)
                    if stale_wheel or wheel is None or wheel.parent.name != tag:
                        status["gsplat_wheel"] = build_gsplat_wheel(build_wheels_to / tag)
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
        status["gsplat_wheel"] = build_gsplat_wheel(build_wheels_to / cuda_tag())


def cuda_tag() -> str:
    """``cu128`` / ``cu130`` … from the installed torch (``cpu`` without CUDA): compiled extensions
    are only valid for the torch build that compiled them, so cached wheels are filed per tag."""
    try:
        import torch

        return "cu" + torch.version.cuda.replace(".", "") if torch.version.cuda else "cpu"
    except Exception:  # pragma: no cover
        return "cpu"


def find_gsplat_wheel(wheel_dir: Path, tag: str) -> Path | None:
    """``<wheel_dir>/<tag>/gsplat-*.whl`` if present, else a legacy wheel at the root (whose tag is
    unknown: it is import-tested before use)."""
    for folder in (wheel_dir / tag, wheel_dir):
        found = sorted(folder.glob("gsplat-*.whl"))
        if found:
            return found[-1]
    return None


def gsplat_csrc_status() -> tuple[bool, str]:
    """Import gsplat's compiled extension for real in a fresh interpreter: ``(True, torch version)``
    or ``(False, last error line)``. Checking only that ``gsplat/csrc*.so`` exists is not enough: a
    wheel built against another torch/CUDA tag is present but raises ImportError, and gsplat then
    quietly JIT-compiles instead."""
    code = "import torch, gsplat.csrc; print('torch', torch.__version__)"
    r = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    if r.returncode == 0:
        return True, r.stdout.strip()
    lines = [ln for ln in r.stderr.strip().splitlines() if ln.strip()]
    return False, (lines[-1] if lines else f"exit {r.returncode}")[:200]


def build_gsplat_wheel(dest: Path, arch_list: str = "7.5") -> str:
    """Build a binary gsplat wheel with its CUDA extension compiled in (``gsplat.csrc``; ≈ 10 min on
    a T4 for sm_75) so later kernels import it without any JIT step. Needs torch + nvcc at build
    time, hence ``--no-build-isolation``. ``dest`` is normally ``wheels/<cuda_tag()>/``."""
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from importlib.metadata import version

        spec = f"gsplat=={version('gsplat')}"
    except Exception:
        spec = "gsplat>=1.5"
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST=os.environ.get("TORCH_CUDA_ARCH_LIST", arch_list), MAX_JOBS="4")
    t0 = time.time()
    rc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--quiet",
            "--disable-pip-version-check",
            "--no-build-isolation",
            "--no-deps",
            "--no-binary",
            "gsplat",
            "-w",
            str(dest),
            spec,
        ],
        check=False,
        env=env,
    ).returncode
    built = sorted(p.name for p in dest.glob("gsplat-*.whl"))
    return f"{spec} → {built} in {time.time() - t0:.0f} s (exit {rc})"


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
        f"{stamped} outputs stamped from .ninja_log, {n_src} source files aged; ninja: {ninja_explain(dst)}"
    )


def ninja_explain(ext_dir: Path, max_lines: int = 3) -> str:
    """What ninja would rebuild in each cached build directory and why (``ninja -n -d explain``),
    so a kernel log shows the reason when a restored cache is not accepted."""
    ninja = shutil.which("ninja")
    if ninja is None:
        return "ninja not found"
    verdicts = []
    for build_file in ext_dir.rglob("build.ninja"):
        try:
            p = subprocess.run(
                [ninja, "-C", str(build_file.parent), "-n", "-d", "explain"],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except Exception as e:  # pragma: no cover - diagnostics only
            verdicts.append(f"{build_file.parent.name}: {e.__class__.__name__}")
            continue
        lines = (p.stdout + p.stderr).splitlines()
        if any("no work to do" in ln for ln in lines):
            verdicts.append(f"{build_file.parent.name}: no work to do")
        else:
            why = [ln.replace("ninja explain: ", "") for ln in lines if "ninja explain:" in ln][:max_lines]
            verdicts.append(
                f"{build_file.parent.name}: rebuild ({'; '.join(why) or (lines[-1] if lines else 'unknown')})"
            )
    return "; ".join(verdicts) if verdicts else "no build.ninja"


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


def _snapshot_present(present: Path | None, model_id: str, marker: str | None = None) -> bool:
    """Is ``hf/<model_id>`` (with weights, and ``marker`` if given) already in the mounted dataset?"""
    if present is None:
        return False
    d = present / "hf" / model_id
    if not d.is_dir() or not any(p.suffix in (".pt", ".safetensors", ".json") for p in d.rglob("*")):
        return False
    return marker is None or (d / marker).exists()


def snapshot_models(
    out_dir: Path,
    hf_models: tuple[str, ...] = ("facebook/vjepa2-vitl-fpc64-256", "facebook/sam2.1-hiera-small"),
    present: Path | None = None,
) -> dict[str, str]:
    """Download model weights into a folder that can be promoted to the world2-models dataset.

    Each repo lands as plain files under ``<out_dir>/hf/<org>/<name>/`` (``local_dir`` mode): the
    Hub cache layout (``hub/models--org--name/blobs`` → shared ``hub/blobs``) uses links that a
    Kaggle kernel-output download drops, which left the 2026-11-04 snapshot without its weights.
    ``original/*`` (the 4.8 GB V-JEPA 2 research checkpoint) and notebooks are skipped. Models
    already under ``present`` (the mounted ``world2-models``) are not downloaded again — the
    promote step merges this output over the dataset's current version.
    """
    status: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        for m in hf_models:
            if _snapshot_present(present, m):
                status[m] = f"present in {present}"
                continue
            try:
                snapshot_download(
                    m,
                    local_dir=str(out_dir / "hf" / m),
                    # flax / tf copies of the weights are never loaded (CLIP ViT-B/32 ships
                    # pytorch_model.bin, flax and tf copies of the same 0.6 GB and no safetensors)
                    ignore_patterns=["original/*", "*.ipynb", ".gitattributes", "*.msgpack", "*.h5"],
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


TORCH_HUB_WEIGHTS = ("https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",)  # lpips' AlexNet backbone


def snapshot_torch_hub(
    out_dir: Path, urls: Iterable[str] = TORCH_HUB_WEIGHTS, present: Path | None = None
) -> dict[str, str]:
    """Pre-download torch-hub checkpoints into ``<out_dir>/torch/hub/checkpoints/`` so a kernel with
    ``TORCH_HOME=<world2-models>/torch`` (set by ``kaggle_env`` when that folder exists) finds them
    without a download — the ``lpips`` package loads torchvision's AlexNet weights this way."""
    status: dict[str, str] = {}
    dest = out_dir / "torch" / "hub" / "checkpoints"
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        if present is not None and (present / "torch" / "hub" / "checkpoints" / name).exists():
            status[name] = f"present in {present}"
            continue
        try:
            import torch

            dest.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(url, str(dest / name), progress=False)
            status[name] = f"ok ({(dest / name).stat().st_size / 1e6:.1f} MB)"
        except Exception as e:  # pragma: no cover - network
            status[name] = f"failed: {e!r}"[:200]
    return status


WAN_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN_PROMPT = (
    "A photorealistic video of a real indoor room filmed by a camera moving slowly through it: furniture, "
    "walls and floor with natural lighting, fine textures and sharp detail, consistent across frames."
)
WAN_KEEP = ("model_index.json", "transformer/*", "vae/*", "scheduler/*", "tokenizer/*")
WAN_TEXT = ("text_encoder/*", "tokenizer/*")


def snapshot_wan(
    out_dir: Path,
    model_id: str = WAN_MODEL_ID,
    prompt: str = WAN_PROMPT,
    negative_prompt: str = "",
    fp16: bool = True,
    max_sequence_length: int = 512,
    present: Path | None = None,
    scratch: Path | None = None,
) -> str:
    """The refiner's Wan 2.1 snapshot for ``world2-models`` (ADR-011): transformer (converted to fp16
    when ``fp16``: ≈ 2.8 GB instead of 5.7), VAE, scheduler config, tokenizer, and
    ``prompt_embeds.pt`` — the fixed prompt (and the empty negative prompt) encoded ONCE here on
    CPU with the ≈ 11 GB umT5-XXL encoder, which is downloaded to ``scratch`` and deleted again,
    so no GPU kernel ever loads a text encoder. Returns a one-line status."""
    prompt = prompt or WAN_PROMPT
    local = out_dir / "hf" / model_id
    if _snapshot_present(present, model_id, "prompt_embeds.pt"):
        return f"present in {present}"
    try:
        import torch
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        t0 = time.time()
        snapshot_download(model_id, local_dir=str(local), allow_patterns=list(WAN_KEEP))
        shutil.rmtree(local / ".cache", ignore_errors=True)
        notes = [f"snapshot {time.time() - t0:.0f} s"]
        if fp16:
            notes.append(_convert_transformer_fp16(local))
        # the text encoder: scratch space outside the kernel output
        # /kaggle/tmp sits on the kernel's root disk, not under the ≈ 20 GB /kaggle/working allowance
        # (fetch_models v4 ran out of space with the scratch inside the output folder)
        scratch = scratch or (Path("/kaggle/tmp/wan_text") if KAGGLE_WORKING.exists() else out_dir.parent / "wan_text")
        scratch.mkdir(parents=True, exist_ok=True)
        t1 = time.time()
        snapshot_download(model_id, local_dir=str(scratch), allow_patterns=list(WAN_TEXT))
        emb = encode_prompts_umt5(scratch, [prompt, negative_prompt], max_sequence_length)
        payload = {
            "model": model_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "max_sequence_length": max_sequence_length,
            "prompt_embeds": emb[0:1].to(torch.float16),
            "negative_prompt_embeds": emb[1:2].to(torch.float16),
            "text_encoder_dtype": "bfloat16",
        }
        torch.save(payload, local / "prompt_embeds.pt")
        shutil.rmtree(scratch, ignore_errors=True)
        notes.append(f"prompt_embeds {tuple(emb.shape[1:])} in {time.time() - t1:.0f} s (text encoder deleted)")
        n = sum(p.stat().st_size for p in local.rglob("*") if p.is_file())
        return f"ok ({n / 1e9:.2f} GB; {'; '.join(notes)})"
    except Exception as e:  # pragma: no cover - network / heavy
        return f"failed: {e!r}"[:400]


def _convert_transformer_fp16(local: Path) -> str:
    """Re-save ``transformer/`` in fp16 (the Hub copy is fp32 or bf16; the T4 runs fp16 anyway)."""
    import torch
    from diffusers import WanTransformer3DModel  # type: ignore[import-not-found]

    t0 = time.time()
    folder = local / "transformer"
    before = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
    tr = WanTransformer3DModel.from_pretrained(str(local), subfolder="transformer", torch_dtype=torch.float16)
    tmp = local / "transformer_fp16"
    shutil.rmtree(tmp, ignore_errors=True)
    tr.save_pretrained(str(tmp), max_shard_size="20GB")
    del tr
    shutil.rmtree(folder)
    tmp.rename(folder)
    after = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
    return f"transformer fp16 {before / 1e9:.2f} → {after / 1e9:.2f} GB in {time.time() - t0:.0f} s"


def encode_prompts_umt5(model_dir: Path, prompts: list[str], max_sequence_length: int = 512) -> Any:
    """What ``WanPipeline._get_t5_prompt_embeds`` does, on CPU: tokenize to ``max_sequence_length``,
    run the umT5 encoder, keep each prompt's real tokens and zero-pad to the full length.
    Returns ``(len(prompts), max_sequence_length, 4096)`` float32."""
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel  # type: ignore[import-not-found]

    tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))
    enc: Any = None
    kws: list[dict[str, Any]] = [{"dtype": torch.bfloat16}, {"torch_dtype": torch.bfloat16}, {}]
    for kw in kws:  # transformers 5 / 4 / fp32
        try:
            enc = UMT5EncoderModel.from_pretrained(str(model_dir / "text_encoder"), **kw)
            break
        except TypeError:  # pragma: no cover
            continue
    assert enc is not None
    enc.eval()
    clean = [" ".join(p.split()) for p in prompts]
    inputs = tok(
        clean,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        hidden = enc(inputs.input_ids, inputs.attention_mask).last_hidden_state.float()
    seq_lens = inputs.attention_mask.gt(0).sum(dim=1).long()
    out = torch.zeros_like(hidden)
    for i, n in enumerate(seq_lens.tolist()):
        out[i, :n] = hidden[i, :n]
    del enc
    return out
