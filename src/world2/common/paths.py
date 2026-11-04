"""Workspace layout: where stages read inputs and write artifacts, locally and on Kaggle."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def is_kaggle() -> bool:
    return KAGGLE_WORKING.exists() and (KAGGLE_INPUT.exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ)


def kaggle_mounts(root: Path = KAGGLE_INPUT, max_depth: int = 3) -> list[Path]:
    """Every directory up to ``max_depth`` below ``/kaggle/input``.

    Observed 2026-11-03: datasets are mounted at ``/kaggle/input/datasets/<user>/<slug>/`` (not at
    ``/kaggle/input/<slug>/`` as older docs say); kernel outputs and models use sibling folders
    ``notebooks/`` and ``models/`` ``[verify]``. Walking a few levels covers both layouts.
    """
    out: list[Path] = []
    if not root.is_dir():
        return out

    def walk(d: Path, depth: int) -> None:
        try:
            children = sorted(p for p in d.iterdir() if p.is_dir())
        except OSError:
            return
        for c in children:
            out.append(c)
            if depth < max_depth:
                walk(c, depth + 1)

    walk(root, 1)
    return out


def kaggle_mount(slug: str, root: Path = KAGGLE_INPUT) -> Path | None:
    """The mounted folder of the dataset/kernel ``slug`` (``world2-models``), wherever Kaggle put it."""
    for m in kaggle_mounts(root):
        if m.name == slug:
            return m
    return None


def models_dir() -> Path | None:
    """Root of the promoted ``world2-models`` dataset (``WORLD2_MODELS_DIR`` or the Kaggle mount)."""
    env = os.environ.get("WORLD2_MODELS_DIR")
    if env:
        return Path(env)
    return kaggle_mount("world2-models")


def resolve_model(model_id: str, root: Path | None = None) -> str:
    """``org/name`` → the local snapshot folder written by ``fetch_models`` (``<root>/hf/<org>/<name>``,
    also under a ``models/`` prefix), or the id unchanged so the loader falls back to the Hub.

    Snapshots are real files (``snapshot_download(local_dir=…)``): the Hub cache layout links model
    blobs to a shared store and those links do not survive a Kaggle kernel-output download."""
    root = root if root is not None else models_dir()
    if root is None or not root.is_dir():
        return model_id
    for base in (root, root / "models", *sorted(p for p in root.glob("*/models") if p.is_dir())):
        d = base / "hf" / model_id
        if d.is_dir() and any(p.suffix in (".json", ".pt", ".safetensors") for p in d.iterdir()):
            return str(d)
    return model_id


@dataclass(frozen=True)
class Workspace:
    """Root for run outputs: ``<root>/artifacts/<stage>/<scene>/``."""

    root: Path

    @classmethod
    def default(cls) -> Workspace:
        env = os.environ.get("WORLD2_WORKSPACE")
        if env:
            return cls(Path(env))
        if is_kaggle():
            return cls(KAGGLE_WORKING)
        return cls(Path.cwd())

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    def stage_dir(self, stage: str, scene: str, create: bool = True) -> Path:
        d = self.artifacts / stage / scene
        if create:
            d.mkdir(parents=True, exist_ok=True)
        return d

    def cache_dir(self) -> Path:
        d = self.root / "cache"
        d.mkdir(parents=True, exist_ok=True)
        return d


def repo_root() -> Path:
    """Best-effort repository root (for configs/ and kaggle/ templates)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def configs_dir() -> Path:
    return repo_root() / "configs"
