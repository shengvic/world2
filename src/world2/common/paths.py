"""Workspace layout: where stages read inputs and write artifacts, locally and on Kaggle."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


def is_kaggle() -> bool:
    return KAGGLE_WORKING.exists() and (KAGGLE_INPUT.exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ)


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
