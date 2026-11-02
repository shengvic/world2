"""Workspace layout: where stages read inputs and write artifacts, locally and on Kaggle."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")


# Kaggle mounts inputs either directly as /kaggle/input/<slug> (classic) or grouped by kind as
# /kaggle/input/<kind>/<owner>/<slug> (newer kernels; both layouts have been seen in one kernel).
# Inputs are therefore always resolved by slug through the helpers below, never by a fixed path.
KAGGLE_INPUT_KINDS = ("datasets", "notebooks", "competitions", "models")


def is_kaggle() -> bool:
    return KAGGLE_WORKING.exists() and (KAGGLE_INPUT.exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ)


def kaggle_input_roots(root: Path | None = None) -> list[Path]:
    """Mount root of every attached input (dataset, kernel output, ...) under either layout."""
    root = root if root is not None else KAGGLE_INPUT
    if not root.is_dir():
        return []
    roots: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if child.name in KAGGLE_INPUT_KINDS:
            for owner in sorted(child.iterdir()):
                if owner.is_dir():
                    roots.extend(p for p in sorted(owner.iterdir()) if p.is_dir())
        else:
            roots.append(child)
    return roots


def find_kaggle_input(slug: str, root: Path | None = None) -> Path | None:
    """Mount root of the input whose slug is ``slug`` (any owner, either layout), or None."""
    for p in kaggle_input_roots(root):
        if p.name == slug:
            return p
    return None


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
