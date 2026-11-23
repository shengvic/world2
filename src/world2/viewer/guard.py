"""The exporter's output guard (ruling 13): a bundle is never written over or into what it reads,
into a workspace's artifacts, an input root, ``data/``, or a path git would track."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

from world2.common.io import load_json
from world2.common.paths import Workspace, repo_root
from world2.kaggle.artifacts import input_roots

BUNDLE_SCHEMA = "world2.viewer-bundle/1"
GIT_TIMEOUT_S = 20.0


class BundleError(ValueError):
    """The export is refused; nothing was written."""


def _overlaps(out: Path, protected: Path) -> str | None:
    if out == protected:
        return "is"
    if out.is_relative_to(protected):
        return "lies inside"
    if protected.is_relative_to(out):
        return "contains"
    return None


def _protected(reads: Iterable[Path], ws: Workspace) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = [(Path(r).resolve(), "an input of this export") for r in reads]
    art = ws.artifacts.resolve()
    out.append((art, "the workspace artifacts"))
    for root in input_roots(ws):
        if not root.is_dir():
            continue
        r = root.resolve()
        out.append((r, "an input root"))
        if r != art and r.name == "artifacts":
            out.append((r.parent, "the folder of an input root"))
    out.append(((repo_root() / "data").resolve(), "the repository data folder"))
    out.append(((ws.root / "data").resolve(), "the workspace data folder"))
    return out


def _git_dir_above(p: Path) -> Path | None:
    while not p.exists():
        p = p.parent
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return d
    return None


def _check_git(out: Path) -> None:
    repo = _git_dir_above(out)
    if repo is None:
        return
    try:
        rc = subprocess.run(
            ["git", "-C", str(repo), "check-ignore", "-q", "--", str(out)],
            check=False,
            capture_output=True,
            timeout=GIT_TIMEOUT_S,
        ).returncode
    except (OSError, subprocess.TimeoutExpired) as e:
        raise BundleError(f"{out} is inside {repo} and git check-ignore could not run ({e}); refused") from e
    if rc == 1:
        raise BundleError(
            f"{out} is inside the git repository at {repo} and not ignored; write the bundle under an ignored "
            "path such as out/ or outside the repository"
        )
    if rc != 0:
        raise BundleError(f"{out} is inside {repo} and git check-ignore exited {rc}; refused")


def check_out_path(out: Path | str, reads: Iterable[Path], ws: Workspace, force: bool) -> Path:
    """Resolve ``out`` and refuse (``BundleError``) any destination ruling 13 forbids; returns the
    resolved path. Nothing is created."""
    out = Path(out).expanduser().resolve()
    for p, what in _protected(reads, ws):
        rel = _overlaps(out, p)
        if rel is not None:
            raise BundleError(f"output {out} {rel} {what} ({p}); choose another --out")
    _check_git(out)
    if out.exists() or out.is_symlink():
        if not force:
            raise BundleError(f"output {out} exists; pass --force to replace a bundle")
        if not out.is_dir() or out.is_symlink():
            raise BundleError(f"output {out} is not a folder; refused even with --force")
        entries = list(out.iterdir())
        if entries:
            bj = out / "bundle.json"
            schema = None
            if bj.is_file():
                try:
                    schema = load_json(bj).get("schema")
                except (ValueError, OSError, AttributeError):
                    schema = None
            if schema != BUNDLE_SCHEMA:
                raise BundleError(f"output {out} is not a {BUNDLE_SCHEMA} bundle; --force replaces bundles only")
    return out
