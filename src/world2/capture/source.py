"""Where a ``photos`` or ``video`` capture source lives (one clip or folder, or several clips of one place):
shared by the capture stage and ``capture-check``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

SOURCE_KEYS = ("capture", "path", "paths")


def resolve_capture_sources(src: dict[str, Any]) -> tuple[list[Path], Path | None]:
    """The source files or folder, and the registry root (None for a ``path`` or ``paths`` source).

    Exactly one of ``capture``, ``path`` and ``paths`` names the source. ``paths`` lists several clips of one
    place (kind ``video`` only), kept in the order given; ``capture`` and ``path`` resolve as
    ``resolve_capture_source`` does, as a list of one.
    """
    given = [k for k in SOURCE_KEYS if src.get(k) is not None]
    if len(given) != 1:
        found = ", ".join(f"`{k}`" for k in given) or "none"
        raise ValueError(
            f"capture source: give `capture` (a registered id), `path` or `paths`, exactly one of them; found {found}"
        )
    if given[0] != "paths":
        source, root = resolve_capture_source(src)
        return [source], root
    paths = src["paths"]
    if src.get("kind") != "video":
        raise ValueError(f"capture source: `paths` lists video clips; kind {src.get('kind')!r} takes `path`")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
        raise ValueError(f"capture source: `paths` must be a non-empty list of clip paths, got {paths!r}")
    repeated = sorted({p for p in paths if paths.count(p) > 1})
    if repeated:
        raise ValueError(f"capture source: `paths` names {', '.join(repeated)} more than once")
    return [Path(p) for p in paths], None


def resolve_capture_source(src: dict[str, Any]) -> tuple[Path, Path | None]:
    """The source file or folder, and the registry root (None for a ``path`` source).

    A ``capture`` id is resolved on the shared data root named by ``SLI_DATA_ROOT`` (docs/01 §capture)
    and hashed in full before anything is written: a changed capture must not cost a full ingest.
    """
    source_path = src.get("path")
    capture_id = src.get("capture")
    if capture_id is None:
        if source_path is None:
            raise ValueError("capture source: give `capture` (a registered id) or `path`")
        return Path(source_path), None
    from world2.capture import sli_sources

    if source_path is not None:
        raise ValueError("capture source: give either `capture` (a registered id) or `path`, not both")
    env_root = os.environ.get("SLI_DATA_ROOT")
    if not env_root:
        raise RuntimeError(f"capture {capture_id!r} needs SLI_DATA_ROOT set to the shared data root")
    sli_root = Path(env_root)
    if not sli_root.is_dir():
        raise RuntimeError(f"SLI_DATA_ROOT={sli_root} is not a directory (is the drive mounted?)")
    suffix = sli_sources.resolve(sli_root, str(capture_id)).suffix.lower()
    if suffix != ".mp4":
        raise ValueError(
            f"capture {capture_id!r} is a {suffix} file; registered videos must be .mp4 files "
            "(for raw .insv export a stitched equirectangular .mp4 first)"
        )
    return sli_sources.check(sli_root, str(capture_id), full=True), sli_root


def verify_export_file(path: Path, expected_sha256: str) -> Path:
    """Check the single selected file against the separately recorded export digest before decoding."""
    import re

    from world2.capture.projection import SHA256
    from world2.capture.settings import CaptureRejected
    from world2.common.io import sha256_file

    if not isinstance(expected_sha256, str) or not re.fullmatch(SHA256, expected_sha256):
        raise CaptureRejected("Invalid reviewed export SHA-256.")
    try:
        if path.suffix.lower() != ".mp4" or path.is_symlink() or not path.is_file():
            raise CaptureRejected("Select one regular stitched MP4 file.")
        if sha256_file(path) != expected_sha256:
            raise CaptureRejected("Reviewed export SHA-256 mismatch. Check the approved version before decoding.")
        return path
    except OSError:
        raise CaptureRejected("Cannot read the selected MP4.") from None


def resolve_reviewed_export(mount: Path, expected_sha256: str) -> Path:
    """Match a private, single-file mount to a digest from the separate local export record."""
    from world2.capture.settings import CaptureRejected

    try:
        files = list(mount.iterdir()) if not mount.is_symlink() and mount.is_dir() else []
    except OSError:
        raise CaptureRejected("Cannot read the reviewed export mount.") from None
    if len(files) != 1:
        raise CaptureRejected("Mount exactly one regular stitched MP4 in a dedicated directory.")
    return verify_export_file(files[0], expected_sha256)
