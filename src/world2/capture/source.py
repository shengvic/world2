"""Where a ``photos`` or ``video`` capture source lives: shared by the capture stage and ``capture-check``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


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
            f"capture {capture_id!r} is a {suffix} file; world2 ingests flat .mp4 captures only "
            "(.insv is raw dual-fisheye 360 footage and needs exporting first)"
        )
    return sli_sources.check(sli_root, str(capture_id), full=True), sli_root
