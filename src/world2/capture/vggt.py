"""Feed-forward reconstruction fallback (VGGT / Depth Anything 3) — interface only in v1 (ADR-006)."""

from __future__ import annotations

from pathlib import Path

from world2.capture.sparse_model import SparseModel


def run_vggt(images_dir: Path, out_dir: Path) -> SparseModel:
    raise NotImplementedError("VGGT fallback is a roadmap item; use run_colmap or a cameras.json pose source")
