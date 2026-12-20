"""Offline metadata for one private, synthetic S6 capture rehearsal."""

from __future__ import annotations

import re
from typing import Any


def rehearsal_metadata(kernel: str, dataset: str) -> dict[str, Any]:
    """Mount only the owner's pinned S6 fixture code. Verify privacy and inventory separately before push."""
    owner, _, slug = kernel.partition("/")
    if not re.fullmatch(r"[a-z0-9_-]+", owner) or not re.fullmatch(r"world2-s6-[a-z0-9-]+", slug):
        raise ValueError("Expected an owner and a dedicated S6 kernel slug.")
    if not re.fullmatch(rf"{re.escape(owner)}/world2-s6-[a-z0-9-]+/[1-9][0-9]*", dataset):
        raise ValueError("Pin one private S6 source version under the same owner.")
    return {
        "id": kernel,
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_internet": "true",
        "machine_shape": "",
        "dataset_sources": [dataset],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
