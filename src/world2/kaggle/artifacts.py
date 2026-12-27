"""Where stage artifacts live and how later stages find them (locally or under /kaggle/input)."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json
from world2.common.paths import KAGGLE_INPUT, Workspace, kaggle_mounts


def git_commit(default: str = "unknown") -> str:
    env = os.environ.get("WORLD2_COMMIT")
    if env:
        return env
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return default


def input_roots(ws: Workspace, kaggle_input: Path = KAGGLE_INPUT) -> list[Path]:
    """Where ``<stage>/<scene>/manifest.json`` may live: the workspace, then every Kaggle mount
    (``/kaggle/input/datasets/<user>/<slug>``, ``/kaggle/input/<slug>``, …) with or without the
    ``artifacts/`` prefix."""
    roots = [ws.artifacts]
    for d in kaggle_mounts(kaggle_input):
        roots.append(d / "artifacts")
        roots.append(d)
    extra = os.environ.get("WORLD2_INPUT_ROOTS")
    if extra:
        roots.extend(Path(p) for p in extra.split(os.pathsep))
    return roots


def is_export_only(manifest: Mapping[str, Any]) -> bool:
    """Identify a private experiment even if only the config or scalar metrics were retained.

    Each part is judged on its own: one of the wrong type neither raises nor hides the marker in the other.
    """
    config, metrics = manifest.get("config"), manifest.get("metrics")
    experiment = config.get("experiment") if isinstance(config, Mapping) else None
    return any(isinstance(part, Mapping) and part.get("mode") == "export_only" for part in (experiment, metrics))


def find_input(
    stage: str,
    scene: str,
    ws: Workspace | None = None,
    require_done: bool = False,
    kaggle_input: Path = KAGGLE_INPUT,
) -> Path | None:
    """First directory ``<root>/<stage>/<scene>`` holding a manifest.json (done preferred)."""
    ws = ws or Workspace.default()
    candidates: list[tuple[int, Path]] = []
    for root in input_roots(ws, kaggle_input):
        d = root / stage / scene
        m = d / "manifest.json"
        if m.exists():
            record = load_json(m)
            if stage == "capture" and is_export_only(record):
                # A finished local geometry experiment cannot supply a downstream pipeline stage.
                if root == ws.artifacts:
                    return None
                continue
            status = record.get("status", "")
            if require_done and stage == "capture" and root == ws.artifacts and status != "done":
                # A local replacement is authoritative, even when an older completed capture is mounted.
                return None
            candidates.append((0 if status == "done" else 1, d))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0])
    best = candidates[0]
    if require_done and best[0] != 0:
        return None
    return best[1]


def write_manifest(
    stage_dir: Path,
    stage: str,
    scene: str,
    status: str,
    config: dict[str, Any],
    inputs: list[dict[str, Any]],
    metrics: dict[str, Any] | None = None,
    started: str | None = None,
    extra: Mapping[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """``manifest.json``; ``extra`` adds top-level blocks a stage names (``StageContext.manifest_extra``, e.g. the
    ``profile`` of ``blocked_motion`` in mode eval) and may not replace a standard key.

    ``diagnostics`` holds lists and nested values ``metrics`` cannot; the key is written only when non-empty, and
    it is reserved either way: ``extra`` may not name it."""
    m = build_manifest(stage, scene, status, config, inputs, metrics, started, extra, diagnostics)
    save_json(stage_dir / "manifest.json", m)
    return m


def build_manifest(
    stage: str,
    scene: str,
    status: str,
    config: dict[str, Any],
    inputs: list[dict[str, Any]],
    metrics: dict[str, Any] | None = None,
    started: str | None = None,
    extra: Mapping[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prepare the exact record before publishing completion to downstream readers."""
    now = datetime.now(UTC).isoformat()
    m = {
        "stage": stage,
        "scene": scene,
        "status": status,
        "commit": git_commit(),
        "config": config,
        "inputs": inputs,
        "metrics": metrics or {},
        "started": started or now,
        "finished": now if status in ("done", "failed") else None,
    }
    if diagnostics:
        m["diagnostics"] = diagnostics
    clash = sorted(set(extra or {}) & (set(m) | {"diagnostics"}))
    if clash:
        raise ValueError(f"manifest extra keys {clash} would replace standard keys")
    m.update(extra or {})
    return m


def read_manifest(stage_dir: Path) -> dict[str, Any] | None:
    p = stage_dir / "manifest.json"
    return load_json(p) if p.exists() else None
