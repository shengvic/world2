"""Where stage artifacts live and how later stages find them (locally or under /kaggle/input)."""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json
from world2.common.paths import KAGGLE_INPUT, Workspace


def git_commit(default: str = "unknown") -> str:
    env = os.environ.get("WORLD2_COMMIT")
    if env:
        return env
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return default


def input_roots(ws: Workspace) -> list[Path]:
    roots = [ws.artifacts]
    if KAGGLE_INPUT.exists():
        for d in sorted(KAGGLE_INPUT.iterdir()):
            roots.append(d / "artifacts")
            roots.append(d)
    extra = os.environ.get("WORLD2_INPUT_ROOTS")
    if extra:
        roots.extend(Path(p) for p in extra.split(os.pathsep))
    return roots


def find_input(stage: str, scene: str, ws: Workspace | None = None, require_done: bool = False) -> Path | None:
    """First directory ``<root>/<stage>/<scene>`` holding a manifest.json (done preferred)."""
    ws = ws or Workspace.default()
    candidates: list[tuple[int, Path]] = []
    for root in input_roots(ws):
        d = root / stage / scene
        m = d / "manifest.json"
        if m.exists():
            status = load_json(m).get("status", "")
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
) -> dict[str, Any]:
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
    save_json(stage_dir / "manifest.json", m)
    return m


def read_manifest(stage_dir: Path) -> dict[str, Any] | None:
    p = stage_dir / "manifest.json"
    return load_json(p) if p.exists() else None
