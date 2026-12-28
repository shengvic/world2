"""Where stage artifacts live and how later stages find them (locally or under /kaggle/input)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from world2.common.io import NONFINITE_NULLS, load_json, save_json, sha256_bytes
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


def manifest_scalars(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """What a manifest copies of a run's metrics: the top-level numbers, strings and booleans."""
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float, str, bool))}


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
    metrics_sha256: str | None = None,
) -> dict[str, Any]:
    """``manifest.json``; ``extra`` adds top-level blocks a stage names (``StageContext.manifest_extra``, e.g. the
    ``profile`` of ``blocked_motion`` in mode eval) and may not replace a standard key.

    ``diagnostics`` holds lists and nested values ``metrics`` cannot; the key is written only when non-empty, and
    it is reserved either way: ``extra`` may not name it. ``metrics_sha256`` is the sha256 of the ``metrics.json``
    this run wrote beside the manifest (``run`` gives it for a done or partial run; :func:`read_run_record` checks
    it); written only when given, reserved either way."""
    m = build_manifest(
        stage, scene, status, config, inputs, metrics, started, extra, diagnostics, metrics_sha256=metrics_sha256
    )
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
    *,
    metrics_sha256: str | None = None,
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
    if metrics_sha256 is not None:
        m["metrics_sha256"] = metrics_sha256
    clash = sorted(set(extra or {}) & (set(m) | {"diagnostics", "metrics_sha256"}))
    if clash:
        raise ValueError(f"manifest extra keys {clash} would replace standard keys")
    m.update(extra or {})
    return m


def read_manifest(stage_dir: Path) -> dict[str, Any] | None:
    """``manifest.json`` of ``stage_dir``; None when there is none, :class:`RecordError` when it is not a JSON
    object (cut short, empty or a list)."""
    p = stage_dir / "manifest.json"
    if not p.exists():
        return None
    try:
        m = load_json(p)
    except ValueError as e:
        raise RecordError(f"{p} is not JSON: {e}") from None
    if not isinstance(m, dict):
        raise RecordError(f"{p} is not a JSON object")
    return m


# ---- one run's record, and the runs before it ---------------------------------------------------------------------
#
# A stage folder's record is its manifest.json and metrics.json, and the summaries its shard children wrote
# (``shard<i>_metrics.json``, read by the parent into its metrics). ``run`` moves the record already there into
# ``_history/<n>`` before it writes its own, so a rerun that fails or is killed leaves the run before it whole, under
# its own manifest, where no reader takes it for the folder's run, and a rerun's parent reads no summary of the run
# before. Data files a stage writes stay where they are.

HISTORY = "_history"
RECORD = ("manifest.json", "metrics.json")  # moved manifest first: a move cut short leaves no manifest without metrics
SHARD_SUMMARY = re.compile(r"shard\d+_metrics\.json")
FINISHED = ("done", "partial")
SHA256 = re.compile(r"[0-9a-f]{64}")


def _record_files(stage_dir: Path) -> list[str]:
    """The record files in ``stage_dir``, in the order they move: ``RECORD``, then the shard summaries."""
    names = sorted(p.name for p in stage_dir.iterdir()) if stage_dir.is_dir() else []
    shards = [name for name in names if SHARD_SUMMARY.fullmatch(name)]
    return [name for name in (*RECORD, *shards) if (stage_dir / name).is_file()]


def finished_status(metrics: Mapping[str, Any]) -> str:
    """The status ``run`` writes for a run that returned ``metrics``: ``partial`` exactly when ``complete`` reads
    false, ``done`` otherwise (``complete`` true or absent)."""
    return "done" if metrics.get("complete", True) else "partial"


def _history_entries(stage_dir: Path) -> list[Path]:
    """``_history/<n>``, oldest first."""
    h = stage_dir / HISTORY
    return sorted((p for p in h.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)) if h.is_dir() else []


def _file_incoming(stage_dir: Path, incoming: Path) -> Path:
    entries = _history_entries(stage_dir)
    target = stage_dir / HISTORY / f"{1 + (int(entries[-1].name) if entries else 0):04d}"
    if target.exists():
        raise FileExistsError(f"{target} exists; the record history is not filed by number")
    incoming.rename(target)
    return target


def preserve_record(stage_dir: Path) -> Path | None:
    """Move the record in ``stage_dir`` (the run before this one) to ``_history/<n>``, numbered after the newest
    entry; the entry, or None when the folder holds no record.

    Moves only, with ``os.replace`` and ``rename`` inside one folder: nothing is copied, overwritten or deleted. The
    shard summaries move with the record, after it. A move cut short leaves ``_history/.incoming``; the next call
    finishes it first: into one entry with what is left of it in the folder, or as its own entry when the folder
    holds a file of that name again (a newer record)."""
    history = stage_dir / HISTORY
    incoming = history / ".incoming"
    if incoming.is_dir():
        held = {p.name for p in incoming.iterdir()}
        if not held:
            incoming.rmdir()
        elif held & set(_record_files(stage_dir)):
            _file_incoming(stage_dir, incoming)  # the folder holds a newer record: the cut-short move stays apart
    present = _record_files(stage_dir)
    if not present and not incoming.is_dir():
        return None
    incoming.mkdir(parents=True, exist_ok=True)
    for name in present:
        os.replace(stage_dir / name, incoming / name)
    return _file_incoming(stage_dir, incoming)


def latest_metrics(stage_dir: Path) -> Path | None:
    """The newest ``metrics.json`` recorded in ``stage_dir``: the folder's own, then ``_history`` newest first,
    whatever its manifest says (a run killed before its final manifest, or a failed run from before the record
    history, leaves the index it wrote or kept beside a manifest that is not finished). A stage that carries an index
    from run to run reads its last one here and checks each entry against disk before it carries it on."""
    for d in [stage_dir, *reversed(_history_entries(stage_dir))]:
        if (d / "metrics.json").is_file():
            return d / "metrics.json"
    return None


class RecordError(ValueError):
    """A stage folder holds no finished run whose metrics.json is the file that run wrote."""


@dataclass(frozen=True)
class RunRecord:
    """One finished run, read from its folder. ``sha256_bound``: the manifest records metrics.json's sha256 and it
    matches. ``n_scalars``: how many scalars (``manifest_scalars``) the manifest copied from metrics.json, every one
    equal to the file's. A record has at least one of the two; one written by ``run`` now has both."""

    manifest: dict[str, Any]
    metrics: dict[str, Any]
    metrics_sha256: str
    sha256_bound: bool
    n_scalars: int

    @property
    def status(self) -> str:
        return str(self.manifest["status"])


def _same(a: Any, b: Any) -> bool:
    nan = isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)
    return type(a) is type(b) and (a == b or nan)


def _strict_null(manifest: Mapping[str, Any], key: str, value: Any) -> bool:
    """Whether the manifest's null for ``key`` stands for a non-finite ``value``: a strict receipt (a spherical
    capture's, ``finite_report``) writes such a metric as null and lists its path."""
    paths = manifest.get(NONFINITE_NULLS)
    listed = isinstance(paths, list) and f"metrics.{key}" in paths
    return listed and isinstance(value, float) and not math.isfinite(value)


def read_run_record(stage_dir: Path) -> RunRecord:
    """The finished run in ``stage_dir``, or :class:`RecordError` naming why there is none: a manifest that is not a
    JSON object, whose ``metrics`` is present and not an object, or that is not done or partial (failed, still
    running, killed, or no status), no metrics.json, a ``metrics_sha256`` that is not a sha256 or not the file's, a
    metrics.json that disagrees with a value the manifest copied from it, a manifest that records neither the sha256
    nor any scalar (``manifest_scalars``) of it, or a status that contradicts the file's ``complete``
    (:func:`finished_status`)."""
    manifest = read_manifest(stage_dir)
    if manifest is None:
        raise RecordError(f"{stage_dir}: no manifest.json")
    copied = manifest.get("metrics", {})
    if not isinstance(copied, dict):
        raise RecordError(f"{stage_dir}: the manifest's metrics {copied!r} is not a JSON object")
    status = manifest.get("status")
    if status not in FINISHED:
        error = copied.get("error") if status == "failed" else None
        raise RecordError(
            f"{stage_dir}: the manifest reads status {status!r}{f' ({error})' if error else ''}, not done or "
            f"partial, so the folder holds no finished run (a run before it, if any, is under {HISTORY}/)"
        )
    path = stage_dir / "metrics.json"
    if not path.is_file():
        raise RecordError(f"{stage_dir}: the manifest reads status {status!r}, but there is no metrics.json")
    recorded = manifest.get("metrics_sha256")
    if "metrics_sha256" in manifest and not (isinstance(recorded, str) and SHA256.fullmatch(recorded)):
        raise RecordError(
            f"{stage_dir}: the manifest's metrics_sha256 {recorded!r} is not a sha256 (64 lowercase hex digits), so "
            "it ties metrics.json to nothing"
        )
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if recorded is not None and recorded != digest:
        raise RecordError(
            f"{stage_dir}: metrics.json hashes to {digest}, but the manifest records {recorded}: it is not the file "
            "this run wrote"
        )
    try:
        metrics = json.loads(data)
    except ValueError as e:
        raise RecordError(f"{path} is not JSON: {e}") from None
    if not isinstance(metrics, dict):
        raise RecordError(f"{path} is not a JSON object")
    differ = sorted(
        k
        for k, v in copied.items()
        if k not in metrics or not (_same(v, metrics[k]) or (v is None and _strict_null(manifest, k, metrics[k])))
    )
    if differ:
        raise RecordError(
            f"{stage_dir}: metrics.json disagrees with the manifest's copy of {differ}: it is not the file this run "
            "wrote"
        )
    n_scalars = len(manifest_scalars(copied))
    if recorded is None and not n_scalars:
        raise RecordError(
            f"{stage_dir}: the manifest records neither the sha256 of metrics.json nor any scalar copied from it, so "
            "nothing ties metrics.json to the config this run's manifest holds"
        )
    if status != finished_status(metrics):
        shown = repr(metrics["complete"]) if "complete" in metrics else "absent"
        raise RecordError(
            f"{stage_dir}: the manifest reads status {status!r}, but metrics.json reads complete {shown}; the two "
            "contradict (a run writes partial exactly when complete is false), so they are not one run's record"
        )
    return RunRecord(manifest, metrics, digest, recorded is not None, n_scalars)
