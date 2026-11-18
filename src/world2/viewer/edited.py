"""The edited-world export: ``world2 viewer export --edit NAME`` (S5-A2, I1; ruling 30).

Reads one ``world2 edit`` output, ``artifacts/edit/<scene>/<NAME>/`` (S3 §5.4), and writes an ordinary
``world2.viewer-bundle/1`` of its **after** world: ``program_after.json`` is the program, ``splats_after.pt`` the
splat. The only track is the edit's own drive clip ``drive/after/``, matched to ``program_after`` by the hash its
``meta.json`` records, with its ``rgb.mp4`` as media; proxy rollouts were recorded under the before world and are
never attached to it. Labels from the name_objects overlay apply when it matches ``program_before``. Editing is
disabled in such a bundle.

With ``--with-before`` the same bundle also holds the before world under ``before/`` (``Bundle.worlds``): the
proxy program (its hash must equal that of ``program_before.json``) and the proxy splat, with the drive clip
``drive/before/`` first and then the first ``--rollouts N`` proxy rollouts, each matched to the proxy program.

Every refusal is a ``BundleError`` (exit 2 at the CLI) raised before anything is written.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from world2.common.io import load_json, sha256_file
from world2.common.paths import Workspace
from world2.kaggle.artifacts import find_input
from world2.proxy.edit import EditError, EditFile
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.viewer.bundle import (
    EditSource,
    Track,
    World,
    check_sh_degree,
    media_of,
    resolve_dist,
    write_bundle,
)
from world2.viewer.guard import BundleError, check_out_path
from world2.viewer.tracks import ROLLOUT_FILES, attach_tracks, rollout_dirs

__all__ = ["EDIT_DISABLED_REASON", "EDIT_NAME_PATTERN", "NO_SITE_NOTE", "export_edited", "locate_edit"]

EDIT_DISABLED_REASON = (
    "this bundle shows an edited world; `world2 edit` applies edit files to the proxy world, so export the proxy "
    "world to write a new edit"
)
NO_SITE_NOTE = "this edit has no edit site, so S3 recorded no drive clip"


def _edit_name_pattern() -> str:
    """S3's own edit-name rule: the ``pattern`` constraint on ``EditFile.name`` (ruling 5)."""
    for m in EditFile.model_fields["name"].metadata:
        pattern = getattr(m, "pattern", None)
        if isinstance(pattern, str):
            return pattern
    raise RuntimeError("EditFile.name carries no pattern constraint")  # S3 changed its model; fail loudly


EDIT_NAME_PATTERN = _edit_name_pattern()


def _json_or_refuse(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise BundleError(f"{what}: {path} is missing")
    doc = load_json(path)
    if not isinstance(doc, dict):
        raise BundleError(f"{what}: {path} is not a JSON object")
    return doc


def locate_edit(scene: str, ws: Workspace, name: str) -> tuple[Path, Path]:
    """``(stage folder, edit folder)`` of a complete, clean edit ``name``; anything else is a ``BundleError``."""
    if not re.fullmatch(EDIT_NAME_PATTERN, name):
        raise BundleError(f"edit name {name!r} does not match the edit-name rule {EDIT_NAME_PATTERN}")
    stage = find_input("edit", scene, ws)  # no require_done: the stage manifest is `partial` when any edit is
    if stage is None:
        raise BundleError(f"no edit artifact for scene {scene!r} under {ws.root} or the input roots")
    index = _json_or_refuse(stage / "metrics.json", "the edit stage index")
    edits = index.get("edits")
    if not isinstance(edits, dict) or name not in edits:
        known = sorted(edits) if isinstance(edits, dict) else []
        raise BundleError(f"edit {name!r} is not in the edit stage index {stage / 'metrics.json'} (it has {known})")
    entry = edits[name]
    for key in ("complete", "source_unchanged"):
        if not isinstance(entry, dict) or entry.get(key) is not True:
            got = entry.get(key) if isinstance(entry, dict) else None
            raise BundleError(f"edit {name!r}: the stage index has edits[{name}].{key} = {got!r}, not true; refused")
    d = stage / name
    if not d.is_dir():
        raise BundleError(f"edit {name!r} is in the stage index but its folder {d} is missing")
    return stage, d


_PROGRAM_WHAT = {"after": "edited program (program_after.json)", "before": "before program (program_before.json)"}


def _edit_tracks(
    name: str, d: Path, metrics: dict[str, Any], program: SceneProgram, side: Literal["before", "after"], media: bool
) -> list[Track]:
    """The drive clip ``drive/<side>`` matched to that side's program, or none for an edit with no edit site
    (ruling 30's table). Its ``rgb.mp4`` is the media when ``media`` is on and the file exists."""
    drive = d / "drive" / side
    if not drive.exists() and metrics.get("clips_skipped_reason") == "no_edit_site":
        return []
    if not drive.is_dir():
        raise BundleError(f"edit {name!r}: the edit is marked complete but has no drive clip ({drive} is absent)")
    missing = [f for f in ROLLOUT_FILES if not (drive / f).is_file()]
    if missing:
        raise BundleError(f"edit {name!r}: the drive clip drive/{side} ({drive}) lacks {', '.join(missing)}")
    (folder, recorded, form), *_ = attach_tracks([drive], program, what=_PROGRAM_WHAT[side])
    origin: Literal["edit-drive-before", "edit-drive-after"] = (
        "edit-drive-before" if side == "before" else "edit-drive-after"
    )
    return [Track(folder, recorded, form, f"edit-{name}-drive-{side}", origin, media_of(folder, media))]


def export_edited(
    scene: str,
    ws: Workspace,
    out: Path | str,
    name: str,
    *,
    max_gaussians: int | None = None,
    sh_degree: int = 0,
    data_only: bool = False,
    force: bool = False,
    viewer_dist: Path | None = None,
    media: bool = True,
    with_before: bool = False,
    rollouts: int = 3,
) -> Path:
    """Write the bundle of the after world of edit ``name`` to ``out`` and return the resolved folder. With
    ``with_before``, the before world (proxy program and splat, ``drive/before`` and the first ``rollouts`` proxy
    rollouts) goes in the same bundle under ``before/``."""
    stage, d = locate_edit(scene, ws, name)
    named_dir = find_input("name_objects", scene, ws, require_done=True)
    dist = resolve_dist(data_only, viewer_dist)
    proxy_dir = rollouts_dir = None
    if with_before:
        proxy_dir = find_input("proxy", scene, ws, require_done=True)
        if proxy_dir is None:
            raise BundleError(f"--with-before: no finished proxy artifact for scene {scene!r} under {ws.root}")
        rollouts_dir = find_input("rollouts", scene, ws, require_done=True)
    reads = [p for p in (stage, named_dir, dist, proxy_dir, rollouts_dir) if p is not None]
    out_dir = check_out_path(out, reads, ws, force)

    metrics = _json_or_refuse(d / "metrics.json", f"edit {name!r}")
    rec = metrics.get("edit")
    if not isinstance(rec, dict):
        raise BundleError(f"edit {name!r}: {d / 'metrics.json'} has no edit block")
    for key in ("name", "edits_sha", "base_program_sha", "program_after_sha"):
        if not isinstance(rec.get(key), str):
            raise BundleError(f"edit {name!r}: {d / 'metrics.json'} lacks edit.{key}")
    if rec["name"] != name:
        raise BundleError(f"edit {name!r}: its metrics.json records edit.name {rec['name']!r}")
    proxy_rec = metrics.get("inputs", {}).get("proxy", {}) if isinstance(metrics.get("inputs"), dict) else {}
    proxy_sha = proxy_rec.get("manifest_sha256") if isinstance(proxy_rec, dict) else None
    if not isinstance(proxy_sha, str):
        raise BundleError(f"edit {name!r}: {d / 'metrics.json'} lacks inputs.proxy.manifest_sha256")

    for f in ("edits.json", "program_before.json", "program_after.json", "splats_after.pt"):
        if not (d / f).is_file():
            raise BundleError(f"edit {name!r}: {d / f} is missing")
    try:
        edits_sha = EditFile.load(d / "edits.json").sha()
    except EditError as e:  # damaged JSON or not the world2.edits/1 schema; the message names the path
        raise BundleError(f"edit {name!r}: edits.json is not a valid edit file: {e}") from e
    if edits_sha != rec["edits_sha"]:
        raise BundleError(
            f"edit {name!r}: edits.json hashes to {edits_sha}, but metrics.json records edits_sha {rec['edits_sha']}"
        )
    before = SceneProgram.load(d / "program_before.json")
    after = SceneProgram.load(d / "program_after.json")
    if after.sha() != rec["program_after_sha"]:
        raise BundleError(
            f"edit {name!r}: program_after.json hashes to {after.sha()}, but metrics.json records "
            f"program_after_sha {rec['program_after_sha']}"
        )
    if after.name != scene:
        raise BundleError(f"edit {name!r}: program_after.json is named {after.name!r}, not {scene!r}")
    splat = GaussianSet.load_pt(d / "splats_after.pt")
    check_sh_degree(splat, sh_degree)
    tracks = _edit_tracks(name, d, metrics, after, "after", media)
    source = EditSource(
        name=name,
        edits_sha=edits_sha,
        base_program_sha=rec["base_program_sha"],
        program_before_sha=before.sha(),
        program_after_sha=after.sha(),
        program_after_sha_recorded=rec["program_after_sha"],
    )
    before_world = None
    if proxy_dir is not None:
        before_world = _before_world(
            scene,
            name,
            d,
            metrics,
            before,
            dirs=(proxy_dir, rollouts_dir),
            rollouts=rollouts,
            media=media,
            sh_degree=sh_degree,
            proxy_sha=proxy_sha,
            source=source,
        )

    world = World(
        scene=scene,
        program_file=d / "program_after.json",
        program=after,
        label_base=before,
        splat=splat,
        tracks=tracks,
        empty_note=NO_SITE_NOTE,
        edit_disabled_reason=EDIT_DISABLED_REASON,
        proxy_manifest_sha=proxy_sha,
        rollouts_manifest_sha=None,
        edit=source,
    )
    return write_bundle(world, out_dir, named_dir, dist, max_gaussians, sh_degree, before=before_world)


def _before_world(
    scene: str,
    name: str,
    d: Path,
    metrics: dict[str, Any],
    before: SceneProgram,
    *,
    dirs: tuple[Path, Path | None],
    rollouts: int,
    media: bool,
    sh_degree: int,
    proxy_sha: str,
    source: EditSource,
) -> World:
    """The before world of ``--with-before``: the proxy program and splat, ``drive/before`` first, then the first
    ``rollouts`` proxy rollouts. The proxy program must be the edit's ``program_before.json`` (same hash)."""
    proxy_dir, rollouts_dir = dirs
    program = SceneProgram.load(proxy_dir / "scene_program.json")
    if program.sha() != before.sha():
        raise BundleError(
            f"edit {name!r}: the proxy program {proxy_dir / 'scene_program.json'} hashes to {program.sha()}, but "
            f"the edit's program_before.json hashes to {before.sha()}; the edit was made on another proxy world"
        )
    splat = GaussianSet.load_pt(proxy_dir / "splats.pt")
    check_sh_degree(splat, sh_degree)
    tracks = _edit_tracks(name, d, metrics, program, "before", media)
    proxy_tracks: list[Track] = []
    if rollouts_dir is not None:
        proxy_tracks = [
            Track(f, recorded, form, f.name, "rollouts", media_of(f, media))
            for f, recorded, form in attach_tracks(rollout_dirs(rollouts_dir)[:rollouts], program)
        ]
    stage_note = f"--rollouts {rollouts}" if rollouts_dir is not None else "no rollouts stage"
    return World(
        scene=scene,
        program_file=proxy_dir / "scene_program.json",
        program=program,
        label_base=program,
        splat=splat,
        tracks=tracks + proxy_tracks,
        empty_note=f"{NO_SITE_NOTE}, and no proxy rollouts are exported ({stage_note})",
        edit_disabled_reason=EDIT_DISABLED_REASON,
        proxy_manifest_sha=proxy_sha,
        rollouts_manifest_sha=sha256_file(rollouts_dir / "manifest.json") if proxy_tracks and rollouts_dir else None,
        edit=source,
    )
