"""The edited-world export: ``world2 viewer export --edit NAME`` (S5-A2, I1; ruling 30).

Reads one ``world2 edit`` output, ``artifacts/edit/<scene>/<NAME>/`` (S3 §5.4), and writes an ordinary
``world2.viewer-bundle/1`` of its **after** world: ``program_after.json`` is the program, ``splats_after.pt`` the
splat. The only track is the edit's own drive clip ``drive/after/``, matched to ``program_after`` by the hash its
``meta.json`` records; proxy rollouts were recorded under the before world and are never attached. Labels from
the name_objects overlay apply when it matches ``program_before``. Editing is disabled in such a bundle.

Every refusal is a ``BundleError`` (exit 2 at the CLI) raised before anything is written.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from world2.common.io import load_json
from world2.common.paths import Workspace
from world2.kaggle.artifacts import find_input
from world2.proxy.edit import EditFile
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.viewer.bundle import (
    EditSource,
    Track,
    World,
    check_sh_degree,
    resolve_dist,
    write_bundle,
)
from world2.viewer.guard import BundleError, check_out_path
from world2.viewer.tracks import ROLLOUT_FILES, attach_tracks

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


def _edit_tracks(name: str, d: Path, metrics: dict[str, Any], after: SceneProgram) -> list[Track]:
    """The drive clip of the after world, or none for an edit with no edit site (ruling 30's table)."""
    drive = d / "drive" / "after"
    if not drive.exists() and metrics.get("clips_skipped_reason") == "no_edit_site":
        return []
    if not drive.is_dir():
        raise BundleError(f"edit {name!r}: the edit is marked complete but has no drive clip ({drive} is absent)")
    missing = [f for f in ROLLOUT_FILES if not (drive / f).is_file()]
    if missing:
        raise BundleError(f"edit {name!r}: the drive clip drive/after ({drive}) lacks {', '.join(missing)}")
    (folder, recorded, form), *_ = attach_tracks([drive], after, what="edited program (program_after.json)")
    return [Track(folder, recorded, form, f"edit-{name}-drive-after", "edit-drive-after", None)]


def export_edited(
    scene: str,
    ws: Workspace,
    out: Path | str,
    name: str,
    max_gaussians: int | None = None,
    sh_degree: int = 0,
    data_only: bool = False,
    force: bool = False,
    viewer_dist: Path | None = None,
) -> Path:
    """Write the bundle of the after world of edit ``name`` to ``out`` and return the resolved folder."""
    stage, d = locate_edit(scene, ws, name)
    named_dir = find_input("name_objects", scene, ws, require_done=True)
    dist = resolve_dist(data_only, viewer_dist)
    reads = [p for p in (stage, named_dir, dist) if p is not None]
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
    edits_sha = EditFile.load(d / "edits.json").sha()
    if edits_sha != rec["edits_sha"]:
        raise BundleError(
            f"edit {name!r}: edits.json hashes to {edits_sha}, but metrics.json records edits_sha {rec['edits_sha']}"
        )
    before = SceneProgram.load(d / "program_before.json")
    after = SceneProgram.load(d / "program_after.json")
    if after.name != scene:
        raise BundleError(f"edit {name!r}: program_after.json is named {after.name!r}, not {scene!r}")
    splat = GaussianSet.load_pt(d / "splats_after.pt")
    check_sh_degree(splat, sh_degree)
    tracks = _edit_tracks(name, d, metrics, after)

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
        edit=EditSource(
            name=name,
            edits_sha=edits_sha,
            base_program_sha=rec["base_program_sha"],
            program_before_sha=before.sha(),
            program_after_sha=after.sha(),
            program_after_sha_recorded=rec["program_after_sha"],
        ),
    )
    return write_bundle(world, out_dir, named_dir, dist, max_gaussians, sh_degree)
