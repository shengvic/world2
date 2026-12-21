"""The viewer bundle exporter: ``world2.viewer-bundle/1`` (S5-A1, A2, A3; rulings 5–13, 29; ADR-032).

Reads the proxy artifact (``scene_program.json``, ``splats.pt``), the rollouts artifact and, when
present, the name_objects program (the label overlay), all through ``find_input``; writes one
self-contained folder::

    program.json            byte copy of the proxy scene_program.json
    labels.json             {id: {name, cls, cls_source, cls_confidence}} (label overlay applied only)
    pieces/background.ply   every Gaussian not owned by a program object, world frame
    pieces/obj_<id>.ply     the object's Gaussians in its local frame (inverse of its pose)
    tracks/<rollout>.json   world2.viewer-track/1
    media/<rollout>.mp4     the rollout's rgb.mp4, when it has one (unless --no-media)
    before/…                only with ``--edit NAME --with-before``: the before world's program.json, labels.json,
                            pieces/, tracks/ and media/ (a piece equal to the after piece of its name is not copied)
    <viewer dist files>     index.html, assets/…, build-info.json (unless --data-only)
    bundle.json             written last; its sha256 is the bundle hash

The bundle is assembled in a sibling ``.<name>.tmp-<pid>`` folder and renamed into place.
"""

from __future__ import annotations

import filecmp
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace, repo_root
from world2.kaggle.artifacts import find_input, git_commit
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.rollout import Rollout
from world2.viewer.guard import BUNDLE_SCHEMA, BundleError, check_out_path
from world2.viewer.programs import NAMING_FIELDS, labels_compatible
from world2.viewer.tracks import attach_tracks, rollout_dirs, rollout_to_track, write_track

__all__ = [
    "BUNDLE_SCHEMA",
    "Bundle",
    "BundleError",
    "EditSource",
    "LabelsBlock",
    "ObjectEntry",
    "PieceEntry",
    "RolloutEntry",
    "SourceBlock",
    "SplatBlock",
    "Track",
    "ViewerBlock",
    "World",
    "WorldBlock",
    "WorldsBlock",
    "cap_indices",
    "export_bundle",
    "geometry_matches",
    "write_bundle",
]

DATA_NAMES = ("program.json", "labels.json", "pieces", "tracks", "media", "before", "bundle.json")
Origin = Literal["rollouts", "edit-drive-before", "edit-drive-after"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SplatBlock(_Strict):
    source_count: int
    count: int
    max_gaussians: int | None
    sh_degree: int
    sh_degree_source: int


class PieceEntry(_Strict):
    id: int  # -1 = background
    file: str
    count: int


class ObjectEntry(_Strict):
    id: int
    name: str
    cls: str
    cls_source: str
    cls_confidence: float | None
    mobility: str
    source_count: int  # Gaussians with this id in the source splat
    count: int  # Gaussians exported (after the cap)
    drawn: bool  # count > 0
    movable: bool
    not_movable_reason: Literal["articulated", "no_gaussians"] | None


class RolloutEntry(_Strict):
    name: str
    file: str
    frames: int
    blocked_steps: int
    program_sha_recorded: str
    program_sha_form: str
    media: str | None
    origin: Origin


class LabelsBlock(_Strict):
    file: str
    labels_program_sha: str


class ViewerBlock(_Strict):
    files: dict[str, str]
    lock_sha256: str
    build_commit: str
    build_dirty: bool


class EditSource(_Strict):
    name: str
    edits_sha: str
    base_program_sha: str
    program_before_sha: str
    program_after_sha: str
    program_after_sha_recorded: str


class SourceBlock(_Strict):
    proxy_manifest_sha: str
    rollouts_manifest_sha: str | None  # None: an edited bundle, which reads no rollouts stage
    name_objects_manifest_sha: str | None
    edit: EditSource | None
    commit: str


class WorldBlock(_Strict):
    """One world of a two-world bundle (``--with-before``); every path is relative to the bundle root."""

    program: str
    program_sha: str
    labels: LabelsBlock | None
    labels_status: str
    splat: SplatBlock
    pieces: list[PieceEntry]
    objects: list[ObjectEntry]
    rollouts: list[RolloutEntry]
    rollouts_note: str | None


class WorldsBlock(_Strict):
    before: WorldBlock
    after: WorldBlock


class Bundle(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["world2.viewer-bundle/1"] = Field(alias="schema")
    scene: str
    program: str
    program_sha: str
    labels: LabelsBlock | None
    labels_status: str  # applied | no_naming_stage | refused: <reason>
    splat: SplatBlock
    pieces: list[PieceEntry]
    objects: list[ObjectEntry]
    rollouts: list[RolloutEntry]
    rollouts_note: str | None
    edit_enabled: bool
    edit_disabled_reason: str | None
    files: dict[str, str]  # data files only: relpath → sha256
    viewer: ViewerBlock | None
    source: SourceBlock
    worlds: WorldsBlock | None = None  # both worlds of an edit (--with-before); the top level is the after world

    @model_validator(mode="after")
    def _after_is_top_level(self) -> Bundle:
        if self.worlds is None:
            return self
        top = self.model_dump(include=set(WorldBlock.model_fields))
        if self.worlds.after.model_dump() != top:
            raise ValueError("worlds.after differs from the bundle's top-level (after world) fields")
        if self.edit_enabled:
            raise ValueError("a bundle with worlds (an edited world and its before world) has editing disabled")
        return self


def cap_indices(logits: np.ndarray | torch.Tensor, n: int) -> np.ndarray:
    """The ``n`` highest opacity logits (stable descending sort: the lower index wins a tie), returned
    in source order (ruling 11)."""
    a = logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor) else np.asarray(logits)
    a = a.astype(np.float64).reshape(-1)
    if n >= a.shape[0]:
        return np.arange(a.shape[0], dtype=np.int64)
    order = np.argsort(-a, kind="stable")
    return np.sort(order[:n]).astype(np.int64)


def _need(stage: str, scene: str, ws: Workspace) -> Path:
    d = find_input(stage, scene, ws, require_done=True)
    if d is None:
        raise BundleError(f"no finished {stage} artifact for scene {scene!r} under {ws.root} or the input roots")
    return d


def _check_dist(dist: Path) -> tuple[list[Path], dict[str, Any]]:
    for name in ("index.html", "build-info.json"):
        if not (dist / name).is_file():
            raise BundleError(f"viewer dist {dist} has no {name}; build the viewer or pass --data-only")
    files = sorted(p for p in dist.rglob("*") if p.is_file())
    clash = sorted({p.relative_to(dist).parts[0] for p in files} & set(DATA_NAMES))
    if clash:
        raise BundleError(f"viewer dist {dist} holds {clash}, which are bundle data paths")
    info = load_json(dist / "build-info.json")
    missing = [k for k in ("commit", "dirty", "lock_sha256") if k not in info]
    if missing:
        raise BundleError(f"viewer dist {dist}: build-info.json lacks {missing}")
    return files, info


def _object_entries(
    program: SceneProgram, names: SceneProgram, src_ids: torch.Tensor, kept_ids: torch.Tensor
) -> list[ObjectEntry]:
    """One entry per program object; naming fields come from ``names`` by ID, or from the object itself when
    ``names`` has no such ID (an object an edit created)."""
    by_id = {o.id: o for o in names.objects}
    entries = []
    for o in program.objects:
        n = by_id.get(o.id, o)
        source_count = int((src_ids == o.id).sum())
        count = int((kept_ids == o.id).sum())
        reason: Literal["articulated", "no_gaussians"] | None = None
        if o.mobility == "articulated":
            reason = "articulated"
        elif source_count == 0:
            reason = "no_gaussians"
        entries.append(
            ObjectEntry(
                id=o.id,
                name=n.name,
                cls=n.cls,
                cls_source=n.cls_source,
                cls_confidence=n.cls_confidence,
                mobility=o.mobility,
                source_count=source_count,
                count=count,
                drawn=count > 0,
                movable=reason is None,
                not_movable_reason=reason,
            )
        )
    return entries


def _piece_exports(
    kept: GaussianSet, program: SceneProgram, prefix: str = ""
) -> Iterator[tuple[PieceEntry, GaussianSet]]:
    obj_ids = [o.id for o in program.objects]
    bg_mask = ~torch.isin(kept.object_ids, torch.as_tensor(obj_ids, dtype=kept.object_ids.dtype))
    bg = kept.subset(bg_mask)
    yield PieceEntry(id=-1, file=f"{prefix}pieces/background.ply", count=len(bg)), bg
    for o in program.objects:
        sub = kept.by_object(o.id)
        if len(sub) == 0:
            continue
        inv = np.linalg.inv(o.pose.matrix().astype(np.float64))
        rel = f"{prefix}pieces/obj_{o.id}.ply"
        yield PieceEntry(id=o.id, file=rel, count=len(sub)), sub.transformed(inv)


def _install(tmp: Path, out: Path) -> None:
    """Move ``tmp`` to ``out``; an existing ``out`` is replaced, and gets its name back if the move fails."""
    old = out.parent / f".{out.name}.old-{os.getpid()}"
    if out.exists():
        out.rename(old)
    try:
        tmp.rename(out)
    except OSError:
        if old.exists() and not out.exists():
            old.rename(out)
        raise
    if old.exists():
        shutil.rmtree(old)


@dataclass(frozen=True)
class Track:
    """One rollout folder matched to the bundle program (``attach_tracks``), with its bundle name."""

    folder: Path
    recorded: str
    form: str
    name: str
    origin: Origin
    media_src: Path | None  # the clip to copy into media/, when one is exported


@dataclass(frozen=True)
class World:
    """What one bundle shows: the plain export (proxy world) and the edited export (after world) both build one
    and hand it to ``write_bundle``, which does every writing step."""

    scene: str
    program_file: Path  # copied byte for byte to program.json
    program: SceneProgram
    label_base: SceneProgram  # the program the name_objects overlay must match (labels_compatible)
    splat: GaussianSet
    tracks: list[Track]
    empty_note: str  # rollouts_note when no track is exported
    edit_disabled_reason: str | None  # None: edit enabled
    proxy_manifest_sha: str
    rollouts_manifest_sha: str | None
    edit: EditSource | None


def media_of(folder: Path, media: bool) -> Path | None:
    """The folder's ``rgb.mp4`` when media is on and the file exists."""
    clip = folder / "rgb.mp4"
    return clip if media and clip.is_file() else None


def check_export_options(rollouts: int, max_gaussians: int | None) -> None:
    if rollouts < 0:
        raise BundleError(f"--rollouts must be >= 0, got {rollouts}")
    if max_gaussians is not None and max_gaussians <= 0:
        raise BundleError(f"--max-gaussians must be positive, got {max_gaussians}")


def resolve_dist(data_only: bool, viewer_dist: Path | None) -> Path | None:
    return None if data_only else Path(viewer_dist) if viewer_dist else repo_root() / "viewer" / "dist"


def check_sh_degree(splat: GaussianSet, sh_degree: int) -> None:
    if sh_degree < 0 or sh_degree > splat.sh_degree:
        raise BundleError(f"--sh-degree {sh_degree} is outside the source splat's sh degree 0..{splat.sh_degree}")


def _export_splat(splat: GaussianSet, max_gaussians: int | None, sh_degree: int) -> GaussianSet:
    kept = splat
    if max_gaussians is not None and max_gaussians < len(splat):
        kept = splat.subset(torch.as_tensor(cap_indices(splat.opacities_logit, max_gaussians)))
    k = (sh_degree + 1) ** 2 - 1
    return GaussianSet(**{**kept.tensors(), "shN": kept.shN[:, :k, :].contiguous()}, meta=dict(kept.meta))


def geometry_matches(bundle: Bundle, program: SceneProgram, names: SceneProgram, splat: GaussianSet) -> bool:
    """Reproduce one unedited export in memory, including object-local geometry and display metadata."""
    info = bundle.splat
    check_export_options(len(bundle.rollouts), info.max_gaussians)
    check_sh_degree(splat, info.sh_degree)
    kept = _export_splat(splat, info.max_gaussians, info.sh_degree)
    if (
        info.source_count != len(splat)
        or info.sh_degree_source != splat.sh_degree
        or info.count != len(kept)
        or not len(kept)
        or bundle.objects != _object_entries(program, names, splat.object_ids, kept.object_ids)
    ):
        return False
    for i, (entry, piece) in enumerate(_piece_exports(kept, program)):
        if i >= len(bundle.pieces) or bundle.pieces[i] != entry or bundle.files.get(entry.file) != piece.ply_sha256():
            return False
    return len(bundle.pieces) == 1 + sum(obj.drawn for obj in bundle.objects)


def _write_world(
    tmp: Path, prefix: str, world: World, named: SceneProgram | None, max_gaussians: int | None, sh_degree: int
) -> WorldBlock:
    """Write one world's data files under ``tmp / prefix`` and return its block (paths relative to ``tmp``)."""
    program, splat = world.program, world.splat
    names, labels_block, labels_status, labels_doc = program, None, "no_naming_stage", None
    if named is not None:
        check = labels_compatible(world.label_base, named)
        if check:
            names, labels_status = named, "applied"
            labels_block = LabelsBlock(file=f"{prefix}labels.json", labels_program_sha=named.sha())
            ids = {o.id for o in program.objects}
            labels_doc = {str(o.id): {k: getattr(o, k) for k in NAMING_FIELDS} for o in named.objects if o.id in ids}
        else:
            labels_status = f"refused: {check.reason}"

    kept = _export_splat(splat, max_gaussians, sh_degree)

    (tmp / prefix).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(world.program_file, tmp / f"{prefix}program.json")
    if labels_doc is not None:
        save_json(tmp / f"{prefix}labels.json", labels_doc)
    pieces = []
    for entry, piece in _piece_exports(kept, program, prefix):
        piece.save_ply(tmp / entry.file)
        pieces.append(entry)
    entries = []
    for tr in world.tracks:
        ro = Rollout.load(tr.folder)
        write_track(tmp / f"{prefix}tracks" / f"{tr.name}.json", rollout_to_track(ro))
        media_rel = None
        if tr.media_src is not None:
            media_rel = f"{prefix}media/{tr.name}.mp4"
            (tmp / f"{prefix}media").mkdir(exist_ok=True)
            shutil.copyfile(tr.media_src, tmp / media_rel)
        entries.append(
            RolloutEntry(
                name=tr.name,
                file=f"{prefix}tracks/{tr.name}.json",
                frames=ro.n_frames,
                blocked_steps=int(ro.blocked_flags().sum()),
                program_sha_recorded=tr.recorded,
                program_sha_form=tr.form,
                media=media_rel,
                origin=tr.origin,
            )
        )
    return WorldBlock(
        program=f"{prefix}program.json",
        program_sha=program.sha(),
        labels=labels_block,
        labels_status=labels_status,
        splat=SplatBlock(
            source_count=len(splat),
            count=len(kept),
            max_gaussians=max_gaussians,
            sh_degree=sh_degree,
            sh_degree_source=splat.sh_degree,
        ),
        pieces=pieces,
        objects=_object_entries(program, names, splat.object_ids, kept.object_ids),
        rollouts=entries,
        rollouts_note=None if entries else world.empty_note,
    )


def _share_pieces(tmp: Path, before: WorldBlock, after: WorldBlock) -> WorldBlock:
    """Point each before piece that equals, byte for byte, the after piece of the same file name at that file."""
    after_files = {Path(p.file).name: p.file for p in after.pieces}
    pieces = []
    for p in before.pieces:
        shared = after_files.get(Path(p.file).name)
        if shared is not None and filecmp.cmp(tmp / p.file, tmp / shared, shallow=False):
            (tmp / p.file).unlink()
            p = p.model_copy(update={"file": shared})
        pieces.append(p)
    folder = tmp / Path(before.program).parent / "pieces"
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    return before.model_copy(update={"pieces": pieces})


def write_bundle(
    world: World,
    out: Path,
    named_dir: Path | None,
    dist: Path | None,
    max_gaussians: int | None,
    sh_degree: int,
    before: World | None = None,
) -> Path:
    """Every writing step the exports share: labels, the cap and SH cut, pieces, tracks, the ``files`` map, the
    viewer files, ``bundle.json`` last, install by rename. ``out`` has passed ``check_out_path``; the refusals
    left here (the viewer dist) are raised before anything is written. With ``before`` (``--with-before``), that
    world is written under ``before/`` and both worlds go in ``worlds``; the top level stays ``world``."""
    dist_files, build_info = _check_dist(dist) if dist is not None else ([], {})
    named = SceneProgram.load(named_dir / "scene_program.json") if named_dir is not None else None

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        main = _write_world(tmp, "", world, named, max_gaussians, sh_degree)
        worlds = None
        if before is not None:
            other = _write_world(tmp, "before/", before, named, max_gaussians, sh_degree)
            worlds = WorldsBlock(before=_share_pieces(tmp, other, main), after=main)
        files = {p.relative_to(tmp).as_posix(): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
        viewer = None
        if dist is not None:
            vfiles = {}
            for p in dist_files:
                rel = p.relative_to(dist).as_posix()
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, tmp / rel)
                vfiles[rel] = sha256_file(tmp / rel)
            viewer = ViewerBlock(
                files=vfiles,
                lock_sha256=str(build_info["lock_sha256"]),
                build_commit=str(build_info["commit"]),
                build_dirty=bool(build_info["dirty"]),
            )
        named_manifest = named_dir / "manifest.json" if named_dir is not None else None
        rollouts_sha = world.rollouts_manifest_sha or (before.rollouts_manifest_sha if before is not None else None)
        bundle = Bundle.model_validate(
            {
                "schema": BUNDLE_SCHEMA,
                "scene": world.scene,
                **dict(main),
                "edit_enabled": world.edit_disabled_reason is None,
                "edit_disabled_reason": world.edit_disabled_reason,
                "files": files,
                "viewer": viewer,
                "source": SourceBlock(
                    proxy_manifest_sha=world.proxy_manifest_sha,
                    rollouts_manifest_sha=rollouts_sha,
                    name_objects_manifest_sha=sha256_file(named_manifest) if named_manifest else None,
                    edit=world.edit,
                    commit=git_commit(),
                ),
                "worlds": worlds,
            }
        )
        save_json(tmp / "bundle.json", bundle.model_dump(mode="json", by_alias=True))
        _install(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out


def export_bundle(
    scene: str,
    ws: Workspace,
    out: Path | str,
    rollouts: int = 3,
    max_gaussians: int | None = None,
    sh_degree: int = 0,
    data_only: bool = False,
    media: bool = True,
    force: bool = False,
    viewer_dist: Path | None = None,
    edit: str | None = None,
    with_before: bool = False,
) -> Path:
    """Write the bundle for ``scene`` to ``out`` and return the resolved folder. Every refusal is a
    ``BundleError`` raised before anything is written. With ``edit``, the bundle shows the after world of that
    ``world2 edit`` output (``world2.viewer.edited``); ``media`` applies to its drive clips, and ``rollouts`` is
    used only by ``with_before``, which adds the before world (the proxy world) to the same bundle."""
    check_export_options(rollouts, max_gaussians)
    if with_before and edit is None:
        raise BundleError("--with-before needs --edit NAME: it adds the before world of that edit")
    if edit is not None:
        from world2.viewer.edited import export_edited

        return export_edited(
            scene,
            ws,
            out,
            edit,
            max_gaussians=max_gaussians,
            sh_degree=sh_degree,
            data_only=data_only,
            force=force,
            viewer_dist=viewer_dist,
            media=media,
            with_before=with_before,
            rollouts=rollouts,
        )

    proxy = _need("proxy", scene, ws)
    rollouts_dir = _need("rollouts", scene, ws)
    named_dir = find_input("name_objects", scene, ws, require_done=True)
    dist = resolve_dist(data_only, viewer_dist)
    reads = [p for p in (proxy, rollouts_dir, named_dir, dist) if p is not None]
    out = check_out_path(out, reads, ws, force)

    program = SceneProgram.load(proxy / "scene_program.json")
    if program.name != scene:
        raise BundleError(f"the proxy program is named {program.name!r}, not {scene!r}")
    splat = GaussianSet.load_pt(proxy / "splats.pt")
    check_sh_degree(splat, sh_degree)
    tracks = [
        Track(d, recorded, form, d.name, "rollouts", media_of(d, media))
        for d, recorded, form in attach_tracks(rollout_dirs(rollouts_dir)[:rollouts], program)
    ]
    world = World(
        scene=scene,
        program_file=proxy / "scene_program.json",
        program=program,
        label_base=program,
        splat=splat,
        tracks=tracks,
        empty_note=f"no rollouts exported (--rollouts {rollouts})",
        edit_disabled_reason=None,
        proxy_manifest_sha=sha256_file(proxy / "manifest.json"),
        rollouts_manifest_sha=sha256_file(rollouts_dir / "manifest.json"),
        edit=None,
    )
    return write_bundle(world, out, named_dir, dist, max_gaussians, sh_degree)
