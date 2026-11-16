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
    <viewer dist files>     index.html, assets/…, build-info.json (unless --data-only)
    bundle.json             written last; its sha256 is the bundle hash

The bundle is assembled in a sibling ``.<name>.tmp-<pid>`` folder and renamed into place.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from world2.common.io import load_json, save_json, sha256_file
from world2.common.paths import Workspace, repo_root
from world2.kaggle.artifacts import find_input, git_commit
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.sim.rollout import Rollout
from world2.viewer.guard import BUNDLE_SCHEMA, BundleError, check_out_path
from world2.viewer.programs import NAMING_FIELDS, accepted_program_hashes, labels_compatible, match_program
from world2.viewer.tracks import rollout_dirs, rollout_to_track, write_track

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
    "ViewerBlock",
    "cap_indices",
    "export_bundle",
]

DATA_NAMES = ("program.json", "labels.json", "pieces", "tracks", "media", "bundle.json")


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
    origin: Literal["rollouts", "edit-drive-after"]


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
    rollouts_manifest_sha: str
    name_objects_manifest_sha: str | None
    edit: EditSource | None
    commit: str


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


def _match_rollouts(dirs: list[Path], program: SceneProgram) -> list[tuple[Path, str, str]]:
    out = []
    for d in dirs:
        recorded = load_json(d / "meta.json").get("program_sha")
        if not recorded:
            raise BundleError(f"rollout {d.name} ({d}): program_sha is missing in meta.json; it cannot be matched")
        form = match_program(str(recorded), program)
        if form is None:
            accepted = ", ".join(f"{f}={s}" for f, s in accepted_program_hashes(program).items())
            raise BundleError(
                f"rollout {d.name} ({d}) records program_sha {recorded}, which matches no accepted hash of the "
                f"proxy program ({accepted})"
            )
        out.append((d, str(recorded), form))
    return out


def _object_entries(
    program: SceneProgram, names: SceneProgram, src_ids: torch.Tensor, kept_ids: torch.Tensor
) -> list[ObjectEntry]:
    entries = []
    for o in program.objects:
        n = names.object_by_id(o.id)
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


def _write_pieces(tmp: Path, kept: GaussianSet, program: SceneProgram) -> list[PieceEntry]:
    obj_ids = [o.id for o in program.objects]
    bg_mask = ~torch.isin(kept.object_ids, torch.as_tensor(obj_ids, dtype=kept.object_ids.dtype))
    bg = kept.subset(bg_mask)
    bg.save_ply(tmp / "pieces" / "background.ply")
    pieces = [PieceEntry(id=-1, file="pieces/background.ply", count=len(bg))]
    for o in program.objects:
        sub = kept.by_object(o.id)
        if len(sub) == 0:
            continue
        inv = np.linalg.inv(o.pose.matrix().astype(np.float64))
        rel = f"pieces/obj_{o.id}.ply"
        sub.transformed(inv).save_ply(tmp / rel)
        pieces.append(PieceEntry(id=o.id, file=rel, count=len(sub)))
    return pieces


def _install(tmp: Path, out: Path) -> None:
    old = out.parent / f".{out.name}.old-{os.getpid()}"
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    if old.exists():
        shutil.rmtree(old)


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
    edit: Any = None,
) -> Path:
    """Write the bundle for ``scene`` to ``out`` and return the resolved folder. Every refusal is a
    ``BundleError`` raised before anything is written."""
    if edit is not None:
        raise NotImplementedError("edited-world bundles arrive with the S5 edit slice")
    if rollouts < 0:
        raise BundleError(f"--rollouts must be >= 0, got {rollouts}")
    if max_gaussians is not None and max_gaussians <= 0:
        raise BundleError(f"--max-gaussians must be positive, got {max_gaussians}")

    proxy = _need("proxy", scene, ws)
    rollouts_dir = _need("rollouts", scene, ws)
    named_dir = find_input("name_objects", scene, ws, require_done=True)
    dist = None if data_only else Path(viewer_dist) if viewer_dist else repo_root() / "viewer" / "dist"
    reads = [p for p in (proxy, rollouts_dir, named_dir, dist) if p is not None]
    out = check_out_path(out, reads, ws, force)

    program = SceneProgram.load(proxy / "scene_program.json")
    if program.name != scene:
        raise BundleError(f"the proxy program is named {program.name!r}, not {scene!r}")
    splat = GaussianSet.load_pt(proxy / "splats.pt")
    if sh_degree < 0 or sh_degree > splat.sh_degree:
        raise BundleError(f"--sh-degree {sh_degree} is outside the source splat's sh degree 0..{splat.sh_degree}")
    matched = _match_rollouts(rollout_dirs(rollouts_dir)[:rollouts], program)
    dist_files, build_info = _check_dist(dist) if dist is not None else ([], {})

    names, labels_block, labels_status, labels_doc = program, None, "no_naming_stage", None
    if named_dir is not None:
        named = SceneProgram.load(named_dir / "scene_program.json")
        check = labels_compatible(program, named)
        if check:
            names, labels_status = named, "applied"
            labels_block = LabelsBlock(file="labels.json", labels_program_sha=named.sha())
            labels_doc = {str(o.id): {k: getattr(o, k) for k in NAMING_FIELDS} for o in named.objects}
        else:
            labels_status = f"refused: {check.reason}"

    kept = splat
    if max_gaussians is not None and max_gaussians < len(splat):
        kept = splat.subset(torch.as_tensor(cap_indices(splat.opacities_logit, max_gaussians)))
    k = (sh_degree + 1) ** 2 - 1
    kept = GaussianSet(**{**kept.tensors(), "shN": kept.shN[:, :k, :].contiguous()}, meta=dict(kept.meta))

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        shutil.copyfile(proxy / "scene_program.json", tmp / "program.json")
        if labels_doc is not None:
            save_json(tmp / "labels.json", labels_doc)
        pieces = _write_pieces(tmp, kept, program)
        entries = []
        for d, recorded, form in matched:
            ro = Rollout.load(d)
            write_track(tmp / "tracks" / f"{d.name}.json", rollout_to_track(ro))
            media_rel = None
            if media and (d / "rgb.mp4").is_file():
                media_rel = f"media/{d.name}.mp4"
                (tmp / "media").mkdir(exist_ok=True)
                shutil.copyfile(d / "rgb.mp4", tmp / media_rel)
            entries.append(
                RolloutEntry(
                    name=d.name,
                    file=f"tracks/{d.name}.json",
                    frames=ro.n_frames,
                    blocked_steps=int(ro.blocked_flags().sum()),
                    program_sha_recorded=recorded,
                    program_sha_form=form,
                    media=media_rel,
                    origin="rollouts",
                )
            )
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
        bundle = Bundle.model_validate(
            {
                "schema": BUNDLE_SCHEMA,
                "scene": scene,
                "program": "program.json",
                "program_sha": program.sha(),
                "labels": labels_block,
                "labels_status": labels_status,
                "splat": SplatBlock(
                    source_count=len(splat),
                    count=len(kept),
                    max_gaussians=max_gaussians,
                    sh_degree=sh_degree,
                    sh_degree_source=splat.sh_degree,
                ),
                "pieces": pieces,
                "objects": _object_entries(program, names, splat.object_ids, kept.object_ids),
                "rollouts": entries,
                "rollouts_note": None if entries else f"no rollouts exported (--rollouts {rollouts})",
                "edit_enabled": True,
                "edit_disabled_reason": None,
                "files": files,
                "viewer": viewer,
                "source": SourceBlock(
                    proxy_manifest_sha=sha256_file(proxy / "manifest.json"),
                    rollouts_manifest_sha=sha256_file(rollouts_dir / "manifest.json"),
                    name_objects_manifest_sha=sha256_file(named_manifest) if named_manifest else None,
                    edit=None,
                    commit=git_commit(),
                ),
            }
        )
        save_json(tmp / "bundle.json", bundle.model_dump(mode="json", by_alias=True))
        _install(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return out
