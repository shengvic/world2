"""``edit_splats``: the Gaussian splat of an edited scene program (S3 §5.3, ruling 14).

Works on net per-object geometry: the before and after programs and ``after.meta.edit`` (``created``,
``transient``), never on a replay of the ops. Rows keep their input order: moved rows are rewritten in
place by index, removed rows are dropped, and created survivors are appended in ascending new-ID order.
Untouched and background rows are taken by index, never recomputed, so they stay bit-identical.
A ``set`` op (S3-R10) changes no Gaussian: its report entry has ``appearance: None`` and the ID's row count.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from world2.proxy.edit import LEVEL_TOL_RAD, EditError, lineage
from world2.proxy.program import Pose, SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.mesh2splat import program_to_gaussians

POSE_TOL = 1e-9
DEFAULT_SPACING = 0.05


def _pose_changed(a: Pose, b: Pose) -> bool:
    va = np.asarray([*a.pos, *a.quat], dtype=np.float64)
    vb = np.asarray([*b.pos, *b.quat], dtype=np.float64)
    return bool(np.any(np.abs(va - vb) > POSE_TOL))


def _rotates(T: np.ndarray) -> bool:
    """A yaw change above 1e-6 rad or a tilt above ``LEVEL_TOL_RAD``."""
    R = T[:3, :3]
    yaw = abs(float(np.arctan2(R[1, 0], R[0, 0])))
    tilt = float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    return yaw > 1e-6 or tilt > LEVEL_TOL_RAD


def edit_splats(splats: GaussianSet, before: SceneProgram, after: SceneProgram) -> tuple[GaussianSet, dict[str, Any]]:
    """The splat consistent with ``after``, and a per-op report (``ops``, ``n_before``, ``n_after``, ``transient``).

    The input ``splats`` is not mutated. Zero Gaussians for an ID that is moved, removed or used as a root
    is an ``EditError``. When ``after``'s lineage names a ``base_program_sha`` it must be ``before.sha()``; a lineage
    without one (the critic's in-memory pairs) is not checked.
    """
    lin = lineage(after)
    base_sha = after.meta["edit"].get("base_program_sha")
    if base_sha is not None and base_sha != before.sha():
        raise EditError(f"after was edited from base_program_sha {base_sha}, not from before ({before.sha()})")
    created = {int(k): v for k, v in lin["created"].items()}
    transient = sorted(int(k) for k in lin["transient"])
    ops: list[dict[str, Any]] = list(after.meta["edit"]["ops"])
    spacing = float(splats.meta.get("spacing", DEFAULT_SPACING))

    b = {o.id: o for o in before.objects}
    a = {o.id: o for o in after.objects}
    ids = splats.object_ids
    n_in: dict[int, int] = {}

    def rows_of(oid: int) -> torch.Tensor:
        sel = torch.nonzero(ids == oid).squeeze(1)
        if len(sel) == 0:
            raise EditError(f"object {oid} has no Gaussians in the splat")
        n_in[oid] = len(sel)
        return sel

    moved = [k for k in sorted(set(b) & set(a)) if _pose_changed(b[k].pose, a[k].pose)]
    removed = sorted(set(b) - set(a))
    transforms: dict[int, np.ndarray] = {}

    # moved objects: rows rewritten in place by index (net transform root-before -> after)
    means, quats = splats.means.clone(), splats.quats.clone()
    for oid in moved:
        sel = rows_of(oid)
        T = a[oid].pose.matrix() @ np.linalg.inv(b[oid].pose.matrix())
        transforms[oid] = T
        moved_rows = splats.subset(sel).transformed(T, rotate_sh=False)
        means[sel] = moved_rows.means
        quats[sel] = moved_rows.quats

    # removed objects: dropped, relative order kept
    keep = torch.ones(len(splats), dtype=torch.bool, device=splats.device)
    for oid in removed:
        keep[rows_of(oid)] = False
    edited = GaussianSet(
        means, quats, splats.scales_log, splats.opacities_logit, splats.sh0, splats.shN, ids, dict(splats.meta)
    )
    parts = [edited.subset(keep)]

    # created survivors, ascending new ID; transient IDs are never materialised
    appearance: dict[int, str] = {}
    n_out: dict[int, int] = {}
    for nid in sorted(created):
        root = created[nid]["root"]
        if root is not None:
            T = a[nid].pose.matrix() @ np.linalg.inv(b[root].pose.matrix())
            transforms[nid] = T
            part = splats.subset(rows_of(root)).transformed(T, rotate_sh=False)
            part.object_ids = torch.full_like(part.object_ids, nid)
            appearance[nid] = "splat"
        else:
            single = after.copy_with(objects=[a[nid]])
            part = program_to_gaussians(single, spacing, mode="proxy", include_room=False, seed=0).to(splats.device)
            part.object_ids = torch.full_like(part.object_ids, nid)
            appearance[nid] = "proxy"
        n_out[nid] = len(part)
        parts.append(part)
    out = GaussianSet.concat(parts) if len(parts) > 1 else parts[0]
    out.meta = dict(splats.meta)

    view_dependent = int(splats.shN.shape[1]) > 0
    transient_set = set(transient)
    report_ops: list[dict[str, Any]] = []
    for op in ops:
        kind = op["kind"]
        subject = op["new_id"] if kind in ("duplicate", "add") else op["id"]
        entry: dict[str, Any] = {
            "index": op["index"],
            "kind": kind,
            "id": op["id"],
            "new_id": op["new_id"],
            "n_gaussians": 0,
            "appearance": None,
            "view_dependent": view_dependent,
            "sh_rotated": None,
            "transient": subject in transient_set,
        }
        if not entry["transient"]:
            if subject in n_out:
                entry["n_gaussians"] = n_out[subject]
            else:
                entry["n_gaussians"] = n_in.get(subject, int((ids == subject).sum()))
            if kind in ("move", "duplicate", "add"):
                entry["appearance"] = appearance.get(subject, "splat")
            T_sub = transforms.get(subject)
            if kind in ("move", "duplicate") and T_sub is not None and _rotates(T_sub):
                entry["sh_rotated"] = False
        report_ops.append(entry)
    report = {"ops": report_ops, "n_before": len(splats), "n_after": len(out), "transient": transient}
    return out, report
