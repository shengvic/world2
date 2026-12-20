"""Meshes and boxes → flat surface Gaussians, so proxies and robot links render in the same call."""

from __future__ import annotations

import numpy as np
import torch

from world2.common.se3 import quat_from_yaw, quat_multiply, quat_to_rotmat, rotmat_to_quat
from world2.recon.gaussians import GaussianSet
from world2.render.palette import BOX_PALETTE, canonical_category, category_color, id_color, layer_color

_FACES = (  # (axis, sign)
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (2, 1),
    (2, -1),
)


def rotation_from_normal(n: np.ndarray) -> np.ndarray:
    """Quaternion whose local z axis maps to the unit normal n."""
    n = np.asarray(n, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    R = np.stack([x, y, n], axis=1)
    return rotmat_to_quat(R)


def box_surface_samples(size: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Grid-sample the 6 faces of an origin-centred box. Returns points (M,3) and normals (M,3)."""
    sx, sy, sz = (float(v) for v in size)
    pts: list[np.ndarray] = []
    nrm: list[np.ndarray] = []
    half = np.array([sx, sy, sz]) / 2
    for axis, sign in _FACES:
        u_axis, v_axis = [i for i in range(3) if i != axis]
        nu = max(1, int(np.ceil(2 * half[u_axis] / spacing)))
        nv = max(1, int(np.ceil(2 * half[v_axis] / spacing)))
        us = (np.arange(nu) + 0.5) / nu * 2 * half[u_axis] - half[u_axis]
        vs = (np.arange(nv) + 0.5) / nv * 2 * half[v_axis] - half[v_axis]
        gu, gv = np.meshgrid(us, vs, indexing="ij")
        p = np.zeros((gu.size, 3))
        p[:, u_axis] = gu.ravel()
        p[:, v_axis] = gv.ravel()
        p[:, axis] = sign * half[axis]
        n = np.zeros((gu.size, 3))
        n[:, axis] = sign
        pts.append(p)
        nrm.append(n)
    return np.concatenate(pts), np.concatenate(nrm)


def surface_gaussians(
    points: np.ndarray,
    normals: np.ndarray,
    color: np.ndarray,
    spacing: float,
    object_id: int = -1,
    opacity: float = 0.95,
    thickness: float = 0.15,
    overlap: float = 0.7,
) -> GaussianSet:
    """Flat Gaussians at points, tangent std = spacing*overlap, normal std = spacing*thickness."""
    m = points.shape[0]
    quats = np.stack([rotation_from_normal(n) for n in normals])
    scales = np.tile(np.array([spacing * overlap, spacing * overlap, spacing * thickness]), (m, 1))
    col = np.broadcast_to(np.asarray(color, dtype=np.float32), (m, 3))
    ids = np.full(m, object_id, dtype=np.int64)
    return GaussianSet.from_points(points, col, scales, opacity, ids, quats=quats)


def box_to_gaussians(
    size: np.ndarray,
    pos: np.ndarray,
    quat: np.ndarray,
    color: np.ndarray,
    spacing: float = 0.1,
    object_id: int = -1,
    opacity: float = 0.95,
    *,
    use_cell_pitch: bool = False,
) -> GaussianSet:
    pts, nrm = box_surface_samples(np.asarray(size), spacing)
    if use_cell_pitch:
        # Keep all sample centres. Match the footprint to the coarsest
        # actual cell pitch when a small box rounds up to whole cells.
        spacing = float(np.max(np.asarray(size) / np.ceil(np.asarray(size) / spacing)))
    R = quat_to_rotmat(np.asarray(quat))
    pts_w = pts @ R.T + np.asarray(pos)
    nrm_w = nrm @ R.T
    return surface_gaussians(pts_w, nrm_w, np.asarray(color), spacing, object_id, opacity)


def mesh_to_gaussians(
    mesh: object, color: np.ndarray, n_points: int = 2000, object_id: int = -1, opacity: float = 0.95
) -> GaussianSet:
    """trimesh.Trimesh → surface Gaussians (spacing from the sampled density)."""
    import trimesh

    assert isinstance(mesh, trimesh.Trimesh)
    pts, face_idx = trimesh.sample.sample_surface(mesh, n_points, seed=0)
    nrm = mesh.face_normals[face_idx]
    spacing = float(np.sqrt(mesh.area / max(n_points, 1)))
    return surface_gaussians(np.asarray(pts), np.asarray(nrm), np.asarray(color), spacing, object_id, opacity)


def program_to_gaussians(
    program: object,
    spacing: float = 0.1,
    mode: str = "proxy",
    textured: bool = False,
    include_room: bool = True,
    seed: int = 0,
) -> GaussianSet:
    """SceneProgram → Gaussians. mode: 'proxy' (category/layer palette), 'ids' (distinct id colours),
    'object' (the program's own colours). Objects get their ids; room parts get id -1."""
    from world2.proxy.program import SceneProgram

    assert isinstance(program, SceneProgram)
    rng = np.random.default_rng(seed)
    parts: list[GaussianSet] = []

    def colour_for(obj_cls: str, obj_color: list[float], obj_id: int) -> np.ndarray:
        if mode == "proxy":
            # known classes take Mundo's palette; unlabelled objects (SAM 2 has no names) get a
            # distinct colour per id so proxy renders can be checked against the photos
            if canonical_category(obj_cls) in BOX_PALETTE:
                return np.asarray(category_color(obj_cls))
            return np.asarray(id_color(obj_id))
        if mode == "ids":
            return np.asarray(id_color(obj_id))
        return np.asarray(obj_color, dtype=np.float32)

    def texture(gs: GaussianSet) -> GaussianSet:
        if not textured:
            return gs
        noise = torch.as_tensor(rng.normal(0, 0.06, (len(gs), 3)), dtype=torch.float32)
        rgb = (gs.colors_rgb() + noise).clamp(0.02, 0.98)
        gs.sh0 = ((rgb - 0.5) / 0.28209479177387814)[:, None, :]
        return gs

    if include_room:
        room = program.room
        xs = [p[0] for p in room.floor_polygon]
        ys = [p[1] for p in room.floor_polygon]
        fw, fd = max(xs) - min(xs), max(ys) - min(ys)
        floor_c = np.array([(max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, -0.06])
        floor_col = np.asarray(layer_color("floor")) if mode == "proxy" else np.array([0.62, 0.58, 0.5])
        parts.append(
            texture(
                box_to_gaussians(np.array([fw, fd, 0.12]), floor_c, np.array([1, 0, 0, 0.0]), floor_col, spacing, -1)
            )
        )
        wall_col = np.asarray(layer_color("wall")) if mode == "proxy" else np.array([0.85, 0.84, 0.8])
        for wall in room.walls:
            p0, p1 = np.asarray(wall.p0), np.asarray(wall.p1)
            d = p1 - p0
            length = float(np.linalg.norm(d))
            yaw = float(np.arctan2(d[1], d[0]))
            centre = np.array([(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, wall.height / 2])
            parts.append(
                texture(
                    box_to_gaussians(
                        np.array([length, wall.thickness, wall.height]),
                        centre,
                        quat_from_yaw(yaw),
                        wall_col,
                        spacing,
                        -1,
                    )
                )
            )
    cell_pitch_ids = set(program.meta.get("cell_pitch_ids", []))
    for obj in program.objects:
        size = np.asarray(obj.shape.size if obj.shape.type == "box" else obj.bbox_size())
        parts.append(
            texture(
                box_to_gaussians(
                    size,
                    np.asarray(obj.pose.pos),
                    np.asarray(obj.pose.quat),
                    colour_for(obj.cls, obj.color, obj.id),
                    spacing,
                    obj.id,
                    use_cell_pitch=obj.id in cell_pitch_ids,
                )
            )
        )
    gs = GaussianSet.concat(parts)
    gs.meta["spacing"] = spacing
    gs.meta["mode"] = mode
    return gs


def compose_pose(
    pos: np.ndarray, quat: np.ndarray, local_pos: np.ndarray, local_quat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """world pose of a local frame: (pos, quat) ∘ (local_pos, local_quat)."""
    R = quat_to_rotmat(np.asarray(quat))
    return np.asarray(pos) + R @ np.asarray(local_pos), quat_multiply(np.asarray(quat), np.asarray(local_quat))
