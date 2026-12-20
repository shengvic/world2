"""COLMAP sparse model ↔ cameras.json (the only pose format downstream code reads)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.camera import Camera, save_cameras


@dataclass
class SparseModel:
    cameras: list[Camera]
    points_xyz: np.ndarray  # (P, 3)
    points_rgb: np.ndarray  # (P, 3) float [0,1]
    n_registered: int
    n_images: int
    camera_model: str = "PINHOLE"  # COLMAP model of the (single) camera; cameras.json stays pinhole
    camera_params: list[float] = field(default_factory=list)  # that camera's full COLMAP parameter list
    model_sizes: list[int] = field(default_factory=list)  # registered images per COLMAP model, largest first
    mean_reproj_error: float | None = None  # px, of this model
    image_reproj_error: dict[str, float] = field(default_factory=dict)  # px, mean per registered camera name

    # Spherical solves only. Indices into points_xyz from the registered feature tracks, keyed by camera stem.
    observations: dict[str, np.ndarray] = field(default_factory=dict)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_cameras(out_dir / "cameras.json", self.cameras)
        np.savez_compressed(out_dir / "points.npz", xyz=self.points_xyz, rgb=self.points_rgb)


def intrinsics_from_camera(cam: Any) -> tuple[float, float, float, float]:
    """``fx, fy, cx, cy`` of a ``pycolmap.Camera`` of any model (single-focal models give ``fx == fy``)."""
    return (
        float(cam.focal_length_x),
        float(cam.focal_length_y),
        float(cam.principal_point_x),
        float(cam.principal_point_y),
    )


def _has_pose(img: Any) -> bool:
    return bool(img.has_pose) if hasattr(img, "has_pose") else True  # API variants without it: every image


def _camera_name(img: Any, image_name_to_camera_name: dict[str, str] | None) -> str:
    name = Path(img.name).stem
    if image_name_to_camera_name:
        name = image_name_to_camera_name.get(img.name, name)
    return name


def image_reproj_errors(
    rec: Any,
    image_name_to_camera_name: dict[str, str] | None = None,
    *,
    observations: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Mean reprojection error in px per registered image, keyed by its camera name.

    For each observation that has a 3D point: the distance between the observed pixel and the point
    projected through the image's pose and camera. An image with no such observation is left out.
    """
    out: dict[str, float] = {}
    indices = {point: i for i, point in enumerate(rec.points3D)} if observations is not None else {}
    for img in rec.images.values():
        if not _has_pose(img):
            continue
        errors = []
        observed = []
        name = _camera_name(img, image_name_to_camera_name)
        for p in img.points2D:
            if not p.has_point3D():
                continue
            proj = img.project_point(rec.points3D[p.point3D_id].xyz)
            if proj is not None:
                error = float(np.linalg.norm(np.asarray(proj) - np.asarray(p.xy)))
                errors.append(error)
                if observations is not None and error <= 4.0:
                    observed.append(indices[p.point3D_id])
        if observations is not None:
            observations[name] = np.asarray(observed, dtype=np.int64)
        if errors:
            out[name] = float(np.mean(errors))
    return out


def read_pycolmap_reconstruction(
    rec: object, image_name_to_camera_name: dict[str, str] | None = None, *, with_tracks: bool = False
) -> SparseModel:
    """pycolmap.Reconstruction → SparseModel. Keeps fx, fy, cx, cy per camera; the distortion terms are carried
    on ``camera_model`` / ``camera_params`` only, never in ``cameras.json``."""
    import pycolmap

    assert isinstance(rec, pycolmap.Reconstruction)
    cams: list[Camera] = []
    for img in rec.images.values():
        if not _has_pose(img):
            continue
        cam = rec.cameras[img.camera_id]
        fx, fy, cx, cy = intrinsics_from_camera(cam)
        pose = img.cam_from_world() if callable(getattr(img, "cam_from_world", None)) else img.cam_from_world
        R = np.asarray(pose.rotation.matrix())
        t = np.asarray(pose.translation)
        name = _camera_name(img, image_name_to_camera_name)
        cams.append(Camera(name, int(cam.width), int(cam.height), float(fx), float(fy), float(cx), float(cy), R, t))
    cams.sort(key=lambda c: c.name)
    pts = rec.points3D
    if len(pts):
        xyz = np.stack([np.asarray(p.xyz) for p in pts.values()])
        rgb = np.stack([np.asarray(p.color) for p in pts.values()]).astype(np.float32) / 255.0
    else:
        xyz = np.zeros((0, 3))
        rgb = np.zeros((0, 3), np.float32)
    camera_model, camera_params = "PINHOLE", []
    if len(rec.cameras):
        first = rec.cameras[min(rec.cameras)]  # the stage fits one shared camera (single_camera=True)
        camera_model = str(getattr(first, "model_name", first.model))
        camera_params = [float(p) for p in first.params]
    observations: dict[str, np.ndarray] = {}
    return SparseModel(
        cams,
        xyz,
        rgb,
        len(cams),
        len(rec.images),
        camera_model=camera_model,
        camera_params=camera_params,
        model_sizes=[len(cams)],
        mean_reproj_error=float(rec.compute_mean_reprojection_error()) if len(pts) else None,
        image_reproj_error=image_reproj_errors(
            rec, image_name_to_camera_name, observations=observations if with_tracks else None
        ),
        observations=observations,
    )


def read_colmap_dir(sparse_dir: Path) -> SparseModel:
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    return read_pycolmap_reconstruction(rec)
