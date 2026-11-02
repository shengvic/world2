"""COLMAP sparse model ↔ cameras.json (the only pose format downstream code reads)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from world2.common.camera import Camera, save_cameras


@dataclass
class SparseModel:
    cameras: list[Camera]
    points_xyz: np.ndarray  # (P, 3)
    points_rgb: np.ndarray  # (P, 3) float [0,1]
    n_registered: int
    n_images: int

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_cameras(out_dir / "cameras.json", self.cameras)
        np.savez_compressed(out_dir / "points.npz", xyz=self.points_xyz, rgb=self.points_rgb)


def read_pycolmap_reconstruction(rec: object, image_name_to_camera_name: dict[str, str] | None = None) -> SparseModel:
    """pycolmap.Reconstruction → SparseModel. Supports pinhole-like models (uses fx, fy, cx, cy)."""
    import pycolmap

    assert isinstance(rec, pycolmap.Reconstruction)
    cams: list[Camera] = []
    for img in rec.images.values():
        if not img.has_pose if hasattr(img, "has_pose") else False:  # pragma: no cover - API variants
            continue
        cam = rec.cameras[img.camera_id]
        params = list(cam.params)
        model = str(getattr(cam, "model_name", cam.model))
        if "SIMPLE" in model:
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        else:
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        pose = img.cam_from_world() if callable(getattr(img, "cam_from_world", None)) else img.cam_from_world
        R = np.asarray(pose.rotation.matrix())
        t = np.asarray(pose.translation)
        name = Path(img.name).stem
        if image_name_to_camera_name:
            name = image_name_to_camera_name.get(img.name, name)
        cams.append(Camera(name, int(cam.width), int(cam.height), float(fx), float(fy), float(cx), float(cy), R, t))
    cams.sort(key=lambda c: c.name)
    pts = rec.points3D
    if len(pts):
        xyz = np.stack([np.asarray(p.xyz) for p in pts.values()])
        rgb = np.stack([np.asarray(p.color) for p in pts.values()]).astype(np.float32) / 255.0
    else:
        xyz = np.zeros((0, 3))
        rgb = np.zeros((0, 3), np.float32)
    return SparseModel(cams, xyz, rgb, len(cams), len(rec.images))


def read_colmap_dir(sparse_dir: Path) -> SparseModel:
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    return read_pycolmap_reconstruction(rec)
