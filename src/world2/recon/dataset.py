"""Posed-image dataset for splat training: cameras.json + frames/images, with a held-out split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from world2.common.camera import Camera, load_cameras
from world2.common.io import read_image


@dataclass
class PosedImage:
    camera: Camera
    image: torch.Tensor  # (H, W, 3) float32 in [0, 1]


class ColmapDataset:
    """Images named after cameras (``<name>.png|jpg``) under ``images_dir``; every ``val_every``-th
    camera is held out. ``downscale`` resizes both images and intrinsics."""

    def __init__(
        self,
        cameras_json: Path | str,
        images_dir: Path | str,
        split: str = "train",
        val_every: int = 8,
        downscale: float = 1.0,
        cameras: list[Camera] | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        cams = cameras if cameras is not None else load_cameras(cameras_json)
        idx = (
            [i for i in range(len(cams)) if (i % val_every == 0) == (split == "val")]
            if val_every > 0
            else list(range(len(cams)))
        )
        if split == "all":
            idx = list(range(len(cams)))
        self.cameras = [cams[i].resized(downscale) if downscale != 1.0 else cams[i] for i in idx]
        self.downscale = downscale
        self._cache: dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.cameras)

    def image_path(self, cam: Camera) -> Path:
        for ext in (".png", ".jpg", ".jpeg", ".JPG"):
            p = self.images_dir / f"{cam.name}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"no image for camera {cam.name} in {self.images_dir}")

    def __getitem__(self, i: int) -> PosedImage:
        cam = self.cameras[i]
        if i not in self._cache:
            img = read_image(self.image_path(cam))
            if img.shape[0] != cam.h or img.shape[1] != cam.w:
                import cv2

                img = cv2.resize(img, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
            self._cache[i] = torch.from_numpy(np.ascontiguousarray(img))
        return PosedImage(cam, self._cache[i])

    def scene_scale(self) -> float:
        pos = np.stack([c.position for c in self.cameras])
        centre = pos.mean(0)
        return float(np.max(np.linalg.norm(pos - centre, axis=1)) * 1.1) or 1.0

    def centre(self) -> np.ndarray:
        return np.stack([c.position for c in self.cameras]).mean(0)
