"""Posed-image dataset for splat training: cameras.json + frames/images, with a held-out split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from world2.capture.views import ViewSplit, capture_views, read_masked_frame, split_views
from world2.common.camera import Camera, load_cameras
from world2.common.io import check_valid_pixels, read_image, sha256_json

MASK_POLICY = "world2.spherical-support/1"


@dataclass
class PosedImage:
    camera: Camera
    image: torch.Tensor  # (H, W, 3) float32 in [0, 1]
    valid: torch.Tensor | None = None  # (H, W) bool. Only flat images omit this.


def resize_masked(image: np.ndarray, valid: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """An output sample is usable iff every contributing source pixel is usable."""
    check_valid_pixels(valid, image.shape[:2])
    image = np.where(valid[..., None], image, 0)
    if size != image.shape[1::-1]:
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        invalid = cv2.resize((~valid).astype(np.float32), size, interpolation=cv2.INTER_AREA)
        valid = invalid == 0
        image[~valid] = 0
    if not valid.any():
        raise ValueError("No valid support after resizing a spherical view")
    return image, valid


def side_cap_scale(w: int, h: int, max_side: int | None) -> float:
    """Scale (≤ 1) that brings the longer image side down to ``max_side``; 1 when no cap applies.
    ``Camera.resized`` rounds the size, so callers resize images to the resized camera's ``w × h``."""
    if not max_side or max_side <= 0:
        return 1.0
    return float(min(1.0, max_side / max(int(w), int(h))))


def cap_image_to_camera(cam: Camera, image: np.ndarray, max_side: int | None) -> tuple[Camera, np.ndarray]:
    """``(camera, image)`` with the longer side capped at ``max_side`` (intrinsics rescaled, image
    resized with ``cv2.INTER_AREA`` to the camera's exact size); unchanged when already within it."""
    scale = side_cap_scale(cam.w, cam.h, max_side)
    if scale >= 1.0:
        return cam, image
    cam2 = cam.resized(scale)
    return cam2, cv2.resize(image, (cam2.w, cam2.h), interpolation=cv2.INTER_AREA)


class ColmapDataset:
    """Images named after cameras (``<name>.png|jpg``) under ``images_dir``; every ``val_every``-th
    flat camera or sampled source panorama is held out. ``downscale`` resizes images and intrinsics.
    When it is 1.0 and ``max_image_side`` is set, the downscale is derived so the longest camera side fits it
    (garden's 1297 × 840 frames train at 1024 × 663; room's 779 × 519 are left alone)."""

    def __init__(
        self,
        cameras_json: Path | str,
        images_dir: Path | str,
        split: str = "train",
        val_every: int = 8,
        downscale: float = 1.0,
        cameras: list[Camera] | None = None,
        max_image_side: int | None = None,
        *,
        projection: str = "auto",
    ) -> None:
        self.images_dir = Path(images_dir)
        cams = cameras if cameras is not None else load_cameras(cameras_json)
        if downscale == 1.0 and max_image_side and cams:
            side = max(max(c.w, c.h) for c in cams)
            downscale = side_cap_scale(side, side, max_image_side)
        root = Path(cameras_json).parent
        self.index = capture_views(root, projection=projection)
        # A copied pose file (or an alias to the images) must not turn a known
        # spherical capture into an unmasked, image-index-split dataset.
        if self.index is None:
            for folder in {self.images_dir, self.images_dir.resolve()}:
                frames = folder.parent
                if (
                    frames.name == "frames"
                    and frames.parent.resolve() != root.resolve()
                    and capture_views(frames.parent) is not None
                ):
                    raise ValueError("Use camera poses from the same spherical capture as frames/images")
        self.view_split: ViewSplit | None = None
        self.split_record: dict[str, Any] | None = None
        self.checkpoint_meta: dict[str, str] = {}
        self.split = split
        if self.index is not None:
            if self.images_dir.resolve() != (root / "frames/images").resolve():
                raise ValueError("Use the images verified with views.json")
            if split not in ("train", "val", "all"):
                raise ValueError("Expected train, val or all for a panorama dataset")
            size, intr = self.index.layout.size, self.index.intrinsics
            for c in cams:
                if (c.w, c.h) != (size, size) or not np.allclose(
                    [c.fx, c.fy, c.cx, c.cy], [intr.fx, intr.fy, intr.cx, intr.cy], rtol=0, atol=1e-6
                ):
                    raise ValueError(f"Camera {c.name} disagrees with cut-view calibration")
            names = [c.name + ".jpg" for c in cams]
            groups = split_views(self.index, val_every, registered=names)
            by_name = dict(zip(names, cams, strict=True))
            used = {"train": groups.train, "val": groups.val, "all": sorted(names)}[split]
            # Bind the complete camera set and resolution, including the held-out poses, to resumes.
            poses = [by_name[n].to_dict() for n in sorted(names)]
            inputs = sha256_json(
                {"split": groups.digest, "cameras": poses, "scale": downscale, "mask_policy": MASK_POLICY}
            )
            self.view_split = groups
            self.split_record = {
                **groups.record(),
                "inputs_sha256": inputs,
                "mask_policy": MASK_POLICY,
                "downscale": downscale,
            }
            self.checkpoint_meta = {"split_sha256": groups.digest, "inputs_sha256": inputs}
            cams = [by_name[name] for name in used]
        elif split != "all" and val_every > 0:
            cams = [c for i, c in enumerate(cams) if (i % val_every == 0) == (split == "val")]
        self.cameras = [c.resized(downscale) if downscale != 1.0 else c for c in cams]
        self.downscale = downscale
        self._cache: dict[int, PosedImage] = {}

    def require_reconstruction(self, manifest: dict[str, Any] | None) -> None:
        """Reconstruct the recorded assignment before using a model for another evaluation."""
        saved = (manifest or {}).get("view_split")
        if self.split_record != saved or (saved is not None and (manifest or {}).get("status") != "done"):
            raise ValueError("A matching completed reconstruction and panorama split are required")

    def require_model(self, meta: dict[str, Any], *, initializer: bool = False) -> None:
        """Check both directions. Only a fresh initializer can lack an existing model identity."""
        keys = ("split_sha256", "inputs_sha256")
        if initializer and not any(k in meta for k in (*keys, "backend", "steps")):
            return
        if any(meta.get(k) != self.checkpoint_meta.get(k) for k in keys):
            raise ValueError("Model split or inputs differ from this capture and assignment")

    def __len__(self) -> int:
        return len(self.cameras)

    def image_path(self, cam: Camera) -> Path:
        for ext in (".png", ".jpg", ".jpeg", ".JPG"):
            p = self.images_dir / f"{cam.name}{ext}"
            if p.exists():
                return p
        if self.index is None and self.split == "all":
            # Older flat proxy and naming inputs also accept other image extensions.
            other = next(self.images_dir.glob(f"{cam.name}.*"), None)
            if other is not None:
                return other
        raise FileNotFoundError(f"no image for camera {cam.name} in {self.images_dir}")

    def photo(self, cam: Camera, max_side: int | None = None) -> tuple[Camera, np.ndarray, np.ndarray | None]:
        """Load a photo for fitting, naming or training at its final resolution."""
        if self.index is None:
            image = read_image(self.image_path(cam))
            if image.shape[:2] != (cam.h, cam.w):
                image = cv2.resize(image, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
            capped, image = cap_image_to_camera(cam, image, max_side)
            return capped, image, None
        scale = side_cap_scale(cam.w, cam.h, max_side)
        if scale < 1.0:
            cam = cam.resized(scale)
        raw, valid = read_masked_frame(self.images_dir.parent, self.index, cam.name + ".jpg")
        image, valid = resize_masked(raw.astype(np.float32) / 255.0, valid, (cam.w, cam.h))
        return cam, image, valid

    def __getitem__(self, i: int) -> PosedImage:
        cam = self.cameras[i]
        if i not in self._cache:
            _, img, mask = self.photo(cam)
            valid = None if mask is None else torch.from_numpy(mask)
            self._cache[i] = PosedImage(cam, torch.from_numpy(np.ascontiguousarray(img)), valid)
        return self._cache[i]

    def scene_scale(self) -> float:
        pos = np.stack([c.position for c in self.cameras])
        centre = pos.mean(0)
        return float(np.max(np.linalg.norm(pos - centre, axis=1)) * 1.1) or 1.0

    def centre(self) -> np.ndarray:
        return np.stack([c.position for c in self.cameras]).mean(0)


def fitting_photos(
    capture: Path, manifest: dict[str, Any] | None, model_meta: dict[str, Any], *, projection: str = "auto"
) -> ColmapDataset:
    """Rebuild the producer's training split for spherical proxy fitting and naming. Flat scenes keep all views."""
    split = (manifest or {}).get("view_split") or {}
    ds = ColmapDataset(
        capture / "cameras.json",
        capture / "frames/images",
        "train" if split else "all",
        val_every=split.get("val_every", 8),
        downscale=split.get("downscale", 1.0),
        projection=projection,
    )
    ds.require_reconstruction(manifest)
    ds.require_model(model_meta)
    return ds


def reconstruction_sets(
    capture: Path,
    *,
    downscale: float = 1.0,
    max_image_side: int | None = None,
    val_every: int = 8,
    projection: str = "auto",
) -> tuple[ColmapDataset, ColmapDataset]:
    """Use the same checked assignment in normal and interruption runs."""

    def make(side: str) -> ColmapDataset:
        return ColmapDataset(
            capture / "cameras.json",
            capture / "frames/images",
            side,
            val_every=val_every,
            downscale=downscale,
            max_image_side=max_image_side,
            projection=projection,
        )

    train, val = make("train"), make("val")
    if train.split_record != val.split_record:
        raise ValueError("Capture changed while preparing the panorama split")
    return train, val
