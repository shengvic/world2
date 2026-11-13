"""Photos or a video → ``frames/images/*.jpg`` (+ meta.json), downscaled to a maximum side length."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from world2.common.io import save_json

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".heic"}
VIDEO_EXTS = {".mp4", ".mov", ".MOV", ".MP4", ".avi", ".mkv"}


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def ingest(
    source: Path | str, out_dir: Path | str, max_side: int = 1024, target_frames: int = 120, min_sharpness: float = 20.0
) -> dict[str, Any]:
    """Copy/resize photos, or sample frames from a video (uniformly, skipping blurry ones)."""
    source = Path(source)
    out = Path(out_dir)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    meta: dict[str, Any] = {"source": str(source), "max_side": max_side}
    if source.is_dir():
        # ``._*`` are AppleDouble sidecars that exFAT/SMB drives keep beside every file; they are not images.
        files = sorted(p for p in source.iterdir() if p.suffix in IMAGE_EXTS and not p.name.startswith("._"))
        for i, f in enumerate(files):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = _resize_max_side(img, max_side)
            name = f"{i:05d}"
            cv2.imwrite(str(images / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            written.append(name)
        meta["kind"] = "photos"
    elif source.suffix in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(source))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        stride = max(1, n // max(target_frames, 1))
        idx = 0
        k = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if sharp >= min_sharpness:
                    img = _resize_max_side(frame, max_side)
                    name = f"{k:05d}"
                    cv2.imwrite(str(images / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    written.append(name)
                    k += 1
            idx += 1
        cap.release()
        meta.update({"kind": "video", "fps": fps, "stride": stride, "total_frames": n})
    else:
        raise ValueError(f"unsupported source {source}")
    meta["n_frames"] = len(written)
    meta["names"] = written
    save_json(out / "meta.json", meta)
    return meta
