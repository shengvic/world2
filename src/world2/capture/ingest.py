"""Photos or a video → ``frames/images/*.jpg`` (+ meta.json), downscaled to a maximum side length.

Several clips of one place (a ``paths`` source, S4 §6.1) go through ``ingest_clips``: one stride shared
by all clips and one gap-free numbering in clip order.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from world2.capture.projection import first_frame_size, require_flat
from world2.capture.settings import CaptureSettings
from world2.common.io import save_json, sha256_file

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".heic"}
VIDEO_EXTS = {".mp4", ".mov", ".MOV", ".MP4", ".avi", ".mkv"}


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def frame_sharpness(frame: np.ndarray) -> float:
    """Full-resolution blur statistic shared by preflight and video extraction."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def frame_stride(n_frames: int, target_frames: int) -> int:
    """Every how many frames ingest keeps one: ``n_frames`` the clip's (or the clips' summed) frame count."""
    return max(1, n_frames // max(target_frames, 1))


def video_frame_count(path: Path | str) -> int:
    """The frame count cv2 reports for a clip, as ``ingest`` reads it (0 when the clip does not open)."""
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    finally:
        cap.release()


def _sample_video(
    cap: cv2.VideoCapture, stride: int, images: Path, start: int, max_side: int, min_sharpness: float
) -> list[str]:
    """Every ``stride``-th frame from frame 0 that is sharp enough, shrunk and written as ``images/<k>.jpg``.

    Names count on from ``start``, so several clips share one gap-free numbering.
    """
    written: list[str] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0 and frame_sharpness(frame) >= min_sharpness:
            img = _resize_max_side(frame, max_side)
            name = f"{start + len(written):05d}"
            cv2.imwrite(str(images / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            written.append(name)
        idx += 1
    return written


def ingest(
    source: Path | str,
    out_dir: Path | str,
    max_side: int = 1024,
    target_frames: int = 120,
    min_sharpness: float = 20.0,
    *,
    settings: CaptureSettings | None = None,
) -> dict[str, Any]:
    """Copy/resize photos, or sample frames from a video (uniformly, skipping blurry ones)."""
    source = Path(source)
    if not source.is_dir():
        require_flat(source, settings or CaptureSettings())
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
        stride = frame_stride(n, target_frames)
        written = _sample_video(cap, stride, images, 0, max_side, min_sharpness)
        cap.release()
        meta.update({"kind": "video", "fps": fps, "stride": stride, "total_frames": n})
    else:
        raise ValueError(f"unsupported source {source}")
    meta["n_frames"] = len(written)
    meta["names"] = written
    save_json(out / "meta.json", meta)
    return meta


def check_clip_sizes(paths: Sequence[Path]) -> None:
    """Raise ``ValueError`` when the clips that decode do not all give frames of one size.

    A clip that does not open or gives no frame is skipped: pre-flight's format check reports it.
    """
    sizes = [(Path(p), size) for p in paths if (size := first_frame_size(Path(p))) is not None]
    if len({size for _, size in sizes}) > 1:
        listed = ", ".join(f"{p.name} {w}x{h}" for p, (w, h) in sizes)
        raise ValueError(
            f"the clips decode at different sizes ({listed}); record every loop at one resolution and orientation"
        )


def ingest_clips(
    sources: Sequence[Path | str],
    out_dir: Path | str,
    max_side: int = 1024,
    target_frames: int = 120,
    min_sharpness: float = 20.0,
    *,
    settings: CaptureSettings | None = None,
) -> dict[str, Any]:
    """Sample several clips of one place into one ``images/`` folder (S4 §6.1).

    The stride is shared: ``frame_stride`` of the summed frame counts. Each clip is sampled from its own
    frame 0 as ``ingest`` samples one clip, and the kept frames are numbered without a gap in clip order.
    """
    paths = [Path(s) for s in sources]
    if not paths:
        raise ValueError("ingest_clips: no clip given")
    for p in paths:
        require_flat(p, settings or CaptureSettings())
        if p.suffix not in VIDEO_EXTS:
            raise ValueError(f"unsupported source {p}")
    check_clip_sizes(paths)
    out = Path(out_dir)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    counts = [video_frame_count(p) for p in paths]
    stride = frame_stride(sum(counts), target_frames)
    clips: list[dict[str, Any]] = []
    written: list[str] = []
    for p, n in zip(paths, counts, strict=True):
        size = first_frame_size(p)
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS)
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
        names = _sample_video(cap, stride, images, len(written), max_side, min_sharpness)
        cap.release()
        written += names
        clips.append(
            {
                "path": str(p),
                "name": p.name,
                "sha256": sha256_file(p),
                "total_frames": n,
                "fps": fps,
                "rotation_deg": rotation,
                "decoded_size": None if size is None else list(size),
                "n_frames": len(names),
                "names": names,
            }
        )
    meta: dict[str, Any] = {
        "source": [str(p) for p in paths],
        "max_side": max_side,
        "kind": "video",
        "fps": clips[0]["fps"],
        "stride": stride,
        "total_frames": sum(counts),
        "n_frames": len(written),
        "names": written,
        "clips": clips,
    }
    save_json(out / "meta.json", meta)
    return meta
