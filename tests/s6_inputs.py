"""Small CPU fixtures for the S6 split, masking and restart checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from world2.capture.synthetic_clip import write_clip
from world2.capture.views import ViewIndex, export_views
from world2.common.camera import Camera, save_cameras
from world2.common.io import save_json, save_npz, sha256_file


def posed_export(root: Path, count: int = 5, size: int = 32) -> ViewIndex:
    """Real decoder, cutter and sidecars. Supplied synthetic poses exercise the consumers, not registration."""
    rng = np.random.default_rng(517)
    images = [rng.integers(0, 256, (64, 128, 3), dtype=np.uint8) for _ in range(count)]
    root.parent.mkdir(parents=True, exist_ok=True)
    path = write_clip(root.with_suffix(".mp4"), images, 4)
    cfg = {
        "source": {
            "kind": "video",
            "path": str(path),
            "projection": "equirectangular",
            "provenance": {
                "projection": "equirectangular",
                "export_sha256": sha256_file(path),
                "original_sha256": "d" * 64,
                "note": "Synthetic test sphere, fixed orientation",
            },
            "target_frames": count,
            "min_sharpness": 0.0,
            "views": {"size": size, "rings": [{"pitch_deg": -45, "count": 2}]},
        }
    }
    index = export_views(cfg, root)
    assert len(index.frames) == count * 2
    cams = []
    for name in sorted(index.frames):
        x = 0.07 * index.group(name)[1]
        y = 1 if index.frames[name].view else -1
        cams.append(Camera.look_at(Path(name).stem, [x, 0, 1], [x, y, 0], size, size, 90))
    save_cameras(root / "cameras.json", cams)
    save_json(root / "manifest.json", {"stage": "capture", "status": "done", "config": cfg})
    xyz = rng.uniform([-0.6, -1.5, -0.2], [0.6, 1.5, 0.2], (160, 3)).astype(np.float32)
    save_npz(root / "points.npz", xyz=xyz, rgb=rng.random(xyz.shape).astype(np.float32))
    return index
