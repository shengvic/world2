"""Small CPU fixtures for the S6 split, masking and restart checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from world2.capture import views
from world2.capture.panorama import MaskSettings, ViewLayout
from world2.capture.synthetic_clip import write_clip
from world2.capture.views import ViewIndex, export_views
from world2.common.camera import Camera, save_cameras
from world2.common.io import save_json, save_npz, sha256_file


def posed_export(
    root: Path, count: int = 5, size: int = 32, *, full_layout: bool = False, simroom: bool = False
) -> ViewIndex:
    """Real decoder, cutter and sidecars. Supplied synthetic poses exercise the consumers, not registration."""

    def position(i: int) -> np.ndarray:
        return np.array([0.5 * i / count, 0, 1])

    rng = np.random.default_rng(517)
    if simroom:
        from s6_fixtures import room_sphere

        assert full_layout
        images = [room_sphere(256, eye=position(i)) for i in range(count)]
    else:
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
            "views": {"size": size} if full_layout else {"size": size, "rings": [{"pitch_deg": -45, "count": 2}]},
        }
    }
    index = export_views(cfg, root)
    assert len(index.frames) == count * (12 if full_layout else 2)
    cams = []
    for name in sorted(index.frames):
        if full_layout:
            centre = position(index.group(name)[1])
            frame = index.frames[name]
            yaw, pitch = np.radians([frame.yaw_deg, frame.pitch_deg])
            target = centre + [np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)]
            cams.append(Camera.look_at(Path(name).stem, centre, target, size, size, 90))
            continue
        x = 0.07 * index.group(name)[1]
        y = 1 if index.frames[name].view else -1
        cams.append(Camera.look_at(Path(name).stem, [x, 0, 1], [x, y, 0], size, size, 90))
    save_cameras(root / "cameras.json", cams)
    save_json(root / "manifest.json", {"stage": "capture", "status": "done", "config": cfg})
    xyz = rng.uniform([-0.6, -1.5, -0.2], [0.6, 1.5, 0.2], (160, 3)).astype(np.float32)
    save_npz(root / "points.npz", xyz=xyz, rgb=rng.random(xyz.shape).astype(np.float32))
    return index


def ordered_index() -> views.ViewIndex:
    layout = ViewLayout(size=32)
    source = views.ViewSource(
        width=128,
        height=64,
        frame_count=480,
        decoder="fixture",
        export_sha256="a" * 64,
        original_sha256="b" * 64,
        note="test",
        target_frames=120,
        min_sharpness=0.0,
    )
    frames = {
        f"p{s:06d}_v{v:02d}.jpg": views.Frame(
            panorama=f"p{s:06d}",
            view=v,
            yaw_deg=yaw,
            pitch_deg=pitch,
            masked_frac=0.0,
            sha256="c" * 64,
            mask_sha256="f" * 64,
        )
        for s in range(120)
        for v, (yaw, pitch) in enumerate(layout.angles())
    }
    return views.ViewIndex(
        schema="world2.views/1",
        projection="equirectangular",
        source=source,
        layout=layout,
        mask=MaskSettings(nadir_deg=0),
        intrinsics=views.Intrinsics.for_layout(layout),
        frames=frames,
        panoramas=[views.Panorama(frame_index=4 * s, status="retained") for s in range(120)],
        skipped={},
    )
