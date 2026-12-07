"""An upright (portrait) capture through the CPU chain (S4 §6.5, ruling 36): a phone held upright gives frames
taller than wide, and no stage may swap width and height on the way."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2 import stages
from world2.capture.synthetic import SIMROOM_OBJECTS
from world2.common.budget import TimeBudget
from world2.common.camera import load_cameras
from world2.common.io import load_json, load_npz, read_image, read_mp4
from world2.common.paths import Workspace
from world2.proxy.segment import load_masks

W, H = 48, 64  # upright: 64 high, 48 wide
VOCAB = {
    "bed": ["bed"],
    "desk": ["desk"],
    "chair": ["chair"],
    "cabinet": ["cabinet"],
    "table": ["table"],
    "sofa": ["sofa"],
    "trash_bin": ["trash bin"],
    "box": ["cardboard box"],
    "other": ["object"],
}


def _upright(shape: tuple[int, ...]) -> bool:
    return tuple(shape[:2]) == (H, W)


@pytest.mark.slow
def test_upright_capture_runs_the_cpu_chain(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    ws = Workspace(tmp_path / "ws")
    colours = {
        {"trash_bin": "trash bin", "box": "cardboard box"}.get(cls, cls): list(col)
        for _n, cls, _s, _xy, _yaw, _m, col, _mass in SIMROOM_OBJECTS
    }
    chain: dict[str, dict[str, Any]] = {
        "capture": {
            "source": {"kind": "simroom", "spacing": 0.25, "image_w": W, "image_h": H, "n_ring": 8, "n_corner": 0},
            "renderer": "cpu",
        },
        "recon": {
            "backend": "cpu",
            "max_steps": 3,
            "checkpoint_every": 3,
            "init": "gt",
            "sh_degree": 0,
            "max_val_views": 2,
        },
        "proxy": {"segmenter": "synthetic", "refine": False, "n_render_views": 2, "renderer": "cpu"},
        "name_objects": {
            "scorer": "colour",
            "colours": colours,
            "vocabulary": VOCAB,
            "n_views": 3,
            "min_confidence": 0.3,
        },
        "rollouts": {
            "fps": 2,
            "duration_s": 1.0,
            "image_w": W,
            "image_h": H,
            "renderer": "cpu",
            "modes": ["rgb", "depth", "proxy", "seg"],
            "n_rollouts": 2,
            "cameras": ["follow", "first"],
        },
    }
    with caplog.at_level(logging.WARNING):
        for stage, cfg in chain.items():
            stages.run(stage, "simroom", cfg, ws, TimeBudget.unlimited())
            assert load_json(ws.stage_dir(stage, "simroom") / "manifest.json")["status"] == "done", stage
    # name_objects warns when a view and its masks differ in size
    assert not [r for r in caplog.records if "its masks" in r.getMessage()]

    cap = ws.stage_dir("capture", "simroom")
    cams = load_cameras(cap / "cameras.json")
    assert len(cams) == 8 and all((c.w, c.h) == (W, H) for c in cams)
    assert all(c.cx < c.cy for c in cams)  # the principal point sits in the middle of an upright frame
    images = sorted((cap / "frames" / "images").iterdir())
    assert len(images) == 8 and all(_upright(read_image(p).shape) for p in images)

    val = sorted((ws.stage_dir("recon", "simroom") / "val_renders").glob("*.png"))
    assert val and all(_upright(read_image(p).shape) for p in val)

    prox = ws.stage_dir("proxy", "simroom")
    renders = sorted((prox / "renders").glob("*.png"))
    assert len(renders) == 4 and all(_upright(read_image(p).shape) for p in renders)
    views = load_masks(prox / "masks.npz")
    assert len(views) == 8 and all(_upright(v.labels.shape) for v in views)

    named = load_json(ws.stage_dir("name_objects", "simroom") / "manifest.json")["metrics"]
    assert named["n_views"] == 8 and named["n_named"] >= 1

    rollouts = sorted((ws.stage_dir("rollouts", "simroom") / "rollouts").glob("r*"))
    assert len(rollouts) == 2
    for r in rollouts:
        rgb, proxy = read_mp4(r / "rgb.mp4"), read_mp4(r / "proxy.mp4")
        depth, seg = load_npz(r / "depth.npz")["depth"], load_npz(r / "seg.npz")["seg"]
        assert len(rgb) == len(depth) == len(seg) == 2
        for frames in (rgb, proxy, depth, seg):
            assert all(_upright(np.asarray(f).shape) for f in frames)
        assert all((c.w, c.h) == (W, H) and c.cx < c.cy for c in load_cameras(r / "cameras.json"))
