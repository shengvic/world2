"""Proxy metric scale from one clip's camera height (S4 §6.1 `proxy.camera_height_clip`, ruling 32)."""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2 import stages
from world2.common.budget import TimeBudget
from world2.common.camera import load_cameras
from world2.common.io import load_json, save_json
from world2.common.paths import Workspace
from world2.proxy.metric_scale import clip_camera_heights, metric_scale_height

# three clips at chest (1.4 m), above the head (2.1 m) and below the knee (0.4 m), of unequal length so the
# median over every camera (1.745 m) is none of the three
HEIGHTS = {
    "a0": 1.39,
    "a1": 1.40,
    "a2": 1.41,
    "b0": 2.08,
    "b1": 2.09,
    "b2": 2.10,
    "b3": 2.11,
    "b4": 2.12,
    "c0": 0.39,
    "c1": 0.41,
}
CLIPS: list[dict[str, Any]] = [
    {"name": "IMG_1622.MOV", "names": ["a0", "a1", "a2", "a9"]},  # a9: a frame COLMAP did not register
    {"name": "IMG_1624.MOV", "names": ["b0", "b1", "b2", "b3", "b4"]},
    {"name": "IMG_1625.MOV", "names": ["c0", "c1"]},
]


def test_unset_is_all_camera_median() -> None:
    zs = np.array(list(HEIGHTS.values()))
    want = float(np.median(zs))
    assert metric_scale_height(HEIGHTS, None, None) == want
    assert metric_scale_height(HEIGHTS, CLIPS, None) == want
    # bit for bit, whatever the order of the cameras
    shuffled = dict(reversed(list(HEIGHTS.items())))
    assert metric_scale_height(shuffled, CLIPS, None) == want


def test_clip_median() -> None:
    assert metric_scale_height(HEIGHTS, CLIPS, "IMG_1622.MOV") == pytest.approx(1.40)
    assert metric_scale_height(HEIGHTS, CLIPS, "IMG_1624.MOV") == pytest.approx(2.10)
    assert metric_scale_height(HEIGHTS, CLIPS, "IMG_1625.MOV") == pytest.approx(0.40)
    assert metric_scale_height(HEIGHTS, CLIPS, None) == pytest.approx(1.745)


def test_unknown_clip_and_missing_clips_raise() -> None:
    with pytest.raises(ValueError, match="camera_height_clip"):
        metric_scale_height(HEIGHTS, None, "IMG_1622.MOV")
    with pytest.raises(ValueError, match="camera_height_clip"):
        metric_scale_height(HEIGHTS, [], "IMG_1622.MOV")
    with pytest.raises(ValueError, match=re.escape("IMG_1622.MOV, IMG_1624.MOV, IMG_1625.MOV")):
        metric_scale_height(HEIGHTS, CLIPS, "IMG_9999.MOV")
    lost = [*CLIPS, {"name": "IMG_1626.MOV", "names": ["z0", "z1"]}]
    with pytest.raises(ValueError, match=re.escape("IMG_1626.MOV")):
        metric_scale_height(HEIGHTS, lost, "IMG_1626.MOV")


def test_clip_heights_rows() -> None:
    rows = clip_camera_heights(HEIGHTS, [*CLIPS, {"name": "IMG_1626.MOV", "names": ["z0"]}])
    assert [r["name"] for r in rows] == ["IMG_1622.MOV", "IMG_1624.MOV", "IMG_1625.MOV", "IMG_1626.MOV"]
    assert rows[0] == {
        "name": "IMG_1622.MOV",
        "n_cameras": 3,
        "median_height_m": pytest.approx(1.40),
        "min_height_m": pytest.approx(1.39),
        "max_height_m": pytest.approx(1.41),
    }
    assert rows[1]["n_cameras"] == 5 and rows[1]["min_height_m"] == pytest.approx(2.08)
    assert rows[2]["median_height_m"] == pytest.approx(0.40) and rows[2]["max_height_m"] == pytest.approx(0.41)
    assert rows[3] == {
        "name": "IMG_1626.MOV",
        "n_cameras": 0,
        "median_height_m": None,
        "min_height_m": None,
        "max_height_m": None,
    }
    assert all(isinstance(r["median_height_m"], float) for r in rows[:3])


# --- stage_proxy -------------------------------------------------------------------------------------------------

PROXY_CFG: dict[str, Any] = {
    "segmenter": "synthetic",
    "refine": False,
    "n_render_views": 1,
    "renderer": "cpu",
    "align": "floor",
    "layout": "open",
    "metric_scale": "camera_height",
    "camera_height_m": 1.0,
}


def _proxy(ws: Workspace, **cfg: Any) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    metrics = stages.run("proxy", "simroom", {**PROXY_CFG, **cfg}, ws, TimeBudget.unlimited())
    out = ws.artifacts / "proxy" / "simroom"
    program = load_json(out / "scene_program.json")
    return np.array(program["world_T_recon"]), metrics, load_json(out / "manifest.json")


@pytest.mark.slow
def test_proxy_scale_follows_named_clip(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    # eight ring views at 1.5 m and four corner views at 2.2 m: the all-camera median is about the ring's height
    source = {"kind": "simroom", "spacing": 0.25, "image_w": 32, "image_h": 24, "n_ring": 8, "n_corner": 4}
    stages.run("capture", "simroom", {"source": source, "renderer": "cpu"}, ws, TimeBudget.unlimited())
    stages.run(
        "recon",
        "simroom",
        {"backend": "cpu", "max_steps": 1, "checkpoint_every": 1, "init": "gt", "sh_degree": 0, "max_val_views": 1},
        ws,
        TimeBudget.unlimited(),
    )
    cap = ws.artifacts / "capture" / "simroom"
    cams = load_cameras(cap / "cameras.json")
    pos = {c.name: c.position for c in cams}
    meta_path = cap / "frames" / "meta.json"
    meta = load_json(meta_path)
    assert "clips" not in meta
    T_plain, m_plain, man_plain = _proxy(ws)
    assert "clip_heights" not in man_plain.get("diagnostics", {})

    clips = [
        {"name": "ring.MOV", "names": [n for n in pos if n.startswith("ring_")]},
        {"name": "corner.MOV", "names": [n for n in pos if n.startswith("corner_")]},
    ]
    save_json(meta_path, {**meta, "clips": clips})
    # without the key the clips change nothing in the world frame
    T_unset, _, man_unset = _proxy(ws)
    np.testing.assert_array_equal(T_unset, T_plain)
    assert [r["name"] for r in man_unset["diagnostics"]["clip_heights"]] == ["ring.MOV", "corner.MOV"]

    T_clip, m_clip, man_clip = _proxy(ws, camera_height_clip="corner.MOV")

    def world_z(T: np.ndarray, names: Sequence[str]) -> np.ndarray:
        return np.array([(T[:3, :3] @ pos[n] + T[:3, 3])[2] for n in names])

    # unset, the median over every camera sits at camera_height_m; with the key, the scale divides
    # camera_height_m by the named clip's median height above the fitted floor
    s_plain, s_clip = m_plain["metric_scale"], m_clip["metric_scale"]
    assert float(np.median(world_z(T_plain, list(pos)))) == pytest.approx(1.0, rel=1e-9)
    corner_h = float(np.median(world_z(T_plain, clips[1]["names"]))) / s_plain
    ring_h = float(np.median(world_z(T_plain, clips[0]["names"]))) / s_plain
    assert corner_h > ring_h + 0.5
    assert s_clip == pytest.approx(1.0 / corner_h, rel=1e-6)
    rows = man_clip["diagnostics"]["clip_heights"]
    assert len(rows) == 2 and [r["n_cameras"] for r in rows] == [8, 4]
    # heights after scaling: the named clip sits at camera_height_m
    assert rows[1]["median_height_m"] == pytest.approx(1.0, abs=1e-4)
    assert rows[0]["median_height_m"] == pytest.approx(ring_h * s_clip, abs=1e-4)
    assert rows[0]["median_height_m"] == round(rows[0]["median_height_m"], 4)
    assert float(np.median(world_z(T_clip, clips[1]["names"]))) == pytest.approx(1.0, rel=1e-6)

    with pytest.raises(ValueError, match=re.escape("ring.MOV, corner.MOV")):
        _proxy(ws, camera_height_clip="IMG_1622.MOV")
