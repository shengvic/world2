"""``world2 viewer corners``: the expected box-corner pixels of the S5-A9 check (ruling 20).

Each program box, at the recorded object pose, goes through that frame's recorded camera with ``Camera.project``.
Five distinct frames are picked, each with at least one in-image corner in front of the camera; every corner left
out is listed with its reason.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from world2.cli import app
from world2.common.camera import Camera
from world2.common.io import load_json
from world2.common.paths import Workspace
from world2.proxy.program import Pose, SceneProgram
from world2.sim.rollout import Rollout
from world2.viewer.bundle import export_bundle
from world2.viewer.corners import (
    REASONS,
    CornersError,
    UnknownRolloutError,
    corners_report,
    frame_corners,
    select_frames,
)
from world2.viewer.tracks import rollout_to_track
from world2.viewer.workspace import make_simroom_workspace

SCENE = "simroom"
OFFSET_5CM = np.array([0.05, 0.0, 0.0])


@pytest.fixture(scope="module")
def bundle_dir(viewer_ws: Workspace, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return export_bundle(SCENE, viewer_ws, tmp_path_factory.mktemp("corners") / "bundle", data_only=True)


def _first_rollout(bundle: Path) -> tuple[str, dict[str, Any]]:
    entry = load_json(bundle / "bundle.json")["rollouts"][0]
    return entry["name"], load_json(bundle / entry["file"])


def _recorded(program: SceneProgram, track: dict[str, Any], k: int) -> SceneProgram:
    """The program with every tracked object moved to its recorded pose at frame k."""
    poses = {int(i): track["obj_pose"][k][j] for j, i in enumerate(track["object_ids"])}
    objects = [
        o.model_copy(update={"pose": Pose(pos=poses[o.id][:3], quat=poses[o.id][3:])}) if o.id in poses else o
        for o in program.objects
    ]
    return program.model_copy(update={"objects": objects})


def test_frame0_corners_equal_camera_project(bundle_dir: Path) -> None:
    program = SceneProgram.load(bundle_dir / "program.json")
    _, track = _first_rollout(bundle_dir)
    compared, excluded = frame_corners(program, track, 0)
    got = {(c["id"], c["k"]): c for c in compared}
    assert compared, "frame 0 compares no corner"
    cam = Camera.from_dict(track["cameras"][0])
    n = 0
    for obj in _recorded(program, track, 0).objects:
        uv, z = cam.project(obj.corners())
        for k in range(8):
            if (obj.id, k) in got:
                assert got[(obj.id, k)]["px"] == pytest.approx(uv[k].tolist(), abs=1e-9)
                assert got[(obj.id, k)]["depth"] == pytest.approx(float(z[k]), abs=1e-9)
                n += 1
    assert n == len(compared)
    assert n + len(excluded) == 8 * len(program.objects)


def test_report_has_five_distinct_frames_each_with_a_corner(bundle_dir: Path, tmp_path: Path) -> None:
    name, _ = _first_rollout(bundle_dir)
    out = tmp_path / "corners.json"
    r = CliRunner().invoke(
        app, ["viewer", "corners", "--bundle", str(bundle_dir), "--rollout", name, "--frames", "5", "--out", str(out)]
    )
    assert r.exit_code == 0, r.output
    rep = load_json(out)
    frames = [f["frame"] for f in rep["frames"]]
    assert len(frames) == 5 and len(set(frames)) == 5 and frames == sorted(frames)
    for f in rep["frames"]:
        assert len(f["corners"]) >= 1
        for c in f["corners"]:
            assert c["depth"] > 0
            assert 0 <= c["px"][0] < f["camera"]["w"] and 0 <= c["px"][1] < f["camera"]["h"]
    assert rep == corners_report(bundle_dir, name, 5)


def test_excluded_corners_are_listed_with_reasons(bundle_dir: Path) -> None:
    program = SceneProgram.load(bundle_dir / "program.json")
    name, track = _first_rollout(bundle_dir)
    rep = corners_report(bundle_dir, name, 5)
    assert set(REASONS) == {"behind_camera", "outside_image"}
    for f in rep["frames"]:
        cam = Camera.from_dict(track["cameras"][f["frame"]])
        ex = [e for e in rep["excluded"] if e["frame"] == f["frame"]]
        assert len(ex) + len(f["corners"]) == 8 * len(program.objects)
        corners = {o.id: cam.project(o.corners()) for o in _recorded(program, track, f["frame"]).objects}
        for e in ex:
            assert set(e) == {"frame", "id", "k", "reason"}
            uv, z = corners[e["id"]]
            if e["reason"] == "behind_camera":
                assert z[e["k"]] <= 0
            else:
                assert e["reason"] == "outside_image"
                assert z[e["k"]] > 0 and not cam.in_image(uv[e["k"] : e["k"] + 1])[0]


def test_fewer_than_five_frames_exits_1(bundle_dir: Path, tmp_path: Path) -> None:
    short = tmp_path / "bundle"
    shutil.copytree(bundle_dir, short)
    name, track = _first_rollout(short)
    for key in ("t", "obj_pose", "robot_base", "action", "blocked", "cameras"):
        track[key] = track[key][:3]
    (short / f"tracks/{name}.json").write_text(json.dumps(track), encoding="utf-8")
    out = tmp_path / "corners.json"
    r = CliRunner().invoke(
        app, ["viewer", "corners", "--bundle", str(short), "--rollout", name, "--frames", "5", "--out", str(out)]
    )
    assert r.exit_code == 1, r.output
    assert "5" in r.output and "3" in r.output
    assert not out.exists()


def test_corner_fault_is_detectable(tmp_path: Path) -> None:
    """At 320 × 240 the offset-5cm fault moves some compared corner of the five frames by >= 4 px (twice 2 px)."""
    ws = make_simroom_workspace(tmp_path / "ws", n_rollouts=1, image_w=320, image_h=240)
    program = SceneProgram.load(ws.artifacts / "proxy" / SCENE / "scene_program.json")
    track = rollout_to_track(Rollout.load(ws.artifacts / "rollouts" / SCENE / "rollouts" / "r00000"))
    frames = select_frames(program, track, 5)
    assert len(set(frames)) == 5
    worst = 0.0
    for f in frames:
        cam = Camera.from_dict(track["cameras"][f])
        compared, _ = frame_corners(program, track, f)
        assert compared
        moved = {o.id: o.corners() + OFFSET_5CM for o in _recorded(program, track, f).objects}
        for c in compared:
            uv, _ = cam.project(moved[c["id"]][c["k"] : c["k"] + 1])
            worst = max(worst, float(np.hypot(*(uv[0] - np.asarray(c["px"])))))
    print(f"offset-5cm fault: largest compared-corner shift {worst:.2f} px over frames {frames}")
    assert worst >= 4.0


def test_unknown_rollout_is_a_typed_error_and_exits_2(bundle_dir: Path, tmp_path: Path) -> None:
    assert issubclass(UnknownRolloutError, CornersError)
    with pytest.raises(UnknownRolloutError, match="nope"):
        corners_report(bundle_dir, "nope", 5)
    out = tmp_path / "corners.json"
    r = CliRunner().invoke(
        app, ["viewer", "corners", "--bundle", str(bundle_dir), "--rollout", "nope", "--out", str(out)]
    )
    assert r.exit_code == 2 and "refused:" in r.output
    assert not out.exists()


def test_a_rollout_name_with_the_old_marker_text_still_exits_by_type(bundle_dir: Path, tmp_path: Path) -> None:
    """The exit code follows the exception type, not its wording: too few frames exits 1 whatever the text says."""
    name, _ = _first_rollout(bundle_dir)
    out = tmp_path / "corners.json"
    r = CliRunner().invoke(
        app,
        ["viewer", "corners", "--bundle", str(bundle_dir), "--rollout", name, "--frames", "100000", "--out", str(out)],
    )
    assert r.exit_code == 1, r.output


@pytest.mark.parametrize("missing", ["bundle.json", "program.json"])
def test_a_missing_bundle_file_is_a_clean_refusal(bundle_dir: Path, tmp_path: Path, missing: str) -> None:
    broken = tmp_path / "bundle"
    shutil.copytree(bundle_dir, broken)
    (broken / missing).unlink()
    name, _ = _first_rollout(bundle_dir)
    r = CliRunner().invoke(
        app, ["viewer", "corners", "--bundle", str(broken), "--rollout", name, "--out", str(tmp_path / "c.json")]
    )
    assert r.exit_code != 0
    assert isinstance(r.exception, SystemExit), repr(r.exception)
    assert "refused:" in r.output and missing in r.output
