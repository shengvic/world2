"""S6-A2/A3. Direct geometric agreement, deterministic bytes and parent identity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from s6_fixtures import direct_camera, psnr, room_sphere
from typer.testing import CliRunner

from world2.capture.panorama import MaskSettings, ViewLayout, cut_views
from world2.capture.settings import CaptureRejected
from world2.capture.synthetic_clip import write_clip
from world2.capture.views import export_views, read_views, write_views
from world2.cli import app
from world2.common.io import sha256_file


@pytest.mark.slow
def test_direct_view_agreement() -> None:
    """Measure the complete uncompressed image, including seams and the floor."""
    views = list(cut_views(room_sphere(), ViewLayout()))
    expected = [(i * 45, 0) for i in range(8)] + [(i * 90, -45) for i in range(4)]
    assert len(views) == 12
    assert [(v.yaw_deg, v.pitch_deg) for v in views] == expected
    scores = []
    for v, (yaw, pitch) in zip(views, expected, strict=True):
        assert v.image.shape == (960, 960, 3) and v.image.dtype == np.uint8
        assert v.fx == pytest.approx(480) and v.fy == pytest.approx(480)
        assert (v.cx, v.cy) == (480, 480) and v.distortion == 0
        direct = direct_camera(yaw, pitch)
        scores.append(psnr(v.image, direct))
        assert psnr(v.image[:, ::-1], direct) < 30  # asymmetric controls in all 12 directions
    print("SimRoom PSNR by view", [round(s, 4) for s in scores])
    assert min(scores) >= 35, scores


def test_wrap_longitude_but_clamp_poles() -> None:
    # A centre pixel at yaw 180° straddles the two outer columns. The pole must not sample its opposite.
    image = np.zeros((32, 64, 3), np.uint8)
    image[:, 0] = 200
    image[:, -1] = 100
    image[-1] = (50, 0, 250)
    image[0] = (0, 200, 0)
    layout = ViewLayout.model_validate(
        {
            "size": 65,
            "rings": [{"pitch_deg": 0, "count": 2}, {"pitch_deg": -90, "count": 1}, {"pitch_deg": 90, "count": 1}],
        }
    )
    front, seam, down, up = cut_views(image, layout)
    np.testing.assert_array_equal(front.image[32, 32], 0)
    np.testing.assert_allclose(seam.image[32, 32], 150, atol=1)
    np.testing.assert_array_equal(down.image[32, 32], [50, 0, 250])
    np.testing.assert_array_equal(up.image[32, 32], [0, 200, 0])


def test_area_filter_suppresses_high_frequency_aliasing() -> None:
    image = np.zeros((1024, 2048, 3), np.uint8)
    image[:, ::2] = 255
    layout = ViewLayout.model_validate({"size": 32, "rings": [{"pitch_deg": 0, "count": 1}]})
    (view,) = cut_views(image, layout)
    assert abs(view.image.mean() - 127.5) < 1 and view.image.std() < 3


def test_mask_angles_and_nondefault_intrinsics() -> None:
    image = np.full((60, 120, 3), 120, np.uint8)
    layout = ViewLayout(size=61, fov_deg=60)
    mask = MaskSettings(nadir_deg=35, operator_yaw_deg=(179, 40), yaw_stable=True)
    views = list(cut_views(image, layout, mask))
    assert views[0].fx == pytest.approx(30.5 / np.tan(np.pi / 6))
    assert views[0].masked_frac == 0
    assert not views[4].valid[30, 30] and views[4].valid[30, 0] and views[4].valid[30, -1]
    assert views[8].valid[0, 30] and not views[8].valid[-1, 30]
    for v in views:
        assert v.valid.dtype == np.bool_ and v.valid.shape == (61, 61)
        assert v.masked_frac == pytest.approx(1.0 - v.valid.mean())


def _source(clip: Path) -> dict[str, Any]:
    return {
        "kind": "video",
        "path": str(clip),
        "projection": "auto",
        "provenance": {
            "projection": "equirectangular",
            "export_sha256": sha256_file(clip),
            "original_sha256": "a" * 64,
            "note": "Synthetic stitched export, fixed orientation",
        },
        "target_frames": 4,
        "min_sharpness": 20.0,
        "views": {"size": 32},
        "mask": {"nadir_deg": 35, "operator_yaw_deg": [180, 100], "yaw_stable": True, "skip_view_above": 0.5},
    }


@pytest.fixture
def source(tmp_path: Path) -> dict[str, Any]:
    rng = np.random.default_rng(37)
    frames = [rng.integers(0, 256, (64, 128, 3), dtype=np.uint8) for _ in range(8)]
    frames[2][:] = 110
    return _source(write_clip(tmp_path / "fixture.mp4", frames, 4))


def _files(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


def test_repeatable_export(source: dict[str, Any], tmp_path: Path) -> None:
    cfg = {"source": source}
    one, two = tmp_path / "one", tmp_path / "two"
    index = export_views(cfg, one)
    other = export_views(cfg, two)
    assert index.frames and index == other and list(index.frames) == list(other.frames)
    assert (one / "views.json").read_bytes() == (two / "views.json").read_bytes()
    assert _files(one) == _files(two)
    assert not list(one.rglob("cameras.json")) and not list(one.rglob("*.mp4"))
    index_path = one / "views.json"
    assert read_views(index_path, export=Path(source["path"])) == index
    write_views(index, tmp_path / "copy.json")
    assert index_path.read_bytes() == (tmp_path / "copy.json").read_bytes()
    raw = json.loads(index_path.read_text())
    assert raw["schema"] == "world2.views/1" and raw["projection"] == "equirectangular"
    assert source["path"] not in index_path.read_text()
    assert raw["source"]["decoder"] and raw["source"]["original_sha256"] == "a" * 64
    assert raw["source"]["export_sha256"] == source["provenance"]["export_sha256"]
    assert [p["frame_index"] for p in raw["panoramas"]] == [0, 2, 4, 6]
    assert [p["status"] for p in raw["panoramas"]] == ["retained", "blurred", "retained", "retained"]
    assert "p000000_v04.jpg" in index.skipped and "p000001_v00.jpg" in index.skipped
    assert "p000002_v00.jpg" in index.frames and len(index.frames) + len(index.skipped) == 48
    assert raw["intrinsics"]["fx"] == pytest.approx(16) and raw["intrinsics"]["distortion"] == 0
    for name, f in index.frames.items():
        path = one / "frames/images" / name
        mask = one / "frames/masks" / Path(name).with_suffix(".png")
        pixels = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        assert set(np.unique(pixels)) <= {0, 255} and pixels.shape == (32, 32)
        assert f.masked_frac == pytest.approx(float((pixels == 0).mean()))
        assert sha256_file(path) == f.sha256 and sha256_file(mask) == f.mask_sha256
    for name in index.skipped:
        assert not (one / "frames/images" / name).exists()
    clip = Path(source["path"])
    clip.write_bytes(clip.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="export"):
        read_views(index_path, export=clip)
    with pytest.raises(CaptureRejected, match="SHA-256"):
        export_views(cfg, tmp_path / "stale")
    assert not (tmp_path / "stale").exists()


def test_sample_number_is_not_the_parent_frame(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 256, (24, 48, 3), dtype=np.uint8)
    frames = [np.zeros_like(noise)] * 484
    frames[4] = frames[480] = noise

    def record(name: str) -> Any:
        src = _source(write_clip(tmp_path / (name + ".mp4"), frames, 8))
        src.update(
            target_frames=121, views={"size": 12, "rings": [{"pitch_deg": 0, "count": 2}]}, mask={"nadir_deg": 0}
        )
        return export_views({"source": src}, tmp_path / name)

    index = record("a")
    first, second = "p000120_v00.jpg", "p000120_v01.jpg"
    assert index.group(first) == index.group(second) == (index.source.export_sha256, 480)
    assert index.split(first) == index.split(second) == "val"
    assert index.split("p000001_v00.jpg") == "train"
    frames[480] = 255 - noise
    assert record("b").group(first) != index.group(first)


def test_every_view_masked_is_recorded(source: dict[str, Any], tmp_path: Path) -> None:
    source["mask"] = {"operator_yaw_deg": [0, 360], "yaw_stable": True, "skip_view_above": 0.5}
    out = tmp_path / "all-masked"
    index = export_views({"source": source}, out)
    assert not index.frames and len(index.skipped) == 48
    assert [p.status for p in index.panoramas] == ["masked", "blurred", "masked", "masked"]
    assert read_views(out / "views.json", export=Path(source["path"])) == index


@pytest.mark.parametrize(
    "problem",
    [
        "schema",
        "unexpected",
        "name",
        "yaw",
        "missing",
        "duplicate",
        "alias",
        "focal",
        "out_of_range",
        "missing_mask",
        "crop_bytes",
        "missing_group",
        "order",
    ],
)
def test_manifest_rejects_inconsistent_evidence(source: dict[str, Any], tmp_path: Path, problem: str) -> None:
    out = tmp_path / "export"
    export_views({"source": source}, out)
    path = out / "views.json"
    data = json.loads(path.read_text())
    name = next(iter(data["frames"]))
    row = data["frames"][name]
    if problem == "schema":
        data["schema"] = "world2.views/2"
    if problem == "unexpected":
        data["accepted"] = True
    if problem == "name":
        data["frames"]["../renamed.jpg"] = data["frames"].pop(name)
    if problem == "yaw":
        row["yaw_deg"] += 1
    if problem == "missing":
        data["frames"].pop(name)
    if problem == "duplicate":
        data["skipped"][name] = next(iter(data["skipped"].values()))
    if problem == "alias":
        data["panoramas"][2]["frame_index"] = 0
    if problem == "focal":
        data["intrinsics"]["fx"] += 0.1
    if problem == "out_of_range":
        row["masked_frac"] = 1.2
    if problem == "missing_mask":
        (out / "frames/masks" / Path(name).with_suffix(".png")).unlink()
    if problem == "crop_bytes":
        (out / "frames/images" / name).write_bytes(b"substitution")
    if problem == "missing_group":
        row["panorama"] = "p000009"
    if problem == "order":
        data["panoramas"].reverse()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_views(path, export=Path(source["path"]))


def test_cut_views_command_and_verify(source: dict[str, Any], tmp_path: Path) -> None:
    root, out = tmp_path / "configs", tmp_path / "export"
    (root / "scene").mkdir(parents=True)
    scene = root / "scene/s.yaml"
    scene.write_text(json.dumps({"capture": {"source": source}}))
    runner = CliRunner()
    args = ["cut-views", "--scene", "s", "--configs", str(root), "--out", str(out)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert (out / "views.json").is_file() and "panoramas" in result.output
    before = _files(out)
    check = runner.invoke(app, [*args, "--verify"])
    assert check.exit_code == 0 and "verified" in check.output
    source["views"]["size"] = 40
    scene.write_text(json.dumps({"capture": {"source": source}}))
    assert runner.invoke(app, [*args, "--verify"]).exit_code != 0
    assert runner.invoke(app, args).exit_code != 0
    assert _files(out) == before


def test_ambiguous_source_cannot_cut(source: dict[str, Any], tmp_path: Path) -> None:
    source.pop("provenance")
    with pytest.raises(CaptureRejected, match="projection"):
        export_views({"source": source}, tmp_path / "ambiguous")
    assert not (tmp_path / "ambiguous").exists()


@pytest.mark.parametrize(
    "field, bad",
    [
        ("views", {"size": 0}),
        ("views", {"size": True}),
        ("views", {"fov_deg": 180}),
        ("views", {"fov_deg": float("nan")}),
        ("views", {"rings": []}),
        ("views", {"rings": [{"pitch_deg": 91, "count": 1}]}),
        ("views", {"rings": [{"pitch_deg": 0, "count": -1}]}),
        ("views", {"rings": [{"pitch_deg": 0, "count": 1}] * 2}),
        ("views", {"size_px": 100}),
        ("mask", {"operator_yaw_deg": [10, -5]}),
        ("mask", {"nadir_deg": -1}),
        ("mask", {"skip_view_above": 1.1}),
        ("target_frames", 0),
        ("min_sharpness", -1),
    ],
)
def test_invalid_settings_do_not_leave_output(source: dict[str, Any], tmp_path: Path, field: str, bad: Any) -> None:
    source[field] = bad
    out = tmp_path / "invalid"
    with pytest.raises((CaptureRejected, ValueError)):
        export_views({"source": source}, out)
    assert not out.exists()


def test_export_without_torch(source: dict[str, Any], tmp_path: Path) -> None:
    from child_process import run_in_child

    assert (
        run_in_child(
            """
        def main(args):
            from pathlib import Path
            from world2.capture.views import export_views, read_views

            out = Path(args["out"])
            cfg = {"source": args["source"]}
            export_views(cfg, out)
            return len(read_views(out / "views.json", export=Path(args["source"]["path"])).panoramas)
        """,
            {"out": str(tmp_path / "child"), "source": source},
        )
        == 4
    )


def test_rejects_duplicate_json_keys_and_unindexed_files(source: dict[str, Any], tmp_path: Path) -> None:
    out, clip = tmp_path / "all", Path(source["path"])
    index = export_views({"source": source}, out)
    path = out / "views.json"
    text = path.read_text()
    path.write_text(text.replace("{", '{"schema":"world2.views/1",', 1))
    with pytest.raises(ValueError):
        read_views(path, export=clip)
    path.write_text(text)
    folder = out / "frames/images"
    (folder / "alias.jpg").write_bytes((folder / next(iter(index.frames))).read_bytes())
    with pytest.raises(ValueError):
        read_views(path, export=clip)


def test_cannot_export_flat_or_multiple_videos(source: dict[str, Any], tmp_path: Path) -> None:
    src = dict(source)
    src["provenance"] = {**src["provenance"], "projection": "pinhole"}
    src["projection"] = "pinhole"
    with pytest.raises(CaptureRejected, match="equirectangular"):
        export_views({"source": src}, tmp_path / "flat")
    orig = Path(source.pop("path"))
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(orig.read_bytes())
    source["paths"] = [str(orig), str(copy)]
    with pytest.raises((ValueError, CaptureRejected), match=r"single|one"):
        export_views({"source": source}, tmp_path / "multi")
    assert not (tmp_path / "flat").exists() and not (tmp_path / "multi").exists()


def test_export_interrupted_does_not_publish_partial_views(
    source: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cv2, "imencode", lambda *a, **kw: (False, None))
    out = tmp_path / "interrupted"
    with pytest.raises(OSError):
        export_views({"source": source}, out)
    assert not out.exists()


def test_verify_replays_source_even_when_replaced_hashes_match(source: dict[str, Any], tmp_path: Path) -> None:
    """Two file/hash pairs swapped between source samples still pass a file inventory check."""
    from world2.capture.views import verify_views

    cfg, out = {"source": source}, tmp_path / "swapped"
    export_views(cfg, out)
    path = out / "views.json"
    data = json.loads(path.read_text())
    original, other = "p000000_v00.jpg", "p000002_v00.jpg"
    folder = out / "frames/images"
    left, right = (folder / original).read_bytes(), (folder / other).read_bytes()
    assert left != right
    (folder / original).write_bytes(right)
    (folder / other).write_bytes(left)
    data["frames"][original]["sha256"], data["frames"][other]["sha256"] = (
        data["frames"][other]["sha256"],
        data["frames"][original]["sha256"],
    )
    path.write_text(json.dumps(data))
    before = _files(out)
    with pytest.raises(ValueError, match=r"source|replay"):
        verify_views(cfg, out)
    assert _files(out) == before


def test_mask_at_threshold_is_retained(source: dict[str, Any], tmp_path: Path) -> None:
    # Exactly three of ten columns are in this sector. 1 - (7 / 10) rounds *above* 0.3.
    source["views"] = {"size": 10, "rings": [{"pitch_deg": 0, "count": 1}]}
    source["mask"] = {"nadir_deg": 0, "operator_yaw_deg": [5, 32], "yaw_stable": True, "skip_view_above": 0.3}
    cfg = {"source": source}
    out = tmp_path / "edge"
    index = export_views(cfg, out)
    assert len(index.frames) == 3
    assert index.frames["p000000_v00.jpg"].masked_frac == 0.3
    assert read_views(out / "views.json") == index


def test_field_of_view_must_produce_finite_intrinsics() -> None:
    with pytest.raises(ValueError):
        ViewLayout(fov_deg=1e-320)


@pytest.mark.parametrize("bad", [{"kind": "video", "capture": "missing"}, ["wrong_kind"]])
def test_invalid_cli_source_uses_config_error_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: Any) -> None:
    configs = tmp_path / "configs"
    (configs / "scene").mkdir(parents=True)
    (configs / "scene/s.yaml").write_text(json.dumps({"capture": {"source": bad}}))
    monkeypatch.setenv("SLI_DATA_ROOT", str(tmp_path))
    out = tmp_path / "views"
    args = ["cut-views", "--scene", "s", "--configs", str(configs), "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, (result.output, result.exception)
    assert "cut-views s" in result.output
    assert not out.exists()


def test_single_element_clip_list_is_not_a_single_export(source: dict[str, Any], tmp_path: Path) -> None:
    source["paths"] = [source.pop("path")]
    with pytest.raises(CaptureRejected, match=r"path.*capture"):
        export_views({"source": source}, tmp_path / "list")
    assert not (tmp_path / "list").exists()


def test_nondivisible_source_never_exceeds_the_sample_target(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    frames = [rng.integers(0, 256, (64, 128, 3), dtype=np.uint8) for _ in range(7)]
    frames[1][:] = 90
    source = _source(write_clip(tmp_path / "nondivisible.mp4", frames, 3))
    index = export_views({"source": source}, tmp_path / "export")
    assert [p.frame_index for p in index.panoramas] == [0, 1, 3, 5]
    assert index.panoramas[1].status == "blurred"
    assert index.group("p000002_v00.jpg")[1] == 3
    assert len(index.frames) + len(index.skipped) == 48
    source.update(target_frames=120, views={"size": 12, "rings": [{"count": 1, "pitch_deg": 0}]})
    all_frames = export_views({"source": source}, tmp_path / "all")
    assert [p.frame_index for p in all_frames.panoramas] == list(range(7))
