"""The resume key of ``reloc_real`` (S4 §6.7): what a checkpoint was made on, and why one is not used.

Pure helpers of ``world2.eval.relocalize_real`` on tiny arrays: no render, no stage (the stage cases are in
``test_relocalize_real.py``, beside the stage fixtures)."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2.common.camera import Camera
from world2.eval import relocalize_real as rr
from world2.eval.relocalize_real import RealRelocConfig

DEFAULTS = {"downscale": 1.0, "max_image_side": 1024}


def _cam(name: str, x: float = 0.0) -> Camera:
    return Camera(name=name, w=4, h=3, fx=5.0, fy=5.0, cx=2.0, cy=1.5, R=np.eye(3), t=np.array([x, 0.0, 1.0]))


def _frames() -> list[tuple[str, np.ndarray, Camera]]:
    rng = np.random.default_rng(0)
    return [(n, rng.random((3, 4, 3), dtype=np.float32), _cam(n, x)) for n, x in (("a", 0.0), ("b", 0.5))]


def _inputs(tmp_path: Path, frames: list[tuple[str, np.ndarray, Camera]] | None = None) -> dict[str, Any]:
    (tmp_path / "splats.pt").write_bytes(b"splat bytes")
    (tmp_path / "scene_program.json").write_text('{"world_T_recon": "identity"}')
    return rr.input_fingerprint(frames or _frames(), tmp_path / "splats.pt", tmp_path / "scene_program.json")


def _key(inputs: dict[str, Any], **settings: Any) -> dict[str, Any]:
    base = {"recon": {**DEFAULTS, "source": rr.SOURCE_MANIFEST}, "max_frames": 40, "n_held_out": 2,
            "frame_indices": [0, 1]}  # fmt: skip
    return rr.progress_key(
        "simroom", {"kind": "cpu", "eps2d": 0.3}, rr.record_config(RealRelocConfig()), {**base, **settings}, inputs
    )


def _row(name: str, **over: Any) -> dict[str, Any]:
    return {"name": name, "position_m": 0.01, "rotation_deg": 0.5, "start_position_m": 0.2,
            "start_rotation_deg": 8.0, "n_renders": 30, **over}  # fmt: skip


def _checkpoint(key: dict[str, Any], names: tuple[str, ...] = ("a",)) -> dict[str, Any]:
    frames = {str(i): {"name": n, "rows": {arm: _row(n) for arm in rr.ARMS}} for i, n in enumerate(names)}
    return {"key": copy.deepcopy(key), "frames": frames}


# --- fingerprints ---------------------------------------------------------------------------------------------------


def test_frame_fingerprint_holds_hashes_not_pixels() -> None:
    name, image, cam = _frames()[0]
    fp = rr.frame_fingerprint(name, image, cam)
    assert set(fp) == {"name", "image_sha256", "image_dtype", "image_shape", "camera_sha256"}
    assert fp["image_shape"] == [3, 4, 3] and fp["image_dtype"] == "<f4"
    assert len(fp["image_sha256"]) == len(fp["camera_sha256"]) == 64
    assert fp == json.loads(json.dumps(fp))  # JSON as it is


def test_image_hash_sees_value_dtype_and_shape() -> None:
    _, image, _ = _frames()[0]
    h = rr.array_sha256(image)
    assert rr.array_sha256(image.copy()) == h
    changed = image.copy()
    changed[0, 0, 0] += 1e-6
    assert rr.array_sha256(changed) != h
    assert rr.array_sha256(image.astype(np.float64)) != h
    assert rr.array_sha256(image.reshape(4, 3, 3)) != h  # same bytes, other shape
    assert rr.array_sha256(np.asfortranarray(image)) == h  # memory order is not content


@pytest.mark.parametrize(
    "change",
    [{"fx": 5.001}, {"cy": 1.4}, {"w": 5}, {"h": 4}, {"t": np.array([0.0, 0.0, 1.001])},
     {"R": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])}, {"name": "c"}],
)  # fmt: skip
def test_camera_hash_sees_every_field(change: dict[str, Any]) -> None:
    cam = _cam("a")
    assert rr.camera_sha256(replace(cam, **change)) != rr.camera_sha256(cam)


def test_input_fingerprint_streams_the_proxy_files(tmp_path: Path) -> None:
    import hashlib

    fp = _inputs(tmp_path)
    assert fp["splats_sha256"] == hashlib.sha256(b"splat bytes").hexdigest()
    assert fp["scene_program_sha256"] == hashlib.sha256(b'{"world_T_recon": "identity"}').hexdigest()
    assert [f["name"] for f in fp["frames"]] == ["a", "b"]


def test_renderer_settings_take_scalar_attributes_it_has() -> None:
    class R:
        eps2d, near, max_elements, device = 0.3, 0.01, 10**6, "cpu"

    assert rr.renderer_settings(R()) == {"eps2d": 0.3, "near": 0.01}
    assert rr.renderer_settings(object()) == {}


# --- the key and why a checkpoint is not used ---------------------------------------------------------------------


def test_progress_key_fields(tmp_path: Path) -> None:
    key = _key(_inputs(tmp_path))
    assert list(key) == ["schema", "scene", "renderer", "config", "settings", "frames", "inputs"]
    assert key["schema"] == rr.PROGRESS_SCHEMA == "world2.real-reloc-progress/2"
    assert key["frames"] == ["a", "b"] and key == json.loads(json.dumps(key))
    assert key["settings"]["recon"]["source"] == rr.SOURCE_MANIFEST and key["settings"]["frame_indices"] == [0, 1]


def test_an_equal_key_and_good_rows_are_used(tmp_path: Path) -> None:
    key = _key(_inputs(tmp_path))
    assert rr.checkpoint_problem(_checkpoint(key), key) is None
    assert rr.checkpoint_problem(_checkpoint(key, ("a", "b")), key) is None
    assert rr.checkpoint_problem({"key": key, "frames": {}}, key) is None  # nothing done yet


def _changed_image(tmp_path: Path) -> dict[str, Any]:
    frames = _frames()
    image = frames[1][1].copy()
    image[1, 2, 0] = 0.123
    frames[1] = (frames[1][0], image, frames[1][2])
    return _inputs(tmp_path, frames)


def _changed_camera(tmp_path: Path) -> dict[str, Any]:
    frames = _frames()
    frames[0] = (frames[0][0], frames[0][1], replace(frames[0][2], fx=5.5))
    return _inputs(tmp_path, frames)


def _changed_file(name: str) -> Any:
    def change(tmp_path: Path) -> dict[str, Any]:
        _inputs(tmp_path)
        (tmp_path / name).write_bytes((tmp_path / name).read_bytes() + b" ")
        return rr.input_fingerprint(_frames(), tmp_path / "splats.pt", tmp_path / "scene_program.json")

    return change


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (_changed_image, "inputs.frames[1: b].image_sha256"),
        (_changed_camera, "inputs.frames[0: a].camera_sha256"),
        (_changed_file("splats.pt"), "inputs.splats_sha256"),
        (_changed_file("scene_program.json"), "inputs.scene_program_sha256"),
    ],
)
def test_a_checkpoint_of_other_inputs_is_not_used(tmp_path: Path, change: Any, field: str) -> None:
    old = _key(_inputs(tmp_path))
    new = _key(change(tmp_path))
    problem = rr.checkpoint_problem(_checkpoint(old), new)
    assert problem == f"made on other inputs or settings: {field}"


@pytest.mark.parametrize(
    ("settings", "field"),
    [
        ({"max_frames": 20}, "settings.max_frames"),
        ({"n_held_out": 3}, "settings.n_held_out"),
        ({"frame_indices": [0, 2]}, "settings.frame_indices[1]"),
        ({"recon": {"downscale": 1.0, "max_image_side": 512, "source": rr.SOURCE_MANIFEST}},
         "settings.recon.max_image_side"),
        ({"recon": {**DEFAULTS, "source": rr.SOURCE_REPOSITORY}}, "settings.recon.source"),
    ],
)  # fmt: skip
def test_a_checkpoint_of_other_settings_is_not_used(tmp_path: Path, settings: dict[str, Any], field: str) -> None:
    inputs = _inputs(tmp_path)
    problem = rr.checkpoint_problem(_checkpoint(_key(inputs)), _key(inputs, **settings))
    assert problem == f"made on other inputs or settings: {field}"


def test_renderer_and_record_config_are_in_the_key(tmp_path: Path) -> None:
    inputs = _key(_inputs(tmp_path))["inputs"]
    old = _key(inputs)
    settings = dict(old["settings"])
    other_renderer = rr.progress_key("simroom", {"kind": "cpu", "eps2d": 0.2}, old["config"], settings, inputs)
    assert rr.checkpoint_problem(_checkpoint(old), other_renderer) == "made on other inputs or settings: renderer.eps2d"
    seeded = rr.progress_key("simroom", old["renderer"], rr.record_config(RealRelocConfig(seed=1)), settings, inputs)
    assert rr.checkpoint_problem(_checkpoint(old), seeded) == "made on other inputs or settings: config.seed"


def test_the_reason_names_fields_never_values(tmp_path: Path) -> None:
    old = _key(_inputs(tmp_path))
    new = _key(_changed_image(tmp_path), max_frames=3, n_held_out=5, frame_indices=[1, 0])
    problem = rr.checkpoint_problem(_checkpoint(old), new)
    assert problem is not None and problem.endswith("(and 2 more)")
    assert problem.count(",") == 2  # the first three fields
    for value in (old["inputs"]["frames"][1]["image_sha256"], new["inputs"]["frames"][1]["image_sha256"], "0.123"):
        assert value not in problem


def test_a_legacy_checkpoint_is_not_used(tmp_path: Path) -> None:
    key = _key(_inputs(tmp_path))
    legacy = {"key": {"schema": "world2.real-reloc-progress/1", "scene": "simroom", "renderer": "cpu",
                      "frames": ["a", "b"], "config": key["config"]}, "frames": _checkpoint(key)["frames"]}  # fmt: skip
    problem = rr.checkpoint_problem(legacy, key)
    assert problem is not None and problem.startswith("legacy schema world2.real-reloc-progress/1")
    assert rr.checkpoint_problem({**legacy, "key": {**legacy["key"], "schema": "x/9"}}, key) == (
        "schema 'x/9', not world2.real-reloc-progress/2"
    )


@pytest.mark.parametrize(
    ("prev", "reason"),
    [
        ([1, 2], "not a checkpoint (no JSON object)"),
        ({"frames": {}}, "no key"),
        ({"key": "x", "frames": {}}, "no key"),
    ],
)
def test_a_checkpoint_without_a_key_is_not_used(tmp_path: Path, prev: Any, reason: str) -> None:
    assert rr.checkpoint_problem(prev, _key(_inputs(tmp_path))) == reason


def _corrupt(cp: dict[str, Any], how: str) -> None:
    rows = cp["frames"]["0"]["rows"]
    if how == "frames_list":
        cp["frames"] = [cp["frames"]["0"]]
    elif how == "no_frames":
        del cp["frames"]
    elif how == "index_word":
        cp["frames"]["first"] = cp["frames"].pop("0")
    elif how == "index_padded":
        cp["frames"]["00"] = cp["frames"].pop("0")
    elif how == "index_out_of_range":
        cp["frames"]["2"] = cp["frames"].pop("0")
    elif how == "other_name":
        cp["frames"]["0"]["name"] = "b"
    elif how == "no_rows":
        del cp["frames"]["0"]["rows"]
    elif how == "missing_arm":
        del rows["control_rendered"]
    elif how == "row_name":
        rows["real"]["name"] = "b"
    elif how == "string_number":
        rows["real"]["position_m"] = "0.01"
    elif how == "missing_number":
        del rows["control_no_offset"]["start_rotation_deg"]
    elif how == "negative":
        rows["real"]["rotation_deg"] = -1.0
    elif how == "bool":
        rows["real"]["position_m"] = True
    elif how == "nan":
        rows["real"]["position_m"] = float("nan")
    elif how == "float_renders":
        rows["real"]["n_renders"] = 3.5
    elif how == "row_list":
        rows["real"] = [0.01, 0.5]


@pytest.mark.parametrize(
    "how",
    ["frames_list", "no_frames", "index_word", "index_padded", "index_out_of_range", "other_name", "no_rows",
     "missing_arm", "row_name", "string_number", "missing_number", "negative", "bool", "nan", "float_renders",
     "row_list"],
)  # fmt: skip
def test_a_malformed_frames_block_is_not_used(tmp_path: Path, how: str) -> None:
    key = _key(_inputs(tmp_path))
    cp = _checkpoint(key)
    _corrupt(cp, how)
    problem = rr.checkpoint_problem(cp, key)
    assert problem is not None and problem.startswith("malformed frames block: "), problem


def test_load_checkpoint_reads_only_and_survives_a_truncated_file(tmp_path: Path) -> None:
    key = _key(_inputs(tmp_path))
    path = tmp_path / "real-reloc.progress.json"
    text = json.dumps(_checkpoint(key, ("a", "b")))
    path.write_text(text)
    frames, problem = rr.load_checkpoint(path, key)
    assert problem is None and sorted(frames) == ["0", "1"]
    path.write_text(text[: len(text) // 2])
    assert rr.load_checkpoint(path, key) == ({}, "unreadable (JSONDecodeError)")
    path.write_bytes(b"\xff\xfe\x00")
    assert rr.load_checkpoint(path, key) == ({}, "unreadable (UnicodeDecodeError)")
    assert rr.load_checkpoint(tmp_path / "missing.json", key) == ({}, "unreadable (FileNotFoundError)")
    assert path.read_bytes() == b"\xff\xfe\x00"  # left as it was


# --- effective recon settings --------------------------------------------------------------------------------------


def _manifest(config: dict[str, Any], commit: str = "c1") -> dict[str, Any]:
    return {"stage": "recon", "status": "done", "commit": commit, "config": config}


def test_recon_settings_come_from_the_producing_manifest() -> None:
    got, warnings = rr.effective_recon_settings(
        _manifest({"downscale": 1.0, "max_image_side": 512}), {"max_image_side": 1024}, DEFAULTS
    )
    assert got == {"downscale": 1.0, "max_image_side": 512, "source": rr.SOURCE_MANIFEST, "recon_commit": "c1",
                   "recon_status": "done", "repository": {"downscale": 1.0, "max_image_side": 1024},
                   "differs_from_repository": ["max_image_side"]}  # fmt: skip
    assert len(warnings) == 1 and "max_image_side 512" in warnings[0] and "max_image_side 1024" in warnings[0]
    same, quiet = rr.effective_recon_settings(_manifest({"max_image_side": 1024}), {}, DEFAULTS)
    assert same["source"] == rr.SOURCE_MANIFEST and "repository" not in same and quiet == []


def test_recon_settings_fall_back_to_the_repository_with_a_warning() -> None:
    got, warnings = rr.effective_recon_settings(None, {"downscale": 2, "max_image_side": None}, DEFAULTS)
    assert got == {"downscale": 2.0, "max_image_side": None, "source": rr.SOURCE_REPOSITORY}
    assert len(warnings) == 1 and "no producing recon artifact" in warnings[0]
    for bad in ({}, {"config": None}, {"config": {"downscale": "two"}}, {"config": {"max_image_side": 10.5}}):
        got, warnings = rr.effective_recon_settings(bad, {}, DEFAULTS)
        assert got["source"] == "repository config (recon manifest states no settings)", bad
        assert got["max_image_side"] == 1024 and len(warnings) == 1
    with pytest.raises(ValueError, match="repository"):
        rr.effective_recon_settings(None, {"downscale": 0}, DEFAULTS)


def test_recon_settings_note_a_proxy_made_from_another_recon() -> None:
    proxy = {"inputs": [{"stage": "capture", "commit": "c0"}, {"stage": "recon", "commit": "c0"}]}
    got, warnings = rr.effective_recon_settings(_manifest({}, commit="c1"), {}, DEFAULTS, proxy_manifest=proxy)
    assert got["proxy_recon_commit"] == "c0" and len(warnings) == 1 and "c0" in warnings[0]
    same, quiet = rr.effective_recon_settings(_manifest({}, commit="c0"), {}, DEFAULTS, proxy_manifest=proxy)
    assert "proxy_recon_commit" not in same and quiet == []
    empty, quiet = rr.effective_recon_settings(_manifest({}), {}, DEFAULTS, proxy_manifest={"inputs": []})
    assert "proxy_recon_commit" not in empty and quiet == []
