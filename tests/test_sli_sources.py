"""Shared capture registry (``sli_sources``): scan, verify, ingest records, and the capture stage hook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from world2.capture import sli_sources as sli

CAM01 = "sources/sli-data/DCIM/Camera01"
EXPORT = "sources/Insta360Export/ExportfromInsta360Studio"


def _write(root: Path, rel: str, data: bytes) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "6.SLI"
    _write(root, f"{CAM01}/VID_20260819_104807_00_001.mp4", b"aaa")
    _write(root, f"{CAM01}/._VID_20260819_104807_00_001.mp4", b"\x00\x05\x16")
    _write(root, f"{CAM01}/LRV_20260819_104807_01_001.lrv", b"p")
    _write(root, "sources/sli-data/360dataAug19/temp_video_1.MP4", b"bbbb")
    _write(root, f"{EXPORT}/Jewel.mp4", b"cc")
    _write(root, f"{EXPORT}/Jewel.gpx", b"g")
    _write(root, "products/wldex/dotdemo/run1/source/VID_20260819_104807_00_001.mp4", b"aaa")
    _write(root, "products/wldex/dotdemo/run1/other.mp4", b"zzz")
    return root


def test_scan_registers_raw_captures_only(data_root: Path) -> None:
    reg = sli.scan(data_root)
    assert [c["id"] for c in reg["captures"]] == ["Jewel", "VID_20260819_104807_00_001", "temp_video_1"]
    vid = next(c for c in reg["captures"] if c["id"].startswith("VID"))
    assert vid["path"] == f"{CAM01}/VID_20260819_104807_00_001.mp4"
    assert vid["bytes"] == 3 and vid["sha256"] == hashlib.sha256(b"aaa").hexdigest()
    assert vid["format"] == "mp4" and vid["recorded"] == "2026-08-19"
    assert vid["companions"] == [f"{CAM01}/LRV_20260819_104807_01_001.lrv"]
    assert vid["copies"] == ["products/wldex/dotdemo/run1/source/VID_20260819_104807_00_001.mp4"]
    assert json.loads(sli.registry_path(data_root).read_text()) == reg


def test_scan_handles_upper_case_and_gpx(data_root: Path) -> None:
    reg = sli.scan(data_root)
    by_id = {c["id"]: c for c in reg["captures"]}
    assert by_id["temp_video_1"]["format"] == "mp4" and by_id["temp_video_1"]["recorded"] is None
    assert by_id["Jewel"]["companions"] == [f"{EXPORT}/Jewel.gpx"]


def test_scan_is_idempotent_and_keeps_notes(data_root: Path) -> None:
    first = sli.scan(data_root)
    first["captures"][0]["notes"] = "kept"
    sli.registry_path(data_root).write_text(json.dumps(first))
    second = sli.scan(data_root)
    assert second["captures"][0]["notes"] == "kept"
    assert sli.scan(data_root) == second


def test_stem_collision_gets_hash_suffix(data_root: Path) -> None:
    _write(data_root, "sources/sli-data/DCIM/Camera02/Jewel.mp4", b"different")
    ids = [c["id"] for c in sli.scan(data_root)["captures"]]
    assert "Jewel" in ids and f"Jewel-{hashlib.sha256(b'different').hexdigest()[:8]}" in ids


def test_resolve_and_verify(data_root: Path) -> None:
    sli.scan(data_root)
    p = sli.resolve(data_root, "temp_video_1")
    assert p.read_bytes() == b"bbbb"
    with pytest.raises(KeyError):
        sli.resolve(data_root, "nope")
    assert sli.verify(data_root) == []
    p.write_bytes(b"bbbbb")
    assert sli.verify(data_root) == [{"id": "temp_video_1", "problem": "size-changed"}]
    p.write_bytes(b"xxxx")
    assert sli.verify(data_root) == []
    assert sli.verify(data_root, full=True) == [{"id": "temp_video_1", "problem": "hash-changed"}]
    p.unlink()
    assert sli.verify(data_root) == [{"id": "temp_video_1", "problem": "missing"}]
    with pytest.raises(FileNotFoundError):
        sli.resolve(data_root, "temp_video_1")


def test_record_appends_to_the_products_own_file(data_root: Path) -> None:
    sli.scan(data_root)
    a = sli.record(
        data_root, "world2", "Jewel", run="artifacts/capture/jewel/manifest.json", outputs="artifacts/capture/jewel"
    )
    b = sli.record(data_root, "wldex", "Jewel", run="r2", outputs="o2", status="failed")
    assert a["capture_sha256"] == hashlib.sha256(b"cc").hexdigest() and a["schema_version"] == 1
    assert [r["ingest_id"] for r in sli.read_ingests(data_root, "world2")] == [a["ingest_id"]]
    assert [r["status"] for r in sli.read_ingests(data_root, "wldex")] == ["failed"]
    assert a["ingest_id"] != b["ingest_id"]
    assert sli.ingests_path(data_root, "world2") == data_root / "products/world2/ingests.jsonl"


def test_record_refuses_unknown_missing_or_changed(data_root: Path) -> None:
    sli.scan(data_root)
    with pytest.raises(KeyError):
        sli.record(data_root, "world2", "nope", run="r", outputs="o")
    p = sli.resolve(data_root, "Jewel")
    p.write_bytes(b"ccc")
    with pytest.raises(ValueError, match="Jewel"):
        sli.record(data_root, "world2", "Jewel", run="r", outputs="o")
    p.write_bytes(b"xx")  # same size, different content: refused unless the caller opts out of hashing
    with pytest.raises(ValueError, match="Jewel"):
        sli.record(data_root, "world2", "Jewel", run="r", outputs="o")
    assert sli.read_ingests(data_root, "world2") == []
    sli.record(data_root, "world2", "Jewel", run="r", outputs="o", check_hash=False)
    assert len(sli.read_ingests(data_root, "world2")) == 1
    p.unlink()
    with pytest.raises(FileNotFoundError):
        sli.record(data_root, "world2", "Jewel", run="r", outputs="o")


def test_backfill_from_copies_is_idempotent(data_root: Path) -> None:
    _write(data_root, "sources/sli-data/foundry-fixtures/2026-11-10/control/control.insv", b"bbbb")
    sli.scan(data_root)
    assert sli.backfill(data_root) == 2 and sli.backfill(data_root) == 0
    w = sli.read_ingests(data_root, "wldex")
    assert [(r["capture_id"], r["status"], r["outputs"]) for r in w] == [
        (
            "VID_20260819_104807_00_001",
            "backfilled-from-copy",
            "products/wldex/dotdemo/run1/source/VID_20260819_104807_00_001.mp4",
        )
    ]
    assert sli.read_ingests(data_root, "spatial-data-foundry")[0]["capture_id"] == "temp_video_1"


def test_report_lists_usage_unused_and_problems(data_root: Path) -> None:
    sli.scan(data_root)
    sli.backfill(data_root)
    rep = sli.report(data_root)
    assert rep["unused"] == ["Jewel", "temp_video_1"] and rep["problems"] == []
    used = next(c for c in rep["captures"] if c["id"] == "VID_20260819_104807_00_001")
    assert [i["product"] for i in used["ingests"]] == ["wldex"]


def test_cli_round_trip(data_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = ["--root", str(data_root)]
    assert sli.main([*root, "scan"]) == 0
    assert len(sli.read_ingests(data_root, "wldex")) == 1  # scan backfills
    rec = [*root, "record", "--product", "world2", "--capture", "Jewel", "--run", "r", "--outputs", "o"]
    assert sli.main([*rec, "--param", "max_side=1024"]) == 0
    assert sli.read_ingests(data_root, "world2")[0]["params"] == {"max_side": "1024"}
    assert sli.main([*root, "record", "--product", "world2", "--capture", "nope", "--run", "r", "--outputs", "o"]) == 2
    capsys.readouterr()
    assert sli.main([*root, "report"]) == 0
    out = capsys.readouterr().out
    assert "Jewel" in out and "world2" in out
    (data_root / EXPORT / "Jewel.mp4").unlink()
    assert sli.main([*root, "verify"]) == 1
    assert sli.main([*root, "report"]) == 1
    assert sli.main(["--root", str(data_root / "absent"), "scan"]) == 2


def test_torn_last_line_is_reported_and_does_not_swallow_the_next_record(data_root: Path) -> None:
    sli.scan(data_root)
    path = sli.ingests_path(data_root, "world2")
    path.parent.mkdir(parents=True)
    path.write_text('{"ingest_id": "world2-x", "capture_', encoding="utf-8")  # a write cut short, no newline
    rec = sli.record(data_root, "world2", "Jewel", run="r", outputs="o")
    bad: list[str] = []
    assert [r["ingest_id"] for r in sli.read_ingests(data_root, "world2", bad)] == [rec["ingest_id"]]
    assert bad == ["products/world2/ingests.jsonl:1"]
    with pytest.raises(ValueError, match=r"ingests\.jsonl:1"):
        sli.read_ingests(data_root, "world2")
    rep = sli.report(data_root)
    assert {"id": "products/world2/ingests.jsonl:1", "problem": "unreadable-record"} in rep["problems"]
    assert sli.main(["--root", str(data_root), "report"]) == 1


def test_corrupt_registry_error_names_the_file(data_root: Path) -> None:
    sli.scan(data_root)
    sli.registry_path(data_root).write_text('{"schema_version": 1, "capt', encoding="utf-8")
    with pytest.raises(ValueError, match=r"captures\.json"):
        sli.load_registry(data_root)
    sli.registry_path(data_root).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"captures\.json"):
        sli.load_registry(data_root)
    assert sli.main(["--root", str(data_root), "verify"]) == 2


def test_report_flags_records_that_no_longer_match_the_registry(data_root: Path) -> None:
    sli.scan(data_root)
    rec = sli.record(data_root, "world2", "Jewel", run="r", outputs="o")
    reg = json.loads(sli.registry_path(data_root).read_text())
    reg["captures"] = [c for c in reg["captures"] if c["id"] != "Jewel"]
    sli.registry_path(data_root).write_text(json.dumps(reg))
    problems = sli.report(data_root)["problems"]  # the entry was removed: the record is an orphan
    assert [p for p in problems if p["id"] == "Jewel"] == [
        {"id": "Jewel", "problem": f"record {rec['ingest_id']} names an unregistered capture"}
    ]
    (data_root / EXPORT / "Jewel.mp4").write_bytes(b"new content")
    sli.scan(data_root, find_copies=False)  # the replaced file takes the same id with a new hash
    problems = sli.report(data_root)["problems"]
    assert [p for p in problems if p["id"] == "Jewel"] == [
        {"id": "Jewel", "problem": f"record {rec['ingest_id']} was made from different content"}
    ]


def test_cli_refuses_to_guess_a_root_that_is_not_a_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLI_DATA_ROOT", raising=False)
    assert sli.main(["verify"]) == 2  # the repo copy sits under src/world2, which has no sources/ folder


# ---- world2 capture stage -------------------------------------------------------------------


def _run_capture_stage(ws_root: Path, scene: str, source: dict[str, object]) -> dict[str, object]:
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.stages import StageContext, stage_capture

    return stage_capture(StageContext("capture", scene, {"source": source}, Workspace(ws_root), TimeBudget(60)))


def test_ingest_skips_appledouble_sidecars(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    from world2.capture.ingest import ingest

    src = tmp_path / "photos"
    src.mkdir()
    (src / "._a.jpg").write_bytes(b"\x00\x05\x16\x07")
    cv2.imwrite(str(src / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    assert ingest(src, tmp_path / "frames")["names"] == ["00000"]


def _clip_source(data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """A real 4-frame ``clip.mp4`` registered on the data root, plus a capture-stage source that names it."""
    import cv2
    import numpy as np

    from world2.common.camera import Camera, save_cameras

    clip = data_root / CAM01 / "clip.mp4"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
    rng = np.random.default_rng(0)
    for _ in range(4):
        vw.write(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
    vw.release()
    sli.scan(data_root)
    cams = tmp_path / "cameras.json"
    save_cameras(cams, [Camera(n, 32, 24, 30.0, 30.0, 16.0, 12.0, np.eye(3), np.zeros(3)) for n in ("00000", "00001")])
    monkeypatch.setenv("SLI_DATA_ROOT", str(data_root))
    return {
        "kind": "video",
        "capture": "clip",
        "target_frames": 2,
        "pose_source": "cameras_json",
        "cameras_json": str(cams),
    }


def test_capture_source_from_id(data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _clip_source(data_root, tmp_path, monkeypatch)

    metrics = _run_capture_stage(tmp_path / "ws", "demo", src)

    rec = sli.read_ingests(data_root, "world2")
    assert len(rec) == 1 and rec[0]["capture_id"] == "clip" and rec[0]["status"] == "ok"
    assert rec[0]["params"]["scene"] == "demo" and rec[0]["params"]["target_frames"] == 2
    assert rec[0]["outputs"].endswith("artifacts/capture/demo") and rec[0]["run"].endswith("demo/manifest.json")
    assert metrics["capture_id"] == "clip" and metrics["ingest_id"] == rec[0]["ingest_id"]
    assert metrics["n_frames"] == 2


def test_capture_id_without_root_fails_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLI_DATA_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="SLI_DATA_ROOT"):
        _run_capture_stage(tmp_path / "ws", "demo", {"kind": "video", "capture": "clip"})
    assert not (tmp_path / "ws/artifacts/capture/demo/frames").exists()


def test_capture_id_with_unmounted_root_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLI_DATA_ROOT", str(tmp_path / "not-mounted"))
    with pytest.raises(RuntimeError, match="not-mounted"):
        _run_capture_stage(tmp_path / "ws", "demo", {"kind": "video", "capture": "clip"})


def test_capture_id_and_path_together_are_rejected(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLI_DATA_ROOT", str(data_root))
    with pytest.raises(ValueError, match="capture"):
        _run_capture_stage(tmp_path / "ws", "demo", {"kind": "video", "capture": "clip", "path": "x.mp4"})


def test_changed_capture_is_refused_before_any_frame_is_written(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _clip_source(data_root, tmp_path, monkeypatch)
    clip = data_root / CAM01 / "clip.mp4"
    clip.write_bytes(bytes(clip.stat().st_size))  # same size, different content
    with pytest.raises(ValueError, match="clip"):
        _run_capture_stage(tmp_path / "ws", "demo", src)
    assert not (tmp_path / "ws/artifacts/capture/demo/frames").exists()
    assert sli.read_ingests(data_root, "world2") == []


def test_insv_capture_is_refused_with_a_clear_message(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(data_root, f"{CAM01}/VID_20261009_111325_00_017.insv", b"dual fisheye")
    sli.scan(data_root)
    monkeypatch.setenv("SLI_DATA_ROOT", str(data_root))
    with pytest.raises(ValueError, match=r"VID_20261009_111325_00_017.*insv"):
        _run_capture_stage(tmp_path / "ws", "demo", {"kind": "video", "capture": "VID_20261009_111325_00_017"})
    assert not (tmp_path / "ws/artifacts/capture/demo/frames").exists()


def test_rerun_supersedes_the_earlier_record(data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _clip_source(data_root, tmp_path, monkeypatch)
    _run_capture_stage(tmp_path / "ws", "demo", src)
    _run_capture_stage(tmp_path / "ws", "demo", src)
    _run_capture_stage(tmp_path / "ws", "other", src)  # a different output: not a re-run
    first, second, other = sli.read_ingests(data_root, "world2")
    assert first["supersedes"] is None and second["supersedes"] == first["ingest_id"] and other["supersedes"] is None
    assert sli.report(data_root)["superseded"] == [first["ingest_id"]]


def test_record_failure_does_not_fail_a_finished_stage(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _clip_source(data_root, tmp_path, monkeypatch)
    sli.ingests_path(data_root, "world2").mkdir(parents=True)  # the record cannot be appended
    metrics = _run_capture_stage(tmp_path / "ws", "demo", src)
    assert metrics["n_frames"] == 2 and metrics["capture_id"] == "clip"
    assert metrics["ingest_id"] is None and "ingests.jsonl" in str(metrics["ingest_error"])


def test_stage_with_no_frames_is_recorded_as_failed(
    data_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _clip_source(data_root, tmp_path, monkeypatch)
    _write(data_root, f"{CAM01}/broken.mp4", b"not a video")
    sli.scan(data_root)
    from world2.capture.settings import CaptureRejected

    with pytest.raises(CaptureRejected, match=r"broken[.]mp4"):
        _run_capture_stage(tmp_path / "ws", "demo", {**src, "capture": "broken"})
    assert not (tmp_path / "ws/artifacts/capture/demo/frames").exists()
    (rec,) = sli.read_ingests(data_root, "world2")
    assert rec["status"] == "failed" and rec["params"]["n_frames"] == 0
