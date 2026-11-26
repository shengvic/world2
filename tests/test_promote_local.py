"""Promote a capture made on this machine to a private Kaggle dataset (S4 §9, ruling 31).

The upload (`dataset_version`) and the kernel pull (`output`) are monkeypatched: nothing reaches the network.
"""

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from world2.common.io import save_json
from world2.kaggle import cli as kcli

CAPTURE_FILES = ("manifest.json", "cameras.json", "frames/images/00000.jpg")
EXCLUDED_FILES = ("colmap/database.db", "frames/distorted/00000.jpg")


def _stage_folder(d: Path, stage: str = "capture", scene: str = "living_room", **manifest: Any) -> Path:
    save_json(d / "manifest.json", {"stage": stage, "scene": scene, "status": "done", "config": {}, **manifest})
    save_json(d / "cameras.json", [])
    for rel in ("frames/images/00000.jpg", *EXCLUDED_FILES):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(b"\xff\xd8 not a real image")
    return d


def _tree(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


@pytest.fixture
def uploads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Run in tmp_path (the staging folder is out/kaggle/promote/<name>); record each upload, never pull."""
    monkeypatch.chdir(tmp_path)
    calls: list[dict[str, Any]] = []

    def fake_version(folder: Path, slug: str, title: str, message: str, user: str | None = None) -> None:
        calls.append({"folder": folder, "slug": slug, "message": message, "user": user, "tree": _tree(folder)})

    def no_output(*args: Any, **kwargs: Any) -> Path:
        raise AssertionError("a local promote may not pull a kernel output")

    monkeypatch.setattr(kcli, "dataset_version", fake_version)
    monkeypatch.setattr(kcli, "output", no_output)
    monkeypatch.setattr(kcli, "_kaggle", no_output)
    return calls


def test_from_dir_stages_without_excluded(uploads: list[dict[str, Any]], tmp_path: Path) -> None:
    src = _stage_folder(tmp_path / "artifacts" / "capture" / "living_room")
    kcli.promote("capture", "living_room", "tester", dataset="world2-capture-living-room", from_dir=src)
    assert len(uploads) == 1
    up = uploads[0]
    assert up["slug"] == "world2-capture-living-room" and up["user"] == "tester"
    assert up["message"].startswith("capture/living_room ")
    assert up["folder"] == Path("out") / "kaggle" / "promote" / "world2-capture-living-room"
    assert up["tree"] == sorted(f"artifacts/capture/living_room/{f}" for f in CAPTURE_FILES)
    # the source folder is left as it was
    assert _tree(src) == sorted([*CAPTURE_FILES, *EXCLUDED_FILES])


def test_exclusion_list() -> None:
    assert kcli.PROMOTE_EXCLUDE == ("colmap/database.db", "frames/distorted/")


@pytest.mark.parametrize(
    ("field", "manifest"),
    [
        ("scene", {"scene": "garden"}),
        ("stage", {"stage": "recon"}),
        ("status", {"status": "failed"}),
    ],
)
def test_from_dir_rejects_wrong_manifest(
    uploads: list[dict[str, Any]], tmp_path: Path, field: str, manifest: dict[str, str]
) -> None:
    src = _stage_folder(tmp_path / "cap", **manifest)
    with pytest.raises(ValueError, match=rf"{field} '{manifest[field]}' \(expected"):
        kcli.promote("capture", "living_room", "tester", dataset="world2-capture-living-room", from_dir=src)
    assert uploads == []
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match=r"manifest\.json"):
        kcli.promote("capture", "living_room", "tester", dataset="world2-capture-living-room", from_dir=empty)
    assert uploads == []


@pytest.mark.parametrize("where", ["manifest.json", "colmap/notes.txt", "frames/meta.yaml"])
def test_from_dir_rejects_home_path(uploads: list[dict[str, Any]], tmp_path: Path, where: str) -> None:
    src = _stage_folder(tmp_path / "cap")
    clip = str(Path.home() / "clips" / "IMG_1622.MOV")
    if where == "manifest.json":
        _stage_folder(src, config={"source": {"kind": "video", "path": clip}})
    else:
        (src / where).parent.mkdir(parents=True, exist_ok=True)
        (src / where).write_text(f"source: {clip}\n")
    with pytest.raises(ValueError, match=where.replace(".", r"\.")):
        kcli.promote("capture", "living_room", "tester", dataset="world2-capture-living-room", from_dir=src)
    assert uploads == []


def test_from_dir_skips_home_path_in_excluded_and_binary_files(uploads: list[dict[str, Any]], tmp_path: Path) -> None:
    src = _stage_folder(tmp_path / "cap")
    home = str(Path.home()).encode()
    (src / "frames" / "distorted" / "notes.txt").write_bytes(home)  # excluded, never staged
    (src / "frames" / "images" / "00001.jpg").write_bytes(home)  # not a text file
    kcli.promote("capture", "living_room", "tester", dataset="world2-capture-living-room", from_dir=src)
    assert len(uploads) == 1 and "artifacts/capture/living_room/frames/images/00001.jpg" in uploads[0]["tree"]


def test_promote_without_from_dir_unchanged(
    uploads: list[dict[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulled = tmp_path / "pulled"
    _stage_folder(pulled / "artifacts" / "capture" / "simroom", scene="simroom")
    (pulled / "run.log").write_text("log\n")
    (pulled / "wheels").mkdir()
    (pulled / "wheels" / "w.whl").write_bytes(b"wheel")
    pulls: list[tuple[Any, ...]] = []

    def fake_output(*args: Any) -> Path:
        pulls.append(args)
        return pulled

    monkeypatch.setattr(kcli, "output", fake_output)
    stage_files = sorted([*CAPTURE_FILES, *EXCLUDED_FILES])
    # artifacts layout: the stage folder, nothing excluded
    kcli.promote("capture", "simroom", "tester", "-v2")
    assert pulls == [("capture", "simroom", "tester", "-v2")]
    assert uploads[-1]["slug"] == "world2-artifacts-capture"
    assert uploads[-1]["folder"] == Path("out") / "kaggle" / "promote" / "world2-artifacts-capture"
    assert uploads[-1]["tree"] == [f"artifacts/capture/simroom/{f}" for f in stage_files]
    # --flat: the stage folder at the dataset root
    kcli.promote("capture", "simroom", "tester", dataset="world2-flat", flat=True)
    assert uploads[-1]["tree"] == stage_files
    # --subdir: one folder of the output
    kcli.promote("capture", "simroom", "tester", dataset="world2-wheels", subdir="wheels")
    assert uploads[-1]["slug"] == "world2-wheels" and uploads[-1]["tree"] == ["w.whl"]
    # an output without the artifacts layout is published whole
    (pulled / "artifacts").rename(tmp_path / "moved")
    kcli.promote("capture", "simroom", "tester")
    assert uploads[-1]["tree"] == ["artifacts/capture/simroom/run.log", "artifacts/capture/simroom/wheels/w.whl"]
    assert len(uploads) == 4 and all(u["message"].startswith("capture/simroom ") for u in uploads)


def test_cli_passes_from_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.cli import app

    seen: list[tuple[Any, ...]] = []

    def fake_promote(*args: Any, **kwargs: Any) -> None:
        seen.append((*args, kwargs))

    monkeypatch.setattr(kcli, "promote", fake_promote)
    argv = ["kaggle", "promote", "--stage", "capture", "--scene", "living_room", "--user", "tester"]
    argv += ["--dataset", "world2-capture-living-room", "--from-dir", "artifacts/capture/living_room"]
    res = CliRunner().invoke(app, argv)
    assert res.exit_code == 0, res.output
    assert seen == [
        (
            "capture",
            "living_room",
            "tester",
            "",
            "world2-capture-living-room",
            None,
            False,
            False,
            {"from_dir": Path("artifacts/capture/living_room")},
        )
    ]
