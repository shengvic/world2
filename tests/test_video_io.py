"""Video and still-image writes: a call leaves a finished video or a whole folder of frames, and what stood at
the path before stays until that is in place (docs/01 §6.4)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2.common.io import read_image, sha256_file, write_image


def _hashes(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file()}


def test_a_failed_video_leaves_no_partial_file_beside_its_png_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An encoder that dies after it began the file left a cut ``rgb.mp4`` beside the PNG
    folder, and a reader that prefers the video took the cut file."""
    import imageio.v2 as iio

    from world2.common.io import write_mp4

    class Cut:
        def __init__(self, path: str) -> None:
            Path(path).write_bytes(b"a cut video")

        def append_data(self, frame: Any) -> None:
            raise OSError("the encoder died")

        def close(self) -> None:
            pass

    monkeypatch.setattr(iio, "get_writer", lambda path, **kw: Cut(path))
    out = write_mp4(tmp_path / "rgb.mp4", [np.zeros((4, 4, 3), np.uint8)] * 2, fps=4)
    assert out == tmp_path / "rgb" and sorted(p.name for p in out.iterdir()) == ["00000.png", "00001.png"]
    assert not (tmp_path / "rgb.mp4").exists()


@pytest.mark.parametrize("outcome", ["video", "frames", "failed", "failed_without_frames"])
def test_video_writer_preserves_unrelated_staging_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """A pre-existing file or backup beside the output belongs to the caller, even on a failed fallback."""
    import imageio.v2 as iio

    from world2.common import io

    video = tmp_path / "rgb.mp4"
    video.write_bytes(b"earlier video")
    (tmp_path / ".rgb.part.mp4").write_bytes(b"another video")
    for name in (".rgb.part", ".rgb.old"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "keep.txt").write_text(name)
    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    if outcome != "failed_without_frames":
        io.write_image(tmp_path / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    before = _hashes(tmp_path)

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    def no_image(path: Any, img: Any) -> None:
        raise OSError("the disk is full")

    if outcome != "video":
        monkeypatch.setattr(iio, "get_writer", no_writer)
    if outcome.startswith("failed"):
        monkeypatch.setattr(io, "write_image", no_image)
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(video, frames)
        assert _hashes(tmp_path) == before
    elif outcome == "frames":
        assert io.write_mp4(video, frames) == tmp_path / "rgb"
        assert not video.exists() and int(io.read_mp4(tmp_path / "rgb").max()) == 0
    else:
        assert io.write_mp4(video, frames) == video and len(io.read_mp4(video)) == 2
    assert {k: v for k, v in _hashes(tmp_path).items() if k.startswith(".")} == {
        k: v for k, v in before.items() if k.startswith(".")
    }


def test_a_video_that_cannot_be_written_at_all_keeps_the_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no encoder and no PNG fallback either, nothing new exists, so the
    earlier video at the path stays as it was (a caller that writes to its final path, the refiner's evaluation,
    loses nothing), and no temporary file or folder is left."""
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    def no_image(path: Any, img: Any) -> None:
        raise OSError("the disk is full")

    video = tmp_path / "rgb.mp4"
    video.write_bytes(b"an earlier video")
    monkeypatch.setattr(iio, "get_writer", no_writer)
    monkeypatch.setattr(io, "write_image", no_image)
    with pytest.raises(OSError, match="the disk is full"):
        io.write_mp4(video, [np.zeros((4, 4, 3), np.uint8)] * 2, fps=4)
    assert video.read_bytes() == b"an earlier video"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["rgb.mp4"]


def test_a_png_fallback_replaces_an_earlier_frames_folder_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fallback into a folder that already holds frames left the earlier
    frames past the new count in place, and a reader took old and new as one clip. The folder holds this call's
    frames only, the earlier video is gone once they are in place, and an encoder that only begins its file never
    touches the earlier video before that."""
    import imageio.v2 as iio

    from world2.common import io

    seen: list[bytes] = []

    class Cut:
        def __init__(self, path: str) -> None:
            Path(path).write_bytes(b"a cut video")

        def append_data(self, frame: Any) -> None:
            seen.append((tmp_path / "rgb.mp4").read_bytes())
            raise OSError("the encoder died")

        def close(self) -> None:
            pass

    video, folder = tmp_path / "rgb.mp4", tmp_path / "rgb"
    video.write_bytes(b"an earlier video")
    folder.mkdir()
    for i in range(3):
        io.write_image(folder / f"{i:05d}.png", np.full((4, 4, 3), 255, np.uint8))
    monkeypatch.setattr(iio, "get_writer", lambda path, **kw: Cut(path))
    out = io.write_mp4(video, [np.zeros((4, 4, 3), np.uint8)] * 2, fps=4)
    assert seen == [b"an earlier video"]
    assert out == folder and sorted(p.name for p in tmp_path.iterdir()) == ["rgb"]
    assert sorted(p.name for p in folder.iterdir()) == ["00000.png", "00001.png"]
    assert int(io.read_mp4(folder).max()) == 0


def test_a_video_that_the_encoder_did_not_finish_is_not_put_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer whose ``close`` returns is not proof of a video. An encoder
    that writes nothing leaves the staged file of an interrupted earlier call, and one that stops before its
    index leaves a cut file. The frames go to the PNG folder as for any failed video.

    An index box of size 0 ("to the end of the file") is not a finished
    one, and neither is a file with no ``ftyp`` or no ``mdat``. A whole video under an earlier staging name must
    stay untouched and can never supply this call's output.

    The walk must end at the file's last byte: a whole video followed by one to seven bytes of a next header is
    refused. ``no_index`` lacks
    the index alone, and a box that overruns the file after the three names is refused as one before them is."""
    import imageio.v2 as iio

    from world2.common import io

    class Silent:
        def __init__(self, path: str, body: bytes | None) -> None:
            if body is not None:
                Path(path).write_bytes(body)

        def append_data(self, frame: Any) -> None:
            pass

        def close(self) -> None:
            pass

    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    ftyp = (16).to_bytes(4, "big") + b"ftypisom" + bytes(4)
    cut = ftyp + (1 << 20).to_bytes(4, "big") + b"mdat" + bytes(32)  # the data box runs past the end, no index
    mdat, moov = (8).to_bytes(4, "big") + b"mdat", (8).to_bytes(4, "big") + b"moov"
    whole = ftyp + mdat + moov
    open_data = ftyp + bytes(4) + b"mdat" + bytes(32)  # what ffmpeg leaves when it stops: the data box never sized
    open_index = ftyp + mdat + bytes(4) + b"moov" + bytes(16)
    more = (1 << 20).to_bytes(4, "big") + b"free" + bytes(8)  # a further box that says more than the file holds
    bodies = {"stale": None, "empty": b"", "cut": cut, "bare": ftyp, "no_index": ftyp + mdat,
              "open_data": open_data, "open_index": open_index, "no_ftyp": mdat + moov, "no_data": ftyp + moov,
              "overrun_after": whole + more}  # fmt: skip
    bodies |= {f"tail_{n}": whole + ((16).to_bytes(4, "big") + b"fre")[:n] for n in range(1, 8)}
    for name, body in bodies.items():
        d = tmp_path / name
        d.mkdir()
        video = d / "rgb.mp4"
        video.write_bytes(b"an earlier video")
        (d / ".rgb.part.mp4").write_bytes(whole)  # left by an interrupted call, and a whole video by its boxes
        monkeypatch.setattr(iio, "get_writer", lambda path, body=body, **kw: Silent(path, body))
        out = io.write_mp4(video, frames, fps=4)
        assert out == d / "rgb", name
        assert sorted(q.name for q in d.iterdir()) == [".rgb.part.mp4", "rgb"], name
        assert (d / ".rgb.part.mp4").read_bytes() == whole, name
        assert sorted(q.name for q in out.iterdir()) == ["00000.png", "00001.png"], name

    wide = (1).to_bytes(4, "big") + b"mdat" + (24).to_bytes(8, "big") + bytes(8)
    long = ftyp + wide + moov
    for name, body in (("whole", whole), ("long_box", long)):
        video = tmp_path / name / "rgb.mp4"
        monkeypatch.setattr(iio, "get_writer", lambda path, body=body, **kw: Silent(path, body))
        assert io.write_mp4(video, frames, fps=4) == video and video.read_bytes() == body, name
        assert sorted(q.name for q in video.parent.iterdir()) == ["rgb.mp4"], name


def test_a_png_fallback_that_fails_keeps_the_earlier_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback moves the earlier folder aside before it puts the new one
    in place. A call that stopped between the two left the earlier frames only under the aside name, and the next
    call deleted them before it had frames of its own. The earlier folder is put back first, and a failed second
    move puts it back too."""
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    def no_image(path: Any, img: Any) -> None:
        raise OSError("the disk is full")

    def names(d: Path) -> list[str]:
        return sorted(q.name for q in d.iterdir())

    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    monkeypatch.setattr(iio, "get_writer", no_writer)

    # 1. Interrupt both publication and rollback. The only copy now belongs to the interrupted write.
    a = tmp_path / "a"
    for i in range(3):
        io.write_image(a / "rgb" / f"{i:05d}.png", np.full((4, 4, 3), 255, np.uint8))
    real = os.replace
    backups: list[Path] = []

    def interrupt(src: Any, dst: Any) -> None:
        if Path(dst) == a / "rgb":
            raise OSError("interrupted")
        if Path(src) == a / "rgb":
            backups.append(Path(dst))
        real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(io.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            io.write_mp4(a / "rgb.mp4", frames, fps=4)
    assert not (a / "rgb").exists()
    with monkeypatch.context() as m:
        m.setattr(io, "write_image", no_image)
        # A different directory at the backup path must stay there, even when the marker survived.
        backup = backups[0]
        backup.rename(tmp_path / "saved")
        backup.mkdir()
        (backup / "keep").write_text("unrelated")
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(a / "rgb.mp4", frames, fps=4)
        assert not (a / "rgb").exists() and (backup / "keep").read_text() == "unrelated"
        backup.rename(tmp_path / "other")
        (tmp_path / "saved").rename(backup)
        # A write for a different target must also leave the backup alone.
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(a / "proxy.mp4", frames, fps=4)
        assert not (a / "proxy").exists() and backup.is_dir()
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(a / "rgb.mp4", frames, fps=4)
    assert names(a) == ["rgb"] and names(a / "rgb") == ["00000.png", "00001.png", "00002.png"]
    assert int(io.read_mp4(a / "rgb").min()) == 255
    assert io.write_mp4(a / "rgb.mp4", frames, fps=4) == a / "rgb"  # and a call that works replaces them whole
    assert names(a) == ["rgb"] and names(a / "rgb") == ["00000.png", "00001.png"]

    # 2. the second move fails: the earlier folder is back, and nothing of this call is left
    b = tmp_path / "b"
    (b / "rgb").mkdir(parents=True)
    io.write_image(b / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    failed = False

    def replace(src: Any, dst: Any) -> None:
        nonlocal failed
        if Path(dst) == b / "rgb" and not failed:
            failed = True
            raise OSError("the move failed")
        real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(io.os, "replace", replace)
        with pytest.raises(OSError, match="the move failed"):
            io.write_mp4(b / "rgb.mp4", frames, fps=4)
    assert names(b) == ["rgb"] and names(b / "rgb") == ["00000.png"]
    assert int(io.read_mp4(b / "rgb").min()) == 255

    # 3. A folder with an old staging name, even one containing frames, has no proof of ownership.
    c = tmp_path / "c"
    (c / "rgb").mkdir(parents=True)
    (c / ".rgb.old").mkdir()
    io.write_image(c / ".rgb.old" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    assert io.write_mp4(c / "rgb.mp4", frames, fps=4) == c / "rgb"
    assert names(c) == [".rgb.old", "rgb"] and names(c / "rgb") == ["00000.png", "00001.png"]
    assert int(io.read_mp4(c / ".rgb.old").min()) == 255
    assert int(io.read_mp4(c / "rgb").max()) == 0


def test_video_stages_beside_the_actual_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Staging and readback must traverse the same parent when the path has a link followed by '..'."""
    import imageio.v2 as iio

    from world2.common import io

    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real / "nested", target_is_directory=True)
    dst = alias / ".." / "out" / "rgb.mp4"
    io.write_image(real / "out" / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    video = io.write_mp4(dst, frames)
    assert video == dst and len(io.read_mp4(video)) == 2

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    monkeypatch.setattr(iio, "get_writer", no_writer)
    folder = io.write_mp4(dst, frames)
    assert folder == dst.with_suffix("") and int(io.read_mp4(folder).max()) == 0
    assert [p.name for p in (real / "out").iterdir()] == ["rgb"] and not (tmp_path / "out").exists()


def test_png_fallback_does_not_discard_files_in_an_unrelated_output_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    monkeypatch.setattr(iio, "get_writer", no_writer)
    (tmp_path / "rgb").mkdir()
    (tmp_path / "rgb" / "notes.txt").write_text("keep")
    video = tmp_path / "rgb.mp4"
    video.write_bytes(b"previous clip")
    before = _hashes(tmp_path)
    with pytest.raises(FileExistsError, match="rgb"):
        io.write_mp4(video, [np.zeros((4, 4, 3), np.uint8)])
    assert _hashes(tmp_path) == before


@pytest.mark.parametrize("previous_frames", [False, True])
def test_failed_video_removal_rolls_back_png_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous_frames: bool
) -> None:
    """The fallback has not finished until readers can see the new frames in preference to the old video."""
    import imageio.v2 as iio

    from world2.common import io

    dst = tmp_path / "rgb.mp4"
    dst.write_bytes(b"previous video")
    if previous_frames:
        io.write_image(tmp_path / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    before = _hashes(tmp_path)
    unlink = Path.unlink

    def no_writer(*args: Any, **kwargs: Any) -> None:
        raise OSError("no codec")

    def fail_removal(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == dst:
            raise PermissionError("previous video cannot be removed")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(iio, "get_writer", no_writer)
    monkeypatch.setattr(Path, "unlink", fail_removal)
    with pytest.raises(PermissionError, match="previous video"):
        io.write_mp4(dst, [np.zeros((4, 4, 3), np.uint8)])
    assert (tmp_path / "rgb").exists() == previous_frames
    assert _hashes(tmp_path) == before


@pytest.mark.parametrize("marker_target", [None, "rgb", "RGB"])
def test_recovery_cannot_restore_an_obsolete_frame_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker_target: str | None
) -> None:
    """A successful swap can leave its backup behind. A later interrupted swap owns the latest prior frames."""
    import imageio.v2 as iio

    from world2.common import io

    dst, folder = tmp_path / "rgb.mp4", tmp_path / "rgb"
    remove, move, glob = shutil.rmtree, os.replace, Path.glob

    def frames(value: int) -> list[np.ndarray]:
        return [np.full((4, 4, 3), value, np.uint8)]

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OSError("unavailable")

    def leave_backup(path: Any, *args: Any, **kwargs: Any) -> None:
        if not Path(path).name.startswith(".world2-frames-"):
            remove(path, *args, **kwargs)

    def interrupt(src: Any, dest: Any) -> None:
        if Path(dest) == folder:
            raise OSError("interrupted")
        move(src, dest)

    monkeypatch.setattr(iio, "get_writer", unavailable)
    io.write_mp4(dst, frames(1))
    with monkeypatch.context() as m:
        m.setattr(shutil, "rmtree", leave_backup)
        io.write_mp4(dst, frames(2))
    assert int(io.read_mp4(folder).max()) == 2
    old = set(tmp_path.glob(".world2-frames-*"))
    assert old  # the completed swap's backup survived cleanup
    (backup,) = old
    marker = backup / "owner.json"
    if marker_target:
        # A previous process could have stopped after installing the new sequence, before retiring its marker.
        st = (backup / "previous").stat()
        io.save_json(marker, {"target": marker_target, "device": st.st_dev, "inode": st.st_ino})
    else:
        assert not marker.exists()
    same_target = bool(marker_target and (tmp_path / marker_target).is_dir())
    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError):
            io.write_mp4(dst, frames(3))
    assert marker.exists() == bool(marker_target and not same_target)

    def older_first(path: Path, pattern: str, **kwargs: Any) -> Any:
        return iter(sorted(glob(path, pattern, **kwargs), key=lambda p: p not in old))

    with monkeypatch.context() as m:
        m.setattr(Path, "glob", older_first)
        m.setattr(io, "write_image", unavailable)
        with pytest.raises(OSError):
            io.write_mp4(dst, frames(4))
    assert int(io.read_mp4(folder).max()) == 2


@pytest.mark.parametrize("other", ["rgb", "RGB"])
def test_png_recovery_preserves_ambiguous_backups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: str) -> None:
    """Older writers could leave multiple matching backups with no reliable order."""
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(*args: Any, **kwargs: Any) -> None:
        raise OSError("no codec")

    monkeypatch.setattr(iio, "get_writer", no_writer)
    (tmp_path / "rgb").mkdir()
    same_target = (tmp_path / other).is_dir()
    (tmp_path / "rgb").rmdir()
    for value, target in enumerate(("rgb", other), start=1):
        backup = tmp_path / f".world2-frames-{value}"
        old = backup / "previous"
        io.write_image(old / "00000.png", np.full((4, 4, 3), value, np.uint8))
        st = old.stat()
        io.save_json(backup / "owner.json", {"target": target, "device": st.st_dev, "inode": st.st_ino})
    before = _hashes(tmp_path)
    if not same_target:
        monkeypatch.setattr(io, "write_image", no_writer)
        with pytest.raises(OSError, match="no codec"):
            io.write_mp4(tmp_path / "rgb.mp4", [np.zeros((4, 4, 3), np.uint8)])
        assert int(io.read_mp4(tmp_path / "rgb").max()) == 1
        assert (tmp_path / ".world2-frames-2" / "owner.json").is_file()
        return
    with pytest.raises(FileExistsError, match="multiple"):
        io.write_mp4(tmp_path / "rgb.mp4", [np.zeros((4, 4, 3), np.uint8)])
    assert not (tmp_path / "rgb").exists() and _hashes(tmp_path) == before


def test_png_recovery_accepts_another_spelling_of_the_same_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single interrupted swap should recover even if the retry spells the same path differently."""
    import imageio.v2 as iio

    from world2.common import io

    folder = tmp_path / "rgb"
    alias = tmp_path / "RGB"
    frames = [np.full((4, 4, 3), 123, np.uint8)]
    move = os.replace

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OSError("unavailable")

    def interrupt(src: Any, dest: Any) -> None:
        if Path(dest).name.lower() == "rgb" and Path(dest).parent == tmp_path:
            raise OSError("interrupted")
        move(src, dest)

    monkeypatch.setattr(iio, "get_writer", unavailable)
    io.write_mp4(folder.with_suffix(".mp4"), frames)
    if not alias.is_dir():
        pytest.skip("case-sensitive filesystem")
    assert alias.samefile(folder)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            io.write_mp4(alias.with_suffix(".mp4"), [np.zeros_like(frames[0])])
    assert not folder.exists()
    monkeypatch.setattr(io, "write_image", unavailable)
    with pytest.raises(OSError, match="unavailable"):
        io.write_mp4(folder.with_suffix(".mp4"), [np.zeros_like(frames[0])])
    assert folder.is_dir()
    assert np.array_equal(io.read_mp4(folder), np.stack(frames))


@pytest.mark.parametrize("operation", ["read", "write"])
def test_still_image_uses_the_actual_parent(tmp_path: Path, operation: str) -> None:
    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    (tmp_path / "alias").symlink_to(real / "nested", target_is_directory=True)
    target = tmp_path / "alias" / ".." / "frame.png"
    other = tmp_path / "frame.png"
    white = np.full((4, 4, 3), 255, np.uint8)
    write_image(real / "frame.png", white)
    write_image(other, np.zeros_like(white))
    if operation == "read":
        assert np.all(read_image(target) == 1)
    else:
        write_image(target, np.full_like(white, 127))
        assert np.all(read_image(other) == 0)
        assert np.allclose(read_image(real / "frame.png"), 127 / 255)
