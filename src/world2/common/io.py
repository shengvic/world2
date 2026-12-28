"""Atomic file IO for stage artifacts (json, npz, torch), images and mp4."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np


def _resolve_parent_steps(path: Path) -> Path:
    """Let the filesystem traverse '..' before tempfile or imageio can collapse it with a preceding link."""
    return path.resolve(strict=True) if ".." in path.parts else path


def _atomic_write(path: Path, write: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=_resolve_parent_steps(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_json(path: Path | str, obj: Any, indent: int = 2) -> None:
    text = json.dumps(obj, indent=indent, sort_keys=True, default=_json_default)
    _atomic_write(Path(path), lambda p: p.write_text(text, encoding="utf-8"))


def save_json_strict(path: Path | str, obj: Any, indent: int = 2) -> None:
    """`save_json` that refuses NaN and Infinity (`allow_nan=False`): strict JSON or a ValueError, nothing
    written. Pass the object through `finite_or_null` first to turn non-finite numbers into null."""
    text = json.dumps(obj, indent=indent, sort_keys=True, default=_json_default, allow_nan=False)
    _atomic_write(Path(path), lambda p: p.write_text(text, encoding="utf-8"))


def finite_or_null(obj: Any, path: str = "") -> tuple[Any, list[str]]:
    """A copy of `obj` with every NaN or infinite float replaced by None, and the sorted JSON paths it replaced
    (keys and list indices joined by ".", e.g. `planning.head.mean_final_dist` or `pairs.3.x`). Walks dicts,
    lists, tuples (as lists), numpy arrays (as lists) and numpy scalars (as Python scalars); ints, bools,
    strings, None and other values are returned as they are."""
    paths: list[str] = []
    clean = _finite_walk(obj, path, paths)
    return clean, sorted(paths)


NONFINITE_NULLS = "nonfinite_nulls"


def finite_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """`report` through `finite_or_null`, with the replaced paths listed (sorted) under `nonfinite_nulls`, merged
    with a list the report already holds (a report written before keeps what it recorded). The key is added only
    when there is a path to list, so a report with nothing to replace keeps its keys and bytes."""
    clean, paths = finite_or_null(dict(report))
    before = report.get(NONFINITE_NULLS)
    if isinstance(before, list):
        paths = [*paths, *(p for p in before if isinstance(p, str))]
    paths = sorted(set(paths) - {NONFINITE_NULLS})
    if paths:
        clean[NONFINITE_NULLS] = paths
    return dict(clean)


def _finite_walk(obj: Any, path: str, paths: list[str]) -> Any:
    def sub(key: Any) -> str:
        return f"{path}.{key}" if path else str(key)

    if isinstance(obj, dict):
        return {k: _finite_walk(v, sub(k), paths) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, list | tuple):
        return [_finite_walk(v, sub(i), paths) for i, v in enumerate(obj)]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        paths.append(path)
        return None
    return obj


_READS: ContextVar[list[Path] | None] = ContextVar("world2_reads", default=None)


@contextmanager
def recording_reads() -> Iterator[list[Path]]:
    """The files read through :func:`load_json`, ``load_yaml`` and the gate register's ``read_yaml`` inside the
    block, in the order read (a command that writes compares its targets with them; ``world2 report``)."""
    reads: list[Path] = []
    token = _READS.set(reads)
    try:
        yield reads
    finally:
        _READS.reset(token)


def note_read(path: Path | str) -> None:
    """Add ``path`` to the list of the innermost :func:`recording_reads` block, if one is open."""
    reads = _READS.get()
    if reads is not None:
        reads.append(Path(path))


def load_json(path: Path | str) -> Any:
    note_read(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)!r}")


def as_json(obj: Any) -> Any:
    """``obj`` as ``load_json`` reads it after ``save_json`` wrote it: a tuple or an array is a list, a NumPy
    scalar a number, a path a string. For comparing a value in hand with one a file holds."""
    return json.loads(json.dumps(obj, default=_json_default))


def save_npz(path: Path | str, **arrays: np.ndarray) -> None:
    def _w(p: Path) -> None:
        with open(p, "wb") as f:
            np.savez_compressed(f, **arrays)  # type: ignore[arg-type]

    _atomic_write(Path(path), _w)


def save_npz_new(path: Path | str, **arrays: np.ndarray) -> bool:
    """`save_npz` that never replaces a file: the arrays are written to a temporary file beside ``path`` and put
    in place with a hard link, which fails when ``path`` exists. Returns False, with ``path`` untouched, when a
    file was there (one that arrived while the arrays were made). Where the file system refuses the link, the
    name is first taken with an empty file made exclusively (which fails when ``path`` exists) and the temporary
    file is then renamed over that empty file, so two calls for one name never both write it. Two limits of that
    path: a process killed between the two steps leaves the empty file, which no reader takes for a latent, and
    a writer that does not go through this function and writes ``path`` between them is replaced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=_resolve_parent_steps(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)  # type: ignore[arg-type]
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        except OSError:  # no hard links here
            try:
                os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                return False
            try:
                os.replace(tmp, path)
            except BaseException:
                os.unlink(path)  # this call's own empty file
                raise
        return True
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_npz(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_torch(path: Path | str, obj: Any) -> None:
    import torch

    _atomic_write(Path(path), lambda p: torch.save(obj, p))


def load_torch(path: Path | str, map_location: str = "cpu") -> Any:
    import torch

    return torch.load(Path(path), map_location=map_location, weights_only=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_json(obj: Mapping[str, Any] | list[Any]) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default).encode())


# ---- images / video -------------------------------------------------------------------------


def check_valid_pixels(valid: np.ndarray, shape: tuple[int, ...]) -> None:
    """Require a nonempty Boolean mask matching the image's two spatial dimensions."""
    if valid.ndim != 2 or valid.dtype != np.bool_ or valid.shape != shape or not valid.any():
        raise ValueError("Expected a nonempty Boolean validity mask matching the image")


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return np.clip(np.nan_to_num(img) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def write_image(path: Path | str, img: np.ndarray) -> None:
    import imageio.v3 as iio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(_resolve_parent_steps(path.parent) / path.name, to_uint8(img))


def read_image(path: Path | str) -> np.ndarray:
    """Returns float32 HxWx3 in [0, 1]."""
    import imageio.v3 as iio

    img = np.asarray(iio.imread(_resolve_parent_steps(Path(path))))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.shape[2] == 4:
        img = img[..., :3]
    return img.astype(np.float32) / 255.0


_MP4_FAMILY = (".mp4", ".m4v", ".mov")


def _video_is_whole(path: Path) -> bool:
    """Whether an encoder left a finished video at ``path``: the file exists, is not empty and, for the MP4
    family, is a run of top-level boxes that each say their size and end inside the file, the last of them at
    its last byte, with an ``ftyp``, an ``mdat`` and a ``moov`` among them. ffmpeg writes the index (``moov``)
    last and sizes the data box (``mdat``) only then, so a video it did not finish has no index and a data box
    of size 0; a box of size 0 ("to the end of the file") is never taken for a finished one, and neither is a
    file with bytes after its last whole box (the start of a header that was cut). It reads box headers only and
    says nothing about the frames."""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size == 0:
        return False
    if path.suffix.lower() not in _MP4_FAMILY:
        return True
    seen: set[bytes] = set()
    with path.open("rb") as f:
        pos = 0
        while pos + 8 <= size:
            f.seek(pos)
            head = f.read(8)
            n, least = int.from_bytes(head[:4], "big"), 8
            if n == 1:  # a 64-bit size follows the type
                n, least = int.from_bytes(f.read(8), "big"), 16
            if n < least or pos + n > size:  # size 0 too: a box that was never closed
                return False
            seen.add(head[4:])
            pos += n
    return pos == size and {b"ftyp", b"mdat", b"moov"} <= seen


_FRAME_BACKUP = ".world2-frames-"


def _frame_identity(target: Path, frames: Path) -> dict[str, Any]:
    """The target and the directory that was moved aside, whose identity survives a rename."""
    st = frames.lstat()
    return {"target": target.name, "device": st.st_dev, "inode": st.st_ino}


def _same_frame_target(folder: Path, name: str) -> bool:
    """Compare two spellings even during recovery, when the target itself is missing."""
    if name == folder.name:
        return True
    if unicodedata.normalize("NFD", name).casefold() != unicodedata.normalize("NFD", folder.name).casefold():
        return False
    # Case folding alone can join distinct outputs. Ask this filesystem using a private sibling.
    with tempfile.TemporaryDirectory(dir=_resolve_parent_steps(folder.parent), prefix=".world2-name-") as tmp:
        (Path(tmp) / folder.name).touch(exist_ok=False)
        return (Path(tmp) / name).is_file()


def _frame_backups(folder: Path) -> Iterator[tuple[Path, Path]]:
    """Only a marker naming both this target and the actual previous directory authorizes recovery."""
    for backup in folder.parent.glob(f"{_FRAME_BACKUP}*"):
        old, marker = backup / "previous", backup / "owner.json"
        if backup.is_symlink() or old.is_symlink() or not old.is_dir() or marker.is_symlink() or not marker.is_file():
            continue
        try:
            owner = load_json(marker)
        except ValueError:
            continue
        target = owner.get("target") if isinstance(owner, dict) else None
        if not isinstance(target, str) or owner != _frame_identity(Path(target), old):
            continue
        if _same_frame_target(folder, target):
            yield old, marker


def _restore_frames(folder: Path) -> None:
    """Recover an interrupted swap before staging new frames. Directory order cannot tell us which is latest."""
    if folder.exists() or folder.is_symlink():
        return
    matches = list(_frame_backups(folder))
    if len(matches) > 1:
        raise FileExistsError(f"write_mp4: multiple backups for {folder}, restore the intended sequence first")
    if matches:
        old, marker = matches[0]
        os.replace(old, folder)
        marker.unlink()
        marker.parent.rmdir()


@contextmanager
def _backup_frames(folder: Path) -> Iterator[None]:
    """Keep the previous sequence recoverable until publication and removal of the old video both succeed."""
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise FileExistsError(f"write_mp4: {folder} is not a frame directory")
    if not folder.exists():
        yield
        return
    for p in folder.iterdir():
        if p.is_symlink() or not p.is_file() or not re.fullmatch(r"[0-9]{5,}\.png", p.name):
            raise FileExistsError(f"write_mp4: refusing to replace {folder} containing unrelated entry {p.name}")
    # A previous writer may have stopped after installing this sequence but before retiring its backup.
    for _, stale in _frame_backups(folder):
        stale.unlink()
    backup = Path(tempfile.mkdtemp(dir=_resolve_parent_steps(folder.parent), prefix=_FRAME_BACKUP))
    old, marker = backup / "previous", backup / "owner.json"
    try:
        save_json(marker, _frame_identity(folder, folder))
        os.replace(folder, old)
        yield
    except BaseException:
        if old.is_dir() and not folder.exists():
            os.replace(old, folder)  # on failure keep both the previous frames and their marker for recovery
        if not old.exists():
            marker.unlink(missing_ok=True)
            backup.rmdir()
        raise
    # Retire the marker independently of best-effort cleanup of the old frames.
    with suppress(OSError):
        marker.unlink()
    shutil.rmtree(backup, ignore_errors=True)


def write_mp4(path: Path | str, frames: Iterable[np.ndarray], fps: int = 24) -> Path:
    """Write H.264 or a folder of numbered PNGs. Each call stages its output in a private sibling directory.

    A finished video replaces the previous one atomically. The fallback swaps a whole sequence before removing
    the earlier video, which readers would otherwise prefer. Only this call's staging files are cleaned up.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames_u8 = [to_uint8(f) for f in frames]
    if not frames_u8:
        raise ValueError("write_mp4: no frames")
    h, w = frames_u8[0].shape[:2]
    # ffmpeg needs even dimensions for yuv420p
    if h % 2 or w % 2:
        frames_u8 = [f[: h - h % 2, : w - w % 2] for f in frames_u8]
    with tempfile.TemporaryDirectory(dir=_resolve_parent_steps(path.parent), prefix=".world2-video-") as tmp:
        part = Path(tmp) / path.name
        try:
            import imageio.v2 as iio2

            writer = iio2.get_writer(
                str(part), fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1
            )
            try:
                for f in frames_u8:
                    writer.append_data(f)
            finally:
                writer.close()
            if not _video_is_whole(part):
                raise OSError(f"write_mp4: the encoder left no finished video for {path.name}")
        except Exception:  # ffmpeg missing or codec failure
            part.unlink(missing_ok=True)
        else:
            os.replace(part, path)
            return path
        folder = path.with_suffix("")
        _restore_frames(folder)
        stage = Path(tmp) / "frames"
        stage.mkdir()
        for i, f in enumerate(frames_u8):
            write_image(stage / f"{i:05d}.png", f)
        with _backup_frames(folder):
            os.replace(stage, folder)
            try:
                path.unlink(missing_ok=True)
            except BaseException:
                os.replace(folder, stage)  # discard only this call's frames, making room for rollback
                raise
        return folder


def read_mp4(path: Path | str) -> np.ndarray:
    """Read a video (or the PNG folder fallback) into uint8 (T, H, W, 3)."""
    import imageio.v3 as iio

    path = _resolve_parent_steps(Path(path))
    if path.is_dir():
        files = sorted(path.glob("*.png"))
        return np.stack([np.asarray(iio.imread(f))[..., :3] for f in files])
    import imageio.v2 as iio2

    reader = iio2.get_reader(str(path), format="FFMPEG")
    try:
        frames = [np.asarray(f)[..., :3] for f in reader]  # type: ignore[attr-defined]
    finally:
        reader.close()
    return np.stack(frames)
