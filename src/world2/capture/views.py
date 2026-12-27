"""Private S6 perspective exports. Parent identities refer to the original MP4 decoder order."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from world2.capture.ingest import frame_sharpness
from world2.capture.panorama import CutView, MaskSettings, ViewLayout, cut_views
from world2.capture.projection import SHA256, inspect_projection
from world2.capture.settings import CaptureRejected, capture_settings
from world2.capture.source import resolve_capture_sources
from world2.common.io import save_json_strict, sha256_bytes, sha256_file, sha256_json

SOLVED_FILES = ("views.json", "cameras.json", "points.npz")

Digest = Annotated[str, Field(pattern=SHA256)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class _Source(_Record):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_count: int = Field(gt=0)
    decoder: str = Field(min_length=1)
    export_sha256: Digest
    note: str = Field(min_length=1)
    target_frames: int = Field(gt=0)
    min_sharpness: float = Field(ge=0)

    @property
    def sampled(self) -> tuple[int, ...]:
        """The first frame in each equal interval. Freeze at most target_frames unique parents."""
        return sampled_indices(self.frame_count, self.target_frames)


class ViewSource(_Source):
    original_sha256: Digest


class ExportOnlySource(_Source):
    """The original is explicitly unavailable. Never substitute the export digest."""

    original_sha256: None


def sampled_indices(frame_count: int, target_frames: int) -> tuple[int, ...]:
    """Freeze the preflight and extraction schedule before any frame is filtered."""
    count = min(frame_count, target_frames)
    if count <= 0:
        raise CaptureRejected("Need a readable video and a positive target_frames.")
    return tuple(i * frame_count // count for i in range(count))


class Panorama(_Record):
    frame_index: int = Field(ge=0)
    status: Literal["retained", "blurred", "masked"]


class Intrinsics(_Record):
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: float

    @classmethod
    def for_layout(cls, layout: ViewLayout) -> Self:
        c = layout.size / 2
        return cls(fx=layout.focal, fy=layout.focal, cx=c, cy=c, distortion=0.0)


class Frame(_Record):
    panorama: str
    view: int
    yaw_deg: float
    pitch_deg: float
    masked_frac: Fraction
    sha256: Digest
    mask_sha256: Digest


class Skipped(_Record):
    reason: Literal["blurred", "masked"]
    masked_frac: Fraction | None


def drop_view(fraction: float, mask: MaskSettings) -> bool:
    return fraction == 1 or fraction > mask.skip_view_above


def _name(sample: int, direction: int) -> str:
    return f"p{sample:06d}_v{direction:02d}.jpg"


class ViewIndex(_Record):
    schema_version: Literal["world2.views/1", "world2.experimental-views/1"] = Field(alias="schema")
    projection: Literal["equirectangular"]
    source: ViewSource | ExportOnlySource
    layout: ViewLayout
    mask: MaskSettings
    intrinsics: Intrinsics
    panoramas: list[Panorama]
    frames: dict[str, Frame]
    skipped: dict[str, Skipped]

    def group(self, name: str) -> tuple[str, int]:
        """Look up the export digest and original frame, even after an earlier sample was dropped."""
        sample = int(self.frames[name].panorama[1:])
        return self.source.export_sha256, self.panoramas[sample].frame_index

    def split(self, name: str, val_every: int = 8) -> Literal["train", "val"]:
        """Diagnostic assignment by sampled order. Use split_views to verify both sets."""
        if val_every < 2:
            raise ValueError("val_every must be at least two")
        return "val" if int(self.frames[name].panorama[1:]) % val_every == 0 else "train"

    @model_validator(mode="after")
    def _validate(self) -> Self:
        src = self.source
        if (self.schema_version == "world2.experimental-views/1") != isinstance(src, ExportOnlySource):
            raise ValueError("View schema disagrees with original recording provenance")
        if abs(src.width - 2 * src.height) * 25 > src.height or len(self.panoramas) != min(
            src.frame_count, src.target_frames
        ):
            raise ValueError("Incorrect spherical dimensions or missing samples")
        if self.intrinsics != Intrinsics.for_layout(self.layout):
            raise ValueError("Intrinsics disagree with layout")
        count = sum(r.count for r in self.layout.rings)
        if (
            len(self.frames) + len(self.skipped) != len(self.panoramas) * count
            or self.frames.keys() & self.skipped.keys()
        ):
            raise ValueError("Incomplete or overlapping view inventory")
        for sample, (p, frame_index) in enumerate(zip(self.panoramas, src.sampled, strict=True)):
            if p.frame_index != frame_index:
                raise ValueError("Duplicate, missing or reordered panorama")
            kept = False
            for i, (yaw, pitch) in enumerate(self.layout.angles()):
                name = _name(sample, i)
                if row := self.frames.get(name):
                    if (row.panorama, row.view, row.yaw_deg, row.pitch_deg) != (f"p{sample:06d}", i, yaw, pitch):
                        raise ValueError(f"Unexpected parent or direction for {name}")
                    if drop_view(row.masked_frac, self.mask):
                        raise ValueError(f"Excessive masked fraction for {name}")
                    kept = True
                elif skip := self.skipped.get(name):
                    if skip.reason == "blurred":
                        if p.status != "blurred" or skip.masked_frac is not None:
                            raise ValueError(f"Unexpected blurred view {name}")
                    elif (
                        p.status == "blurred" or skip.masked_frac is None or not drop_view(skip.masked_frac, self.mask)
                    ):
                        raise ValueError(f"Incorrect mask skip for {name}")
                else:
                    raise ValueError(f"Missing direction {name}")
            if kept != (p.status == "retained"):
                raise ValueError("Sample status disagrees with its views")
        return self


Group = tuple[str, int]


@dataclass(frozen=True)
class ViewSplit:
    """The registered subsets of the sampled panorama schedule, in source and direction order."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    train_groups: frozenset[Group]
    val_groups: frozenset[Group]
    val_every: int
    sampled: int
    skipped: int
    unregistered: int
    digest: str

    def record(self) -> dict[str, Any]:
        """Private recon manifest. The digest also commits to the index, including dropped views."""
        return {
            "schema": "world2.view-split/1",
            "digest": self.digest,
            "val_every": self.val_every,
            "sampled": self.sampled,
            "skipped": self.skipped,
            "unregistered": self.unregistered,
            "train": list(self.train),
            "val": list(self.val),
            "train_groups": len(self.train_groups),
            "val_groups": len(self.val_groups),
        }


def validate_split(
    index: ViewIndex, train: Sequence[str], val: Sequence[str]
) -> tuple[frozenset[Group], frozenset[Group]]:
    """Check actual source keys independently of the rule used to assign the views."""
    if not train or not val:
        raise ValueError("A panorama split needs both training and held-out views")
    for side in (train, val):
        if len(side) != len(set(side)) or not index.frames.keys() >= set(side):
            raise ValueError("Duplicate or unindexed view in panorama split")
    left = frozenset(map(index.group, train))
    right = frozenset(map(index.group, val))
    if not left.isdisjoint(right):
        raise ValueError("Training and validation source panoramas overlap")
    return left, right


def split_views(index: ViewIndex, val_every: int = 8, *, registered: Iterable[str] | None = None) -> ViewSplit:
    """Hold out every Nth sampled source, starting at zero, *before* quality/registration filtering."""
    if isinstance(index.source, ExportOnlySource):
        raise ValueError("Cannot use experimental views for reconstruction or validation.")
    if type(val_every) is not int or val_every < 2:
        raise ValueError("val_every must be an integer of at least two")
    # Frozen records still contain mutable lists and dictionaries. Recheck all parent assignments.
    raw = index.model_dump(mode="json", by_alias=True)
    index = ViewIndex.model_validate(raw)
    selected = tuple(index.frames if registered is None else registered)
    if len(set(selected)) != len(selected) or not index.frames.keys() >= set(selected):
        raise ValueError("Duplicate or unknown registered camera in panorama split")
    held_out = {
        (index.source.export_sha256, p.frame_index)
        for sample, p in enumerate(index.panoramas)
        if sample % val_every == 0
    }
    train: list[str] = []
    val: list[str] = []
    for name in sorted(selected, key=lambda n: (index.group(n)[1], index.frames[n].view)):
        (val if index.group(name) in held_out else train).append(name)
    left, right = validate_split(index, train, val)
    payload = {"index": raw, "val_every": val_every, "train": train, "val": val}
    digest = sha256_json(payload)
    return ViewSplit(
        tuple(train),
        tuple(val),
        left,
        right,
        val_every,
        len(index.panoramas),
        len(index.skipped),
        len(index.frames) - len(selected),
        digest,
    )


def capture_views(capture: Path, *, projection: str = "auto") -> ViewIndex | None:
    """Resolve the private sidecar at the consumption boundary, including standalone restart checks."""
    path = capture / "views.json"
    manifest = capture / "manifest.json"
    record = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    diagnostics = record.get("diagnostics") or {}
    metrics = record.get("metrics") or {}
    config = record.get("config") or {}
    experiment = config.get("experiment")
    if isinstance(experiment, dict) and experiment.get("mode") == "export_only":
        raise ValueError("An experimental export-only capture is private to its local rehearsal.")
    source = config.get("source") or {}
    provenance = source.get("provenance") or {}
    declarations = {
        projection,
        source.get("projection"),
        provenance.get("projection"),
        record.get("projection"),
        config.get("projection"),
        metrics.get("projection"),
    }
    if not declarations <= {None, "auto", "pinhole", "equirectangular"}:
        raise ValueError("Unknown capture projection")
    if path.is_symlink():
        raise ValueError("Expected a local views.json")
    if not path.exists():
        if "equirectangular" in declarations or "spherical_files" in diagnostics or (capture / "frames/masks").exists():
            raise ValueError("Missing views.json for spherical capture")
        return None
    if "pinhole" in declarations or not path.is_file():
        raise ValueError("Capture projection disagrees with views.json")
    # A new export and a supplied-pose fixture have no solver record. Once solved, the
    # points that establish the floor are as much a part of the solution as the cameras.
    if (
        "spherical_files" in diagnostics
        or "registration" in diagnostics
        or metrics.get("pose_source") == "colmap"
        or "rig" in metrics
    ):
        expected = diagnostics.get("spherical_files")
        for name in SOLVED_FILES:
            item = capture / name
            if (
                not isinstance(expected, dict)
                or item.is_symlink()
                or not item.is_file()
                or sha256_file(item) != expected.get(name)
            ):
                raise ValueError(f"The solved {name} is missing or has changed since registration.")
    index = read_views(path)
    if provenance.get("export_sha256", index.source.export_sha256) != index.source.export_sha256:
        raise ValueError("Export identity disagrees with views.json")
    if "mask" in source and MaskSettings.model_validate(source["mask"]) != index.mask:
        raise ValueError("Capture mask settings disagree with views.json")
    if "views" in source and ViewLayout.model_validate(source["views"]) != index.layout:
        raise ValueError("Capture view layout disagrees with views.json")
    return index


def write_views(index: ViewIndex, path: Path) -> None:
    data = index.model_dump(mode="json", by_alias=True)
    ViewIndex.model_validate(data)  # the lists and dictionaries may have been edited since construction
    save_json_strict(path, data)


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate key in views.json")
    return obj


def read_views(path: Path, *, export: Path | None = None, experimental_export_sha256: str | None = None) -> ViewIndex:
    """Validate the complete index and on-disk images and masks. Optionally rehash the source MP4."""
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    index = ViewIndex.model_validate(raw)
    if isinstance(index.source, ExportOnlySource):
        if experimental_export_sha256 is None:
            raise ValueError("Reading experimental views requires the reviewed export SHA-256.")
        if experimental_export_sha256 != index.source.export_sha256:
            raise ValueError("Experimental export SHA-256 mismatch.")
    elif experimental_export_sha256 is not None:
        raise ValueError("Expected an experimental export-only index.")
    if raw != index.model_dump(mode="json", by_alias=True):
        raise ValueError("Missing settings in views.json")
    if export is not None and sha256_file(export) != index.source.export_sha256:
        raise ValueError("The export no longer matches views.json")
    root = path.parent / "frames"
    images, masks = root / "images", root / "masks"
    if root.is_symlink():
        raise ValueError("Expected a local frames directory")
    for folder, expected in ((images, set(index.frames)), (masks, {Path(n).stem + ".png" for n in index.frames})):
        if not folder.is_dir() or folder.is_symlink() or {f.name for f in folder.iterdir()} != expected:
            raise ValueError(f"Missing or unexpected files in {folder.name}")
    for name in index.frames:
        read_masked_frame(root, index, name)
    return index


def read_masked_frame(frames: Path, index: ViewIndex, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode exactly the checked bytes. Return uint8 RGB and a Boolean footprint, never raw excluded pixels."""
    row = index.frames[name]

    def decode(path: Path, digest: str) -> np.ndarray | None:
        if path.is_symlink() or not path.is_file() or sha256_bytes(data := path.read_bytes()) != digest:
            raise ValueError(f"Wrong digest or file type for {path.name}")
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if data else None

    size = index.layout.size
    crop = decode(frames / "images" / name, row.sha256)
    pixels = decode(frames / "masks" / Path(name).with_suffix(".png"), row.mask_sha256)
    if crop is None or crop.dtype != np.uint8 or crop.shape != (size, size, 3):
        raise ValueError(f"Invalid crop for {name}")
    if pixels is None or pixels.dtype != np.uint8 or pixels.shape != (size, size):
        raise ValueError(f"Invalid mask for {name}")
    valid = pixels == 255
    if not np.all((pixels == 0) | valid) or (~valid).mean() != row.masked_frac:
        raise ValueError(f"Mask and fraction disagree for {name}")
    crop[~valid] = 0
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), valid


@contextmanager
def _video(
    cfg: dict[str, Any], *, experimental_export_sha256: str | None = None
) -> Iterator[tuple[Path, cv2.VideoCapture, ViewSource | ExportOnlySource, ViewLayout, MaskSettings]]:
    src = cfg.get("source") or {}
    if not isinstance(src, dict) or src.get("kind") != "video":
        raise CaptureRejected("cut-views requires a single stitched equirectangular video.")
    if src.get("paths") is not None:
        raise CaptureRejected("Use one stitched MP4 under path or capture, as for capture-check.")
    paths, _ = resolve_capture_sources(src)
    path = paths[0]
    settings = capture_settings(cfg)
    projection, proof = inspect_projection(path, settings)
    if projection != "equirectangular":
        raise CaptureRejected("Expected a confirmed equirectangular MP4. Use flat capture for pinhole video.")
    if experimental_export_sha256 is not None:
        if proof.provenance is not None or proof.metadata != "equirectangular":
            raise CaptureRejected("Export-only rehearsal requires embedded equirectangular projection metadata.")
        if proof.export_sha256 != experimental_export_sha256:
            raise CaptureRejected("Experimental export SHA-256 mismatch.")
    elif proof.provenance is None:
        raise CaptureRejected("For an export record, add source.provenance with original and export SHA-256 digests.")
    layout, mask = settings.views, settings.mask
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise CaptureRejected("Could not open the stitched export.")
        fields: dict[str, Any] = dict(
            width=proof.width,
            height=proof.height,
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            decoder=f"OpenCV {cv2.__version__} / {cap.getBackendName()}",
            export_sha256=proof.export_sha256,
            target_frames=src.get("target_frames", settings.target_frames),
            min_sharpness=src.get("min_sharpness", settings.min_sharpness),
        )
        source: ViewSource | ExportOnlySource
        if proof.provenance is None:
            source = ExportOnlySource(original_sha256=None, note="Experimental stitched export", **fields)
        else:
            source = ViewSource(original_sha256=proof.provenance.original_sha256, note=proof.provenance.note, **fields)
        yield path, cap, source, layout, mask
    finally:
        cap.release()


def verify_views(cfg: dict[str, Any], out: Path) -> ViewIndex:
    """Replay the original sample order without writing. Swapping both images and hashes must still fail."""
    with _video(cfg) as (path, cap, source, layout, mask):
        index = read_views(out / "views.json")
        if (index.source, index.layout, index.mask) != (source, layout, mask):
            raise ValueError("The export, decoder or extraction settings changed. Recut into a new directory.")
        if _extract(cap, source, layout, mask, root=None) != index or sha256_file(path) != source.export_sha256:
            raise ValueError("The recorded views do not match the source replay.")
        return index


def _encode(root: Path | None, relative: Path, pixels: np.ndarray) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if relative.suffix == ".jpg" else []
    ok, encoded = cv2.imencode(relative.suffix, pixels, params)
    if not ok:
        raise OSError(f"Cannot encode {relative.name}")
    data = encoded.tobytes()
    if root is not None:
        (root / relative).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _frame(root: Path | None, name: str, view: CutView, sample: int, i: int) -> Frame:
    return Frame(
        panorama=f"p{sample:06d}",
        view=i,
        yaw_deg=view.yaw_deg,
        pitch_deg=view.pitch_deg,
        masked_frac=view.masked_frac,
        sha256=_encode(root, Path("images") / name, view.image),
        mask_sha256=_encode(root, Path("masks") / Path(name).with_suffix(".png"), view.valid.astype(np.uint8) * 255),
    )


def _extract(
    cap: cv2.VideoCapture,
    source: ViewSource | ExportOnlySource,
    layout: ViewLayout,
    mask: MaskSettings,
    root: Path | None,
) -> ViewIndex:
    if root is not None:
        (root / "images").mkdir(parents=True)
        (root / "masks").mkdir()
    frames: dict[str, Frame] = {}
    skipped: dict[str, Skipped] = {}
    panoramas = []
    sampled = {frame: i for i, frame in enumerate(source.sampled)}
    for frame in range(source.frame_count):
        if not cap.grab():
            raise CaptureRejected(f"Decode stopped at frame {frame} before the expected end of the export.")
        if frame not in sampled:
            continue
        ok, pano = cap.retrieve()
        if not ok or pano is None or pano.shape[:2] != (source.height, source.width):
            raise CaptureRejected(f"Invalid panorama at frame {frame}. Check dimensions and decoder.")
        sample = sampled[frame]
        if frame_sharpness(pano) < source.min_sharpness:
            for i, _ in enumerate(layout.angles()):
                skipped[_name(sample, i)] = Skipped(reason="blurred", masked_frac=None)
            panoramas.append(Panorama(frame_index=frame, status="blurred"))
            continue
        before = len(frames)
        for i, view in enumerate(cut_views(pano, layout, mask)):
            name = _name(sample, i)
            if drop_view(view.masked_frac, mask):
                skipped[name] = Skipped(reason="masked", masked_frac=view.masked_frac)
            else:
                frames[name] = _frame(root, name, view, sample, i)
        panoramas.append(Panorama(frame_index=frame, status="retained" if len(frames) > before else "masked"))
    if cap.grab():
        raise CaptureRejected("More frames decoded than declared. Check the export frame count.")
    return ViewIndex(
        schema="world2.experimental-views/1" if isinstance(source, ExportOnlySource) else "world2.views/1",
        projection="equirectangular",
        source=source,
        mask=mask,
        layout=layout,
        intrinsics=Intrinsics.for_layout(layout),
        panoramas=panoramas,
        frames=frames,
        skipped=skipped,
    )


def export_views(cfg: dict[str, Any], out: Path, *, experimental_export_sha256: str | None = None) -> ViewIndex:
    """Publish a complete private directory in one rename. Never mix source frames from different runs."""
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("Choose a new or empty output directory, or use --verify.")
    with _video(cfg, experimental_export_sha256=experimental_export_sha256) as (path, cap, source, layout, mask):
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".views-") as tmp:
            work = Path(tmp)
            index = _extract(cap, source, layout, mask, work / "frames")
            if sha256_file(path) != source.export_sha256:
                raise CaptureRejected("The export changed during decoding. Check its SHA-256 and retry.")
            write_views(index, work / "views.json")
            work.rename(out)
    return index
