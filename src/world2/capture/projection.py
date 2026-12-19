"""Resolve video projection before optional flat-image checks or frame extraction (S6 §6.2)."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import imageio_ffmpeg
from pydantic import BaseModel, ConfigDict, Field

from world2.capture.settings import CaptureRejected, CaptureSettings
from world2.common.io import sha256_file

Projection = Literal["pinhole", "equirectangular"]
SHA256 = r"^[a-f0-9]{64}$"
EXPORT_INSTRUCTIONS = "Export a stitched equirectangular .mp4 for 360° capture."


class ProjectionProvenance(BaseModel):
    """Operator's export record. The digest prevents a declaration surviving a replacement export."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True, frozen=True)
    projection: Projection
    note: str = Field(min_length=1)
    original_sha256: str = Field(pattern=SHA256)
    export_sha256: str = Field(pattern=SHA256)


@dataclass(frozen=True)
class ProjectionEvidence:
    width: int
    height: int
    metadata: str | None
    provenance: ProjectionProvenance | None
    export_sha256: str
    quarter_turn: bool = False  # the decoder swapped the two encoded axes


class VideoFormatError(CaptureRejected):
    """No supported video stream on which to decide projection."""


def resolve_projection(source: Path, declared: str, evidence: ProjectionEvidence) -> Projection:
    """Use dimensions only to flag candidates. A declaration alone cannot confirm a 2:1 video."""
    if source.suffix.lower() == ".insv":
        raise VideoFormatError(f"Raw .insv has no stitched projection. {EXPORT_INSTRUCTIONS}")
    if declared not in ("auto", "pinhole", "equirectangular"):
        raise CaptureRejected("Set projection to auto, pinhole or equirectangular.")
    w, h = evidence.width, evidence.height
    if type(w) is not int or type(h) is not int or min(w, h) <= 0 or not re.fullmatch(SHA256, evidence.export_sha256):
        raise CaptureRejected("Check the decoded dimensions and export SHA-256 before resolving projection.")
    doc = evidence.provenance
    if doc and doc.export_sha256 != evidence.export_sha256:
        raise CaptureRejected("Stale projection provenance. Check the export SHA-256 and document the new file.")
    signals = {p for p in (evidence.metadata, doc.projection if doc else None) if p is not None}
    if not signals <= {"pinhole", "equirectangular"}:
        raise CaptureRejected(f"Unsupported video projection. {EXPORT_INSTRUCTIONS}")
    if len(signals) > 1 or (declared != "auto" and signals and declared not in signals):
        raise CaptureRejected("Conflicting projection evidence. Check the container tags, declaration and provenance.")
    # Inclusive 2% around 2:1, using exact integer arithmetic even at the two boundaries.
    candidate = abs(w - 2 * h) * 25 <= h
    if "equirectangular" in signals:
        if not candidate or source.suffix.lower() != ".mp4":
            raise CaptureRejected(f"Expected a 2:1 panorama for this projection. {EXPORT_INSTRUCTIONS}")
        return "equirectangular"
    # Autorotation can hide a 2:1 stream. Require provenance for either orientation,
    # but only a correctly displayed 2:1 frame can be cut as a panorama.
    candidate = candidate or (evidence.quarter_turn and abs(h - 2 * w) * 25 <= w)
    if declared == "equirectangular" or (candidate and not (declared == "pinhole" and doc)):
        raise CaptureRejected(
            "Ambiguous projection. Confirm a stitched 360° .mp4 with metadata or export provenance. "
            "For a flat 2:1 export set projection to pinhole and provide its provenance."
        )
    return "pinhole"


def first_frame_size(path: Path) -> tuple[int, int] | None:
    """Actual decoded dimensions, including OpenCV's phone orientation correction."""
    probe = _first_frame(path)
    return probe[:2] if probe else None


def _first_frame(path: Path) -> tuple[int, int, bool] | None:
    if path.suffix.lower() == ".insv":  # a multi-clip size check can run before preflight
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        auto = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
        swapped = bool(auto) and round(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 180 == 90
        return int(frame.shape[1]), int(frame.shape[0]), swapped
    finally:
        cap.release()


def _metadata(path: Path) -> str | None:
    """Read FFmpeg's spherical side data and projection tags, using the existing bundled binary."""
    try:
        result = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-hide_banner",
                "-protocol_whitelist",
                "file",
                "-i",
                str(path.resolve()),
                "-map",
                "0:v:0",
                "-frames:v",
                "0",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=30,
            check=True,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise VideoFormatError(
            f"Cannot read projection metadata for {path.name}. Check FFmpeg and the export."
        ) from exc
    header = result.stderr.decode(errors="replace").split("Stream mapping:", 1)[0]
    signals = set()
    tags = r"(?im)^[ \t]*(?:(?:GSpherical:)?projection(?:[ _-]?type)?|spherical)[ \t]*:[ \t]*(.+)$"
    for match in re.finditer(tags, header):
        value = match[1].strip().lower()
        if value == "equirectangular" or value.startswith("equirectangular ("):
            signals.add("equirectangular")
        elif value in {"pinhole", "rectilinear", "flat"}:
            signals.add("pinhole")
        else:
            raise CaptureRejected(f"Unsupported projection metadata in {path.name}. {EXPORT_INSTRUCTIONS}")
    if len(signals) > 1:
        raise CaptureRejected("Conflicting projection tags. Review the export settings.")
    return next(iter(signals), None)


def inspect_projection(path: Path, settings: CaptureSettings) -> tuple[Projection, ProjectionEvidence]:
    if path.suffix.lower() == ".insv":
        raise VideoFormatError(f"Raw .insv has no stitched projection. {EXPORT_INSTRUCTIONS}")
    try:
        size = _first_frame(path) if path.is_file() else None
        if size is None:
            raise VideoFormatError("Cannot decode a video frame. Check the export and video codec.")
        w, h, swapped = size
        evidence = ProjectionEvidence(w, h, _metadata(path), settings.provenance, sha256_file(path), swapped)
    except (OSError, cv2.error) as exc:
        raise VideoFormatError("Unable to inspect the video. Check the file and decoder.") from exc
    return resolve_projection(path, settings.projection, evidence), evidence


def require_flat(path: Path, settings: CaptureSettings) -> None:
    """Guard direct callers of the S4 image writer, including the standalone ingest command."""
    if inspect_projection(path, settings)[0] != "pinhole":
        raise CaptureRejected("Equirectangular projection needs perspective extraction. Use world2 cut-views.")
