"""Typed capture settings read from the capture stage config (spec S4 §6.1), and the rejection error."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from world2.capture.panorama import MaskSettings, ViewLayout

if TYPE_CHECKING:
    from world2.capture.projection import ProjectionProvenance


class CaptureRejected(RuntimeError):  # noqa: N818 - name fixed by the S4 plan
    """The capture is not fit to build a world from: a failed pre-flight, registration gate or lens check."""


CAMERA_MODELS = (
    "SIMPLE_PINHOLE",
    "PINHOLE",
    "SIMPLE_RADIAL",
    "RADIAL",
    "OPENCV",
    "FULL_OPENCV",
    "SIMPLE_RADIAL_FISHEYE",
    "RADIAL_FISHEYE",
    "OPENCV_FISHEYE",
)
MATCHERS = ("exhaustive", "sequential")
PREFLIGHT_MODES = ("enforce", "report")


@dataclass(frozen=True)
class CaptureSettings:
    min_sharpness: float = 20.0
    camera_model: str = "SIMPLE_RADIAL"
    undistort: Literal["auto"] | bool = "auto"
    min_registered_frac: float = 0.9
    preflight: Literal["enforce", "report"] = "enforce"
    preflight_thresholds: dict[str, Any] = field(default_factory=dict)  # the scene's partial mapping
    matcher: str = "exhaustive"
    target_frames: int = 120
    max_side: int = 1024
    projection: str = "auto"
    views: ViewLayout = field(default_factory=ViewLayout)
    mask: MaskSettings = field(default_factory=MaskSettings)
    rig: str = "auto"
    provenance: ProjectionProvenance | None = None


def _choice(key: str, value: Any, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"capture {key}: {value!r} is not one of {' | '.join(allowed)}")
    return str(value)


def _undistort(value: Any) -> Literal["auto"] | bool:
    if isinstance(value, bool):
        return value
    if value == "auto":
        return "auto"
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise ValueError(f"capture undistort: {value!r} is not one of auto | true | false")


def capture_settings(cfg: dict[str, Any]) -> CaptureSettings:
    """Reads ``cfg["source"]`` (lens, sampling, matcher) and the top level (gate and pre-flight), §6.1."""
    from world2.capture.projection import ProjectionProvenance

    d = CaptureSettings()
    src = cfg.get("source") or {}
    frac = float(cfg.get("min_registered_frac", d.min_registered_frac))
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"capture min_registered_frac: {frac!r} is not in [0, 1]")
    preflight = _choice("preflight", cfg.get("preflight", d.preflight), PREFLIGHT_MODES)
    record = src.get("provenance")
    if src.get("kind") not in (None, "video") and (record is not None or src.get("projection") == "equirectangular"):
        raise CaptureRejected("Spherical projection and export provenance require a video source.")
    try:
        provenance = ProjectionProvenance.model_validate(record) if record is not None else None
    except ValueError as exc:
        raise CaptureRejected(
            "Invalid projection provenance. Supply projection, note, original_sha256 and export_sha256."
        ) from exc
    return CaptureSettings(
        projection=src.get("projection", "auto"),
        provenance=provenance,
        views=ViewLayout.model_validate(src.get("views", {})),
        mask=MaskSettings.model_validate(src.get("mask", {})),
        rig=_choice("rig", src.get("rig", "auto"), ("auto", "rig", "independent")),
        min_sharpness=float(src.get("min_sharpness", d.min_sharpness)),
        camera_model=_choice("camera_model", src.get("camera_model", d.camera_model), CAMERA_MODELS),
        undistort=_undistort(src.get("undistort", d.undistort)),
        min_registered_frac=frac,
        preflight="enforce" if preflight == "enforce" else "report",
        preflight_thresholds=dict(cfg.get("preflight_thresholds") or {}),
        matcher=_choice("matcher", src.get("matcher", d.matcher), MATCHERS),
        target_frames=int(src.get("target_frames", d.target_frames)),
        max_side=int(src.get("max_side", d.max_side)),
    )
