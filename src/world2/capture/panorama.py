"""Perspective crops from a stitched equirectangular panorama (S6 §6.3).

OpenCV pixel centres are half a pixel from each edge in our camera convention.
Positive yaw looks right. Positive pitch looks up. No camera poses are estimated here.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Self

import cv2
import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    StrictFloat,
    model_serializer,
    model_validator,
)


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Ring(_Settings):
    pitch_deg: StrictFloat = Field(ge=-90, le=90)
    count: int = Field(gt=0, strict=True)


class ViewLayout(_Settings):
    # Leave room for a 4x integration grid below OpenCV remap's 32767-pixel limit.
    size: int = Field(default=960, gt=0, le=8191, strict=True)
    fov_deg: StrictFloat = Field(default=90.0, gt=0, lt=180)
    rings: tuple[Ring, ...] = Field(default=(Ring(pitch_deg=0, count=8), Ring(pitch_deg=-45, count=4)), min_length=1)

    @property
    def focal(self) -> float:
        if self.fov_deg == 90:
            return self.size / 2
        return (self.size / 2) / math.tan(math.radians(self.fov_deg) / 2)

    @model_validator(mode="after")
    def _geometry(self) -> Self:
        # The remap grid uses float32 rays, including up to four subpixel samples per axis.
        if math.tan(math.radians(self.fov_deg) / 2) < 2 * self.size / float(np.finfo(np.float32).max):
            raise ValueError("The field of view is too small for finite remap intrinsics.")
        if len({r.pitch_deg for r in self.rings}) != len(self.rings):
            raise ValueError("Rings at the same pitch duplicate the zero-yaw view.")
        return self

    def angles(self) -> Iterator[tuple[float, float]]:
        for ring in self.rings:
            for i in range(ring.count):
                yield 360.0 * i / ring.count, ring.pitch_deg


class MaskSettings(_Settings):
    nadir_deg: StrictFloat = Field(default=35.0, ge=0, le=90)
    operator_yaw_deg: tuple[StrictFloat, Annotated[StrictFloat, Field(gt=0, le=360)]] | None = None
    skip_view_above: StrictFloat = Field(default=0.5, ge=0, le=1)
    yaw_stable: StrictBool | None = None

    @model_validator(mode="after")
    def _orientation(self) -> Self:
        if self.operator_yaw_deg is not None and self.yaw_stable is not True:
            raise ValueError("An operator sector requires yaw_stable=true for the entire export")
        return self

    @model_serializer(mode="wrap")
    def _settings(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Omit an unspecified orientation to preserve cone-only world2.views/1 records.
        data: dict[str, Any] = handler(self)
        if self.yaw_stable is None:
            data.pop("yaw_stable", None)
        return data


@dataclass(frozen=True)
class CutView:
    image: np.ndarray  # uint8 BGR, like the source
    valid: np.ndarray  # boolean, True where the image may be used
    yaw_deg: float
    pitch_deg: float
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: float = 0.0

    @property
    def masked_frac(self) -> float:
        return float((~self.valid).mean())


def _sampling(panorama: np.ndarray, layout: ViewLayout) -> tuple[np.ndarray, int]:
    """Integrate subpixel rays when shrinking. Area-prefilter very large reductions before remapping."""
    if panorama.dtype != np.uint8 or panorama.ndim != 3 or panorama.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR panorama.")
    h, w = panorama.shape[:2]
    if not min(w, h) > 0 or abs(w - 2 * h) * 25 > h:
        raise ValueError("Expected a 2:1 equirectangular panorama.")
    scale = max(w / math.tau, h / math.pi) / layout.focal
    divisor = 1
    while scale / divisor > 4 or w // divisor >= 32767:
        divisor *= 2
    if divisor > 1:
        panorama = cv2.resize(panorama, (max(1, w // divisor), max(1, h // divisor)), interpolation=cv2.INTER_AREA)
    return panorama, max(1, math.ceil(scale / divisor))


def _rays(layout: ViewLayout, pitch: float, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Longitude relative to yaw, and latitude measured downwards, in radians."""
    n = layout.size * samples
    axis = (np.arange(n, dtype=np.float32) + 0.5 - n / 2) / (layout.focal * samples)
    x, y = axis[None, :], axis[:, None]
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    down, forward = c * y - s, s * y + c
    return np.arctan2(x, forward), np.arctan2(down, np.hypot(x, forward))


def _valid_angles(lon: np.ndarray, lat: np.ndarray, yaw: float, mask: MaskSettings) -> np.ndarray:
    invalid = (lat >= math.radians(90 - mask.nadir_deg)) & (mask.nadir_deg > 0)
    if mask.operator_yaw_deg:
        centre, width = mask.operator_yaw_deg
        offset = math.radians((yaw - centre) % 360)
        distance = np.abs((lon + offset + math.pi) % math.tau - math.pi)
        invalid = invalid | (distance <= math.radians(width / 2))
    return np.asarray(~invalid)


def valid_pixels(rays: np.ndarray, mask: MaskSettings) -> np.ndarray:
    """Test panorama-frame directions (..., 3) with x right, y down and z forward."""
    rays = np.asarray(rays, dtype=np.float64)
    if rays.shape[-1:] != (3,) or not np.isfinite(rays).all() or (rays == 0).all(axis=-1).any():
        raise ValueError("Expected finite, nonzero panorama rays with three coordinates")
    x, y, z = np.moveaxis(rays, -1, 0)
    return _valid_angles(np.arctan2(x, z), np.arctan2(y, np.hypot(x, z)), 0, mask)


def cut_views(panorama: np.ndarray, layout: ViewLayout, mask: MaskSettings = MaskSettings()) -> Iterator[CutView]:
    """Yield every direction in layout order. The writer accounts for discarded directions."""
    image, samples = _sampling(panorama, layout)
    h, w = image.shape[:2]
    size, f = layout.size, layout.focal
    previous_pitch = None
    for yaw, pitch in layout.angles():
        if pitch != previous_pitch:
            lon, lat = _rays(layout, pitch, samples)
            # BORDER_WRAP applies to both axes, so clamp y to row centres first.
            map_y = np.clip((lat / math.pi + 0.5) * h - 0.5, 0, h - 1)
            previous_pitch = pitch
        map_x = ((lon / math.tau + 0.5 + yaw / 360) % 1) * w - 0.5
        crop = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        valid = _valid_angles(lon, lat, yaw, mask)
        if samples > 1:
            crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
            # Keep the two image axes explicit. NumPy 2.4 types all() as also allowing a scalar.
            valid = np.asarray(valid.reshape(size, samples, size, samples).all(axis=(1, 3)))
        yield CutView(crop, valid, yaw, pitch, f, f, size / 2, size / 2)
