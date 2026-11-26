"""Lens handling for the capture stage (S4 §6.3): measure the distortion, then undistort or reject.

``cameras.json`` is pinhole-only, so COLMAP's distortion terms would be lost on the way downstream. This module
measures how far they move a pixel (``max_distortion_px``), decides from the scene's ``undistort`` setting what to
do, and when needed resamples the frames to a pinhole camera with the same focal lengths, cropped to the valid
rectangle. Before that it checks the fit itself: a model with two focal lengths whose ratio ``focal_aspect`` (fy ÷
fx) is far from 1 is not physical on square pixels, and stops the stage in every ``undistort`` mode. The per-model
camera maths is ``pycolmap.Camera``'s; pycolmap is imported only inside ``_model_maps``
(it cannot share a process with torch on macOS), and the zero-distortion paths never reach it.

Pixel conventions: COLMAP puts the centre of pixel index ``i`` at ``i + 0.5`` and ``cameras.json`` keeps COLMAP's
principal point; ``cv2.remap`` samples at the index. The maps convert between the two.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from world2.common.io import load_json, save_json

AUTO_LIMIT_PX = 0.5  # `undistort: auto` resamples above this figure
REJECT_LIMIT_PX = 1.0  # `undistort: false` stops the stage above this figure
CROP_UNSUITABLE_BELOW = 2 / 3  # a crop keeping less of the frame, or of the source view, is flagged (not failed)
FOCAL_ASPECT_LIMIT = 0.10  # [estimate] a fit whose fy ÷ fx is further than this from 1 stops the stage
GRID_STEP_PX = 8  # interior sample spacing of the distortion figure
BORDER_SAMPLES_PER_PX = 4  # density of the output-border polygon behind the source share

# Leading parameters that are not distortion terms (focal lengths and principal point), per COLMAP model.
_N_PINHOLE_PARAMS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 3,
    "RADIAL": 3,
    "OPENCV": 4,
    "FULL_OPENCV": 4,
    "SIMPLE_RADIAL_FISHEYE": 3,
    "RADIAL_FISHEYE": 3,
    "OPENCV_FISHEYE": 4,
}
_FISHEYE = ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "OPENCV_FISHEYE")

Decision = Literal["undistort", "pass_through", "reject"]
Maps = tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], tuple[float, float, float, float]]


def has_distortion(camera_model: str, params: Sequence[float]) -> bool:
    """True when the model bends straight lines: any non-zero distortion term, or a fisheye projection."""
    if camera_model not in _N_PINHOLE_PARAMS:
        raise ValueError(f"unknown camera model {camera_model!r}; known: {', '.join(_N_PINHOLE_PARAMS)}")
    if camera_model in _FISHEYE:
        return True  # an equidistant projection is not a pinhole one even with zero terms
    return any(float(v) != 0.0 for v in list(params)[_N_PINHOLE_PARAMS[camera_model] :])


def focal_aspect(camera_model: str, params: Sequence[float]) -> float | None:
    """fy ÷ fx for a model with two focal lengths (``params[0]`` and ``params[1]``); None for a single-focal one."""
    if camera_model not in _N_PINHOLE_PARAMS:
        raise ValueError(f"unknown camera model {camera_model!r}; known: {', '.join(_N_PINHOLE_PARAMS)}")
    if _N_PINHOLE_PARAMS[camera_model] != 4:
        return None
    fx, fy = float(params[0]), float(params[1])
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0):
        raise ValueError(
            f"the {camera_model} fit has focal lengths fx {fx} and fy {fy}; both must be finite and above zero"
        )
    return fy / fx


def _model_maps(camera_model: str, params: Sequence[float], width: int, height: int) -> Maps:
    """``(to_norm, to_pix, (fx, fy, cx, cy))`` for the model, in COLMAP pixel coordinates (the pycolmap seam).

    ``to_norm`` takes distorted pixels ``(m, 2)`` to normalised image coordinates ``(m, 2)``; ``to_pix`` is the
    inverse. Tests replace this function with an OpenCV stand-in.
    """
    import pycolmap

    cam = pycolmap.Camera(model=camera_model, width=int(width), height=int(height), params=[float(v) for v in params])

    def to_norm(p: np.ndarray) -> np.ndarray:
        return np.asarray(cam.cam_from_img(np.asarray(p, np.float64).reshape(-1, 2)), np.float64)

    def to_pix(n: np.ndarray) -> np.ndarray:
        n = np.asarray(n, np.float64).reshape(-1, 2)
        return np.asarray(cam.img_from_cam(np.column_stack([n, np.ones(len(n))])), np.float64)

    k = (cam.focal_length_x, cam.focal_length_y, cam.principal_point_x, cam.principal_point_y)
    return to_norm, to_pix, (float(k[0]), float(k[1]), float(k[2]), float(k[3]))


def _straight(maps: Maps, p: np.ndarray, camera_model: str) -> np.ndarray:
    """``K_pinhole · cam_from_img(p)``: where the pinhole camera with the same focal lengths sees pixel ``p``."""
    to_norm, _, (fx, fy, cx, cy) = maps
    n = to_norm(p)
    if not np.all(np.isfinite(n)):
        raise ValueError(
            f"the {camera_model} lens cannot be inverted over the whole frame (the model folds over near the "
            "border); its distortion terms are not usable"
        )
    return np.column_stack([fx * n[:, 0] + cx, fy * n[:, 1] + cy])


def _border_and_grid(width: int, height: int) -> np.ndarray:
    """Every border pixel plus an interior grid every ``GRID_STEP_PX``, as pixel indices ``(m, 2)``."""
    us, vs = np.arange(width), np.arange(height)
    border = [
        np.column_stack([us, np.zeros(width)]),
        np.column_stack([us, np.full(width, height - 1)]),
        np.column_stack([np.zeros(height), vs]),
        np.column_stack([np.full(height, width - 1), vs]),
    ]
    gu, gv = np.meshgrid(us[::GRID_STEP_PX], vs[::GRID_STEP_PX])
    return np.vstack([*border, np.column_stack([gu.ravel(), gv.ravel()])]).astype(np.float64)


def max_distortion_px(camera_model: str, params: Sequence[float], width: int, height: int) -> float:
    """The largest distance, in pixels, between a pixel and where the same-focal pinhole camera sees it.

    Ruling 13: evaluated on the border pixels and an 8 px interior grid. 0.0 without touching pycolmap when the
    model has no distortion term.
    """
    if not has_distortion(camera_model, params):
        return 0.0
    p = _border_and_grid(width, height) + 0.5
    q = _straight(_model_maps(camera_model, params, width, height), p, camera_model)
    return float(np.max(np.hypot(*(p - q).T)))


@dataclass
class UndistortPlan:
    """A pinhole camera with the same focal lengths, cropped to the valid rectangle, and the remap tables."""

    fx: float
    fy: float
    cx: float  # the new principal point: the old one minus the crop offset
    cy: float
    width: int
    height: int
    x0: int  # crop offset, in pixels of the uncropped pinhole image
    y0: int
    src_width: int
    src_height: int
    valid_area_frac: float  # width * height / (src_width * src_height)
    source_used_frac: float  # share of the source frame's area the output samples (see `source_used_frac`)
    map_x: np.ndarray  # (height, width) float32: source pixel index for each output pixel
    map_y: np.ndarray


def _clip_to_frame(poly: np.ndarray, width: int, height: int) -> np.ndarray:
    """Sutherland–Hodgman: the part of polygon ``(m, 2)`` inside ``[0, width] × [0, height]``."""
    pts = np.asarray(poly, np.float64).reshape(-1, 2)
    # Half-planes sign * (q[axis] - bound) >= 0: x >= 0, x <= width, y >= 0, y <= height.
    for axis, bound, sign in ((0, 0.0, 1.0), (0, float(width), -1.0), (1, 0.0, 1.0), (1, float(height), -1.0)):
        if len(pts) == 0:
            break
        out: list[np.ndarray] = []
        prev = pts[-1]
        for cur in pts:
            d_prev, d_cur = sign * (prev[axis] - bound), sign * (cur[axis] - bound)
            if (d_prev >= 0) != (d_cur >= 0):  # the edge crosses the line: keep the crossing
                out.append(prev + (cur - prev) * (d_prev / (d_prev - d_cur)))
            if d_cur >= 0:
                out.append(cur)
            prev = cur
        pts = np.array(out, np.float64).reshape(-1, 2)
    return pts


def source_used_frac(maps: Maps, x0: int, y0: int, out_w: int, out_h: int, width: int, height: int) -> float:
    """The share of the source frame's area that the output rectangle samples (amended ruling 14).

    The output rectangle's border, in COLMAP coordinates of the uncropped pinhole image (pixel edges ``x0 ..
    x0 + out_w``, ``y0 .. y0 + out_h``), is sampled ``BORDER_SAMPLES_PER_PX`` times per pixel, sent through the
    lens model to source pixels, clipped to the source frame and measured with the shoelace formula. A barrel lens
    whose crop keeps the whole output frame still loses the source's outer field; this figure shows it.
    """
    _, to_pix, (fx, fy, cx, cy) = maps

    def side(n: int) -> np.ndarray:
        return np.arange(n * BORDER_SAMPLES_PER_PX, dtype=np.float64) / BORDER_SAMPLES_PER_PX

    xa, xb, ya, yb = float(x0), float(x0 + out_w), float(y0), float(y0 + out_h)
    sx, sy = side(out_w), side(out_h)
    xs = np.concatenate([xa + sx, np.full(len(sy), xb), xb - sx, np.full(len(sy), xa)])
    ys = np.concatenate([np.full(len(sx), ya), ya + sy, np.full(len(sx), yb), yb - sy])
    src = to_pix(np.column_stack([(xs - cx) / fx, (ys - cy) / fy]))
    if not np.all(np.isfinite(src)):
        raise ValueError("the lens model maps part of the output border to no source pixel")
    poly = _clip_to_frame(src, width, height)
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area / (width * height)


def undistort_plan(camera_model: str, params: Sequence[float], width: int, height: int) -> UndistortPlan:
    """Plan the resampling of ``width × height`` frames of this lens to a pinhole camera (S4 §6.3 step 3).

    The valid rectangle (ruling 14) is the largest axis-aligned one inside the image of the frame's border:
    left = ceil of the largest x over the mapped left edge, right = floor of the smallest x over the right edge,
    likewise top and bottom. It is clipped to the original frame, so a frame never grows. ``source_used_frac``
    records how much of the source frame that rectangle samples (amended in review, 2026-11-16).
    """
    maps = _model_maps(camera_model, params, width, height)
    _, to_pix, (fx, fy, cx, cy) = maps
    us, vs = np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)

    def edge(points: np.ndarray) -> np.ndarray:  # pixel indices in, pinhole pixel indices out
        return _straight(maps, points + 0.5, camera_model) - 0.5

    left = edge(np.column_stack([np.zeros(height), vs]))[:, 0].max()
    right = edge(np.column_stack([np.full(height, width - 1.0), vs]))[:, 0].min()
    top = edge(np.column_stack([us, np.zeros(width)]))[:, 1].max()
    bottom = edge(np.column_stack([us, np.full(width, height - 1.0)]))[:, 1].min()
    x0 = max(0, math.ceil(left - 1e-6))
    x1 = min(width - 1, math.floor(right + 1e-6))
    y0 = max(0, math.ceil(top - 1e-6))
    y1 = min(height - 1, math.floor(bottom + 1e-6))
    if x1 < x0 or y1 < y0:
        raise ValueError(f"the {camera_model} lens leaves no valid rectangle in a {width}×{height} frame")
    out_w, out_h = x1 - x0 + 1, y1 - y0 + 1
    gu, gv = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float64), np.arange(y0, y1 + 1, dtype=np.float64))
    n = np.column_stack([(gu.ravel() + 0.5 - cx) / fx, (gv.ravel() + 0.5 - cy) / fy])
    src = to_pix(n) - 0.5
    return UndistortPlan(
        fx=fx,
        fy=fy,
        cx=cx - x0,
        cy=cy - y0,
        width=out_w,
        height=out_h,
        x0=x0,
        y0=y0,
        src_width=int(width),
        src_height=int(height),
        valid_area_frac=out_w * out_h / (width * height),
        source_used_frac=source_used_frac(maps, x0, y0, out_w, out_h, width, height),
        map_x=src[:, 0].reshape(out_h, out_w).astype(np.float32),
        map_y=src[:, 1].reshape(out_h, out_w).astype(np.float32),
    )


def undistort_image(img: np.ndarray, plan: UndistortPlan) -> np.ndarray:
    """Resample one distorted frame to the plan's pinhole camera (bilinear, black outside the frame)."""
    if img.shape[:2] != (plan.src_height, plan.src_width):
        raise ValueError(f"frame is {img.shape[1]}×{img.shape[0]}, the plan expects {plan.src_width}×{plan.src_height}")
    return cv2.remap(img, plan.map_x, plan.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _undistort_name(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value in ("auto", "true", "false"):
        return str(value)
    raise ValueError(f"undistort: {value!r} is not one of auto | true | false")


def measure_lens(
    camera_model: str, params: Sequence[float], width: int, height: int, undistort: str | bool
) -> dict[str, Any]:
    """The lens record (S4 §6.3 step 1), before any decision: the figure and nothing resampled yet."""
    return {
        "camera_model": camera_model,
        "params": [float(v) for v in params],
        "focal_aspect": focal_aspect(camera_model, params),
        "undistort": _undistort_name(undistort),
        "max_distortion_px": max_distortion_px(camera_model, params, width, height),
        "size_before": [int(width), int(height)],
        "undistorted": False,
        "size_after": None,
        "valid_area_frac": None,
        "source_used_frac": None,
        "crop_unsuitable": None,
    }


def _unequal_focal(record: dict[str, Any]) -> bool:
    aspect = record["focal_aspect"]
    return aspect is not None and abs(float(aspect) - 1.0) > FOCAL_ASPECT_LIMIT


def decide(record: dict[str, Any]) -> Decision:
    """S4 §6.3 steps 3–5: first, a fit whose ``focal_aspect`` (fy ÷ fx) is further than 0.10 from 1 stops the
    stage in every mode. Otherwise ``auto`` resamples above 0.5 px; ``true`` whenever there is a distortion term (a
    no-op otherwise); ``false`` stops the stage above 1.0 px and passes smaller figures through."""
    if _unequal_focal(record):
        return "reject"
    figure = float(record["max_distortion_px"])
    mode = _undistort_name(record["undistort"])
    if mode == "auto":
        return "undistort" if figure > AUTO_LIMIT_PX else "pass_through"
    if mode == "true":
        return "undistort" if has_distortion(record["camera_model"], record["params"]) else "pass_through"
    return "reject" if figure > REJECT_LIMIT_PX else "pass_through"


def rejection_message(record: dict[str, Any]) -> str:
    if _unequal_focal(record):  # wins when the figure is over the limit as well
        return (
            f"the fitted lens has unequal focal lengths (fy/fx = {float(record['focal_aspect']):.2f}; "
            f"{record['camera_model']} fits the two separately, and a fit within {1 - FOCAL_ASPECT_LIMIT:.2f} to "
            f"{1 + FOCAL_ASPECT_LIMIT:.2f} is accepted): on square pixels this fit is not physical. The usual cause "
            "is a level walk that only turns, which leaves one focal length free; set capture.source.camera_model: "
            "RADIAL (one focal length), or record loops at more than one camera height"
        )
    return (
        f"lens distortion of {float(record['max_distortion_px']):.1f} px would be ignored "
        f"({record['camera_model']} lens, undistort: false allows {REJECT_LIMIT_PX:.1f} px; cameras.json is "
        "pinhole-only); set capture.source.undistort: auto to resample the frames instead"
    )


def apply_undistortion(
    frames_dir: Path, cameras_json_paths: Sequence[Path], plan: UndistortPlan, record: dict[str, Any]
) -> dict[str, Any]:
    """S4 §6.3 step 3: originals move to ``frames/distorted/``, resampled frames take their names in
    ``frames/images/``, and each ``cameras.json`` gets the new ``w h fx fy cx cy`` with its poses untouched.

    Every camera must carry the plan's source intrinsics: a model with several distinct distorted cameras is not
    supported. Returns the record with the resampling fields filled in.
    """
    frames_dir = Path(frames_dir)
    images, distorted = frames_dir / "images", frames_dir / "distorted"
    if distorted.exists():
        raise ValueError(f"{distorted} already exists; the capture stage clears it before ingest")
    src_k = (plan.src_width, plan.src_height, plan.fx, plan.fy, plan.cx + plan.x0, plan.cy + plan.y0)
    camera_files = [(Path(p), load_json(p)) for p in cameras_json_paths]
    for path, cams in camera_files:
        for c in cams:
            k = (c["w"], c["h"], c["fx"], c["fy"], c["cx"], c["cy"])
            if not np.allclose(k, src_k, rtol=1e-9, atol=1e-6):
                raise ValueError(
                    f"camera {c['name']!r} in {path} has intrinsics {k}, not the lens's {src_k}; undistortion "
                    "supports one shared camera, not several distinct distorted cameras"
                )
    images.rename(distorted)
    images.mkdir()
    for f in sorted(distorted.iterdir()):
        if f.name.startswith("."):
            continue
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            shutil.copy2(f, images / f.name)  # not a frame; keep it beside the frames
            continue
        out = undistort_image(img, plan)
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if f.suffix.lower() in (".jpg", ".jpeg") else []
        if not cv2.imwrite(str(images / f.name), out, params):
            raise OSError(f"could not write the undistorted frame {images / f.name}")
    for path, cams in camera_files:
        for c in cams:
            c.update({"w": plan.width, "h": plan.height, "fx": plan.fx, "fy": plan.fy, "cx": plan.cx, "cy": plan.cy})
        save_json(path, cams)
    return {
        **record,
        "undistorted": True,
        "size_after": [plan.width, plan.height],
        "valid_area_frac": plan.valid_area_frac,
        "source_used_frac": plan.source_used_frac,
        # Advisory (S4 §6.3): the crop loses output area, or the resampling loses the source's outer field.
        "crop_unsuitable": min(plan.valid_area_frac, plan.source_used_frac) < CROP_UNSUITABLE_BELOW,
    }
