"""Pre-flight: a fast CPU check that a clip or photo folder is fit to build a world from (S4 §6.2).

It predicts what ``ingest`` will keep (plan ruling 8), then tests format, projection, orientation, frame
count, sharpness, soft stretches, exposure, overlap, parallax and loop closure against the §6.2 table
(``DEFAULT_THRESHOLDS``, equal to ``configs/capture.yaml`` ``preflight_thresholds``; a scene's partial
mapping is merged over it key by key). It never raises on a bad file: it reports ``fail`` (ruling 11).
Video projection is checked with the bundled FFmpeg before flat checks use numpy and cv2. Spherical
video uses calibrated, masked views and a rotation-only control instead (S6 §6.7).

Several clips of one place (a ``paths`` source) give one pooled report with an eleventh check, ``join``: the
clips are sampled with the shared stride of ``ingest_clips``, neighbour pairs never span two clips, and
``join`` tells whether every clip shares a view with the others.
"""

from __future__ import annotations

import copy
import json
import os
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from world2.capture.ingest import IMAGE_EXTS, frame_sharpness, frame_stride, video_frame_count
from world2.capture.projection import VideoFormatError, inspect_projection
from world2.capture.settings import CaptureRejected, CaptureSettings

SCHEMA = "world2.preflight/1"
CHECKS = (
    "format",
    "projection",
    "orientation",
    "frame_count",
    "sharpness",
    "soft_run",
    "exposure",
    "overlap",
    "parallax",
    "loop",
)
MULTI_CHECKS = CHECKS + ("join",)  # several clips of one place (S4 §6.2)

DEFAULT_THRESHOLDS: dict[str, dict[str, Any]] = {
    "format": {"warn_min_duration_s": 60},
    "projection": {"fail_aspect": 2.0, "fail_tolerance": 0.02},
    "view_resolution": {"warn_below": 960, "fail_below": 640},
    "masked_fraction": {"warn_above": 0.30, "fail_above": 0.50},
    "spherical_motion": {"min_residual_deg": 1.5, "min_matches": 30, "warn_unlinked_share_above": 0.10},
    "orientation": {},  # warn only: a portrait frame; there is no number to set (plan ruling 41)
    "frame_count": {"warn_below": 150, "fail_below": 80},
    "sharpness": {"warn_share_above": 0.20, "fail_share_above": 0.40},
    "soft_run": {"warn_seconds_above": 2.0},  # warn only: no fail level (plan ruling 39)
    "exposure": {"clipped_pixel_share": 0.10, "warn_share_above": 0.20},
    "overlap": {"warn_median_shift_above": 0.25, "fail_unlinked_share_above": 0.10},
    "parallax": {"warn_rotation_share_above": 0.50, "fail_rotation_share_above": 0.80},
    "loop": {},
    "join": {},  # no number: a link is MIN_LINK_MATCHES matches, as for the loop
}

NOT_CHECKED = [
    "Moving people are not detected: record when nobody walks through the view.",
    "Mirrors and large glass are not detected: keep them out of view or cover them.",
    "Something moved mid-capture is not detected: leave everything in place until the recording ends.",
]

# Internal constants (plan rulings 8–10; documented in docs/01 §6.1). Not config.
MAX_DECODED = 240  # frames decoded at most
CHECK_SIDE = 640  # long side of the frames the image checks run on
SIFT_FEATURES = 2000
LOWE_RATIO = 0.75
MIN_LINK_MATCHES = 30  # ratio-test matches for a neighbour pair to link
ROTATION_INLIER_RATIO = 0.9  # homography inliers ≥ this × fundamental inliers: a pure rotation
# RANSAC threshold in px per 640 px of frame width. Retuned from the plan's 1.0 (ruling 9 allows it):
# at 1.0, codec noise left even a pure turn at a median H/F inlier ratio of 0.87 (< 0.9).
RANSAC_PX_PER_640 = 2.0
LOOP_ENDS = 3  # loop: any of the first 3 kept frames links to any of the last 3
JOIN_SAMPLES = 12  # join: up to 12 kept frames of each clip, evenly spaced, against those of every other clip
CLIP_DARK = 5  # a pixel is clipped when grey ≤ 5 or ≥ 250
CLIP_BRIGHT = 250
_FLOAT_EPS = 1e-9  # keeps the inclusive projection comparison exact at 2 × 1.02


def merge_thresholds(override: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """``DEFAULT_THRESHOLDS`` with a scene's partial mapping merged over it key by key (ruling 2)."""
    merged = copy.deepcopy(DEFAULT_THRESHOLDS)
    for check, values in (override or {}).items():
        if check not in merged:
            known = ", ".join(DEFAULT_THRESHOLDS)
            raise ValueError(f"capture preflight_thresholds: unknown check {check!r} (one of {known})")
        for key, value in (values or {}).items():
            if key not in merged[check]:
                raise ValueError(f"capture preflight_thresholds.{check}: unknown key {key!r}")
            merged[check][key] = value
    return merged


def _entry(name: str, status: str, value: Any, threshold: dict[str, Any], sentence: str) -> dict[str, Any]:
    return {"name": name, "status": status, "value": value, "threshold": threshold, "sentence": sentence}


def _shrink(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = CHECK_SIDE / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


class _Sample:
    """What decoding produced: per sampled frame its sharpness, its 640 px grey copy and its source index."""

    def __init__(self) -> None:
        self.sharp: list[float] = []
        self.grey: list[np.ndarray] = []
        self.index: list[int] = []  # source frame index per sampled frame (a photo's place in the sorted folder)
        self.fps: float = 0.0  # the clip's frame rate; 0.0 when unknown or for photos
        self.size: tuple[int, int] | None = None  # (w, h) of the full-resolution frame
        self.duration_s: float | None = None
        self.total: int = 0  # frames the stride rule (or the folder) would give ingest
        self.photos = False

    def add(self, frame: np.ndarray, index: int) -> None:
        if self.size is None:
            self.size = (int(frame.shape[1]), int(frame.shape[0]))
        self.sharp.append(frame_sharpness(frame))
        self.grey.append(cv2.cvtColor(_shrink(frame), cv2.COLOR_BGR2GRAY))
        self.index.append(index)


def _decode_video(path: Path, settings: CaptureSettings, stride: int | None = None) -> tuple[_Sample | None, str]:
    """Decode the frames ingest would sample; ``stride`` None is one clip's own rule, else the shared stride."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, f"{path.name} does not open as a video; record a phone .mp4 or .mov clip"
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        sample = _Sample()
        sample.fps = fps
        if n > 0:
            stride = frame_stride(n, settings.target_frames) if stride is None else stride
            wanted = list(range(0, n, stride))
            sample.total = len(wanted)
            if len(wanted) > MAX_DECODED:
                wanted = [wanted[int(i)] for i in np.linspace(0, len(wanted) - 1, MAX_DECODED).round()]
            want = set(wanted)
            for idx in range(wanted[-1] + 1):
                if idx in want:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    sample.add(frame, idx)
                elif not cap.grab():
                    break
            sample.duration_s = n / fps if fps > 0 else None
        else:  # unknown length: read the start of the clip frame by frame
            while len(sample.sharp) < MAX_DECODED:
                ok, frame = cap.read()
                if not ok:
                    break
                sample.add(frame, len(sample.sharp))
            sample.total = len(sample.sharp)
        if not sample.sharp:
            return None, f"{path.name} opens but no frame decodes; re-export the clip as H.264 .mp4"
        return sample, ""
    finally:
        cap.release()


def _decode_photos(path: Path) -> tuple[_Sample | None, str]:
    if not path.is_dir():
        return None, f"{path.name} is not a folder of photos; point the source at the folder"
    files = sorted(p for p in path.iterdir() if p.suffix in IMAGE_EXTS and not p.name.startswith("._"))
    picked = [int(i) for i in np.linspace(0, len(files) - 1, MAX_DECODED).round()] if files else []
    picked = list(dict.fromkeys(picked))
    sample = _Sample()
    sample.photos = True
    for i in picked:
        img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if img is not None:
            sample.add(img, i)
    if not sample.sharp:
        return None, f"no readable photo in {path.name}; use .jpg or .png files"
    sample.total = int(round(len(files) * len(sample.sharp) / len(picked)))  # readable images (ruling 8)
    return sample, ""


def _check_format(
    path: Path, kind: str, settings: CaptureSettings, th: dict[str, Any], stride: int | None = None
) -> tuple[dict, _Sample | None]:
    try:
        sample, why = _decode_photos(path) if kind == "photos" else _decode_video(path, settings, stride)
    except Exception as e:  # pre-flight never raises on a bad file (ruling 11)
        sample, why = None, f"{path.name} could not be read ({type(e).__name__}); check the file"
    if sample is None:
        return _entry("format", "fail", None, th, why), None
    if sample.photos:
        return _entry("format", "pass", None, th, "the photos open; duration does not apply to a photo folder"), sample
    dur = sample.duration_s
    limit = float(th["warn_min_duration_s"])
    if dur is not None and dur < limit:
        msg = f"the clip is {dur:.0f} s long, under {limit:.0f} s; walk the place more slowly or cover more of it"
        return _entry("format", "warn", round(dur, 2), th, msg), sample
    shown = "unknown" if dur is None else f"{dur:.0f} s"
    return _entry("format", "pass", None if dur is None else round(dur, 2), th, f"the clip opens; {shown} long"), sample


def _check_projection(sample: _Sample, th: dict[str, Any], settings: CaptureSettings) -> dict:
    assert sample.size is not None
    w, h = sample.size
    aspect = w / h
    target = float(th["fail_aspect"])
    if not sample.photos and settings.provenance and settings.projection == "pinhole":
        return _entry("projection", "pass", round(aspect, 4), th, "Verified flat export and matching SHA-256.")
    if abs(aspect - target) <= float(th["fail_tolerance"]) * target + _FLOAT_EPS:
        return _entry("projection", "fail", round(aspect, 4), th, "equirectangular 360 footage is not supported")
    return _entry("projection", "pass", round(aspect, 4), th, f"the frames are {w} × {h}, a flat projection")


def _check_orientation(sample: _Sample, th: dict[str, Any]) -> dict:
    """Warn when the decoded frame (after a phone clip's rotation) is taller than wide; never ``fail``."""
    if sample.photos:
        return _entry("orientation", "not_checked", None, th, "a photo folder may mix orientations")
    assert sample.size is not None
    w, h = sample.size
    if h > w:
        msg = (
            f"the frames are {w} × {h}, portrait: a portrait frame sees less to each side, so a close wall can "
            "fill it and frames stop linking; hold the phone in landscape (the capture guide)"
        )
        return _entry("orientation", "warn", [w, h], th, msg)
    return _entry("orientation", "pass", [w, h], th, f"the frames are {w} × {h}, not portrait")


def _kept_count(sample: _Sample, min_sharpness: float) -> int:
    if sample.photos:
        return sample.total  # ingest does not blur-filter photos
    kept = sum(s >= min_sharpness for s in sample.sharp)
    return int(round(kept * sample.total / len(sample.sharp)))


def _check_frame_count(kept: int, th: dict[str, Any]) -> dict:
    fail, warn = int(th["fail_below"]), int(th["warn_below"])
    if kept < fail:
        msg = f"only {kept} frames would be kept, under {fail}; record a longer, steadier clip"
        return _entry("frame_count", "fail", kept, th, msg)
    if kept < warn:
        msg = f"{kept} frames would be kept, under {warn}; a longer or slower walk gives a better world"
        return _entry("frame_count", "warn", kept, th, msg)
    return _entry("frame_count", "pass", kept, th, f"{kept} frames would be kept")


def _blurred_share(sample: _Sample, min_sharpness: float) -> float:
    return float(np.mean([s < min_sharpness for s in sample.sharp]))


def _check_sharpness(blurred_share: float, min_sharpness: float, th: dict[str, Any]) -> dict:
    share = round(blurred_share, 4)
    status = "fail" if share > th["fail_share_above"] else "warn" if share > th["warn_share_above"] else "pass"
    msg = f"{share:.0%} of sampled frames are blurred (sharpness under {min_sharpness:g})"
    if status != "pass":
        msg += "; move more slowly, add light, hold the phone steady, and stay back from plain walls and doors"
    return _entry("sharpness", status, share, th, msg)


def _soft_runs(sample: _Sample, min_sharpness: float) -> list[tuple[float, float]]:
    """``(start_s, end_s)`` of every maximal run of consecutive sampled frames under ``min_sharpness``.

    A run ends where the next sampled frame starts, or at the clip's end when no later frame was decoded.
    """
    assert sample.duration_s is not None and sample.fps > 0
    runs: list[tuple[float, float]] = []
    start: int | None = None
    for k, s in enumerate(sample.sharp):
        if s < min_sharpness and start is None:
            start = k
        elif s >= min_sharpness and start is not None:
            runs.append((sample.index[start] / sample.fps, sample.index[k] / sample.fps))
            start = None
    if start is not None:
        runs.append((sample.index[start] / sample.fps, sample.duration_s))
    return runs


def _check_soft_run(
    clips: list[tuple[str, _Sample]], min_sharpness: float, th: dict[str, Any]
) -> tuple[dict, list[dict[str, Any]]]:
    """The longest soft stretch of any clip (runs never span two clips) and every stretch over the warn limit."""
    if any(s.photos for _, s in clips):
        return _entry("soft_run", "not_checked", None, th, "a photo folder has no timeline"), []
    if any(s.fps <= 0 or s.duration_s is None for _, s in clips):
        return _entry("soft_run", "not_checked", None, th, "the clip's frame rate is unknown"), []
    limit = float(th["warn_seconds_above"])
    runs: list[dict[str, Any]] = [
        {"clip": name, "start_s": round(a, 2), "end_s": round(b, 2), "seconds": round(b - a, 2)}
        for name, sample in clips
        for a, b in _soft_runs(sample, min_sharpness)
    ]
    value = max((r["seconds"] for r in runs), default=0.0)
    listed = [r for r in runs if r["seconds"] > limit]
    if not listed:
        return _entry("soft_run", "pass", value, th, f"the longest stretch without a sharp frame is {value:.1f} s"), []
    worst = max(listed, key=lambda r: r["seconds"])  # the first of the longest
    span = f"{worst['start_s']:.1f}–{worst['end_s']:.1f} s"
    msg = f"{worst['clip']} has no sharp frame for {worst['seconds']:.1f} s ({span})"
    k = len(listed) - 1
    if k == 1:
        msg += f", and {k} more stretch run over {limit:g} s"
    elif k > 1:
        msg += f", and {k} more stretches run over {limit:g} s"
    msg += (
        "; COLMAP can lose the walk there: stay back from plain walls and doors, keep furniture or an edge in view, "
        "and slow down"
    )
    return _entry("soft_run", "warn", value, th, msg), listed


def _exposed_share(sample: _Sample, clipped_pixel_share: float) -> float:
    """The share of sampled frames with more than ``clipped_pixel_share`` of their pixels clipped."""
    clipped = [float(np.mean((g <= CLIP_DARK) | (g >= CLIP_BRIGHT))) for g in sample.grey]
    return float(np.mean([c > clipped_pixel_share for c in clipped]))


def _check_exposure(exposed_share: float, th: dict[str, Any]) -> dict:
    share = round(exposed_share, 4)
    status = "warn" if share > th["warn_share_above"] else "pass"
    msg = f"{share:.0%} of sampled frames are badly over- or under-exposed"
    if status == "warn":
        msg += "; avoid pointing at windows and lamps, and lock exposure"
    return _entry("exposure", status, share, th, msg)


class _Matcher:
    """SIFT features per kept frame and neighbour-pair tests (ruling 9), computed lazily and cached."""

    def __init__(self, grey: list[np.ndarray]) -> None:
        self.grey = grey
        self.sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)  # type: ignore[attr-defined]
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.feats: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}

    def features(self, i: int) -> tuple[np.ndarray, np.ndarray | None]:
        if i not in self.feats:
            kps, desc = self.sift.detectAndCompute(self.grey[i], None)
            pts = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
            self.feats[i] = (pts, desc)
        return self.feats[i]

    def matches(self, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        pa, da = self.features(i)
        pb, db = self.features(j)
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        pairs = (p for p in self.bf.knnMatch(da, db, k=2) if len(p) == 2)
        good = [m for m, n in pairs if m.distance < LOWE_RATIO * n.distance]
        return pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]

    def links(self, i: int, j: int) -> bool:
        return len(self.matches(i, j)[0]) >= MIN_LINK_MATCHES


def _pair_tests(m: _Matcher) -> list[dict[str, Any]]:
    """Per neighbour pair: linked, feature shift and whether a pure rotation explains it."""
    pairs = []
    for i in range(len(m.grey) - 1):
        a, b = m.matches(i, i + 1)
        if len(a) < MIN_LINK_MATCHES:
            pairs.append({"linked": False})
            continue
        width = m.grey[i].shape[1]
        shift = float(np.median(np.linalg.norm(b - a, axis=1))) / width
        thr = RANSAC_PX_PER_640 * width / 640.0
        _, hmask = cv2.findHomography(a, b, cv2.RANSAC, thr)
        _, fmask = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, thr, 0.999)
        if fmask is None:  # no fundamental matrix: the pair says nothing about rotation versus travel
            pairs.append({"linked": True, "shift": shift, "rotation": None})
            continue
        h_in = int(hmask.sum()) if hmask is not None else 0
        f_in = int(fmask.sum())
        pairs.append({"linked": True, "shift": shift, "rotation": h_in >= ROTATION_INLIER_RATIO * f_in})
    return pairs


def _check_overlap(pairs: list[dict[str, Any]], th: dict[str, Any]) -> dict:
    if not pairs:
        why = "fewer than 2 frames would be kept, so overlap is not measured"
        return _entry("overlap", "not_checked", None, th, why)
    unlinked = round(sum(not p["linked"] for p in pairs) / len(pairs), 4)
    shifts = [p["shift"] for p in pairs if p["linked"]]
    median = round(float(np.median(shifts)), 4) if shifts else None
    value = {"unlinked_share": unlinked, "median_shift": median}
    if unlinked > th["fail_unlinked_share_above"]:
        msg = f"{unlinked:.0%} of neighbouring frames share too few features; move more slowly so views overlap"
        return _entry("overlap", "fail", value, th, msg)
    if median is not None and median > th["warn_median_shift_above"]:
        msg = f"neighbouring frames shift by {median:.0%} of the width; slow down or turn more gently"
        return _entry("overlap", "warn", value, th, msg)
    shown = "n/a" if median is None else f"{median:.1%}"
    return _entry("overlap", "pass", value, th, f"neighbouring frames overlap (median shift {shown} of the width)")


def _check_parallax(pairs: list[dict[str, Any]], th: dict[str, Any]) -> dict:
    # A linked pair with no fundamental-matrix model (``rotation`` None) is left out of the share.
    linked = [p for p in pairs if p["linked"] and p["rotation"] is not None]
    if not linked:
        why = "no neighbouring frames link with a fitted motion model, so parallax is not measured"
        return _entry("parallax", "not_checked", None, th, why)
    share = round(sum(p["rotation"] for p in linked) / len(linked), 4)
    if share > th["fail_rotation_share_above"]:
        return _entry("parallax", "fail", share, th, "the camera turns but does not travel")
    if share > th["warn_rotation_share_above"]:
        msg = f"{share:.0%} of moves are turns on the spot; walk sideways around the place instead of pivoting"
        return _entry("parallax", "warn", share, th, msg)
    return _entry("parallax", "pass", share, th, f"the camera travels ({share:.0%} of moves are turns on the spot)")


def _check_loop(m: _Matcher, th: dict[str, Any]) -> dict:
    n = len(m.grey)
    if n < 2 * LOOP_ENDS:
        why = f"fewer than {2 * LOOP_ENDS} frames would be kept, so the loop is not measured"
        return _entry("loop", "not_checked", None, th, why)
    closed = any(m.links(i, j) for i in range(LOOP_ENDS) for j in range(n - LOOP_ENDS, n))
    if closed:
        return _entry("loop", "pass", True, th, "the end of the walk sees the start again: the loop closes")
    msg = "the end of the walk does not see the start; finish where you began, facing the same way"
    return _entry("loop", "warn", False, th, msg)


def _analysis_error(e: Exception) -> str:
    detail = " ".join(str(e).split()) or "no message"
    return f"not measured: the image analysis raised an error ({type(e).__name__}: {detail})"


def _kept_grey(sample: _Sample, min_sharpness: float) -> list[np.ndarray]:
    """The 640 px grey copies of the sampled frames ingest would keep."""
    return [g for g, s in zip(sample.grey, sample.sharp, strict=True) if sample.photos or s >= min_sharpness]


def _safe_loop(m: _Matcher, th: dict[str, Any]) -> dict:
    try:
        return _check_loop(m, th)
    except Exception as e:  # a feature error makes the loop not_checked (ruling 11)
        return _entry("loop", "not_checked", None, th, _analysis_error(e))


def _single_checks(
    source: Path, kind: str, settings: CaptureSettings, th: dict[str, Any]
) -> tuple[list[dict], list[dict[str, Any]]]:
    """The checks of ``CHECKS`` for one clip or photo folder, and its soft stretches over the warn limit."""
    fmt, sample = _check_format(source, kind, settings, th["format"])
    checks = [fmt]
    if sample is None:
        why = "the file did not pass the format check"
        return checks + [_entry(name, "not_checked", None, th[name], why) for name in CHECKS[1:]], []
    ms = settings.min_sharpness
    matcher = _Matcher(_kept_grey(sample, ms))
    soft, soft_runs = _check_soft_run([(source.name, sample)], ms, th["soft_run"])
    checks += [
        _check_projection(sample, th["projection"], settings),
        _check_orientation(sample, th["orientation"]),
        _check_frame_count(_kept_count(sample, ms), th["frame_count"]),
        _check_sharpness(_blurred_share(sample, ms), ms, th["sharpness"]),
        soft,
        _check_exposure(_exposed_share(sample, th["exposure"]["clipped_pixel_share"]), th["exposure"]),
    ]
    try:
        pairs = _pair_tests(matcher)
    except Exception as e:  # a feature or RANSAC error makes the two pair checks not_checked (ruling 11)
        why = _analysis_error(e)
        checks += [_entry(n, "not_checked", None, th[n], why) for n in ("overlap", "parallax")]
    else:
        checks += [_check_overlap(pairs, th["overlap"]), _check_parallax(pairs, th["parallax"])]
    checks.append(_safe_loop(matcher, th["loop"]))
    return checks, soft_runs


# ------------------------------------------------------------------------------------- several clips
def _pooled(shares: list[float], samples: list[_Sample]) -> float:
    """Per-clip shares weighted by each clip's ``_Sample.total`` (for one clip, exactly its own share)."""
    total = sum(s.total for s in samples)
    if total == 0:
        return 0.0
    return sum(share * (s.total / total) for share, s in zip(shares, samples, strict=True))


def _pool_format(samples: list[_Sample], th: dict[str, Any]) -> dict:
    """Every clip opened: the warn limit applies to the summed duration."""
    durations = [s.duration_s for s in samples]
    if any(d is None for d in durations):
        return _entry("format", "pass", None, th, "every clip opens; the length of at least one is unknown")
    total = sum(d for d in durations if d is not None)
    limit = float(th["warn_min_duration_s"])
    if total < limit:
        msg = f"the clips are {total:.0f} s long in all, under {limit:.0f} s; walk more slowly or cover more"
        return _entry("format", "warn", round(total, 2), th, msg)
    return _entry("format", "pass", round(total, 2), th, f"every clip opens; {total:.0f} s long in all")


def _pool_projection(names: list[str], samples: list[_Sample], th: dict[str, Any], settings: CaptureSettings) -> dict:
    entries = [_check_projection(s, th, settings) for s in samples]
    worst = "fail" if any(e["status"] == "fail" for e in entries) else "pass"
    named = [f"{n}: {e['sentence']}" for n, e in zip(names, entries, strict=True) if e["status"] == worst]
    return _entry("projection", worst, [e["value"] for e in entries], th, "; ".join(named))


def _pool_orientation(names: list[str], samples: list[_Sample], th: dict[str, Any]) -> dict:
    entries = [_check_orientation(s, th) for s in samples]
    worst = "warn" if any(e["status"] == "warn" for e in entries) else "pass"
    named = [f"{n}: {e['sentence']}" for n, e in zip(names, entries, strict=True) if e["status"] == worst]
    return _entry("orientation", worst, [e["value"] for e in entries], th, "; ".join(named))


def _pool_loop(names: list[str], entries: list[dict], th: dict[str, Any]) -> dict:
    """``warn`` when a clip warns, else ``pass`` when a clip closes, else ``not_checked``."""
    value = [e["value"] for e in entries]
    warned = [n for n, e in zip(names, entries, strict=True) if e["status"] == "warn"]
    closed = [n for n, e in zip(names, entries, strict=True) if e["status"] == "pass"]
    if warned:
        msg = f"the end of the walk does not see its start in {', '.join(warned)}; finish each loop where you began"
        return _entry("loop", "warn", value, th, msg)
    if closed:
        return _entry("loop", "pass", value, th, f"the loop closes in {', '.join(closed)}")
    why = "; ".join(f"{n}: {e['sentence']}" for n, e in zip(names, entries, strict=True))
    return _entry("loop", "not_checked", value, th, why)


def _check_join(names: list[str], kept: list[list[np.ndarray]], th: dict[str, Any]) -> dict:
    """Whether every clip is linked to the first through shared views (never ``fail``)."""
    if len(names) < 2:
        return _entry("join", "not_checked", None, th, "a single clip: there is no other clip to join")
    frames: list[np.ndarray] = []
    spans: list[range] = []
    for grey in kept:  # up to JOIN_SAMPLES kept frames of each clip, evenly spaced
        picks = sorted({int(i) for i in np.linspace(0, len(grey) - 1, JOIN_SAMPLES).round()}) if grey else []
        spans.append(range(len(frames), len(frames) + len(picks)))
        frames += [grey[i] for i in picks]
    m = _Matcher(frames)
    links: list[list[str]] = []
    neighbours: dict[int, set[int]] = {c: set() for c in range(len(names))}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if any(m.links(i, j) for i in spans[a] for j in spans[b]):  # stops at the first link
                links.append([names[a], names[b]])
                neighbours[a].add(b)
                neighbours[b].add(a)
    reached, queue = {0}, deque([0])
    while queue:
        for c in sorted(neighbours[queue.popleft()] - reached):
            reached.add(c)
            queue.append(c)
    unjoined = [n for c, n in enumerate(names) if c not in reached]
    value = {"links": links, "unjoined": unjoined}
    if not unjoined:
        return _entry("join", "pass", value, th, "every clip shares views with the others: one model can hold them")
    one = len(unjoined) == 1
    msg = (
        f"{', '.join(unjoined)} {'shares' if one else 'share'} no view with {names[0]} or a clip joined to it; "
        f"COLMAP may build a separate model for {'it' if one else 'them'}; let each loop cover part of another's route"
    )
    return _entry("join", "warn", value, th, msg)


def _clip_entry(name: str, frames: int, sample: _Sample | None, min_sharpness: float, loop: str) -> dict[str, Any]:
    return {
        "name": name,
        "duration_s": None if sample is None or sample.duration_s is None else round(sample.duration_s, 2),
        "frames": frames,
        "sampled": None if sample is None else sample.total,
        "kept": None if sample is None else _kept_count(sample, min_sharpness),
        "blurred_share": None if sample is None else round(_blurred_share(sample, min_sharpness), 4),
        "loop": loop,
    }


def _multi_checks(
    paths: list[Path], kind: str, settings: CaptureSettings, th: dict[str, Any]
) -> tuple[list[dict], list[dict[str, Any]], list[dict[str, Any]]]:
    """The eleven pooled checks, the per-clip entries and the soft stretches for several clips of one place."""
    ms = settings.min_sharpness
    names = [p.name for p in paths]
    counts = [video_frame_count(p) for p in paths]
    stride = frame_stride(sum(counts), settings.target_frames)  # the shared stride of ingest_clips
    formats = [_check_format(p, kind, settings, th["format"], stride) for p in paths]
    samples = [s for _, s in formats if s is not None]
    if len(samples) < len(paths):
        bad = [e for e, s in formats if s is None]
        value = [n for n, (_, s) in zip(names, formats, strict=True) if s is None]
        checks = [_entry("format", "fail", value, th["format"], "; ".join(e["sentence"] for e in bad))]
        why = "a clip did not pass the format check"
        checks += [_entry(name, "not_checked", None, th[name], why) for name in MULTI_CHECKS[1:]]
        clips = [_clip_entry(n, c, s, ms, "not_checked") for n, c, (_, s) in zip(names, counts, formats, strict=True)]
        return checks, clips, []
    kept = [_kept_grey(s, ms) for s in samples]
    matchers = [_Matcher(grey) for grey in kept]
    clipped = th["exposure"]["clipped_pixel_share"]
    soft, soft_runs = _check_soft_run(list(zip(names, samples, strict=True)), ms, th["soft_run"])
    checks = [
        _pool_format(samples, th["format"]),
        _pool_projection(names, samples, th["projection"], settings),
        _pool_orientation(names, samples, th["orientation"]),
        _check_frame_count(sum(_kept_count(s, ms) for s in samples), th["frame_count"]),
        _check_sharpness(_pooled([_blurred_share(s, ms) for s in samples], samples), ms, th["sharpness"]),
        soft,
        _check_exposure(_pooled([_exposed_share(s, clipped) for s in samples], samples), th["exposure"]),
    ]
    try:
        pairs = [pair for m in matchers for pair in _pair_tests(m)]  # once per clip: no pair spans two clips
    except Exception as e:  # ruling 11, as for one clip
        why = _analysis_error(e)
        checks += [_entry(n, "not_checked", None, th[n], why) for n in ("overlap", "parallax")]
    else:
        checks += [_check_overlap(pairs, th["overlap"]), _check_parallax(pairs, th["parallax"])]
    loops = [_safe_loop(m, th["loop"]) for m in matchers]
    checks.append(_pool_loop(names, loops, th["loop"]))
    try:
        checks.append(_check_join(names, kept, th["join"]))
    except Exception as e:
        checks.append(_entry("join", "not_checked", None, th["join"], _analysis_error(e)))
    clips = [
        _clip_entry(n, c, s, ms, loop["status"]) for n, c, s, loop in zip(names, counts, samples, loops, strict=True)
    ]
    return checks, clips, soft_runs


def projection_report(source: Path | Sequence[Path], kind: str, settings: CaptureSettings) -> dict[str, Any] | None:
    """Return early on a non-flat or unresolved video, even with supplied poses or report-only preflight."""
    if kind != "video":
        return None
    t0 = time.perf_counter()
    th = merge_thresholds(settings.preflight_thresholds)
    if isinstance(source, (str, os.PathLike)):
        single, paths = True, [Path(source)]
    else:
        single, paths = False, [Path(p) for p in source]
    checks = CHECKS if single else MULTI_CHECKS
    for path in paths:
        try:
            projection, evidence = inspect_projection(path, settings)
            if projection == "pinhole":
                continue
            if not single:
                raise CaptureRejected("A spherical projection needs one stitched .mp4 under path or capture.")
        except CaptureRejected as exc:
            resolution, status = "unresolved", "fail"
            name = "format" if isinstance(exc, VideoFormatError) else "projection"
            reason = f"{path.name} — {exc}"
        else:
            resolution, status, name = projection, "warn", "projection"
            reason = "Confirmed equirectangular projection. Supplied poses cannot establish translated support."
        entries = []
        for key in checks:
            if key == name:
                entries.append(_entry(key, status, resolution, th[key], reason))
            elif key == "format":
                entries.append(_entry(key, "pass", None, th[key], "The first frame decodes."))
            else:
                entries.append(_entry(key, "not_checked", None, th[key], "Flat preflight does not apply."))
        report: dict[str, Any] = {
            "schema": SCHEMA,
            "source": ", ".join(p.name for p in paths),
            "kind": kind,
            "status": status,
            "projection": resolution,
            "checks": entries,
            "soft_runs": [],
            "not_checked": list(NOT_CHECKED),
            "seconds": round(time.perf_counter() - t0, 3),
        }
        if resolution == "equirectangular":
            report["export_sha256"] = evidence.export_sha256
            report["width"] = evidence.width
            report["source"] = "stitched export"
        if not single:
            report["clips"] = [_clip_entry(p.name, 0, None, settings.min_sharpness, "not_checked") for p in paths]
        return report
    return None


def spherical_limits(
    width: int, fov_deg: float, masked_frac: float, th: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare before rounding, including all directions before dropping masked views."""
    pixels = width * fov_deg / 360
    r = th["view_resolution"]
    status = "fail" if pixels < r["fail_below"] else "warn" if pixels < r["warn_below"] else "pass"
    msg = f"Effective view resolution is {pixels:g} pixels."
    if status != "pass":
        msg += " Use a higher resolution stitched export."
    resolution = _entry("view_resolution", status, pixels, r, msg)
    m = th["masked_fraction"]
    status = "fail" if masked_frac > m["fail_above"] else "warn" if masked_frac > m["warn_above"] else "pass"
    msg = f"Masks exclude {masked_frac:.1%} of cut pixels."
    if status != "pass":
        msg += " Recheck camera orientation and retake with the operator below the camera."
    return resolution, _entry("masked_fraction", status, masked_frac, m, msg)


def _spherical_checks(path: Path, width: int, settings: CaptureSettings, th: dict[str, dict[str, Any]]) -> list[dict]:
    from world2.capture.spherical_motion import scan_walk

    limits = spherical_limits(width, settings.views.fov_deg, 0, th)
    if limits[0]["status"] == "fail":
        return [limits[0]]
    motion = th["spherical_motion"]
    try:
        walk = scan_walk(path, settings, motion["min_matches"])
    except (cv2.error, ValueError, CaptureRejected, np.linalg.LinAlgError):
        return [
            limits[0],
            _entry("parallax", "fail", None, motion, "Cannot analyse motion. Check the export and walk."),
        ]
    checks = list(spherical_limits(width, settings.views.fov_deg, float(np.mean(walk.masked)), th))
    possible = walk.retained >= 2 and walk.retained / walk.sampled >= settings.min_registered_frac
    msg = f"Extraction keeps {walk.retained} of {walk.sampled} panoramas. {walk.blurred} are blurred."
    if not possible:
        msg += " Too few positions can register. Check the mask and retake a sharper walk."
    counts = {"sampled": walk.sampled, "retained": walk.retained, "blurred": walk.blurred}
    required = {"min_registered_frac": settings.min_registered_frac, "min_positions": 2}
    checks.append(_entry("retained_panoramas", "pass" if possible else "fail", counts, required, msg))
    if walk.sharpness:
        blurry = float(np.mean(np.asarray(walk.sharpness) < settings.min_sharpness))
        clipped = float(np.mean(np.asarray(walk.clipped) > th["exposure"]["clipped_pixel_share"]))
        checks.append(_check_sharpness(blurry, settings.min_sharpness, th["sharpness"]))
        checks.append(_check_exposure(clipped, th["exposure"]))
    else:
        reason = "No usable level views. Check blur, the level ring and the mask."
        checks.append(_entry("sharpness", "fail", None, th["sharpness"], reason))
    matched = [r for r in walk.residuals if r is not None]
    unlinked = 1 - len(matched) / max(len(walk.residuals), 1)
    weak = unlinked > motion["warn_unlinked_share_above"]
    msg = f"{len(matched)} of {len(walk.residuals)} neighbouring positions share features across directions."
    if weak:
        msg += " Slow down and include more textured surfaces."
    checks.append(_entry("overlap", "warn" if weak else "pass", {"unlinked_share": unlinked}, motion, msg))
    translated = sum(r >= motion["min_residual_deg"] for r in matched)
    turns = 1 - translated / max(len(walk.residuals), 1)
    limits_p = th["parallax"]
    status = "pass"
    if not translated or turns > limits_p["fail_rotation_share_above"]:
        status = "fail"
    elif turns > limits_p["warn_rotation_share_above"]:
        status = "warn"
    msg = f"{translated} neighbouring pairs show translation after compensating for rotation."
    if status != "pass":
        msg += " Retake the walk with sideways movement across the room. Avoid pivoting in place."
    value = {"translated_pairs": translated, "matched_pairs": len(matched), "residuals_deg": walk.residuals}
    checks.append(_entry("parallax", status, value, {**motion, **limits_p}, msg))
    msg = "The end sees the start." if walk.loop else "Finish the walk near the starting point so the loop closes."
    checks.append(_entry("loop", "pass" if walk.loop else "warn", walk.loop, th["loop"], msg))
    return checks


def run_preflight(source: Path | Sequence[Path], kind: str, settings: CaptureSettings) -> dict[str, Any]:
    """The pre-flight report for a ``video`` file or a ``photos`` folder (schema ``world2.preflight/1``).

    A sequence of clips (a ``paths`` source, also of one clip) gives the pooled report: the checks of
    ``MULTI_CHECKS`` and a ``clips`` list. Every report lists its soft stretches over the warn limit
    (``soft_runs``: clip, start, end and length in seconds; ``[]`` when none or when not checked).
    """
    t0 = time.perf_counter()
    th = merge_thresholds(settings.preflight_thresholds)
    early = projection_report(source, kind, settings)
    if early is not None:
        if early["projection"] == "equirectangular":
            assert isinstance(source, (str, os.PathLike))
            sphere = [
                _entry("format", "pass", None, {}, "The stitched export decodes."),
                _entry("projection", "pass", "equirectangular", th["projection"], "Confirmed equirectangular video."),
            ]
            sphere.extend(_spherical_checks(Path(source), early["width"], settings, th))
            early["checks"] = sphere
            early["status"] = max((c["status"] for c in sphere), key=["pass", "warn", "fail"].index)
            early["seconds"] = round(time.perf_counter() - t0, 3)
        return early
    clips: list[dict[str, Any]] | None = None
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        name = path.name
        checks, soft_runs = _single_checks(path, kind, settings, th)
    else:
        paths = [Path(p) for p in source]
        if not paths:
            raise ValueError("run_preflight: no clip given")
        name = ", ".join(p.name for p in paths)
        checks, clips, soft_runs = _multi_checks(paths, kind, settings, th)
    statuses = {c["status"] for c in checks}
    status = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "source": name,
        "kind": kind,
        "status": status,
        "seconds": round(time.perf_counter() - t0, 3),
        "checks": checks,
        "soft_runs": soft_runs,
        "not_checked": list(NOT_CHECKED),
    }
    if clips is not None:
        report["clips"] = clips
    return report


def failed_checks(report: dict[str, Any]) -> list[str]:
    return [c["name"] for c in report["checks"] if c["status"] == "fail"]


def write_preflight(report: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(path)
    return path
