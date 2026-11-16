"""Pre-flight: a fast CPU check that a clip or photo folder is fit to build a world from (S4 §6.2).

It predicts what ``ingest`` will keep (plan ruling 8), then tests format, projection, frame count,
sharpness, exposure, overlap, parallax and loop closure against the §6.2 table (``DEFAULT_THRESHOLDS``,
equal to ``configs/capture.yaml`` ``preflight_thresholds``; a scene's partial mapping is merged over it
key by key). It never raises on a bad file: it reports ``fail`` (ruling 11). numpy and cv2 only.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from world2.capture.ingest import IMAGE_EXTS
from world2.capture.settings import CaptureSettings

SCHEMA = "world2.preflight/1"
CHECKS = ("format", "projection", "frame_count", "sharpness", "exposure", "overlap", "parallax", "loop")

DEFAULT_THRESHOLDS: dict[str, dict[str, Any]] = {
    "format": {"warn_min_duration_s": 60},
    "projection": {"fail_aspect": 2.0, "fail_tolerance": 0.02},
    "frame_count": {"warn_below": 150, "fail_below": 80},
    "sharpness": {"warn_share_above": 0.20, "fail_share_above": 0.40},
    "exposure": {"clipped_pixel_share": 0.10, "warn_share_above": 0.20},
    "overlap": {"warn_median_shift_above": 0.25, "fail_unlinked_share_above": 0.10},
    "parallax": {"warn_rotation_share_above": 0.50, "fail_rotation_share_above": 0.80},
    "loop": {},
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
CLIP_DARK = 5  # a pixel is clipped when grey ≤ 5 or ≥ 250
CLIP_BRIGHT = 250
_FLOAT_EPS = 1e-9  # keeps the inclusive projection comparison exact at 2 × 1.02


def merge_thresholds(override: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """``DEFAULT_THRESHOLDS`` with a scene's partial mapping merged over it key by key (ruling 2)."""
    merged = copy.deepcopy(DEFAULT_THRESHOLDS)
    for check, values in (override or {}).items():
        if check not in merged:
            raise ValueError(f"capture preflight_thresholds: unknown check {check!r} (one of {', '.join(CHECKS)})")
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


def _sharpness(frame: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


class _Sample:
    """What decoding produced: per sampled frame its sharpness and its 640 px grey copy."""

    def __init__(self) -> None:
        self.sharp: list[float] = []
        self.grey: list[np.ndarray] = []
        self.size: tuple[int, int] | None = None  # (w, h) of the full-resolution frame
        self.duration_s: float | None = None
        self.total: int = 0  # frames the stride rule (or the folder) would give ingest
        self.photos = False

    def add(self, frame: np.ndarray) -> None:
        if self.size is None:
            self.size = (int(frame.shape[1]), int(frame.shape[0]))
        self.sharp.append(_sharpness(frame))
        self.grey.append(cv2.cvtColor(_shrink(frame), cv2.COLOR_BGR2GRAY))


def _decode_video(path: Path, settings: CaptureSettings) -> tuple[_Sample | None, str]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None, f"{path.name} does not open as a video; record a phone .mp4 or .mov clip"
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        sample = _Sample()
        if n > 0:
            stride = max(1, n // max(settings.target_frames, 1))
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
                    sample.add(frame)
                elif not cap.grab():
                    break
            sample.duration_s = n / fps if fps > 0 else None
        else:  # unknown length: read the start of the clip frame by frame
            while len(sample.sharp) < MAX_DECODED:
                ok, frame = cap.read()
                if not ok:
                    break
                sample.add(frame)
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
    picked = [files[int(i)] for i in np.linspace(0, len(files) - 1, MAX_DECODED).round()] if files else []
    picked = list(dict.fromkeys(picked))
    sample = _Sample()
    sample.photos = True
    for f in picked:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is not None:
            sample.add(img)
    if not sample.sharp:
        return None, f"no readable photo in {path.name}; use .jpg or .png files"
    sample.total = int(round(len(files) * len(sample.sharp) / len(picked)))  # readable images (ruling 8)
    return sample, ""


def _check_format(path: Path, kind: str, settings: CaptureSettings, th: dict[str, Any]) -> tuple[dict, _Sample | None]:
    if kind == "video" and path.suffix.lower() == ".insv":
        msg = f"{path.name} is an Insta360 .insv file; export it to a flat .mp4 first"
        return _entry("format", "fail", path.suffix, th, msg), None
    try:
        sample, why = _decode_photos(path) if kind == "photos" else _decode_video(path, settings)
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


def _check_projection(sample: _Sample, th: dict[str, Any]) -> dict:
    assert sample.size is not None
    w, h = sample.size
    aspect = w / h
    target = float(th["fail_aspect"])
    if abs(aspect - target) <= float(th["fail_tolerance"]) * target + _FLOAT_EPS:  # inclusive: "within 2 %"
        return _entry("projection", "fail", round(aspect, 4), th, "equirectangular 360 footage is not supported")
    return _entry("projection", "pass", round(aspect, 4), th, f"the frames are {w} × {h}, a flat projection")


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


def _check_sharpness(sample: _Sample, min_sharpness: float, th: dict[str, Any]) -> dict:
    share = round(float(np.mean([s < min_sharpness for s in sample.sharp])), 4)
    status = "fail" if share > th["fail_share_above"] else "warn" if share > th["warn_share_above"] else "pass"
    msg = f"{share:.0%} of sampled frames are blurred (sharpness under {min_sharpness:g})"
    if status != "pass":
        msg += "; move more slowly, add light and hold the phone steady"
    return _entry("sharpness", status, share, th, msg)


def _check_exposure(sample: _Sample, th: dict[str, Any]) -> dict:
    clipped = [float(np.mean((g <= CLIP_DARK) | (g >= CLIP_BRIGHT))) for g in sample.grey]
    share = round(float(np.mean([c > th["clipped_pixel_share"] for c in clipped])), 4)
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


def run_preflight(source: Path, kind: str, settings: CaptureSettings) -> dict[str, Any]:
    """The pre-flight report for a ``video`` file or a ``photos`` folder (schema ``world2.preflight/1``)."""
    t0 = time.perf_counter()
    source = Path(source)
    th = merge_thresholds(settings.preflight_thresholds)
    fmt, sample = _check_format(source, kind, settings, th["format"])
    checks = [fmt]
    if sample is None:
        why = "the file did not pass the format check"
        checks += [_entry(name, "not_checked", None, th[name], why) for name in CHECKS[1:]]
    else:
        keep = [i for i, s in enumerate(sample.sharp) if sample.photos or s >= settings.min_sharpness]
        matcher = _Matcher([sample.grey[i] for i in keep])
        checks += [
            _check_projection(sample, th["projection"]),
            _check_frame_count(_kept_count(sample, settings.min_sharpness), th["frame_count"]),
            _check_sharpness(sample, settings.min_sharpness, th["sharpness"]),
            _check_exposure(sample, th["exposure"]),
        ]
        try:
            pairs = _pair_tests(matcher)
        except Exception as e:  # a feature or RANSAC error makes the two pair checks not_checked (ruling 11)
            why = _analysis_error(e)
            checks += [_entry(n, "not_checked", None, th[n], why) for n in ("overlap", "parallax")]
        else:
            checks += [_check_overlap(pairs, th["overlap"]), _check_parallax(pairs, th["parallax"])]
        try:
            checks.append(_check_loop(matcher, th["loop"]))
        except Exception as e:
            checks.append(_entry("loop", "not_checked", None, th["loop"], _analysis_error(e)))
    statuses = {c["status"] for c in checks}
    status = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
    return {
        "schema": SCHEMA,
        "source": source.name,
        "kind": kind,
        "status": status,
        "seconds": round(time.perf_counter() - t0, 3),
        "checks": checks,
        "not_checked": list(NOT_CHECKED),
    }


def failed_checks(report: dict[str, Any]) -> list[str]:
    return [c["name"] for c in report["checks"] if c["status"] == "fail"]


def write_preflight(report: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(path)
    return path
