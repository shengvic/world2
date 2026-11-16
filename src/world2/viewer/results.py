"""The viewer's measured figures (S5-A10): ``viewer bench-record`` and ``viewer results``.

``?bench=1`` in the viewer runs a fixed 10 s orbit and downloads a ``world2.viewer-bench/1`` record. ``bench_record``
merges that record with the machine, the OS and the bundle's sizes into ``docs/results/viewer.json``;
``render_results`` turns that JSON into ``docs/results/viewer.md``. No figure is typed by hand, and the entries keep
no absolute path. An entry with the same bundle hash and browser is replaced, so a second run on the same device
updates its figures instead of adding a row.
"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json, sha256_file

BENCH_SCHEMA = "world2.viewer-bench/1"
RESULTS_SCHEMA = "world2.viewer-results/1"
BENCH_DURATION_S = 10
PAGE_DATE = "2026-11-17"
# S5-A10 thresholds, all [estimate] until the owner confirms them (spec §6).
MIN_MEDIAN_FPS = 30
MAX_FIRST_FRAME_S = 10
MAX_BUNDLE_MB = 100
BENCH_KEYS = (
    "median_fps",
    "p1_low_fps",
    "first_frame_s",
    "gaussians",
    "bundle_hash",
    "browser",
    "webgl_renderer",
    "window",
    "device_pixel_ratio",
)


class BenchError(ValueError):
    """The bench record cannot be recorded (wrong schema or run length, another bundle, a missing file)."""


def device_info() -> dict[str, str]:
    """The machine model (``sysctl -n hw.model`` on macOS, else ``platform.machine()``) and the OS."""
    machine = platform.machine()
    if platform.system() == "Darwin":
        try:
            done = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, timeout=10, check=False)
            if done.returncode == 0 and done.stdout.strip():
                machine = done.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"machine": machine, "os": platform.platform()}


def _size(root: Path, rels: list[str]) -> int:
    total = 0
    for rel in rels:
        p = root / rel
        if not p.is_file():
            raise BenchError(f"{rel} is listed in bundle.json but is not in {root.name}/")
        total += p.stat().st_size
    return total


def _read_bench(bench: Path) -> dict[str, Any]:
    if not bench.is_file():
        raise BenchError(f"{bench.name} does not exist")
    rec = load_json(bench)
    if not isinstance(rec, dict) or rec.get("schema") != BENCH_SCHEMA:
        raise BenchError(f"{bench.name} is not a {BENCH_SCHEMA} record")
    if rec.get("duration_s") != BENCH_DURATION_S:
        raise BenchError(
            f"duration_s is {rec.get('duration_s')!r}, not {BENCH_DURATION_S}: only the full {BENCH_DURATION_S} s "
            "orbit is recorded (bench_s shortens a test run only)"
        )
    missing = [k for k in BENCH_KEYS if k not in rec]
    if missing:
        raise BenchError(f"{bench.name} lacks {', '.join(missing)}")
    return rec


def bench_record(
    bench: Path | str, bundle: Path | str, out: Path | str, device: dict[str, str] | None = None
) -> dict[str, Any]:
    """Merge one bench record into the results JSON at ``out`` (created when missing); returns the document."""
    bench, bundle, out = Path(bench), Path(bundle), Path(out)
    rec = _read_bench(bench)
    meta_path = bundle / "bundle.json"
    if not meta_path.is_file():
        raise BenchError(f"{bundle.name}/bundle.json does not exist; --bundle is the exported bundle folder")
    digest = sha256_file(meta_path)
    if rec["bundle_hash"] != digest:
        raise BenchError(f"bundle_hash {rec['bundle_hash']} is not this bundle's bundle.json ({digest}); wrong bundle?")
    meta = load_json(meta_path)
    data = sorted(meta["files"])
    viewer = sorted((meta.get("viewer") or {}).get("files") or {})
    entry = {
        "bench": rec,
        "bundle": {
            "hash": digest,
            "scene": meta["scene"],
            "bytes_all": _size(bundle, data + viewer),
            "bytes_data_only": _size(bundle, [r for r in data if not r.startswith("media/")]),
            "bytes_viewer": _size(bundle, viewer),
        },
        "device": device if device is not None else device_info(),
    }
    doc: dict[str, Any] = load_json(out) if out.is_file() else {"schema": RESULTS_SCHEMA, "entries": []}
    if doc.get("schema") != RESULTS_SCHEMA:
        raise BenchError(f"{out.name} is not a {RESULTS_SCHEMA} document")
    kept = [
        e for e in doc["entries"] if not (e["bundle"]["hash"] == digest and e["bench"]["browser"] == rec["browser"])
    ]
    doc["entries"] = [*kept, entry]
    save_json(out, doc)
    return doc


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f}"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _browser(b: dict[str, Any]) -> str:
    brands = [f"{x['brand']} {x['version']}" for x in b.get("brands") or [] if "Not" not in x["brand"]]
    return "; ".join(brands) if brands else str(b["userAgent"])


def render_results(doc: dict[str, Any]) -> str:
    """The results page for a ``world2.viewer-results/1`` document; a function of ``doc`` alone."""
    lines = [
        "# Viewer results",
        "",
        "- **Status:** generated by `uv run world2 viewer results` from `viewer.json`; do not edit by hand",
        f"- **Last updated:** {PAGE_DATE}",
        "- **Related:** `docs/specs/S5-browser-viewer.md` (S5-A10), `docs/runbooks/viewer.md`, "
        "`docs/05-prd.md` (FR-G4)",
        "",
        "Figures of the browser viewer's bench mode (`?bench=1`: a fixed 10 s orbit at 1280 x 720 CSS pixels, device "
        "pixel ratio 1) on one bundle, one device and one browser each.",
        "",
        "## Thresholds (S5-A10)",
        "",
        f"- Median frame rate at least {MIN_MEDIAN_FPS} frames/s `[estimate]`.",
        f"- First frame at most {MAX_FIRST_FRAME_S} s from a local server `[estimate]`.",
        f"- Bundle at most {MAX_BUNDLE_MB} MB `[estimate]`, judged on every file `bundle.json` lists (media included); "
        "the data-only size and the viewer's size are reported beside it.",
        "",
        "The reference device is provisional (A7): it is the owner's Mac until the owner confirms it (PRD §11 Q8), "
        "and S5-A10 stays pending until then. The bundle is served from `127.0.0.1`.",
        "",
        "## Measured",
        "",
    ]
    entries = doc["entries"]
    if not entries:
        lines.append("Not measured. No bench run has been recorded yet (`world2 viewer bench-record`).")
    else:
        lines += [
            "| Device | OS | Browser | WebGL renderer | Scene | Gaussians | Median fps | Slowest 1 % fps "
            "| First frame s | Bundle MB (all / data / viewer) | Bundle hash |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for e in entries:
            b, g, d = e["bench"], e["bundle"], e["device"]
            cells = [
                d["machine"],
                d["os"],
                _browser(b["browser"]),
                b["webgl_renderer"],
                g["scene"],
                f"{int(b['gaussians']):,}",
                f"{float(b['median_fps']):.1f}",
                f"{float(b['p1_low_fps']):.1f}",
                f"{float(b['first_frame_s']):.2f}",
                f"{_mb(g['bytes_all'])} / {_mb(g['bytes_data_only'])} / {_mb(g['bytes_viewer'])}",
                f"`{str(g['hash'])[:12]}`",
            ]
            lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def write_text(path: Path | str, text: str) -> None:
    """Write ``text`` to ``path``, creating its folder."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
