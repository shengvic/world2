"""The photo comparison must use the same inputs and a disjoint validation panel."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2.common.camera import Camera
from world2.eval import relocalize_real as rr
from world2.render.backend import RenderOutput


@pytest.fixture
def panels(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    cam = Camera.look_at("cam", [0, 0, 1], [2, 0, 1], 16, 12)
    rgb = np.zeros((12, 16, 3), np.float32)
    ones = np.ones((12, 16))

    def record(method: str, exclude: int) -> dict[str, Any]:
        indices = rr.validation_indices(21, 11, exclude_evenly_spaced=exclude)
        frames = [(f"private-{i}", rgb + i / 100, cam) for i in indices]
        cfg = rr.RealRelocConfig(search=method)
        result = rr.run_real_reloc(frames, lambda _: RenderOutput(rgb, ones, ones), cfg)
        fp = {
            "splats_sha256": "splat",
            "scene_program_sha256": "scene",
            "frames": [rr.frame_fingerprint(*frame) for frame in frames],
        }
        return dict(
            result,
            frame_indices=indices,
            max_frames=11,
            n_held_out=21,
            scene="demo",
            input_fingerprint=fp,
            renderer="cpu",
            renderer_settings={},
            recon_settings={},
        )

    return [record("grid", 0), record("sift_depth", 0), record("sift_depth", 11)]


def test_all_rows_are_counted_even_if_no_correction(panels: list[dict[str, Any]]) -> None:
    from experiments.reloc_comparison import compare

    summary = compare(*panels)
    assert summary["heldout"]["real"]["n"] == 10
    assert summary["paired"]["real"]["within_both"] == 0
    assert summary["paired"]["control_no_offset"]["within_both"] == 11
    assert "private-" not in str(summary)


@pytest.mark.parametrize("fault", ["reused", "renamed", "camera", "map", "start", "median", "missing", "partial"])
def test_mismatched_comparisons_refused(panels: list[dict[str, Any]], fault: str) -> None:
    from experiments.reloc_comparison import compare

    old, paired, heldout = panels
    if fault == "reused":
        heldout = deepcopy(paired)
    elif fault == "renamed":
        # A copy of a paired image can have a distinct name and validation index.
        copied = paired["input_fingerprint"]["frames"][0]["image_sha256"]
        heldout["input_fingerprint"]["frames"][0]["image_sha256"] = copied
    elif fault == "camera":
        paired["input_fingerprint"]["frames"][0]["camera_sha256"] = "wrong"
    elif fault == "map":
        heldout["input_fingerprint"]["splats_sha256"] = "wrong"
    elif fault == "start":
        paired["arms"]["control_rendered"]["per_frame"][0]["start_position_m"] = 0.0
    elif fault == "median":
        paired["median_position_m"] = 0.0
    elif fault == "missing":
        heldout["arms"]["real"]["per_frame"].pop()
    else:
        old["status"] = "partial"
    with pytest.raises(ValueError):
        compare(old, paired, heldout)


@pytest.fixture
def retries(panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    _, paired, remaining = panels
    before = deepcopy(paired)
    settings = before["config"]["sift_depth"]
    settings["version"] = 1
    settings.pop("retry_near_fraction")
    return [before, paired, remaining]


def test_retry_comparison_counts_transitions_and_every_abstention(retries: list[dict[str, Any]]) -> None:
    from experiments.reloc_comparison import compare_retries

    before, paired, remaining = retries
    # Move a different row inside the limits in each version, leaving aggregate success unchanged.
    for record, i in [(before, 0), (paired, 1)]:
        block = record["arms"]["real"]
        rows = block["per_frame"]
        rows[i].update(position_m=0.1, rotation_deg=5.0)
        for measure in ("position_m", "rotation_deg"):
            values = [row[measure] for row in rows]
            record["median_" + measure] = block["median_" + measure] = float(np.median(values))
            block["worst_" + measure] = max(values)
    result = compare_retries(before, paired, remaining)
    assert result["depth_v1"]["real"]["within_both"] == result["paired"]["real"]["within_both"] == 1
    assert result["paired"]["real"]["recovered"] == result["paired"]["real"]["regressed"] == 1
    assert result["heldout"]["real"]["n"] == 10
    assert result["heldout"]["real"]["within_both"] == 0
    assert "private-" not in str(result)


@pytest.mark.parametrize("fault", ["version", "method", "inliers", "retry", "heldout", "fingerprint"])
def test_retry_comparison_requires_the_same_task(retries: list[dict[str, Any]], fault: str) -> None:
    from experiments.reloc_comparison import compare_retries

    before, paired, remaining = retries
    if fault == "version":
        before["config"]["sift_depth"]["version"] = 2
    elif fault == "method":
        before["config"]["search"] = "grid"
    elif fault == "inliers":
        before["config"]["sift_depth"]["min_inliers"] -= 1
    elif fault == "retry":
        for record in (paired, remaining):
            record["config"]["sift_depth"].pop("retry_near_fraction")
    elif fault == "heldout":
        remaining["config"]["sift_depth"]["min_inliers"] -= 1
    else:
        paired["input_fingerprint"]["frames"][0]["camera_sha256"] = "other"
    with pytest.raises(ValueError):
        compare_retries(before, paired, remaining)
