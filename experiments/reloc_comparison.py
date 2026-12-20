"""Compare a grid or earlier depth search with depth localization on matching frames and a disjoint panel."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from world2.common.io import load_json, save_json_strict, sha256_file
from world2.eval import relocalize_real as rr


def _summarize(record: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    n = len(indices)
    cfg = record["config"]
    frames = record["frames"]
    if (
        record["schema"] != rr.SCHEMA
        or record["status"] != "ok"
        or record["frame_indices"] != indices
        or not n == record["n_frames"] == record["n_done"] == len(frames) == len(set(frames))
        or n < max(10, cfg["min_frames"])
        or cfg["gain_offset"]
        or frames != [f["name"] for f in record["input_fingerprint"]["frames"]]
    ):
        raise ValueError("incomplete or unexpected validation panel")
    offsets = rr.start_offsets(
        n, rr.RealRelocConfig(seed=cfg["seed"], offset_m=cfg["offset_m"], offset_deg=cfg["offset_deg"])
    )
    starts = np.column_stack([np.linalg.norm(offsets[:, :2], axis=1), np.abs(np.degrees(offsets[:, 2]))])
    summary = {}
    for arm in rr.ARMS:
        block = record["arms"][arm]
        rows = block["per_frame"]
        if [r["name"] for r in rows] != frames:
            raise ValueError(f"missing or reordered rows in {arm}")
        initial = np.array([[r["start_position_m"], r["start_rotation_deg"]] for r in rows])
        if not np.allclose(initial, 0.0 if arm == "control_no_offset" else starts, rtol=0, atol=1e-9):
            raise ValueError(f"unexpected starts in {arm}")
        pos = np.array([r["position_m"] for r in rows])
        yaw = np.array([r["rotation_deg"] for r in rows])
        if not np.isfinite([pos, yaw]).all() or pos.min() < 0 or yaw.min() < 0:
            raise ValueError(f"invalid error in {arm}")
        stats = {
            "median_position_m": float(np.median(pos)),
            "worst_position_m": float(pos.max()),
            "median_rotation_deg": float(np.median(yaw)),
            "worst_rotation_deg": float(yaw.max()),
        }
        both = int(((pos <= rr.ONE_STEP_M + 1e-9) & (yaw <= rr.ONE_STEP_DEG + 1e-9)).sum())
        if any(block[k] != v for k, v in stats.items()):
            raise ValueError(f"summary disagrees with rows in {arm}")
        if arm == "control_no_offset" and block["within_one_step_share"] != both / n:
            raise ValueError("no-offset count disagrees with rows")
        if arm == "real" and any(record[k] != v for k, v in stats.items() if k.startswith("median_")):
            raise ValueError("top-level medians disagree with real photos")
        summary[arm] = {
            **stats,
            "n": n,
            "within_both": both,
            "closer_than_start": int((pos < initial[:, 0] - 1e-9).sum()),
            "farther_than_start": int((pos > initial[:, 0] + 1e-9).sum()),
            "search_renders": sum(r["n_renders"] for r in rows),
        }
    return summary


def compare(grid: dict[str, Any], paired: dict[str, Any], heldout: dict[str, Any]) -> dict[str, Any]:
    """Reject mismatched maps, starts or frame panels before computing any gains. Keep identifiers private."""
    if grid["config"].get("search", "grid") != "grid" or paired["config"].get("search") != "sift_depth":
        raise ValueError("expected the original grid and the depth search")
    return _compare_panels("grid", grid, paired, heldout)


def _compare_panels(
    label: str, baseline: dict[str, Any], paired: dict[str, Any], heldout: dict[str, Any]
) -> dict[str, Any]:
    if baseline["input_fingerprint"] != paired["input_fingerprint"] or paired["config"] != heldout["config"]:
        raise ValueError("the paired inputs or the new search settings differ")
    for key in ("scene", "n_held_out", "max_frames", "renderer", "renderer_settings", "recon_settings"):
        if not baseline[key] == paired[key] == heldout[key]:
            raise ValueError(f"different {key}")
    for key in ("seed", "offset_m", "offset_deg", "min_frames"):
        if baseline["config"][key] != paired["config"][key]:
            raise ValueError(f"different {key}")
    for key in ("scene_program_sha256", "splats_sha256"):
        if baseline["input_fingerprint"][key] != heldout["input_fingerprint"][key]:
            raise ValueError(f"different {key}")
    if set(paired["frames"]) & set(heldout["frames"]):
        raise ValueError("the second panel reuses a frame")
    images = [f["image_sha256"] for panel in (paired, heldout) for f in panel["input_fingerprint"]["frames"]]
    if len(set(images)) != len(images):
        raise ValueError("duplicate image content in the validation panels")
    n, limit = baseline["n_held_out"], baseline["max_frames"]
    original = rr.validation_indices(n, limit)
    remaining = rr.validation_indices(n, limit, exclude_evenly_spaced=limit)
    if sorted(original + remaining) != list(range(n)):
        raise ValueError("the two panels do not cover the validation split")
    return {
        label: _summarize(baseline, original),
        "paired": _summarize(paired, original),
        "heldout": _summarize(heldout, remaining),
        "config": paired["config"],
    }


def compare_retries(depth_v1: dict[str, Any], paired: dict[str, Any], heldout: dict[str, Any]) -> dict[str, Any]:
    """Compare both depth versions on identical inputs. Never pool the disjoint validation views."""
    old = depth_v1["config"]
    settings = old.get("sift_depth", {})
    if old.get("search") != "sift_depth" or settings.get("version") != 1 or "retry_near_fraction" in settings:
        raise ValueError("expected the original version 1 depth search")
    expected = {**settings, "version": 2, "retry_near_fraction": 0.1}
    if paired["config"] != {**old, "sift_depth": expected}:
        raise ValueError("expected version 2 retries with all other settings unchanged")
    result = _compare_panels("depth_v1", depth_v1, paired, heldout)

    def inside(row: dict[str, Any]) -> bool:
        return row["position_m"] <= rr.ONE_STEP_M + 1e-9 and row["rotation_deg"] <= rr.ONE_STEP_DEG + 1e-9

    for name in rr.ARMS:
        original = depth_v1["arms"][name]["per_frame"]
        updated = paired["arms"][name]["per_frame"]
        outcomes = [(inside(x), inside(y)) for x, y in zip(original, updated, strict=True)]
        result["paired"][name].update(recovered=outcomes.count((False, True)), regressed=outcomes.count((True, False)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--grid", type=Path)
    baseline.add_argument("--depth-v1", type=Path)
    for key in ("paired", "heldout", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    key, compare_fn = ("grid", compare) if args.grid else ("depth_v1", compare_retries)
    files = {key: getattr(args, key), "paired": args.paired, "heldout": args.heldout}
    result = compare_fn(**{key: load_json(path) for key, path in files.items()})
    result["sha256"] = {key: sha256_file(path) for key, path in files.items()}
    save_json_strict(args.out, result)


if __name__ == "__main__":
    main()
