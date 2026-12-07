"""Explicit synthetic acceptance gates; missing measurements never become passes."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from world2.common.camera import Camera, load_cameras
from world2.common.io import finite_report, save_json_strict
from world2.eval.pose_metrics import pose_error
from world2.eval.proxy_metrics import match_objects
from world2.proxy.program import SceneProgram


def evaluate_synthetic(
    predicted: SceneProgram,
    truth: SceneProgram,
    predicted_cameras: Sequence[Camera] | None = None,
    truth_cameras: Sequence[Camera] | None = None,
) -> dict[str, Any]:
    """Apply M1/M2 gates to independent predictions and ground truth in common units."""
    matched = match_objects(predicted, truth)
    recovery = matched["recovered_frac"]
    objects = {
        "status": "pass" if truth.objects and recovery >= 0.8 else "fail",
        "value": recovery,
        "threshold": 0.8,
        "iou_threshold": 0.5,
        "requires_class_match": True,
        "details": matched,
    }
    cameras: dict[str, Any] = {"status": "pending", "reason": "independent COLMAP and ground-truth cameras required"}
    if predicted_cameras is not None and truth_cameras is not None:
        try:
            result = pose_error(predicted_cameras, truth_cameras)
            cameras = {"status": "pass" if result["gate_ok"] else "fail", "details": result}
        except ValueError as exc:
            cameras = {"status": "fail", "reason": str(exc)}
    statuses = {objects["status"], cameras["status"]}
    status = "fail" if "fail" in statuses else ("pending" if "pending" in statuses else "pass")
    return {"status": status, "gates": {"object_recovery": objects, "camera_pose": cameras}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-program", type=Path, required=True)
    parser.add_argument("--truth-program", type=Path, required=True)
    parser.add_argument("--pred-cameras", type=Path)
    parser.add_argument("--truth-cameras", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/validation/synthetic-acceptance.json"))
    args = parser.parse_args()
    if bool(args.pred_cameras) != bool(args.truth_cameras):
        parser.error("supply both camera files, or omit both to report the pose gate as pending")
    if args.pred_program.resolve() == args.truth_program.resolve():
        parser.error("prediction and ground truth must be different files")
    if args.pred_cameras and args.pred_cameras.resolve() == args.truth_cameras.resolve():
        parser.error("predicted cameras must come from COLMAP, not the ground-truth file")
    report = evaluate_synthetic(
        SceneProgram.load(args.pred_program),
        SceneProgram.load(args.truth_program),
        load_cameras(args.pred_cameras) if args.pred_cameras else None,
        load_cameras(args.truth_cameras) if args.truth_cameras else None,
    )
    report["inputs"] = {k: str(v) if v is not None else None for k, v in vars(args).items() if k != "out"}
    report = finite_report(report)  # strict JSON: NaN and infinities become null, listed under `nonfinite_nulls`
    save_json_strict(args.out, report)
    print(f"{report['status']}: {args.out}")
    return {"pass": 0, "fail": 1, "pending": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
