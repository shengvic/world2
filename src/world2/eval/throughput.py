"""Full-session timing for the 1000 × 64-frame rollout acceptance workload."""

from __future__ import annotations

from typing import Any


def throughput_metrics(
    metadata: list[dict[str, Any]],
    session_started: float,
    workload_started: float,
    finished: float,
    n_gpus: int,
) -> dict[str, Any]:
    if not session_started <= workload_started <= finished or n_gpus < 1:
        raise ValueError("invalid session timestamps or GPU count")
    seconds = finished - session_started
    frames = sum(int(m["n_frames"]) for m in metadata)
    return {
        "requested_rollouts": 1000,
        "requested_frames_each": 64,
        "completed_rollouts": len(metadata),
        "rendered_frames": frames,
        "bootstrap_seconds": workload_started - session_started,
        "workload_seconds": finished - workload_started,
        "session_seconds": seconds,
        "n_gpus": n_gpus,
        "allocated_gpu_hours": seconds * n_gpus / 3600,
        "gate_ok": bool(len(metadata) == 1000 and all(m["n_frames"] == 64 for m in metadata) and seconds <= 14400),
        "timing_convention": "T4 session wall time including bootstrap, simulation, rendering and export",
    }
