"""Post-run diagnostics; these reports never change planner decisions or thresholds."""

from __future__ import annotations

from typing import Any

import numpy as np

from world2.jepa.train import binary_scores


def _scores(prob: np.ndarray, truth: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(truth, bool)
    pred = prob > threshold
    result = binary_scores(prob, y, threshold)
    out: dict[str, Any] = {k: v if np.isfinite(v) else None for k, v in result.items()}
    out.update(
        tp=int((pred & y).sum()), fp=int((pred & ~y).sum()), fn=int((~pred & y).sum()), tn=int((~pred & ~y).sum())
    )
    if not y.any():
        out["recall"] = None
    if not pred.any():
        out["precision"] = None
    return out


def blocked_diagnostics(planning: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
    """Score saved executed-action traces, keeping partial blocks separate from majority labels.

    Legacy traces may be rounded to three decimals. Their diagnostics cannot recover the
    lost precision, and the caller must record whether the source contains raw probabilities.
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    rows = planning["per_goal"]
    if planning.get("blocked_head_available") is False:
        if any(row["blocked_pred_trace"] or row["blocked_true_trace"] for row in rows):
            raise ValueError("Unavailable head has unexpected blocked traces")
        return {
            "available": False,
            "reason": "checkpoint has no blocked head",
            "majority": None,
            "executed_actions": sum(len(row["action_trace"]) for row in rows),
        }
    probabilities, labels = [], []
    for row in rows:
        p = np.asarray(row["blocked_pred_trace"], dtype=np.float64)
        t = np.asarray(row["blocked_true_trace"], dtype=np.float64)
        instrumented = planning.get("blocked_head_available") is True or "action_trace" in row or "context_trace" in row
        if instrumented and (
            "action_trace" not in row
            or "context_trace" not in row
            or len(p) != len(row["action_trace"])
            or len(p) != len(row["context_trace"])
        ):
            raise ValueError("blocked trace coverage differs from executed action/context coverage")
        if p.ndim != 1 or t.shape != p.shape:
            raise ValueError("blocked trace lengths or dimensions differ")
        if not np.isfinite(p).all() or not np.isfinite(t).all() or ((p < 0) | (p > 1) | (t < 0) | (t > 1)).any():
            raise ValueError("blocked traces must be finite fractions in [0, 1]")
        probabilities.extend(p.tolist())
        labels.extend(t.tolist())
    prob, truth = np.asarray(probabilities), np.asarray(labels)
    positive = prob[truth > 0.5]
    return {
        "available": bool(len(prob)),
        "coverage_verified": bool(rows) and all("action_trace" in row and "context_trace" in row for row in rows),
        "n": len(prob),
        "threshold": threshold,
        "majority_label": "fraction > 0.5",
        "majority": _scores(prob, truth > 0.5, threshold),
        "any_blocked": _scores(prob, truth > 0, threshold),
        "partial_steps": int(((truth > 0) & (truth < 1)).sum()),
        "positive_probability": (
            {"min": float(positive.min()), "median": float(np.median(positive)), "max": float(positive.max())}
            if len(positive)
            else None
        ),
        "threshold_sweep_diagnostic_only": {str(t): _scores(prob, truth > 0.5, t) for t in (0.05, 0.1, 0.2, 0.3, 0.5)},
    }


def paired_navigation(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare only identical episode sets; positive deltas mean candidate minus baseline."""
    a, b = baseline["per_goal"], candidate["per_goal"]
    keys = ("goal", "start", "goal_xy", "yaw_off")
    if not a or len(a) != len(b) or len({r["goal"] for r in a}) != len(a):
        raise ValueError("episode sets must be nonempty, equally sized and unique")
    if any(any(x[k] != y[k] for k in keys) for x, y in zip(a, b, strict=True)):
        raise ValueError("episode starts/goals/headings differ")
    return {
        "n_paired": len(a),
        "improved_goal_ids": [x["goal"] for x, y in zip(a, b, strict=True) if not x["success"] and y["success"]],
        "regressed_goal_ids": [x["goal"] for x, y in zip(a, b, strict=True) if x["success"] and not y["success"]],
        "baseline_successes": sum(bool(x["success"]) for x in a),
        "candidate_successes": sum(bool(x["success"]) for x in b),
        **{
            f"mean_{key}_delta{suffix}": float(np.mean([y[field] - x[field] for x, y in zip(a, b, strict=True)]))
            for key, field, suffix in [
                ("drift", "drift_m", "_m"),
                ("blocked_moves", "n_blocked_moves", ""),
                ("runtime", "seconds", "_s"),
            ]
        },
    }
