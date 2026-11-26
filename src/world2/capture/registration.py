"""Registration gate (spec S4 §6.4): how many ingested frames COLMAP placed in its largest model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def registration_report(
    ingested: list[str],
    registered: list[str],
    model_sizes: list[int],
    mean_reproj_error: float | None,
    min_registered_frac: float,
    clips: Sequence[Mapping[str, Any]] | None = None,
    image_reproj_error: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """``ingested``: frame stems ``ingest`` wrote (``meta["names"]``); ``registered``: camera names of the model.

    ``clips`` (the ``clips`` list of a multi-clip ``meta.json``) adds ``per_clip`` in clip order; ``passed`` and
    ``registered_frac`` stay the overall figures. ``image_reproj_error`` gives each clip's mean over its
    registered frames (``None`` when none has a value).
    """
    reg = set(registered)
    frac = len(reg) / len(ingested) if ingested else 0.0
    report: dict[str, Any] = {
        "registered_frac": frac,
        "n_ingested": len(ingested),
        "n_registered": len(reg),
        "n_models": len(model_sizes),
        "model_sizes": sorted((int(s) for s in model_sizes), reverse=True),
        "unregistered": sorted(n for n in ingested if n not in reg),
        "mean_reproj_error": None if mean_reproj_error is None else float(mean_reproj_error),
        "min_registered_frac": float(min_registered_frac),
        # Nothing registered never passes, whatever the threshold (the earlier rule was `registered > 0`).
        "passed": bool(reg) and frac >= min_registered_frac,
    }
    if clips is not None:
        report["per_clip"] = [_clip_registration(clip, reg, image_reproj_error or {}) for clip in clips]
    return report


def _clip_registration(clip: Mapping[str, Any], reg: set[str], errors: Mapping[str, float]) -> dict[str, Any]:
    names = list(clip["names"])
    placed = [n for n in names if n in reg]
    values = [float(errors[n]) for n in placed if n in errors]
    return {
        "name": str(clip["name"]),
        "n_ingested": len(names),
        "n_registered": len(placed),
        "registered_frac": len(placed) / len(names) if names else 0.0,
        "mean_reproj_error": sum(values) / len(values) if values else None,
    }


def lost_stretches(unregistered: list[str]) -> list[str]:
    """Contiguous runs of numeric frame names as ``"00003–00007"``, or a single name, in the given order."""
    runs: list[list[str]] = []
    for name in unregistered:
        last = runs[-1][-1] if runs else None
        if last is not None and name.isdigit() and last.isdigit() and int(name) == int(last) + 1:
            runs[-1].append(name)
        else:
            runs.append([name])
    return [r[0] if len(r) == 1 else f"{r[0]}–{r[-1]}" for r in runs]


def rejection_message(report: dict[str, Any]) -> str:
    sizes = ", ".join(str(s) for s in report["model_sizes"]) or "none"
    lost = ", ".join(lost_stretches(report["unregistered"])) or "none"
    message = (
        f"capture rejected: COLMAP registered {report['registered_frac']:.2f} of the ingested frames "
        f"({report['n_registered']} of {report['n_ingested']}) in its largest model, below "
        f"min_registered_frac {report['min_registered_frac']:g}; it made {report['n_models']} models "
        f"(sizes: {sizes}). Lost frames: {lost}. No automatic retry; try, in order: "
        "1) matcher: exhaustive; 2) a higher target_frames; 3) the spare take."
    )
    for clip in report.get("per_clip", []):
        message += f"\n{clip['name']}: {clip['n_registered']} of {clip['n_ingested']} frames registered"
    return message
