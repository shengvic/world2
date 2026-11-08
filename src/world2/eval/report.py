"""Collect per-stage metrics.json files into one report (json + markdown)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json

STAGES = (
    "recon",
    "proxy",
    "name_objects",
    "rollouts",
    "jepa_features",
    "jepa_train",
    "jepa_plan_eval",
    "refiner_probe",
    "refiner_train",
    "refiner_eval",
)


def find_metrics(artifacts: Path, stage: str, scene: str) -> Path | None:
    """``metrics.json`` of a stage: under ``<artifacts>/<stage>/<scene>/`` (a workspace), under the
    layout ``kaggle kernels output`` pulls (``<root>/<stage>/<scene>/artifacts/<stage>/<scene>/``),
    or through ``find_input`` (mounted upstream kernel outputs inside the eval kernel)."""
    candidates = [
        artifacts / stage / scene / "metrics.json",
        artifacts / stage / scene / "artifacts" / stage / scene / "metrics.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    from world2.common.paths import Workspace
    from world2.kaggle.artifacts import find_input

    d = find_input(stage, scene, Workspace(artifacts.parent))
    if d is not None and (d / "metrics.json").exists():
        return d / "metrics.json"
    return None


def collect(artifacts: Path, scene: str) -> dict[str, Any]:
    report: dict[str, Any] = {"scene": scene, "stages": {}, "sources": {}}
    for stage in STAGES:
        p = find_metrics(Path(artifacts), stage, scene)
        if p is not None:
            report["stages"][stage] = load_json(p)
            report["sources"][stage] = str(p)
    return report


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def flatten(m: dict[str, Any], prefix: str = "", depth: int = 2, max_list: int = 8) -> list[tuple[str, Any]]:
    """Scalars, short lists of scalars, and nested dicts up to ``depth`` levels as ``a.b.c`` rows."""
    rows: list[tuple[str, Any]] = []
    for k, v in m.items():
        key = f"{prefix}{k}"
        if isinstance(v, (int, float, str, bool)) or (
            isinstance(v, list) and 0 < len(v) <= max_list and all(isinstance(x, (int, float, bool)) for x in v)
        ):
            rows.append((key, v))
        elif isinstance(v, dict) and depth > 0:
            rows.extend(flatten(v, key + ".", depth - 1, max_list))
    return rows


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# world2 eval report — {report['scene']}", ""]
    for stage, m in report["stages"].items():
        lines.append(f"## {stage}")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for k, v in flatten(m):
            lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    return "\n".join(lines)


def write_report(artifacts: Path, scene: str, out_dir: Path) -> dict[str, Any]:
    rep = collect(artifacts, scene)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "report.json", rep)
    (out_dir / "report.md").write_text(to_markdown(rep), encoding="utf-8")
    return rep
