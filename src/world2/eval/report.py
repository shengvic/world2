"""Collect per-stage metrics.json files into one report (json + markdown)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json

STAGES = ("recon", "proxy", "rollouts", "jepa_features", "jepa_train", "jepa_plan_eval", "refiner_probe")


def collect(artifacts: Path, scene: str) -> dict[str, Any]:
    report: dict[str, Any] = {"scene": scene, "stages": {}}
    for stage in STAGES:
        p = artifacts / stage / scene / "metrics.json"
        if p.exists():
            report["stages"][stage] = load_json(p)
    return report


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# world2 eval report — {report['scene']}", ""]
    for stage, m in report["stages"].items():
        lines.append(f"## {stage}")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for k, v in m.items():
            if (isinstance(v, (int, float, str, bool)) and not isinstance(v, bool)) or isinstance(v, bool):
                lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    return "\n".join(lines)


def write_report(artifacts: Path, scene: str, out_dir: Path) -> dict[str, Any]:
    rep = collect(artifacts, scene)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "report.json", rep)
    (out_dir / "report.md").write_text(to_markdown(rep), encoding="utf-8")
    return rep
