"""Collect per-stage metrics.json files into one report (json + markdown).

The eval kernel mounts every upstream kernel of a scene's chain and calls :func:`write_report`; the same
``report.json`` rendered with :func:`to_markdown` is the per-scene results page (``docs/results/<scene>.md``):
a header block, where each stage came from (kernel, version, commit), the M1–M6 scoreboard, the planning
protocol with its ablation columns (ADR-014), the refiner LPIPS table, then every stage's flattened metrics.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeGuard

from world2.common.config import load_yaml
from world2.common.io import NONFINITE_NULLS, finite_report, load_json, save_json_strict
from world2.eval.s6 import installation_summary as installation_summary

STAGES = (
    "recon",
    "proxy",
    "name_objects",
    "rollouts",
    "jepa_features",
    "jepa_train",
    "jepa_plan_eval",
    "reloc_real",
    "refiner_probe",
    "refiner_train",
    "refiner_eval",
    "edit",
)

# plan-eval protocol columns: metrics key → column title (ADR-014: the headline is `planning`)
PLANNING_PROTOCOLS = (
    ("planning", "headline"),
    ("planning_noreloc", "no re-localisation"),
    ("planning_head", "pose-head heading"),
    ("planning_gt", "true pose"),
)


def _find_stage_file(artifacts: Path, stage: str, scene: str, name: str) -> Path | None:
    candidates = [
        artifacts / stage / scene / name,
        artifacts / stage / scene / "artifacts" / stage / scene / name,
    ]
    for p in candidates:
        if p.exists():
            return p
    from world2.common.paths import Workspace
    from world2.kaggle.artifacts import find_input

    d = find_input(stage, scene, Workspace(artifacts.parent))
    if d is not None and (d / name).exists():
        return d / name
    return None


def find_metrics(artifacts: Path, stage: str, scene: str) -> Path | None:
    """``metrics.json`` of a stage: under ``<artifacts>/<stage>/<scene>/`` (a workspace), under the
    layout ``kaggle kernels output`` pulls (``<root>/<stage>/<scene>/artifacts/<stage>/<scene>/``),
    or through ``find_input`` (mounted upstream kernel outputs inside the eval kernel)."""
    return _find_stage_file(artifacts, stage, scene, "metrics.json")


def find_manifest(artifacts: Path, stage: str, scene: str) -> Path | None:
    """``manifest.json`` of a stage, found where :func:`find_metrics` looks."""
    return _find_stage_file(artifacts, stage, scene, "manifest.json")


# ---- capture source and GPU-hours (S4 §6.5) ----------------------------------------------------------

# stages with an accelerator that are not part of a scene's chain (ruling 30)
NOT_IN_CHAIN = ("smoke", "fetch_data", "fetch_models", "synthetic_dense_alignment")
GPU_HOURS_RULE = (
    "sum of metrics.seconds / 3600 from the manifest of each of this scene's stages whose "
    "configs/kaggle/<stage>.yaml names an accelerator; stage time inside the kernel from the stage's last "
    "session (no kernel start-up, no kernel run again), session time on one T4, not Kaggle's billed quota; "
    "a stage whose manifest (with metrics.seconds) is not found is listed under not_found, not counted"
)
GPU_HOURS_LIMITS = (
    "Limits: this is stage time inside the kernel from each stage's last session (a resumed stage is "
    "under-counted), without kernel start-up or a kernel run again, counted as session time on one T4, "
    "not Kaggle's quota unit."
)
NUMBERS_ONLY = "Numbers only: the scene file sets `private: true`; no image of the place is published (ADR-025)."
_MEDIA = re.compile(r"!\[|\.(png|jpe?g|gif|webp|mp4|mov)\b", re.IGNORECASE)


def _pipeline_order(stage: str) -> tuple[int, str]:
    return (STAGES.index(stage) if stage in STAGES else len(STAGES), stage)


def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _spherical_metrics(stage: str, metrics: Any) -> bool:
    values = _as_dict(metrics)
    # Earlier masked recon downloads predate the explicit projection marker.
    return values.get("projection") == "equirectangular" or (
        stage == "recon" and "n_ssim_pixels" in values and "n_valid_pixels" in values
    )


def _capture_source(src: dict[str, Any], n_clips: int) -> str:
    """What the page says the capture came from; never a file path (ruling 29)."""
    if src.get("capture") is not None:
        return f"registered clip {src['capture']}"
    kind = str(src.get("kind") or "unknown")
    if kind == "photos":
        return "own photos"
    if src.get("paths") is not None:
        return f"own clips ({n_clips})"
    if src.get("path") is not None:
        return "own clip"
    return kind


def collect_capture(artifacts: Path, scene: str) -> dict[str, Any] | None:
    """Where the capture came from and its lens, from the capture stage's manifest (``config.source`` and
    ``metrics``); ``None`` when no capture manifest is found. Names the source and the number of clips, never a
    path; ``device`` is the scene file's own words."""
    p = find_manifest(Path(artifacts), "capture", scene)
    if p is None:
        return None
    manifest = _as_dict(load_json(p))
    if manifest.get("status") not in (None, "done"):
        raise ValueError(f"capture for {scene} is {manifest['status']}. Complete it before reporting.")
    src = _as_dict(_as_dict(manifest.get("config")).get("source"))
    m = _as_dict(manifest.get("metrics"))
    if m.get("projection") == "equirectangular":
        return {
            "source": "Stitched 360° video",
            "kind": "video",
            "projection": "equirectangular",
            "registered_frac": m.get("registered_frac"),
        }
    paths = src.get("paths")
    n_clips = m.get("n_clips")
    if not isinstance(n_clips, int) or isinstance(n_clips, bool):
        n_clips = len(paths) if isinstance(paths, list) else 1
    return {
        "source": _capture_source(src, n_clips),
        "kind": src.get("kind"),
        "device": src.get("device"),
        "n_clips": n_clips,
        "camera_model": m.get("camera_model"),
        "max_distortion_px": m.get("max_distortion_px"),
        "undistorted": m.get("undistorted"),
        "valid_area_frac": m.get("valid_area_frac"),
        "registered_frac": m.get("registered_frac"),
    }


# the arms this code describes, in the order it runs them; an older record without `arm_order` is shown in this order
REAL_RELOC_ARMS = ("real", "control_rendered", "control_no_offset")
REAL_RELOC_KEYS = ("median_position_m", "worst_position_m", "median_rotation_deg", "worst_rotation_deg")
NOT_RECORDED = "not recorded in this report"


def real_reloc_arm_order(recorded: Any, arms: dict[str, Any]) -> list[str]:
    """The arms of a record in the order it states (``arm_order``), then any other arm it holds; without a stated
    order (an older record), :data:`REAL_RELOC_ARMS` first, then the others as the file lists them. An arm this code
    does not describe keeps its raw name."""
    first = [a for a in recorded if isinstance(a, str)] if isinstance(recorded, list) else list(REAL_RELOC_ARMS)
    order = list(dict.fromkeys(a for a in first if a in arms))
    return order + [str(a) for a in arms if a not in order]


def collect_real_reloc(artifacts: Path, scene: str) -> dict[str, Any] | None:
    """The ``reloc_real`` stage's ``real-reloc.json`` (S4 §6.7), found where :func:`find_metrics` looks: each arm's
    medians and worsts (every arm of the record, in ``arm_order``, :func:`real_reloc_arm_order`), ``n_frames``, the
    no-offset control's ``within_one_step_share``, ``status`` (with ``n_done`` when the status is ``partial``), the
    record's ``config`` (start offsets, search settings, ``gain_offset``) and ``one_step`` (the step the share counts
    within), each None when the record does not hold it; ``None`` when the file is not found."""
    p = _find_stage_file(Path(artifacts), "reloc_real", scene, "real-reloc.json")
    if p is None:
        return None
    rr = _as_dict(load_json(p))
    arms = _as_dict(rr.get("arms"))
    order = real_reloc_arm_order(rr.get("arm_order"), arms)
    out = {
        "status": rr.get("status"),
        "n_frames": rr.get("n_frames"),
        "arms": {a: {k: _as_dict(arms[a]).get(k) for k in REAL_RELOC_KEYS} for a in order},
        "arm_order": order,
        "within_one_step_share": _as_dict(arms.get("control_no_offset")).get("within_one_step_share"),
        "config": rr["config"] if isinstance(rr.get("config"), dict) else None,
        "one_step": rr["one_step"] if isinstance(rr.get("one_step"), dict) else None,
    }
    if rr.get("status") == "partial":  # stopped by the time budget: how many frames ran
        out["n_done"] = rr.get("n_done")
    return out


def accelerator_stages(configs_root: Path) -> list[str]:
    """Stages whose ``configs/kaggle/<stage>.yaml`` names an accelerator, without :data:`NOT_IN_CHAIN`."""
    stages = [
        p.stem
        for p in sorted((Path(configs_root) / "kaggle").glob("*.yaml"))
        if p.stem not in NOT_IN_CHAIN and load_yaml(p).get("accelerator") is not None
    ]
    return sorted(stages, key=_pipeline_order)


def declared_chain(configs_root: Path, scene: str) -> tuple[list[str] | None, str | None]:
    """The stages the scene's evidence map ``configs/evidence/<scene>.yaml`` declares (its ``stages:``) and the map's
    path as shown on the page; ``(None, None)`` when there is no such map, or it does not load or is for another
    scene."""
    from world2.eval.acceptance_report import load_evidence_map
    from world2.eval.gates import GateRegisterError

    path = Path(configs_root) / "evidence" / f"{scene}.yaml"
    if not path.is_file():
        return None, None
    try:
        emap = load_evidence_map(path)
    except GateRegisterError:
        return None, None
    if emap.scene != scene:
        return None, None
    return list(emap.stages), f"configs/evidence/{scene}.yaml"


def gpu_hours(artifacts: Path, scene: str, configs_root: Path) -> dict[str, Any]:
    """Summed GPU-hours of this scene's chain (ruling 30): ``metrics.seconds`` / 3600 of each accelerator stage's
    manifest, rounded to 4 places; ``total`` is the sum of the unrounded hours, rounded to 4 places. A stage whose
    manifest or ``metrics.seconds`` is not found goes under ``not_found`` and is not counted.

    ``not_found`` is split against the chain the scene's evidence map declares (:func:`declared_chain`; ``chain``,
    and ``chain_source``, the map's path): ``outside_chain`` lists the stages the scene does not declare, ``missing``
    the declared ones whose manifest is not found (so ``total`` is a lower bound). Without a map ``chain``,
    ``chain_source``, ``outside_chain`` and ``missing`` are None and only ``not_found`` is listed."""
    per_stage: dict[str, float] = {}
    not_found: list[str] = []
    total = 0.0
    for stage in accelerator_stages(configs_root):
        p = find_manifest(Path(artifacts), stage, scene)
        metrics = _as_dict(load_json(p)).get("metrics") if p is not None else None
        sec = metrics.get("seconds") if isinstance(metrics, dict) else None
        if not isinstance(sec, (int, float)) or isinstance(sec, bool):
            not_found.append(stage)
            continue
        per_stage[stage] = round(sec / 3600, 4)
        total += sec / 3600
    chain, chain_source = declared_chain(configs_root, scene)
    return {
        "per_stage": per_stage,
        "total": round(total, 4),
        "not_found": not_found,
        "rule": GPU_HOURS_RULE,
        "chain": chain,
        "chain_source": chain_source,
        "outside_chain": None if chain is None else [s for s in not_found if s not in chain],
        "missing": None if chain is None else [s for s in not_found if s in chain],
    }


def kernel_of(path: Path | str) -> str | None:
    """The Kaggle kernel (or dataset) a mounted file belongs to: ``<user>/<slug>`` from
    ``/kaggle/input/notebooks/<user>/<slug>/…`` or ``/kaggle/input/datasets/<user>/<slug>/…``."""
    parts = Path(path).parts
    for key in ("notebooks", "datasets"):
        if key in parts:
            i = parts.index(key)
            if len(parts) > i + 2:
                return f"{parts[i + 1]}/{parts[i + 2]}"
    return None


def planner_settings(scene: str, cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Disclose non-default planning controls from the actual run. Preserve legacy flat reports. A null
    ``coverage_min_frac`` is the default cut, as in the stages (``occupancy.coverage_cut``)."""
    from world2.sim.occupancy import coverage_cut

    guided = bool(cfg.get("route_guidance", False))
    fill = bool(cfg.get("fill_missing_goals", False))
    masked = bool(cfg.get("coverage_mask", True))
    if not guided and not fill and masked and cfg.get("coverage_min_frac") is None:
        return None
    fraction = coverage_cut(cfg) if masked else None
    controls: dict[str, Any] = {
        "route_guidance": guided,
        "fill_missing_goals": fill,
        "coverage_mask": masked,
        "coverage_min_frac": fraction,
    }
    if scene == "living_room" and fraction == 0.005:
        controls["coverage_exception"] = "C3 B (ADR-054 D2)"
    return controls


def collect(
    artifacts: Path,
    scene: str,
    versions: dict[str, Any] | None = None,
    configs_root: Path | None = None,
    private: bool = False,
) -> dict[str, Any]:
    """Every stage's ``metrics.json`` plus where it came from (``sources[stage]``: path, kernel slug, the
    stage's commit / status / finish time from its manifest, and the kernel version when ``versions``
    names it — Kaggle mounts the latest version of a kernel source, so the version is passed in by the
    push: ``-o kernel_versions.<stage>=<N>``). Also the capture source and lens (``capture``, when a capture
    manifest is found), the real-photo re-localisation (``real_reloc``, when its ``real-reloc.json`` is found; S4
    §6.7), the summed GPU-hours (``gpu_hours``, read against ``configs_root``, default ``configs/``) and
    ``private: true`` when the scene file sets it (S4 §6.5)."""
    from world2.common.paths import configs_dir
    from world2.kaggle.artifacts import git_commit, read_manifest

    report: dict[str, Any] = {
        "scene": scene,
        "generated": {"commit": git_commit(), "when": datetime.now(UTC).isoformat(timespec="seconds")},
        "stages": {},
        "sources": {},
    }
    versions = {str(k): v for k, v in (versions or {}).items()}
    for stage in STAGES:
        p = find_metrics(Path(artifacts), stage, scene)
        if p is None:
            continue
        report["stages"][stage] = load_json(p)
        m = read_manifest(p.parent) or {}
        # A pulled subset can omit capture. Preserve the private route across save, reopen and merge.
        if "spherical_capture_sha256" in m or "view_split" in m or _spherical_metrics(stage, report["stages"][stage]):
            report["projection"] = "equirectangular"
            private = True
        if stage == "jepa_plan_eval" and isinstance(m.get("config"), dict):
            # Earlier metrics predate the disclosure. Never infer a past run from today's scene YAML.
            controls = planner_settings(scene, m["config"])
            metrics = report["stages"][stage]
            if metrics.get("planner_settings", controls) != controls:
                raise ValueError("Planner settings disagree with the run manifest.")
            if controls is not None:
                metrics["planner_settings"] = controls
        src: dict[str, Any] = {
            "path": str(p),
            "kernel": kernel_of(p),
            "commit": m.get("commit"),
            "status": m.get("status"),
            "finished": m.get("finished"),
        }
        if stage in versions:
            src["version"] = versions[stage]
        report["sources"][stage] = src
    if isinstance(report["stages"].get("edit"), dict):
        _embed_edit_metrics(report["stages"]["edit"], Path(report["sources"]["edit"]["path"]).parent)
    capture = collect_capture(Path(artifacts), scene)
    if capture is not None:
        report["capture"] = capture
        if capture.get("projection") == "equirectangular":
            private = True
    elif (metrics_path := find_metrics(Path(artifacts), "capture", scene)) is not None and _spherical_metrics(
        "capture", load_json(metrics_path)
    ):
        report["projection"] = "equirectangular"
        private = True
    real_reloc = collect_real_reloc(Path(artifacts), scene)
    if real_reloc is not None:
        report["real_reloc"] = real_reloc
    report["gpu_hours"] = gpu_hours(Path(artifacts), scene, configs_root or configs_dir())
    if private:
        report["private"] = True
    return report


def _embed_edit_metrics(index: dict[str, Any], stage_dir: Path) -> None:
    """Each edit's own ``metrics.json`` (the index entry's ``path``, under the edit stage's directory) at
    ``edits.<name>.metrics``; a missing file gives ``None`` and the name in ``missing_edits``."""
    missing: list[str] = []
    for name, entry in (index.get("edits") or {}).items():
        if not isinstance(entry, dict):
            continue
        p = stage_dir / str(entry.get("path") or f"{name}/metrics.json")
        entry["metrics"] = load_json(p) if p.exists() else None
        if entry["metrics"] is None:
            missing.append(str(name))
    index["missing_edits"] = missing


ADDED_BY = "report --add-artifacts"  # `sources.<stage>.added_by` of a stage merged into a report.json


def _added(report: dict[str, Any], stage: str) -> bool:
    return _source(report, stage).get("added_by") is not None


class ReportMergeError(ValueError):
    """``add_artifacts`` refused a merge: a stage already in the base report, or a key naming no added stage."""


def require_general_report(report: dict[str, Any]) -> None:
    """S6's raw stage index stays private even when only part of the chain was downloaded."""
    if not isinstance(report, dict) or not isinstance(report.get("stages"), dict) or "stage" in report:
        raise ReportMergeError("Expected a report with a stages mapping. Use the installation report for 360° input.")
    if (
        report.get("projection") == "equirectangular"
        or _spherical_metrics("capture", report.get("capture"))
        or any(_spherical_metrics(stage, values) for stage, values in report["stages"].items())
    ):
        raise ReportMergeError("Private 360° evidence. Use the checked installation.md and installation.json.")


def add_artifacts(
    base: dict[str, Any],
    root: Path,
    scene: str,
    kernels: dict[str, str],
    versions: dict[str, int],
) -> dict[str, Any]:
    """``base`` (a report JSON) plus every stage ``collect(root, scene)`` finds, for a stage the eval kernel does
    not mount (``edit``). An added source has the keys ``collect`` gives one, with ``path`` relative to ``root``
    (POSIX) and ``status`` / ``commit`` / ``finished`` read from the stage's manifest (``None`` when absent);
    ``kernel`` / ``version`` come only from ``kernels`` / ``versions``, keyed ``<stage>`` or
    ``<stage>.<upstream>`` (the latter writes ``sources.<stage>.upstream.<upstream>``). ``generated`` and every
    existing stage and source are kept as they are; each added source is marked ``added_by``. Raises
    :class:`ReportMergeError` (no stage under ``root``, a clash, a bad key) before returning anything."""
    root = Path(root)
    require_general_report(base)
    added = collect(root, scene)
    require_general_report(added)
    if not added["stages"]:
        raise ReportMergeError(f"no stage found under {root}")
    clash = sorted(s for s in added["stages"] if s in (base.get("stages") or {}) or s in (base.get("sources") or {}))
    if clash:
        raise ReportMergeError(f"stage(s) already in the report: {', '.join(clash)}")
    for key in (*kernels, *versions):
        stage, _, up = key.partition(".")
        if stage not in added["stages"] or (key != stage and not up):
            found = ", ".join(added["stages"]) or "none"
            raise ReportMergeError(f"{key!r} names no added stage (stages found under {root}: {found})")
    sources: dict[str, Any] = {}
    for stage, src in added["sources"].items():
        try:
            rel = Path(src["path"]).resolve().relative_to(root.resolve()).as_posix()
        except ValueError as e:
            raise ReportMergeError(f"{stage}: metrics.json is not under {root}") from e
        new: dict[str, Any] = {
            "path": rel,
            "kernel": kernels.get(stage),
            "commit": src.get("commit"),
            "status": src.get("status"),
            "finished": src.get("finished"),
            "added_by": ADDED_BY,
        }
        if stage in versions:
            new["version"] = versions[stage]
        ups: dict[str, dict[str, Any]] = {}
        for key in sorted({*kernels, *versions}):
            st, _, up = key.partition(".")
            if st == stage and up:
                ups[up] = {"kernel": kernels.get(key), "version": versions.get(key)}
        if ups:
            new["upstream"] = ups
        sources[stage] = new
    merged = {
        **base,
        "stages": {**(base.get("stages") or {}), **added["stages"]},
        "sources": {**(base.get("sources") or {}), **sources},
    }
    # key order as `save_json` writes it, so this run's page equals a later `--json` render of the saved file
    return dict(json.loads(json.dumps(merged, sort_keys=True)))


def _finite(v: Any) -> TypeGuard[float]:
    """A number that JSON can hold: not None, not a bool, not NaN or infinite (an int counts)."""
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if math.isfinite(v) else "—"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def flatten(m: dict[str, Any], prefix: str = "", depth: int = 2, max_list: int = 8) -> list[tuple[str, Any]]:
    """Scalars, short lists of scalars, and nested dicts up to ``depth`` levels as ``a.b.c`` rows. A NaN or infinite
    number is left out like None (strict JSON stores it as null), and so is a list holding one."""
    rows: list[tuple[str, Any]] = []
    for k, v in m.items():
        key = f"{prefix}{k}"
        if isinstance(v, float) and not math.isfinite(v):
            continue
        if isinstance(v, (int, float, str, bool)) or (
            isinstance(v, list)
            and 0 < len(v) <= max_list
            and all(isinstance(x, (int, float, bool)) and (not isinstance(x, float) or math.isfinite(x)) for x in v)
        ):
            rows.append((key, v))
        elif isinstance(v, dict) and depth > 0:
            rows.extend(flatten(v, key + ".", depth - 1, max_list))
    return rows


# ---- summary tables -----------------------------------------------------------------------------------


def _get(m: dict[str, Any] | None, *keys: str, default: Any = None) -> Any:
    """``_get(m, "a", "b")`` → ``m["a"]["b"]`` or ``default``."""
    cur: Any = m
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _num(v: Any, fmt: str = "{:.3g}", default: str = "—") -> str:
    """``v`` formatted, or ``default`` when it is None, a bool, NaN or infinite (strict JSON stores those as null)."""
    if v is None or isinstance(v, bool):
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return fmt.format(f) if math.isfinite(f) else default


def _pct(v: Any) -> str:
    return f"{-100 * float(v):+.0f} %" if _finite(v) else "—"


def _yes(v: Any) -> str:
    return "—" if v is None else ("yes" if v else "no")


def _count(rate: Any, n: Any) -> str:
    if not _finite(rate) or not _finite(n):
        return "—"
    return f"{round(float(rate) * int(n))} / {int(n)}"


def _planning_status(p: dict[str, Any]) -> str | None:
    """`not_measurable` / `incomplete` / `complete` as the file says; an older file with 0 goals completed
    (it wrote 0.0 and NaN for them) is not measurable; any other older file says nothing (None)."""
    status = p.get("evaluation_status")
    if isinstance(status, str):
        return status
    n = p.get("n_goals")
    return "not_measurable" if isinstance(n, int) and not isinstance(n, bool) and n == 0 else None


def _goal_skips(p: dict[str, Any]) -> str:
    """`` (20 skipped at sampling, 0 unexecuted)``; an older file gives only its total of skipped goals."""
    if p.get("n_sampling_skipped_goals") is not None:
        unexecuted = _f0(p.get("n_budget_unexecuted_goals"))
        return f" ({_f0(p['n_sampling_skipped_goals'])} skipped at sampling, {unexecuted} unexecuted)"
    return f" ({_f0(p['n_skipped_goals'])} skipped)" if p.get("n_skipped_goals") is not None else ""


def _planning_result(p: dict[str, Any]) -> str:
    """Planning success: ``k / n`` when every sampled goal ran, else what was not measured and why."""
    status = _planning_status(p)
    completed = p.get("n_completed_goals", p.get("n_goals"))
    requested = _f0(p.get("n_requested_goals"))
    if status == "not_measurable":
        return f"not measurable: 0 of {requested} goals completed{_goal_skips(p)}"
    count = _count(p.get("success_rate"), p.get("n_goals"))
    if status == "incomplete":
        return f"incomplete: {_f0(completed)} of {requested} goals completed{_goal_skips(p)}; {count} reached"
    if status == "complete" and p.get("n_requested_goals") not in (None, completed):
        return f"{count} ({_f0(completed)} of {requested} goals completed{_goal_skips(p)})"
    return count


def _astar_result(planning: dict[str, Any]) -> str:
    if _planning_status(planning) == "not_measurable":
        return "not measurable"
    count = _count(planning.get("astar_success_rate"), planning.get("n_goals"))
    if planning.get("astar_baseline_kind") == "executed":
        return f"{count} (executed)"
    return f"{count} (reachability only; execution unverified)" if count != "—" else count


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    out.append("")
    return out


def _source(report: dict[str, Any], stage: str) -> dict[str, Any]:
    s = report.get("sources", {}).get(stage)
    return s if isinstance(s, dict) else ({"path": s} if s else {})


def _stage_label(report: dict[str, Any], stage: str) -> str:
    """``kernel vN`` when known, else the stage name."""
    s = _source(report, stage)
    k = s.get("kernel")
    if not k:
        return stage
    name = str(k).split("/")[-1]
    return f"`{name}` v{s['version']}" if s.get("version") is not None else f"`{name}`"


def _plan_eval_note(pe: Any) -> str:
    """`` · planning not measurable`` / `` · planning incomplete`` from the plan-eval metrics, else ``""``.

    The stored `sources.<stage>.status` stays as the run wrote it; this only says what its numbers hold.
    """
    if not isinstance(pe, dict):
        return ""
    status = pe.get("planning_status")
    if not isinstance(status, str) and isinstance(pe.get("planning"), dict):
        status = _planning_status(pe["planning"])
    budget_cut = any(k.startswith("skipped_") and v is True for k, v in pe.items()) or any(
        isinstance(v, dict) and _planning_status(v) == "incomplete" for k, v in pe.items() if k.startswith("planning_")
    )
    if status == "not_measurable":
        return " · planning not measurable"
    if status == "incomplete" or budget_cut:
        return " · planning incomplete"
    return ""


def sources_table(report: dict[str, Any]) -> list[str]:
    rows = []
    for stage in report.get("stages", {}):
        s = _source(report, stage)
        note = _plan_eval_note(report["stages"][stage]) if stage == "jepa_plan_eval" else ""
        commit = str(s.get("commit") or "—")
        rows.append(
            [
                f"{stage} (added)" if s.get("added_by") is not None else stage,
                f"`{s['kernel']}`" if s.get("kernel") else "—",
                str(s["version"]) if s.get("version") is not None else "—",
                commit[:12] if commit != "—" else commit,
                str(s.get("status") or "—") + note,
                str(s.get("finished") or "—")[:19].replace("T", " "),
            ]
        )
    return _table(["stage", "kernel", "version", "commit", "status", "finished (UTC)"], rows)


def _mm(v: Any) -> str:
    """metres → millimetres with two decimals."""
    return "—" if v is None else _num(1e3 * float(v), "{:.2f}")


def _f0(v: Any) -> str:
    return _num(v, "{:,.0f}")


def _f2(v: Any) -> str:
    return _num(v, "{:.2f}")


SETTLE_MOVE_METRIC = "largest move during the settle"


def settle_move(sim_sanity: dict[str, Any]) -> str | None:
    """The largest displacement in ``sim_sanity.moved`` (object id -> metres moved over the settle) and its object,
    with what the settle gate checks: ``1.489 m (object 51); the gate checks final rest, penetration and determinism,
    not the move``; None when the record has no finite ``moved`` (an older report keeps its rows)."""
    moved = sim_sanity.get("moved")
    if not isinstance(moved, dict):
        return None
    finite = [(float(v), str(k)) for k, v in moved.items() if _finite(v)]
    if not finite:
        return None
    dist, oid = max(finite)
    return f"{dist:.3f} m (object {oid}); the gate checks final rest, penetration and determinism, not the move"


def scoreboard(report: dict[str, Any]) -> list[list[str]]:
    """``[milestone, stage, metric, value]`` rows for the stages present in the report."""
    st = report.get("stages", {})
    rows: list[list[str]] = []

    def add(m: str, stage: str, metric: str, value: str) -> None:
        if stage in st:
            rows.append([m, stage, metric, value])

    r = st.get("recon")
    if r:
        add("M1", "recon", "PSNR / SSIM (held-out views)", f"{_f2(r.get('psnr'))} / {_num(r.get('ssim'))}")
        gauss, steps, views = _f0(r.get("n_gaussians")), _f0(r.get("steps")), _f0(r.get("n_views"))
        add("M1", "recon", "Gaussians · steps · views scored", f"{gauss} · {steps} · {views}")
    p = st.get("proxy")
    if p:
        objs, dyn, layout = _f0(p.get("n_objects")), _f0(p.get("n_dynamic")), p.get("layout", "room")
        add("M2", "proxy", "objects (dynamic) · layout", f"{objs} ({dyn}) · {layout}")
        med, before, after = (
            _num(p.get("mask_agreement_median")),
            _num(p.get("mask_agreement_before")),
            _num(p.get("mask_agreement")),
        )
        add("M2", "proxy", "median mask IoU (mean before → after refinement)", f"{med} ({before} → {after})")
        ss = _get(p, "sim_sanity", default={}) or {}
        pen, speed = _mm(ss.get("max_penetration")), _mm(ss.get("max_speed"))
        add("M2", "proxy", "settles (max penetration mm, speed mm/s)", f"{_yes(ss.get('ok'))} ({pen}, {speed})")
        moved = settle_move(ss)
        if moved is not None:
            add("M2", "proxy", SETTLE_MOVE_METRIC, moved)
    n = st.get("name_objects")
    if n:
        classes = _get(n, "classes", default={}) or {}
        top = ", ".join(f"{k} {v}" for k, v in list(classes.items())[:6])
        value = f"{_f0(n.get('n_named'))} of {_f0(n.get('n_objects'))}" + (f" ({top})" if top else "")
        version = _source(report, "name_objects").get("version")
        how = [f"kernel v{_f0(version)}"] if version is not None else []
        if n.get("size_prior") is not None:
            how.append("size prior " + ("on" if n["size_prior"] else "off"))
        if n.get("min_views") is not None:
            how.append(f"min views {_f0(n['min_views'])}")
        settings = f"; {', '.join(how)}" if how else ""
        add("M2", "name_objects", f"named objects (CLIP, ADR-015{settings})", value)
    ro = st.get("rollouts")
    if ro:
        a = _get(ro, "actions", default={}) or {}
        n_ro = int(ro.get("n_rollouts") or 0)
        per = _f0(int(a["n_frames"]) // n_ro) if a.get("n_frames") and n_ro else "—"
        add("M3", "rollouts", "rollouts × frames", f"{_f0(ro.get('n_rollouts'))} × {per}")
        ss = _get(ro, "sim_sanity", default={}) or {}
        det, ok, pen = _yes(ss.get("deterministic")), _yes(ss.get("ok")), _mm(ss.get("max_penetration"))
        add("M3", "rollouts", "deterministic · settles · max penetration (mm)", f"{det} · {ok} · {pen}")
        moved = settle_move(ss)
        if moved is not None:
            add("M3", "rollouts", SETTLE_MOVE_METRIC, moved)
        if a:
            turn = _num(100 * a.get("turning_frac", 0), "{:.0f}")
            stop = _num(100 * a.get("stopped_frac", 0), "{:.0f}")
            blocked = _num(100 * a.get("blocked_frac", 0), "{:.1f}")
            add("M3", "rollouts", "turning · stopped · blocked frames", f"{turn} % · {stop} % · {blocked} %")
    f = st.get("jepa_features")
    if f:
        enc, dim, fin = _f0(f.get("n_rollouts")), _f0(f.get("latent_dim")), _yes(f.get("finite"))
        add("M4", "jepa_features", "rollouts encoded · latent dim · finite", f"{enc} · {dim} · {fin}")
    t = st.get("jepa_train")
    if t:
        detail = f"{_f0(t.get('steps'))} steps, {_f0(t.get('n_val_windows'))} held-out windows"
        add(
            "M4",
            "jepa_train",
            "held-out latent error vs copy-last at h = 4 (gate ≥ 30 % better)",
            f"{_pct(t.get('improvement_at_h4'))} ({detail})",
        )
        if _get(t, "pose", "available"):
            pose = f"{_num(t.get('pose_err_m'))} / {_num(t.get('pose_err_deg'), '{:.1f}')}"
            add("M4", "jepa_train", "pose head at the horizon (m / °; gate < 0.3 m)", pose)
        if _get(t, "blocked", "available"):
            prec, rec = _f2(_get(t, "blocked", "precision")), _f2(_get(t, "blocked", "recall"))
            value = f"{_num(t.get('blocked_auroc'))} (precision {prec}, recall {rec})"
            add("M4", "jepa_train", "blocked-step head AUROC held-out (gate ≥ 0.8)", value)
    pe = st.get("jepa_plan_eval")
    if pe:
        c = _get(pe, "critic", default={}) or {}
        parts = " / ".join(_f2(c.get(k)) for k in ("auroc_shuffle", "auroc_reverse", "auroc_wrong_actions"))
        add(
            "M4",
            "jepa_plan_eval",
            f"critic AUROC on this evaluation's {_f0(c['n_clips'])} clips (shuffle / reverse / wrong actions)"
            if c.get("n_clips")
            else "critic AUROC on this evaluation's clips (shuffle / reverse / wrong actions)",
            f"{_num(c.get('auroc_mean'))} ({parts})",
        )
        ho = _get(pe, "held_out", default={}) or {}
        if ho:
            both = f"{_pct(_get(ho, 'window', 'improvement_at_h4'))} / {_pct(_get(ho, 'rollout', 'improvement_at_h4'))}"
            note = (
                " (trained with the window split: both splits saw every rollout)"
                if ho.get("trained_split") == "window"
                else ""
            )
            if not _get(ho, "rollout", "independence_verified", default=False):
                note += " (holdout independence unverified)"
            add("M4", "jepa_plan_eval", "held-out improvement at h = 4 by window / by rollout", both + note)
        pl = _get(pe, "planning", default={}) or {}
        proto = pl or (_get(pe, "protocol", default={}) or {})
        label = f" ({protocol_label(proto)})" if proto else ""
        add(
            "M4",
            "jepa_plan_eval",
            "planning success, headline protocol (gate ≥ 10 / 20)",
            f"**{_planning_result(pl)}** dead-reckoned{label}",
        )
        gt = _get(pe, "planning_gt", default={}) or {}
        if gt.get("success_rate") is not None or _planning_status(gt) is not None:
            astar = _astar_result(pl)
            value = f"{_planning_result(gt)} · {astar}"
            add("M4", "jepa_plan_eval", "planning success, true-pose ablation · A*", value)
        if _get(pl, "blocked_head", "auroc") is not None:
            add("M4", "jepa_plan_eval", "blocked-step head closed-loop AUROC", _num(_get(pl, "blocked_head", "auroc")))
    pr = st.get("refiner_probe")
    if pr:
        value = f"{_f2(pr.get('peak_gb'))} · {_f2(pr.get('s_per_step'))}"
        add("M5", "refiner_probe", "peak GB · s/step (gate < 14 GB, < 8 s)", value)
    rt = st.get("refiner_train")
    if rt:
        steps = f"{_f0(rt.get('step'))} / {_f0(rt.get('steps_requested', rt.get('steps')))}"
        loss = f"{_num(rt.get('val_start'))} → {_num(rt.get('val_end'))}"
        value = f"{steps} · {_f2(rt.get('s_per_step'))} · {_f2(rt.get('peak_gb'))} · {loss}"
        add("M5", "refiner_train", "LoRA steps · s/step · peak GB · held-out velocity loss", value)
    re_ = st.get("refiner_eval")
    if re_:
        wins = f"{_f0(re_.get('wins'))} / {_f0(re_.get('n_clips'))} clips"
        lp = f"**{_num(re_.get('lpips_refined'))} vs {_num(re_.get('lpips_proxy'))}**"
        value = f"{lp} ({wins}; VAE round trip {_num(re_.get('lpips_vae_roundtrip'))})"
        add("M5", "refiner_eval", "LPIPS refined vs proxy (gate: refined < proxy)", value)
        refined = f"{_num(re_.get('psnr_refined'), '{:.1f}')} / {_f2(re_.get('ssim_refined'))}"
        proxy = f"{_num(re_.get('psnr_proxy'), '{:.1f}')} / {_f2(re_.get('ssim_proxy'))}"
        speed = f"{_num(re_.get('infer_s_per_clip'), '{:.1f}')} · {_f2(re_.get('peak_gb'))}"
        add(
            "M5",
            "refiner_eval",
            "PSNR / SSIM refined vs proxy · s per clip · peak GB",
            f"{refined} vs {proxy} · {speed}",
        )
    return rows


def protocol_label(p: dict[str, Any]) -> str:
    """``dead-reckoned · heading from the commanded rotation · re-localisation every 5 steps · …``."""
    bits = []
    loc = p.get("localization")
    if loc:
        bits.append("dead-reckoned" if loc == "deadreckon" else str(loc))
    if p.get("yaw_source"):
        src = "the commanded rotation" if p["yaw_source"] == "command" else "the pose head"
        bits.append(f"heading from {src}")
    every = _get(p, "reloc", "every", default=p.get("reloc_every"))
    if every:
        bits.append(f"re-localisation every {int(every)} steps")
    elif loc == "deadreckon":
        bits.append("no re-localisation")
    if p.get("backoff_after"):
        bits.append(f"back-off after {int(p['backoff_after'])} blocked steps")
    img = p.get("image")
    if isinstance(img, list) and len(img) == 2:
        bits.append(f"{int(img[0])} × {int(img[1])} observations")
    return " · ".join(bits)


def _drift_reloc(p: dict[str, Any]) -> str:
    if p.get("mean_drift_before_reloc_m") is None:
        return "—"
    return f"{_num(p.get('mean_drift_before_reloc_m'))} → {_num(p.get('mean_drift_after_reloc_m'))}"


def _counts(p: dict[str, Any]) -> str:
    return " · ".join(_f0(p.get(k)) for k in ("total_relocs", "total_backoffs", "total_replans"))


def planning_table(pe: dict[str, Any]) -> list[str]:
    """One column per protocol the plan-eval kernel ran (headline + ablations), one row per statistic."""
    cols = [(k, title) for k, title in PLANNING_PROTOCOLS if isinstance(pe.get(k), dict)]
    for k in pe:  # ablations with names outside the fixed list
        if k.startswith("planning_") and isinstance(pe[k], dict) and all(k != c for c, _ in cols):
            cols.append((k, k[len("planning_") :]))
    if not cols:
        return []
    specs: list[tuple[str, Callable[[dict[str, Any]], str]]] = [
        ("success", _planning_result),
        ("localisation", lambda p: str(p.get("localization", "—"))),
        ("heading source", lambda p: str(p.get("yaw_source", "—"))),
        ("re-localisation every (steps)", lambda p: _f0(_get(p, "reloc", "every"))),
        (
            "mean closest approach (m) from mean start",
            lambda p: f"{_num(p.get('mean_closest'))} from {_num(p.get('mean_start_dist'))}",
        ),
        (
            "estimate drift at the end (m / °)",
            lambda p: f"{_num(p.get('mean_drift_m'))} / {_num(p.get('mean_drift_deg'), '{:.1f}')}",
        ),
        ("drift before → after a correction (m)", _drift_reloc),
        ("corrections · back-offs · re-plans", _counts),
        ("blocked moves", lambda p: _f0(p.get("total_blocked_moves"))),
        ("one-step pose error (m)", lambda p: _num(p.get("mean_pose_err_1step_m"))),
        ("blocked head closed-loop AUROC", lambda p: _num(_get(p, "blocked_head", "auroc"))),
        ("A* baseline", _astar_result),
    ]
    if any("n_completed_goals" in pe[k] for k, _ in cols):  # the goal counts, when the file gives them
        specs.insert(1, ("goals completed of requested (skipped at sampling · unexecuted)", _goals))
    rows = [[name, *[fn(pe[k]) for k, _ in cols]] for name, fn in specs]
    return _table(["", *[title for _, title in cols]], rows)


def _goals(p: dict[str, Any]) -> str:
    if p.get("n_completed_goals") is None:
        return "—"
    skips = f"{_f0(p.get('n_sampling_skipped_goals'))} · {_f0(p.get('n_budget_unexecuted_goals'))}"
    return f"{_f0(p['n_completed_goals'])} of {_f0(p.get('n_requested_goals'))} ({skips})"


def refiner_table(re_: dict[str, Any]) -> list[str]:
    variants = [k[len("lpips_refined_") :] for k in re_ if k.startswith("lpips_refined_")]
    cols: list[tuple[str, str | None]] = [("refined", "")]
    cols += [(f"refined ({v})", f"_{v}") for v in variants]
    cols += [("proxy", None), ("VAE round trip", None)]
    rows = []
    for metric in ("lpips", "psnr", "ssim"):
        row = [metric.upper()]
        for title, suf in cols:
            if suf is None:
                key = f"{metric}_proxy" if title == "proxy" else f"{metric}_vae_roundtrip"
            else:
                key = f"{metric}_refined{suf}"
            row.append(_num(re_.get(key), "{:.1f}" if metric == "psnr" else "{:.3f}"))
        rows.append(row)
    n = _f0(re_.get("n_clips"))
    wins = [f"{_f0(re_.get('wins'))} / {n}"] + [f"{_f0(re_.get(f'wins_{v}'))} / {n}" for v in variants]
    rows.append(["clips with LPIPS below the proxy", *wins, "—", "—"])
    return _table(["", *[t for t, _ in cols]], rows)


def outside_evidence(acceptance: dict[str, Any], evidence_files: dict[str, str], page_file: str | None) -> list[str]:
    """Rows of the gates whose evidence is a file other than this page (`evidence_files`: source -> shown path)."""
    rows: list[list[str]] = []
    for gate in acceptance.get("gates") or []:
        for label, block in (("default", gate.get("default")), ("exception", gate.get("exception"))):
            ev = (block or {}).get("evidence") or {}
            shown = evidence_files.get(str(ev.get("source")))
            if not shown or shown == page_file:
                continue
            keys = ev["keys"] if ev.get("keys") is not None else [ev.get("key")]
            rows.append(
                [
                    f"`{gate['id']}`" + ("" if label == "default" else " (exception)"),
                    _fmt(block.get("value")),
                    f"`{shown}`",
                    f"`{ev.get('kernel')}`" if ev.get("kernel") else "—",
                    ", ".join(f"`{k}`" for k in keys if k is not None) or "—",
                ]
            )
    return _table(["gate", "value", "file", "kernel", "key"], rows) if rows else []


def _nm(v: Any, fmt: str = "{:.3g}") -> str:
    """A number, or ``n/m`` (not measured) when absent or null."""
    return _num(v, fmt, default="n/m")


def _yes_nm(v: Any) -> str:
    return "n/m" if v is None else ("yes" if v else "no")


def _auroc_nm(block: Any) -> str:
    """``auroc [lo, hi]`` of a critic AUROC block, or ``n/m``."""
    if not isinstance(block, dict) or block.get("auroc") is None:
        return "n/m"
    return f"{_nm(block['auroc'], '{:.3f}')} [{_nm(block.get('lo'), '{:.3f}')}, {_nm(block.get('hi'), '{:.3f}')}]"


def _edit_row(name: str, entry: dict[str, Any]) -> list[str]:
    m: dict[str, Any] = entry["metrics"] if isinstance(entry.get("metrics"), dict) else {}
    gates: dict[str, Any] = m["gates"] if isinstance(m.get("gates"), dict) else entry.get("gates") or {}
    ops = ", ".join(
        f"{op.get('kind')} {op.get('id') if op.get('id') is not None else op.get('new_id')}"
        for op in m.get("ops") or []
        if isinstance(op, dict)
    )
    locality = _nm(gates.get("locality_psnr_min_db"))
    verdict = _get(m, "locality_psnr_db", "pass")
    if locality != "n/m" and isinstance(verdict, bool):
        locality += " (pass)" if verdict else " (fail)"
    not_measured = gates.get("not_measured")
    return [
        name,
        ops or "n/m",
        locality,
        _nm(m.get("hole_fraction")),
        _nm(_get(m, "residue_ratio", "max")),
        _yes_nm(_get(m, "placement", "possible")),
        _nm(gates.get("settle_penetration_m")),
        _yes_nm(gates.get("determinism")),
        _yes_nm(gates.get("source_unchanged")),
        (", ".join(str(x) for x in not_measured) or "none") if isinstance(not_measured, list) else "n/m",
        _auroc_nm(_get(m, "critic", "auroc", "overall")),
    ]


def edits_section(report: dict[str, Any]) -> list[str]:
    """``## Edits`` (S3-R11): one row per edit of the ``edit`` stage, every value read from the edit's own
    ``metrics.json`` as ``collect`` embedded it; pass/fail is the file's verdict, the report adds no threshold.
    Nothing when the report has no ``edit`` stage."""
    index = (report.get("stages") or {}).get("edit")
    if not isinstance(index, dict):
        return []
    edits = {str(k): v for k, v in (index.get("edits") or {}).items() if isinstance(v, dict)}
    label = _stage_label(report, "edit")
    label = "the `edit` stage" if label == "edit" else label
    lines = [
        "## Edits",
        "",
        f"Object edits of {label}, one row per edit, read from each edit's `metrics.json`; "
        "pass and fail are the file's own verdicts and `n/m` is a value the run did not measure.",
        "",
    ]
    header = ["name", "ops", "locality min dB (pass)", "hole", "residue max", "placement possible", "settle m",
              "determinism", "source unchanged", "not measured", "critic AUROC overall [lo, hi]"]  # fmt: skip
    lines += _table(header, [_edit_row(name, entry) for name, entry in edits.items()])
    notes: list[str] = []
    for name, entry in edits.items():
        critic = _get(entry, "metrics", "critic")
        if isinstance(critic, dict) and "n_pairs_distinct" in critic:
            notes.append(
                f"- {name}: {_nm(critic.get('n_pairs_valid'), '{:.0f}')} valid pairs, "
                f"{_nm(critic.get('n_pairs_distinct'), '{:.0f}')} distinct; AUROC over distinct pairs "
                f"{_auroc_nm(_get(critic, 'auroc_distinct', 'overall'))}"
            )
    missing = index.get("missing_edits") or []
    if missing:
        notes.append(f"- per-edit `metrics.json` not found: {', '.join(str(x) for x in missing)}")
    upstream = _source(report, "edit").get("upstream") or {}
    for up, info in upstream.items():
        info = info if isinstance(info, dict) else {}
        sha = _get(index, "inputs", str(up), "manifest_sha256")
        version = info.get("version")
        notes.append(
            f"- {up}: {info.get('kernel') or 'local'}, version {version if version is not None else 'not recorded'}, "
            f"manifest {str(sha)[:12] if sha else 'n/m'}"
        )
    if notes:
        lines += [*notes, ""]
    return lines


def capture_section(report: dict[str, Any]) -> list[str]:
    """``## Capture`` (S4 §6.5): the source (never a path), the device as the scene file states it, the lens and
    the registered share; nothing when the report has no ``capture``."""
    cap = report.get("capture")
    if not isinstance(cap, dict):
        return []
    lines = ["## Capture", "", f"- Source: {cap.get('source')}"]
    if cap.get("device"):
        lines.append(f"- Device: {cap['device']} (as stated in the scene file)")
    if cap.get("camera_model") is not None:
        dist = cap.get("max_distortion_px")
        dist_s = f"{dist:.1f} px" if _finite(dist) else "n/m"
        undist = _yes_nm(cap.get("undistorted"))
        lines.append(f"- Lens: {cap['camera_model']}, largest distortion {dist_s}, undistorted: {undist}")
    frac = cap.get("registered_frac")
    if _finite(frac):
        lines.append(f"- Registered: {100 * frac:.1f} % of ingested frames")
    return [*lines, ""]


def gpu_hours_section(report: dict[str, Any]) -> list[str]:
    """``## GPU-hours`` (ruling 30): one row per stage found, the total, the stages not found (split into stages
    outside the scene's declared chain and declared stages whose manifest is missing, when the report has the split)
    and the limits of the sum; nothing when no accelerator stage was found."""
    gh = report.get("gpu_hours")
    per_stage = gh.get("per_stage") if isinstance(gh, dict) else None
    if not isinstance(gh, dict) or not isinstance(per_stage, dict) or not per_stage:
        return []
    lines = [
        "## GPU-hours",
        "",
        "Summed from the stage manifests: `metrics.seconds` / 3600 of each of this scene's stages whose "
        "`configs/kaggle/<stage>.yaml` names an accelerator.",
        "",
    ]
    rows = [[str(s), _num(per_stage[s], "{:.4f}")] for s in sorted(per_stage, key=_pipeline_order)]
    rows.append(["**total**", f"**{_num(gh.get('total'), '{:.4f}')}**"])
    lines += _table(["stage", "GPU-hours"], rows)
    outside, missing = gh.get("outside_chain"), gh.get("missing")
    if isinstance(outside, list) and isinstance(missing, list):  # split against the scene's declared chain
        if outside:
            lines += [f"Not part of this scene's chain (not counted): {', '.join(str(s) for s in outside)}.", ""]
        if missing:
            lines += [
                "Declared for this scene, manifest not found (not counted, the total is a lower bound): "
                f"{', '.join(str(s) for s in missing)}.",
                "",
            ]
        if (outside or missing) and gh.get("chain_source"):
            lines += [f"The scene's chain is the `stages:` list of `{gh['chain_source']}`.", ""]
    else:  # no declared chain (or an older report): one list
        not_found = gh.get("not_found") or []
        if not_found:
            lines += [f"Not found (listed, not counted): {', '.join(str(s) for s in not_found)}.", ""]
    return [*lines, GPU_HOURS_LIMITS, ""]


def _span(v: Any, fmt: str) -> str | None:
    """``lo–hi`` of a recorded ``[lo, hi]`` pair, or None."""
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(_finite(x) for x in v):
        return f"{fmt.format(float(v[0]))}–{fmt.format(float(v[1]))}"
    return None


def _grid(block: Any) -> str | None:
    """``0.3 m and 15°``: the step of a recorded search block (``xy_m``, ``yaw_deg``), or None."""
    if isinstance(block, dict) and _finite(block.get("xy_m")) and _finite(block.get("yaw_deg")):
        return f"{float(block['xy_m']):g} m and {float(block['yaw_deg']):g}°"
    return None


def real_reloc_settings(cfg: dict[str, Any] | None) -> list[str]:
    """The start rule and the search settings as the record's ``config`` states them; ``not recorded`` without one
    (an older report), never the code's defaults."""
    if cfg is None:
        return [f"Reference poses are COLMAP's; the start offsets and the search settings are {NOT_RECORDED}."]
    m, deg = _span(cfg.get("offset_m"), "{:.2f}"), _span(cfg.get("offset_deg"), "{:g}")
    start = (
        f"Reference poses are COLMAP's; the start is the reference moved {m} m and {deg}° in the plane."
        if m is not None and deg is not None
        else f"Reference poses are COLMAP's; the start offsets are {NOT_RECORDED}."
    )
    if cfg.get("search") == "sift_depth":
        depth = _as_dict(cfg.get("sift_depth"))
        iterations = _num(depth.get("iterations"), "{:.0f}")
        seed = cfg.get("seed")
        draw = f" The start offsets use seed {seed}." if type(seed) is int else ""
        return [start, "", f"Mutual SIFT matches and rendered depth guide up to {iterations} updates. "
                f"Each update must improve the RGB match.{draw}"]  # fmt: skip
    coarse, fine = _grid(cfg.get("reloc")), _grid(cfg.get("reloc_fine"))
    search = f"steps of {coarse}" if coarse is not None else f"steps {NOT_RECORDED}"
    if fine is not None:
        search += f", then a second search from the result at {fine}"
    elif cfg.get("reloc_fine", "absent") is None:
        search += ", no second search"
    seed = cfg.get("seed")
    seeded = f"; start offsets drawn with seed {seed}" if isinstance(seed, int) and not isinstance(seed, bool) else ""
    return [start, "", f"Search (the record's settings): {search}{seeded}."]


_ARM_LABELS = {
    "real": "the real image, from the offset start",
    "control_rendered": "the render at the reference instead of the real image, from the same offset start",
    "control_no_offset": "the real image, from the reference itself (no start offset)",
}


def real_reloc_arm_labels(order: list[str], cfg: dict[str, Any] | None) -> list[str]:
    """One line per arm in ``order``: what it searched, with the record's ``gain_offset``; nothing without a
    recorded config (whether the images were fitted is then unknown)."""
    if cfg is None:
        return []
    gain = cfg.get("gain_offset")
    fitted = "; the observed image was fitted to the reference render (one gain and offset per channel)"
    lines = []
    for arm in order:
        label = _ARM_LABELS.get(arm)
        if label is None:
            lines.append(f"- `{arm}`: an arm this report's code does not describe (shown under its recorded name)")
        else:
            lines.append(f"- `{arm}`: {label}{fitted if gain is True else ''}")
    return ["Arms, in the record's order:", "", *lines, ""]


def real_reloc_section(report: dict[str, Any]) -> list[str]:
    """``## Real-photo re-localisation`` (S4 §6.7): the start rule and search settings from the record's ``config``,
    one row per arm in the record's order, what each arm searched, and the no-offset control's share within one
    search step (the step as the record states it); ``not recorded`` where an older report lacks them; nothing when
    the report has no ``real_reloc``."""
    rr = report.get("real_reloc")
    if not isinstance(rr, dict):
        return []
    cfg = rr.get("config") if isinstance(rr.get("config"), dict) else None
    lines = ["## Real-photo re-localisation", "", *real_reloc_settings(cfg), ""]
    if rr.get("status") == "partial":
        lines += [
            f"Status: partial ({_num(rr.get('n_done'), '{:.0f}')} of {_num(rr.get('n_frames'), '{:.0f}')} held-out "
            "frames, stopped by the time budget); no median is reported.",
            "",
        ]
        return lines
    if rr.get("status") != "ok":
        lines += [f"Status: {rr.get('status')} ({_num(rr.get('n_frames'), '{:.0f}')} held-out frames); no arm ran.", ""]
        return lines
    arms = _as_dict(rr.get("arms"))
    order = real_reloc_arm_order(rr.get("arm_order"), arms)
    rows = [
        [a, *(_num(_as_dict(arms[a]).get(k), "{:.3f}" if k.endswith("_m") else "{:.2f}") for k in REAL_RELOC_KEYS)]
        for a in order
    ]
    header = ["arm", "median position (m)", "worst position (m)", "median yaw (°)", "worst yaw (°)"]
    lines += _table(header, rows)
    lines += real_reloc_arm_labels(order, cfg)
    share = rr.get("within_one_step_share")
    step = _as_dict(rr.get("one_step"))
    if _finite(step.get("position_m")) and _finite(step.get("rotation_deg")):
        within = f"{float(step['position_m']):g} m and {float(step['rotation_deg']):g}°"
    else:
        within = f"the step is {NOT_RECORDED}"
    if cfg and cfg.get("search") == "sift_depth":
        percentage = _num(100 * share if _finite(share) else None, "{:.0f}")
        return [*lines, f"With no offset, {percentage}% of the {_num(rr.get('n_frames'), '{:.0f}')} held-out "
                f"poses stayed within {within}.", ""]  # fmt: skip
    lines += [
        f"{_num(rr.get('n_frames'), '{:.0f}')} held-out frames; control_no_offset within one search step "
        f"({within}): {_num(100 * share if _finite(share) else None, '{:.0f}')} %.",
        "",
    ]
    return lines


def to_markdown(
    report: dict[str, Any],
    title: str | None = None,
    acceptance: dict[str, Any] | None = None,
    eval_kernel: str | None = None,
    eval_version: int | None = None,
    evidence_files: dict[str, str] | None = None,
    page_file: str | None = None,
    private: bool = False,
) -> str:
    """The results page; with `acceptance` (a `<scene>.acceptance.json`) the page also holds the marked gate block
    that `world2 docs-sync` keeps current. `eval_kernel` / `eval_version` name the kernel whose `report.json` this
    is; with `evidence_files` (source name -> file, from the scene's evidence map) and `page_file` (this page's
    JSON) the page lists the gates the acceptance report reads from other files. With `private` (or a report that
    holds `private: true`) the page is numbers only: no image, image file name or link to the page of images
    (ADR-025, ruling 28)."""
    private = private or report.get("private") is True
    # pipeline order, whatever order the JSON came back in (save_json sorts keys)
    st = dict(sorted(report.get("stages", {}).items(), key=lambda kv: STAGES.index(kv[0]) if kv[0] in STAGES else 99))
    report = {**report, "stages": st}
    gen = report.get("generated", {}) or {}
    when = str(gen.get("when") or datetime.now(UTC).isoformat())[:10]
    added = [s for s in st if _added(report, s)]
    found_in = [s for s in st if s not in added]
    found = f"{len(found_in)} stages found: " + (", ".join(found_in) or "none")
    if added:
        noun = "stage" if len(added) == 1 else "stages"
        found += (
            f"; {len(added)} {noun} added with `world2 report --add-artifacts` from its own kernel's pulled output: "
            + ", ".join(added)
        )
    at = f" (eval at commit `{str(gen['commit'])[:12]}`)" if gen.get("commit") else ""
    status_extra = ""
    if acceptance is not None:
        acc_gen = acceptance.get("generated") or {}
        when = max(when, str(acc_gen.get("when") or "")[:10])
        if acc_gen.get("commit"):
            acc_at = f"acceptance report at commit `{str(acc_gen['commit'])[:12]}`"
            at = f"{at[:-1]}; {acc_at})" if at else f" ({acc_at})"
        status_extra = "; the acceptance gate block is generated by `world2 docs-sync` from the acceptance report"
    kernel = "the eval kernel"
    if eval_kernel:
        kernel = f"eval kernel `{eval_kernel}`" + (f" v{eval_version}" if eval_version is not None else "")
    images = "" if private else "`docs/results/README.md` (images and commentary), "
    lines = [f"# {title or 'Results — ' + str(report['scene'])}", ""]
    lines += [
        f"- **Status:** generated by `world2 report` from the `report.json` of {kernel} ({found}); "
        f"every number comes from a stage's `metrics.json`, nothing is typed by hand{status_extra}",
        f"- **Last updated:** {when}{at}",
        f"- **Related:** `docs/03-eval-plan.md` (gates), {images}"
        "`docs/02-kaggle-orchestration.md` (kernel history), `memory/SESSION_LOG.md`",
        "",
    ]
    if private:
        lines += [NUMBERS_ONLY, ""]
    if acceptance is not None:
        from world2.eval.docs_sync import ACCEPTANCE, _markers, gate_block

        start, end = _markers(ACCEPTANCE)
        lines += [start, gate_block(acceptance).rstrip("\n"), end, ""]
    if report.get("sources"):
        lines += [
            "## Sources",
            "",
            "Which kernel output each stage of this page reflects (the chain the eval kernel mounted)."
            + (
                ' A stage marked "added" was not mounted by the eval kernel: it was merged with '
                "`world2 report --add-artifacts` from that stage's own pulled output."
                if added
                else ""
            ),
            "",
        ]
        lines += sources_table(report)
    lines += capture_section(report)
    lines += gpu_hours_section(report)
    outside = outside_evidence(acceptance, evidence_files, page_file) if acceptance and evidence_files else []
    if outside:
        lines += [
            "## Gate evidence outside this page",
            "",
            "These acceptance gates read a file other than this page's JSON (`configs/evidence/"
            f"{report['scene']}.yaml`). A figure for the same metric in the tables below is this evaluation's own "
            "and is not the one the gate reads.",
            "",
        ]
        lines += outside
    rows = scoreboard(report)
    if rows:
        lines += ["## Scoreboard", ""]
        lines += _table(["M", "stage", "metric", "value"], rows)
    pe = st.get("jepa_plan_eval")
    if isinstance(pe, dict) and isinstance(pe.get("planning"), dict):
        lines += ["## Planning protocol and ablations (M4)", ""]
        lines.append(
            f"Headline ({_stage_label(report, 'jepa_plan_eval')}): {protocol_label(pe['planning'])}. "
            "Success = the robot base within 0.5 m of the goal; dead reckoning never reads the simulator's pose "
            "(ADR-010 / ADR-014); the true-pose column is the ablation."
        )
        controls = _as_dict(pe.get("planner_settings"))
        if controls.get("route_guidance"):
            lines.append("The route-guided CEM planner constrains the first action of each candidate before scoring.")
        if controls.get("fill_missing_goals"):
            lines.append("The sampler replaces missing requests before driving and shares the panel across variants.")
        if controls.get("coverage_mask") is False:
            lines.append("The coverage mask was disabled.")
        elif controls.get("coverage_min_frac") is not None:
            note = f"Coverage used `coverage_min_frac={controls['coverage_min_frac']}`."
            if controls.get("coverage_exception"):
                note += f" This run uses the living-room configuration exception {controls['coverage_exception']}."
            lines.append(note)
        lines.append("")
        lines += planning_table(pe)
    re_ = st.get("refiner_eval")
    if isinstance(re_, dict) and re_.get("lpips_refined") is not None:
        lines += ["## Refiner (M5)", ""]
        size = f" at {_f0(re_.get('width'))} × {_f0(re_.get('height'))}" if re_.get("width") else ""
        clip = f"{_f0(re_.get('frames'))}-frame clip" if re_.get("frames") else "clip"
        lines.append(
            f"{_stage_label(report, 'refiner_eval')}: {re_.get('gate', '')} — "
            f"{_num(re_.get('infer_s_per_clip'), '{:.1f}')} s per {clip}{size}, peak {_f2(re_.get('peak_gb'))} GB."
        )
        lines.append("")
        lines += refiner_table(re_)
    lines += edits_section(report)
    lines += real_reloc_section(report)
    lines += ["## All metrics per stage", ""]
    nulls = [p for p in report.get(NONFINITE_NULLS) or [] if isinstance(p, str)]
    if nulls:  # strict JSON wrote these as null; like any null they have no row below
        shown = ", ".join(f"`{p}`" for p in nulls)
        lines += [f"Not a finite number in the run, so written as null and left out below: {shown}.", ""]
    for stage, m in st.items():
        lines.append(f"### {stage}")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("|---|---|")
        # the edit stage's per-edit detail is in `## Edits`; here only the index's own scalars
        for k, v in flatten(m, depth=0 if stage == "edit" else 2):
            if private and (_MEDIA.search(k) or _MEDIA.search(_fmt(v))):
                continue  # a private page names no image or video file
            lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    return "\n".join(lines)


def write_report(
    artifacts: Path, scene: str, out_dir: Path, versions: dict[str, Any] | None = None, private: bool = False
) -> dict[str, Any]:
    """``report.json`` (strict JSON: a NaN or infinite number is written as null and its path listed under
    ``nonfinite_nulls``) and ``report.md`` rendered from it, in ``out_dir``; returns the report as written."""
    rep = finite_report(collect(artifacts, scene, versions, private=private))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json_strict(out_dir / "report.json", rep)
    (out_dir / "report.md").write_text(to_markdown(rep, private=private), encoding="utf-8")
    return rep
