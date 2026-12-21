"""Managed 360° installation diagnostics. Only the aggregate returned here can leave the private workspace."""

from __future__ import annotations

import json
import math
import re
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any, TypeGuard

from world2.common.io import (
    NONFINITE_NULLS,
    finite_report,
    load_json,
    save_json_strict,
    sha256_bytes,
    sha256_file,
    sha256_json,
)

if TYPE_CHECKING:
    from world2.eval.scale_check import ScaleResult

# S6 §6.8. The default eval mount also includes refiners. They do not belong to this chain.
UPSTREAM: dict[str, tuple[str, ...]] = {
    "capture": (),
    "recon": ("capture",),
    "proxy": ("capture", "recon"),
    "name_objects": ("capture", "proxy"),
    "rollouts": ("proxy",),
    "jepa_features": ("rollouts",),
    "jepa_train": ("rollouts", "jepa_features"),
    "jepa_plan_eval": ("proxy", "rollouts", "jepa_features", "jepa_train"),
}
UPSTREAM["eval"] = tuple(UPSTREAM)
GPU = ("recon", "proxy", "rollouts", "jepa_features", "jepa_train", "jepa_plan_eval")
_GOAL_COUNTS = ("n_requested_goals", "n_sampled_goals", "n_completed_goals")
_DIGEST = re.compile(r"[a-f0-9]{64}")
_PRIVATE = re.compile(r"[/\\]|!\[|\.(?:png|jpe?g|gif|webp|mov|mp4|insv|ply|pt)\b", re.I)


def _map(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> TypeGuard[float]:
    return type(value) in (int, float) and math.isfinite(value)


def _count(value: Any) -> TypeGuard[int]:
    return type(value) is int and value > 0


def _digest(value: Any) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


def _manifest_hash(obj: dict[str, Any]) -> str:
    """Byte representation of the standard write_manifest / save_json file, including its indentation."""
    return sha256_bytes(json.dumps(obj, sort_keys=True, indent=2).encode())


def _undefined_scalars(manifest: dict) -> list[str] | None:
    paths = manifest.get(NONFINITE_NULLS, [])
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        return None
    return [path for path in paths if path.startswith("metrics.")]


def rollout_sources(out: Path) -> dict[str, dict[str, str]]:
    """Bind each finished simulation before it can be used to export a replay."""
    from world2.viewer.tracks import ROLLOUT_FILES, rollout_dirs

    result = {}
    for folder in rollout_dirs(out):
        names = (*ROLLOUT_FILES, "rgb.mp4") if (folder / "rgb.mp4").is_file() else ROLLOUT_FILES
        result[folder.name] = {name: sha256_file(folder / name) for name in names}
    return result


def _check_chain(manifests: dict[str, dict], pending: set[str]) -> dict[str, float]:
    hashes = {k: _manifest_hash(m) for k, m in manifests.items() if k in UPSTREAM}
    capture = _map(manifests.get("capture"))
    scene, commit = capture.get("scene"), capture.get("commit")
    if set(manifests) != set(UPSTREAM):
        pending.add("chain")
    if not isinstance(scene, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", scene):
        pending.add("privacy")
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
        pending.add("commit")
    seconds = {}
    for stage, parents in UPSTREAM.items():
        m = _map(manifests.get(stage))
        if m.get("stage") != stage or m.get("scene") != scene or m.get("commit") != commit or m.get("status") != "done":
            pending.add("chain")
        if stage != "capture" and m.get("spherical_capture_sha256") != hashes.get("capture"):
            pending.add("capture")
        metrics = _map(m.get("metrics"))
        if not _digest(m.get("metrics_sha256")) or metrics.get("complete") is False or _undefined_scalars(m) is None:
            pending.add("metrics")
        # CLIP records its configured namespace/model. Only that exact identifier can contain a slash.
        review = metrics
        scorer = metrics.get("scorer")
        if (
            stage == "name_objects"
            and isinstance(scorer, str)
            and re.fullmatch(r"clip:[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", scorer)
            and scorer[5:] == _map(m.get("config")).get("clip_model")
        ):
            review = {k: v for k, v in metrics.items() if k != "scorer"}
        if _PRIVATE.search(json.dumps(review, ensure_ascii=False)):
            pending.add("privacy")
        duration = metrics.get("seconds")
        if _number(duration) and duration > 0:
            seconds[stage] = duration
        else:
            pending.add("duration")
        inputs = m.get("inputs")
        if not isinstance(inputs, list) or len(inputs) != len(parents):
            pending.add("dependencies")
            continue
        refs = {p["stage"]: p for p in inputs if isinstance(p, dict) and isinstance(p.get("stage"), str)}
        if set(refs) != set(parents) or any(
            ref.get("scene") != scene
            or ref.get("commit") != commit
            or ref.get("status") != "done"
            or ref.get("manifest_sha256") != hashes.get(parent)
            for parent, ref in refs.items()
        ):
            pending.add("dependencies")
    return seconds


def _registration(capture: dict, proof: dict, result: dict, pending: set[str], misses: set[str]) -> None:
    diag = _map(capture.get("diagnostics"))
    reg = _map(diag.get("registration"))
    source = _map(_map(capture.get("config")).get("source"))
    provenance = _map(source.get("provenance"))
    metrics = _map(capture.get("metrics"))
    if (
        metrics.get("projection") != "equirectangular"
        or provenance.get("projection") != "equirectangular"
        or not all(
            _digest(proof.get(k)) and proof[k] == provenance.get(k) for k in ("original_sha256", "export_sha256")
        )
        or proof.get("export_sha256") != reg.get("export_sha256")
        or _map(diag.get("preflight")).get("export_sha256") != reg.get("export_sha256")
        or not all(
            _digest(_map(diag.get("spherical_files")).get(f)) for f in ("views.json", "points.npz", "cameras.json")
        )
    ):
        pending.add("source")
    groups = reg.get("per_panorama")
    if not isinstance(groups, list) or not groups or not all(isinstance(g, dict) for g in groups):
        pending.add("registration")
        return
    ids = [g.get("frame_index") for g in groups]
    solved = [g.get("frame_index") for g in groups if g.get("supported")]
    total, registered = len(groups), len(solved)
    fraction = registered / total
    if (
        not all(type(i) is int and i >= 0 for i in ids)
        or sorted(set(ids)) != ids
        or solved != reg.get("solved_ids")
        or total != reg.get("n_ingested")
        or total != metrics.get("sampled_panoramas")
        or registered != reg.get("n_registered")
        or registered != metrics.get("registered_panoramas")
        or fraction != reg.get("registered_frac")
        or fraction != metrics.get("registered_frac")
    ):
        pending.add("registration")
        return
    result.update(sampled=total, registered=registered, registered_frac=fraction)
    if fraction < 0.9:
        misses.add("registration")


def _support(manifests: dict[str, dict], proof: dict, result: dict, pending: set[str]) -> None:
    from world2.recon.dataset import MASK_POLICY

    recon = _map(manifests.get("recon"))
    split = _map(recon.get("view_split"))
    if (
        not _digest(split.get("digest"))
        or not _digest(split.get("inputs_sha256"))
        or split.get("mask_policy") != MASK_POLICY
        or not all(_count(split.get(k)) for k in ("train_groups", "val_groups"))
        or not all(type(split.get(k)) is int and split[k] >= 0 for k in ("skipped", "unregistered"))
        or not isinstance(split.get("val"), list)
        or split.get("sampled") != result.get("sampled")
        or proof.get("split_sha256") != sha256_json(split)
        or any(_map(manifests.get(stage)).get("view_split") != split for stage in ("proxy", "name_objects"))
    ):
        pending.add("split")
        return
    scored = _map(recon.get("diagnostics")).get("scored_views")
    metrics = _map(recon.get("metrics"))
    if not isinstance(scored, list) or not scored or not all(isinstance(r, dict) for r in scored):
        pending.add("support")
        return
    views = [r.get("view") for r in scored]
    pixels = ("n_valid_pixels", "n_ssim_pixels")
    if (
        not all(isinstance(v, str) for v in views)
        or [v + ".jpg" for v in views] != split["val"][: len(scored)]
        or len(views) != metrics.get("n_views")
        or not all(_count(r.get(k)) for r in scored for k in pixels)
        or any(r["n_ssim_pixels"] > r["n_valid_pixels"] for r in scored)
        or any(sum(r[k] for r in scored) != metrics.get(k) for k in pixels)
        or any(
            not _number(metrics.get(k))
            or not all(_number(r.get(k)) for r in scored)
            or not math.isclose(sum(r[k] for r in scored) / len(scored), metrics[k], rel_tol=1e-10)
            for k in ("psnr", "ssim")
        )
    ):
        pending.add("support")
        return
    result.update({k: split[k] for k in ("train_groups", "val_groups", "skipped", "unregistered")})
    result.update({k: metrics[k] for k in (*pixels, "n_views", "psnr", "ssim")})
    result["scored_groups"] = len({v.split("_")[0] for v in views})


def _geometry(
    manifests: dict[str, dict], scale: ScaleResult, proof: dict, result: dict, pending: set[str], misses: set[str]
) -> None:
    from world2.capture.registration import spread_result

    cap = _map(manifests.get("capture"))
    reg = _map(_map(cap.get("diagnostics")).get("registration"))
    saved = _map(_map(_map(manifests.get("proxy")).get("diagnostics")).get("height_scale"))
    obs = scale.observation
    height = obs.scale
    if (
        height is None
        or saved.get("source") != "measured"
        or saved.get("capture_sha256") != _manifest_hash(cap)
        or not _digest(saved.get("program_sha256"))
        or any(saved.get(k) != v for k, v in asdict(height).items())
        or proof.get("length_sha256") != sha256_json(asdict(scale))
    ):
        pending.add("scale")
        return
    try:
        factor = height.metres_per_unit
    except ValueError:
        pending.add("scale")
        return
    result["camera_height_m"] = height.camera_height_m
    count = reg.get("supported_multi_view_groups")
    spread = reg.get("median_spread")
    if _count(count) and _number(spread) and spread >= 0 and proof.get("centres_verified") is True:
        metric = spread * factor
        result.update(supported_multi_view_groups=count, median_spread_m=metric)
        mode = _map(cap.get("metrics")).get("rig")
        if mode == "rig":
            result["pose_status"] = "pass"
        elif mode == "independent":
            result["pose_status"] = spread_result(metric, count)
    if result["pose_status"] == "pending":
        pending.add("pose")
    elif result["pose_status"] == "miss":
        misses.add("pose")
    if (
        scale.status not in ("pass", "miss")
        or obs.unit != "m"
        or obs.metres is None
        or not _number(obs.metres)
        or obs.metres <= 0
        or scale.estimated_m is None
        or not _number(scale.estimated_m)
        or scale.estimated_m <= 0
        or any(len({mark.group for mark in side}) < 2 for side in (obs.a, obs.b))
        or any(
            mark.group[0] != proof.get("export_sha256") or mark.group[1] not in reg.get("solved_ids", [])
            for mark in (*obs.a, *obs.b)
        )
    ):
        pending.add("scale")
        return
    error = abs(scale.estimated_m - obs.metres) / obs.metres
    expected = "pass" if error <= 0.1 + 1e-12 else "miss"
    if scale.status != expected or scale.scale_error != error:
        pending.add("scale")
        return
    result.update(scale_status=expected, scale_error=error, reference_m=obs.metres, estimated_m=scale.estimated_m)
    if expected == "miss":
        misses.add("scale")


def _planning(planner: dict, proof: dict, result: dict, pending: set[str]) -> None:
    """A rate only describes completed episodes. Keep its denominator visible even on a short rehearsal."""
    planning = _map(proof.get("planning"))
    rate = _map(planner.get("metrics")).get("success_rate")
    requested, sampled, completed = (planning.get(k) for k in _GOAL_COUNTS)
    if (
        proof.get("metrics_verified") is not True
        or not _count(requested)
        or type(sampled) is not int
        or type(completed) is not int
        or type(planning.get("n_goals")) is not int
        or not 0 <= completed == planning["n_goals"] <= sampled <= requested
    ):
        pending.add("planning")
        return
    result.update({k: planning[k] for k in _GOAL_COUNTS})
    if (
        completed == 0
        or not _number(rate)
        or not 0 <= rate <= 1
        or not _number(planning.get("success_rate"))
        or rate != planning["success_rate"]
        or not math.isclose(rate * completed, round(rate * completed), abs_tol=1e-8)
    ):
        pending.add("planning")
        return
    result["success_rate"] = rate


def _timing_basis(manifests: dict[str, dict], pending: set[str]) -> str:
    """Use the recorded scene declarations from every producer, including capture and eval."""
    modes = set()
    for stage in UPSTREAM:
        meta = _map(_map(_map(manifests.get(stage)).get("config")).get("scene_meta"))
        if meta.get("private") is not True:
            pending.add("privacy")
        synthetic, cpu = meta.get("synthetic"), meta.get("cpu_stages")
        if type(synthetic) is not bool or type(cpu) is not bool or (cpu and not synthetic):
            pending.add("provenance")
            continue
        modes.add("cpu_fixture" if cpu else "fixture_durations" if synthetic else "accelerator_stages")
    if len(modes) != 1 or "provenance" in pending:
        pending.add("provenance")
        return "unverified"
    return modes.pop()


def installation_summary(manifests: dict[str, dict], scale: ScaleResult) -> dict[str, Any]:
    """Qualify the evidence for review. Neither a synthetic run nor this summary can approve a site or M1–M4."""
    pending: set[str] = set()
    misses: set[str] = set()
    seconds = _check_chain(manifests, pending)
    evaluation = _map(manifests.get("eval"))
    proof = _map(_map(evaluation.get("diagnostics")).get("installation"))
    if proof.get("metrics_verified") is not True:
        pending.add("metrics")
    basis = _timing_basis(manifests, pending)
    hours = None
    if basis in ("fixture_durations", "accelerator_stages") and not pending.intersection(
        {"duration", "chain", "dependencies", "commit", "capture"}
    ):
        hours = math.fsum(seconds[s] for s in GPU) / 3600
        if hours > 6:
            misses.add("gpu_hours")
    result: dict[str, Any] = {
        "schema": "world2.installation-summary/1",
        "projection": "equirectangular",
        "unmasked_only": True,
        "synthetic": None if basis == "unverified" else basis != "accelerator_stages",
        "timing_basis": basis,
        "field_acceptance": "pending",
        "ply_review": "pending",
        "stage_seconds": seconds,
        "gpu_hours": hours,
        "pose_status": "pending",
        "scale_status": "pending",
    }
    _registration(_map(manifests.get("capture")), proof, result, pending, misses)
    if proof.get("metrics_verified") is True:
        _support(manifests, proof, result, pending)
        result["undefined_scalars"] = sum(len(_undefined_scalars(_map(manifests.get(s))) or []) for s in UPSTREAM)
    _geometry(manifests, scale, proof, result, pending, misses)
    _planning(_map(manifests.get("jepa_plan_eval")), proof, result, pending)
    # Fixed keys only. Gate scope, thresholds and decisions remain with the existing acceptance register.
    for stage, keys in (
        ("proxy", ("mask_agreement_median",)),
        ("name_objects", ("n_named",)),
        ("rollouts", ("n_rollouts",)),
        ("jepa_train", ("improvement_at_h4",)),
        ("jepa_plan_eval", ("pose_err_m",)),
    ):
        metrics = _map(_map(manifests.get(stage)).get("metrics"))
        for key in keys:
            if proof.get("metrics_verified") is True and _number(metrics.get(key)):
                result[key] = metrics[key]
            else:
                pending.add("metrics")
    planner = _map(_map(manifests.get("jepa_plan_eval")).get("config"))
    result["c3_b"] = planner.get("coverage_mask", True) is True and planner.get("coverage_min_frac") == 0.005
    result.update(
        pending=sorted(pending),
        misses=sorted(misses),
        status="miss" if misses else "pending" if pending else "ready_for_review",
    )
    return result


def _verify_views(cap: Path, recon: dict, proof: dict) -> None:
    """Replay the split and score support on the actual export, including dropped samples, calibration and masks."""
    import numpy as np

    from world2.capture.rig import verify_rig
    from world2.capture.views import capture_views
    from world2.common.camera import load_cameras
    from world2.recon.dataset import ColmapDataset
    from world2.recon.losses import ssim_support

    index = capture_views(cap, projection="equirectangular")
    assert index is not None
    proof.update(original_sha256=index.source.original_sha256, export_sha256=index.source.export_sha256)
    capture = load_json(cap / "manifest.json")
    groups = capture["diagnostics"]["registration"]["per_panorama"]
    if [g["frame_index"] for g in groups] != list(index.source.sampled):
        return
    cameras = load_cameras(cap / "cameras.json")
    if capture["metrics"]["rig"] == "rig":
        verify_rig(index, cameras)
    by_name = {c.name + ".jpg": c for c in cameras}
    spreads = []
    supported = 0
    directions = range(len(tuple(index.layout.angles())))
    for i, group in enumerate(groups):
        retained = {j for j in directions if f"p{i:06d}_v{j:02d}.jpg" in index.frames}
        posed = {j for j in retained if f"p{i:06d}_v{j:02d}.jpg" in by_name}
        if (
            sorted(retained) != group["retained"]
            or sorted(posed) != group["posed"]
            or not set(group["supported"]) <= posed
        ):
            return
        if len(posed) > 1:
            centres = np.stack([by_name[f"p{i:06d}_v{j:02d}.jpg"].position for j in posed])
            spread = float(np.max(np.linalg.norm(centres[:, None] - centres, axis=2)))
            if not math.isclose(spread, group["spread"], abs_tol=1e-8):
                return
            spreads.append(spread)
            supported += bool(group["supported"])
    reg = capture["diagnostics"]["registration"]
    proof["centres_verified"] = bool(
        spreads
        and len(spreads) == reg["multi_view_groups"]
        and supported == reg["supported_multi_view_groups"]
        and math.isclose(median(spreads), reg["median_spread"], abs_tol=1e-8)
    )
    split = recon["view_split"]
    ds = ColmapDataset(
        cap / "cameras.json", cap / "frames/images", "val", val_every=split["val_every"], downscale=split["downscale"]
    )
    ds.require_reconstruction(recon)
    for j, row in enumerate(recon["diagnostics"]["scored_views"]):
        item = ds[j]
        valid = item.valid
        if (
            valid is None
            or row["view"] != item.camera.name
            or row["n_valid_pixels"] != int(valid.sum())
            or row["n_ssim_pixels"] != int(ssim_support(valid).sum())
        ):
            return
    proof["split_sha256"] = sha256_json(split)


def metrics_match(values: dict, manifest: dict) -> bool:
    """Compare the finite scalar mirror and the identities of any undefined values (ADR-043)."""
    scalars = {k: v for k, v in values.items() if isinstance(v, (int, float, str, bool))}
    mirror = finite_report({"metrics": scalars})
    return sha256_json(mirror["metrics"]) == sha256_json(manifest["metrics"]) and _undefined_scalars(
        mirror
    ) == _undefined_scalars(manifest)


def inspect_inputs(paths: dict[str, Path], checks: dict, sources: dict | None = None) -> dict[str, Any]:
    """Check the mounted stage selection during eval or replay the same checks on a relocated private package."""
    proof: dict[str, Any] = {"length_sha256": sha256_json(checks["length"]), "checks_sha256": sha256_json(checks)}
    verified = set(paths) == set(UPSTREAM["eval"])
    if sources is not None:
        verified = verified and set(sources) == set(paths) - {"capture"}
    for stage, path in paths.items():
        metrics = path / "metrics.json"
        manifest = load_json(path / "manifest.json")
        if sources is not None and stage != "capture" and _map(sources.get(stage)).get("path") != str(metrics):
            verified = False
        if not metrics.is_file() or sha256_file(metrics) != manifest.get("metrics_sha256"):
            verified = False
            continue
        values = load_json(metrics)
        if not metrics_match(values, manifest):
            verified = False
        if stage == "recon" and finite_report(values).get("per_view") != manifest.get("diagnostics", {}).get(
            "scored_views"
        ):
            verified = False
        if stage == "jepa_plan_eval":
            planning = _map(values.get("planning"))
            proof["planning"] = {k: planning.get(k) for k in (*_GOAL_COUNTS, "n_goals", "success_rate")}
    proof["metrics_verified"] = verified
    # A partial chain may have usable tape evidence. Do not invent split or pose evidence.
    with suppress(KeyError, IndexError, ValueError, TypeError, OSError):
        _verify_views(paths["capture"], load_json(paths["recon"] / "manifest.json"), proof)
    return proof


def read_length(checks: dict) -> ScaleResult:
    from pydantic import TypeAdapter

    from world2.eval.scale_check import ScaleResult

    return TypeAdapter(ScaleResult).validate_json(json.dumps(checks["length"], allow_nan=False), strict=True)


def installation_markdown(summary: dict[str, Any]) -> str:
    """Render only the output of installation_summary, never the private eval index."""
    scope = {
        "unverified": "Capture or execution provenance is incomplete or inconsistent. Accelerator time is withheld.",
        "cpu_fixture": "Synthetic CPU rehearsal. Capture uses supplied poses and a fixture duration. No GPU was used.",
        "fixture_durations": "Synthetic fixture. Scores and durations are test inputs.",
        "accelerator_stages": "Private installation diagnostics.",
    }
    lines = [
        "# Managed 360° capture",
        "",
        scope[summary["timing_basis"]],
        "Image metrics use unmasked pixels only. Whole panoramas are held out together.",
        "Field acceptance and PLY review remain pending. M1–M4 require separate acceptance evidence.",
        "Planning rates use completed goals. M4.planning requires at least 20 completed goals (ADR-043).",
        "",
        f"Evidence is **{summary['status'].replace('_', ' ')}**.",
        "Provisional targets are 90% registration, at most 2 cm median spread for independent poses, "
        "at most 10% length error and at most 6 GPU-hours.",
    ]
    if summary["c3_b"]:
        lines.append(
            "Planning uses C3 B (0.005, ADR-054 D2). The exception applies only to the living room under v1.0."
        )
    for key in ("pending", "misses"):
        if summary[key]:
            lines.append(f"- {key.capitalize()} — " + ", ".join(summary[key]))
    lines.extend(["", "| Measurement | Value |", "|---|---:|"])
    for name, label in (
        ("sampled", "Sampled panoramas"),
        ("registered", "Registered panoramas"),
        ("registered_frac", "Registered fraction"),
        ("train_groups", "Training panoramas"),
        ("val_groups", "Held-out panoramas"),
        ("scored_groups", "Scored panoramas"),
        ("skipped", "Skipped cuts"),
        ("unregistered", "Unregistered cuts"),
        ("n_views", "Scored views"),
        ("n_valid_pixels", "Unmasked pixels"),
        ("n_ssim_pixels", "SSIM centres"),
        ("psnr", "PSNR (dB)"),
        ("ssim", "SSIM"),
        ("mask_agreement_median", "Median mask IoU"),
        ("n_named", "Named objects"),
        ("n_rollouts", "Rollouts"),
        ("improvement_at_h4", "Latent gain at horizon 4"),
        ("pose_err_m", "Predictor position error (m)"),
        ("n_requested_goals", "Requested planning goals"),
        ("n_sampled_goals", "Sampled planning goals"),
        ("n_completed_goals", "Completed planning goals"),
        ("success_rate", "Planning success rate"),
        ("undefined_scalars", "Undefined stage scalars recorded as null"),
        ("pose_status", "Camera pose check"),
        ("supported_multi_view_groups", "Supported multi-view panoramas"),
        ("median_spread_m", "Median centre spread (m)"),
        ("camera_height_m", "Camera height (m)"),
        ("reference_m", "Reference length (m)"),
        ("estimated_m", "Estimated length (m)"),
        ("scale_error", "Relative length error"),
        ("scale_status", "Independent length check"),
        ("gpu_hours", "GPU-hours across six stages"),
    ):
        value = summary.get(name)
        display = f"{value:.8g}" if _number(value) else value or "pending"
        if name == "gpu_hours" and summary["timing_basis"] == "cpu_fixture":
            display = "not applicable"
        lines.append(f"| {label} | {display} |")
    lines.extend(["", "| Stage | Seconds |", "|---|---:|"])
    for stage in UPSTREAM:
        seconds = summary["stage_seconds"].get(stage)
        duration = f"{seconds:.8g}" if seconds is not None else "pending"
        lines.append(f"| {stage} | {duration} |")
    return "\n".join(lines) + "\n"


def write_installation(out: Path, inputs: list[dict], evaluation: dict) -> None:
    """Finalize only once eval has its own duration. Keep the raw report and identifiers private."""
    manifests = {row["stage"]: load_json(Path(row["path"]) / "manifest.json") for row in inputs}
    manifests["eval"] = evaluation
    length = read_length(load_json(out / "scale_check.json"))
    result = installation_summary(manifests, length)
    save_json_strict(out / "installation.json", result)
    (out / "installation.md").write_text(installation_markdown(result), encoding="utf-8")
