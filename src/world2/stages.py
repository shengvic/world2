"""Pipeline stages: one function per stage, used by the CLI and by Kaggle kernels alike.

Every stage reads upstream artifacts through ``find_input`` and writes
``artifacts/<stage>/<scene>/`` plus ``manifest.json`` and ``metrics.json``. Stages are idempotent
and resumable: re-running with existing outputs continues or returns quickly.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import numpy as np

from world2.common.budget import TimeBudget
from world2.common.camera import load_cameras
from world2.common.io import load_json, load_npz, save_json, write_image
from world2.common.log import get_logger
from world2.common.paths import Workspace
from world2.eval.edit_plan import DRIVE_STEPS as DRIVE_STEPS  # re-exported
from world2.eval.edit_plan import drive_failure_reason as drive_failure_reason  # re-exported
from world2.eval.edit_plan import drive_rollout, plan_drive
from world2.kaggle.artifacts import find_input, latest_metrics, read_manifest

if TYPE_CHECKING:
    from world2.capture.panorama import MaskSettings, ViewLayout
    from world2.capture.settings import CaptureSettings
    from world2.capture.sparse_model import SparseModel
    from world2.eval.planning_eval import Episode
    from world2.jepa.encoder import VideoEncoder
    from world2.jepa.planner import CemConfig
    from world2.jepa.predictor import ActionConditionedPredictor
    from world2.proxy.program import SceneProgram
    from world2.render.backend import RenderOutput, SplatRenderer
    from world2.render.compositor import SceneAssets
    from world2.sim.generation import Listing
    from world2.sim.occupancy import OccupancyGrid

log = get_logger("world2.stages")

StageFn = Callable[["StageContext"], dict[str, Any]]
REGISTRY: dict[str, StageFn] = {}


class StageContext:
    def __init__(self, stage: str, scene: str, cfg: dict[str, Any], ws: Workspace, budget: TimeBudget) -> None:
        self.stage = stage
        self.scene = scene
        self.cfg = cfg
        self.ws = ws
        self.budget = budget
        self.out = ws.stage_dir(stage, scene)
        self.inputs: list[dict[str, Any]] = []
        # Only the dedicated local worker sets this. A scene config cannot opt out of provenance.
        self.experimental_export_sha256: str | None = None
        self.manifest_extra: dict[str, Any] = {}  # top-level manifest blocks beside ``config`` (write_manifest)
        # Lists and nested values for the manifest's ``diagnostics`` key, kept on success and on failure.
        self.diagnostics: dict[str, Any] = {}
        # The descriptor that holds ``out`` for this run (``_sole_run``), passed to shard children; None without one.
        self.lock_fd: int | None = None

    def input(self, stage: str, required: bool = True) -> Path | None:
        # A rejected capture can still contain an earlier run's frames and cameras.
        d = find_input(stage, self.scene, self.ws, require_done=stage == "capture")
        if d is None and required:
            raise FileNotFoundError(f"stage {self.stage} needs artifacts of {stage}/{self.scene}; run that stage first")
        if d is not None:
            m = read_manifest(d) or {}
            if stage == "rollouts":
                from world2.sim.generation import check_manifest_generation

                check_manifest_generation(d / "rollouts", m)
            if stage == "rollouts" and m.get("status") == "failed":
                # a refused or broken rollouts run leaves the folder with what was there before, which is not what
                # that run was asked for: reading it is the reader's explicit word, kept in its manifest's config
                word = self.cfg.get("accept_failed_rollouts", False)
                if not isinstance(word, bool):
                    # a quoted "false" is a true string: only the boolean is the word, so the manifest's config
                    # never records a word that reads no beside an input that was read
                    raise ValueError(
                        f"stage {self.stage}: accept_failed_rollouts must be true or false, got the "
                        f"{type(word).__name__} {word!r}. Nothing was read. Give it as -o accept_failed_rollouts=true "
                        "or as a YAML boolean."
                    )
                if not word:
                    raise RuntimeError(
                        f"stage {self.stage}: the rollouts input {d} is the output of a failed run (its manifest "
                        "reads status 'failed'), so the folder may not hold the rollouts that run was asked for. "
                        "Nothing there was changed. Run the rollouts stage again until it finishes (it resumes), "
                        "or set accept_failed_rollouts=true to read the finished rollouts the folder holds."
                    )
                log.warning("stage %s: reading the rollouts of a failed run (accept_failed_rollouts)", self.stage)
            identity: dict[str, str] = {}
            if m.get("spherical_capture_sha256") or (m.get("metrics") or {}).get("projection") == "equirectangular":
                from world2.common.io import sha256_file

                identity["manifest_sha256"] = sha256_file(d / "manifest.json")
                self.manifest_extra.setdefault(
                    "spherical_capture_sha256", m.get("spherical_capture_sha256") or identity["manifest_sha256"]
                )
            self.inputs.append(
                {
                    "stage": stage,
                    "scene": self.scene,
                    "path": str(d),
                    "commit": m.get("commit"),
                    "status": m.get("status"),
                    **identity,
                }
            )
        return d

    def renderer(self) -> Any:
        from world2.render.backend import get_renderer

        return get_renderer(str(self.cfg.get("renderer", "auto")), eps2d=float(self.cfg.get("renderer_eps2d", 0.3)))

    def device(self) -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"


def rehearse_capture(
    mount: Path,
    provenance: dict[str, Any],
    ws: Workspace,
    *,
    views: ViewLayout | None = None,
    mask: MaskSettings | None = None,
) -> dict[str, Any]:
    """Run capture alone in a private workspace. The reviewed digests come from outside the mount."""
    from world2.capture.projection import ProjectionProvenance
    from world2.capture.settings import CaptureRejected
    from world2.capture.source import resolve_reviewed_export

    try:
        proof = ProjectionProvenance.model_validate(provenance)
    except ValueError:
        raise CaptureRejected("Invalid reviewed export provenance.") from None
    if proof.projection != "equirectangular":
        raise CaptureRejected("Rehearsal requires stitched equirectangular provenance.")
    approved = resolve_reviewed_export(mount, proof.export_sha256)
    return _rehearse_clip(
        approved, proof.export_sha256, ws, 120, views, mask, {**proof.model_dump(), "note": "Reviewed stitched export"}
    )


def rehearse_export_only(
    mp4: Path,
    export_sha256: str,
    ws: Workspace,
    *,
    target_frames: int = 30,
    views: ViewLayout | None = None,
) -> dict[str, Any]:
    """Local CPU geometry experiment for a tagged export whose camera original is unavailable."""
    from world2.capture.settings import CaptureRejected
    from world2.capture.source import verify_export_file
    from world2.common.paths import is_kaggle

    if is_kaggle() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        raise CaptureRejected("Export-only rehearsal is local only.")
    if type(target_frames) is not int or target_frames < 2:
        raise CaptureRejected("Select at least two panoramas.")
    if ws.root.exists() or ws.root.is_symlink():
        raise CaptureRejected("Choose a new private workspace for each export-only rehearsal.")
    approved = verify_export_file(mp4, export_sha256)
    ws.root.mkdir(mode=0o700, parents=True)
    try:
        return _rehearse_clip(approved, export_sha256, ws, target_frames, views, None, None)
    finally:
        # A start that recorded nothing leaves the path free for a retry, even if the empty stage folders
        # were already made. The first folder that holds a record, or any other file, stops the removal.
        stage = ws.stage_dir("capture", "export_only", create=False)
        with suppress(OSError):
            for folder in (stage, stage.parent, ws.artifacts, ws.root):
                if folder.exists():
                    folder.rmdir()


def _rehearse_clip(
    approved: Path,
    export_sha256: str,
    ws: Workspace,
    target_frames: int,
    views: ViewLayout | None,
    mask: MaskSettings | None,
    provenance: dict[str, Any] | None,
) -> dict[str, Any]:
    import shutil
    import tempfile

    from world2.capture.panorama import MaskSettings, ViewLayout
    from world2.capture.settings import CaptureRejected
    from world2.capture.source import resolve_reviewed_export

    source: dict[str, Any] = {
        "kind": "video",
        "projection": "equirectangular",
        "target_frames": target_frames,
        "min_sharpness": 20.0,
        "camera_model": "PINHOLE",
        "undistort": False,
        "rig": "auto",
        "views": (views or ViewLayout()).model_dump(mode="json"),
        "mask": (mask or MaskSettings()).model_dump(mode="json"),
    }
    cfg: dict[str, Any] = {"source": source, "preflight": "enforce", "min_registered_frac": 0.9}
    if provenance is None:
        cfg["experiment"] = {
            "mode": "export_only",
            "acceptance_eligible": False,
            "original_sha256": None,
            "export_sha256": export_sha256,
        }
    else:
        source["provenance"] = provenance
    # A verified, neutrally named snapshot keeps the original name out of native decoder errors.
    # The local experiment stages it in its own private workspace, so an interrupted run leaves no copy elsewhere.
    with tempfile.TemporaryDirectory(dir=ws.root if provenance is None else None) as tmp:
        try:
            shutil.copyfile(approved, Path(tmp) / "export.mp4")
        except OSError:
            raise CaptureRejected("Cannot stage the reviewed export in private temporary storage.") from None
        snapshot = resolve_reviewed_export(Path(tmp), export_sha256)
        runtime = {**cfg, "source": {**source, "path": str(snapshot)}}
        scene = "export_only" if provenance is None else "rehearsal"
        ctx = StageContext("capture", scene, runtime, ws, TimeBudget.unlimited())
        if provenance is None:
            ctx.experimental_export_sha256 = export_sha256
        return _execute_stage(ctx, manifest_config=cfg)


def stage(name: str) -> Callable[[StageFn], StageFn]:
    def deco(fn: StageFn) -> StageFn:
        REGISTRY[name] = fn
        return fn

    return deco


# --------------------------------------------------------------------------------------------
@stage("capture")
def stage_capture(ctx: StageContext) -> dict[str, Any]:
    """Frames + cameras.json. Sources: simroom (synthetic), photos/video dir (ingest + COLMAP),
    dataset (images + existing cameras.json or COLMAP sparse)."""
    from world2.capture import lens
    from world2.capture.registration import rejection_message
    from world2.capture.settings import capture_settings

    settings = capture_settings(ctx.cfg)
    src = ctx.cfg.get("source", {"kind": "simroom"})
    kind = src.get("kind", "simroom")
    out = ctx.out
    if kind == "simroom":
        from world2.capture.synthetic import SimRoomSpec, make_simroom, write_simroom

        spec = SimRoomSpec(**{k: v for k, v in src.items() if k != "kind"})
        room = make_simroom(spec)
        write_simroom(room, out, ctx.renderer())
        return {"n_frames": len(room.cameras), "n_gaussians_gt": len(room.gaussians), "kind": kind}
    if kind == "fetched":
        import shutil

        fetched = ctx.input("fetch_data")
        assert fetched is not None
        for item in ("frames", "cameras.json", "points.npz", "colmap"):
            src_p = fetched / item
            if not src_p.exists():
                continue
            dst = out / item
            if src_p.is_dir():
                shutil.copytree(src_p, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src_p, dst)
        meta = load_json(out / "frames" / "meta.json")
        return {
            "n_frames": meta.get("n_frames"),
            "kind": kind,
            "registered": len(load_cameras(out / "cameras.json")) if (out / "cameras.json").exists() else 0,
        }
    from world2.capture.ingest import check_clip_sizes, ingest, ingest_clips

    frames = out / "frames"
    capture_id = src.get("capture")
    sli_root: Path | None = None
    pose_source = src.get("pose_source", "colmap")
    multi = False  # several clips of one place: a `paths` source, whatever its length (S4 §6.1)
    if kind in ("photos", "video"):
        import shutil

        from world2.capture.source import resolve_capture_sources

        # A registered capture id resolves on the shared data root and is hashed before any frame is written.
        sources, sli_root = resolve_capture_sources(src)
        multi = src.get("paths") is not None
        if multi:
            check_clip_sizes(sources)  # one shared camera needs one frame size (S4 §6.1)
        preflight_source: Path | list[Path] = sources if multi else sources[0]
        preflight_status = _capture_preflight(ctx, settings, kind, preflight_source, pose_source, sli_root, capture_id)
        if ctx.diagnostics["preflight"].get("projection") == "equirectangular":
            return _capture_sphere(ctx, settings)
        # A new flat video cannot inherit spherical identities or masks from an earlier solve.
        (out / "views.json").unlink(missing_ok=True)
        shutil.rmtree(frames / "masks", ignore_errors=True)
        # Frames of an earlier run would be taken for this run's (S4 §6.3): the originals an undistorted run kept,
        # and ingested frames this run does not overwrite (a shorter re-run). Nothing in either is resume state.
        shutil.rmtree(frames / "distorted", ignore_errors=True)
        shutil.rmtree(frames / "images", ignore_errors=True)
        if multi:
            meta = ingest_clips(
                sources,
                frames,
                max_side=settings.max_side,
                target_frames=settings.target_frames,
                min_sharpness=settings.min_sharpness,
                settings=settings,
            )
        else:
            meta = ingest(
                sources[0],
                frames,
                max_side=settings.max_side,
                target_frames=settings.target_frames,
                min_sharpness=settings.min_sharpness,
                settings=settings,
            )
    elif kind == "dataset":
        meta = ingest(src["images"], frames, max_side=settings.max_side)
        preflight_status = None
    else:
        raise ValueError(f"unknown capture source kind {kind!r}")
    report: dict[str, Any] | None = None  # the registration gate's report, when it ran
    sm: SparseModel | None
    if pose_source == "cameras_json":
        from world2.capture.colmap import sparse_from_cameras_json

        sm = sparse_from_cameras_json(Path(src["cameras_json"]), out)
    elif pose_source == "colmap_dir":
        from world2.capture.sparse_model import read_colmap_dir

        sm = read_colmap_dir(Path(src["colmap_dir"]))
        sm.save(out)
    else:
        sm, report = _capture_colmap(ctx, settings, kind, frames, meta)
    record_params: dict[str, Any] = {
        "scene": ctx.scene,
        "max_side": settings.max_side,
        "target_frames": settings.target_frames,
        "pose_source": pose_source,
        "n_frames": meta["n_frames"],
        "registered": sm.n_registered if sm is not None else 0,
    }
    if report is not None:
        record_params.update({k: report[k] for k in _REGISTRATION_RECORD_KEYS})
        record_params.update({"min_sharpness": settings.min_sharpness, "camera_model": settings.camera_model})
        if not report["passed"]:
            _reject_capture(ctx, sli_root, capture_id, record_params, rejection_message(report))
    assert sm is not None  # a missing model always fails the gate above
    # The lens step (S4 §6.3): after the gate, before the success record; COLMAP's poses of a clip or photo
    # folder, or a supplied COLMAP model with a distortion term. Never for the `dataset` kind.
    lens_record: dict[str, Any] | None = None
    if kind in ("photos", "video") and (
        report is not None or (pose_source == "colmap_dir" and lens.has_distortion(sm.camera_model, sm.camera_params))
    ):
        lens_record = _capture_lens(
            ctx, settings, sm, meta, sli_root, capture_id, record_params, check_names=pose_source == "colmap_dir"
        )
        record_params.update(
            {"max_distortion_px": lens_record["max_distortion_px"], "undistorted": lens_record["undistorted"]}
        )
        record_params.update(
            {k: lens_record[k] for k in ("valid_area_frac", "source_used_frac") if lens_record[k] is not None}
        )
    metrics: dict[str, Any] = {
        "n_frames": meta["n_frames"],
        "registered": sm.n_registered,
        "kind": kind,
        "pose_source": pose_source,
    }
    if multi:
        metrics["n_clips"] = len(meta["clips"])
    if preflight_status is not None:
        metrics["preflight_status"] = preflight_status
    if report is not None:
        metrics.update({"registered_frac": report["registered_frac"], "n_models": report["n_models"]})
        if report["mean_reproj_error"] is not None:
            metrics["mean_reproj_error"] = report["mean_reproj_error"]
    if lens_record is not None:
        metrics.update({k: lens_record[k] for k in ("camera_model", "max_distortion_px", "undistorted")})
        metrics.update(
            {
                k: lens_record[k]
                for k in ("focal_aspect", "valid_area_frac", "source_used_frac", "crop_unsuitable")
                if lens_record[k] is not None
            }
        )
    if sli_root is not None:
        metrics.update({"capture_id": capture_id, "ingest_id": None})
        status = "ok" if meta["n_frames"] > 0 and sm.n_registered > 0 else "failed"
        try:
            rec = _record_capture_ingest(ctx, sli_root, str(capture_id), record_params, status)
            metrics["ingest_id"] = rec["ingest_id"]
        except (OSError, ValueError, KeyError) as e:
            # The frames and poses are done; losing the bookkeeping line must not throw them away.
            log.warning("capture %s: ingest record not written: %s", capture_id, e)
            metrics["ingest_error"] = str(e)
    return metrics


def _capture_sphere(ctx: StageContext, settings: CaptureSettings) -> dict[str, Any]:
    """Solve in a fresh directory. Publish a complete camera and mask inventory only after the source gate."""
    import tempfile
    from dataclasses import asdict

    from world2.capture import colmap
    from world2.capture.registration import summarize_groups
    from world2.capture.settings import CaptureRejected
    from world2.capture.sparse_model import SparseModel
    from world2.capture.views import SOLVED_FILES, export_views
    from world2.common.io import sha256_file

    src = ctx.cfg["source"]
    if src.get("pose_source", "colmap") != "colmap":
        raise CaptureRejected("Spherical poses must be solved from the verified export.")
    if src.get("camera_model", "PINHOLE") != "PINHOLE" or settings.undistort is True:
        raise CaptureRejected("Cut views require fixed PINHOLE intrinsics and no lens correction.")
    preflight = ctx.diagnostics["preflight"]
    with tempfile.TemporaryDirectory(dir=ctx.out, prefix=".sphere-") as tmp:
        work = Path(tmp) / "capture"
        experiment = ctx.experimental_export_sha256
        index = export_views(ctx.cfg, work, experimental_export_sha256=experiment)
        if index.source.export_sha256 != preflight["export_sha256"]:
            raise CaptureRejected("The export changed after preflight. Verify the source again.")
        if experiment is not None:
            ctx.diagnostics["extraction"] = {
                "sampled_panoramas": len(index.panoramas),
                "views": len(index.frames),
                "skipped": len(index.skipped),
                "views_sha256": sha256_file(work / "views.json"),
            }
        mapper = work / "colmap"
        started = time.perf_counter()
        try:
            sm = colmap.run_colmap(
                work / "frames/images",
                mapper,
                camera_model="PINHOLE",
                projection="equirectangular",
                rig=settings.rig,
                min_registered_frac=settings.min_registered_frac,
                experimental_export_sha256=experiment,
            )
        except colmap.ColmapNoModel as exc:
            empty = SparseModel([], np.empty((0, 3)), np.empty((0, 3)), 0, len(index.frames))
            ctx.diagnostics["registration"] = asdict(
                summarize_groups(index, empty, None, min_registered_frac=settings.min_registered_frac)
            )
            raise CaptureRejected(f"No model with translation. Walk between textured surfaces. {exc}") from exc
        finally:
            ctx.diagnostics["colmap_seconds"] = time.perf_counter() - started
        info = load_json(mapper / "colmap_info.json")
        report = info["groups"]
        ctx.diagnostics["registration"] = report
        ctx.diagnostics["solver"] = {key: info[key] for key in ("rig", "pairs", "fallback_reason", "model_groups")}
        if not report["passed"]:
            raise CaptureRejected(
                f"Only {report['n_registered']}/{report['n_ingested']} sampled panoramas have translated support "
                f"in one model. Need {settings.min_registered_frac:.0%}. Improve overlap and repeat the walk."
            )
        names = sorted(Path(name).stem for name in index.frames)
        save_json(work / "frames/meta.json", {"n_frames": len(names), "names": names, "projection": "equirectangular"})
        for name in ("cameras.json", "points.npz"):
            (work / name).write_bytes((mapper / name).read_bytes())
        ctx.diagnostics["spherical_files"] = {name: sha256_file(work / name) for name in SOLVED_FILES}
        for item in work.iterdir():
            target = ctx.out / item.name
            if target.exists() or target.is_symlink():
                target.rename(Path(tmp) / item.name)
            item.rename(target)
    return {
        **({"mode": "export_only", "acceptance_eligible": False} if experiment is not None else {}),
        "kind": "video",
        "projection": "equirectangular",
        "pose_source": "colmap",
        "preflight_status": preflight["status"],
        "camera_model": sm.camera_model,
        "undistorted": False,
        "n_frames": len(index.frames),
        "registered": sm.n_registered,
        "sampled_panoramas": report["n_ingested"],
        "registered_panoramas": report["n_registered"],
        "registered_frac": report["registered_frac"],
        "n_models": info["maps"],
        "rig": info["rig"],
        "mean_reproj_error": sm.mean_reproj_error,
        "colmap_seconds": ctx.diagnostics["colmap_seconds"],
    }


def _capture_preflight(
    ctx: StageContext,
    settings: CaptureSettings,
    kind: str,
    source_path: Path | list[Path],
    pose_source: str,
    sli_root: Path | None,
    capture_id: Any,
) -> str:
    """Pre-flight inside the stage (S4 §6.2), before ingest and COLMAP; returns the status for the metrics.

    Projection is always resolved. Other checks run only when COLMAP fits the poses, so a supplied pose run
    records pre-flight as not checked. Under ``enforce`` a fail writes the failed registry record (when a
    capture id was used) and stops the stage; under ``report`` the stage carries on. A list (a ``paths``
    source) gets the multi-clip report.
    """
    from world2.capture.preflight import failed_checks, projection_report, run_preflight, write_preflight

    if pose_source in ("cameras_json", "colmap_dir"):
        report = projection_report(source_path, kind, settings)
        if report is None:
            reason = f"poses supplied by pose_source: {pose_source}; pre-flight runs only before COLMAP"
            ctx.diagnostics["preflight"] = {"status": "not_checked", "reason": reason}
            (ctx.out / "preflight.json").unlink(missing_ok=True)
            return "not_checked"
    else:
        report = run_preflight(source_path, kind, settings)
    write_preflight(report, ctx.out / "preflight.json")
    ctx.diagnostics["preflight"] = report
    failed = failed_checks(report)
    declared = settings.provenance.projection if settings.provenance else None
    if "equirectangular" in (report.get("projection"), settings.projection, declared):
        # S6 reads registered originals, even on rejection. Its diagnostics stay with the local run.
        sli_root = None
    log.info("capture %s: pre-flight %s%s", ctx.scene, report["status"], f" ({', '.join(failed)})" if failed else "")
    blocked = report.get("projection") == "unresolved" or (
        report.get("projection") == "equirectangular"
        and (
            pose_source != "colmap"
            or bool({"parallax", "view_resolution", "masked_fraction", "retained_panoramas"} & set(failed))
        )
    )
    if blocked or (report["status"] == "fail" and settings.preflight == "enforce"):
        params = {
            "scene": ctx.scene,
            "max_side": settings.max_side,
            "target_frames": settings.target_frames,
            "pose_source": pose_source,
            "min_sharpness": settings.min_sharpness,
            "preflight_status": report["status"],
            "preflight_failed": failed,
        }
        sentences = "; ".join(f"{c['name']}: {c['sentence']}" for c in report["checks"] if c["status"] == "fail")
        if blocked:
            params["n_frames"] = 0
            issue = next(c for c in report["checks"] if c["status"] == report["status"])
            _reject_capture(ctx, sli_root, capture_id, params, issue["sentence"])
        if ctx.experimental_export_sha256 is not None:
            # The local experiment has no report-only mode, and its reason names no private location.
            where = f"see {ctx.out.relative_to(ctx.ws.root) / 'preflight.json'} in the private workspace"
        else:
            where = f"see {ctx.out / 'preflight.json'}, or set capture.preflight: report to continue anyway"
        _reject_capture(
            ctx,
            sli_root,
            capture_id,
            params,
            f"pre-flight failed on {', '.join(failed)} ({sentences}); {where}",
        )
    return str(report["status"])


def _capture_colmap(
    ctx: StageContext, settings: CaptureSettings, kind: str, frames: Path, meta: dict[str, Any]
) -> tuple[SparseModel | None, dict[str, Any] | None]:
    """COLMAP on the ingested frames, then the registration gate's report (S4 §6.4) for a clip or photo folder.

    The gate applies when COLMAP fits the poses of a clip or photo folder; the `dataset` kind keeps the earlier
    rule (registered > 0) and gets no report. Returns ``(model or None, report or None)``; the caller acts on it.
    """
    from world2.capture import colmap
    from world2.capture.registration import registration_report

    out = ctx.out
    gated = kind in ("photos", "video")
    matcher: Literal["exhaustive", "sequential"] = "sequential" if settings.matcher == "sequential" else "exhaustive"
    sm: SparseModel | None
    try:
        sm = colmap.run_colmap(frames / "images", out / "colmap", matcher=matcher, camera_model=settings.camera_model)
    except colmap.ColmapNoModel:
        if not gated:
            raise
        sm = None
    if sm is not None:
        (out / "cameras.json").write_bytes((out / "colmap" / "cameras.json").read_bytes())
        (out / "points.npz").write_bytes((out / "colmap" / "points.npz").read_bytes())
    if not gated:
        return sm, None
    per_clip: dict[str, Any] = {}  # several clips (S4 §6.1); a single source keeps today's call and report
    if meta.get("clips") is not None:
        per_clip = {"clips": meta["clips"], "image_reproj_error": sm.image_reproj_error if sm is not None else None}
    report = registration_report(
        list(meta["names"]),
        [c.name for c in sm.cameras] if sm is not None else [],
        sm.model_sizes if sm is not None else [],
        sm.mean_reproj_error if sm is not None else None,
        settings.min_registered_frac,
        **per_clip,
    )
    ctx.diagnostics["registration"] = report
    return sm, report


def _reject_capture(
    ctx: StageContext, sli_root: Path | None, capture_id: Any, params: dict[str, Any], message: str
) -> NoReturn:
    """Stop the stage with ``CaptureRejected``, first writing the failed registry record when a capture id was used."""
    from world2.capture.settings import CaptureRejected

    if sli_root is not None:
        try:
            _record_capture_ingest(ctx, sli_root, str(capture_id), params, "failed")
        except (OSError, ValueError, KeyError) as e:
            log.warning("capture %s: failed-run record not written: %s", capture_id, e)
    raise CaptureRejected(message)


def _undistort_setting(settings: CaptureSettings) -> str:
    return "auto" if settings.undistort == "auto" else ("true" if settings.undistort else "false")


def _capture_lens(
    ctx: StageContext,
    settings: CaptureSettings,
    sm: SparseModel,
    meta: dict[str, Any],
    sli_root: Path | None,
    capture_id: Any,
    record_params: dict[str, Any],
    check_names: bool,
) -> dict[str, Any]:
    """The lens step (S4 §6.3): measure, decide, then undistort, pass through or reject; returns the record.

    The record is in ``ctx.diagnostics["lens"]`` before the decision, so a rejection's failed manifest carries it.
    ``check_names`` (a supplied COLMAP model) requires the model's cameras to be the ingested frames, since the
    undistortion resamples exactly those.
    """
    import cv2

    from world2.capture import lens

    images = ctx.out / "frames" / "images"
    names = list(meta["names"])
    if check_names:
        model_names = sorted({c.name for c in sm.cameras})
        unknown = [n for n in model_names if n not in set(names)]
        if unknown:
            raise ValueError(
                f"the supplied COLMAP model's camera names do not match the ingested frames: the model has "
                f"{unknown[:3]}{' …' if len(unknown) > 3 else ''}, the frames are named {names[:3]}"
                f"{' …' if len(names) > 3 else ''}; the lens step resamples the frames named in the model, so the "
                "model must use the ingested frame names"
            )
    first = cv2.imread(str(images / f"{names[0]}.jpg"), cv2.IMREAD_UNCHANGED) if names else None
    if first is None:
        raise ValueError(f"capture {ctx.scene}: no ingested frame in {images} to measure the lens on")
    height, width = first.shape[:2]
    sizes = {(c.w, c.h) for c in sm.cameras}
    if sizes != {(width, height)}:
        raise ValueError(
            f"the COLMAP camera is {sorted(sizes)} (w, h) but the ingested frames are {width}×{height}; the lens "
            "parameters would not fit the frames"
        )
    record = lens.measure_lens(sm.camera_model, sm.camera_params, width, height, _undistort_setting(settings))
    ctx.diagnostics["lens"] = record
    action = lens.decide(record)
    if action == "reject":
        params = {**record_params, "max_distortion_px": record["max_distortion_px"], "undistorted": False}
        if record["focal_aspect"] is not None:
            params["focal_aspect"] = record["focal_aspect"]
        _reject_capture(ctx, sli_root, capture_id, params, lens.rejection_message(record))
    if action == "undistort":
        plan = lens.undistort_plan(sm.camera_model, sm.camera_params, width, height)
        cameras = [p for p in (ctx.out / "cameras.json", ctx.out / "colmap" / "cameras.json") if p.exists()]
        record = lens.apply_undistortion(ctx.out / "frames", cameras, plan, record)
        ctx.diagnostics["lens"] = record
        if record["crop_unsuitable"]:
            log.warning(
                "capture %s: undistortion keeps %.0f%% of the frame (%d×%d of %d×%d) and samples %.0f%% of the "
                "source frame; the crop loses %.0f%% of the frame and %.0f%% of the source view",
                ctx.scene,
                100 * record["valid_area_frac"],
                *record["size_after"],
                width,
                height,
                100 * record["source_used_frac"],
                100 * (1 - record["valid_area_frac"]),
                100 * (1 - record["source_used_frac"]),
            )
    log.info(
        "capture %s: lens %s, %.2f px distortion, %s",
        ctx.scene,
        sm.camera_model,
        record["max_distortion_px"],
        "undistorted" if record["undistorted"] else "passed through",
    )
    return record


# Registration counts copied into the capture registry record (S4 §6.4).
_REGISTRATION_RECORD_KEYS = ("registered_frac", "n_models", "model_sizes", "unregistered", "mean_reproj_error")


def _record_capture_ingest(
    ctx: StageContext, sli_root: Path, capture_id: str, params: dict[str, Any], status: str
) -> dict[str, Any]:
    """Append this run's record to the shared registry; a re-run into the same output supersedes the earlier one."""
    from world2.capture import sli_sources

    earlier = [
        r["ingest_id"]
        for r in sli_sources.read_ingests(sli_root, "world2", bad=[])
        if r["capture_id"] == capture_id and r.get("outputs") == str(ctx.out)
    ]
    return sli_sources.record(
        sli_root,
        "world2",
        capture_id,
        run=str(ctx.out / "manifest.json"),
        outputs=str(ctx.out),
        params=params,
        status=status,
        supersedes=earlier[-1] if earlier else None,
        check_hash=False,  # hashed before ingest; the size is re-checked here
    )


@stage("recon")
def stage_recon(ctx: StageContext) -> dict[str, Any]:
    from world2.recon.dataset import reconstruction_sets
    from world2.recon.eval import evaluate_nvs
    from world2.recon.gaussians import GaussianSet
    from world2.recon.init import init_from_points, init_random
    from world2.recon.train import ReconConfig, train

    cap = ctx.input("capture")
    assert cap is not None
    cfg = ReconConfig(**{k: v for k, v in ctx.cfg.items() if k in ReconConfig.model_fields})
    ds, ds_val = reconstruction_sets(
        cap,
        downscale=cfg.downscale,
        max_image_side=cfg.max_image_side,
        val_every=ctx.cfg.get("val_every", 8),
        projection=ctx.cfg.get("projection", "auto"),
    )
    if ds.split_record is not None:
        ctx.manifest_extra["view_split"] = ds.split_record
    if ds.cameras:
        log.info(
            "recon: %d train / %d val views at %d × %d (downscale %.3f, max_image_side %s)",
            len(ds),
            len(ds_val),
            ds.cameras[0].w,
            ds.cameras[0].h,
            ds.downscale,
            cfg.max_image_side,
        )
    pts = cap / "points.npz"
    gt_splats = cap / "gt" / "splats.pt"
    if ctx.cfg.get("init", "auto") == "gt" and gt_splats.exists():
        init = GaussianSet.load_pt(gt_splats)
        init.meta["init"] = "gt"
    elif pts.exists() and load_npz(pts)["xyz"].shape[0] > 100:
        d = load_npz(pts)
        init = init_from_points(
            d["xyz"], d["rgb"], cfg.sh_degree, cfg.init_opacity, max_points=int(ctx.cfg.get("max_init_points", 300_000))
        )
    else:
        init = init_random(
            ds.centre(), ds.scene_scale(), n=int(ctx.cfg.get("random_init_points", 5000)), sh_degree=cfg.sh_degree
        )
    gs = train(cfg, ds, init, ctx.out / "run", ctx.budget)
    gs.save_pt(ctx.out / "splats.pt")
    gs.save_ply(ctx.out / "splats.ply")
    metrics = evaluate_nvs(
        gs,
        ds_val,
        ctx.renderer(),
        ctx.out / "val_renders",
        use_lpips=bool(ctx.cfg.get("lpips", False)),
        max_views=int(ctx.cfg.get("max_val_views", 8)),
    )
    if ds.split_record is not None:
        ctx.diagnostics["scored_views"] = metrics["per_view"]
    metrics.update(
        {
            "n_gaussians": len(gs),
            "steps": int(gs.meta.get("steps", 0)),
            "backend": gs.meta.get("backend"),
            "complete": int(gs.meta.get("steps", 0)) >= cfg.max_steps,
        }
    )
    return metrics


@stage("proxy")
def stage_proxy(ctx: StageContext) -> dict[str, Any]:
    import torch

    from world2.proxy.compile_mjcf import compile_mjcf
    from world2.proxy.lift import lift_masks
    from world2.proxy.metric_scale import clip_camera_heights, metric_scale_height
    from world2.proxy.objects import objects_from_lift, prune_objects, settle_mobility
    from world2.proxy.planes import (
        architecture_mask,
        estimate_open_layout,
        estimate_room,
        estimate_room_layout,
        fit_floor,
        floor_alignment,
        floor_fit_diagnostics,
        load_floor_support,
        yaw_matrix,
    )
    from world2.proxy.program import RobotSpec, SceneProgram
    from world2.proxy.refine import GeometricRefiner, proxy_mask_agreement, settle_with_masks
    from world2.proxy.segment import Sam2Segmenter, SyntheticSegmenter, load_masks, save_masks
    from world2.recon.gaussians import GaussianSet
    from world2.render.backend import seg_from_channels
    from world2.sim.occupancy import occupancy_from_program

    cap = ctx.input("capture")
    rec = ctx.input("recon")
    assert cap is not None and rec is not None
    gs = GaussianSet.load_pt(rec / "splats.pt")
    from world2.recon.dataset import fitting_photos

    photos = fitting_photos(cap, read_manifest(rec), gs.meta, projection=ctx.cfg.get("projection", "auto"))
    if photos.split_record is not None:
        ctx.manifest_extra["view_split"] = photos.split_record
    cams = photos.cameras
    n_views_total = len(cams) + (len(photos.view_split.val) if photos.view_split is not None else 0)
    max_views = ctx.cfg.get("max_views")
    if max_views and len(cams) > int(max_views):
        # evenly spaced over the capture order so the subset still covers the whole orbit
        keep = np.unique(np.linspace(0, len(cams) - 1, int(max_views)).round().astype(int))
        cams = [cams[int(i)] for i in keep]
    log.info("proxy: %d Gaussians, %d/%d views", len(gs), len(cams), n_views_total)
    # the same side cap as recon (ColmapDataset), so SAM 2 masks and the lifting cameras match the
    # cameras the splat was trained with (garden: 1297 × 840 → 1024 × 663)
    validity: dict[str, np.ndarray] = {}
    max_side = ctx.cfg.get("max_image_side")
    images: dict[str, np.ndarray] = {}
    capped: list[Any] = []
    for c in cams:
        c2, img, valid = photos.photo(c, max_side)
        if valid is not None:
            validity[c.name] = valid
        images[c.name] = img
        capped.append(c2)
    if capped and capped[0].w != cams[0].w:
        log.info("proxy: images capped to %d × %d (max_image_side %s)", capped[0].w, capped[0].h, max_side)
    cams = capped
    timings: dict[str, float] = {}
    t_phase = time.time()
    # 1. gravity / room alignment -----------------------------------------------------------
    means = gs.means.numpy().astype(np.float64)
    gt_program = (
        SceneProgram.load(cap / "gt" / "scene_program.json") if (cap / "gt" / "scene_program.json").exists() else None
    )
    align_cfg = ctx.cfg.get("align", "auto")
    T = np.eye(4)
    # a capture of several clips lists them in frames/meta.json (S4 §6.1); proxy.camera_height_clip names
    # the clip whose median camera height the metric-scale prior divides (unset: every camera)
    meta_path = cap / "frames" / "meta.json"
    clips = load_json(meta_path).get("clips") if meta_path.exists() else None
    height_clip = ctx.cfg.get("camera_height_clip")
    height_clip_used = False
    if align_cfg == "none" or (align_cfg == "auto" and gt_program is not None):
        room = gt_program.room if gt_program is not None else None
        yaw = 0.0
    else:
        up_hint = np.mean([c.up for c in cams], axis=0)
        cam_pos = np.stack([c.position for c in cams])
        # the thin-floor path is fitted on the capture's sparse points when it has them: floaters of the splat
        # sit below the floor (a RANSAC candidate does not use them)
        support = load_floor_support(cap)
        plane = fit_floor(
            means,
            up_hint,
            above=cam_pos,
            support=support,
            verify_candidate=bool(ctx.cfg.get("verify_floor_candidate", False)),
        )
        if plane.candidate_check is not None:
            check = plane.candidate_check
            log.info(
                "proxy: floor candidate below fraction %.6f, sparse alternative %s, selected %s (%s)",
                check["candidate"]["below_frac"],
                (check["alternative"] or {}).get("below_frac"),
                check["selected"],
                check["reason"],
            )
        check_name = "gaussians" if support is None else "sparse_points"
        floor_fit = floor_fit_diagnostics(plane, up_hint, cam_pos, means if support is None else support, check_name)
        ctx.diagnostics["floor_fit"] = floor_fit
        log.info(
            "proxy: floor fit path %s on %s, checked on %s (%d points), band %s, below_frac %s",
            floor_fit["path"],
            floor_fit["fit_points"],
            floor_fit["check_points"],
            floor_fit["n_check_points"],
            floor_fit["band"],
            floor_fit["below_frac"],
        )
        for warning in floor_fit["warnings"]:
            if warning == "points_below_floor":
                log.warning(
                    "proxy: floor fit: %.1f %% of the %s lie under the floor plane (points_below_floor); "
                    "the floor may be fitted too high or tilted",
                    100 * floor_fit["below_frac"],
                    "Gaussian means" if support is None else "sparse points",
                )
            elif warning == "cameras_below_floor":
                log.warning("proxy: floor fit: the median camera is not above the floor plane (cameras_below_floor)")
            else:
                log.warning(
                    "proxy: floor fit: the thin-floor path ran on the Gaussian means because the capture has no "
                    "usable points.npz (thin_floor_on_gaussians); floaters under the floor can pull it down"
                )
        T = floor_alignment(plane)
        means = means @ T[:3, :3].T + T[:3, 3]
        # COLMAP frames have no metric scale: a hand-held capture's camera height is the prior
        scale = 1.0
        if ctx.cfg.get("metric_scale", "none") == "camera_height":
            cam_z = (cam_pos @ T[:3, :3].T + T[:3, 3])[:, 2]
            cam_h = metric_scale_height(
                {c.name: float(z) for c, z in zip(cams, cam_z, strict=True)},
                clips,
                None if height_clip is None else str(height_clip),
            )
            height_clip_used = True
            if photos.view_split is not None:
                from world2.eval.scale_check import HeightScale

                height = ctx.cfg.get("camera_height_m")
                if height is not None and ctx.cfg.get("camera_height_source") != "default" and cam_h > 1e-3:
                    scale = HeightScale(height, cam_h).metres_per_unit
                    ctx.diagnostics["height_scale"] = {
                        "camera_height_m": height,
                        "reconstruction_height": cam_h,
                        "source": "measured",
                    }
            elif cam_h > 1e-3:
                scale = float(ctx.cfg.get("camera_height_m", 1.5)) / cam_h
            if scale != 1.0:
                T = np.diag([scale, scale, scale, 1.0]) @ T
                means = means * scale
        layout = str(ctx.cfg.get("layout", "room"))
        if layout == "open":  # outdoor ground (ADR-009): floor polygon of the dense floor cells, no walls
            room, yaw = estimate_open_layout(means, outline=str(ctx.cfg.get("floor_outline", "hull")))
        elif layout == "room":
            room, yaw = estimate_room_layout(
                means, height=ctx.cfg.get("room_height"), default_height=float(ctx.cfg.get("default_room_height", 2.6))
            )
        else:
            raise ValueError(f"proxy.layout must be 'room' or 'open', got {layout!r}")
        Ty = yaw_matrix(-yaw)
        T = Ty @ T
        means = means @ Ty[:3, :3].T + Ty[:3, 3]
        log.info(
            "proxy: floor plane %d inliers, tilt %.1f deg, scale %.3f, %s layout yaw %.1f deg, bounds %s, "
            "height %s, %d walls, floor polygon %d vertices",
            plane.inliers,
            float(np.degrees(np.arccos(np.clip(plane.normal @ up_hint / np.linalg.norm(up_hint), -1, 1)))),
            scale,
            room.layout,
            float(np.degrees(yaw)),
            [round(float(v), 2) for v in room.bounds()],
            None if room.ceiling_height is None else round(float(room.ceiling_height), 2),
            len(room.walls),
            len(room.floor_polygon),
        )
    if height_clip is not None and not height_clip_used:
        log.warning(
            "proxy: camera_height_clip %r is unused: no floor alignment with metric_scale camera_height", height_clip
        )
    if clips is not None:  # each clip's camera height above the floor, in the scaled world frame (S4-A7)
        world_z = (np.stack([c.position for c in cams]) @ T[:3, :3].T + T[:3, 3])[:, 2]
        rows = clip_camera_heights({c.name: float(z) for c, z in zip(cams, world_z, strict=True)}, clips)
        for r in rows:
            for k in ("median_height_m", "min_height_m", "max_height_m"):
                r[k] = None if r[k] is None else round(float(r[k]), 4)
            log.info(
                "proxy: clip %s: %d cameras, height median %s m, min %s m, max %s m",
                r["name"],
                r["n_cameras"],
                r["median_height_m"],
                r["min_height_m"],
                r["max_height_m"],
            )
        ctx.diagnostics["clip_heights"] = rows
    timings["align_s"] = round(time.time() - t_phase, 1)
    gs_w = gs.aligned_to_world(T)
    cams_w = [c.transformed(T) for c in cams]
    ctx.diagnostics["sh_frame"] = gs_w.meta["sh_frame"]
    if room is None:
        room, _ = estimate_room(means[means[:, 2] < 2.5])
    spacing = float(gs.meta.get("spacing", ctx.cfg.get("spacing", 0.05)))
    gs_w.meta["spacing"] = spacing
    # 2. 2D masks ---------------------------------------------------------------------------
    seg_kind = ctx.cfg.get("segmenter", "auto")
    gt_masks = cap / "gt" / "masks.npz"
    if seg_kind == "synthetic" or (seg_kind == "auto" and gt_masks.exists()):
        names = {o.id: o.cls for o in gt_program.objects} if gt_program else {}
        native_size = photos.index.layout.size if photos.index is not None else None
        segmenter: Any = SyntheticSegmenter(load_npz(gt_masks), names=names, shuffle=True, native_size=native_size)
    else:
        segmenter = Sam2Segmenter(
            model_id=ctx.cfg.get("sam2_model", "facebook/sam2.1-hiera-small"), device=ctx.device()
        )
    # masks already segmented (a resumed kernel, or an offline re-run of everything after SAM 2)
    stored: dict[str, Any] = {}
    masks_in = Path(str(ctx.cfg["masks"])) if ctx.cfg.get("masks") else ctx.out / "masks.npz"
    # A legacy cache says nothing about the pixels or source groups that reached the segmenter.
    if photos.index is None and ctx.cfg.get("reuse_masks", True) and masks_in.exists():
        stored = {m.name: m for m in load_masks(masks_in)}
        log.info("proxy: reusing %d stored views from %s", len(stored), masks_in)
    t_phase = time.time()
    views = []
    for i, c in enumerate(cams_w):
        if c.name in validity:
            views.append(segmenter.segment(images[c.name], c.name, valid=validity[c.name]))
        else:
            views.append(stored[c.name] if c.name in stored else segmenter.segment(images[c.name], c.name))
        if i % 20 == 0 or i == len(cams_w) - 1:
            log.info(
                "proxy: segmented %d/%d views (%d segments in %s, %.1f s/view)",
                i + 1,
                len(cams_w),
                len(views[-1].segment_ids()),
                c.name,
                (time.time() - t_phase) / (i + 1),
            )
    save_masks(ctx.out / "masks.npz", views)
    timings["segment_s"] = round(time.time() - t_phase, 1)
    # 3. lift + boxes -------------------------------------------------------------------------
    t_phase = time.time()
    excl = architecture_mask(gs_w.means.numpy(), room, spacing)
    res = lift_masks(
        gs_w,
        views,
        cams_w,
        None,
        depth_tol=float(ctx.cfg.get("depth_tol", 0.2)),
        exclude=excl,
        min_views=int(ctx.cfg.get("min_views", 2)),
    )
    objects, remap = objects_from_lift(
        gs_w,
        res.object_ids,
        res.groups,
        room.bounds(),
        room.ceiling_height or 2.8,
        spacing=spacing,
        min_points=int(ctx.cfg.get("min_points", 20)),
    )
    n_raw = len(objects)
    objects, remap, dropped = prune_objects(objects, remap, room)
    robot = (
        RobotSpec(**ctx.cfg["robot"])
        if "robot" in ctx.cfg
        else (gt_program.robots[0] if gt_program and gt_program.robots else RobotSpec())
    )
    program = SceneProgram(
        name=ctx.scene,
        world_T_recon=T.tolist(),
        room=room,
        objects=objects,
        robots=[robot],
        meta={"n_groups": len(res.groups)},
    )
    membership: dict[int, list[tuple[str, int]]] = {}
    for old, group in enumerate(res.groups):
        ids = remap[res.object_ids == old]
        ids = ids[ids >= 0]
        if ids.size:  # absorbed groups contribute their masks to the absorbing object
            membership.setdefault(int(np.argmax(np.bincount(ids))), []).extend(group.members)
    timings["lift_s"] = round(time.time() - t_phase, 1)
    log.info(
        "proxy: %d groups → %d boxes → %d objects after pruning %s (%d Gaussians are architecture, %d assigned)",
        len(res.groups),
        n_raw,
        len(objects),
        dropped,
        int(excl.sum()),
        int((remap >= 0).sum()),
    )
    t_phase = time.time()
    agreement_before = proxy_mask_agreement(program, views, cams_w, membership)
    reports: list[Any] = []
    mask_guided_support = bool(ctx.cfg.get("mask_guided_support", False))
    surface_metrics: dict[str, Any] | None = None
    if ctx.cfg.get("refine", True):
        refine_membership = membership
        if ctx.cfg.get("fit_surface_boxes", False):
            from world2.proxy.surfaces import fit_surface_boxes, surface_fragments, surface_ownership

            if not isinstance(segmenter, SyntheticSegmenter) or gs_w.meta.get("mode") != "object":
                raise ValueError("fit_surface_boxes requires the synthetic sampler's outward-oriented splats")
            fits = fit_surface_boxes(gs_w, objects, remap, membership, spacing)
            fragments = surface_fragments(remap, fits, membership)
            if fragments:
                # Retain the surviving IDs, including those after the absorbed fragment.
                for fragment, owner in fragments.items():
                    membership[owner].extend(membership.pop(fragment))
                    remap[remap == fragment] = owner
                objects = [o for o in objects if o.id not in fragments]
                agreement_before = proxy_mask_agreement(program.copy_with(objects=objects), views, cams_w, membership)
            program = program.copy_with(objects=[fits[o.id].obj if o.id in fits else o for o in objects])
            # Only new primitives in this synthetic profile use their actual cell pitch.
            program.meta["cell_pitch_ids"] = []
            # Retain the full membership for measurement. The projected hull follows wide
            # splat fringes, so only optimise it on objects lacking a complete surface fit.
            refine_membership = {oid: views_ for oid, views_ in membership.items() if oid not in fits}
            owned = surface_ownership(remap, fits)
            surface_metrics = {
                "fitted_ids": sorted(fits),
                "merged_fragments": fragments,
                "fallback_ids": sorted(o.id for o in objects if o.id not in fits),
                "assigned_before": int((remap >= 0).sum()),
                "assigned_after": int((owned >= 0).sum()),
                "restored_from_architecture": int((excl & (owned >= 0)).sum()),
                "changed_owner": int(((remap >= 0) & (owned >= 0) & (owned != remap)).sum()),
                "released": int(((remap >= 0) & (owned < 0)).sum()),
            }
            remap = owned
            log.info("proxy: surface boxes %s", surface_metrics)
        refiner = GeometricRefiner(
            max_iter=int(ctx.cfg.get("refine_iters", 40)),
            max_shift=float(ctx.cfg.get("refine_max_shift", 0.5)),
            max_scale=float(ctx.cfg.get("refine_max_scale", 0.5)),
            max_yaw=float(ctx.cfg.get("refine_max_yaw", np.pi / 4)),
            max_views=ctx.cfg.get("refine_max_views", 16),
            max_fev=ctx.cfg.get("refine_max_fev", 400),
            fit_bottom=mask_guided_support,
        )
        program, reports = refiner.refine(program, views, cams_w, refine_membership)
    agreement = proxy_mask_agreement(program, views, cams_w, membership)
    support_checks: list[dict[str, float | bool]] = []
    if mask_guided_support:
        settled_objects, mobility_counts, support_checks = settle_with_masks(program, views, cams_w, membership)
    else:
        settled_objects, mobility_counts = settle_mobility(program.objects)
    program = program.copy_with(objects=settled_objects)
    exported = proxy_mask_agreement(program, views, cams_w, membership)
    log.info("proxy: mobility %s", mobility_counts)
    timings["refine_s"] = round(time.time() - t_phase, 1)
    naming_summary: dict[str, Any] | None = None
    naming_cfg = dict(ctx.cfg.get("naming") or {})
    if naming_cfg.get("enabled", False):  # ADR-015: CLIP names in place (the name_objects stage does it after the fact)
        from world2.proxy.naming import run_naming

        t_phase = time.time()
        program, naming_summary = run_naming(
            program, gs_w.means.numpy(), remap, views, cams_w, images, naming_cfg, ctx.out, device=ctx.device()
        )
        timings["naming_s"] = round(time.time() - t_phase, 1)
    for o in program.objects:
        log.info(
            "proxy: object %d %s size %s pos %s views %d iou (initial, fitted, exported) %.2f → %.2f → %.2f",
            o.id,
            o.cls,
            [round(float(v), 2) for v in o.bbox_size()],
            [round(float(v), 2) for v in o.pose.pos],
            len({v for v, _ in membership.get(o.id, [])}),
            agreement_before.get(o.id, float("nan")),
            agreement.get(o.id, float("nan")),
            exported.get(o.id, float("nan")),
        )
    # place the robot on free floor if its configured pose collides
    grid = occupancy_from_program(program, 0.1, inflate=robot.radius + 0.05)
    if not grid.is_free(np.asarray(robot.pose.pos[:2])):
        free = grid.free_cells()
        if len(free):
            rc = free[len(free) // 2]
            xy = grid.cell_to_world((int(rc[0]), int(rc[1])))
            robot = robot.model_copy(
                update={"pose": robot.pose.model_copy(update={"pos": [float(xy[0]), float(xy[1]), 0.0]})}
            )
            program = program.copy_with(robots=[robot])
    # 4. outputs ------------------------------------------------------------------------------
    program.save(ctx.out / "scene_program.json")
    if "height_scale" in ctx.diagnostics:
        from world2.common.io import sha256_file

        ctx.diagnostics["height_scale"].update(
            {
                "program_sha256": sha256_file(ctx.out / "scene_program.json"),
                "capture_sha256": sha256_file(cap / "manifest.json"),
            }
        )
    save_json(ctx.out / "geometry.json", program.to_mundo_geometry())
    gs_w.object_ids = torch.as_tensor(remap, dtype=torch.int64)
    gs_w.save_pt(ctx.out / "splats.pt")
    if photos.split_record is not None:
        from world2.common.io import sha256_file

        ctx.diagnostics["splats_sha256"] = sha256_file(ctx.out / "splats.pt")
    np.save(ctx.out / "object_ids.npy", remap)
    (ctx.out / "scene.xml").write_text(compile_mjcf(program, robot), encoding="utf-8")
    occupancy_from_program(program, 0.1).save(str(ctx.out / "occupancy.npz"))
    # proxy renders for inspection
    from world2.render.mesh2splat import program_to_gaussians

    renderer = ctx.renderer()
    proxy_gs = program_to_gaussians(program, spacing=max(spacing, 0.05), mode="proxy")
    rdir = ctx.out / "renders"
    for c in cams_w[: int(ctx.cfg.get("n_render_views", 4))]:
        write_image(
            rdir / f"{c.name}_proxy.png", renderer.render(proxy_gs, c, background=np.array([0.19, 0.2, 0.23])).rgb
        )
        write_image(rdir / f"{c.name}_photo.png", images[c.name])
    metrics: dict[str, Any] = {
        "n_objects": len(program.objects),
        "n_groups": len(res.groups),
        "n_views_used": len(cams_w),
        "n_views_total": n_views_total,
        "classes": [o.cls for o in program.objects],
        "mask_agreement_before": float(np.mean(list(agreement_before.values()))) if agreement_before else None,
        "mask_agreement_median_before": float(np.median(list(agreement_before.values()))) if agreement_before else None,
        "per_object_iou_before": {int(k): round(float(v), 3) for k, v in agreement_before.items()},
        # Preserve the registered M2 score and show the actual exported geometry beside it.
        "mask_agreement_geometry": "fitted",
        "mask_agreement": float(np.mean(list(agreement.values()))) if agreement else None,
        "mask_agreement_median": float(np.median(list(agreement.values()))) if agreement else None,
        "per_object_iou": {int(k): round(float(v), 3) for k, v in agreement.items()},
        "mask_agreement_exported": float(np.mean(list(exported.values()))) if exported else None,
        "mask_agreement_median_exported": float(np.median(list(exported.values()))) if exported else None,
        "per_object_iou_exported": {int(k): round(float(v), 3) for k, v in exported.items()},
        "support_checks": support_checks,
        "refined": len(reports),
        "aligned": not np.allclose(T, np.eye(4)),
        "n_boxes_raw": n_raw,
        "pruned": dropped,
        "mobility": mobility_counts,
        "n_dynamic": sum(o.mobility == "dynamic" for o in program.objects),
        "room_bounds": [round(float(v), 2) for v in room.bounds()],
        "room_height": room.ceiling_height,
        "layout": room.layout,
        "n_walls": len(room.walls),
        "floor_area_m2": round(float(_polygon_area(room.floor_polygon)), 2),
        "metric_scale": float(abs(np.linalg.det(T[:3, :3])) ** (1.0 / 3.0)),
        "timings": timings,
    }
    if surface_metrics is not None:
        metrics["surface_boxes"] = surface_metrics
        metrics["refined"] += len(surface_metrics["fitted_ids"])
    if naming_summary is not None:
        metrics["naming"] = naming_summary
        metrics["n_named"] = naming_summary.get("n_named", 0)
    if gt_program is not None:
        from world2.eval.proxy_metrics import match_objects

        metrics["gt_match"] = match_objects(program, gt_program)
        metrics["recovered_frac"] = metrics["gt_match"]["recovered_frac"]
    from world2.eval.sim_sanity import sim_sanity

    metrics["sim_sanity"] = sim_sanity(program, settle_s=2.0)
    _ = seg_from_channels  # (kept for symmetry with synthetic masks)
    return metrics


def _polygon_area(poly: list[list[float]]) -> float:
    """Shoelace area of a simple polygon (0 for fewer than 3 vertices)."""
    if len(poly) < 3:
        return 0.0
    p = np.asarray(poly, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _bind_render_cache(ctx: StageContext, inputs: dict[str, str], *entries: str) -> None:
    """Keep incompatible generated data under cache/ when the SimRoom inputs change."""
    import tempfile

    stamp = ctx.out / "render_inputs.json"
    if stamp.is_file() and load_json(stamp) == inputs:
        return
    stale = [ctx.out / name for name in entries if (ctx.out / name).exists()]
    if stale:
        archive = Path(tempfile.mkdtemp(prefix=f"{ctx.stage}-", dir=ctx.ws.cache_dir()))
        for path in [*stale, stamp]:
            if path.exists():
                path.rename(archive / path.name)
        log.info("%s: saved previous render cache in %s", ctx.stage, archive)
    save_json(stamp, inputs)


def _seed_rollouts(
    ctx: StageContext, done_dir: Path, key: dict[str, Any], states: dict[str, bool], wanted: list[str]
) -> int:
    """Resume: copy finished rollouts of an earlier (partial) run of this stage found under an input root (a
    promoted ``world2-artifacts-rollouts`` dataset, a mounted kernel output or ``WORLD2_INPUT_ROOTS``) into this
    run, so only the missing ones are simulated and rendered. ``states`` is this run's folder as
    ``rollout_states`` read it; ``wanted`` names the rollouts this run makes (``r00000`` to ``r{n-1}``, or the
    share of a run given a shard by hand). A run that has every one of them finished needs no seed: no root is
    consulted, so a mounted root of another generation does not stop a run with nothing left to make.
    Otherwise the source is the first root (other than this run's folder) that holds any non-blank wanted rollout,
    whether or not this run has it already, and it is the only one: no later root is consulted, so a run that
    has used its source up does not take another. Its folder must record this run's generation ``key`` and hold
    no rollout of another generation, without state, or whose files differ from its state
    (``world2.sim.generation``), else nothing is copied and the run stops. Only its finished rollouts in the
    range that this run lacks are copied, each into a private build that gets its name only when it equals its
    source's file list (``copy_rollout``); the count is of the copies installed."""
    from world2.kaggle.artifacts import input_roots
    from world2.sim.generation import blank, check_source, copy_rollout, generation_digest, rollout_states

    digest = generation_digest(key)
    if all(states.get(name) for name in wanted):
        return 0
    for root in input_roots(ctx.ws):
        prev = root / ctx.stage / ctx.scene / "rollouts"
        if not prev.is_dir() or prev.resolve() == done_dir.resolve():
            continue
        if ctx.cfg.get("cache_by_proxy", False):
            stamp = prev.parent / "render_inputs.json"
            if not stamp.is_file() or load_json(stamp) != load_json(ctx.out / "render_inputs.json"):
                continue
        if not any((prev / name).is_dir() and not blank(prev / name) for name in wanted):
            continue
        check_source(prev, key)
        finished = rollout_states(prev, digest, source=True)
        todo = [name for name in wanted if finished.get(name) and not states.get(name)]
        n_copied = sum(copy_rollout(prev / name, done_dir / name, digest) for name in todo)
        log.info("seeded %d finished rollouts from %s (the run's only seed source)", n_copied, prev)
        return n_copied
    return 0


def _leftover_builds(done_dir: Path) -> int:
    """How many private builds no writer finished are in the rollouts folder (a writer was killed before it could
    remove its own). They are not rollouts and nothing reads them; no code deletes them, so the count goes into
    the stage's metrics and the log names them for the operator."""
    from world2.sim.generation import leftovers

    left = leftovers(done_dir)
    if left:
        log.warning(
            "%d unfinished build folder(s) in %s: %s. A writer was killed before it finished them; they are not "
            "rollouts, nothing reads them and nothing deletes them. Remove them by hand when no run is at work "
            "in that folder.",
            len(left),
            done_dir,
            ", ".join(p.name for p in left[:8]) + (", ..." if len(left) > 8 else ""),
        )
    return len(left)


def _generation(ctx: StageContext, program: Any, splats: Any, renderer: Any) -> dict[str, Any]:
    from world2.sim.generation import RolloutSettings, generation_key

    return generation_key(program, splats, renderer, RolloutSettings.from_cfg(ctx.cfg))


def _n_gpus(cfg: dict[str, Any]) -> int:
    import torch

    v = cfg.get("n_gpus", "auto")
    if v in (None, "auto"):
        return max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    return max(1, int(v))


def _rollouts_sharded(ctx: StageContext, n_gpus: int) -> dict[str, Any]:
    """One child process per GPU (``CUDA_VISIBLE_DEVICES=i``), each taking every ``n_gpus``-th
    rollout (``shard`` / ``n_shards``) into the same output folder; the parent only waits and
    collects. The children share this run's deadline. The generation record is checked (or written)
    and the seeding done here, before any child starts."""
    import torch

    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.sim.generation import claim, generation_digest, rollout_states

    prox = ctx.input("proxy")
    assert prox is not None
    n = int(ctx.cfg.get("n_rollouts", 8))
    program = SceneProgram.load(prox / "scene_program.json")
    key = _generation(ctx, program, GaussianSet.load_pt(prox / "splats.pt"), ctx.renderer())
    digest = generation_digest(key)
    done_dir = ctx.out / "rollouts"
    done_dir.mkdir(exist_ok=True)
    claim(done_dir, key)
    # every rollout here is read before anything is copied or launched, so a refusal leaves the folder as it was
    wanted = [f"r{i:05d}" for i in range(n)]
    n_seeded = _seed_rollouts(ctx, done_dir, key, rollout_states(done_dir, digest), wanted)
    t0 = time.time()
    if torch.cuda.is_available():
        # gsplat without a compiled wheel JIT-builds its extension on first import and wipes the
        # build directory first: two shards doing that at once crashed one of them (rollouts v3,
        # FileNotFoundError on torch_extensions/py313_cu130/gsplat_cuda). Build once, here.
        try:
            import importlib

            importlib.import_module("gsplat.cuda._backend")
            log.info("gsplat backend ready in %.0fs", time.time() - t0)
        except Exception as e:  # pragma: no cover - no gsplat in CPU tests
            log.warning("gsplat backend import failed (%r); shards will try on their own", e)
    codes = _launch_shards(ctx, n_gpus)
    states = rollout_states(done_dir, digest)
    n_done = sum(bool(states.get(f"r{i:05d}")) for i in range(n))
    if n_done < n and not ctx.budget.should_stop():
        # a shard died (or stopped early): the parent renders what is missing, single-process, from the
        # sources chosen above (no second seeding)
        log.warning("%d/%d rollouts after the shards; the parent finishes the rest", n_done, n)
        rest = _rollouts_single(ctx, seed=False)
        return {
            **rest,
            "n_seeded": n_seeded,
            "n_gpus": n_gpus,
            "shard_exit_codes": codes,
            "seconds": time.time() - t0,
        }
    from world2.eval.sim_sanity import sim_sanity
    from world2.sim.rollout import action_stats_for

    # the rollouts counted above, finished ones only: an unfinished folder's files are not a rollout of this run
    actions = action_stats_for([done_dir / f"r{i:05d}" for i in range(n) if states.get(f"r{i:05d}")])
    log.info(
        "actions over %d rollouts: %s", actions["n_rollouts"], {k: v for k, v in actions.items() if k != "speed_bins"}
    )
    return {
        "n_rollouts": n_done,
        "requested": n,
        "seconds": time.time() - t0,
        "n_gpus": n_gpus,
        "shard_exit_codes": codes,
        "n_seeded": n_seeded,
        "generation_sha256": digest,
        "sim_sanity": sim_sanity(program, 2.0),  # docs/03 M3 gate: 2 s settle
        "actions": actions,
        "leftover_builds": _leftover_builds(done_dir),
        "complete": n_done >= n,
    }


@stage("rollouts")
def stage_rollouts(ctx: StageContext) -> dict[str, Any]:
    if ctx.cfg.get("cache_by_proxy", False) and int(ctx.cfg.get("n_shards", 1)) == 1:
        from world2.common.io import sha256_bytes, sha256_file, sha256_json
        from world2.recon.gaussians import GaussianSet
        from world2.sim.generation import GENERATION_SCHEMA

        prox = find_input("proxy", ctx.scene, ctx.ws)
        if prox is None:
            raise FileNotFoundError(f"missing proxy/{ctx.scene}")
        gs = GaussianSet.load_pt(prox / "splats.pt")
        # Torch archive names may change on every write. Hash the actual rows, including ownership.
        inputs = {name: sha256_bytes(tensor.numpy().tobytes()) for name, tensor in gs.tensors().items()}
        inputs.update(
            program=sha256_file(prox / "scene_program.json"), meta=sha256_json(gs.meta), config=sha256_json(ctx.cfg)
        )
        # A folder made before generation records, or by another version of the generator, is set aside like any
        # other outdated one. Without this the stamp would match and `claim` would refuse the folder.
        inputs["generation"] = GENERATION_SCHEMA
        _bind_render_cache(ctx, inputs, "rollouts")
    n_gpus = _n_gpus(ctx.cfg)
    if n_gpus > 1 and int(ctx.cfg.get("n_shards", 1)) == 1:
        return _rollouts_sharded(ctx, n_gpus)
    return _rollouts_single(ctx)


def _rollouts_single(ctx: StageContext, *, seed: bool = True) -> dict[str, Any]:
    """This process simulates and renders every rollout of its shard that is not finished yet. The
    rollouts folder must record this run's generation key (a shard child) or take it (``claim``), and every
    rollout this process would count as finished must carry this generation's state; that is read before
    anything is written. A shard child is a process the sharded parent launched (``shard_child``); a run given
    ``shard`` and ``n_shards`` by hand is a run like any other that makes only its share: it takes the folder,
    seeds its share and counts leftover builds, and ``complete`` is read against that share (``requested`` stays
    the whole count). ``seed=False``: the sharded parent finishing after its shards, which seeded already."""
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.render.compositor import SceneAssets, render_rollout
    from world2.sim.generation import (
        RolloutSettings,
        build,
        check_build,
        check_shard,
        claim,
        drop,
        generation_digest,
        install,
        mark,
        rollout_states,
    )
    from world2.sim.rollout import (
        action_stats_for,
        camera_fn_for,
        robot_grid,
        run_rollout,
        sample_timeline,
    )
    from world2.sim.world import World

    prox = ctx.input("proxy")
    assert prox is not None
    program = SceneProgram.load(prox / "scene_program.json")
    splats = GaussianSet.load_pt(prox / "splats.pt")
    n = int(ctx.cfg.get("n_rollouts", 8))
    settings = RolloutSettings.from_cfg(ctx.cfg)
    renderer = ctx.renderer()
    key = _generation(ctx, program, splats, renderer)
    digest = generation_digest(key)
    assets = SceneAssets.from_program(program, splats, spacing=float(splats.meta.get("spacing", 0.1)))
    assets = assets.to(getattr(renderer, "device", "cpu"))  # per-frame assembly stays on the GPU
    log.info(
        "assets: background %d, dynamic %s, proxy %d, robot %s",
        len(assets.background),
        {k: len(v) for k, v in assets.dynamic.items()},
        len(assets.proxy_background),
        None if assets.robot is None else len(assets.robot),
    )
    done_dir = ctx.out / "rollouts"
    done_dir.mkdir(exist_ok=True)
    shard, n_shards = int(ctx.cfg.get("shard", 0)), int(ctx.cfg.get("n_shards", 1))
    share = [f"r{i:05d}" for i in range(shard, n, n_shards)]
    child = ctx.cfg.get(SHARD_CHILD) is True  # launched by the sharded parent, not a shard given by hand
    n_seeded = 0
    if child:
        check_shard(done_dir, key)  # the parent wrote the record before it launched this child
        # this shard's rollouts only: the other shards write theirs meanwhile
        rollout_states(done_dir, digest, names=share)
    else:
        claim(done_dir, key)
        states = rollout_states(done_dir, digest)  # the whole folder, before anything is copied or rendered
        if seed:
            n_seeded = _seed_rollouts(ctx, done_dir, key, states, share)

    def finished(name: str) -> bool:
        # read again at each rollout: a refusal here names a rollout written after this run started
        return bool(rollout_states(done_dir, digest, names=[name]).get(name))

    blocked = None
    if settings.coverage_mask:
        from world2.sim.occupancy import coverage_grid

        blocked = coverage_grid(program, splats.means.cpu().numpy(), min_frac=settings.coverage_min_frac)
        log.info("coverage mask: %.0f%% of the floor grid blocked (low splat density)", 100 * blocked.occupied.mean())
    grid = robot_grid(program, blocked)
    done: list[Path] = []  # this process's finished rollouts: the count and the action statistics read these
    stopped = False
    t0 = time.time()
    for i in range(n):
        if i % n_shards != shard:
            continue
        rdir = done_dir / f"r{i:05d}"
        if finished(rdir.name):
            done.append(rdir)
            continue
        if stopped or ctx.budget.should_stop():
            # out of time: make nothing more, but go on counting the finished rollouts after this one
            if not stopped:
                log.warning("budget exhausted after %d rollouts", len(done))
            stopped = True
            continue
        rng = np.random.default_rng(settings.seed + i)
        cfg = settings.config(i)
        world = World.from_program(program)
        world.settle(cfg.settle_s)
        tl, info = sample_timeline(program, world, cfg, rng, blocked=blocked, grid=grid)
        ro = run_rollout(
            world, tl, cfg, camera_fn_for(cfg, program, rng, blocked), meta={"index": i, **info}, grid=grid
        )
        if finished(rdir.name):  # made by another writer of this generation meanwhile
            done.append(rdir)
            continue
        # made in a private build, checked, given its finished state, then named by one rename: nothing
        # unfinished is ever under a rollout's name, and nothing under one is deleted or overwritten
        bdir = build(done_dir, rdir.name)
        try:
            ro.save(bdir)
            render_rollout(ro, assets, renderer, bdir, modes=settings.modes)
            check_build(bdir, settings.modes, rdir.name)
            mark(bdir, digest, name=rdir.name)
            install(bdir, rdir, digest)
        finally:
            drop(bdir)
        done.append(rdir)
        n_done = len(done)
        if n_done == 1 or n_done % 10 == 0:
            log.info(
                "rollouts %d/%d (%.1fs, %.2f s/frame)",
                n_done,
                n,
                time.time() - t0,
                (time.time() - t0) / max(1, n_done * cfg.n_frames),
            )
    from world2.eval.sim_sanity import sim_sanity

    n_done = len(done)
    actions = action_stats_for(done)
    log.info(
        "actions over %d rollouts: turning %.0f%%, stopped %.0f%%, reverse %.0f%%, full speed %.0f%%, "
        "blocked %.1f%% of frames (%d rollouts with blocked steps), policies %s",
        actions["n_rollouts"],
        100 * actions.get("turning_frac", 0.0),
        100 * actions.get("stopped_frac", 0.0),
        100 * actions.get("reverse_frac", 0.0),
        100 * actions.get("full_speed_frac", 0.0),
        100 * actions.get("blocked_frac", 0.0),
        actions.get("n_blocked_rollouts", 0),
        actions["policies"],
    )
    return {
        "n_rollouts": n_done,
        "requested": n,
        "seconds": time.time() - t0,
        "n_seeded": n_seeded,
        "generation_sha256": digest,
        "sim_sanity": sim_sanity(program, 2.0),  # docs/03 M3 gate: 2 s settle
        "actions": actions,
        # a shard child does not count them: the other shards' builds are at work beside it
        **({} if child else {"leftover_builds": _leftover_builds(done_dir)}),
        "complete": n_done >= len(share),
    }


def _encoding(ctx: StageContext) -> dict[str, Any]:
    """The encoder a stage asks for: ``encoder`` (kind) and ``encoder_kwargs``."""
    return {"kind": str(ctx.cfg.get("encoder", "auto")), "kwargs": dict(ctx.cfg.get("encoder_kwargs", {}))}


def _encoder(ctx: StageContext) -> Any:
    from world2.jepa.encoder import get_encoder

    e = _encoding(ctx)
    return get_encoder(e["kind"], **e["kwargs"])


def _encoder_device(ctx: StageContext, enc: Any) -> str:
    """Where an encoder runs: ``cpu`` for a plain ``nn.Module`` stand-in (TinyEncoder), else the stage device."""
    import torch

    return "cpu" if isinstance(enc, torch.nn.Module) else ctx.device()


def _launch_shards(ctx: StageContext, n_gpus: int) -> list[int]:
    """One child process per GPU (``CUDA_VISIBLE_DEVICES=i``) running this stage with
    ``shard=i, n_shards=n_gpus`` into the same output folder under this run's deadline; returns the
    exit codes once every child is done. Each child's config reads ``shard_child`` true, so it records nothing and
    takes no lock, and it inherits the run's locked descriptor (``ctx.lock_fd``), so the folder stays held while
    any child runs, even past its parent. Without a lock (the warning of ``_sole_run``) children launch as before.

    A child stops when its parent does: its whole budget is the time left before the parent's stop, with no margin
    of its own (a margin is capped against the timeout it comes with, which let a child work past that stop). A
    parent whose budget already says stop launches no child and returns no exit code."""
    import subprocess
    import sys

    if ctx.budget.should_stop():
        log.warning("%s: this run's budget says stop; no shard is launched", ctx.stage)
        return []
    keep = () if ctx.lock_fd is None else (ctx.lock_fd,)
    procs: list[subprocess.Popen[bytes]] = []
    for i in range(n_gpus):
        cfg_i = {**ctx.cfg, "shard": i, "n_shards": n_gpus, "n_gpus": 1, SHARD_CHILD: True}
        cfg_path = ctx.out / f"shard{i}_config.json"
        save_json(cfg_path, cfg_i)
        cmd = [sys.executable, "-m", "world2.kaggle.stage", "--stage", ctx.stage, "--scene", ctx.scene]
        cmd += ["--workspace", str(ctx.ws.root), "--config-file", str(cfg_path), "--margin-s", "0"]
        if ctx.budget.deadline is not None:
            cmd += ["--timeout-s", str(max(0.0, ctx.budget.remaining()))]  # never a negative number on a command line
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}
        roots = [str(ctx.ws.artifacts), *filter(None, os.environ.get("WORLD2_INPUT_ROOTS", "").split(os.pathsep))]
        env["WORLD2_INPUT_ROOTS"] = os.pathsep.join(roots)
        log.info("shard %d/%d: %s", i, n_gpus, " ".join(cmd))
        procs.append(subprocess.Popen(cmd, env=env, pass_fds=keep))
    codes = [p.wait() for p in procs]
    for i, c in enumerate(codes):
        if c != 0:
            log.error("shard %d exited with code %d", i, c)
    return codes


def _rollouts_listing(ro: Path) -> Listing:
    """The finished rollouts of the rollouts input ``ro`` with what the listing saw, taken once per stage: the
    stage reads only these, and what it makes from a rollout's files is held to this listing."""
    from world2.sim.generation import listed_rollouts

    return listed_rollouts(ro / "rollouts")


def _rollouts_proxy(ro: Path | None, program: Any, splats: Any, stage: str) -> tuple[bool, str]:
    """``rollouts_proxy_verified`` and ``rollouts_proxy_reason`` of a stage that evaluates in its own proxy beside
    rollouts (and the latents and checkpoint made from them): the rollouts input ``ro`` must have been made from
    this proxy, else the stage stops; with no rollouts input, or one with no generation record, nothing can be
    compared and the reason says so."""
    from world2.sim.generation import made_from_proxy

    if ro is None:
        return False, "no rollouts input"
    verified, reason = made_from_proxy(ro / "rollouts", program, splats, stage)
    if not verified:
        log.warning("%s: %s", stage, reason)
    return verified, reason


def _latents_read_with(
    ctx: StageContext, enc: Any, latent_dir: Path, verified: bool, reason: str, stage: str
) -> tuple[bool, str]:
    """``latents_verified`` and ``latents_reason`` of a stage that encodes its own clips beside the latents it
    reads: a ``clip_len`` or encoder other than the latents' records is recorded (the latents do not read
    verified), and the stage goes on."""
    from world2.jepa.features import encoding_differences

    own = {**_encoding(ctx), "class": type(enc).__name__}
    diffs = encoding_differences(latent_dir, int(ctx.cfg.get("clip_len", 16)), own, stage)
    if not diffs:
        return verified, reason
    note = "; ".join(diffs)
    log.warning("%s: the latents were made with another encoding than this stage's (%s)", stage, note)
    return False, note if verified else f"{reason}; {note}"


@stage("jepa_features")
def stage_jepa_features(ctx: StageContext) -> dict[str, Any]:
    """Encode every rendered rollout with the frozen video encoder. On a multi-GPU kernel one child
    per GPU encodes every ``n_shards``-th rollout into the shared ``latents/`` folder (`shard` /
    `n_shards`), then the parent writes ``norm.json`` over all of them and finishes any leftovers.
    A latent already in ``latents/`` is reused only when its source record matches this run (the
    rollout's files, ``clip_len``, the encoder; ``check_latents``), checked before any encoding and,
    on a multi-GPU kernel, before the children start; anything else stops the run."""
    from world2.jepa.features import check_latents, encode_rollouts, write_norm

    ro = ctx.input("rollouts")
    assert ro is not None
    listing = _rollouts_listing(ro)
    dirs = listing.dirs
    if not dirs:
        raise RuntimeError(
            "jepa_features: the rollouts input holds no finished rollout, so there is nothing to encode. Nothing was "
            "written. Let the rollouts run finish (run it again in its workspace), then encode."
        )
    stamp = ro / "render_inputs.json"
    if stamp.is_file() and int(ctx.cfg.get("n_shards", 1)) == 1:
        from world2.common.io import sha256_file, sha256_json

        _bind_render_cache(ctx, {"renders": sha256_file(stamp), "config": sha256_json(ctx.cfg)}, "latents")
    out = ctx.out / "latents"
    clip_len = int(ctx.cfg.get("clip_len", 16))
    shard, n_shards = int(ctx.cfg.get("shard", 0)), int(ctx.cfg.get("n_shards", 1))
    n_gpus = _n_gpus(ctx.cfg)
    encoding = _encoding(ctx)
    t0 = time.time()
    if n_shards == 1:
        check_latents(out, dirs, clip_len, encoding)  # the whole folder: sources and orphans
    if n_gpus > 1 and n_shards == 1:
        codes = _launch_shards(ctx, n_gpus)
        check_latents(out, dirs, clip_len, encoding)  # what the children wrote: one encoder class
        info: dict[str, Any] = {"n_gpus": n_gpus, "shard_exit_codes": codes}
        missing = [d for d in dirs if not (out / f"{d.name}.npz").exists()]
        if not codes or any(codes) or (missing and not ctx.budget.should_stop()):
            # no child ran (the budget was spent before any launch), a child failed (perhaps refusing a latent of
            # another encoder class, which this parent cannot see without its encoder) or rollouts are left: the
            # single-process path, whose check includes the class. With a spent budget it encodes nothing, as on
            # one device, so a run never reads complete over latents no process compared with this encoder.
            log.warning("%d rollouts left after the shards (exit codes %s); the parent goes on", len(missing), codes)
            enc = _encoder(ctx)
            rest = encode_rollouts(
                enc,
                dirs,
                out,
                clip_len=clip_len,
                device=_encoder_device(ctx, enc),
                budget=ctx.budget,
                encoding=encoding,
                listing=listing,
            )
            info.update({k: v for k, v in rest.items() if k not in ("latent_dim", "finite")})
            info["encoder"] = type(enc).__name__
            # read again: the normalization below is over what exists now, the parent's latents included
            missing = [d for d in dirs if not (out / f"{d.name}.npz").exists()]
        else:
            n_present = len(dirs) - len(missing)
            info.update({"n_rollouts": n_present, "requested": len(dirs), "complete": not missing})
            for i in range(n_gpus):
                m = ctx.out / f"shard{i}_metrics.json"
                if m.exists():
                    info[f"shard{i}"] = load_json(m)
        if len(dirs) > len(missing):
            norm = write_norm(out, [d.name for d in dirs])
            info["latent_dim"], info["finite"] = norm["latent_dim"], norm["finite"]
        info["seconds"] = time.time() - t0
        return info
    mine = [d for i, d in enumerate(dirs) if i % n_shards == shard]
    enc = _encoder(ctx)
    if n_shards > 1:  # a child: every latent of the folder, with this encoder's class, before encoding any
        check_latents(out, dirs, clip_len, {**encoding, "class": type(enc).__name__})
    info = encode_rollouts(
        enc,
        mine,
        out,
        clip_len=clip_len,
        device=_encoder_device(ctx, enc),
        budget=ctx.budget,
        write_norm_json=n_shards == 1,
        encoding=encoding,
        listing=listing,
    )
    info["encoder"] = type(enc).__name__
    if n_shards > 1:
        # a shard child: leave norm.json to the parent and keep the stage's own metrics.json out of
        # the way (the parent writes the final one)
        save_json(ctx.out / f"shard{shard}_metrics.json", {**info, "shard": shard, "n_shards": n_shards})
    return info


@stage("jepa_train")
def stage_jepa_train(ctx: StageContext) -> dict[str, Any]:
    from world2.jepa.features import verify_latents
    from world2.jepa.predictor import PredictorConfig
    from world2.jepa.train import TrainConfig, train_predictor

    feats = ctx.input("jepa_features")
    assert feats is not None
    stamp = feats / "render_inputs.json"
    if stamp.is_file():
        from world2.common.io import sha256_file

        _bind_render_cache(ctx, {"features": sha256_file(stamp)}, "predictor.pt", "state.json")
    # pose-head labels: the latents' `pose` arrays, or the rollouts' rollout.npz when the features
    # artifact predates them (features v5 on mipnerf360_room is reused that way)
    ro = ctx.input("rollouts", required=False)
    verified, latents_reason = verify_latents(feats / "latents", _rollouts_listing(ro) if ro else None, "jepa_train")
    tcfg = TrainConfig(
        **{k: v for k, v in ctx.cfg.get("train", {}).items() if k in TrainConfig.model_fields}, device=ctx.device()
    )
    pcfg = PredictorConfig(
        **{k: v for k, v in ctx.cfg.get("predictor", {}).items() if k in PredictorConfig.model_fields}
    )
    metrics = train_predictor(
        tcfg, pcfg, feats / "latents", ctx.out, ctx.budget, rollout_dir=(ro / "rollouts") if ro else None
    )
    curve = metrics["horizon"]
    h = min(4, len(curve["improvement_at_h"]))
    metrics["improvement_at_h4"] = curve["improvement_at_h"][h - 1] if h else None
    pose = metrics.get("pose", {})
    metrics["pose_err_m"] = pose.get("pos_m_at_horizon")
    metrics["pose_err_deg"] = pose.get("yaw_deg_at_horizon")
    blocked = metrics.get("blocked", {})
    metrics["blocked_auroc"] = blocked.get("auroc") if blocked.get("available") else None
    metrics["latents_verified"], metrics["latents_reason"] = verified, latents_reason
    metrics.pop("history", None)
    return metrics


def headline_protocol(cfg: dict[str, Any]) -> dict[str, Any]:
    """The ``jepa_plan_eval`` headline protocol from its stage config: every ``planning_success`` argument a
    protocol ablation may override (ADR-014)."""
    return {
        "localization": str(cfg.get("localization", "deadreckon")),
        "yaw_source": str(cfg.get("yaw_source", "command")),
        "reloc_every": int(cfg.get("reloc_every", 5)),
        "backoff_after": int(cfg.get("backoff_after", 0)),
        "image": [int(v) for v in cfg.get("image", [64, 48])],
    }


# the stage's policy defaults where its config sets no value (S2 final review [111], [199]): one copy, read by
# ``plan_protocol``, ``stage_jepa_plan_eval``, ``stage_blocked_motion``, ``blocked_motion`` (``build_arm``,
# ``default_policy_arm``, ``freeze``, ``replay-check``, ``backoff_coverage``) and ``planning_success`` (a policy
# value not passed in, [337] a)
STAGE_POLICY_DEFAULTS: dict[str, Any] = {"blocked_correction": "head", "backoff_speed": -0.5, "yaw_noise": 0.8}


def stage_policy(cfg: dict[str, Any]) -> dict[str, Any]:
    """The policy settings of a ``jepa_plan_eval`` / ``blocked_motion`` stage config: ``blocked_correction`` (str),
    ``posterior_margin`` (``None`` unless set), ``backoff_speed`` and ``yaw_noise`` (floats); a missing key takes
    ``STAGE_POLICY_DEFAULTS``."""
    d = STAGE_POLICY_DEFAULTS
    pm = cfg.get("posterior_margin")
    return {
        "blocked_correction": str(cfg.get("blocked_correction", d["blocked_correction"])),
        "posterior_margin": None if pm is None else float(pm),
        "backoff_speed": float(cfg.get("backoff_speed", d["backoff_speed"])),
        "yaw_noise": float(cfg.get("yaw_noise", d["yaw_noise"])),
    }


def plan_protocol(
    ctx: StageContext,
    program: SceneProgram,
    assets: SceneAssets,
    renderer: SplatRenderer,
    encoder: VideoEncoder,
    model: ActionConditionedPredictor,
    norm: dict[str, Any] | None,
    protocol: dict[str, Any],
    cem: CemConfig,
    *,
    seed: int,
    n_goals: int,
    probe: dict[str, Any] | None = None,
    correction: str = STAGE_POLICY_DEFAULTS["blocked_correction"],
    posterior_margin: float | None = None,
    context: int,
    blocked: OccupancyGrid | None = None,
    should_stop: Callable[[], bool] | None = None,
    episodes: Sequence[Episode | None] | None = None,
) -> dict[str, Any]:
    """One closed-loop planning run of ``jepa_plan_eval`` under ``protocol`` (``localization``,
    ``yaw_source``, ``reloc_every``, ``backoff_after``, ``image``: the headline merged with an
    ablation's overrides); every other ``planning_success`` argument comes from the stage config.
    ``context`` is the predictor's training context (``cfg.context`` other than ``auto`` overrides
    it) and ``blocked`` the coverage grid. ``probe`` (the ``probe`` block of ``configs/blocked_motion.yaml``)
    adds the counterfactual blocked probe to the trace (S2 §6.1). ``correction`` is the ``blocked_correction``
    protocol key (S2 plan D6: ``head`` = today, ``none``, ``posterior`` = fix B, S2 §6.4 B), passed to
    ``planning_success`` as ``blocked_correction``; ``posterior_margin`` (the stage config's top-level key) is fix
    B's margin and is required under ``posterior`` (``None`` raises ``ValueError``). ``correction``,
    ``posterior_margin`` and ``cfg.backoff_speed`` are the only carriers of those three settings: a ``protocol``
    that holds ``blocked_correction``, ``posterior_margin`` or ``backoff_speed`` (a ``build_arm`` result, a merged
    ablation) with another value raises ``ValueError`` before any episode runs. ``should_stop`` goes to
    ``planning_success`` (checked before each episode; ``None`` leaves the output unchanged). ``episodes`` (default
    ``None``) is the drawn episode list handed to ``planning_success``, which then runs exactly that list instead of
    drawing its own (``n_goals`` and ``seed`` choose no episode); the S2 stage draws once and hands it to every arm."""
    from world2.eval.planning_eval import BLOCKED_CORRECTIONS, planning_success, probe_panel

    if correction not in BLOCKED_CORRECTIONS:
        raise ValueError(f"correction must be one of {BLOCKED_CORRECTIONS}, got {correction!r}")
    if correction == "posterior" and posterior_margin is None:
        raise ValueError("correction 'posterior' (fix B) needs a posterior_margin; got None")

    if probe is not None:
        probe_panel(probe)  # a malformed panel fails before any episode runs
    # `correction` and the stage config are the only carriers; a protocol that says otherwise would be ignored
    policy = stage_policy(ctx.cfg)
    backoff_speed = policy["backoff_speed"]
    if protocol.get("blocked_correction", correction) != correction:
        raise ValueError(f"protocol blocked_correction {protocol['blocked_correction']!r} != correction {correction!r}")
    if float(protocol.get("backoff_speed", backoff_speed)) != backoff_speed:
        raise ValueError(f"protocol backoff_speed {float(protocol['backoff_speed'])} != config {backoff_speed}")
    if "posterior_margin" in protocol:
        pm = protocol["posterior_margin"]
        if (None if pm is None else float(pm)) != (None if posterior_margin is None else float(posterior_margin)):
            raise ValueError(f"protocol posterior_margin {pm} != posterior_margin {posterior_margin}")
    from world2.eval.relocalize import RelocConfig

    cfg = ctx.cfg
    reloc_cfg = {k: v for k, v in (cfg.get("reloc", {}) or {}).items() if k in RelocConfig.__dataclass_fields__}
    return planning_success(
        program,
        assets,
        renderer,
        encoder,
        model,
        norm,
        n_goals=n_goals,
        max_steps=int(cfg.get("max_steps", 40)),
        image=(int(protocol["image"][0]), int(protocol["image"][1])),
        cem=cem,
        seed=seed,
        goal_radius=float(cfg.get("goal_radius", 0.5)),
        blocked=blocked,
        yaw_noise=policy["yaw_noise"],
        context=context if cfg.get("context", "auto") in ("auto", None) else int(cfg["context"]),
        goal_clip=bool(cfg.get("goal_clip", True)),
        clip_len=int(cfg.get("clip_len", 16)),
        waypoints=bool(cfg.get("waypoints", True)),
        route_guidance=bool(cfg.get("route_guidance", False)),
        lookahead_m=float(cfg.get("lookahead_m", 0.9)),
        localization=str(protocol["localization"]),
        collision_margin_m=float(cfg.get("collision_margin_m", 0.1)),
        yaw_source=str(protocol["yaw_source"]),
        backoff_after=int(protocol["backoff_after"]),
        backoff_steps=int(cfg.get("backoff_steps", 2)),
        backoff_speed=backoff_speed,
        reloc=RelocConfig(**{**reloc_cfg, "every": int(protocol["reloc_every"])}),
        probe=probe,
        blocked_correction=correction,
        posterior_margin=posterior_margin,
        should_stop=should_stop,
        episodes=episodes,
    )


@contextmanager
def _planning_attention(guided: bool) -> Iterator[None]:
    """Keep the original unguided protocol's unfused attention without switching on training or dropout."""
    if guided:
        yield
        return

    from torch.backends import mha

    # The old validation code left the predictor in training mode for the critic and CEM.
    # Only these calls used the unfused implementation. Leave the held-out curves alone.
    previous = mha.get_fastpath_enabled()
    try:
        mha.set_fastpath_enabled(False)
        yield
    finally:
        mha.set_fastpath_enabled(previous)


@stage("jepa_plan_eval")
def stage_jepa_plan_eval(ctx: StageContext) -> dict[str, Any]:
    from world2.eval.jepa_metrics import (
        blocked_metrics,
        critic_metrics,
        heldout_metrics,
        pose_metrics,
        predictor_metrics,
    )
    from world2.eval.report import planner_settings
    from world2.jepa.features import verify_latents
    from world2.jepa.planner import CemConfig
    from world2.jepa.train import load_predictor
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.render.compositor import SceneAssets

    prox = ctx.input("proxy")
    feats = ctx.input("jepa_features")
    trained = ctx.input("jepa_train")
    ro = ctx.input("rollouts", required=False)
    assert prox is not None and feats is not None and trained is not None
    program = SceneProgram.load(prox / "scene_program.json")
    splats = GaussianSet.load_pt(prox / "splats.pt")
    # the rollouts (and the latents and checkpoint made from them) must be of the proxy the episodes run in
    proxy_verified, proxy_reason = _rollouts_proxy(ro, program, splats, "jepa_plan_eval")
    verified, latents_reason = verify_latents(
        feats / "latents", _rollouts_listing(ro) if ro else None, "jepa_plan_eval"
    )
    model, ck = load_predictor(trained / "predictor.pt", ctx.device())
    tcfg = ck.get("train_cfg", {})
    context, horizon = int(tcfg.get("context", 4)), int(tcfg.get("horizon", 4))
    # the predictor's own held-out protocol: checkpoints from before ADR-014 carry no `split` (by window)
    trained_split = str(tcfg.get("split", "window"))
    out: dict[str, Any] = {
        "predictor": predictor_metrics(model, feats / "latents", context, horizon, ctx.device(), norm=ck.get("norm"))
    }

    settings = planner_settings(ctx.scene, ctx.cfg)
    if settings is not None:
        out["planner_settings"] = settings
    guided = bool(ctx.cfg.get("route_guidance", False))
    with _planning_attention(guided):
        out["critic"] = critic_metrics(
            model,
            feats / "latents",
            context=max(1, context // 2),
            window=(context + horizon) if ctx.cfg.get("critic_window", "train") == "train" else None,
            norm=ck.get("norm"),
            provenance=ck.get("split_provenance") if trained_split == "rollout" else None,
            rollout_dir=(ro / "rollouts") if ro else None,
        )
    # held-out metrics under both split protocols (ADR-014): by window (v1–v8, neighbours of the
    # held-out windows were trained on) and by rollout (whole trajectories held out)
    out["held_out"] = {
        by: heldout_metrics(
            model,
            feats / "latents",
            context,
            horizon,
            ctx.device(),
            rollout_dir=(ro / "rollouts") if ro else None,
            val_frac=float(tcfg.get("val_frac", 0.1)),
            seed=int(tcfg.get("seed", 0)),
            split=by,
            val_pool=tcfg.get("val_pool") if by == "rollout" else None,
            trained_split=trained_split,
            norm=ck.get("norm"),
            provenance=ck.get("split_provenance"),
        )
        for by in ("window", "rollout")
    }
    out["held_out"]["trained_split"] = trained_split
    out["validation_independent"] = out["held_out"]["rollout"]["independence_verified"]
    for by in ("window", "rollout"):
        h = out["held_out"][by]
        log.info(
            "held-out by %s (%d windows of %d rollouts%s): improvement at h=4 %.1f%%, pose %s m, blocked AUROC %s",
            by,
            h["n_val_windows"],
            h["n_val_rollouts"],
            ", seen in training" if h["seen_in_training"] else "",
            100 * h["improvement_at_h4"],
            f"{h['pose']['pos_m_at_horizon']:.3f}" if h["pose"].get("available") else "n/a",
            f"{h['blocked']['auroc']:.3f}" if h["blocked"].get("available") else "n/a",
        )
    cem = CemConfig(**{k: v for k, v in ctx.cfg.get("cem", {}).items() if k in CemConfig.__dataclass_fields__})
    # pose head: held-out error before planning; the metric objective is gated on it (docs/03 M4)
    gate_m = float(ctx.cfg.get("pose_gate_m", 0.3))
    out["pose"] = pose_metrics(
        model,
        feats / "latents",
        context,
        horizon,
        ctx.device(),
        rollout_dir=(ro / "rollouts") if ro else None,
        val_frac=float(tcfg.get("val_frac", 0.1)),
        seed=int(tcfg.get("seed", 0)),
        gate_m=gate_m,
        split=trained_split,
        val_pool=tcfg.get("val_pool"),
        norm=ck.get("norm"),
    )
    out["pose_err_m"] = out["pose"].get("pos_m_at_horizon")
    out["pose_err_deg"] = out["pose"].get("yaw_deg_at_horizon")
    out["pose_gate_ok"] = bool(out["pose"]["gate_ok"])
    if out["pose"].get("available"):
        log.info(
            "pose head held-out error at h=%d: %.3f m / %.1f° (gate < %.2f m): %s",
            horizon,
            out["pose"]["pos_m_at_horizon"],
            out["pose"]["yaw_deg_at_horizon"],
            gate_m,
            "PASS" if out["pose_gate_ok"] else "FAIL — planning runs anyway for the number",
        )
    elif cem.pose_weight > 0 or cem.heading_weight > 0:
        log.warning("pose gate FAIL: %s; planning runs on the latent objective only", out["pose"].get("reason"))
    # blocked-step head (ADR-013): held-out AUROC before planning; dead reckoning trusts the head above
    # ``cem.blocked_threshold`` either way, so the number says how much that is worth
    gate_auroc = float(ctx.cfg.get("blocked_gate_auroc", 0.8))
    out["blocked"] = blocked_metrics(
        model,
        feats / "latents",
        context,
        horizon,
        ctx.device(),
        rollout_dir=(ro / "rollouts") if ro else None,
        val_frac=float(tcfg.get("val_frac", 0.1)),
        seed=int(tcfg.get("seed", 0)),
        gate_auroc=gate_auroc,
        split=trained_split,
        val_pool=tcfg.get("val_pool"),
        norm=ck.get("norm"),
    )
    out["blocked_auroc"] = out["blocked"].get("auroc")
    out["blocked_gate_ok"] = bool(out["blocked"]["gate_ok"])
    if out["blocked"].get("available"):
        log.info(
            "blocked head held-out: AUROC %.3f, precision %.2f, recall %.2f (gate ≥ %.2f): %s",
            out["blocked"]["auroc"],
            out["blocked"]["precision"],
            out["blocked"]["recall"],
            gate_auroc,
            "PASS" if out["blocked_gate_ok"] else "FAIL — planning runs anyway for the number",
        )
    else:
        log.warning("blocked head not evaluated: %s", out["blocked"].get("reason"))
    assets = SceneAssets.from_program(program, splats, spacing=float(splats.meta.get("spacing", 0.1)))
    blocked = None
    if ctx.cfg.get("coverage_mask", True):
        # same mask as the rollouts stage: goals and starts stay where the splat has Gaussians
        from world2.sim.occupancy import coverage_cut, coverage_grid

        blocked = coverage_grid(program, splats.means.cpu().numpy(), min_frac=coverage_cut(ctx.cfg))
    renderer, encoder = ctx.renderer(), _encoder(ctx)
    verified, latents_reason = _latents_read_with(
        ctx, encoder, feats / "latents", verified, latents_reason, "jepa_plan_eval"
    )
    # what the drive breakdown replays the run with (world2.replay-inputs/1, docs/01): the executor's fps is
    # planning_success's default, since plan_protocol passes none; its tubelet is this encoder's; the proxy files are
    # the ones this run read. A protocol ablation changes neither number.
    import inspect

    from world2.common.io import sha256_file
    from world2.eval.planning_eval import planning_success

    out["replay_inputs"] = {
        "schema": "world2.replay-inputs/1",
        "fps": int(inspect.signature(planning_success).parameters["fps"].default),
        "tubelet": int(encoder.tubelet),
        "proxy": {
            "scene_program_sha256": sha256_file(prox / "scene_program.json"),
            "splats_sha256": sha256_file(prox / "splats.pt"),
        },
    }
    # the protocol: every planning_success argument a protocol ablation may override (ADR-014)
    protocol = headline_protocol(ctx.cfg)

    # headline: the planner localises itself by dead reckoning — translation from the pose head,
    # heading from the commanded rotation, re-localised against the explicit world every
    # `reloc_every` steps (ADR-010, ADR-013, ADR-014); the ablations each change one thing
    # (`protocol_ablations`: name → overrides, written as planning_<name>; the ground-truth-pose
    # protocol isolates the localisation error and may still be listed as `localization_ablations`)
    # `blocked_correction` (S2 plan D6) applies to the headline and every ablation alike; an ablation's
    # overrides merge into `protocol` only, as before, so the key is not one an ablation can change.
    # The stage's budget is asked before every episode of the headline and of each ablation: once it says stop,
    # no further goal starts (the one under way, its executed A* baseline included, runs to its end) and the
    # goals left are counted `n_budget_unexecuted_goals` (ADR-043)
    plan_kw: dict[str, Any] = dict(
        seed=int(ctx.cfg.get("seed", 0)),
        n_goals=int(ctx.cfg.get("n_goals", 5)),
        context=context,
        blocked=blocked,
        correction=stage_policy(ctx.cfg)["blocked_correction"],
        posterior_margin=stage_policy(ctx.cfg)["posterior_margin"],
        should_stop=ctx.budget.should_stop,
    )
    if ctx.cfg.get("fill_missing_goals", False):
        from world2.eval.planning_eval import planning_grid, sample_goal_panel

        # Draw once before any outcome is known. The headline and every ablation drive the same panel.
        plan_kw["episodes"], out["goal_sampling"] = sample_goal_panel(
            planning_grid(program, blocked), plan_kw["n_goals"], plan_kw["seed"], stage_policy(ctx.cfg)["yaw_noise"]
        )
    norm = ck.get("norm")
    with _planning_attention(guided):
        out["planning"] = plan_protocol(ctx, program, assets, renderer, encoder, model, norm, protocol, cem, **plan_kw)
    # null when no episode completed (never 0.0): the gate M4.planning reads it with planning.n_goals as its count
    out["success_rate"] = out["planning"]["success_rate"]
    out["planning_status"] = out["planning"]["evaluation_status"]
    if not out["planning"]["measurable"]:
        out["planning_not_measurable_reason"] = out["planning"]["not_measurable_reason"]
        log.warning("headline planning not measurable: %s", out["planning_not_measurable_reason"])
    # cut by the budget (manifest `partial`): the headline left sampled goals unexecuted, or an ablation was
    # skipped or cut; goals skipped at sampling alone leave the stage `done` with `planning_status` saying so
    budget_cut = out["planning"]["n_budget_unexecuted_goals"] > 0
    out["protocol"] = dict(protocol)
    ablations: dict[str, dict[str, Any]] = {}
    for abl in ctx.cfg.get("localization_ablations", []) or []:
        if str(abl) != protocol["localization"]:
            ablations[str(abl)] = {"localization": str(abl)}
    for name, over in (ctx.cfg.get("protocol_ablations", {}) or {}).items():
        ablations[str(name)] = dict(over or {})
    for name, over in ablations.items():
        if {**protocol, **over} == protocol:
            continue
        if ctx.budget.should_stop():
            log.warning("budget spent before the %s ablation; skipped", name)
            out[f"skipped_{name}"] = True
            budget_cut = True
            continue
        log.info("planning ablation %s: %s", name, over)
        p = {**protocol, **over}
        with _planning_attention(guided):
            out[f"planning_{name}"] = plan_protocol(
                ctx, program, assets, renderer, encoder, model, norm, p, cem, **plan_kw
            )
        out[f"success_rate_{name}"] = out[f"planning_{name}"]["success_rate"]
        budget_cut = budget_cut or out[f"planning_{name}"]["n_budget_unexecuted_goals"] > 0
    out["auroc_mean"] = out["critic"]["auroc_mean"]
    out["latents_verified"], out["latents_reason"] = verified, latents_reason
    out["rollouts_proxy_verified"], out["rollouts_proxy_reason"] = proxy_verified, proxy_reason
    out["complete"] = not budget_cut
    return out


@stage("blocked_motion")
def stage_blocked_motion(ctx: StageContext) -> dict[str, Any]:
    """S2 §6.3 outcome arms (plan Tasks 7–8) in two modes.

    ``mode: tune``: fix D on the training reverse frames, fix B's margin calibrated on the validation rollouts, then
    each requested arm (``eval.blocked_motion.ARMS``, priority order) as one ``plan_protocol`` run on the same
    seed-``seed`` tuning episodes, with the counterfactual probe. Fix D works on a copy of the config.

    ``mode: eval`` (S2 §6.1/§6.2): every setting comes from the frozen profile ``configs/validation/
    blocked-motion-eval.yaml`` (``eval.blocked_motion.PROFILE_PATH`` under ``world2.common.paths.repo_root()``).
    Before any input is read it refuses an unfrozen profile, another scene, and a launch that overrides any key of
    the committed stage config but ``mode`` and ``budget_s``. Fix B and fix D are not re-run: the margin and the
    back-off speed are the profile's. Before any episode it checks the inputs' identity (``verify_identity``),
    regenerates the tuning episodes and checks their hash, and checks that the evaluation episodes (seed 20261116,
    the profile's ``n_goals``) repeat no tuning ``(start, goal)``; each failure raises (a failed manifest).

    Writes ``trace.npz``, ``grid.npz``, ``tuning_episodes.json``, (eval) ``evaluation_episodes.json``,
    ``eval_result.json`` and ``artifact_hashes.json`` (in that order, each atomic; the hashes cover the others).
    ``config_sha256`` is the canonical-JSON hash of the resolved config in tune mode and the profile's raw-bytes
    hash in eval mode; ``resolved_config_sha256`` is the canonical-JSON hash of the effective config in both. The
    budget (the runner's, or ``budget_s`` seconds from the start of this function) is checked before each arm and
    each episode: an arm cut short or never started is ``complete: false`` and the stage returns ``complete: false``
    (manifest ``partial``)."""
    import copy
    import json

    import world2.common.paths as paths
    import world2.eval.blocked_motion as bm
    from world2.common.io import sha256_bytes, sha256_file
    from world2.eval.planning_eval import MAX_DIST, MIN_DIST, episode_keys, planning_grid, sample_episodes
    from world2.eval.reliability import probe_metrics
    from world2.jepa.features import verify_latents
    from world2.jepa.train import load_predictor
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.render.compositor import SceneAssets

    t0 = time.time()
    mode = ctx.cfg.get("mode", "tune")
    if mode not in ("tune", "eval"):
        raise ValueError(f"blocked_motion mode must be 'tune' or 'eval', got {mode!r}")
    prof: bm.BlockedProfile | None = None
    if mode == "eval":  # before any input is read
        prof = bm.load_blocked_profile(paths.repo_root())
        if not prof.values["frozen"]:
            raise ValueError(f"blocked_motion mode eval: {prof.path} is not frozen (run freeze on a tuning pull)")
        if prof.values["scene"] != ctx.scene:
            raise ValueError(
                f"blocked_motion mode eval: the profile's scene {prof.values['scene']!r} is not {ctx.scene!r}"
            )
        # reads the repository's configs (``load_stage_config``), not the runner's ``--configs`` directory; on Kaggle
        # the two are the same tree (S2 final review [202])
        bm.check_profile_overrides(load_stage_config(ctx.stage, ctx.scene), ctx.cfg)
        cfg: dict[str, Any] = {**copy.deepcopy(prof.values["config"]), "budget_s": ctx.cfg.get("budget_s")}
    else:
        cfg = copy.deepcopy(ctx.cfg)
    run_ctx = copy.copy(ctx)
    run_ctx.cfg = cfg
    arms = [str(a) for a in (cfg.get("arms") or [])]
    unknown = sorted(set(arms) - set(bm.ARMS))
    if unknown or not arms:
        raise ValueError(f"blocked_motion arms {unknown or arms} not in {sorted(bm.ARMS)}")
    arms = sorted(set(arms), key=bm.ARM_PRIORITY.__getitem__)
    if cfg.get("probe") is None:
        raise ValueError("blocked_motion needs the probe block of configs/blocked_motion.yaml")
    budget_s = None if cfg.get("budget_s") is None else float(cfg["budget_s"])

    def stop() -> bool:
        return bool(ctx.budget.should_stop()) or (budget_s is not None and time.time() - t0 >= budget_s)

    resolved_sha256 = sha256_bytes(bm.canonical_json(cfg))
    config_sha256 = resolved_sha256 if prof is None else prof.sha256
    seed, n_goals = int(cfg.get("seed", 0)), int(cfg.get("n_goals", 20))
    if prof is not None:  # M1: the manifest's ``config`` is the launch; this block names the values that ran
        ctx.manifest_extra["profile"] = bm.json_safe(
            {
                "path": prof.path,
                "sha256": prof.sha256,
                "seed": seed,
                "n_goals": n_goals,
                "arms": arms,
                **{k: prof.values[k] for k in ("retire_candidate", "posterior_margin", "backoff_speed")},
                "config": cfg,
            }
        )
    prox, ro, trained = ctx.input("proxy"), ctx.input("rollouts"), ctx.input("jepa_train")
    feats = ctx.input("jepa_features")  # the checkpoint's features (eval: their fingerprint is checked)
    assert prox is not None and ro is not None and trained is not None and feats is not None
    # both modes: the features the checkpoint was trained on must come from the rollouts read beside them
    program = SceneProgram.load(prox / "scene_program.json")
    splats = GaussianSet.load_pt(prox / "splats.pt")
    proxy_verified, proxy_reason = _rollouts_proxy(ro, program, splats, "blocked_motion")
    listing = _rollouts_listing(ro)
    finished = listing.dirs
    verified, latents_reason = verify_latents(feats / "latents", listing, "blocked_motion")
    model, ck = load_predictor(trained / "predictor.pt", ctx.device())
    prov, norm = ck.get("split_provenance"), ck.get("norm")
    if not prov or not prov.get("train_rollouts") or not prov.get("val_rollouts"):
        raise ValueError("blocked_motion needs a checkpoint with split_provenance (train_rollouts, val_rollouts)")
    # tuning and fix D open the rollouts the checkpoint names by name: each must be a finished rollout of the input
    unfinished = sorted({str(n) for n in (*prov["train_rollouts"], *prov["val_rollouts"])} - {d.name for d in finished})
    if unfinished:
        shown = ", ".join(unfinished[:8]) + (f" and {len(unfinished) - 8} more" if len(unfinished) > 8 else "")
        raise RuntimeError(
            f"blocked_motion: the checkpoint's train and validation rollouts are not all finished rollouts of this "
            f"run's input ({shown}). The stage stopped before any episode. Use the rollouts artifact the checkpoint "
            "was trained on, with every rollout finished, or train again on this one."
        )
    t_ctx = int(ck.get("train_cfg", {}).get("context", 4))
    context = t_ctx if cfg.get("context", "auto") in ("auto", None) else int(cfg["context"])
    identity = {
        "checkpoint_sha256": sha256_file(trained / "predictor.pt"),
        "program_sha256": sha256_file(prox / "scene_program.json"),
        "norm_sha256": None if norm is None else sha256_bytes(bm.canonical_json(norm)),
        "split_provenance_sha256": sha256_bytes(bm.canonical_json(prov)),
    }
    if prof is not None:  # S2 §6.2: the inputs are the ones the profile was tuned on, before any episode
        from world2.jepa.data import LatentWindowDataset

        tcfg = ck["train_cfg"]
        ds = LatentWindowDataset(
            feats / "latents", int(tcfg["context"]), int(tcfg["horizon"]), rollout_dir=ro / "rollouts"
        )
        bm.verify_identity(prof, trained / "predictor.pt", prox / "scene_program.json", ds, prov, norm)

    # fix D (S2 §6.4 D, plan D7) before any arm: the replacement speed, when it fires, is every arm's back-off
    fix_d: dict[str, Any]
    fix_d_s: float | None = None
    if prof is None:
        t_fd = time.time()
        fd_cfg = {k: v for k, v in (cfg.get("fix_d") or {}).items() if k in ("near", "min_frac", "replacement")}
        speed = stage_policy(cfg)["backoff_speed"]
        fix_d = bm.backoff_coverage(ro / "rollouts", list(prov["train_rollouts"]), backoff_speed=speed, **fd_cfg)
        if fix_d["fires"]:
            speed = float(fix_d["replacement_speed"])
            log.info("fix D fires (near share %s): back-off speed %s", fix_d["near_frac"], speed)
        fix_d["backoff_speed_used"] = speed
        fix_d_s = time.time() - t_fd
    else:
        speed = float(prof.values["backoff_speed"])
        fix_d = {"source": "profile", "backoff_speed_used": speed}

    run_ctx.cfg = {**cfg, "backoff_speed": speed}  # the arms' config: fix D's speed, never written into ``cfg``

    assets = SceneAssets.from_program(program, splats, spacing=float(splats.meta.get("spacing", 0.1)))
    blocked = None
    if cfg.get("coverage_mask", True):
        from world2.sim.occupancy import coverage_cut, coverage_grid

        blocked = coverage_grid(program, splats.means.cpu().numpy(), min_frac=coverage_cut(cfg))
    grid = planning_grid(program, blocked)
    yaw_noise = stage_policy(cfg)["yaw_noise"]
    eval_bytes: bytes | None = None
    if prof is None:
        episodes = sample_episodes(grid, n_goals, seed, yaw_noise, MIN_DIST, MAX_DIST)
        tuning_bytes = bm.episodes_json(episodes)
    else:
        tun = prof.values["tuning"]
        tuning_eps = sample_episodes(grid, int(tun["n_goals"]), int(tun["seed"]), yaw_noise, MIN_DIST, MAX_DIST)
        tuning_bytes = bm.episodes_json(tuning_eps)
        if sha256_bytes(tuning_bytes) != prof.values["tuning_episodes_sha256"]:
            raise ValueError(
                "blocked_motion mode eval: the regenerated tuning episodes do not hash to the profile's "
                f"tuning_episodes_sha256 ({sha256_bytes(tuning_bytes)} vs {prof.values['tuning_episodes_sha256']})"
            )
        # the evaluation draw rejects a candidate that repeats a tuning (start, goal) inside the sampler (S2-R4);
        # check_disjoint stays as the guard that raises
        episodes = sample_episodes(grid, n_goals, seed, yaw_noise, MIN_DIST, MAX_DIST, exclude=episode_keys(tuning_eps))
        bm.check_disjoint(tuning_eps, episodes)
        eval_bytes = bm.episodes_json(episodes)
    renderer, encoder = run_ctx.renderer(), _encoder(run_ctx)
    verified, latents_reason = _latents_read_with(
        run_ctx, encoder, feats / "latents", verified, latents_reason, "blocked_motion"
    )

    # fix B (S2 §6.4 B, plan D8): the posterior arm's margin, calibrated causally on the validation rollouts
    fix_b: dict[str, Any]
    fix_b_s: float | None = None
    if prof is not None:
        fix_b = {"source": "profile", "margin": prof.values["posterior_margin"]}
    elif "posterior" not in arms:
        fix_b = {"skipped": "arm_not_requested"}
    elif stop():
        fix_b = {"skipped": "time_budget"}
    else:
        t_fb = time.time()
        cal = bm.calibrate_posterior(
            model,
            encoder,
            ro / "rollouts",
            list(prov["val_rollouts"]),
            norm,
            context,
            int(encoder.tubelet),
            int((cfg.get("fix_b") or {}).get("subsample", 300)),
            seed,
            clip_len=int(cfg.get("clip_len", 16)),
        )
        ch = bm.choose_margin(cal["d_cmd"], cal["d_rot"], cal["labels"])
        fix_b = {k: ch[k] for k in ("margin", "precision", "recall", "f1", "n_pos")}
        fix_b["n_steps"] = len(cal["labels"])
        fix_b_s = time.time() - t_fb
        log.info(
            "fix B margin %s (F1 %s on %d steps, %d blocked)", ch["margin"], ch["f1"], fix_b["n_steps"], ch["n_pos"]
        )

    base = {**headline_protocol(cfg), "backoff_speed": speed}
    results: dict[str, dict[str, Any]] = {}
    setup_s = time.time() - t0
    arms_s: dict[str, float] = {}
    for arm in arms:
        t_arm = time.time()
        p_in = dict(base)
        if arm == "posterior" and fix_b.get("margin") is not None:
            p_in["posterior_margin"] = float(fix_b["margin"])
        p, cem = bm.build_arm(p_in, dict(cfg.get("cem", {}) or {}), arm)
        if p["blocked_correction"] == "posterior" and "posterior_margin" not in p:
            policy = {"blocked_weight": float(cem.blocked_weight), "blocked_correction": p["blocked_correction"]}
            policy.update(posterior_margin=None, backoff_speed=float(p["backoff_speed"]))
        else:
            w, corr, margin, arm_speed = bm._policy(p, cem)
            policy = {
                "blocked_weight": w,
                "blocked_correction": corr,
                "posterior_margin": margin,
                "backoff_speed": arm_speed,
            }
        res: dict[str, Any] = {"arm": arm, "policy": policy, "complete": False, "per_goal": []}
        if p["blocked_correction"] == "posterior" and "posterior_margin" not in p:
            res["skipped"] = "time_budget" if fix_b.get("skipped") == "time_budget" else "no_margin"
        elif stop():
            res["skipped"] = "time_budget"
        else:
            log.info("blocked_motion arm %s: %s", arm, policy)
            planning = plan_protocol(
                run_ctx,
                program,
                assets,
                renderer,
                encoder,
                model,
                norm,
                p,
                cem,
                seed=seed,
                n_goals=n_goals,
                probe=cfg["probe"],
                correction=str(p["blocked_correction"]),
                posterior_margin=p.get("posterior_margin"),
                context=context,
                blocked=blocked,
                should_stop=stop,
                episodes=episodes,
            )
            res["per_goal"] = list(planning.get("per_goal", []))
            res["complete"] = not planning.get("stopped_early", False)
            res["planning"] = {k: v for k, v in planning.items() if k != "per_goal"}
        if res.get("skipped"):
            log.warning("blocked_motion arm %s skipped: %s", arm, res["skipped"])
        res["summary"] = bm.arm_summary(res["per_goal"])
        results[arm] = res
        arms_s[arm] = time.time() - t_arm

    done = {a: r for a, r in results.items() if r["complete"]}
    pairing = "not_checked"
    if len(done) >= 2:
        bm.check_pairing({a: r["per_goal"] for a, r in done.items()})
        pairing = "ok"
    pooled = [row for r in done.values() for row in r["per_goal"]]
    probe = probe_metrics(pooled)
    support = bm.support_inputs(pooled, n_goals)
    secs = [float(row["seconds"]) for row in pooled if "seconds" in row]
    s_goal_arm = sum(secs) / len(secs) if secs else None
    if prof is None:
        candidate = bm.retire_candidate({a: {"complete": r["complete"], **r["summary"]} for a, r in results.items()})
    else:
        candidate = prof.values["retire_candidate"]

    out_dir = ctx.out
    trace = {a: {"complete": r["complete"], "per_goal": r["per_goal"]} for a, r in results.items()}
    bm.write_trace(out_dir / "trace.npz", trace)
    bm.save_npz_stable(
        out_dir / "grid.npz",
        {
            "occupied": np.asarray(grid.occupied, bool),
            "origin": np.asarray(grid.origin, np.float64),
            "resolution": np.asarray(float(grid.resolution), np.float64),
        },
    )
    bm.atomic_write_bytes(out_dir / "tuning_episodes.json", tuning_bytes)
    tuning_sha256 = sha256_bytes(tuning_bytes)
    episodes_sha256 = tuning_sha256
    if eval_bytes is not None:
        bm.atomic_write_bytes(out_dir / "evaluation_episodes.json", eval_bytes)
        episodes_sha256 = sha256_bytes(eval_bytes)
    ev_arms = []
    for a, r in results.items():
        row = {"arm": a, "policy": r["policy"], "complete": r["complete"], **r["summary"]}
        if r.get("skipped"):
            row["skipped"] = r["skipped"]
        ev_arms.append(row)
    deadline = ctx.budget.deadline
    timing = {
        "budget_timeout_s": None if deadline is None else round(float(deadline - ctx.budget.started), 3),
        "margin_s": float(ctx.budget.margin_s),
        "setup_s": setup_s,
        "fix_b_s": fix_b_s,
        "fix_d_s": fix_d_s,
        "arms_s": arms_s,
        "stage_s": time.time() - t0,
    }
    ev = {
        "schema": bm.EVAL_RESULT_SCHEMA,
        "mode": mode,
        "scene": ctx.scene,
        "seed": seed,
        "n_goals": n_goals,
        "arms": ev_arms,
        "pairing": pairing,
        "probe": probe,
        **support,
        "s_goal_arm": s_goal_arm,
        "fix_b": fix_b,
        "fix_d": fix_d,
        "identity": identity,
        "tuning_episodes_sha256": tuning_sha256,
        "config": cfg,
        "config_sha256": config_sha256,
        "resolved_config_sha256": resolved_sha256,
        "timing": timing,
        "retire_candidate": candidate,
    }
    if prof is not None:
        ev.update(
            identity_ok=True,
            evaluation_episodes_sha256=episodes_sha256,
            profile={"path": prof.path, "sha256": prof.sha256},
        )
    ev_text = json.dumps(bm.json_safe(ev), sort_keys=True, indent=1, allow_nan=False) + "\n"
    bm.atomic_write_bytes(out_dir / "eval_result.json", ev_text.encode("utf-8"))
    skip = {"artifact_hashes.json", "metrics.json", "manifest.json"}
    hashes = {
        f.name: sha256_file(f)
        for f in sorted(out_dir.iterdir())
        if f.is_file() and f.name not in skip and not f.name.startswith(".") and not f.name.endswith(".tmp")
    }
    hashes_text = json.dumps(hashes, sort_keys=True, indent=1) + "\n"
    bm.atomic_write_bytes(out_dir / "artifact_hashes.json", hashes_text.encode("utf-8"))

    complete = all(r["complete"] for r in results.values())
    out: dict[str, Any] = {
        "mode": mode,
        "arms": results,
        "probe": probe,
        **support,
        "s_goal_arm": s_goal_arm,
        "fix_b": fix_b,
        "fix_d": fix_d,
        "episodes": {"n": sum(1 for e in episodes if e is not None), "sha256": episodes_sha256},
        "identity": identity,
        "config_sha256": config_sha256,
        "resolved_config_sha256": resolved_sha256,
        "timing": timing,
        "pairing": pairing,
        "retire_candidate": candidate,
        "latents_verified": verified,
        "latents_reason": latents_reason,
        "rollouts_proxy_verified": proxy_verified,
        "rollouts_proxy_reason": proxy_reason,
        "complete": complete,
    }
    if prof is not None:
        out.update(identity_ok=True, profile_path=prof.path, profile_sha256=prof.sha256)
    return out


@stage("eval")
def stage_eval(ctx: StageContext) -> dict[str, Any]:
    from world2.eval.report import write_report

    scale_path = ctx.out / "scale_check.json"
    scale_path.unlink(missing_ok=True)
    for name in ("installation.md", "installation.json"):
        (ctx.out / name).unlink(missing_ok=True)
    versions = ctx.cfg.get("kernel_versions") or {}
    private = bool((ctx.cfg.get("scene_meta") or {}).get("private", False))
    rep = write_report(ctx.ws.artifacts, ctx.scene, ctx.out, versions=dict(versions), private=private)
    for stage, src in rep["sources"].items():
        log.info(
            "eval: %s ← %s (%s, commit %s)",
            stage,
            src.get("kernel") or src.get("path"),
            src.get("status"),
            src.get("commit"),
        )
    metrics: dict[str, Any] = {"stages": list(rep["stages"].keys()), "n_stages": len(rep["stages"])}
    spherical = rep.get("capture", {}).get("projection") == "equirectangular"
    if spherical or "scale_check" in ctx.cfg or "opening_checks" in ctx.cfg:
        from world2.capture.views import capture_views
        from world2.common.io import save_json_strict
        from world2.eval.s6 import UPSTREAM, inspect_inputs
        from world2.eval.scale_check import scene_measurements

        cap = ctx.input("capture", required=False)
        if cap is None or capture_views(cap) is None:
            return metrics  # S4 also has an optional scale_check key.
        paths = {"capture": cap}
        for stage in UPSTREAM["eval"]:
            if stage != "capture" and (path := ctx.input(stage, required=False)) is not None:
                paths[stage] = path
        checks = scene_measurements(cap, paths.get("proxy"), ctx.cfg)
        save_json_strict(scale_path, checks)
        ctx.diagnostics["installation"] = inspect_inputs(paths, checks, rep["sources"])
        metrics["scale_status"] = checks["length"]["status"]
        metrics["scale_error"] = checks["length"]["scale_error"]
        metrics["unresolved_openings"] = sum(o["status"] == "unresolved" for o in checks["openings"])
    return metrics


@stage("smoke")
def stage_smoke(ctx: StageContext) -> dict[str, Any]:
    from world2.kaggle.smoke import run_smoke

    return run_smoke(ctx.out, ctx.cfg, ctx.budget)


@stage("synthetic_dense_alignment")
def stage_synthetic_dense_alignment(ctx: StageContext) -> dict[str, Any]:
    """M3 depth on the committed dense profile (ADR-024): SimRoom, no upstream. The profile values come
    only from configs/validation/synthetic-dense.yaml; a config that names one fails before rendering."""
    from world2.common.paths import repo_root
    from world2.eval.dense_alignment import check_overrides, load_profile, profile_keys, run_dense_alignment

    root = repo_root()
    check_overrides(ctx.cfg, profile_keys(load_profile(root).values))
    committed = load_stage_config(ctx.stage, ctx.scene)
    overrides = sorted(changed_keys(committed, ctx.cfg))
    return run_dense_alignment(ctx.out, root, overrides, renderer_kind=str(ctx.cfg.get("renderer", "auto")))


def changed_keys(base: dict[str, Any], cfg: dict[str, Any], prefix: str = "") -> list[str]:
    """Dotted keys whose value in `cfg` differs from `base` (added, removed or changed)."""
    changed: list[str] = []
    for key in sorted(set(base) | set(cfg), key=str):
        a, b = base.get(key), cfg.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            changed.extend(changed_keys(a, b, f"{prefix}{key}."))
        elif key not in base or key not in cfg or a != b:
            changed.append(f"{prefix}{key}")
    return changed


@stage("refiner_probe")
def stage_refiner_probe(ctx: StageContext) -> dict[str, Any]:
    """M5 go/no-go (docs/03): LoRA steps of the Wan 2.1 refiner on real (proxy, rgb) clips of the
    rollouts stage when its output is mounted, synthetic clips otherwise."""
    from world2.refiner.probe import run_probe

    ro = ctx.input("rollouts", required=bool(ctx.cfg.get("require_rollouts", False)))
    out = run_probe(ctx.out, ctx.cfg, ctx.budget, rollouts_dir=ro)
    out.pop("loss", None)
    return out


@stage("refiner_train")
def stage_refiner_train(ctx: StageContext) -> dict[str, Any]:
    """M5 LoRA training of the proxy-conditioned refiner on the rollouts' (proxy, rgb) clips;
    resumes from an earlier run of this stage found under any input root (latent cache +
    ``ckpt_latest.pt``)."""
    from world2.kaggle.artifacts import input_roots
    from world2.refiner.train import train_refiner

    ro = ctx.input("rollouts", required=bool(ctx.cfg.get("require_rollouts", False)))
    roots = input_roots(ctx.ws)
    prev = [r / ctx.stage / ctx.scene for r in roots]
    # a promoted latent cache (`make kaggle-promote-latents`: the dataset holds train/ and val/ at its root)
    lat = [r for r in roots if (r / "train" / "meta.json").exists() and (r / "val" / "meta.json").exists()]
    out = train_refiner(ctx.out, ctx.cfg, ctx.budget, rollouts_dir=ro, resume_roots=prev, latent_roots=lat)
    out.pop("history", None)
    out["complete"] = bool(out.get("complete", True))
    return out


@stage("refiner_eval")
def stage_refiner_eval(ctx: StageContext) -> dict[str, Any]:
    """M5 quality gate: LPIPS(refined, target) vs LPIPS(proxy, target) on held-out rollouts with
    the adapter of ``refiner_train``."""
    from world2.refiner.eval import evaluate_refiner

    ro = ctx.input("rollouts", required=bool(ctx.cfg.get("require_rollouts", False)))
    tr = ctx.input("refiner_train")
    out = evaluate_refiner(ctx.out, ctx.cfg, ctx.budget, rollouts_dir=ro, train_dir=tr)
    out.pop("clips", None)
    return out


@stage("name_objects")
def stage_name_objects(ctx: StageContext) -> dict[str, Any]:
    """Names for the proxy's boxes (ADR-015) without re-running SAM 2 or the lift: the proxy
    stage's ``scene_program.json`` + ``splats.pt`` (world frame, object ids) + ``masks.npz`` and the
    capture's images / cameras → CLIP crops → ``scene_program.json`` / ``geometry.json`` with ``cls``
    / ``name`` filled in, ``naming.json`` and the spot-check sheet. CPU kernel."""
    from world2.proxy.naming import run_naming
    from world2.proxy.program import SceneProgram
    from world2.proxy.segment import load_masks
    from world2.recon.dataset import fitting_photos
    from world2.recon.gaussians import GaussianSet

    prox = ctx.input("proxy")
    cap = ctx.input("capture")
    assert prox is not None and cap is not None
    program = SceneProgram.load(prox / "scene_program.json")
    gs = GaussianSet.load_pt(prox / "splats.pt")
    views = load_masks(prox / "masks.npz")
    T = np.asarray(program.world_T_recon, dtype=np.float64)
    photos = fitting_photos(cap, read_manifest(prox), gs.meta, projection=ctx.cfg.get("projection", "auto"))
    if photos.split_record is not None:
        ctx.manifest_extra["view_split"] = photos.split_record
    cams_by_name = {c.name: c for c in photos.cameras}
    cams, images = [], {}
    for vm in views:
        c = cams_by_name.get(vm.name)
        if c is None:
            if photos.index is not None:
                raise ValueError("Mask outside the spherical training split")
            continue
        # the masks fix the image cap (garden's proxy ran at 1024 × 663 on 1297 × 840 frames; the old
        # manifest does not record it), so the image is capped to the label map's longer side
        max_side = ctx.cfg.get("max_image_side") or int(max(vm.labels.shape))
        c2, img, valid = photos.photo(c, max_side)
        same_support = valid is vm.valid if valid is None or vm.valid is None else np.array_equal(valid, vm.valid)
        if not same_support:
            raise ValueError(f"Segmentation validity mask disagrees with the capture for {c.name}")
        if (c2.w, c2.h) != (vm.labels.shape[1], vm.labels.shape[0]):
            log.warning("name_objects: view %s is %dx%d, its masks %dx%d", c.name, c2.w, c2.h, *vm.labels.shape[::-1])
        cams.append(c2.transformed(T) if not np.allclose(T, np.eye(4)) else c2)
        images[c.name] = img
    log.info("name_objects: %d objects, %d Gaussians, %d segmented views", len(program.objects), len(gs), len(cams))
    named, summary = run_naming(
        program, gs.means.numpy(), gs.object_ids.numpy(), views, cams, images, ctx.cfg, ctx.out, device=ctx.device()
    )
    named.save(ctx.out / "scene_program.json")
    save_json(ctx.out / "geometry.json", named.to_mundo_geometry())
    out: dict[str, Any] = {
        **summary,
        "n_views": len(cams),
        "program_sha": named.sha(),
        "source_program_sha": program.sha(),
    }
    out["complete"] = True
    return out


@stage("reloc_real")
def stage_reloc_real(ctx: StageContext) -> dict[str, Any]:
    """Re-localisation on real photos (S4 §6.7): recon's held-out frames, their COLMAP poses moved to the world
    frame, the proxy's splat as the map → ``real-reloc.json`` (``world2.real-reloc/1``). Writes no image."""
    import dataclasses

    from world2.eval import relocalize_real as rr
    from world2.eval.relocalize_real import RealRelocConfig, record_config, run_real_reloc
    from world2.kaggle.artifacts import input_roots
    from world2.proxy.program import SceneProgram
    from world2.recon.dataset import ColmapDataset
    from world2.recon.gaussians import GaussianSet
    from world2.recon.train import ReconConfig
    from world2.render import edit_clips as ec

    cap = ctx.input("capture")
    prox = ctx.input("proxy")
    assert cap is not None and prox is not None
    # Kaggle normally mounts the proxy and capture without a separate recon.
    # The spherical proxy preserves the producing split, including its effective resize.
    rec = ctx.input("recon", required=False)
    recon_manifest = read_manifest(rec) if rec is not None else None
    proxy_manifest = read_manifest(prox)
    proxy_split = (proxy_manifest or {}).get("view_split")
    if rec is None and proxy_split is not None:
        if not isinstance(proxy_split, dict) or not {"downscale", "val_every"} <= proxy_split.keys():
            raise ValueError("Incomplete panorama split in proxy manifest")
        val_every = proxy_split["val_every"]
        recon_set: dict[str, Any] = {
            "downscale": proxy_split["downscale"],
            "max_image_side": None,
            "source": "proxy panorama split",
        }
    else:
        recon_set, warnings = rr.effective_recon_settings(
            recon_manifest,
            load_stage_config("recon", ctx.scene),
            ReconConfig().model_dump(include=set(rr.RECON_KEYS)),
            proxy_manifest=proxy_manifest,
        )
        for w in warnings:
            log.warning("reloc_real: %s", w)
        val_every = ((recon_manifest or {}).get("config") or {}).get("val_every", 8)
    images = cap / "frames" / "images"
    ds_val = ColmapDataset(
        cap / "cameras.json",
        images,
        "val",
        downscale=recon_set["downscale"],
        max_image_side=recon_set["max_image_side"],
        val_every=val_every,
        projection=ctx.cfg.get("projection", "auto"),
    )
    if rec is not None:
        ds_val.require_reconstruction(recon_manifest)
    ds_val.require_reconstruction(proxy_manifest)
    if ds_val.split_record is not None:
        ctx.manifest_extra["view_split"] = ds_val.split_record
    n_held_out = len(ds_val)
    max_frames = int(ctx.cfg.get("max_frames", 40))
    excluded = ctx.cfg.get("exclude_evenly_spaced", 0)
    idx = rr.validation_indices(n_held_out, max_frames, exclude_evenly_spaced=excluded)
    program = SceneProgram.load(prox / "scene_program.json")
    T = np.asarray(program.world_T_recon, dtype=np.float64)
    gs = GaussianSet.load_pt(prox / "splats.pt")  # the whole splat in the world frame, with object ids
    ds_val.require_model(gs.meta)
    renderer = ctx.renderer()

    def render(cam: Any) -> RenderOutput:
        return renderer.render(gs, cam)

    validity: dict[str, np.ndarray] = {}
    frames: list[tuple[str, np.ndarray, Any]] = []
    for i in idx:
        item = ds_val[i]
        cam = item.camera.transformed(T) if not np.allclose(T, np.eye(4)) else item.camera
        frames.append((cam.name, item.image.numpy(), cam))
        if item.valid is not None:
            validity[cam.name] = item.valid.numpy()
    keys = {f.name for f in dataclasses.fields(RealRelocConfig)}
    rr_kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in ctx.cfg.items() if k in keys}
    rr_cfg = RealRelocConfig(**rr_kw)
    log.info("reloc_real: %d of %d held-out frames, renderer %s", len(frames), n_held_out, ec.renderer_kind(renderer))
    # Resume: the frames done by an earlier run of this stage (this folder, or an input root as
    # ``_seed_rollouts`` reads one) are taken from its checkpoint only under an equal progress key: the same
    # images, cameras, splat, program, effective settings and renderer (rr.progress_key). Any other checkpoint
    # is logged with why and left where it is; this run writes only its own progress file.
    progress_name = "real-reloc.progress.json"
    rend = {"kind": ec.renderer_kind(renderer), **rr.renderer_settings(renderer)}
    fingerprint = rr.input_fingerprint(frames, prox / "splats.pt", prox / "scene_program.json")
    settings = {
        "recon": {k: recon_set[k] for k in (*rr.RECON_KEYS, "source")},
        "max_frames": max_frames,
        "n_held_out": n_held_out,
        "frame_indices": idx,
    }
    if ds_val.split_record is not None:
        settings.update(ds_val.checkpoint_meta)
        fingerprint["valid_sha256"] = {name: rr.array_sha256(mask) for name, mask in validity.items()}
    key = rr.progress_key(ctx.scene, rend, record_config(rr_cfg), settings, fingerprint)
    done: dict[str, Any] = {}
    resume: dict[str, Any] = {"from": None, "n_cached": 0, "rejected": []}
    seen: set[Path] = set()
    for path in [ctx.out / progress_name] + [r / ctx.stage / ctx.scene / progress_name for r in input_roots(ctx.ws)]:
        if not path.is_file() or path.resolve() in seen:
            continue
        seen.add(path.resolve())
        cached, problem = rr.load_checkpoint(path, key)
        if problem is None:
            done = cached
            resume.update({"from": str(path), "n_cached": len(done)})
            log.info("reloc_real: resuming from %s (%d frames done)", path, len(done))
            break
        resume["rejected"].append({"path": str(path), "reason": problem})
        log.warning("reloc_real: %s not used: %s", path, problem)
    ctx.diagnostics["resume"] = resume

    def on_frame(checkpoint: dict[str, Any]) -> None:
        save_json(ctx.out / progress_name, {"key": key, "frames": checkpoint})

    result = run_real_reloc(
        frames,
        render,
        rr_cfg,
        should_stop=ctx.budget.should_stop,
        done=done,
        on_frame=on_frame,
        validity=validity if ds_val.view_split is not None else None,
    )
    if result["status"] == "partial":
        log.warning(
            "reloc_real: the time budget stopped the run after %d of %d frames; the record is partial (no median)",
            result["n_done"], result["n_frames"],
        )  # fmt: skip
    meta_path = cap / "frames" / "meta.json"
    clips = (load_json(meta_path).get("clips") if meta_path.exists() else None) or []
    clip_of = {n: c["name"] for c in clips for n in c.get("names", [])}
    out: dict[str, Any] = {
        **result,
        "scene": ctx.scene,
        "renderer": ec.renderer_kind(renderer),
        "n_held_out": n_held_out,
        "max_frames": max_frames,
        "exclude_evenly_spaced": excluded,
        # provenance (additive): what the record was made on; hashes and settings, no path and no pixel
        "frame_indices": idx,
        "renderer_settings": rr.renderer_settings(renderer),
        "recon_settings": recon_set,
        "input_fingerprint": fingerprint,
        # how the report reads the record (additive, outside the resume key): the step `within_one_step_share`
        # counts within, and the arms in the order the code ran them (a saved record sorts its keys)
        "one_step": {"position_m": rr.ONE_STEP_M, "rotation_deg": rr.ONE_STEP_DEG},
        "arm_order": list(rr.ARMS),
    }
    if clip_of:
        out["clips"] = {n: clip_of.get(n) for n in result["frames"]}
    save_json(ctx.out / "real-reloc.json", out)
    arms = result.get("arms") or {}
    ctx.diagnostics["controls"] = {
        name: {k: v for k, v in arms[name].items() if k != "per_frame"}
        for name in ("control_rendered", "control_no_offset")
        if name in arms
    }
    return {
        "median_position_m": result["median_position_m"],
        "median_rotation_deg": result["median_rotation_deg"],
        "n_frames": result["n_frames"],
        "n_done": result["n_done"],
        "complete": result["status"] != "partial",
    }


@stage("fetch_models")
def stage_fetch_models(ctx: StageContext) -> dict[str, Any]:
    """Snapshot model weights (HF + menagerie) into artifacts/fetch_models/<scene>/models for the
    world2-models dataset (CPU kernel; no GPU quota)."""
    from world2.common.paths import models_dir
    from world2.kaggle.bootstrap import snapshot_models, snapshot_torch_hub, snapshot_wan

    models = ctx.out / "models"
    # models already in the mounted world2-models dataset are not downloaded again: `make
    # kaggle-promote-models` merges this output over the dataset's current version (`--merge`)
    present = models_dir() if ctx.cfg.get("skip_present", True) else None
    status = snapshot_models(
        models,
        tuple(ctx.cfg.get("hf_models", ["facebook/vjepa2-vitl-fpc64-256", "facebook/sam2.1-hiera-small"])),
        present=present,
    )
    if ctx.cfg.get("torch_hub"):
        status.update(snapshot_torch_hub(models, [str(u) for u in ctx.cfg["torch_hub"]], present=present))
    wan = ctx.cfg.get("wan")
    if wan:
        status[str(wan.get("model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))] = snapshot_wan(
            models,
            model_id=str(wan.get("model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")),
            prompt=str(wan.get("prompt", "")),
            negative_prompt=str(wan.get("negative_prompt", "")),
            fp16=bool(wan.get("fp16", True)),
            max_sequence_length=int(wan.get("max_sequence_length", 512)),
            present=present,
            scratch=Path(wan["scratch"]) if wan.get("scratch") else None,
        )
    if present is not None and (present / "menagerie").is_dir():
        status["menagerie"] = f"present in {present}"
        return {"models": status, "complete": True}
    try:
        import mujoco_menagerie as mm  # type: ignore[import-not-found]

        os.environ["MENAGERIE_CACHE_DIR"] = str(models / "menagerie")
        for name in ctx.cfg.get("menagerie", ["unitree_go2"]):
            try:
                mm.load(name)
                status[f"menagerie:{name}"] = "ok"
            except Exception as e:  # pragma: no cover
                status[f"menagerie:{name}"] = f"failed: {e!r}"[:200]
    except Exception as e:  # pragma: no cover
        status["menagerie"] = f"failed: {e!r}"[:200]
    return {"models": status, "complete": True}


@stage("fetch_data")
def stage_fetch_data(ctx: StageContext) -> dict[str, Any]:
    from world2.kaggle.data import fetch_scene

    return fetch_scene(ctx.scene, ctx.out, ctx.cfg, ctx.budget)


# ---- edit (S3 §5.4–5.5, rulings 15–20, 16a, 16b, 26–28) --------------------------------------------------
EDIT_ORBIT_FILES = ("rgb.mp4", "seg.npz", "alpha.npz", "cameras.json", "rollout.npz")
EDIT_DRIVE_FILES = ("rgb.mp4", "seg.npz", "cameras.json", "rollout.npz")
EDIT_SOURCE_FILES = ("edits.json", "program_before.json", "program_after.json", "splats_after.pt", "splats_after.ply")


def edit_required(site: bool, compare: bool) -> list[str]:
    """Every §5.4 path of one edit except ``metrics.json``; a file with no edit site needs no clip (ruling 27)."""
    paths = [*EDIT_SOURCE_FILES, "scene.xml"]
    if not site:
        return paths
    for clip, names in (("orbit", EDIT_ORBIT_FILES), ("drive", EDIT_DRIVE_FILES)):
        paths += [f"{clip}/{side}/{n}" for side in ("before", "after") for n in names]
    return paths + (["compare.mp4"] if compare else [])


def _input_record(ctx: StageContext, stage: str) -> dict[str, Any] | None:
    """``{commit, finished, status, manifest_sha256}`` of an upstream already read through ``ctx.input``."""
    from world2.common.io import sha256_file

    path = next((r["path"] for r in ctx.inputs if r["stage"] == stage), None)
    if path is None:
        return None
    d = Path(path)
    m = read_manifest(d)
    if m is None or not (d / "manifest.json").is_file():
        return None
    return {
        "commit": m.get("commit"),
        "finished": m.get("finished"),
        "status": m.get("status"),
        "manifest_sha256": sha256_file(d / "manifest.json"),
    }


def _orbit_rollout(program: Any, cams: list[Any], fps: int) -> Any:
    """A static rollout for an orbit clip: constant poses, zero actions, one frame per camera."""
    from world2.sim.actions import Executor
    from world2.sim.rollout import Rollout

    n = len(cams)
    poses = np.asarray([[*o.pose.pos, *o.pose.quat] for o in program.objects], dtype=np.float32).reshape(-1, 7)
    robot = program.robots[0].pose if program.robots else None
    base = np.asarray([*robot.pos, *robot.quat] if robot else [0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    return Rollout(
        np.arange(n, dtype=np.float32) / fps,
        np.tile(poses[None], (n, 1, 1)),
        np.tile(base[None], (n, 1)),
        np.zeros((n, Executor.ACTION_DIM), dtype=np.float32),
        list(cams),
        [o.id for o in program.objects],
        [],
        {"fps": fps, "camera": "orbit", "program_sha": program.sha()},
    )


def _write_orbit(d: Path, program: Any, splats: Any, cams: list[Any], renderer: Any, fps: int) -> Any:
    from world2.common import io
    from world2.render import edit_clips as ec

    views = ec.render_views(program, splats, cams, renderer, background=np.array([0.9, 0.9, 0.9]))
    d.mkdir(parents=True, exist_ok=True)
    io.write_mp4(d / "rgb.mp4", list(views.rgb), fps)
    io.save_npz(d / "seg.npz", seg=views.seg)
    io.save_npz(d / "alpha.npz", alpha=views.alpha)
    _orbit_rollout(program, cams, fps).save(d)
    return views


def _drive_rollout(program: Any, route: list[np.ndarray], cam: Any, rcfg: Any, settle_s: float) -> Any:
    """The demo drive's rollout on the planner's grid (``world2.eval.edit_plan.drive_rollout``)."""
    return drive_rollout(program, route, cam, rcfg, settle_s)


_plan_drive = plan_drive  # one planning path (ruling R2-fix): ``world2.eval.edit_plan.plan_drive``


def _compare_frames(orbit: dict[str, Any], d: Path, label: str) -> list[np.ndarray]:
    """Ruling 26: before | after panels, orbit frames (after panel labelled) then drive frames."""
    import cv2

    from world2.common import io

    frames: list[np.ndarray] = []
    if orbit.get("before") is not None and len(orbit["before"].rgb):
        for b, a in zip(orbit["before"].rgb, orbit["after"].rgb, strict=True):
            a8 = np.ascontiguousarray(io.to_uint8(a))
            h = a8.shape[0]
            scale = max(0.2, h / 400)
            cv2.putText(a8, label, (2, max(8, int(12 * scale * 2))), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1)
            frames.append(np.concatenate([io.to_uint8(b), a8], axis=1))
    rb, ra = d / "drive" / "before" / "rgb.mp4", d / "drive" / "after" / "rgb.mp4"
    if rb.exists() and ra.exists():
        for b, a in zip(io.read_mp4(rb), io.read_mp4(ra), strict=False):
            frames.append(np.concatenate([b, a], axis=1))
    return frames


def _edit_gates(m: dict[str, Any]) -> dict[str, Any]:
    """Ruling 28: the four-gate block plus the sorted list of every check whose value is null."""
    loc, settle = m["locality_psnr_db"], m["settle"]
    gates: dict[str, Any] = {
        "source_unchanged": m["source_unchanged"],
        "locality_psnr_min_db": None if loc is None else loc["min"],
        "settle_penetration_m": None if settle is None or not settle["gate_applies"] else settle["max_penetration_m"],
        "determinism": None if m["determinism"] is None else m["determinism"]["pass"],
    }
    checks = {
        **{k: v for k, v in gates.items() if k != "source_unchanged"},
        "residue_ratio": m["residue_ratio"]["max"] if m["residue_ratio"]["measurable"] else None,
        "hole_fraction": m["hole_fraction"],
        "order_check_psnr_db": m["order_check_psnr_db"],
    }
    gates["not_measured"] = sorted(k for k, v in checks.items() if v is None)
    return gates


def _carried_index(stage_dir: Path, replacing: str | None) -> dict[str, Any]:
    """The last edit index (``latest_metrics``), to carry on: every edit it names, but ``replacing``, must still hold
    the metrics its entry copied. Otherwise the run stops before it writes anything, naming the index and the edit
    to run again; the index stays where it is."""
    import json

    prev = latest_metrics(stage_dir)
    if prev is None:
        return {}
    old: dict[str, Any] = load_json(prev)
    for name, entry in (old.get("edits") or {}).items():
        if name == replacing:
            continue
        p = stage_dir / str(entry.get("path", f"{name}/metrics.json"))
        m = load_json(p) if p.is_file() else None
        if m is None or any(
            json.dumps(m.get(k), sort_keys=True) != json.dumps(entry.get(k), sort_keys=True)
            for k in ("complete", "source_unchanged", "gates")
        ):
            raise ValueError(
                f"the last edit index, {prev}, names edit {name!r}, whose {p} "
                f"{'is missing' if m is None else 'no longer holds what the index copied'}; run edit {name!r} again "
                "to mend it (the index stays where it is)"
            )
    return old


@stage("edit")
def stage_edit(ctx: StageContext) -> dict[str, Any]:
    """One edit file on the proxy world: edited program and splat, paired clips, metrics, gates (S3 §5.4–5.5).

    Per-edit outputs go to ``<stage dir>/<edits.name>/``; ``metrics.json`` there is written last. The returned
    dict is the stage index (ruling 20), which ``run`` writes as the stage ``metrics.json``.
    """
    import shutil
    import tempfile

    import torch

    from world2.common import io
    from world2.common.paths import repo_root
    from world2.eval import edit_metrics as em
    from world2.eval import edit_plan as eplan
    from world2.proxy.compile_mjcf import compile_mjcf
    from world2.proxy.edit import EditFile, apply_edits, edited_ids, placement_report
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.render import edit_clips as ec
    from world2.render.compositor import SceneAssets, render_rollout
    from world2.render.edit import edit_splats
    from world2.sim.world import World

    cfg = ctx.cfg
    if bool(cfg.get("scan", False)):
        return _edit_scan(ctx)
    # 1. source ----------------------------------------------------------------------------------
    prox = ctx.input("proxy")
    assert prox is not None
    src_program, src_splats = prox / "scene_program.json", prox / "splats.pt"
    sha_before = {"program": io.sha256_file(src_program), "splats": io.sha256_file(src_splats)}
    inputs = {"proxy": _input_record(ctx, "proxy")}
    before = SceneProgram.load(src_program)
    splats = GaussianSet.load_pt(src_splats)
    if cfg.get("edits") is None:
        raise ValueError("edit: the config key `edits` (path of the edit file) is required")
    edits_path = Path(str(cfg["edits"]))
    if not edits_path.is_absolute():
        edits_path = repo_root() / edits_path
    critic_on = bool(cfg.get("critic_enabled", False))
    critic_pre = _critic_inputs(ctx, before) if critic_on else None  # before any edit output (minor 2)
    # 2.–3. apply, edit the splat, placement -----------------------------------------------------
    edits = EditFile.load(edits_path)
    old = _carried_index(ctx.out, edits.name)  # the index this run carries on, checked before it writes anything
    after = apply_edits(before, edits)
    splats_after, report = edit_splats(splats, before, after)
    ids = edited_ids(before, after)
    placement = placement_report(after, [*ids["moved"], *ids["created"]])
    # 4. edit files ------------------------------------------------------------------------------
    d = ctx.out / edits.name
    if d.is_symlink():
        raise ValueError(f"edit: refusing to replace a linked edit folder {d}")
    if d.exists():  # stale outputs of an earlier run of this name never count as present ...
        critic = d / "critic"
        keep_critic = critic_on and (critic.is_symlink() or critic.exists())
        if keep_critic:
            from world2.eval.edit_critic import reset_run

            reset_run(critic)  # also when this edit ends before run_pairs
        for p in d.iterdir():
            if not p.is_symlink() and p.is_dir():
                if keep_critic and p.samefile(critic):
                    continue  # the pairs resume one by one; the folder may be listed with another spelling
                shutil.rmtree(p)
            else:
                p.unlink()
    d.mkdir(parents=True, exist_ok=True)
    edits.save(d / "edits.json")
    before.save(d / "program_before.json")
    after.save(d / "program_after.json")
    splats_after.save_pt(d / "splats_after.pt")
    splats_after.save_ply(d / "splats_after.ply")
    robot = after.robots[0] if after.robots else None
    (d / "scene.xml").write_text(compile_mjcf(after, robot), encoding="utf-8")

    renderer = ctx.renderer()
    fps, settle_s = int(cfg.get("fps", 12)), float(cfg.get("settle_s", 2.0))
    ccfg = eplan.clip_config(cfg)
    reasons: list[str] = []
    m: dict[str, Any] = {
        "schema": "world2.edit-metrics/1",
        "locality_psnr_db": None,
        "hole_fraction": None,
        "residue_ratio": em.residue_ratio(
            splats,
            splats_after,
            before,
            [*ids["moved"], *ids["removed"]],
            threshold=float(cfg.get("residue_warn", 0.1)),
        ),
        "placement": placement,
        "settle": None,
        "determinism": None,
        "order_check_psnr_db": None,
        "ops": report["ops"],
        "transient": report["transient"],
        "site": None,
        "clips": None,
        "clips_skipped_reason": None,
        "drive": None,
        "edit": {
            "name": edits.name,
            "edits_sha": edits.sha(),
            "base_program_sha": edits.base_program_sha,
            "program_after_sha": after.sha(),
        },
        "inputs": inputs,
        "renderer": ec.renderer_kind(renderer),
        "device": ec.renderer_device(renderer),
        "critic": None,
        "planning": None,
    }
    # 5.-6. site and orbit (the planning path, ruling R2-fix) -----------------------------------
    op = eplan.plan_orbit(before, after, ccfg)
    site = op.site
    stopped = False
    orbit: dict[str, Any] = {}
    cams: list[Any] = []
    if site is None:
        m["clips_skipped_reason"] = "no_edit_site"
    else:
        radius, height, cams = op.radius, op.height, op.cams
        m["site"], m["clips"] = site, op.clips
        if op.too_few:
            reasons.append("orbit_too_few_views")
        if cams:
            orbit["before"] = _write_orbit(d / "orbit" / "before", before, splats, cams, renderer, fps)
            orbit["after"] = _write_orbit(d / "orbit" / "after", after, splats_after, cams, renderer, fps)
        stopped = ctx.budget.should_stop()
        # 7. drive ------------------------------------------------------------------------------
        drive: dict[str, Any] | None = None
        rcfg = eplan.demo_rollout_config(ccfg, settle_s)
        if not stopped:
            sites = ec.drive_sites(before, after)
            reason, m["drive"], drive = _plan_drive(before, after, sites, radius, height, ccfg, rcfg, settle_s)
            if reason is not None:
                reasons.append(reason)
            if drive is not None:
                spacing = float(splats.meta.get("spacing", 0.1))
                dev = getattr(renderer, "device", "cpu")
                for side, prog, spl in (("before", before, splats), ("after", after, splats_after)):
                    out = d / "drive" / side
                    drive[side].save(out)
                    assets = SceneAssets.from_program(prog, spl, spacing=spacing).to(dev)
                    render_rollout(drive[side], assets, renderer, out, modes=("rgb", "seg"))
                cb = (d / "drive" / "before" / "cameras.json").read_bytes()
                assert cb == (d / "drive" / "after" / "cameras.json").read_bytes(), "drive cameras differ"
            stopped = ctx.budget.should_stop()
        # 8. metrics ----------------------------------------------------------------------------
        if not stopped and cams:
            spacing = float(splats.meta.get("spacing", 0.1))
            mb = ec.proxy_masks(before, ids, cams, renderer, spacing)
            ma = ec.proxy_masks(after, ids, cams, renderer, spacing)
            masks = em.dilate(mb | ma, float(cfg.get("dilate_frac", em.DILATE_FRAC)))
            m["locality_psnr_db"] = em.locality_psnr(
                orbit["before"].rgb,
                orbit["after"].rgb,
                masks,
                threshold_db=float(cfg.get("locality_min_db", em.LOCALITY_MIN_DB)),
            )
            m["hole_fraction"] = em.hole_fraction(mb, orbit["after"].alpha)
            have = {int(i) for i in torch.unique(splats.object_ids).tolist()}
            first = next((i for i in sorted({*ids["moved"], *ids["removed"]}) if i in have), None)
            if first is not None:
                m["order_check_psnr_db"] = em.order_check_psnr_db(splats, first, cams, renderer)
            stopped = ctx.budget.should_stop()
        # 9. settle (a copy of the edited world; ruling 17) ---------------------------------------
        if not stopped:
            rep = World.from_program(after).settle(settle_s)
            applies = bool(placement["possible"])
            gate_m = float(cfg.get("settle_gate_m", 0.02))
            m["settle"] = {
                "max_penetration_m": float(rep.max_penetration),
                "max_displacement_m": float(max(rep.moved.values(), default=0.0)),
                "moved": {str(k): float(v) for k, v in sorted(rep.moved.items())},
                "gate_applies": applies,
                "pass": bool(rep.max_penetration <= gate_m) if applies else None,
            }
            stopped = ctx.budget.should_stop()
        # 10. determinism -----------------------------------------------------------------------
        if not stopped and drive is not None:
            with tempfile.TemporaryDirectory() as tmp:
                again = _drive_rollout(after, drive["routes"]["after"], drive["cam"], rcfg, settle_s).save(tmp)
                s1 = io.sha256_file(d / "drive" / "after" / "rollout.npz")
                s2 = io.sha256_file(again / "rollout.npz")
            m["determinism"] = {"sha_1": s1, "sha_2": s2, "pass": s1 == s2}
            stopped = ctx.budget.should_stop()
        # 11. compare.mp4 -----------------------------------------------------------------------
        if not stopped and bool(cfg.get("compare", True)):
            loc = m["locality_psnr_db"]
            hole = m["hole_fraction"]
            label = f"hole {'-' if hole is None else f'{hole:.3f}'} loc " + (
                "-" if loc is None or loc["min"] is None else f"{loc['min']:.1f}"
            )
            frames = _compare_frames(orbit, d, label)
            if frames:
                io.write_mp4(d / "compare.mp4", frames, fps)
        # 13. critic pairs (S3 §5.6, Task 6; off by default) ------------------------------------------
        if not stopped and critic_pre is not None:
            # ruling R2-fix 6: the edit's metrics are on disk before the critic starts (critic null, and
            # `critic_pending` in incomplete_reason so a crash inside the critic never reads as complete)
            early = [*reasons, "critic_pending"]
            _finalise_edit(m, d, early, sha_before, (src_program, src_splats), site is not None, cfg)
            m["critic"] = _edit_critic(ctx, before, splats, renderer, d / "critic", inputs, critic_pre)
            stopped = bool(m["critic"].pop("stopped"))
        if stopped:
            reasons.append("time_budget")
    # 12., 14. source check and finalise (ruling 19) ----------------------------------------------
    _finalise_edit(m, d, reasons, sha_before, (src_program, src_splats), site is not None, cfg)
    # 15. the stage index (ruling 20) -----------------------------------------------------------
    index_edits = dict(old.get("edits", {}))
    index_edits[edits.name] = {
        "complete": m["complete"],
        "source_unchanged": m["source_unchanged"],
        "gates": m["gates"],
        "path": f"{edits.name}/metrics.json",
    }
    names = sorted(index_edits)
    index: dict[str, Any] = {
        "schema": "world2.edit-index/1",
        "edits": index_edits,
        "n_edits": len(names),
        "edit_names": ",".join(names),
        "last_edit": edits.name,
        # `last_run` names the run the top-level complete/renderer/device/inputs describe; `gates_of` the edit the
        # top-level `gates` copy. The register reads `edits.demo.gates`, never this copy (final review I1)
        "last_run": f"edit:{edits.name}",
        "complete": m["complete"],
        "renderer": m["renderer"],
        "device": m["device"],
        "inputs": inputs,
        "gates": m["gates"],
        "gates_of": edits.name,
    }
    if "scan" in old:
        index["scan"] = old["scan"]
    return index


def _finalise_edit(
    m: dict[str, Any],
    d: Path,
    reasons: list[str],
    sha_before: dict[str, str],
    src: tuple[Path, Path],
    has_site: bool,
    cfg: dict[str, Any],
) -> None:
    """Source check, required files, completeness and gates into ``m``; writes ``d/metrics.json`` (ruling 19)."""
    from world2.common import io

    sha_after = {"program": io.sha256_file(src[0]), "splats": io.sha256_file(src[1])}
    m["source_unchanged"] = sha_before == sha_after
    required = edit_required(has_site, bool(cfg.get("compare", True)))
    reasons += [f"missing:{p}" for p in required if not (d / p).exists()]
    m["complete"] = not reasons
    m["incomplete_reason"] = reasons
    m["gates"] = _edit_gates(m)
    io.save_json(d / "metrics.json", m)
    if not (d / "metrics.json").is_file():
        raise RuntimeError(f"edit: {d / 'metrics.json'} was not written")


def _critic_encoding(features: Path) -> tuple[dict[str, Any], str | None]:
    """Read the training encoder once, before replacing an edit. A refused rerun leaves its requested
    configuration beside the earlier latents. Even a finished manifest can arrive separately from those files.
    Keep the resolved class for the check when the critic actually loads the encoder.
    """
    from world2.eval.relocalize_real import key_differences
    from world2.jepa.features import read_record
    from world2.kaggle.artifacts import FINISHED

    manifest = read_manifest(features) or {}
    if manifest.get("status") not in FINISHED:
        raise ValueError(f"edit: jepa_features at {features} has status {manifest.get('status')!r}. Finish it first.")
    cfg = manifest.get("config")
    if not isinstance(cfg, dict):
        raise ValueError(f"edit: jepa_features at {features} has no encoder configuration")
    kind, kw = str(cfg.get("encoder", "auto")), dict(cfg.get("encoder_kwargs") or {})
    clip_len = int(cfg.get("clip_len", 16))
    cls = manifest.get("metrics", {}).get("encoder")
    legacy: Path | None = None
    recorded = False
    for path in sorted((features / "latents").glob("*.npz")):
        rec = read_record(path, "edit: jepa_features")
        if rec is None:
            legacy = path
            continue
        recorded = True
        if cls is None:
            cls = rec["encoder"]["class"]
        expected = {"kind": kind, "kwargs": kw, "class": cls}
        diffs = key_differences(rec["encoder"], expected, "encoder")
        if rec["clip_len"] != clip_len:
            diffs.append("clip_len")
        if diffs:
            raise ValueError(f"edit: jepa_features configuration disagrees with {path.name} ({', '.join(diffs)})")
    if recorded and legacy is not None:
        raise ValueError(f"edit: jepa_features mixes recorded and legacy latents ({legacy.name} has no source record)")
    return {"encoder": kind, "encoder_kwargs": kw, "clip_len": clip_len}, cls


def _critic_inputs(ctx: StageContext, program: Any) -> dict[str, Any]:
    """The critic's upstreams and its object list, checked before the edit writes anything (S3 §5.6).

    Raises ``ValueError`` on a missing ``rollouts``, ``jepa_features`` or ``jepa_train``, on a rollouts manifest
    whose config differs from its generation, on unfinished or inconsistent features (``_critic_encoding``), on a
    ``critic_ranked`` sidecar that is missing, has the wrong schema or was made on another program, and on a
    ``critic_objects_ids`` entry that is not an object of ``program``. The object source is ``config``
    (``critic_objects_ids``: the list as given, not filtered), else ``ranked_file`` (the sidecar), else ``scan``
    (this stage's ``scan.json``), else ``fallback``."""
    from world2.common.paths import repo_root
    from world2.eval.edit_critic import config_object_ids
    from world2.eval.edit_pick import load_ranked
    from world2.eval.edit_plan import rollouts_config_from_manifest

    ups: dict[str, Path] = {}
    for name in ("rollouts", "jepa_features", "jepa_train"):
        p = ctx.input(name, required=False)
        if p is None:
            raise ValueError(f"edit: critic_enabled needs the upstream {name}; run that stage first")
        ups[name] = p
    pre: dict[str, Any] = {
        "ups": ups,
        "rollouts_config": rollouts_config_from_manifest(ups["rollouts"]),
        "scan": None,
        "objects_source": "fallback",
        "scan_sha256": None,
        "objects_ids": None,
    }
    pre["encoder_config"], pre["encoder_class"] = _critic_encoding(ups["jepa_features"])
    ids = ctx.cfg.get("critic_objects_ids")
    if ids is not None:
        pre.update(objects_source="config", objects_ids=config_object_ids(program, ids))
    elif ctx.cfg.get("critic_ranked") is not None:
        side = Path(str(ctx.cfg["critic_ranked"]))
        if not side.is_absolute():
            side = repo_root() / side
        rec = load_ranked(side, program.sha())
        pre.update(scan={"ranked": rec["ranked"]}, objects_source="ranked_file", scan_sha256=rec.get("scan_sha256"))
    elif (ctx.out / "scan.json").is_file():
        pre.update(scan=load_json(ctx.out / "scan.json"), objects_source="scan")
    return pre


def _edit_critic(
    ctx: StageContext,
    program: Any,
    splats: Any,
    renderer: Any,
    out_dir: Path,
    inputs: dict[str, Any],
    pre: dict[str, Any],
) -> dict[str, Any]:
    """The critic pairs of S3 §5.6 on the unedited program: rollouts config, encoder and predictor from upstream."""
    from world2.eval.edit_critic import run_pairs
    from world2.eval.edit_plan import rollouts_config_sha256
    from world2.jepa.encoder import get_encoder
    from world2.jepa.train import load_predictor

    ups: dict[str, Path] = pre["ups"]
    for name in ups:
        inputs[name] = _input_record(ctx, name)
    ro_cfg: dict[str, Any] = pre["rollouts_config"]
    enc_conf = pre["encoder_config"]
    enc = get_encoder(enc_conf["encoder"], **enc_conf["encoder_kwargs"])
    if pre["encoder_class"] is not None and type(enc).__name__ != pre["encoder_class"]:
        raise ValueError(
            f"edit: jepa_features used encoder class {pre['encoder_class']}, but the critic loaded {type(enc).__name__}"
        )
    pred = ups["jepa_train"] / "predictor.pt"
    model, ck = load_predictor(pred, ctx.device())
    pcfg = {
        **ctx.cfg,
        "scan": pre["scan"],
        "objects_source": pre["objects_source"],
        "scan_sha256": pre["scan_sha256"],
        "objects_ids": pre.get("objects_ids"),
        "predictor_path": str(pred),
        "encoder_config": enc_conf,
        "clip_len": enc_conf["clip_len"],
        "device": _encoder_device(ctx, enc),
    }
    res = run_pairs(program, splats, renderer, model, ck, enc, ro_cfg, out_dir, pcfg, ctx.budget)
    return {**res, "rollouts_config_sha256": rollouts_config_sha256(ro_cfg)}


SCAN_RINGS_M = (0.5, 0.75, 1.0, 1.25)
SCAN_ANGLES = 16  # 22.5° apart


def scan_offsets(n: int) -> list[tuple[float, float]]:
    """The first ``n`` (dx, dy) placement candidates: rings 0.5…1.25 m, inner ring first, 16 angles each."""
    import math

    if not 1 <= n <= len(SCAN_RINGS_M) * SCAN_ANGLES:
        raise ValueError(f"edit: scan_candidates must be in 1..{len(SCAN_RINGS_M) * SCAN_ANGLES}, got {n}")
    out = [
        (r * math.cos(2 * math.pi * k / SCAN_ANGLES), r * math.sin(2 * math.pi * k / SCAN_ANGLES))
        for r in SCAN_RINGS_M
        for k in range(SCAN_ANGLES)
    ]
    return out[:n]


def _edit_scan(ctx: StageContext) -> dict[str, Any]:
    """Scan mode (S3 §5.4, Task 5): a trial remove per object, ranked by locality; writes ``scan.json`` only.

    The returned index carries the earlier one forward (``edits`` unchanged) with the scan summary under ``scan``;
    its top-level ``complete`` is this scan's own, so a failed scan is never ``done``, and ``last_run`` reads
    ``scan``. The top-level ``gates`` and ``gates_of`` (the edit they copy) are left as they were.
    """
    import torch

    from world2.common import io
    from world2.eval import edit_metrics as em
    from world2.proxy.edit import EditFile, apply_edits, edited_ids, placement_report
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.render import edit as redit
    from world2.render import edit_clips as ec

    cfg = ctx.cfg
    old = _carried_index(ctx.out, None)  # the index this scan carries on, checked before it writes anything
    prox = ctx.input("proxy")
    assert prox is not None
    inputs = {"proxy": _input_record(ctx, "proxy")}
    program = SceneProgram.load(prox / "scene_program.json")
    splats = GaussianSet.load_pt(prox / "splats.pt")
    renderer = ctx.renderer()
    ccfg = ec.ClipConfig(
        orbit_views=int(cfg.get("scan_views", 8)),
        image_w=int(cfg.get("scan_w", 128)),
        image_h=int(cfg.get("scan_h", 96)),
        fov_x_deg=float(cfg.get("fov_x_deg", 70.0)),
        seed=int(cfg.get("seed", 0)),
    )
    n_cand = int(cfg.get("scan_candidates", 64))
    offsets = scan_offsets(n_cand)
    threshold = float(cfg.get("locality_min_db", em.LOCALITY_MIN_DB))
    dilate_frac = float(cfg.get("dilate_frac", em.DILATE_FRAC))
    spacing = float(splats.meta.get("spacing", 0.1))
    bg = np.full(3, 0.9, dtype=np.float32)
    counts = {int(i): int((splats.object_ids == i).sum()) for i in torch.unique(splats.object_ids).tolist()}
    reasons: list[str] = []
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    scan_cams: dict[int, list[Any]] = {}
    longest = 0.0
    for obj in sorted(program.objects, key=lambda o: o.id):
        if ctx.budget.should_stop() or ctx.budget.remaining() < longest:
            reasons.append("time_budget")
            break
        t0 = time.time()
        oid, n = obj.id, counts.get(obj.id, 0)
        row: dict[str, Any] = {
            "id": oid,
            "name": obj.name,
            "cls": obj.cls,
            "n_gaussians": n,
            "locality_min_db": None,
            "residue": None,
            "evaluable": False,
            "reason": None,
            "move_target": None,
            "candidates_searched": 0,
        }
        rows.append(row)
        if n == 0:  # never a trial remove: edit_splats raises for an object without Gaussians
            row["reason"] = "no_gaussians"
            skipped.append({"id": oid, "reason": "no_gaussians"})
            continue
        raw = {"schema": "world2.edits/1", "scene": program.name, "name": f"scan-{oid}"}
        sha = program.sha()
        trial = EditFile.model_validate({**raw, "base_program_sha": sha, "ops": [{"op": "remove", "id": oid}]})
        after = apply_edits(program, trial)
        splats_after, _ = redit.edit_splats(splats, program, after)
        ids = edited_ids(program, after)
        centre, radius, height = ec.edit_site(program, after, ids, ccfg)
        cams, _ = ec.orbit_cameras(program, after, centre, radius, height, ccfg)
        loc = None
        if cams:
            rb = ec.render_views(program, splats, cams, renderer, background=bg).rgb
            ra = ec.render_views(after, splats_after, cams, renderer, background=bg).rgb
            masks = ec.proxy_masks(program, ids, cams, renderer, spacing) | ec.proxy_masks(
                after, ids, cams, renderer, spacing
            )
            loc = em.locality_psnr(rb, ra, em.dilate(masks, dilate_frac), threshold_db=threshold)["min"]
        res = em.residue_ratio(splats, splats_after, program, [oid], threshold=float(cfg.get("residue_warn", 0.1)))
        row["locality_min_db"], row["residue"] = loc, res["max"]
        row["evaluable"] = loc is not None
        if loc is None:
            row["reason"] = "no_views"
        else:
            scan_cams[oid] = cams
            if obj.mobility != "articulated":  # a move of an articulated object is an EditError
                x, y, z = obj.pose.pos
                for k, (dx, dy) in enumerate(offsets, start=1):
                    row["candidates_searched"] = k
                    target = [float(x + dx), float(y + dy), float(z)]
                    op = {"op": "move", "id": oid, "to": {"pos": target}}
                    move = EditFile.model_validate({**raw, "base_program_sha": sha, "ops": [op]})
                    if placement_report(apply_edits(program, move), [oid])["possible"]:
                        row["move_target"] = target
                        break
        longest = max(longest, time.time() - t0)
    evaluable = [r for r in rows if r["evaluable"]]
    ranked = [
        r["id"]
        for r in sorted(
            evaluable, key=lambda r: (-r["locality_min_db"], r["residue"] is None, r["residue"] or 0.0, r["id"])
        )
    ]
    n_pass = sum(1 for r in evaluable if r["locality_min_db"] >= threshold)
    if not evaluable:
        reasons.append("scan_no_evaluable")
    top = next(r for r in rows if r["id"] == ranked[0]) if ranked else None
    missing = sorted(o.id for o in program.objects if counts.get(o.id, 0) == 0)
    order_check = None
    if top is not None:
        order_check = em.order_check_psnr_db(splats, top["id"], scan_cams[top["id"]], renderer)
    scan: dict[str, Any] = {
        "objects": rows,
        "ranked": ranked,
        "n_evaluable": len(evaluable),
        "n_pass": n_pass,
        "pass_rate": n_pass / len(evaluable) if evaluable else None,
        "demo_ready": len(evaluable) >= 2 and top is not None and top["move_target"] is not None,
        "missing": missing,
        "zero_gaussians": missing,
        "skipped": skipped,
        "order_check_psnr_db": order_check,
        "order_check_id": None if top is None else top["id"],
        "candidates_per_object": n_cand,
        "complete": not reasons,
        "incomplete_reason": reasons,
        "renderer": ec.renderer_kind(renderer),
        "device": ec.renderer_device(renderer),
    }
    io.save_json(ctx.out / "scan.json", scan)
    index: dict[str, Any] = dict(old) or {"schema": "world2.edit-index/1", "edits": {}, "n_edits": 0, "edit_names": ""}
    index.pop("seconds", None)
    index.setdefault("edits", {})
    index["inputs"] = inputs
    index["scan"] = {k: scan[k] for k in ("n_evaluable", "n_pass", "pass_rate", "demo_ready", "complete")}
    index["scan"].update(renderer=scan["renderer"], device=scan["device"])
    index.update(complete=scan["complete"], renderer=scan["renderer"], device=scan["device"], last_run="scan")
    return index


SHARDED = ("rollouts", "jepa_features")  # the stages whose run splits into one child per GPU (`_launch_shards`)
SHARD_CHILD = "shard_child"  # the config key `_launch_shards` sets, and only it: this run is one part of a parent's


@contextmanager
def _sole_run(stage_dir: Path, what: str) -> Iterator[int | None]:
    """Hold ``stage_dir`` for one run: a second run into it stops before it moves or writes anything. Gives the
    locked descriptor, which ``_launch_shards`` passes to each shard child: the lock belongs to the open file, so it
    holds until the run and every child have closed it, and a child that outlives its parent keeps the folder held.
    It is never unlocked by hand (``LOCK_UN`` would free it for the children too). A folder that cannot be opened or
    takes no lock gives None and runs with a warning, and one run at a time is then the operator's to keep."""
    import fcntl

    def unlocked(e: OSError) -> None:
        log.warning("%s takes no lock (%r): nothing stops a second run of %s; run one at a time", stage_dir, e, what)

    try:
        fd = os.open(stage_dir, os.O_RDONLY)
    except OSError as e:
        unlocked(e)
        fd = None
    if fd is None:
        yield None
        return
    try:
        held: int | None = fd
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another run of {what} holds {stage_dir}; this run moved and wrote nothing") from None
        except OSError as e:
            unlocked(e)
            held = None
        yield held
    finally:
        os.close(fd)  # the run's own hold ends here; a shard child still running holds the lock until it exits


def run(stage_name: str, scene: str, cfg: dict[str, Any], ws: Workspace, budget: TimeBudget) -> dict[str, Any]:
    return _execute_stage(StageContext(stage_name, scene, cfg, ws, budget))


def _execute_stage(ctx: StageContext, *, manifest_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """One run of a stage into ``artifacts/<stage>/<scene>/``, holding the folder (``_sole_run``). The record a run
    before it left there moves to ``_history/<n>`` first (``preserve_record``), so this run's manifest never stands
    beside another run's metrics.json; a done or partial manifest records the sha256 of the metrics.json written
    beside it. A shard child (a stage in ``SHARDED`` whose config reads ``shard_child`` true, which only
    ``_launch_shards`` sets) is one part of its parent's run: it writes its part and no record, and takes no lock,
    since it holds its parent's. Any other run, ``n_shards`` given or not, is recorded and locked."""
    fn = REGISTRY[ctx.stage]
    if ctx.stage in SHARDED and ctx.cfg.get(SHARD_CHILD) is True:
        return fn(ctx)
    with _sole_run(ctx.out, f"{ctx.stage}/{ctx.scene}") as ctx.lock_fd:
        return _recorded_run(ctx, fn, manifest_config)


def _recorded_run(ctx: StageContext, fn: StageFn, manifest_config: dict[str, Any] | None) -> dict[str, Any]:
    from world2.common.io import finite_report, sha256_file
    from world2.kaggle.artifacts import (
        build_manifest,
        finished_status,
        manifest_scalars,
        preserve_record,
        write_manifest,
    )

    stage_name, scene = ctx.stage, ctx.scene
    cfg = ctx.cfg if manifest_config is None else manifest_config
    started = time.time()
    if (kept := preserve_record(ctx.out)) is not None:
        log.info("stage %s/%s: the record of the run before is kept in %s", stage_name, scene, kept)
    write_manifest(ctx.out, stage_name, scene, "running", cfg, [])
    try:
        metrics = fn(ctx)
        status = finished_status(metrics)
        metrics["seconds"] = time.time() - started
        spherical = "spherical_capture_sha256" in ctx.manifest_extra or metrics.get("projection") == "equirectangular"
        if spherical:
            # A metrics-only download must retain the same privacy route as its parent capture.
            metrics["projection"] = "equirectangular"
        save_json(ctx.out / "metrics.json", metrics)
        if spherical and stage_name == "rollouts" and status == "done":
            from world2.eval.s6 import rollout_sources

            ctx.diagnostics["replay_sources"] = rollout_sources(ctx.out)
        manifest = build_manifest(
            stage_name,
            scene,
            status,
            cfg,
            ctx.inputs,
            manifest_scalars(metrics),
            extra=ctx.manifest_extra,
            diagnostics=ctx.diagnostics,
            metrics_sha256=sha256_file(ctx.out / "metrics.json"),
        )
        if spherical:
            # Raw metrics can contain an undefined AUROC (ADR-043). Preserve its path in the strict receipt.
            manifest = finite_report(manifest)
        if stage_name == "eval" and "installation" in ctx.diagnostics:
            from world2.eval.s6 import write_installation

            write_installation(ctx.out, ctx.inputs, manifest)
        save_json(ctx.out / "manifest.json", manifest)
    except Exception as e:
        if stage_name == "eval":
            for name in ("installation.md", "installation.json"):
                (ctx.out / name).unlink(missing_ok=True)
        write_manifest(
            ctx.out,
            stage_name,
            scene,
            "failed",
            cfg,
            ctx.inputs,
            {"error": repr(e) if manifest_config is None else type(e).__name__},
            extra=ctx.manifest_extra,
            diagnostics=ctx.diagnostics,
        )
        raise
    log.info("stage %s/%s %s in %.1fs", stage_name, scene, status, metrics["seconds"])
    return metrics


def load_stage_config(
    stage_name: str, scene: str, overrides: list[str] | None = None, configs_root: Path | None = None
) -> dict[str, Any]:
    """configs/<stage>.yaml ← configs/scene/<scene>.yaml[stage] ← CLI overrides."""
    from world2.common.config import apply_overrides, load_yaml
    from world2.common.paths import configs_dir

    root = configs_root or configs_dir()
    cfg: dict[str, Any] = {}
    p = root / f"{stage_name}.yaml"
    if p.exists():
        cfg.update(load_yaml(p))
    # Hold the generic S4 height aside until scene values and explicit overrides have been applied.
    # A mounted capture or a CLI-selected source may be spherical even with no local scene file.
    prior = cfg.pop("camera_height_m", None) if stage_name == "proxy" else None
    s = root / "scene" / f"{scene}.yaml"
    if s.exists():
        scene_cfg = load_yaml(s)
        if stage_name in ("proxy", "eval"):
            source = (scene_cfg.get("capture") or {}).get("source") or {}
            provenance = source.get("provenance") or {}
            if "equirectangular" in (source.get("projection"), provenance.get("projection")):
                prior = None
                if stage_name == "eval":
                    cfg.setdefault("scale_check", {})
        cfg.update(scene_cfg.get(stage_name, {}))
        cfg.setdefault("scene_meta", {k: v for k, v in scene_cfg.items() if k not in REGISTRY})
    cfg = apply_overrides(cfg, overrides)
    if prior is not None and "camera_height_m" not in cfg:
        cfg.update(camera_height_m=prior, camera_height_source="default")
    return cfg


__all__ = ["REGISTRY", "StageContext", "load_json", "load_stage_config", "rehearse_capture", "run"]
