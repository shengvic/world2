"""pycolmap pipeline: SIFT features → matching → incremental mapping → SparseModel + cameras.json."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from world2.capture.sparse_model import SparseModel, read_pycolmap_reconstruction
from world2.common.io import save_json
from world2.common.log import get_logger

if TYPE_CHECKING:
    from world2.capture.views import ViewIndex

log = get_logger("world2.capture")

MAPPER_MAX_MODEL_OVERLAP = 100_000  # COLMAP's default is 20, which stops a model at 20 frames shared with earlier ones
MAPPER_MAX_NUM_MODELS = 6  # COLMAP's default is 50; bounded, as each model may now grow to the whole place [estimate]


class ColmapNoModel(RuntimeError):  # noqa: N818 - name fixed by the S4 plan
    """``incremental_mapping`` produced no model at all."""


@contextmanager
def _feature_inputs(
    images: Path, projection: str, experimental_export_sha256: str | None = None
) -> Iterator[tuple[Path, Path | None, ViewIndex | None]]:
    """Keep excluded texture out of SIFT neighbourhoods and point colours, including during mapping."""
    from world2.capture.views import capture_views, read_masked_frame, read_views

    frames = images.parent
    index: ViewIndex | None
    if experimental_export_sha256 is not None:
        path = frames.parent / "views.json"
        if projection != "equirectangular" or frames.name != "frames" or path.is_symlink():
            raise ValueError("Expected a local experimental spherical export.")
        index = read_views(path, experimental_export_sha256=experimental_export_sha256)
    elif frames.name != "frames" and projection == "auto" and not (frames / "masks").exists():
        yield images, None, None
        return
    else:
        index = capture_views(frames.parent, projection=projection)
    if index is None:
        yield images, None, None
        return
    if images != frames / "images":
        raise ValueError("Use the spherical images verified with views.json")

    import cv2
    import numpy as np

    # A local experiment keeps its masked crops and match database inside its own private export folder.
    scratch = frames.parent if experimental_export_sha256 is not None else None
    with TemporaryDirectory(prefix="world2-colmap-", dir=scratch) as tmp:
        clean, masks = Path(tmp) / "images", Path(tmp) / "masks"
        clean.mkdir()
        masks.mkdir()
        for name in index.frames:
            rgb, valid = read_masked_frame(frames, index, name)
            # Preserve the camera key. COLMAP detects the lossless format from the header.
            ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            # ImageReader appends .png to the full image filename, including its .jpg suffix.
            if not ok or not cv2.imwrite(str(masks / (name + ".png")), valid.astype(np.uint8) * 255):
                raise ValueError(f"Failed to prepare COLMAP mask for {name}")
            (clean / name).write_bytes(png.tobytes())
        yield clean, masks, index


def _map_sphere(
    db: Path,
    prepared: Path,
    sparse: Path,
    index: ViewIndex,
    mode: str,
    mapper: Any,
    min_registered_frac: float,
) -> tuple[dict[int, Any], int, SparseModel, dict[str, Any]]:
    """Try a single constrained solve. An automatic retry starts from the untouched matched database."""
    import pycolmap

    from world2.capture.registration import best_group_model, summarize_groups
    from world2.capture.rig import fix_calibration, install_rig, match_views, verify_rig

    fix_calibration(mapper)
    count = match_views(db, index, prepared.parent)
    pristine = prepared.parent / "matched.db"
    if mode == "auto":
        shutil.copyfile(db, pristine)
    failures: list[str] = []
    for attempt in ("rig", "independent") if mode == "auto" else (mode,):
        if failures:
            for stale in db.parent.glob("database.db*"):
                stale.unlink()
            shutil.copyfile(pristine, db)
            shutil.rmtree(sparse)
            sparse.mkdir()
        if attempt == "rig":
            try:
                install_rig(db, index)
            except (AttributeError, TypeError, RuntimeError) as exc:
                if mode != "auto":
                    raise
                failures.append(f"rig setup failed ({type(exc).__name__})")
                continue
        maps = pycolmap.incremental_mapping(str(db), str(prepared), str(sparse), options=mapper)
        reports = {}
        models = {}
        for k, rec in maps.items():
            sm = read_pycolmap_reconstruction(rec, with_tracks=True)
            if attempt == "rig":
                verify_rig(index, sm.cameras)
            reports[k] = summarize_groups(index, sm, None, min_registered_frac=min_registered_frac)
            models[k] = sm
        if reports:
            best = best_group_model(reports)
            if reports[best].n_registered:
                return (
                    maps,
                    best,
                    models[best],
                    {
                        "rig": attempt,
                        "fallback_reason": failures[0] if failures else None,
                        "pairs": count,
                        "model_groups": {str(i): r.n_registered for i, r in reports.items()},
                        "groups": asdict(reports[best]),
                    },
                )
        failures.append(f"{attempt}: no model supported by translated panoramas")
    raise ColmapNoModel(". ".join(failures))


def run_colmap(
    images_dir: Path,
    out_dir: Path,
    matcher: Literal["exhaustive", "sequential"] = "exhaustive",
    single_camera: bool = True,
    max_num_features: int = 8192,
    camera_model: str = "SIMPLE_RADIAL",
    max_model_overlap: int = MAPPER_MAX_MODEL_OVERLAP,
    max_num_models: int = MAPPER_MAX_NUM_MODELS,
    *,
    projection: str = "auto",
    rig: str = "auto",
    min_registered_frac: float = 0.9,
    experimental_export_sha256: str | None = None,
) -> SparseModel:
    """Runs pycolmap (CPU SIFT) and writes ``sparse/0`` + ``cameras.json`` + ``points.npz`` [verify API on 4.x].

    Flat capture uses COLMAP defaults except for ``max_model_overlap`` and ``max_num_models``. Spherical
    capture uses explicit pairs and fixed PINHOLE calibration, selecting by translated source count.

    Everything an earlier run left in ``out_dir`` is removed first (``database.db`` and its journal, WAL and
    shared-memory files, ``sparse/``, ``cameras.json``, ``points.npz``, ``colmap_info.json``), so ``sparse/``
    holds only this run's models, each once: the best model (most images for flat input) in ``sparse/0``, where
    readers expect it, and COLMAP's model 0 in the best model's folder; every other model keeps its index.
    ``colmap_info.json`` records the best model's COLMAP index (``best_model_index``) and, per folder, the
    COLMAP index of the model it holds (``sparse_folders``)."""
    import pycolmap

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("database.db*"):
        stale.unlink()
    shutil.rmtree(out_dir / "sparse", ignore_errors=True)
    for name in ("cameras.json", "points.npz", "colmap_info.json"):
        (out_dir / name).unlink(missing_ok=True)
    db = out_dir / "database.db"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = max_num_features
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    sphere: dict[str, Any] = {}
    with _feature_inputs(images_dir, projection, experimental_export_sha256) as (prepared, masks, index):
        if index is not None and masks is not None:
            if rig not in ("auto", "rig", "independent"):
                raise ValueError("Choose rig, auto or independent for spherical capture")
            if len({v.panorama for v in index.frames.values()}) < 2:
                raise ColmapNoModel("Need at least two retained panorama centres")
            camera = index.intrinsics
            single_camera = True
            reader.camera_model = "PINHOLE"
            reader.camera_params = f"{camera.fx},{camera.fy},{camera.cx},{camera.cy}"
            reader.mask_path = str(masks)
        pycolmap.extract_features(
            str(db),
            str(prepared),
            camera_mode=pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO,
            reader_options=reader,
            extraction_options=extraction,
            device=pycolmap.Device.cpu if experimental_export_sha256 is not None else pycolmap.Device.auto,
        )
        sparse = out_dir / "sparse"
        sparse.mkdir()
        mapper = pycolmap.IncrementalPipelineOptions()
        if experimental_export_sha256 is not None:
            mapper.ba_use_gpu = False
        mapper.max_model_overlap = max_model_overlap
        mapper.max_num_models = max_num_models
        if index is not None:
            maps, best_idx, sm, sphere = _map_sphere(db, prepared, sparse, index, rig, mapper, min_registered_frac)
        else:
            if matcher == "sequential":
                seq = pycolmap.SequentialPairingOptions()
                seq.overlap = 15
                pycolmap.match_sequential(str(db), pairing_options=seq)
            else:
                pycolmap.match_exhaustive(str(db))
            maps = pycolmap.incremental_mapping(str(db), str(prepared), str(sparse), options=mapper)
            if not maps:
                raise ColmapNoModel("COLMAP registered no images")
            best_idx = max(maps, key=lambda k: maps[k].num_reg_images())
            sm = read_pycolmap_reconstruction(maps[best_idx])
    model_sizes = sorted((int(m.num_reg_images()) for m in maps.values()), reverse=True)
    # The mapper writes each model to sparse/<index>. The models are written again from the returned
    # reconstructions into a clean folder, the best and COLMAP's model 0 exchanging folders, so no model is
    # lost and none is stored twice.
    folder_of = {k: k for k in maps}
    if best_idx != 0:
        folder_of[best_idx] = 0
        if 0 in maps:
            folder_of[0] = best_idx
    shutil.rmtree(sparse)
    sparse.mkdir()
    for k, model in maps.items():
        model_dir = sparse / str(folder_of[k])
        model_dir.mkdir()
        model.write(str(model_dir))
    sm.model_sizes = model_sizes
    sm.save(out_dir)
    n_images = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
    info: dict[str, Any] = {
        "registered": sm.n_registered,
        "images": n_images,
        "points": int(sm.points_xyz.shape[0]),
        "matcher": "pairs" if sphere else matcher,
        **sphere,
        "maps": len(maps),
        "model_sizes": model_sizes,
        "best_model_index": int(best_idx),
        "sparse_folders": {str(folder_of[k]): int(k) for k in sorted(maps, key=lambda k: folder_of[k])},
        "mean_reproj_error": sm.mean_reproj_error,
        "camera_model": sm.camera_model,
        "params": sm.camera_params,
        "mapper": {"max_model_overlap": max_model_overlap, "max_num_models": max_num_models},
    }
    save_json(out_dir / "colmap_info.json", info)
    log.info("COLMAP: %s", {k: v for k, v in info.items() if k != "groups"})
    return sm


def sparse_from_cameras_json(cameras_json: Path, out_dir: Path) -> SparseModel:
    """Pose source for scenes with known cameras (synthetic, or datasets shipping COLMAP output)."""
    import numpy as np

    from world2.common.camera import load_cameras

    cams = load_cameras(cameras_json)
    sm = SparseModel(cams, np.zeros((0, 3)), np.zeros((0, 3), np.float32), len(cams), len(cams))
    sm.save(out_dir)
    return sm
