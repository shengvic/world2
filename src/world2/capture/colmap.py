"""pycolmap pipeline: SIFT features → matching → incremental mapping → SparseModel + cameras.json."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from world2.capture.sparse_model import SparseModel, read_pycolmap_reconstruction
from world2.common.io import save_json
from world2.common.log import get_logger

log = get_logger("world2.capture")

MAPPER_MAX_MODEL_OVERLAP = 100_000  # COLMAP's default is 20, which stops a model at 20 frames shared with earlier ones
MAPPER_MAX_NUM_MODELS = 6  # COLMAP's default is 50; bounded, as each model may now grow to the whole place [estimate]


class ColmapNoModel(RuntimeError):  # noqa: N818 - name fixed by the S4 plan
    """``incremental_mapping`` produced no model at all."""


@contextmanager
def _feature_inputs(images: Path, projection: str) -> Iterator[tuple[Path, Path | None]]:
    """Keep excluded texture out of SIFT neighbourhoods and point colours, including during mapping."""
    from world2.capture.views import capture_views, read_masked_frame

    frames = images.parent
    if frames.name != "frames" and projection == "auto" and not (frames / "masks").exists():
        yield images, None
        return
    index = capture_views(frames.parent, projection=projection)
    if index is None:
        yield images, None
        return
    if images != frames / "images":
        raise ValueError("Use the spherical images verified with views.json")

    import cv2
    import numpy as np

    with TemporaryDirectory(prefix="world2-colmap-") as tmp:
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
        yield clean, masks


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
) -> SparseModel:
    """Runs pycolmap (CPU SIFT) and writes ``sparse/0`` + ``cameras.json`` + ``points.npz`` [verify API on 4.x].

    The mapper runs with ``max_model_overlap`` and ``max_num_models`` set as given and every other option at
    COLMAP's default.

    Everything an earlier run left in ``out_dir`` is removed first (``database.db`` and its journal, WAL and
    shared-memory files, ``sparse/``, ``cameras.json``, ``points.npz``, ``colmap_info.json``), so ``sparse/``
    holds only this run's models, each once: the best model (most registered images) in ``sparse/0``, where
    readers expect it, and COLMAP's model 0 in the best model's folder; every other model keeps its index.
    ``colmap_info.json`` records the best model's COLMAP index (``best_model_index``) and, per folder, the
    COLMAP index of the model it holds (``sparse_folders``)."""
    import shutil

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
    with _feature_inputs(images_dir, projection) as (prepared, masks):
        if masks is not None:
            reader.mask_path = str(masks)
        pycolmap.extract_features(
            str(db),
            str(prepared),
            camera_mode=pycolmap.CameraMode.SINGLE if single_camera else pycolmap.CameraMode.AUTO,
            reader_options=reader,
            extraction_options=extraction,
        )
        if matcher == "sequential":
            seq = pycolmap.SequentialPairingOptions()
            seq.overlap = 15
            pycolmap.match_sequential(str(db), pairing_options=seq)
        else:
            pycolmap.match_exhaustive(str(db))
        sparse = out_dir / "sparse"
        sparse.mkdir()
        mapper = pycolmap.IncrementalPipelineOptions()
        mapper.max_model_overlap = max_model_overlap
        mapper.max_num_models = max_num_models
        maps = pycolmap.incremental_mapping(str(db), str(prepared), str(sparse), options=mapper)
    if not maps:
        raise ColmapNoModel("COLMAP registered no images")
    model_sizes = sorted((int(m.num_reg_images()) for m in maps.values()), reverse=True)
    best_idx = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best_idx]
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
    sm = read_pycolmap_reconstruction(rec)
    sm.model_sizes = model_sizes
    sm.save(out_dir)
    n_images = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
    info: dict[str, Any] = {
        "registered": sm.n_registered,
        "images": n_images,
        "points": int(sm.points_xyz.shape[0]),
        "matcher": matcher,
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
    log.info("COLMAP: %s", info)
    return sm


def sparse_from_cameras_json(cameras_json: Path, out_dir: Path) -> SparseModel:
    """Pose source for scenes with known cameras (synthetic, or datasets shipping COLMAP output)."""
    import numpy as np

    from world2.common.camera import load_cameras

    cams = load_cameras(cameras_json)
    sm = SparseModel(cams, np.zeros((0, 3)), np.zeros((0, 3), np.float32), len(cams), len(cams))
    sm.save(out_dir)
    return sm
