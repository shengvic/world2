"""pycolmap pipeline: SIFT features → matching → incremental mapping → SparseModel + cameras.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from world2.capture.sparse_model import SparseModel, read_pycolmap_reconstruction
from world2.common.io import save_json
from world2.common.log import get_logger

log = get_logger("world2.capture")


class ColmapNoModel(RuntimeError):  # noqa: N818 - name fixed by the S4 plan
    """``incremental_mapping`` produced no model at all."""


def run_colmap(
    images_dir: Path,
    out_dir: Path,
    matcher: Literal["exhaustive", "sequential"] = "exhaustive",
    single_camera: bool = True,
    max_num_features: int = 8192,
    camera_model: str = "SIMPLE_RADIAL",
) -> SparseModel:
    """Runs pycolmap (CPU SIFT) and writes ``sparse/0`` + ``cameras.json`` + ``points.npz`` [verify API on 4.x]."""
    import pycolmap

    out_dir.mkdir(parents=True, exist_ok=True)
    db = out_dir / "database.db"
    if db.exists():
        db.unlink()
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.sift.max_num_features = max_num_features
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    pycolmap.extract_features(
        str(db),
        str(images_dir),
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
    sparse.mkdir(exist_ok=True)
    maps = pycolmap.incremental_mapping(str(db), str(images_dir), str(sparse))
    if not maps:
        raise ColmapNoModel("COLMAP registered no images")
    model_sizes = sorted((int(m.num_reg_images()) for m in maps.values()), reverse=True)
    best_idx = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best_idx]
    model_dir = sparse / "0"
    model_dir.mkdir(exist_ok=True)
    rec.write(str(model_dir))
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
        "mean_reproj_error": sm.mean_reproj_error,
        "camera_model": sm.camera_model,
        "params": sm.camera_params,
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
