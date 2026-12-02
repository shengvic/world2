"""Mapper options of ``run_colmap`` (S4 Task 7e, ruling 42): the stop at 20 shared frames is lifted, models bounded.

pycolmap and torch cannot share one process on macOS, so ``run_colmap`` runs in a torch-free child
(``run_in_child``). There, feature extraction, matching and mapping are replaced by stand-ins: the mapping
stand-in records the ``options`` it was given and returns two hand-built reconstructions, one of two and one of
three registered images. No real COLMAP work runs here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from child_process import run_in_child

_MAPPER_SCRIPT = """
def main(payload):
    import json
    from pathlib import Path

    import numpy as np
    import pycolmap

    from world2.capture import colmap

    X = np.array([[0.0, 0.0, 2.0], [0.2, -0.1, 3.0], [-0.3, 0.2, 2.5]])

    def project(pose):
        Xc = X @ np.asarray(pose.rotation.matrix()).T + np.asarray(pose.translation)
        return np.array([[50 * x / z + 32, 50 * y / z + 24] for x, y, z in Xc])

    def reconstruction(names):
        rec = pycolmap.Reconstruction()
        rec.add_camera_with_trivial_rig(
            pycolmap.Camera(model="PINHOLE", width=64, height=48, params=[50, 50, 32, 24], camera_id=1)
        )
        for i, name in enumerate(names, start=1):
            pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([0.1 * i, 0.0, 0.0]))
            image = pycolmap.Image(name=name, keypoints=project(pose), camera_id=1, image_id=i)
            rec.add_image_with_trivial_frame(image, pose)
        for k in range(len(X)):
            track = pycolmap.Track([pycolmap.TrackElement(i, k) for i in range(1, len(names) + 1)])
            rec.add_point3D(X[k], track)
        return rec

    seen = []

    def mapping(database_path, image_path, output_path, options=None):
        seen.append(options)
        return {0: reconstruction(["p000.jpg", "p001.jpg"]), 1: reconstruction(["p002.jpg", "p003.jpg", "p004.jpg"])}

    pycolmap.extract_features = lambda *args, **kwargs: None
    pycolmap.match_exhaustive = lambda *args, **kwargs: None
    pycolmap.incremental_mapping = mapping

    out_dir = Path(payload["out_dir"])
    colmap.run_colmap(Path(payload["images_dir"]), out_dir, **payload["kwargs"])
    (options,) = seen
    fresh = pycolmap.IncrementalPipelineOptions()
    return {
        "is_options": isinstance(options, pycolmap.IncrementalPipelineOptions),
        "options": {
            key: getattr(options, key, None)
            for key in ("max_model_overlap", "max_num_models", "multiple_models", "min_model_size",
                        "init_num_trials", "min_num_matches")
        },
        "fresh": {key: getattr(fresh, key) for key in ("min_model_size", "init_num_trials", "min_num_matches")},
        "info": json.loads((out_dir / "colmap_info.json").read_text()),
        "constants": [colmap.MAPPER_MAX_MODEL_OVERLAP, colmap.MAPPER_MAX_NUM_MODELS],
    }
"""


def _images(folder: Path) -> Path:
    folder.mkdir(parents=True)
    for i in range(5):
        (folder / f"p{i:03d}.jpg").write_bytes(b"")  # the stand-ins never read them; run_colmap counts them
    return folder


def _run_mapper(tmp_path: Path, kwargs: dict[str, Any]) -> dict[str, Any]:
    payload = {"images_dir": str(_images(tmp_path / "images")), "out_dir": str(tmp_path / "colmap"), "kwargs": kwargs}
    result: dict[str, Any] = run_in_child(_MAPPER_SCRIPT, payload)
    return result


def test_mapper_options_lift_the_overlap_stop(tmp_path: Path) -> None:
    got = _run_mapper(tmp_path, {})
    assert got["is_options"] is True
    options = got["options"]
    assert options["max_model_overlap"] == 100000 and options["max_num_models"] == 6
    assert options["multiple_models"] is True
    for key in ("min_model_size", "init_num_trials", "min_num_matches"):
        assert options[key] == got["fresh"][key], key
    info = got["info"]
    assert info["mapper"] == {"max_model_overlap": 100000, "max_num_models": 6}
    assert info["maps"] == 2 and info["model_sizes"] == [3, 2] and info["registered"] == 3
    assert got["constants"] == [100000, 6]


def test_mapper_options_can_be_set_by_the_caller(tmp_path: Path) -> None:
    got = _run_mapper(tmp_path, {"max_model_overlap": 20, "max_num_models": 50})
    assert got["is_options"] is True
    assert got["options"]["max_model_overlap"] == 20 and got["options"]["max_num_models"] == 50
    assert got["info"]["mapper"] == {"max_model_overlap": 20, "max_num_models": 50}
