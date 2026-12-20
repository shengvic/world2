"""S6-A4 and A13. Register translated source frames in one model, independently of crop count."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from child_process import run_in_child
from s6_inputs import ordered_index, posed_export
from s6_walk import pose, walk_config

from world2.capture import registration
from world2.capture.sparse_model import SparseModel
from world2.capture.views import Panorama, Skipped, ViewIndex, export_views
from world2.common.camera import Camera, load_cameras
from world2.common.io import load_json


def _index() -> ViewIndex:
    index = ordered_index()
    for sample, reason in ((110, "blurred"), (111, "masked")):
        index.panoramas[sample] = Panorama(frame_index=4 * sample, status=reason)
        for view in range(12):
            key = f"p{sample:06d}_v{view:02d}.jpg"
            del index.frames[key]
            index.skipped[key] = Skipped(reason=reason, masked_frac=None if reason == "blurred" else 1.0)
    return ViewIndex.model_validate(index.model_dump(mode="json", by_alias=True))


def _sequence(n: int, *, extra: int = 0, step: float = 0.3, depth: float = 4.0) -> SparseModel:
    """Ten independent observations shared across each baseline. Extra views have only inferred poses."""
    cams = []
    xyz = np.array([[(i + 0.5) * step, j / 10, depth] for i in range(n - 1) for j in range(10)])
    observations = {}
    for i in range(n):
        centre = np.array([step * i, 0, 0])
        name = f"p{i:06d}_v00"
        cam = Camera(name, 32, 32, 16, 16, 16, 16, np.eye(3), -centre)
        cams.append(cam)
        observations[name] = np.arange(max(0, (i - 1) * 10), min(len(xyz), (i + 1) * 10))
        for v in range(1, extra + 1):
            yaw = np.deg2rad(v * 45)
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            cams.append(replace(cam, name=f"p{i:06d}_v{v:02d}", R=rotation, t=-rotation @ centre))
    return SparseModel(
        cams,
        xyz,
        np.zeros_like(xyz),
        len(cams),
        len(cams),
        image_reproj_error={c.name: 0.25 for c in cams if c.name in observations},
        observations=observations,
    )


def test_registration_denominator() -> None:
    index = _index()
    results = {}
    for n, extra in ((108, 0), (108, 3), (107, 4)):
        result = registration.summarize_groups(index, _sequence(n, extra=extra), None)
        assert result.n_ingested == 120 and result.n_registered == n
        assert result.registered_frac == n / 120 and result.passed == (n == 108)
        assert result.solved_ids == list(range(0, n * 4, 4))
        assert result.per_panorama[110]["status"] == "blurred"
        assert result.per_panorama[111]["status"] == "masked"
        assert result.per_panorama[112]["status"] == "unregistered"
        assert len(result.per_panorama[0]["retained"]) == 12
        assert result.per_panorama[0]["supported"] == [0]
        assert result.per_panorama[0]["posed"] == list(range(1 + extra))
        assert result.reprojection_by_yaw["0"]["mean_px"] == 0.25
        assert result.reprojection_by_yaw["45"]["mean_px"] is None
        assert len(result.per_view) == 120 * 12
        assert result.per_view["p000000_v00.jpg"]["status"] == "supported"
        results[extra] = result
    # More images from fewer parents lose, independent of COLMAP's model order.
    assert registration.best_group_model({0: results[4], 2: results[0]}) == 2


def test_rig_centres() -> None:
    index = _index()
    sm = _sequence(4, extra=2)
    # One single-view group does not lower the median.
    sm.cameras = sm.cameras[:10]
    report = registration.summarize_groups(index, sm, None)
    assert report.multi_view_groups == 3
    assert report.median_spread == pytest.approx(0, abs=1e-14)
    assert report.median_spread_m is None and report.spread_status == "pending"
    assert report.per_panorama[3]["spread"] is None
    for i, width in enumerate((0.01, 0.04, 0.08)):
        for j, shift in ((1, -width / 2), (2, width / 2)):
            cam = sm.cameras[3 * i + j]
            sm.cameras[3 * i + j] = replace(cam, t=cam.t - cam.R @ [0, shift, 0])
    result = registration.summarize_groups(index, sm, 0.5)
    assert result.median_spread == pytest.approx(0.04)
    assert result.median_spread_m == pytest.approx(0.02)
    assert result.spread_status == "pass"
    assert registration.summarize_groups(index, sm, 1.0).spread_status == "miss"
    for bad in (0.0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="scale"):
            registration.summarize_groups(index, sm, bad)
    single = registration.summarize_groups(index, _sequence(8), 1)
    assert single.median_spread is None and single.spread_status == "pending"


def test_no_translation() -> None:
    index = _index()
    spin = _sequence(108, extra=2, step=0)
    untracked = _sequence(108)
    untracked.observations.clear()
    for model in (spin, untracked, _sequence(108, depth=1e5), _sequence(108, depth=-3)):
        result = registration.summarize_groups(index, model, None)
        assert result.n_registered == 0 and not result.passed and not result.solved_ids
    split = _sequence(108)
    split.observations["p000080_v00"] = np.array([], dtype=int)
    assert registration.summarize_groups(index, split, None).n_registered == 80
    repeated = _sequence(2)
    repeated.observations = dict.fromkeys(repeated.observations, np.zeros(20, dtype=int))
    assert registration.summarize_groups(index, repeated, None).n_registered == 0


def test_bad_pose_or_identity_cannot_count() -> None:
    index = _index()
    for changed in ({"name": "other"}, {"name": "p000001_v00"}, {"t": np.full(3, np.nan)}, {"R": -np.eye(3)}):
        sm = _sequence(4)
        sm.cameras[0] = replace(sm.cameras[0], **changed)
        with pytest.raises(ValueError):
            registration.summarize_groups(index, sm, None)


def test_pair_list() -> None:
    from world2.capture.rig import pairs

    index = _index()
    result = pairs(index)
    assert sorted(set(result)) == result
    assert all(a in index.frames and b in index.frames and a < b for a, b in result)
    for a, b in [
        ("p000000_v00.jpg", "p000000_v07.jpg"),  # wrap
        ("p000000_v00.jpg", "p000000_v08.jpg"),  # cross ring
        ("p000000_v02.jpg", "p000001_v02.jpg"),
        ("p000000_v02.jpg", "p000119_v02.jpg"),  # loop
        ("p000109_v02.jpg", "p000112_v02.jpg"),  # missing samples
    ]:
        assert (a, b) in result
    assert ("p000000_v00.jpg", "p000000_v04.jpg") not in result
    assert len(result) < 12 * len(index.frames)


def test_auto_fallback_fixed_intrinsics_and_reason(tmp_path: Path) -> None:
    cap = tmp_path / "capture"
    posed_export(cap, count=2, size=128)
    result = run_in_child(
        """
        def main(path):
            from pathlib import Path
            import pycolmap
            from world2.capture.colmap import ColmapNoModel, run_colmap
            root = Path(path)
            seen = []
            def mapping(db, folder, sparse, options):
                with pycolmap.Database.open(db) as database:
                    seen.append([database.num_frames(), database.num_rigs(), database.num_cameras()])
                    for cam in database.read_all_cameras():
                        assert list(cam.params) == [64.0] * 4 and cam.model_name == 'PINHOLE'
                assert not any([options.ba_refine_focal_length, options.ba_refine_principal_point,
                                options.ba_refine_extra_params, options.ba_refine_sensor_from_rig])
                return {}
            pycolmap.incremental_mapping = mapping
            messages = []
            for mode in ('rig', 'auto', 'independent'):
                try:
                    run_colmap(root / "frames/images", root / 'maps', rig=mode)
                except ColmapNoModel as exc:
                    messages.append(str(exc))
            return seen, messages
        """,
        str(cap),
    )
    seen, messages = result
    assert seen == [[2, 1, 2], [2, 1, 2], [4, 1, 1], [4, 1, 1]]
    assert len(messages) == 3 and "rig" in messages[1] and "independent" in messages[1]


@pytest.mark.slow
def test_solve_textured_walk(tmp_path: Path) -> None:
    """Real CPU mapper. Compare the recovered cameras up to one global similarity."""
    cfg = walk_config(tmp_path / "walk.mp4")
    cap = tmp_path / "capture"
    index = export_views(cfg, cap)
    run_in_child(
        """
        def main(path):
            from pathlib import Path
            import pycolmap
            from world2.capture.colmap import run_colmap
            root = Path(path)
            model = run_colmap(root / 'frames/images', root / 'maps', rig='rig')
            rec = pycolmap.Reconstruction(str(root / 'maps/sparse/0'))
            assert rec.num_rigs() == 1 and rec.num_reg_frames() == 8
            assert rec.num_reg_images() == model.n_registered
            assert all(c.model_name == "PINHOLE" for c in rec.cameras.values())
        """,
        str(cap),
        timeout=300,
    )
    info = load_json(cap / "maps/colmap_info.json")
    assert info["matcher"] == "pairs" and info["rig"] == "rig" and info["fallback_reason"] is None
    assert info["groups"]["n_registered"] == 8 and info["groups"]["multi_view_groups"] == 8
    cameras = load_cameras(cap / "maps/cameras.json")
    assert len(cameras) == len(index.frames)
    points, targets, alignments = [], [], []
    for camera in cameras:
        assert (camera.fx, camera.fy, camera.cx, camera.cy) == (128,) * 4
        frame = index.frames[camera.name + ".jpg"]
        origin, yaw = pose(int(frame.panorama[1:]), 8)
        a, b = np.deg2rad([yaw + frame.yaw_deg, frame.pitch_deg])
        direction = [np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)]
        expected = Camera.look_at("truth", origin, origin + direction, 256, 256, 90)
        alignments.append(expected.R.T @ camera.R)
        points.append(camera.position)
        targets.append(origin)
    aligned = np.mean(alignments, axis=0)
    u, _, vt = np.linalg.svd(aligned)
    rotation = u @ vt
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert np.max(np.abs(alignments - rotation)) < 0.02
    solved = (points - np.mean(points, axis=0)) @ rotation.T
    truth = targets - np.mean(targets, axis=0)
    scale = np.sum(solved * truth) / np.sum(solved**2)
    assert scale > 0 and np.max(np.linalg.norm(solved * scale - truth, axis=1)) < 0.03
    assert info["groups"]["max_spread"] < 1e-10
    assert info["groups"]["median_spread_m"] is None


def test_changed_source_identity_is_rejected() -> None:
    index = _index()
    index.panoramas[1] = index.panoramas[0]
    with pytest.raises(ValueError, match="panorama"):
        registration.summarize_groups(index, _sequence(4), None)


@pytest.mark.slow
def test_independent_recovery(tmp_path: Path) -> None:
    """Exercise auto when the optional rig API is unavailable, including actual CPU pose recovery."""
    cap = tmp_path / "capture"
    export_views(walk_config(tmp_path / "walk.mp4"), cap)
    run_in_child(
        """
        def main(path):
            from pathlib import Path
            from world2.capture import rig
            from world2.capture.colmap import run_colmap
            def unavailable(*args):
                raise AttributeError('unavailable')
            rig.install_rig = unavailable
            root = Path(path)
            run_colmap(root / 'frames/images', root / 'maps', rig='auto')
        """,
        str(cap),
        timeout=300,
    )
    info = load_json(cap / "maps/colmap_info.json")
    assert info["rig"] == "independent"
    assert "rig" in info["fallback_reason"] and info["groups"]["n_registered"] >= 2
    assert info["groups"]["median_spread_m"] is None and info["groups"]["spread_status"] == "pending"
    assert info["params"] == [128.0] * 4


@pytest.mark.slow
def test_real_mapper_spin(tmp_path: Path) -> None:
    cap = tmp_path / "capture"
    export_views(walk_config(tmp_path / "spin.mp4", count=5, size=160, spin=True), cap)
    result = run_in_child(
        """
        def main(path):
            from pathlib import Path
            from world2.capture.colmap import ColmapNoModel, run_colmap
            root = Path(path)
            try:
                run_colmap(root / 'frames/images', root / 'maps', rig='auto')
            except ColmapNoModel as exc:
                return str(exc)
            return None
        """,
        str(cap),
        timeout=300,
    )
    assert result and "translated" in result
