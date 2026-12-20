"""Floor fit on a thinly supported floor: the thin-floor path, its support points and `diagnostics.floor_fit`."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from world2 import stages
from world2.common.budget import TimeBudget
from world2.common.camera import Camera, save_cameras
from world2.common.io import load_json, save_npz, write_image
from world2.common.paths import Workspace
from world2.kaggle.artifacts import write_manifest
from world2.proxy.planes import Plane, fit_floor, floor_fit_diagnostics
from world2.proxy.segment import ViewMasks, save_masks
from world2.recon.gaussians import GaussianSet


def _rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _cloud(seed: int, n_bulk: int, n_floor: int, n_float: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bulk = np.column_stack([rng.uniform(-2, 2, n_bulk), rng.uniform(-2, 2, n_bulk), rng.uniform(0, 2.5, n_bulk)])
    floor = np.column_stack([rng.uniform(-2, 2, n_floor), rng.uniform(-2, 2, n_floor), rng.normal(0, 0.01, n_floor)])
    fl = np.column_stack([rng.uniform(-2, 2, n_float), rng.uniform(-2, 2, n_float), rng.uniform(-20, -1, n_float)])
    return np.concatenate([bulk, floor, fl])


def _thin_cloud() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns means, sparse, cams, z_true, shift."""
    R = _rot_x(25.0)
    shift = np.array([1.0, -2.0, 5.0])
    z_true = R @ np.array([0.0, 0.0, 1.0])

    def to_frame(p: np.ndarray) -> np.ndarray:
        return p @ R.T + shift

    means = to_frame(_cloud(1, 20000, 500, 600))  # 21,100 points, floor 2.4 % of them
    sparse = to_frame(_cloud(2, 2600, 300, 100))  # 3,000 points
    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    cams = to_frame(np.column_stack([np.cos(ang), np.sin(ang), 1.4 + 0.05 * np.sin(3 * ang)]))
    return means, sparse, cams, z_true, shift


def _tilt(p: Plane, z_true: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(p.normal @ z_true, -1, 1))))


def _level_error(p: Plane, z_true: np.ndarray, shift: np.ndarray) -> float:
    return float((-p.offset - p.normal @ shift) / (p.normal @ z_true))  # 0 = the true floor


def _camera_height(p: Plane, cams: np.ndarray) -> float:
    return float(np.median(p.distance(cams)))


def _hint(z_true: np.ndarray, deg: float, k: int) -> np.ndarray:
    """The hint off by ``deg`` at azimuth ``k`` of 6."""
    a = np.cross(z_true, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    bb = np.cross(z_true, a)
    az = 2 * np.pi * k / 6
    t = np.radians(deg)
    return np.cos(t) * z_true + np.sin(t) * (np.cos(az) * a + np.sin(az) * bb)


def _candidate_cloud() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cloud of ``test_fit_floor_in_unaligned_frame`` (tests/test_proxy_pipeline.py): pts_r, up_hint, cams."""
    rng = np.random.default_rng(1)
    floor = np.column_stack([rng.uniform(-3, 3, 1500), rng.uniform(-2, 2, 1500), rng.normal(0, 0.01, 1500)])
    table = np.column_stack([rng.uniform(-1, 1, 4000), rng.uniform(-0.6, 0.6, 4000), 0.75 + rng.normal(0, 0.01, 4000)])
    wall = np.column_stack([rng.uniform(-3, 3, 3000), 2.0 + rng.normal(0, 0.01, 3000), rng.uniform(0, 2.5, 3000)])
    floaters = np.column_stack([rng.uniform(-3, 3, 300), rng.uniform(-2, 2, 300), rng.uniform(-3, -0.5, 300)])
    pts = np.concatenate([floor, table, wall, floaters])
    ang = np.radians(25.0)
    rot = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
    shift = np.array([1.0, -2.0, 5.0])
    pts_r = pts @ rot.T + shift
    up_hint = rot @ np.array([0.0, 0.0, 1.0]) + np.array([0.1, 0.05, 0.0])
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    cams = np.column_stack([2.0 * np.cos(a), 1.5 * np.sin(a), np.full(12, 1.5)]) @ rot.T + shift
    return pts_r, up_hint, cams


def _assert_same(a: Plane, b: Plane) -> None:
    assert np.array_equal(a.normal, b.normal)
    assert a.offset == b.offset
    assert a.inliers == b.inliers
    assert a.band == b.band


def test_candidate_path_unchanged() -> None:
    pts_r, up_hint, cams = _candidate_cloud()
    golden = [-5.142369324751897e-05, -0.4222322505196455, 0.9064876855074862]
    p1 = fit_floor(pts_r, up_hint, n_iter=400)
    np.testing.assert_allclose(p1.normal, golden, atol=1e-6)
    np.testing.assert_allclose(p1.offset, -5.3766104775407575, atol=1e-6)
    assert p1.inliers == 1499
    p2 = fit_floor(pts_r, up_hint, above=cams)
    np.testing.assert_allclose(p2.normal, golden, atol=1e-6)
    np.testing.assert_allclose(p2.offset, -5.3766104775407575, atol=1e-6)
    assert p2.inliers == 1499
    p3 = fit_floor(pts_r, up_hint, n_iter=400, max_points=3000)
    np.testing.assert_allclose(p3.normal, [-0.000594539779099539, -0.4225666364936618, 0.9063316634901843], atol=1e-6)
    np.testing.assert_allclose(p3.offset, -5.376346932153067, atol=1e-6)
    assert p3.inliers == 1500
    for p in (p1, p2, p3):
        assert p.path == "candidate"
        assert p.band == 0.0
        assert p.support_used is False
    p4 = fit_floor(pts_r, up_hint, n_iter=400, support=pts_r[::3])
    assert np.array_equal(p4.normal, p1.normal)
    assert p4.offset == p1.offset
    assert p4.inliers == p1.inliers
    assert p4.path == "candidate"
    assert p4.support_used is False


def test_phone_proxy_checks_a_false_floor_before_setting_metric_scale(tmp_path: Path) -> None:
    """A dense surface 65 cm up passes RANSAC. Only sparse tracks see the real floor."""
    scene = "living_room"
    ws = Workspace(tmp_path)
    cap, rec = (ws.stage_dir(stage, scene) for stage in ("capture", "recon"))
    cameras = [Camera.look_at(str(i), [x, -1.0, 1.4], [0.0, 0.0, 1.4], 32, 24) for i, x in enumerate([-1, 1])]
    save_cameras(cap / "cameras.json", cameras)
    for camera in cameras:
        write_image(cap / "frames/images" / f"{camera.name}.png", np.zeros((24, 32, 3), np.uint8))
    save_masks(cap / "masks.npz", [ViewMasks(c.name, np.full((24, 32), -1, np.int16)) for c in cameras])
    save_npz(cap / "points.npz", xyz=_cloud(2, 800, 400, 0))
    means = _cloud(1, 0, 1500, 0) + [0.0, 0.0, 0.65]
    GaussianSet.from_points(means, np.ones_like(means)).save_pt(rec / "splats.pt")
    for name, folder in (("capture", cap), ("recon", rec)):
        write_manifest(folder, name, scene, "done", {}, [])
    cfg = stages.load_stage_config("proxy", scene)
    cfg.update(renderer="cpu", masks=str(cap / "masks.npz"), n_render_views=0)
    metrics = stages.run("proxy", scene, cfg, ws, TimeBudget.unlimited())
    assert metrics["metric_scale"] == pytest.approx(1.0, abs=0.01)
    diag = load_json(ws.stage_dir("proxy", scene) / "manifest.json")["diagnostics"]["floor_fit"]
    assert diag["path"] == "thin_floor" and diag["fit_points"] == "sparse_points"
    assert diag["warnings"] == [] and diag["below_frac"] < 0.01
    assert diag["candidate_check"]["candidate"]["below_frac"] > 0.3
    assert diag["candidate_check"]["candidate"]["warnings"] == ["points_below_floor"]
    assert diag["candidate_check"]["selected"] == "thin_floor"
    validation = diag["candidate_check"]["validation"]
    assert validation["n_test"] == 600
    assert validation["centre_points"] > validation["window_points"] / 2


def test_candidate_check_needs_cameras_and_independent_sparse_evidence() -> None:
    pts, up, cams = _candidate_cloud()
    reference = fit_floor(pts, up, above=cams)
    for support in (None, pts[::3], np.zeros((99, 3)), np.full((120, 3), np.nan)):
        fit = fit_floor(pts, up, above=cams, support=support, verify_candidate=True)
        _assert_same(fit, reference)
        assert fit.path == "candidate" and not fit.support_used
    _assert_same(fit_floor(pts, up, support=pts, verify_candidate=True), fit_floor(pts, up))


def test_candidate_check_replaces_a_table_in_a_rotated_capture() -> None:
    _, sparse, cams, up, shift = _thin_cloud()
    shelf = (_cloud(5, 0, 1200, 0) + [0, 0, 0.65]) @ _rot_x(25).T + shift
    supported = np.concatenate([sparse, np.full((3, 3), np.nan)])
    old = fit_floor(shelf, up, above=cams, support=supported)
    assert old.path == "candidate" and _camera_height(old, cams) < 0.8
    p = fit_floor(shelf, up, above=cams, support=supported, verify_candidate=True)
    assert p.path == "thin_floor" and p.support_used
    assert _tilt(p, up) < 1.0
    assert abs(_level_error(p, up, shift)) < 0.03
    assert 1.30 < _camera_height(p, cams) < 1.50
    _assert_same(fit_floor(shelf, up, above=cams, support=sparse, verify_candidate=True), p)


def test_sparse_search_respects_a_smaller_tilt_limit_before_refinement() -> None:
    from world2.proxy.planes import fit_thin_floor

    up = np.array([0.0, 0.0, 1.0])
    cameras = np.array([[-1.0, 0.0, 1.4], [1.0, 0.0, 1.4]])
    sparse = _cloud(4, 1200, 350, 0) @ _rot_x(4).T
    p = fit_thin_floor(sparse, up, cameras, max_tilt_deg=2.5)
    assert _tilt(p, up) <= 2.5


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("same_slab", "same_or_higher_layer"),
        ("line", "insufficient_plane_support"),
        ("still_below", "sparse_fit_warning"),
        ("no_window", "no_sparse_window"),
        ("close_camera", "insufficient_camera_clearance"),
        ("uniform_clutter", "no_height_peak"),
        ("accidental_peak", "unconfirmed_height_peak"),
        ("narrow_strip", "insufficient_plane_support"),
    ],
)
def test_candidate_check_rejects_unreliable_sparse_floors(case: str, reason: str) -> None:
    up = np.asarray([0.0, 0.0, 1.0])
    cams = np.array([[-1.0, 0.0, 1.4], [1.0, 0.0, 1.4]])
    surface = _cloud(5, 0, 1200, 0)
    sparse = _cloud(2, 800, 400, 0)
    surface[:, 2] += 0.12 if case == "same_slab" else 0.65
    if case == "line":
        sparse = np.zeros((400, 3))
        sparse[:, 0] = np.linspace(-2.0, 2.0, len(sparse))
    elif case == "still_below":
        sparse = _cloud(2, 800, 400, 300)
    elif case == "no_window":
        # One camera is below the thin search's narrow height range but above the candidate.
        cams[0] = [0, 0, 1.0]
        sparse = np.zeros((400, 3))
        sparse[:, 2] = np.linspace(1.2, 1.21, len(sparse))
        sparse[:60, 2] = 0
    elif case == "close_camera":
        cams[:, 0] = [-12.0, 12.0]
        sparse[:, 2] += 0.1 * sparse[:, 0]  # the tilted floor comes within 20 cm of one camera
    elif case == "uniform_clutter":
        sparse = _cloud(7, 10000, 0, 0)  # a lower edge of a volume is not a surface
    elif case == "accidental_peak":
        # The best of many windows on this uniform volume passes the in-sample peak test.
        sparse = _cloud(19, 1200, 0, 0)
    elif case == "narrow_strip":
        # A strip with height noise and scattered background points has full matrix rank.
        sparse[-400:, 1] *= 0.0005
        sparse[:, :2] = sparse[:, :2] @ np.array([[0.6, -0.8], [0.8, 0.6]])
    usual = fit_floor(surface, up, above=cams)
    checked = fit_floor(surface, up, above=cams, support=sparse, verify_candidate=True)
    _assert_same(checked, usual)
    d = floor_fit_diagnostics(checked, up, cams, sparse, "sparse_points")
    assert d["path"] == "candidate" and d["warnings"] == ["points_below_floor"]
    assert d["candidate_check"]["selected"] == "candidate"
    assert d["candidate_check"]["reason"] == reason


def test_thin_floor_with_sparse_support() -> None:
    means, sparse, cams, z_true, shift = _thin_cloud()
    p = fit_floor(means, z_true, above=cams, support=sparse)
    assert _tilt(p, z_true) < 1.0
    assert abs(_level_error(p, z_true, shift)) < 0.03
    assert 1.30 < _camera_height(p, cams) < 1.50
    assert p.path == "thin_floor"
    assert p.support_used is True
    assert p.band > 0
    _assert_same(fit_floor(means, z_true, above=cams, support=sparse), p)


@pytest.mark.slow
def test_thin_floor_holds_under_hint_error() -> None:
    means, sparse, cams, z_true, shift = _thin_cloud()
    for deg in (5.0, 10.0):
        for k in range(6):
            p = fit_floor(means, _hint(z_true, deg, k), above=cams, support=sparse)
            assert _tilt(p, z_true) < 1.0, (deg, k)
            assert abs(_level_error(p, z_true, shift)) < 0.03, (deg, k)


@pytest.mark.slow
def test_thin_floor_without_support_runs_on_gaussians() -> None:
    means, sparse, cams, z_true, shift = _thin_cloud()
    p = fit_floor(means, z_true, above=cams)
    assert p.path == "thin_floor"
    assert p.support_used is False
    assert _tilt(p, z_true) < 1.0
    assert abs(_level_error(p, z_true, shift)) < 0.06
    few = fit_floor(means, z_true, above=cams, support=sparse[:50])  # under THIN_FLOOR_MIN_SUPPORT: ignored
    _assert_same(few, p)
    assert few.support_used is False
    with_nan = fit_floor(means, z_true, above=cams, support=np.concatenate([sparse, np.full((7, 3), np.nan)]))
    _assert_same(with_nan, fit_floor(means, z_true, above=cams, support=sparse))


def test_thin_floor_edge_cases() -> None:
    from world2.proxy.planes import fit_thin_floor

    means, sparse, cams, z_true, shift = _thin_cloud()
    p = fit_floor(means, z_true, support=sparse)  # no `above`
    assert _tilt(p, z_true) < 1.0
    assert abs(_level_error(p, z_true, shift)) < 0.03
    p = fit_floor(np.tile([[1.0, 2.0, 3.0]], (20, 1)))  # degenerate heights
    assert p.path == "thin_floor"
    assert np.allclose(p.normal, [0, 0, 1])
    assert abs(p.offset + 3.0) < 1e-9
    assert p.band == 0.0
    assert p.inliers == 20
    with pytest.raises(ValueError, match="below every camera"):
        fit_floor(means, z_true, above=np.array([shift - 100.0 * z_true]), support=sparse)
    direct = fit_thin_floor(sparse, z_true, cams)
    via = fit_floor(means, z_true, above=cams, support=sparse)
    assert np.array_equal(direct.normal, via.normal)
    assert direct.offset == via.offset
    assert direct.inliers == via.inliers
    assert direct.band == via.band


def test_floor_fit_diagnostics_keys_and_warnings() -> None:
    means, sparse, cams, z_true, shift = _thin_cloud()
    p = fit_floor(means, z_true, above=cams, support=sparse)
    d = floor_fit_diagnostics(p, z_true, cams, sparse, "sparse_points")
    assert set(d) == {
        "path",
        "fit_points",
        "check_points",
        "n_check_points",
        "inliers",
        "tilt_deg",
        "band",
        "camera_height_median",
        "camera_height_spread",
        "below_frac",
        "warnings",
    }
    assert d["path"] == "thin_floor"
    assert d["fit_points"] == "sparse_points"
    assert d["check_points"] == "sparse_points"
    assert d["n_check_points"] == 3000
    assert d["warnings"] == []
    assert d["below_frac"] < 0.10
    assert 1.30 < d["camera_height_median"] < 1.50
    assert d["camera_height_spread"] < 0.2
    assert d["band"] > 0
    assert d["tilt_deg"] < 1.0
    json.dumps(d)
    # a plane 1.0 above the true floor: the floor points lie under it
    d = floor_fit_diagnostics(Plane(z_true, -(z_true @ shift + 1.0), 0), z_true, cams, sparse, "sparse_points")
    assert "points_below_floor" in d["warnings"]
    assert d["band"] is None
    assert d["path"] == "candidate"
    # a plane 5.0 above: every camera lies under it
    d = floor_fit_diagnostics(Plane(z_true, -(z_true @ shift + 5.0), 0), z_true, cams, sparse, "sparse_points")
    assert d["warnings"] == ["cameras_below_floor"]
    assert d["below_frac"] is None
    assert d["camera_height_spread"] is None
    p = fit_floor(means, z_true, above=cams)
    d = floor_fit_diagnostics(p, z_true, cams, means, "gaussians")
    assert d["warnings"] == ["thin_floor_on_gaussians"]
    assert d["fit_points"] == "gaussians"


def test_load_floor_support(tmp_path: Path) -> None:
    from world2.proxy.planes import load_floor_support

    _means, sparse, _cams, _z, _shift = _thin_cloud()
    assert load_floor_support(tmp_path / "none") is None
    ok = tmp_path / "ok"
    ok.mkdir()
    save_npz(ok / "points.npz", xyz=sparse.astype(np.float32), rgb=np.zeros((3000, 3), np.uint8))
    result = load_floor_support(ok)
    assert result is not None
    assert result.dtype == np.float64
    assert result.shape == (3000, 3)
    assert np.allclose(result, sparse, atol=1e-5)
    few = tmp_path / "few"
    few.mkdir()
    save_npz(few / "points.npz", xyz=sparse[:99], rgb=np.zeros((99, 3), np.uint8))
    assert load_floor_support(few) is None
    nan = tmp_path / "nan"
    nan.mkdir()
    save_npz(
        nan / "points.npz", xyz=np.concatenate([sparse, np.full((7, 3), np.nan)]), rgb=np.zeros((3007, 3), np.uint8)
    )
    result = load_floor_support(nan)
    assert result is not None
    assert result.shape == (3000, 3)
    assert np.isfinite(result).all()
    flat = tmp_path / "flat"
    flat.mkdir()
    save_npz(flat / "points.npz", xyz=sparse.reshape(-1), rgb=np.zeros((3000, 3), np.uint8))
    assert load_floor_support(flat) is None
    rgb_only = tmp_path / "rgb_only"
    rgb_only.mkdir()
    save_npz(rgb_only / "points.npz", rgb=np.zeros((3000, 3), np.uint8))
    assert load_floor_support(rgb_only) is None


@pytest.mark.slow
def test_proxy_stage_records_floor_fit(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    stages.run(
        "capture",
        "simroom",
        {
            "source": {"kind": "simroom", "spacing": 0.25, "image_w": 64, "image_h": 48, "n_ring": 8, "n_corner": 0},
            "renderer": "cpu",
        },
        ws,
        TimeBudget.unlimited(),
    )
    stages.run(
        "recon",
        "simroom",
        {"backend": "cpu", "max_steps": 5, "checkpoint_every": 5, "init": "gt", "sh_degree": 0, "max_val_views": 1},
        ws,
        TimeBudget.unlimited(),
    )
    proxy_cfg = {"segmenter": "synthetic", "refine": False, "n_render_views": 1, "renderer": "cpu", "align": "floor"}
    stages.run("proxy", "simroom", proxy_cfg, ws, TimeBudget.unlimited())
    manifest1 = load_json(ws.artifacts / "proxy" / "simroom" / "manifest.json")
    d1 = manifest1["diagnostics"]["floor_fit"]
    assert d1["path"] == "candidate"
    assert d1["fit_points"] == "gaussians"
    assert d1["check_points"] == "gaussians"
    assert d1["band"] is None
    assert d1["tilt_deg"] < 1.0
    # the SimRoom floor is a 0.12 m slab whose underside is sampled: below_frac is about 0.138 there and
    # points_below_floor is expected, so nothing more is asserted on warnings or below_frac
    assert isinstance(d1["warnings"], list)

    ws2 = Workspace(tmp_path / "ws2")
    for st in ("capture", "recon"):
        shutil.copytree(ws.artifacts / st / "simroom", ws2.artifacts / st / "simroom")
    xyz = GaussianSet.load_pt(ws2.artifacts / "recon" / "simroom" / "splats.pt").means.numpy().astype(np.float64)[::4]
    save_npz(ws2.artifacts / "capture" / "simroom" / "points.npz", xyz=xyz, rgb=np.zeros((len(xyz), 3), np.uint8))
    stages.run("proxy", "simroom", proxy_cfg, ws2, TimeBudget.unlimited())
    d2 = load_json(ws2.artifacts / "proxy" / "simroom" / "manifest.json")["diagnostics"]["floor_fit"]
    assert d2["check_points"] == "sparse_points"
    assert d2["n_check_points"] == len(xyz)
    assert d2["path"] == "candidate"
    assert d2["fit_points"] == "gaussians"
    assert d2["inliers"] == d1["inliers"]
    assert d2["tilt_deg"] == d1["tilt_deg"]
    n1 = load_json(ws.artifacts / "proxy" / "simroom" / "metrics.json")["n_objects"]
    n2 = load_json(ws2.artifacts / "proxy" / "simroom" / "metrics.json")["n_objects"]
    assert n1 == n2
