import numpy as np

from world2.common.camera import Camera, interpolate_cameras, load_cameras, save_cameras
from world2.common.se3 import (
    invert,
    matrix_to_pose,
    pose_to_matrix,
    quat_from_yaw,
    quat_multiply,
    quat_slerp,
    quat_to_rotmat,
    rotmat_to_quat,
    transform_points,
    yaw_from_quat,
)


def test_quat_roundtrip() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_rotmat(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        q2 = rotmat_to_quat(R)
        assert np.allclose(quat_to_rotmat(q2), R, atol=1e-9)


def test_quat_multiply_matches_matrix_product() -> None:
    a, b = quat_from_yaw(0.3), rotmat_to_quat(quat_to_rotmat(np.array([0.9, 0.1, 0.2, 0.3])))
    assert np.allclose(quat_to_rotmat(quat_multiply(a, b)), quat_to_rotmat(a) @ quat_to_rotmat(b))
    assert abs(yaw_from_quat(quat_from_yaw(0.3)) - 0.3) < 1e-9


def test_pose_matrix_roundtrip_and_invert() -> None:
    T = pose_to_matrix(np.array([1.0, 2.0, 3.0]), quat_from_yaw(1.1))
    p, q = matrix_to_pose(T)
    assert np.allclose(pose_to_matrix(p, q), T)
    assert np.allclose(invert(T) @ T, np.eye(4), atol=1e-12)
    pts = np.random.default_rng(1).normal(size=(5, 3))
    assert np.allclose(transform_points(invert(T), transform_points(T, pts)), pts)
    assert np.allclose(quat_slerp(q, q, 0.5), q)


def test_look_at_projects_target_to_centre() -> None:
    cam = Camera.look_at("c", eye=[2.0, -3.0, 1.5], target=[0.0, 0.0, 0.5], w=96, h=72, fov_x_deg=70)
    uv, z = cam.project(np.array([[0.0, 0.0, 0.5]]))
    assert np.allclose(uv[0], [48, 36], atol=1e-6) and z[0] > 0
    assert np.allclose(cam.position, [2.0, -3.0, 1.5])
    assert np.allclose(cam.c2w @ cam.viewmat, np.eye(4), atol=1e-9)
    assert cam.up[2] > 0.5  # y axis points down → up vector points +z


def test_cameras_json_roundtrip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cams = [Camera.look_at(f"c{i}", [i, 0, 1], [0, 0, 0], 32, 24) for i in range(3)]
    save_cameras(tmp_path / "cameras.json", cams)
    back = load_cameras(tmp_path / "cameras.json")
    assert [c.name for c in back] == ["c0", "c1", "c2"]
    assert np.allclose(back[1].R, cams[1].R) and np.allclose(back[1].t, cams[1].t)
    path = interpolate_cameras(cams, 7)
    assert (
        len(path) == 7
        and np.allclose(path[0].position, cams[0].position)
        and np.allclose(path[-1].position, cams[-1].position)
    )
