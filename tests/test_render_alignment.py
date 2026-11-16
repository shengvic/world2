"""Independent reference depths use camera-z and retain missing rendered surfaces."""

import numpy as np
import pytest

from world2.common.camera import Camera
from world2.proxy.program import BoxShape, Pose, Room, SceneObject, SceneProgram


def test_ray_box_reference_depth_and_moved_id() -> None:
    from world2.eval.render_alignment import reference_frame

    program = SceneProgram(
        name="boxes",
        room=Room.open_ground([[-4, -4], [4, -4], [4, 4], [-4, 4]]),
        objects=[
            SceneObject(
                id=7,
                name="box",
                cls="box",
                shape=BoxShape(size=[2, 2, 2]),
                pose=Pose(pos=[0, 0, 4]),
                mobility="dynamic",
            )
        ],
    )
    cam = Camera("c", 3, 3, 10, 10, 1.5, 1.5, np.eye(3), np.zeros(3))
    depth, seg = reference_frame(program, cam)
    assert np.allclose(depth, 3.0)  # off-centre rays are longer, but camera-z stays 3
    assert np.all(seg == 7)
    moved, _ = reference_frame(program, cam, {7: (np.array([0, 0, 5]), np.array([1, 0, 0, 0]))})
    assert np.allclose(moved, 4.0)


def test_alignment_penalizes_missing_depth_and_wrong_ids() -> None:
    from world2.eval.render_alignment import alignment_metrics

    ref = np.full((2, 2), 2.0)
    seg = np.full((2, 2), 7)
    good = alignment_metrics(ref + 0.01, seg, ref, seg)
    assert good["depth_gate_ok"] and good["median_depth_error_m"] == pytest.approx(0.01)
    assert good["object_iou"]["7"] == 1.0
    missing = alignment_metrics(np.zeros((2, 2)), np.full((2, 2), -1), ref, seg)
    assert not missing["depth_gate_ok"] and missing["depth_coverage"] == 0
    assert missing["object_iou"]["7"] == 0
    empty = alignment_metrics(ref, seg, np.zeros((2, 2)), np.full((2, 2), -1))
    assert not empty["depth_gate_ok"] and empty["n_reference_pixels"] == 0
