import numpy as np
import pytest

from world2.capture.synthetic import simroom_program
from world2.eval.sim_sanity import sim_sanity
from world2.proxy.compile_mjcf import compile_mjcf
from world2.proxy.program import BoxShape, Joint, Pose, SceneObject, SceneProgram
from world2.sim.world import World


def test_program_roundtrip_and_sha(tmp_path) -> None:  # type: ignore[no-untyped-def]
    prog = simroom_program()
    prog.save(tmp_path / "p.json")
    back = SceneProgram.load(tmp_path / "p.json")
    assert back.sha() == prog.sha() and len(back.objects) == 8
    assert back.object_by_name("bed").cls == "bed"
    geo = prog.to_mundo_geometry()
    boxes = [g for g in geo if g["layer"] == "objects"]
    assert len(boxes) == 8 and len(boxes[0]["vertices"]) == 8 and len(boxes[0]["faces"]) == 12
    assert {g["layer"] for g in geo} >= {"objects", "floor", "wall", "ceiling"}


def test_program_validation() -> None:
    with pytest.raises(ValueError):
        SceneProgram(
            objects=[
                SceneObject(id=1, name="a", cls="box", shape=BoxShape(size=[1, 1, 1])),
                SceneObject(id=1, name="b", cls="box", shape=BoxShape(size=[1, 1, 1])),
            ]
        )
    with pytest.raises(ValueError):
        SceneObject(id=0, name="d", cls="drawer", shape=BoxShape(size=[1, 1, 1]), mobility="articulated")
    o = SceneObject(
        id=0,
        name="d",
        cls="drawer",
        shape=BoxShape(size=[0.4, 0.5, 0.2]),
        mobility="articulated",
        joint=Joint(type="slide", axis=[0, 1, 0], range=[0, 0.3]),
        pose=Pose.from_yaw([0, 0, 0.5], 0.5),
    )
    assert abs(o.pose.yaw - 0.5) < 1e-9


def test_mjcf_loads_and_settles() -> None:
    prog = simroom_program()
    xml = compile_mjcf(prog, prog.robots[0])
    assert "mocap" in xml and 'name="obj_2"' in xml and "freejoint" in xml
    w = World.from_program(prog)
    rep = w.settle(1.0)
    assert rep.max_penetration < 0.005 and rep.max_speed < 0.05
    assert len(w.obj_body) == 3  # chair, bin, box are dynamic
    pos, yaw = w.robot_pose()
    w.set_robot_pose(np.array([0.5, 0.5, 0.0]), 1.0)
    pos2, yaw2 = w.robot_pose()
    assert np.allclose(pos2, [0.5, 0.5, 0.0]) and abs(yaw2 - 1.0) < 1e-6


def test_push_moves_object_and_is_deterministic() -> None:
    prog = simroom_program()
    w1 = World.from_program(prog)
    w1.settle(0.5)
    before = w1.object_pose(7)[0].copy()  # box
    w1.push(7, np.array([4.0, 0.0, 0.0]))
    w1.advance(0.5)
    after = w1.object_pose(7)[0]
    assert after[0] - before[0] > 0.05
    w2 = World.from_program(prog)
    w2.settle(0.5)
    w2.push(7, np.array([4.0, 0.0, 0.0]))
    w2.advance(0.5)
    assert w1.state_hash() == w2.state_hash()


def test_sim_sanity_report() -> None:
    rep = sim_sanity(simroom_program(), settle_s=0.5)
    assert rep["ok"] and rep["deterministic"] and rep["n_dynamic"] == 3
