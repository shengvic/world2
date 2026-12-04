"""The overlap pass of ``settle_mobility``: a dynamic box that overlaps another box deeper than
``overlap_depth`` on every axis is fixed, whatever the two sizes and the neighbour's mobility."""

from collections.abc import Sequence

from world2.eval.sim_sanity import sim_sanity
from world2.proxy.objects import settle_mobility
from world2.proxy.program import BoxShape, Mobility, Pose, Room, SceneObject, SceneProgram

ZERO = {"on_floor": 0, "supported": 0, "fixed_unsupported": 0, "fixed_overlap": 0, "fixed_thin": 0}


def _box(i: int, size: Sequence[float], pos: Sequence[float], mobility: Mobility = "dynamic") -> SceneObject:
    return SceneObject(
        id=i,
        name=f"object_{i}",
        cls="object",
        shape=BoxShape(size=list(size)),
        pose=Pose.from_yaw(list(pos), 0.0),
        mobility=mobility,
    )


def test_dynamic_box_overlapping_a_smaller_static_box_is_fixed() -> None:
    objs = [
        _box(0, (0.4, 0.9, 0.5), (0.0, 0.0, 0.25)),  # large, on the floor, dynamic
        _box(1, (0.25, 0.2, 0.5), (-0.1, 0.35, 0.55), "static"),  # smaller, fixed, 0.2 m inside it
    ]
    settled, counts = settle_mobility(objs)
    assert [o.mobility for o in settled] == ["static", "static"]
    assert counts == {**ZERO, "on_floor": 1, "fixed_overlap": 1}


def test_overlapping_dynamic_pair_is_fixed_whole() -> None:
    objs = [
        _box(0, (0.6, 0.6, 0.5), (0.0, 0.0, 0.25)),
        _box(1, (0.4, 0.4, 0.4), (0.3, 0.0, 0.2)),  # 0.2 m inside box 0 along x
    ]
    settled, counts = settle_mobility(objs)
    assert [o.mobility for o in settled] == ["static", "static"]
    assert counts == {**ZERO, "on_floor": 2, "fixed_overlap": 2}
    # the order of the input does not matter
    settled_r, counts_r = settle_mobility(objs[::-1])
    assert [o.mobility for o in settled_r] == ["static", "static"] and counts_r == counts


def test_shallow_overlap_keeps_both_dynamic() -> None:
    objs = [
        _box(0, (0.6, 0.6, 0.5), (0.0, 0.0, 0.25)),
        _box(1, (0.4, 0.4, 0.4), (0.48, 0.0, 0.2)),  # 0.02 m along x: not deeper than overlap_depth
    ]
    settled, counts = settle_mobility(objs)
    assert [o.mobility for o in settled] == ["dynamic", "dynamic"]
    assert counts == {**ZERO, "on_floor": 2}


def test_box_resting_on_a_smaller_support_stays_dynamic() -> None:
    objs = [
        _box(0, (0.6, 0.6, 0.3), (0.0, 0.0, 0.15), "static"),  # support, volume 0.108
        _box(1, (0.5, 0.5, 0.6), (0.0, 0.0, 0.63)),  # volume 0.15, 3 cm above the support's top
    ]
    settled, counts = settle_mobility(objs)
    assert settled[1].mobility == "dynamic" and abs(settled[1].pose.pos[2] - 0.6) < 1e-9
    assert counts == {**ZERO, "on_floor": 1, "supported": 1}


def test_settled_overlap_does_not_launch_a_box() -> None:
    room = Room.rectangle(-3, 3, -2.5, 2.5, 2.6, 0.1)
    objs = [
        _box(0, (0.4, 0.9, 0.5), (0.0, 0.0, 0.25)),
        _box(1, (0.25, 0.2, 0.5), (-0.1, 0.35, 0.55), "static"),
        _box(2, (0.4, 0.4, 0.4), (2.0, 1.0, 0.2)),  # free on the floor: the one dynamic body left
    ]
    settled, _ = settle_mobility(objs)
    rep = sim_sanity(SceneProgram(name="t", room=room, objects=settled), settle_s=0.5)
    # box 2 sinks into its floor contact by a hair (1.3e-5 m), so `moved` is not empty: the fixed pair must not move
    assert rep["ok"] and rep["n_dynamic"] == 1
    assert not set(rep["moved"]) & {0, 1} and rep["max_speed"] <= 0.05
