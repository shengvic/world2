"""S3 slice 1: the edit file `world2.edits/1`, `apply_edits` and the placement report (S3-A1, A2, A3, A7).

Ground-truth `simroom_program()` only, no rendering. IDs are the indices of `SIMROOM_OBJECTS`:
chair 2, cabinet 3, table 4, bin 6, box 7; the input `max_id` is 7.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2.capture.synthetic import simroom_program
from world2.common.io import sha256_file
from world2.proxy.edit import (
    EditError,
    EditFile,
    OBox,
    apply_edits,
    box_of,
    edited_ids,
    lineage,
    overlap_depth,
    placement_report,
)
from world2.proxy.program import BoxShape, Joint, Pose, Room, SceneObject, SceneProgram
from world2.sim.world import World

BOX_MOVE = {"op": "move", "id": 7, "by": {"dpos": [0.6, -0.6]}}


def _file(program: SceneProgram, ops: list[dict[str, Any]], name: str = "t") -> EditFile:
    return EditFile.model_validate(
        {"schema": "world2.edits/1", "scene": program.name, "name": name, "base_program_sha": program.sha(), "ops": ops}
    )


def _apply(program: SceneProgram, ops: list[dict[str, Any]]) -> SceneProgram:
    return apply_edits(program, _file(program, ops))


def _dump_without_meta(p: SceneProgram) -> dict[str, Any]:
    d = p.model_dump(mode="json")
    d.pop("meta")
    return d


def _quat_axis_angle(axis: list[float], deg: float) -> list[float]:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    h = np.deg2rad(deg) / 2
    return [float(np.cos(h)), *(float(x) for x in np.sin(h) * a)]


def _with_pose(program: SceneProgram, oid: int, pos: list[float], quat: list[float] | None = None) -> SceneProgram:
    out = program.copy_with()
    o = out.object_by_id(oid)
    o.pose = Pose(pos=pos, quat=quat if quat is not None else o.pose.quat)
    return out


# ---- apply_edits: the four ops (S3-A1) --------------------------------------------------------


def test_move_changes_one_pose_only() -> None:
    before = simroom_program()
    after = _apply(before, [{"op": "move", "id": 2, "to": {"pos": [1.5, 0.2, 0.45], "yaw_deg": 45}}])
    assert after.object_by_id(2).pose.pos == [1.5, 0.2, 0.45]
    assert abs(after.object_by_id(2).pose.yaw - np.pi / 4) < 1e-9
    b, a = before.model_dump(mode="json"), after.model_dump(mode="json")
    assert a["room"] == b["room"] and a["robots"] == b["robots"]
    for ob, oa in zip(b["objects"], a["objects"], strict=True):
        if ob["id"] == 2:
            ob.pop("pose"), oa.pop("pose")
        assert ob == oa
    assert edited_ids(before, after) == {"moved": [2], "removed": [], "created": [], "untouched": [0, 1, 3, 4, 5, 6, 7]}


def test_move_by_and_two_number_pos_keep_height() -> None:
    before = simroom_program()
    after = _apply(
        before,
        [{"op": "move", "id": 2, "to": {"pos": [1.0, 0.5]}}, {"op": "move", "id": 7, "by": {"dyaw_deg": 90}}],
    )
    chair_b, chair_a = before.object_by_id(2), after.object_by_id(2)
    assert chair_a.pose.pos == [1.0, 0.5, chair_b.pose.pos[2]]
    assert chair_a.pose.quat == chair_b.pose.quat
    box_b, box_a = before.object_by_id(7), after.object_by_id(7)
    assert box_a.pose.pos == box_b.pose.pos
    assert abs(box_a.pose.yaw - (box_b.pose.yaw + np.pi / 2)) < 1e-9


def test_remove_deletes_one_object() -> None:
    before = simroom_program()
    after = _apply(before, [{"op": "remove", "id": 6}])
    assert [o.id for o in after.objects] == [0, 1, 2, 3, 4, 5, 7]
    assert _dump_without_meta(after)["objects"] == [o for o in _dump_without_meta(before)["objects"] if o["id"] != 6]
    assert edited_ids(before, after)["removed"] == [6]


def test_duplicate_and_add_get_max_plus_one_and_two() -> None:
    before = simroom_program()
    add = {
        "op": "add",
        "object": {"name": "crate", "cls": "box", "shape": {"type": "box", "size": [0.3, 0.3, 0.3]},
                   "pose": {"pos": [0.5, 1.8, 0.15], "yaw_deg": 0}},
    }  # fmt: skip
    after = _apply(before, [{"op": "duplicate", "id": 7, "to": {"pos": [0.2, 1.5]}}, add])
    assert [o.id for o in after.objects] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    src, copy, crate = after.object_by_id(7), after.object_by_id(8), after.object_by_id(9)
    assert copy.source == "edit" and crate.source == "edit"
    for field in ("shape", "cls", "mass", "mobility", "color", "friction"):
        assert getattr(copy, field) == getattr(src, field)
    assert copy.name == "box_8" and copy.pose.pos == [0.2, 1.5, src.pose.pos[2]]
    assert crate.name == "crate" and crate.mobility == "dynamic" and crate.shape.size == [0.3, 0.3, 0.3]
    assert edited_ids(before, after)["created"] == [8, 9]


def test_input_program_and_file_hash_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "scene_program.json"
    simroom_program().save(path)
    file_sha = sha256_file(path)
    before = SceneProgram.load(path)
    dump = before.model_dump(mode="json")
    _apply(before, [{"op": "move", "id": 2, "by": {"dpos": [0.1, 0.0]}}, {"op": "remove", "id": 6}])
    assert before.model_dump(mode="json") == dump
    assert sha256_file(path) == file_sha


# ---- new IDs and the meta.edit contract -------------------------------------------------------

ADD = {
    "op": "add",
    "object": {"name": "crate", "cls": "box", "shape": {"type": "box", "size": [0.3, 0.3, 0.3]},
               "pose": {"pos": [0.5, 1.8, 0.15]}},
}  # fmt: skip


def test_new_ids_skip_removed_maximum() -> None:
    after = _apply(simroom_program(), [{"op": "remove", "id": 7}, ADD])
    assert [o.id for o in after.objects][-1] == 8 and 7 not in [o.id for o in after.objects]


def test_remove_all_then_add_skips_every_retired_id() -> None:
    before = simroom_program()
    after = _apply(before, [*({"op": "remove", "id": o.id} for o in before.objects), ADD])
    assert [o.id for o in after.objects] == [8]


def test_chained_file_reads_meta_max_id() -> None:
    first = _apply(simroom_program(), [{"op": "remove", "id": 7}])
    assert first.meta["edit"]["max_id"] == 7
    second = _apply(first, [ADD])
    assert [o.id for o in second.objects][-1] == 8
    third = _apply(second, [{"op": "remove", "id": 8}, ADD])
    assert [o.id for o in third.objects][-1] == 9


def _ruling6_ops() -> list[dict[str, Any]]:
    return [
        {"op": "move", "id": 7, "by": {"dpos": [0.2, 0.0]}},
        {"op": "duplicate", "id": 7, "by": {"dpos": [0.6, 0.0]}},
        ADD,
        ADD,
        {"op": "remove", "id": 10},
    ]


def test_meta_edit_contract() -> None:
    before = simroom_program()
    edits = _file(before, _ruling6_ops(), name="demo")
    after = apply_edits(before, edits)
    assert after.version == 1 and after.meta["synthetic"] is True
    meta = after.meta["edit"]
    assert set(meta) == {"name", "edits_sha", "base_program_sha", "max_id", "ops", "created", "transient"}
    assert meta["name"] == "demo" and meta["edits_sha"] == edits.sha() and meta["base_program_sha"] == before.sha()
    assert meta["ops"] == [
        {"index": 0, "kind": "move", "id": 7, "new_id": None},
        {"index": 1, "kind": "duplicate", "id": 7, "new_id": 8},
        {"index": 2, "kind": "add", "id": None, "new_id": 9},
        {"index": 3, "kind": "add", "id": None, "new_id": 10},
        {"index": 4, "kind": "remove", "id": 10, "new_id": None},
    ]
    assert meta["max_id"] == 10
    assert meta["created"] == {"8": {"from": 7, "root": 7}, "9": {"from": None, "root": None}}
    assert meta["transient"] == [10]
    assert lineage(after) == {"created": meta["created"], "transient": [10]}
    json.dumps(after.meta)  # JSON-serialisable as is


def test_duplicate_of_created_object_records_root() -> None:
    p = simroom_program()
    a = _apply(p, [ADD, {"op": "duplicate", "id": 8, "by": {"dpos": [0.5, 0.0]}}])
    assert a.meta["edit"]["created"]["9"] == {"from": 8, "root": None}
    b = _apply(
        p,
        [
            {"op": "duplicate", "id": 7, "by": {"dpos": [0.5, 0.0]}},
            {"op": "duplicate", "id": 8, "by": {"dpos": [1, 0]}},
        ],
    )
    assert b.meta["edit"]["created"]["9"] == {"from": 8, "root": 7}


# ---- chains [review 2, C3] ---------------------------------------------------------------------


def test_add_then_remove_is_transient() -> None:
    before = simroom_program()
    after = _apply(before, [ADD, {"op": "remove", "id": 8}])
    meta = after.meta["edit"]
    assert meta["transient"] == [8] and meta["created"] == {} and meta["max_id"] == 8
    assert _dump_without_meta(after) == _dump_without_meta(before)
    assert [o.id for o in _apply(after, [ADD]).objects][-1] == 9


def test_duplicate_then_remove_copy_is_transient() -> None:
    before = simroom_program()
    after = _apply(before, [{"op": "duplicate", "id": 7, "by": {"dpos": [0.5, 0]}}, {"op": "remove", "id": 8}])
    assert after.meta["edit"]["transient"] == [8] and after.meta["edit"]["created"] == {}
    assert after.object_by_id(7) == before.object_by_id(7)


def test_add_duplicate_remove_source_keeps_copy_with_null_root() -> None:
    after = _apply(
        simroom_program(),
        [ADD, {"op": "duplicate", "id": 8, "to": {"pos": [1.0, 1.8]}}, {"op": "remove", "id": 8}],
    )
    meta = after.meta["edit"]
    assert meta["transient"] == [8] and meta["created"] == {"9": {"from": 8, "root": None}}
    assert after.object_by_id(9).pose.pos == [1.0, 1.8, 0.15]
    assert 8 not in [o.id for o in after.objects]


def test_duplicate_then_remove_source_keeps_root() -> None:
    after = _apply(
        simroom_program(), [{"op": "duplicate", "id": 7, "by": {"dpos": [0.5, 0]}}, {"op": "remove", "id": 7}]
    )
    assert after.meta["edit"]["created"] == {"8": {"from": 7, "root": 7}}
    assert 7 not in [o.id for o in after.objects]


def test_transient_ids_never_reused() -> None:
    after = _apply(simroom_program(), [ADD, {"op": "remove", "id": 8}, ADD])
    assert [o.id for o in after.objects][-1] == 9
    assert after.meta["edit"]["transient"] == [8]


# ---- determinism and the hash binding (S3-A3) --------------------------------------------------


def test_same_file_twice_is_byte_identical(tmp_path: Path) -> None:
    p = simroom_program()
    ops = [*_ruling6_ops(), {"op": "move", "id": 2, "to": {"pos": [1.0, 0.5], "quat": [0.995, 0, 0, 0.0998]}}]
    edits = _file(p, ops)
    apply_edits(p, edits).save(tmp_path / "a.json")
    apply_edits(p, edits).save(tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_apply_to_own_output_fails_hash_check() -> None:
    p = simroom_program()
    edits = _file(p, [BOX_MOVE])
    after = apply_edits(p, edits)
    with pytest.raises(EditError) as err:
        apply_edits(after, edits)
    assert p.sha() in str(err.value) and after.sha() in str(err.value)


# ---- the set op (S3-R10) ------------------------------------------------------------------------


def _set_error(program: SceneProgram, tmp_path: Path, ops: list[dict[str, Any]]) -> str:
    path = tmp_path / "bad.json"
    raw = {"schema": "world2.edits/1", "scene": program.name, "name": "bad", "base_program_sha": program.sha()}
    path.write_text(json.dumps({**raw, "ops": ops}))
    with pytest.raises(EditError) as err:
        apply_edits(program, EditFile.load(path))
    return str(err.value)


def test_set_changes_only_named_fields() -> None:
    before = simroom_program()
    after = _apply(before, [{"op": "set", "id": 7, "name": "crate", "mass": 2.5, "color": [0.1, 0.2, 0.3]}])
    want = _dump_without_meta(before)
    for o in want["objects"]:
        if o["id"] == 7:
            o.update(name="crate", mass=2.5, color=[0.1, 0.2, 0.3])
    assert _dump_without_meta(after) == want
    assert edited_ids(before, after)["moved"] == []
    op = after.meta["edit"]["ops"][0]
    assert op == {"index": 0, "kind": "set", "id": 7, "new_id": None, "fields": ["name", "mass", "color"]}
    assert after.meta["edit"]["created"] == {} and after.meta["edit"]["max_id"] == 7


def test_set_class_is_a_manual_class() -> None:
    after = _apply(simroom_program(), [{"op": "set", "id": 7, "cls": "crate"}])
    assert (after.object_by_id(7).cls, after.object_by_id(7).cls_source) == ("crate", "manual")
    assert after.object_by_id(7).cls_confidence is None


def test_set_requires_a_field(tmp_path: Path) -> None:
    msg = _set_error(simroom_program(), tmp_path, [{"op": "set", "id": 7}])
    assert "op 0 set: nothing to set" in msg


def test_set_mass_must_be_positive(tmp_path: Path) -> None:
    for mass in (0, -1.0):
        assert "mass" in _set_error(simroom_program(), tmp_path, [{"op": "set", "id": 7, "mass": mass}])


def test_add_mass_must_be_positive(tmp_path: Path) -> None:
    """Final review M3: an `add` refuses a zero or negative mass, as `set` does; the default (1 kg) stays."""
    for mass in (0, -1.0):
        op = {**ADD, "object": {**ADD["object"], "mass": mass}}
        assert "mass" in _set_error(simroom_program(), tmp_path, [op])
    assert _apply(simroom_program(), [ADD]).objects[-1].mass == 1.0


@pytest.mark.parametrize("color", [[0.1, 0.2], [0.1, 0.2, 1.5], [-0.1, 0.2, 0.3]], ids=["short", "high", "low"])
def test_set_color_must_be_three_numbers_in_unit_range(tmp_path: Path, color: list[float]) -> None:
    assert "color" in _set_error(simroom_program(), tmp_path, [{"op": "set", "id": 7, "color": color}])


def test_set_unknown_field_rejected(tmp_path: Path) -> None:
    assert "size" in _set_error(simroom_program(), tmp_path, [{"op": "set", "id": 7, "size": [1, 1, 1]}])


def test_set_unknown_and_articulated_mobility_errors(tmp_path: Path) -> None:
    assert "op 0 set" in (msg := _set_error(simroom_program(), tmp_path, [{"op": "set", "id": 99, "mass": 1}]))
    assert "99" in msg
    msg = _set_error(_articulated_program(), tmp_path, [{"op": "set", "id": 3, "mobility": "static"}])
    assert "op 0 set" in msg and "3" in msg and "articulated" in msg
    _apply(_articulated_program(), [{"op": "set", "id": 3, "name": "wardrobe"}])  # other fields are fine


def test_set_dynamic_to_static_changes_world_bodies() -> None:
    before = simroom_program()
    after = _apply(before, [{"op": "set", "id": 7, "mobility": "static"}])
    assert len(World.from_program(before).obj_body) == 3
    bodies = World.from_program(after).obj_body
    assert len(bodies) == 2 and 7 not in bodies


# ---- strict validation (S3-A2) -----------------------------------------------------------------


def _articulated_program() -> SceneProgram:
    p = simroom_program()
    cab = p.object_by_id(3)
    cab.mobility = "articulated"
    cab.joint = Joint(type="hinge", axis=[0, 0, 1], range=[0.0, 1.5])
    return p


def _mesh_add() -> dict[str, Any]:
    return {
        "op": "add",
        "object": {"name": "m", "cls": "box", "shape": {"type": "mesh", "visual": "a.obj", "size": [0.2, 0.2, 0.2]},
                   "pose": {"pos": [0.5, 1.8, 0.1]}},
    }  # fmt: skip


CASES: list[tuple[str, dict[str, Any], list[str]]] = [
    ("wrong_hash", {"base_program_sha": "0" * 64}, ["base_program_sha", "0" * 64]),
    ("unknown_id", {"ops": [{"op": "move", "id": 99, "by": {"dpos": [0.1, 0]}}]}, ["op 0 move", "99"]),
    ("removed_earlier", {"ops": [{"op": "remove", "id": 7}, BOX_MOVE]}, ["op 1 move", "7", "removed"]),
    (
        "move_to_and_by",
        {"ops": [{"op": "move", "id": 7, "to": {"pos": [0, 0]}, "by": {"dpos": [0.1, 0]}}]},
        ["op 0 move", "to", "by"],
    ),
    ("unknown_top_field", {"comment": "hi"}, ["comment"]),
    ("unknown_op_field", {"ops": [{**BOX_MOVE, "speed": 1}]}, ["speed"]),
    (
        "unknown_shape_field",
        {"ops": [{"op": "add", "object": {**ADD["object"], "shape": {"type": "box", "size": [1, 1, 1], "colour": 1}}}]},
        ["colour"],
    ),
    ("wrong_schema", {"schema": "world2.edits/2"}, ["schema"]),
    ("mesh_add", {"ops": [_mesh_add()]}, ["op 0 add", "mesh"]),
    ("pos_four_numbers", {"ops": [{"op": "move", "id": 7, "to": {"pos": [0, 0, 0, 0]}}]}, ["op 0 move", "pos"]),
    (
        "articulated_move",
        {"ops": [{"op": "move", "id": 3, "by": {"dpos": [0.1, 0]}}]},
        ["op 0 move", "3", "articulated"],
    ),
]


@pytest.mark.parametrize(("case", "patch", "tokens"), CASES, ids=[c[0] for c in CASES])
def test_validation_errors_name_the_problem(
    tmp_path: Path, case: str, patch: dict[str, Any], tokens: list[str]
) -> None:
    program = _articulated_program() if case == "articulated_move" else simroom_program()
    raw = {"schema": "world2.edits/1", "scene": "simroom", "name": "bad", "base_program_sha": program.sha()}
    raw["ops"] = [BOX_MOVE]
    raw.update(patch)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(EditError) as err:
        apply_edits(program, EditFile.load(path))
    for token in tokens:
        assert token in str(err.value), (token, str(err.value))


def test_editfile_roundtrip_and_sha(tmp_path: Path) -> None:
    p = simroom_program()
    edits = _file(p, _ruling6_ops())
    edits.save(tmp_path / "e.json")
    text = (tmp_path / "e.json").read_text()
    assert text.endswith("\n") and '"schema": "world2.edits/1"' in text
    back = EditFile.load(tmp_path / "e.json")
    assert back == edits and back.sha() == edits.sha()
    raw = json.loads(text)
    reordered = {k: raw[k] for k in reversed(list(raw))}
    (tmp_path / "r.json").write_text(json.dumps(reordered, indent=4))
    assert EditFile.load(tmp_path / "r.json").sha() == edits.sha()


# ---- SAT ---------------------------------------------------------------------------------------


def _obox(c: list[float], half: list[float], quat: list[float] | None = None) -> OBox:
    pose = Pose(pos=c, quat=quat or [1.0, 0.0, 0.0, 0.0])
    return OBox(c=np.asarray(c, dtype=np.float64), axes=pose.matrix()[:3, :3], half=np.asarray(half, dtype=np.float64))


def test_sat_containment_gives_positive_depth() -> None:
    assert overlap_depth(_obox([0, 0, 0], [0.1] * 3), _obox([0, 0, 0], [0.5] * 3)) >= 0.2
    assert overlap_depth(_obox([0, 0, 0], [0.5] * 3), _obox([2, 0, 0], [0.5] * 3)) == 0.0
    q90 = _quat_axis_angle([0, 0, 1], 90)
    d = overlap_depth(_obox([0, 0, 0], [0.5, 0.2, 0.3]), _obox([0.3, 0, 0], [0.5, 0.2, 0.3], q90))
    assert np.isfinite(d) and d > 0


TILT = _quat_axis_angle([1, 1, 0], 30)


def test_sat_tilted_box() -> None:
    tilted = _obox([0, 0, 0], [0.2, 0.3, 0.4], TILT)
    assert overlap_depth(tilted, _obox([0, 0, 0], [0.1] * 3)) == pytest.approx(0.3354, abs=1e-3)
    assert overlap_depth(tilted, _obox([3, 0, 0], [0.1] * 3)) == 0.0
    high = _obox([0, 0, 0.5], [0.2, 0.3, 0.4], TILT)
    z = high.corners()[:, 2]
    assert z.min() == pytest.approx(-0.0232, abs=1e-3) and z.max() == pytest.approx(1.0232, abs=1e-3)
    assert not high.is_level()
    p = simroom_program()
    box = p.object_by_id(7)
    box.shape = BoxShape(size=[0.4, 0.6, 0.8])
    box.pose = Pose(pos=[-0.5, 1.5, 0.5], quat=TILT)
    rep = placement_report(p, [7])["objects"]["7"]
    assert rep["gap_m"] < -0.02 and rep["possible"] is False


# ---- placement (S3-A7) -------------------------------------------------------------------------


def test_placement_ceiling() -> None:
    p = simroom_program()
    p.room.ceiling_height = 2.0
    high = _with_pose(p, 7, [-0.5, 1.5, 1.9])
    rep = placement_report(high, [7])
    assert rep["objects"]["7"]["below_ceiling"] is False and rep["possible"] is False
    low = _with_pose(p, 7, [-0.5, 1.5, 1.7])
    assert placement_report(low, [7])["objects"]["7"]["below_ceiling"] is True
    high.room.ceiling_height = None
    assert placement_report(high, [7])["objects"]["7"]["below_ceiling"] is True


def test_tilted_object_is_never_a_supporter() -> None:
    p = simroom_program()
    on_table = _with_pose(p, 7, [0.0, -0.4, 0.65])
    assert placement_report(on_table, [7])["objects"]["7"]["supported_by"] == "object:4"
    tilted = _with_pose(on_table, 4, on_table.object_by_id(4).pose.pos, _quat_axis_angle([1, 0, 0], 10))
    assert placement_report(tilted, [7])["objects"]["7"]["supported_by"] is None


def test_tilted_edited_object_needs_floor() -> None:
    support = SceneObject(
        id=0, name="s", cls="table", shape=BoxShape(size=[1.0, 1.0, 0.45]), pose=Pose(pos=[0, 0, 0.225])
    )
    bar = SceneObject(
        id=1,
        name="bar",
        cls="box",
        shape=BoxShape(size=[1.0, 0.2, 0.2]),
        pose=Pose(pos=[0.8, 0.0, 0.874264], quat=_quat_axis_angle([0, 1, 0], 45)),
    )
    room = Room.rectangle(-3.0, 3.0, -2.5, 2.5)
    p = SceneProgram(name="t", room=room, objects=[support, bar])
    assert box_of(bar).corners()[:, 2].min() == pytest.approx(0.45, abs=1e-5)
    rep = placement_report(p, [1])["objects"]["1"]
    assert rep["supported_by"] is None and rep["support_reason"] == "tilted_object_needs_floor"
    assert rep["possible"] is False
    level = _with_pose(p, 1, [0.0, 0.0, 0.55], [1.0, 0.0, 0.0, 0.0])
    rep = placement_report(level, [1])["objects"]["1"]
    assert rep["supported_by"] == "object:0" and rep["support_reason"] is None
    down = _with_pose(p, 1, [0.8, 0.0, 0.874264 - 0.45])
    assert placement_report(down, [1])["objects"]["1"]["supported_by"] == "floor"


def test_placement_object_in_wall_reports_overlap() -> None:
    before = simroom_program()
    after = _apply(before, [{"op": "move", "id": 4, "to": {"pos": [3.0, -0.4]}}])
    assert after.object_by_id(4).pose.pos == [3.0, -0.4, before.object_by_id(4).pose.pos[2]]
    dump = after.model_dump(mode="json")
    rep = placement_report(after, [4])
    assert after.model_dump(mode="json") == dump
    obj = rep["objects"]["4"]
    assert obj["max_overlap_m"] > 0.4 and obj["possible"] is False and rep["possible"] is False
    assert any(o["with"].startswith("wall:") for o in obj["overlaps"])
    assert rep["tolerances"] == {"overlap_m": 0.005, "support_m": 0.02, "ceiling_m": 0.005}


def test_placement_floating_unsupported() -> None:
    after = _apply(simroom_program(), [{"op": "move", "id": 7, "to": {"pos": [-0.5, 1.5, 0.6]}}])
    obj = placement_report(after, [7])["objects"]["7"]
    assert obj["supported_by"] is None and obj["support_reason"] is None
    assert obj["gap_m"] == pytest.approx(0.4, abs=1e-6) and obj["possible"] is False


def test_placement_on_top_of_object_is_supported() -> None:
    after = _apply(simroom_program(), [{"op": "move", "id": 7, "to": {"pos": [0.0, -0.4, 0.65]}}])
    assert placement_report(after, [7])["objects"]["7"]["supported_by"] == "object:4"


def test_placement_clean_move_is_possible() -> None:
    after = _apply(simroom_program(), [BOX_MOVE])
    rep = placement_report(after, [7])
    obj = rep["objects"]["7"]
    assert rep["possible"] is True and obj["possible"] is True and obj["overlaps"] == []
    assert obj["supported_by"] == "floor" and obj["inside_floor"] is True and obj["below_ceiling"] is True
