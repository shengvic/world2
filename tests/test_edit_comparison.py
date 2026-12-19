"""S3-A13. Requests keep their order and denominator when an edit closes a passage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from world2.cli import app
from world2.common.io import load_json, save_json_strict, sha256_file
from world2.eval.edit_comparison import EditRequests, compare_edits
from world2.proxy.edit import EditFile
from world2.proxy.program import BoxShape, Pose, RobotSpec, Room, SceneObject, SceneProgram, Wall


def _scene() -> SceneProgram:
    robot = RobotSpec(pose=Pose(pos=[-2.0, -1.0, 0.0]))
    return SceneProgram(name="corridor", room=Room.rectangle(-3, 3, -2, 2), robots=[robot])


def _requests(program: SceneProgram) -> EditRequests:
    return EditRequests.model_validate(
        {
            "schema": "world2.edit-requests/1",
            "base_program_sha": program.sha(),
            "requests": [
                {"id": "across", "start": [-1.5, 0], "goal": [1.5, 0], "yaw": 0},
                {"id": "end", "start": [-1.5, 0], "goal": [0, 0], "yaw": 0},
                {"id": "start", "start": [0, 0], "goal": [1.5, 0], "yaw": 0},
                {"id": "ok", "start": [-1.6, 0], "goal": [-0.6, 0], "yaw": 0},
                {"id": "outside", "start": [-9.0, 1], "goal": [9.0, 1], "yaw": 0},
            ],
        }
    )


def _edit(program: SceneProgram, op: dict) -> EditFile:
    return EditFile.model_validate(
        {
            "schema": "world2.edits/1",
            "name": "test",
            "scene": program.name,
            "base_program_sha": program.sha(),
            "ops": [op],
        }
    )


def _block(program: SceneProgram, span: float = 3.9) -> EditFile:
    return _edit(
        program,
        {
            "op": "add",
            "object": {
                "name": "barrier",
                "cls": "wall",
                "shape": {"type": "box", "size": [0.2, span, 0.6]},
                "pose": {"pos": [0, 0, 0.3]},
                "mobility": "static",
            },
        },
    )


def test_blocking_edit_keeps_refusals_distinct_from_missed_goals() -> None:
    p = _scene()
    requests = _requests(p)
    report = compare_edits(p, _block(p), requests, max_frames=1)
    assert report["worlds"]["before"]["program_sha"] == p.sha() == requests.base_program_sha
    assert report["worlds"]["after"]["program_sha"] != p.sha()
    assert not p.objects
    assert report["counts"]["before"]["requested"] == report["counts"]["after"]["requested"] == 5
    assert report["counts"]["after"] == {
        "requested": 5,
        "reached": 0,
        "planned": 1,
        "missed": 1,
        "no_route": 1,
        "invalid_endpoint": 3,
        "refused": 4,
        "endpoint_reasons": {
            "start_blocked": 1,
            "goal_blocked": 1,
            "start_outside_grid": 1,
            "goal_outside_grid": 1,
        },
    }
    rows = report["pairs"]
    assert [p["request"] for p in rows] == [r.model_dump(mode="json") for r in requests.requests]
    assert rows[0]["before"]["status"] == "missed" and rows[0]["before"]["frames"] == 1
    assert rows[0]["after"]["status"] == "no_route" and rows[0]["request"]["opening_width_m"] is None
    for row in rows[:3]:
        assert row["route"] == "lost" and row["delta_m"] is None
        assert row["after"]["route_xy_m"] is None and row["after"]["frames"] == 0
    assert rows[3]["route"] == "same" and rows[3]["delta_m"] == 0
    assert rows[4]["route"] == "neither" and rows[4]["delta_m"] is None
    assert report["routes"] == {"same": 1, "changed": 0, "lost": 3, "gained": 0, "neither": 1}
    assert "pass" not in report and "gates" not in report


def test_doorway_refusal_preserves_the_known_opening_width() -> None:
    p = _scene()
    width = 0.82
    p.room.walls.append(Wall(p0=[0, -2], p1=[0, -width / 2], thickness=0.1))
    # Extend the divider from the opposite boundary, leaving exactly 82 cm clear.
    length = 2 - width / 2
    edit = _block(p, span=length).model_dump(mode="json", by_alias=True)
    edit["ops"][0]["object"]["pose"]["pos"][1] = 2 - length / 2
    data = _requests(p).model_dump(mode="json", by_alias=True)
    data["requests"] = [{**data["requests"][0], "opening_width_m": width}]
    report = compare_edits(p, EditFile.model_validate(edit), EditRequests.model_validate(data))
    row = report["pairs"][0]
    assert row["request"]["opening_width_m"] == width
    assert row["route"] == "lost" and row["after"]["status"] == "no_route"
    assert report["counts"]["after"]["requested"] == report["counts"]["after"]["refused"] == 1


def test_route_detour_and_gained_route_use_settled_grid_and_real_execution() -> None:
    p = _scene()
    requests = _requests(p)
    detour = compare_edits(p, _block(p, span=0.7), requests)
    row = detour["pairs"][0]
    assert row["route"] == "changed" and row["delta_m"] > 0
    assert row["before"]["reached"] and row["before"]["travelled_m"] > 2.5
    assert row["after"]["route_xy_m"][0] == row["request"]["start"]
    assert row["after"]["route_xy_m"][-1] == row["request"]["goal"]
    assert row["delta_m"] == pytest.approx(row["after"]["path_length_m"] - row["before"]["path_length_m"])
    # A box above the robot at t=0 falls to the floor. Only the rebuilt grid blocks the endpoint.
    p.objects.append(
        SceneObject(
            id=9,
            name="crate",
            cls="box",
            shape=BoxShape(size=[0.5, 0.5, 0.5]),
            pose=Pose(pos=[0.0, 0.0, 1.2]),
            mobility="dynamic",
        )
    )
    clear = compare_edits(p, _edit(p, {"op": "remove", "id": 9}), _requests(p))
    assert clear["worlds"]["before"]["max_displacement_m"] > 0.8
    assert clear["pairs"][1]["before"]["invalid_endpoints"] == {"goal": "blocked"}
    assert clear["pairs"][1]["route"] == "gained" and clear["pairs"][1]["after"]["reached"]
    assert p.objects[0].pose.pos == [0.0, 0.0, 1.2]


def test_request_file_rejects_drift_duplicates_and_nonfinite_values() -> None:
    p = _scene()
    frozen = _requests(p)
    data = frozen.model_dump(mode="json", by_alias=True)
    data["requests"][0]["yaw"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        EditRequests.model_validate(data)
    with pytest.raises(ValueError, match="duplicate"):
        EditRequests.model_validate({**data, "requests": [data["requests"][1]] * 2})
    p.name = "stale"
    with pytest.raises(ValueError, match="different program"):
        compare_edits(p, _block(p), frozen)


def test_edit_compare_cli_preserves_inputs_and_emits_no_pass_threshold(tmp_path: Path) -> None:
    p = _scene()
    source, edits, requests, out = [tmp_path / f"{name}.json" for name in ("source", "edits", "requests", "out")]
    p.save(source)
    _block(p).save(edits)
    save_json_strict(requests, _requests(p).model_dump(mode="json", by_alias=True))
    inputs = {f: sha256_file(f) for f in (source, edits, requests)}
    cmd = ["edit-compare", "--program", str(source), "--edits", str(edits), "--requests", str(requests), "--out"]
    runner = CliRunner()
    assert runner.invoke(app, [*cmd, str(source)]).exit_code == 2
    response = runner.invoke(app, [*cmd, str(out)])
    assert response.exit_code == 0, response.output
    result = load_json(out)
    assert result["requests_file_sha256"] == inputs[requests]
    assert result["counts"]["after"]["refused"] == 4
    assert {f: sha256_file(f) for f in inputs} == inputs
    assert result["policy"]["max_frames"] == 80 and result["policy"]["fps"] == 12
    assert json.dumps(result, allow_nan=False)


def test_room_requests_are_frozen() -> None:
    requests = Path("configs/validation/room-edit-requests.json")
    assert sha256_file(requests) == "758ed5f27441da0a28b504b14dff9964b4d48e612cf516d01234a852bd2a9ad3"
    frozen = EditRequests.model_validate_json(requests.read_bytes())
    assert [r.id for r in frozen.requests] == list(map(str, range(20)))
    edits = EditFile.load(Path("configs/edits/mipnerf360_room/demo.json"))
    result = load_json(Path("docs/results/mipnerf360_room.edit-comparison.json"))
    assert frozen.base_program_sha == edits.base_program_sha == result["worlds"]["before"]["program_sha"]
    assert edits.sha() == result["edits_sha"] and result["requests_file_sha256"] == sha256_file(requests)
    for pair, req in zip(result["pairs"], frozen.requests, strict=True):
        assert pair["request"] == req.model_dump(mode="json")
        for side in ("before", "after"):
            drive = pair[side]
            if drive["route_xy_m"] is not None:
                assert drive["route_xy_m"][0] == list(req.start) and drive["route_xy_m"][-1] == list(req.goal)
                assert drive["reached"] == (drive["final_dist"] < result["policy"]["goal_radius_m"])
    for side in ("before", "after"):
        counts = result["counts"][side]
        assert counts["requested"] == counts["reached"] + counts["missed"] + counts["refused"] == len(frozen.requests)
        assert counts["reached"] == sum(row[side]["reached"] for row in result["pairs"])
