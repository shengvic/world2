"""The viewer's edit export crosses the language line through committed files (S5-A6, S5-A8 function level).

- The committed ``viewer/src/generated/edits.schema.json`` equals the schema generated from S3's ``EditFile``
  (ruling 14), as parsed JSON and as text.
- The golden edit file the viewer's unit test writes (``tests/fixtures/viewer_edit_example.json``) loads with
  ``EditFile.load``, is bound to SimRoom's program hash, and re-saves byte-equal (controller ruling 2).
- ``apply_edits`` places the moved object where the viewer previewed it (``viewer_edit_preview.json``): within
  1 mm and 0.1° of the full rotation (S5-A8, thresholds kept exactly).

No Node is run here: the goldens are committed and only read (``make check`` stays Node-free).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from world2.capture.synthetic import simroom_program
from world2.cli import app
from world2.common.se3 import quat_to_rotmat
from world2.proxy.edit import EditFile, apply_edits
from world2.viewer.schema import edits_json_schema, schema_text

REPO = Path(__file__).resolve().parents[2]
COMMITTED_SCHEMA = REPO / "viewer" / "src" / "generated" / "edits.schema.json"
EXAMPLE = REPO / "tests" / "fixtures" / "viewer_edit_example.json"
PREVIEW = REPO / "tests" / "fixtures" / "viewer_edit_preview.json"

TOL_POS_M = 1e-3  # S5-A8, kept exactly
TOL_ROT_DEG = 0.1  # S5-A8, kept exactly


def test_committed_schema_matches_model() -> None:
    schema = edits_json_schema()
    assert schema["$id"] == "world2.edits/1"
    text = COMMITTED_SCHEMA.read_text(encoding="utf-8")
    assert json.loads(text) == schema
    assert text == schema_text()


def test_viewer_edit_file_loads(tmp_path: Path) -> None:
    edits = EditFile.load(EXAMPLE)
    assert edits.base_program_sha == simroom_program().sha()
    assert edits.scene == "simroom"
    assert [op.op for op in edits.ops] == ["move"]
    resaved = tmp_path / "resaved.json"
    edits.save(resaved)
    assert resaved.read_bytes() == EXAMPLE.read_bytes()


def _rotation_deg(q_a: list[float], q_b: list[float]) -> float:
    r = quat_to_rotmat(np.asarray(q_a)).T @ quat_to_rotmat(np.asarray(q_b))
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


def test_viewer_edit_applies_where_previewed() -> None:
    preview = json.loads(PREVIEW.read_text(encoding="utf-8"))
    assert preview["schema"] == "world2.viewer-edit-preview/1"
    program = simroom_program()
    edited = apply_edits(program, EditFile.load(EXAMPLE))
    poses = {o.id: o.pose for o in edited.objects}
    assert [p["id"] for p in preview["objects"]] == [7]
    for p in preview["objects"]:
        pose = poses[p["id"]]
        assert float(np.linalg.norm(np.asarray(pose.pos) - np.asarray(p["pos"]))) <= TOL_POS_M
        assert _rotation_deg(pose.quat, p["quat"]) <= TOL_ROT_DEG
    before = {o.id: o.pose for o in program.objects}
    assert before[7].pos != poses[7].pos  # the golden is a real move, not the program pose


def test_schema_default_path_is_under_the_repository_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """S5 final review A-M2: with no --out, the schema goes to `<repo root>/viewer/src/generated/`, not the cwd."""
    root = tmp_path / "repo"
    (root / "viewer").mkdir(parents=True)
    monkeypatch.setattr("world2.common.paths.repo_root", lambda: root)
    monkeypatch.chdir(root / "viewer")
    r = CliRunner().invoke(app, ["viewer", "schema"])
    assert r.exit_code == 0, r.output
    assert (root / "viewer" / "src" / "generated" / "edits.schema.json").read_text(encoding="utf-8") == schema_text()
    assert not (root / "viewer" / "viewer").exists()
