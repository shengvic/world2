"""The physical follow-up stays separate from the original simulation-only edit."""

from pathlib import Path

import numpy as np
import pytest

from world2.common.io import load_json, save_json, sha256_file
from world2.proxy.lift import LiftedGroup, LiftResult
from world2.sim.occupancy import OccupancyGrid


@pytest.fixture(autouse=True)
def local_experiments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))


def test_endpoint_rejection_is_distinct_from_a_new_obstacle_inside_a_corridor() -> None:
    from experiments.observed_edit import direct, transitions

    grid = OccupancyGrid(np.zeros(2), 0.1, np.zeros((3, 5), dtype=bool))
    occupied = grid.occupied.copy()
    occupied[0, 0] = occupied[1, 2] = True
    other = OccupancyGrid(np.zeros(2), 0.1, occupied)
    a = np.array([[0, 0], [1, 0], [2, 0]])
    b = a + [0, 4]
    valid, free = direct(other, a, b)
    assert valid.tolist() == [False, True, True]
    assert free.tolist() == [False, False, True]
    assert np.array_equal(free, direct(other, b, a)[1])
    result = transitions(direct(grid, a, b), (valid, free))
    assert result["closes"] == 2 and result["closes_with_valid_endpoints"] == 1
    assert result["opens"] == 0 and result["valid_in_both"] == 2


def test_identity_uses_exact_gaussian_set_instead_of_dominant_group() -> None:
    from experiments.observed_edit import members

    group = LiftedGroup([("image", 21)], 2)
    result = LiftResult(np.array([-1, 0, 0, -1]), [group])
    assert members(result, np.array([-1, 20, 20, -1]), 20) == group.members
    for labels in ([-1, 20, 10, -1], [-1, 20, 20, 20], [-1, 10, 10, -1]):
        with pytest.raises(ValueError, match="identity"):
            members(result, np.asarray(labels), 20)


def test_visibility_uses_an_image_relative_margin_on_all_sides() -> None:
    from experiments.observed_edit import near_border

    mask = np.zeros((200, 500), dtype=bool)
    mask[80:100, 80:100] = True
    assert not near_border(mask)
    for x, y in [(3, 80), (496, 80), (100, 1), (100, 198)]:
        edge = mask.copy()
        edge[y, x] = True
        assert near_border(edge)
    with pytest.raises(ValueError):
        near_border(np.zeros_like(mask))


def test_reference_form_cannot_be_confused_with_target_64(tmp_path: Path) -> None:
    from experiments.room_survey import prepare, read_sheet

    folder = tmp_path / "reference"
    case = {"case": "test", "start": [0, 1], "goal": [1, 1]}
    save_json(folder / "predictions.json", {})
    for target in (64, 20):
        save_json(folder / "panel.json", {"target": target, "cases": [case]})
        summary = {f"{k}_sha256": sha256_file(folder / f"{k}.json") for k in ("panel", "predictions")}
        save_json(folder / "summary.json", summary)
        if target == 64:
            with pytest.raises(ValueError, match="target"):
                prepare(tmp_path, reference=True)
    with pytest.raises(ValueError):
        prepare(tmp_path, challenge=True, reference=True)
    prepare(tmp_path, reference=True)
    sheet = folder / "survey/field/readings.csv"
    assert "R001" in sheet.read_text() and "test" not in sheet.read_text()
    assert load_json(folder / "survey/key.json")["codes"] == {"R001": ["reference", "test"]}
    raw = read_sheet(tmp_path, sheet, "survey", 0.01, reference=True)
    assert raw["reference"]["readings_m"]["test"] == {"before": [], "after": []}
    sheet.write_text(sheet.read_text().replace("R001", "C001"))
    with pytest.raises(ValueError, match="unknown"):
        read_sheet(tmp_path, sheet, "survey", 0.01, reference=True)


def test_dilation_union_explains_vetoes_without_double_counting() -> None:
    from experiments.observed_edit import layer_counts

    def grid(rows: list[int]) -> OccupancyGrid:
        image = np.zeros((12, 7), dtype=bool)
        image[3 * np.array(rows) + 1, 3] = True
        return OccupancyGrid(np.zeros(2), 0.10, image)

    left = np.column_stack([3 * np.arange(4) + 1, np.zeros(4, dtype=int)])
    pairs = np.stack([left, left + [0, 6]], axis=1)
    layers = grid([0, 1]), grid([1, 2])
    assert layer_counts(grid([0, 1, 2]), *layers, pairs) == {
        "coverage_only": 1,
        "geometry_only": 1,
        "both": 1,
        "neither": 1,
    }
    with pytest.raises(ValueError, match="union"):
        layer_counts(grid([0]), *layers, pairs)
