"""Independent straight-corridor measurements for the research pilot."""

from pathlib import Path

import numpy as np
import pytest

from world2.proxy.edit import OBox


def test_continuous_segment_to_oriented_rectangle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.single_room import box_distance

    # Crossing, parallel, diagonal corner, point, just touching, and point inside.
    a = np.array([[-2, 0], [-2, 1], [1, 2], [2, 0], [1, 0], [0, 0]])
    b = np.array([[2, 0], [2, 1], [2, 1], [2, 0], [2, 0], [0, 0]])
    for angle in [0, 0.26, 1.57]:
        s, c = np.sin(angle), np.cos(angle)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        centre = np.array([1.5, 0.37, 0.1])
        box = OBox(centre, R, np.array([1, 0.5, 0.1]))
        p, q = a @ R[:2, :2].T + centre[:2], b @ R[:2, :2].T + centre[:2]
        expected = [0, 0.5, 1.5 / np.sqrt(2), 1, 0, 0]
        np.testing.assert_allclose(box_distance(box, p, q), expected, atol=1e-8)
        np.testing.assert_allclose(box_distance(box, q, p), expected, atol=1e-8)


def test_unmeasured_corridors_cannot_choose_a_winner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.single_room import classification, paired

    assert classification([0.41, 0.42], 0.01, 0.35) is True
    assert classification([0.32, 0.31], 0.01, 0.35) is False
    assert classification([0.32, 0.39], 0.01, 0.35) is None
    assert classification([], 0.01, 0.35) is None
    with pytest.raises(ValueError):
        classification([float("nan"), 0.34], 0.01, 0.35)
    assert paired([True, True, False], [False, True, True], [None, None, None]) == {
        "cases": 3,
        "different": 2,
        "labelled": 0,
        "a_only_correct": None,
        "b_only_correct": None,
        "both_correct": None,
        "both_wrong": None,
        "a_false_free": None,
        "b_false_free": None,
    }
    result = paired([True, True, False], [False, True, True], [False, True, None])
    assert result["a_false_free"] == result["b_only_correct"] == result["both_correct"] == 1
    assert result["labelled"] == 2 and result["b_false_free"] == 0
    with pytest.raises(ValueError):
        paired([True], [False], [])


def test_common_pairs_keep_both_endpoints_valid_and_include_disconnected_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.single_room import common_pairs
    from world2.sim.occupancy import OccupancyGrid

    a = OccupancyGrid(np.zeros(2), 1.0, np.array([[False, False, False, True]]))
    b = OccupancyGrid(np.zeros(2), 1.0, np.array([[False, True, False, False]]))
    pairs, connectivity = common_pairs([a, b])
    assert pairs.tolist() == [[[0, 0], [0, 2]]]
    assert connectivity.tolist() == [[True], [False]]
    # A diagonal shortcut between blocked corners is impossible.
    diag = OccupancyGrid(np.zeros(2), 1.0, np.array([[False, True], [True, False]]))
    pairs, connectivity = common_pairs([diag])
    assert len(pairs) == 1 and not connectivity.any()
    with pytest.raises(ValueError, match="frame"):
        common_pairs([a, diag])


def test_measurements_are_bound_to_the_original_predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.single_room import CUTS, summarise
    from world2.common.io import save_json, sha256_file

    save_json(tmp_path / "panel.json", {"cases": [{"case": "test"}]})
    sha = sha256_file(tmp_path / "panel.json")
    variants = {key: {"endpoints": True, "direct": True, "astar": {"reachable": True, "success": True}} for key in CUTS}
    rows = [{"state": s, "case": "test", "variants": variants} for s in ("before", "after")]
    pred = {"panel_sha256": sha, "rows": rows, "settle": {}}
    save_json(tmp_path / "predictions.json", pred)
    summarise(tmp_path)
    label = tmp_path / "independent.json"
    save_json(
        label,
        {
            "panel_sha256": sha,
            "source": "separate survey",
            "uncertainty_m": 0.01,
            "readings_m": {"test": {"before": [0.43, 0.44], "after": [0.29, 0.3]}},
        },
    )
    counts = summarise(tmp_path, label)["straight_corridors"]["c3b_vs_combined"]
    assert counts["both_correct"] == counts["both_wrong"] == 1
    rows[0]["variants"]["c3b"]["direct"] = False
    save_json(tmp_path / "predictions.json", pred)
    with pytest.raises(ValueError, match="predictions"):
        summarise(tmp_path, label)


def test_blind_measurement_sheet_hides_the_strata_and_pins_the_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.room_survey import prepare, read_sheet
    from world2.common.io import load_json, save_json, sha256_file

    for panel, name in [("pilot", "opens-1"), ("common", "common-1")]:
        p = tmp_path / panel
        save_json(p / "panel.json", {"cases": [{"case": name, "start": [0.2, 0.3], "goal": [2, 2], "group": "weak"}]})
        save_json(p / "predictions.json", {"private": True})
        save_json(
            p / "summary.json",
            {"panel_sha256": sha256_file(p / "panel.json"), "predictions_sha256": sha256_file(p / "predictions.json")},
        )
    prepare(tmp_path)
    sheet = tmp_path / "survey/field/readings.csv"
    for p in sheet.parent.iterdir():
        assert all(key not in p.read_text() for key in ("opens", "common", "group", "weak", "private"))
    assert not list(sheet.parent.glob("*.json"))
    rows = list(csv.reader(sheet.read_text().splitlines()))
    assert len(rows) == 3
    for row in rows[1:]:
        row[1:] = ["0.44", "0.43", "", ""]
    with sheet.open("w") as f:
        csv.writer(f).writerows(rows)
    labels = read_sheet(tmp_path, sheet, "survey", 0.01)
    assert labels["pilot"]["readings_m"]["opens-1"] == {"before": [0.44, 0.43], "after": []}
    assert labels["common"]["panel_sha256"] == sha256_file(tmp_path / "common/panel.json")
    with pytest.raises(ValueError, match="source"):
        read_sheet(tmp_path, sheet, "   ", 0.01)
    key_path = tmp_path / "survey/key.json"
    key = load_json(key_path)
    first, last = key["codes"]
    swapped = {first: key["codes"][last], last: key["codes"][first]}
    save_json(key_path, {**key, "codes": swapped})
    with pytest.raises(ValueError, match="key"):
        read_sheet(tmp_path, sheet, "survey", 0.01)
    save_json(key_path, key)
    with sheet.open("a") as f:
        csv.writer(f).writerow(rows[-1])
    with pytest.raises(ValueError, match="duplicate"):
        read_sheet(tmp_path, sheet, "survey", 0.01)
    old = load_json(tmp_path / "pilot/predictions.json")
    save_json(tmp_path / "pilot/predictions.json", {**old, "changed": True})
    with pytest.raises(ValueError, match="predictions"):
        read_sheet(tmp_path, sheet, "survey", 0.01)


def test_targeted_panel_balances_differences_and_controls_without_reusing_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.single_room import select_pairs

    pairs = np.array([[[i, 0], [i, 2]] for i in range(10)])
    # Exclude pair 0 even in reverse. Pair 1 is repeated backwards.
    pairs[5] = pairs[1, ::-1]
    groups = ["left", "left", "right", "left", "right", "left", "left", "right", "right", "left"]
    avoid = {((0, 2), (0, 0))}
    picked = select_pairs(pairs, groups, avoid, per_group=3)
    assert {k: len(v) for k, v in picked.items()} == {"left": 3, "right": 3}
    keys = {tuple(sorted(map(tuple, pair))) for choices in picked.values() for pair in choices}
    assert len(keys) == 6 and ((0, 0), (0, 2)) not in keys
    with pytest.raises(ValueError, match="insufficient"):
        select_pairs(pairs, groups, avoid, per_group=5)


def test_measure_both_sides_of_each_edit_and_count_ambiguous_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.single_room import transitions

    rows = [{"case": k, "state": s} for s in ("after", "before") for k in ("a", "b", "c", "d")]
    # One real opening, one real closing, one unresolved, one blocked in both states.
    labels = [True, False, None, False, False, True, False, False]
    direct = [True, True, True, False, False, True, False, False]
    assert transitions(rows, direct, labels) == {
        "labelled_pairs": 3,
        "both_states_correct": 2,
        "unknown_pairs": 1,
        "opens": {"labelled": 1, "correct": 1},
        "closes": {"labelled": 1, "correct": 0},
        "unchanged": {"labelled": 1, "correct": 1},
    }
    empty = transitions(rows, direct, [None] * len(labels))
    assert empty["both_states_correct"] is None and empty["opens"]["correct"] is None
    with pytest.raises(ValueError, match="state"):
        transitions(rows[:-1], direct[:-1], labels[:-1])
    with pytest.raises(ValueError, match="state"):
        transitions(rows + rows[:1], direct + direct[:1], labels + labels[:1])


def test_supplement_uses_a_distinct_key_and_field_sheet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.room_survey import prepare, read_sheet
    from world2.common.io import save_json, sha256_file

    p = tmp_path / "challenge"
    save_json(p / "panel.json", {"cases": [{"case": "opens-1", "group": "opens", "start": [0, 0], "goal": [1, 1]}]})
    save_json(p / "predictions.json", {"private": True})
    save_json(p / "summary.json", {f"{k}_sha256": sha256_file(p / f"{k}.json") for k in ("panel", "predictions")})
    (tmp_path / "survey").mkdir()
    (tmp_path / "survey/key.json").write_text("original")
    prepare(tmp_path, challenge=True)
    sheet = p / "survey/field/readings.csv"
    assert "C001" in sheet.read_text() and "opens" not in sheet.read_text()
    assert (tmp_path / "survey/key.json").read_text() == "original"
    labels = read_sheet(tmp_path, sheet, "survey", 0.01, challenge=True)
    assert labels["challenge"]["readings_m"] == {"opens-1": {"before": [], "after": []}}
    with pytest.raises(FileExistsError):
        prepare(tmp_path, challenge=True)
    with pytest.raises(ValueError, match="unknown"):
        sheet.write_text(sheet.read_text().replace("C001", "L001"))
        read_sheet(tmp_path, sheet, "survey", 0.01, challenge=True)
