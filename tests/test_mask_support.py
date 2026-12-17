"""Read the exported geometry separately from the pre-settle mask gate."""

from pathlib import Path

import numpy as np
import pytest

from world2.capture.synthetic import SimRoom


def test_match_every_gaussian_or_refuse_the_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.mask_support import match_ids

    replay = np.array([0, 0, 1, 1, -1, 2])
    saved = np.array([2, 2, 0, 0, -1, 1])
    assert match_ids(replay, saved, 3).tolist() == [2, 0, 1]
    for change in (0, 4):
        altered = saved.copy()
        altered[change] = 1
        with pytest.raises(ValueError, match="assignment"):
            match_ids(replay, altered, 3)


def test_reverse_only_the_height_snap_preserving_refined_bottom_rule(
    simroom: SimRoom, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.mask_support import undo_support

    initial = simroom.program.objects[0]
    sx, sy, sz = initial.bbox_size()
    new_pos = [0.5, 0.2, initial.pose.pos[2] + 0.32]
    adjusted = initial.model_copy(
        update={
            "shape": initial.shape.model_copy(update={"size": [sx, sy, sz + 0.4]}),
            "pose": initial.pose.model_copy(update={"pos": new_pos}),
        }
    )
    before = undo_support(adjusted, initial)
    assert before.pose.pos == pytest.approx([0.5, 0.2, initial.pose.pos[2] + 0.20])
    assert adjusted.pose.pos == new_pos
    assert before.bbox_size() == adjusted.bbox_size()
    assert before.id == adjusted.id


def test_area_and_direction_controls_use_the_same_untouched_views(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.mask_support import choose_views

    areas = np.arange(10, 0, -1)
    directions = np.array([[1.0, 0, 0]] * 10)
    directions[3] = [-1, 0, 0]
    directions[4] = [0, 1, 0]  # never available to either fit
    a, b, test = choose_views(areas, directions, 2)
    assert a == [0, 1] and b == [0, 3] and test == [4, 9]
    areas[4] = 999
    assert choose_views(areas, directions, 2) == (a, b, test)
    assert choose_views(areas, directions, 8) is None
    assert choose_views(areas[:4], directions[:4], 2) is None
    with pytest.raises(ValueError, match="direction"):
        choose_views(areas, np.zeros_like(directions), 2)
