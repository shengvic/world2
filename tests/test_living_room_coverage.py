"""ADR-048 C3 option B: the living_room coverage setting reaches the two stages that build the coverage mask for
planning, through the merge the stages use (``load_stage_config``), and moves no other stage and no other scene."""

from __future__ import annotations

import pytest

from world2.common.config import load_yaml
from world2.common.paths import configs_dir
from world2.eval.blocked_motion import DEFAULTS
from world2.stages import REGISTRY, load_stage_config

SCENE = "living_room"
CUT = 0.005  # the sweep's choice (ADR-048's note of 2026-12-12; docs/03 §4.8)
SET = ("rollouts", "jepa_plan_eval")  # the stages B sets: the rollouts' robot grid and the planning grid
MASK_STAGES = (*SET, "blocked_motion")  # every stage that builds the coverage mask (stages.py)
DEFAULT = DEFAULTS["coverage_min_frac"]  # the stages' fallback when no key is set
SCENES = sorted(p.stem for p in (configs_dir() / "scene").glob("*.yaml"))


def _cut(cfg: dict[str, object]) -> float:
    """The cut a stage builds its mask with: the key when set, else the stages' fallback."""
    return float(cfg.get("coverage_min_frac", DEFAULT))  # type: ignore[arg-type]


@pytest.mark.parametrize("stage", SET)
def test_living_room_gives_both_planning_stages_the_cut(stage: str) -> None:
    cfg = load_stage_config(stage, SCENE)
    assert cfg.get("coverage_mask", True) is True
    assert _cut(cfg) == CUT


def test_the_two_keys_are_equal_in_the_scene_file() -> None:
    raw = load_yaml(configs_dir() / "scene" / f"{SCENE}.yaml")
    keys = {stage: {k: v for k, v in raw[stage].items() if k.startswith("coverage")} for stage in SET}
    assert keys["rollouts"] == keys["jepa_plan_eval"] == {"coverage_min_frac": CUT}


def test_no_other_living_room_stage_sees_the_setting() -> None:
    for stage in REGISTRY:
        cfg = load_stage_config(stage, SCENE)
        assert not set(SET) & set(cfg.get("scene_meta", {})), stage  # stage sections stay out of every scene_meta
        if stage not in SET:
            assert _cut(cfg) == DEFAULT, stage


@pytest.mark.parametrize("scene", SCENES)
def test_every_other_scene_and_blocked_motion_keep_the_default(scene: str) -> None:
    assert DEFAULT == load_yaml(configs_dir() / "rollouts.yaml")["coverage_min_frac"] == 0.1
    for stage in MASK_STAGES:
        if scene == SCENE and stage in SET:
            continue
        cfg = load_stage_config(stage, scene)
        assert cfg.get("coverage_mask", True) is True, (scene, stage)
        assert _cut(cfg) == DEFAULT, (scene, stage)
