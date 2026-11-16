"""Prevent historical/incomplete evidence from reading as verified execution."""

from world2.eval.report import to_markdown


def test_legacy_astar_result_is_labelled_as_reachability() -> None:
    report = {
        "scene": "test",
        "stages": {"jepa_plan_eval": {"planning": {"n_goals": 20, "success_rate": 1.0, "astar_success_rate": 1.0}}},
    }
    text = to_markdown(report)
    assert "reachability only; execution unverified" in text


def test_unverified_holdout_has_a_visible_warning() -> None:
    report = {
        "scene": "test",
        "stages": {
            "jepa_plan_eval": {
                "held_out": {
                    "trained_split": "rollout",
                    "rollout": {"improvement_at_h4": 0.4, "independence_verified": False},
                }
            }
        },
    }
    assert "holdout independence unverified" in to_markdown(report)


def test_executed_astar_is_identified_as_measured() -> None:
    report = {
        "scene": "test",
        "stages": {
            "jepa_plan_eval": {
                "planning": {
                    "n_goals": 20,
                    "success_rate": 1.0,
                    "astar_success_rate": 0.8,
                    "astar_baseline_kind": "executed",
                }
            }
        },
    }
    text = to_markdown(report)
    assert "16 / 20 (executed)" in text
    assert "reachability only" not in text
