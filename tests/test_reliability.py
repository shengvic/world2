"""Diagnostics must expose missed collisions and refuse invalid paired evidence."""

import pytest

from world2.eval import reliability


def test_blocked_diagnosis_separates_partial_blocks_and_false_alarms() -> None:
    planning = {
        "per_goal": [
            {"goal": 0, "blocked_pred_trace": [0.00012, 0.9, 0.7, 0.01], "blocked_true_trace": [1.0, 0.5, 0.0, 0.0]}
        ]
    }
    report = reliability.blocked_diagnostics(planning)
    assert report["majority"]["tp"] == 0
    assert report["majority"]["fn"] == 1
    assert report["majority"]["fp"] == 2
    assert report["any_blocked"]["tp"] == 1
    assert report["partial_steps"] == 1
    assert report["positive_probability"]["max"] == 0.00012
    assert report["majority"]["auroc"] == 0.0


def test_no_positive_evidence_is_not_a_detector_pass() -> None:
    report = reliability.blocked_diagnostics(
        {"per_goal": [{"goal": 0, "blocked_pred_trace": [0.1], "blocked_true_trace": [0.0]}]}
    )
    assert report["majority"]["auroc"] is None
    assert report["majority"]["recall"] is None
    assert report["positive_probability"] is None


@pytest.mark.parametrize("prob,truth", [([0.1], []), ([float("nan")], [0]), ([1.1], [0]), ([0.2], [-1])])
def test_invalid_blocked_evidence_is_rejected(prob, truth) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        reliability.blocked_diagnostics(
            {"per_goal": [{"goal": 0, "blocked_pred_trace": prob, "blocked_true_trace": truth}]}
        )


def test_paired_navigation_rejects_different_episodes() -> None:
    base = {"per_goal": [{"goal": 0, "start": [0, 0], "goal_xy": [1, 0], "yaw_off": 0}]}
    changed = {"per_goal": [{"goal": 0, "start": [0, 0], "goal_xy": [2, 0], "yaw_off": 0}]}
    with pytest.raises(ValueError, match="episode"):
        reliability.paired_navigation(base, changed)


def test_paired_navigation_counts_improvement_and_regression() -> None:
    rows = [
        {
            "goal": i,
            "start": [0, 0],
            "goal_xy": [i + 1, 0],
            "yaw_off": 0,
            "success": s,
            "drift_m": 0.4,
            "n_blocked_moves": 2,
            "seconds": 3,
        }
        for i, s in enumerate([False, True])
    ]
    candidate = [{**r, "success": not r["success"], "drift_m": 0.1} for r in rows]
    report = reliability.paired_navigation({"per_goal": rows}, {"per_goal": candidate})
    assert report["improved_goal_ids"] == [0]
    assert report["regressed_goal_ids"] == [1]
    assert report["mean_drift_delta_m"] == pytest.approx(-0.3)


def test_executed_trace_retains_tiny_probabilities_and_action_context() -> None:
    import numpy as np
    import torch

    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.eval.planning_eval import planning_success
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.planner import CemConfig
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.backend import CpuSplatRenderer
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(objects=[], spacing=0.5, image_w=16, image_h=12, n_ring=4, n_corner=0))
    model = ActionConditionedPredictor(
        PredictorConfig(latent_dim=8, n_tokens=4, d_model=16, n_layers=1, n_heads=2, blocked_head=True)
    )
    with torch.no_grad():
        for parameter in model.blocked_head.parameters():
            parameter.zero_()
        model.blocked_head[-1].bias.fill_(-9)
    result = planning_success(
        room.program,
        SceneAssets.from_program(room.program, room.gaussians, spacing=0.5),
        CpuSplatRenderer(),
        TinyEncoder(latent_dim=8, size=16, tubelet=2, grid=(2, 2)),
        model,
        None,
        goals=[(np.array([-1.0, 0]), np.array([1.0, 0]))],
        yaw_noise=0,
        max_steps=1,
        fps=4,
        goal_radius=0.1,
        context=1,
        clip_len=2,
        image=(16, 12),
        cem=CemConfig(horizon=1, n_samples=2, n_elite=2, n_iter=1, action_low=[1, 0], action_high=[1, 0]),
    )
    row = result["per_goal"][0]
    assert row["blocked_pred_trace"] == pytest.approx([0.0001233946], abs=1e-9)
    assert row["blocked_true_trace"] == [0.0]
    assert row["action_trace"] == [[1.0, 0.0]]
    assert len(row["context_trace"]) == 1
    assert row["context_trace"][0]["observed_frames"] == 1
    assert row["context_trace"][0]["padded_frames"] == 1
    assert np.isfinite(row["context_trace"][0]["normalized_rms"])
    assert result["blocked_trace_precision"] == "float32_unrounded"


@pytest.mark.parametrize("prob,truth,contexts", [([], [], [{}]), ([0.1], [0.0], []), ([0.1], [0.0], [{}, {}])])
def test_instrumented_predictions_must_cover_executed_actions(prob, truth, contexts) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="coverage"):
        reliability.blocked_diagnostics(
            {
                "blocked_head_available": True,
                "per_goal": [
                    {
                        "goal": 0,
                        "blocked_pred_trace": prob,
                        "blocked_true_trace": truth,
                        "action_trace": [[1.0, 0.0]],
                        "context_trace": contexts,
                    }
                ],
            }
        )


def test_legacy_model_without_head_reports_unavailable() -> None:
    report = reliability.blocked_diagnostics(
        {
            "blocked_head_available": False,
            "per_goal": [
                {
                    "goal": 0,
                    "blocked_pred_trace": [],
                    "blocked_true_trace": [],
                    "action_trace": [[1.0, 0.0]],
                    "context_trace": [{}],
                }
            ],
        }
    )
    assert report["available"] is False
    assert report["executed_actions"] == 1
    assert report["majority"] is None
