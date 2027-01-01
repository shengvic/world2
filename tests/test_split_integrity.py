"""Split invariants independent of PyTorch and the simulation fixtures."""

import pytest


def test_rollout_split_keeps_trajectories_disjoint() -> None:
    from world2.jepa.splits import split_indices

    index = [(clip, start) for clip in range(10) for start in range(8)]
    train, val = split_indices(index, 10, 0.2, 0, "rollout")
    assert len(val) == 16
    assert set(train).isdisjoint(val)
    assert sorted(train + val) == list(range(len(index)))
    assert {index[i][0] for i in train}.isdisjoint(index[i][0] for i in val)
    assert (train, val) == split_indices(index, 10, 0.2, 0, "rollout")


def test_single_rollout_cannot_claim_clean_validation() -> None:
    from world2.jepa.splits import split_indices

    with pytest.raises(ValueError, match="at least two rollouts"):
        split_indices([(0, i) for i in range(12)], 1, 0.1, 0, "rollout")
    train, val = split_indices([(0, i) for i in range(12)], 1, 0.1, 0, "window")
    assert train and val


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.1, float("nan")])
def test_invalid_validation_fraction_is_rejected(fraction: float) -> None:
    from world2.jepa.splits import split_indices

    with pytest.raises(ValueError, match="val_frac"):
        split_indices([(0, 0), (1, 0)], 2, fraction, 0, "rollout")


def test_window_split_keeps_a_training_sample() -> None:
    from world2.jepa.splits import split_indices

    train, val = split_indices([(0, 0), (0, 1)], 1, 0.999, 0, "window")
    assert len(train) == len(val) == 1
    with pytest.raises(ValueError, match="at least two windows"):
        split_indices([(0, 0)], 1, 0.1, 0, "window")


def test_held_out_pool_keeps_the_same_validation_rollouts_when_clips_are_added() -> None:
    from world2.jepa.splits import split_indices

    small = [(clip, start) for clip in range(10) for start in range(4)]
    grown = [(clip, start) for clip in range(25) for start in range(4)]
    for seed in range(5):
        _, held = split_indices(small, 10, 0.2, seed)
        train, val = split_indices(grown, 25, 0.2, seed, val_pool=10)
        assert {grown[i] for i in val} == {small[i] for i in held}
        assert sorted(train + val) == list(range(len(grown)))
        assert set(range(10, 25)) <= {grown[i][0] for i in train}  # every added clip is trained on


def test_held_out_pool_of_every_rollout_is_the_plain_split() -> None:
    from world2.jepa.splits import split_indices

    index = [(clip, start) for clip in range(10) for start in range(4)]
    assert split_indices(index, 10, 0.2, 3, val_pool=10) == split_indices(index, 10, 0.2, 3)


@pytest.mark.parametrize("pool", [-1, 0, 1, 11])
def test_held_out_pool_must_fit_the_rollouts(pool: int) -> None:
    from world2.jepa.splits import split_indices

    index = [(clip, start) for clip in range(10) for start in range(4)]
    with pytest.raises(ValueError, match="val_pool"):
        split_indices(index, 10, 0.2, 0, val_pool=pool)


def test_held_out_pool_is_rejected_for_the_window_split() -> None:
    from world2.jepa.splits import split_indices

    index = [(clip, start) for clip in range(10) for start in range(4)]
    with pytest.raises(ValueError, match="val_pool"):
        split_indices(index, 10, 0.2, 0, "window", val_pool=10)


def test_resume_rejects_changed_or_unrecorded_provenance() -> None:
    from world2.jepa.splits import validate_resume

    provenance = {"split": "rollout", "train_rollouts": ["a"], "val_rollouts": ["b"], "data_sha256": "abc"}
    validate_resume({"split_provenance": provenance}, provenance)
    for old in [{}, {**provenance, "split": "window"}, {**provenance, "data_sha256": "def"}]:
        with pytest.raises(ValueError, match="fresh output"):
            validate_resume({"split_provenance": old}, provenance)


def test_normalization_uses_only_training_frames() -> None:
    import numpy as np

    from world2.jepa.splits import fit_normalization

    clips = [
        (np.array([[[1.0]], [[3.0]], [[1000.0]]]),),
        (np.array([[[100.0]], [[200.0]], [[300.0]]]),),
    ]
    norm = fit_normalization(clips, [(0, 0), (0, 1), (1, 0)], [0], window=2)
    assert norm["mean"] == pytest.approx([2])
    assert norm["std"] == pytest.approx([1])
    assert norm["scope"] == "training_frames"


def test_provenance_changes_when_same_named_data_changes() -> None:
    import numpy as np

    from world2.jepa.splits import data_signature, split_provenance

    clips = [(np.zeros((3, 1, 1)), np.zeros((3, 2))), (np.ones((3, 1, 1)), np.zeros((3, 2)))]
    names = ["a", "b"]
    signature = data_signature(clips, names)
    info = split_provenance(clips, names, [(0, 0), (1, 0)], [0], [1], {"split": "rollout"})
    assert info["data_sha256"] == signature
    assert info["train_rollouts"] == ["a"] and info["val_rollouts"] == ["b"]
    assert info["overlap_rollouts"] == []
    clips[0][0][0, 0, 0] = 1
    assert data_signature(clips, names) != signature


def test_resume_preserves_checkpoint_normalization_contract() -> None:
    from world2.jepa.splits import validate_resume

    provenance = {"data_sha256": "abc"}
    norm = {"mean": [1.0], "std": [2.0], "scope": "training_frames"}
    for bad in [None, {**norm, "mean": [9.0]}, {**norm, "scope": "all_frames"}]:
        with pytest.raises(ValueError, match="normalization"):
            validate_resume({"split_provenance": provenance, "norm": bad}, provenance, norm)
    validate_resume({"split_provenance": provenance, "norm": norm}, provenance, norm)
