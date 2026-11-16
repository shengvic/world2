"""A critic must not claim independence while scoring training trajectories."""

from pathlib import Path

import numpy as np
import pytest
import torch

from world2.common.io import save_npz
from world2.eval.jepa_metrics import critic_metrics
from world2.jepa.critic import energy
from world2.jepa.data import LatentWindowDataset
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
from world2.jepa.splits import data_signature


@pytest.fixture
def critic_case(tmp_path: Path):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(42)
    for i in range(4):
        save_npz(
            tmp_path / f"r{i}.npz",
            z=rng.normal(size=(8, 2, 4)).astype(np.float32),
            action=rng.normal(size=(8, 2)).astype(np.float32),
        )
    ds = LatentWindowDataset(tmp_path, 2, 4)
    provenance = {
        "split": "rollout",
        "context": 2,
        "horizon": 4,
        "train_rollouts": ["r0", "r1"],
        "val_rollouts": ["r2", "r3"],
        "normalization": "training_frames",
        "data_sha256": data_signature(ds.clips, ds.names),
    }
    norm = {"mean": [1.0] * 4, "std": [2.0] * 4, "scope": "training_frames"}
    model = ActionConditionedPredictor(
        PredictorConfig(latent_dim=4, action_dim=2, n_tokens=2, d_model=16, n_layers=1, n_heads=2)
    ).eval()
    return tmp_path, ds, model, provenance, norm


def test_critic_filters_holdout_before_clip_limit(critic_case) -> None:  # type: ignore[no-untyped-def]
    lat, ds, model, provenance, norm = critic_case
    result = critic_metrics(model, lat, context=2, window=6, max_clips=1, norm=norm, provenance=provenance)
    ds.set_normalization(norm)
    z, actions, *_ = ds.clips[2]
    expected = energy(model, ds.normalize(torch.from_numpy(z[:6])), torch.from_numpy(actions[:6]), 2)
    assert result["energy_real"] == pytest.approx(expected)
    assert result["rollouts"] == ["r2"]
    assert result["n_clips"] == 1 and result["independence_verified"]


@pytest.mark.parametrize("bad", ["data", "overlap", "missing", "empty", "normalization", "window_split"])
def test_critic_rejects_unverifiable_holdout(critic_case, bad: str) -> None:  # type: ignore[no-untyped-def]
    lat, _, model, provenance, norm = critic_case
    if bad == "data":
        provenance["data_sha256"] = "changed"
    elif bad == "overlap":
        provenance["train_rollouts"].append("r2")
    elif bad == "missing":
        provenance["val_rollouts"] = ["absent"]
    elif bad == "empty":
        provenance["val_rollouts"] = []
    elif bad == "normalization":
        norm = None
    else:
        provenance["split"] = "window"
    with pytest.raises(ValueError):
        critic_metrics(model, lat, norm=norm, provenance=provenance)


def test_legacy_critic_does_not_claim_independence(critic_case) -> None:  # type: ignore[no-untyped-def]
    lat, _, model, _, norm = critic_case
    result = critic_metrics(model, lat, norm=norm, window=6)
    assert result["n_clips"] == 4
    assert result["independence_verified"] is False
