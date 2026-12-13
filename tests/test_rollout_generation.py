"""A rollouts run, and the JEPA features cached from it, reuse earlier output only when it was made from the
same inputs (docs/01 §6.4 and §6.5): the generation record ``rollouts/generation.json`` and the source record
beside each latent. Before 2026-12-13 a run reused any finished ``rNNNNN`` folder and any existing latent, so a
``coverage_min_frac`` change (ADR-048 C3 B) kept the old trajectories and the manifest read ``done`` under the
new setting."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2 import stages
from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, sha256_file
from world2.common.paths import Workspace

# 3 short rollouts on a 16x12 CPU render: about half a second
CFG: dict[str, Any] = {
    "n_rollouts": 3,
    "fps": 4,
    "duration_s": 1.0,
    "image_w": 16,
    "image_h": 12,
    "renderer": "cpu",
    "modes": ["rgb"],
    "n_gpus": 1,
    "cameras": ["follow"],
    "settle_s": 0.2,
}
FEATS: dict[str, Any] = {"encoder": "tiny", "clip_len": 4, "n_gpus": 1}


@pytest.fixture(scope="module")
def thin_room() -> tuple[Any, Any]:
    """SimRoom whose half at x >= 0 keeps 3 % of its Gaussians: the default coverage cut (0.1) blocks that half
    of the floor and 0.005 opens it, the ``living_room`` change of ADR-048 C3 B in small."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom

    room = make_simroom(SimRoomSpec(spacing=0.2, image_w=32, image_h=24, n_ring=4, n_corner=0, objects=[]))
    g = room.gaussians
    m = g.means.numpy()
    keep = (m[:, 0] < 0) | (np.random.default_rng(0).uniform(size=len(m)) < 0.03)
    sub = g.subset(torch.from_numpy(np.nonzero(keep)[0]))
    sub.meta = dict(g.meta)
    return room.program, sub


def _ws(tmp_path: Path, name: str, thin_room: tuple[Any, Any], proxy_artifact: Any) -> Workspace:
    ws = Workspace(tmp_path / name)
    proxy_artifact(ws.root, *thin_room)
    return ws


def _rollouts(ws: Workspace, frac: float, **over: Any) -> dict[str, Any]:
    cfg = {**CFG, "coverage_min_frac": frac, **over}
    return stages.run("rollouts", "simroom", cfg, ws, TimeBudget.unlimited())


def _features(ws: Workspace, **over: Any) -> dict[str, Any]:
    return stages.run("jepa_features", "simroom", {**FEATS, **over}, ws, TimeBudget.unlimited())


def _ro_dir(ws: Workspace) -> Path:
    return ws.stage_dir("rollouts", "simroom", create=False) / "rollouts"


def _starts(ws: Workspace) -> list[tuple[float, float]]:
    """The robot's start (x, y) of every rollout, in index order."""
    dirs = sorted(d for d in _ro_dir(ws).iterdir() if d.is_dir())
    return [(float(b[0, 0]), float(b[0, 1])) for b in (load_npz(d / "rollout.npz")["robot_base"] for d in dirs)]


def _hashes(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file()}


def _status(ws: Workspace, stage: str = "rollouts") -> str:
    return str(load_json(ws.stage_dir(stage, "simroom", create=False) / "manifest.json")["status"])


@pytest.mark.slow
def test_coverage_cut_moves_the_starts(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """The premise (observations 1 and 2): from scratch, 0.1 starts every rollout on the dense half and 0.005
    starts one on the floor it adds."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    assert _rollouts(a, 0.1)["complete"] and _rollouts(b, 0.005)["complete"]
    assert all(x < 0 for x, _ in _starts(a))
    assert any(x > 0 for x, _ in _starts(b))


@pytest.mark.slow
def test_seeding_refuses_rollouts_of_another_coverage_cut(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observations 3 and 5: a 0.005 run seeded from a 0.1 run took its trajectories and read ``done``."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    before = _hashes(_ro_dir(a))
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    with pytest.raises(RuntimeError, match="coverage_min_frac"):
        _rollouts(b, 0.005)
    assert not any(d.is_dir() for d in _ro_dir(b).iterdir())  # nothing was copied
    assert _hashes(_ro_dir(a)) == before  # the source is untouched
    assert _status(b) == "failed"


@pytest.mark.slow
def test_rerun_in_place_refuses_another_coverage_cut(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Observations 4 and 5: a 0.005 run in the 0.1 run's workspace kept its trajectories and read ``done``.
    The folder is left as it was, and the recorded setting still resumes it."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    before = _hashes(_ro_dir(a))
    with pytest.raises(RuntimeError, match="coverage_min_frac"):
        _rollouts(a, 0.005)
    assert _hashes(_ro_dir(a)) == before
    assert _status(a) == "failed"
    again = _rollouts(a, 0.1)
    assert again["complete"] and again["n_rollouts"] == 3
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_sharded_parent_refuses_before_launching(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    with pytest.raises(RuntimeError, match="coverage_min_frac"):
        _rollouts(a, 0.005, n_gpus=2)
    assert not (a.stage_dir("rollouts", "simroom", create=False) / "shard0_config.json").exists()


@pytest.mark.slow
def test_changed_splats_refuse_reuse(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    program, splats = thin_room
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    before = _hashes(_ro_dir(a))
    moved = splats.subset(torch.arange(len(splats)))
    moved.means = moved.means + 0.01
    moved.meta = dict(splats.meta)
    proxy_artifact(a.root, program, moved)
    with pytest.raises(RuntimeError, match="splats"):
        _rollouts(a, 0.1)
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_proxy_written_again_with_the_same_content_resumes(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """A proxy run again writes byte-different ``splats.pt`` with equal tensors (torch.save), so the record holds
    the splats' content, not the file's bytes."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    before = _hashes(_ro_dir(a))
    proxy_artifact(a.root, *thin_room)
    out = _rollouts(a, 0.1)
    assert out["complete"] and out["n_rollouts"] == 3
    assert all(_hashes(_ro_dir(a))[k] == v for k, v in before.items())


@pytest.mark.slow
def test_legacy_rollouts_are_refused_and_kept(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rollouts written before the record existed are neither resumed nor seeded, and nothing of them is
    deleted or overwritten."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    (_ro_dir(a) / "generation.json").unlink(missing_ok=True)
    before = _hashes(_ro_dir(a))
    with pytest.raises(RuntimeError, match="generation record"):
        _rollouts(a, 0.1)
    assert _hashes(_ro_dir(a)) == before
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    with pytest.raises(RuntimeError, match="generation record"):
        _rollouts(b, 0.1)
    assert not any(d.is_dir() for d in _ro_dir(b).iterdir())
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_top_up_seeds_the_same_rollouts(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The top-up workflow of docs/02 §4: an earlier run of the same inputs, mounted, is copied and extended."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    first = _rollouts(a, 0.1, n_rollouts=2)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    out = _rollouts(b, 0.1)
    assert out["complete"] and out["n_rollouts"] == 3 and out["n_seeded"] == 2
    assert out["generation_sha256"] == first["generation_sha256"]
    seeded = _hashes(_ro_dir(a))
    assert all(_hashes(_ro_dir(b))[k] == v for k, v in seeded.items())


@pytest.mark.slow
def test_features_refuse_latents_of_replaced_rollouts(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    assert _features(a)["complete"]
    shutil.rmtree(_ro_dir(a))  # the rollouts are made again under another cut, the latents stay
    _rollouts(a, 0.005, n_rollouts=2)
    latents = a.stage_dir("jepa_features", "simroom", create=False) / "latents"
    before = _hashes(latents)
    with pytest.raises(RuntimeError, match="r00000"):
        _features(a)
    assert _hashes(latents) == before
    assert _status(a, "jepa_features") == "failed"


@pytest.mark.slow
def test_features_refuse_another_clip_len_and_reuse_the_same(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _features(a)
    again = _features(a)
    assert again["complete"] and again["encoded"] == 0
    with pytest.raises(RuntimeError, match="clip_len"):
        _features(a, clip_len=2)
    with pytest.raises(RuntimeError, match="clip_len"):
        _features(a, clip_len=2, n_gpus=2)
    assert not (a.stage_dir("jepa_features", "simroom", create=False) / "shard0_config.json").exists()


@pytest.mark.slow
def test_features_refuse_legacy_and_orphan_latents(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _features(a)
    latents = a.stage_dir("jepa_features", "simroom", create=False) / "latents"
    shutil.copy(latents / "r00000.npz", latents / "r00099.npz")
    with pytest.raises(RuntimeError, match="r00099"):
        _features(a)
    (latents / "r00099.npz").unlink()
    for p in latents.glob("*.source.json"):
        p.unlink()
    with pytest.raises(RuntimeError, match="source record"):
        _features(a)
    assert (latents / "r00000.npz").exists() and (latents / "r00001.npz").exists()


@pytest.mark.slow
def test_features_encode_legacy_rollouts(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Rollouts with no generation record stay readable as the features stage's input."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    (_ro_dir(a) / "generation.json").unlink(missing_ok=True)
    out = _features(a)
    assert out["complete"] and out["n_rollouts"] == 2
