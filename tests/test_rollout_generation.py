"""A rollouts run, and the JEPA features cached from it, reuse earlier output only when it was made from the
same inputs (docs/01 §6.4 and §6.5): the generation record ``rollouts/generation.json`` and the source record
beside each latent. Before 2026-12-13 a run reused any finished ``rNNNNN`` folder and any existing latent, so a
``coverage_min_frac`` change (ADR-048 C3 B) kept the old trajectories and the manifest read ``done`` under the
new setting."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2 import stages
from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, save_npz, sha256_file, sha256_json
from world2.common.paths import Workspace
from world2.sim import generation as gen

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


# round 5: a rollouts folder whose manifest reads failed is refused as an input (``StageContext.input``)
FAILED_INPUT = r"is the output of a failed run.*Nothing there was changed"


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
    deleted or overwritten: a folder whose record alone is gone, then the folder as the code before records
    wrote it (no record and no rollout state)."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    (_ro_dir(a) / "generation.json").unlink()
    for as_before_records in (False, True):
        if as_before_records:
            for p in _ro_dir(a).glob("r*/rollout_state.json"):
                p.unlink()
        before = _hashes(_ro_dir(a))
        with pytest.raises(RuntimeError, match="generation record"):
            _rollouts(a, 0.1)
        assert _hashes(_ro_dir(a)) == before
        with monkeypatch.context() as m:
            m.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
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
    for p in latents.glob("*.npz"):
        _set_record(p, None)
    with pytest.raises(RuntimeError, match="source record"):
        _features(a)
    assert (latents / "r00000.npz").exists() and (latents / "r00001.npz").exists()


@pytest.mark.slow
def test_features_encode_legacy_rollouts(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Rollouts with no generation record stay readable as the features stage's input."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _legacy(_ro_dir(a), tmp_path / "away")
    out = _features(a)
    assert out["complete"] and out["n_rollouts"] == 2
    # the new latents record the rollout files they were made from, so a reader verifies them against this
    # folder although nothing records how its rollouts were generated
    from world2.jepa.features import VERIFIED, verify_latents

    assert verify_latents(_latents(a), gen.listed_rollouts(_ro_dir(a)), "jepa_train") == (True, VERIFIED)


# ---- round 2 (2026-12-14): per-rollout state, latent checks at every reader, shard recovery --------------------


def _content(d: Path) -> dict[str, Any]:
    """Every file under ``d`` by its bytes, an ``.npz`` by its arrays (the rule of the rollout inventory)."""
    out: dict[str, Any] = {}
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix == ".npz":
            arrays = load_npz(p)
            out[str(p.relative_to(d))] = {
                k: (a.dtype.str, a.shape, hashlib.sha256(a.tobytes()).hexdigest()) for k, a in arrays.items()
            }
        else:
            out[str(p.relative_to(d))] = sha256_file(p)
    return out


def _state(rdir: Path) -> Any:
    p = rdir / "rollout_state.json"
    return load_json(p) if p.is_file() else None


@pytest.mark.slow
def test_a_download_of_another_run_into_a_recorded_folder_is_refused(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F2: two runs pulled into one folder leave the last record beside the other run's rollouts. Neither a run
    in that folder nor a run seeded from it may count them, and neither folder changes."""
    a, b, c = (_ws(tmp_path, n, thin_room, proxy_artifact) for n in "abc")
    _rollouts(a, 0.1)
    _rollouts(b, 0.005, n_rollouts=1)
    for p in (_ro_dir(b) / "generation.json", _ro_dir(b) / "r00000"):  # b pulled over a: b's files win
        target = _ro_dir(a) / p.name
        if p.is_dir():
            shutil.rmtree(target)
            shutil.copytree(p, target)
        else:
            shutil.copy2(p, target)
    before = _hashes(_ro_dir(a))
    with pytest.raises(RuntimeError, match=r"r00001 \(another generation\), r00002 \(another generation\)"):
        _rollouts(a, 0.005)
    assert _hashes(_ro_dir(a)) == before
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    with pytest.raises(RuntimeError, match=r"r00001 \(another generation\).*Nothing was copied"):
        _rollouts(c, 0.005)
    assert not any(d.is_dir() for d in _ro_dir(c).iterdir())
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_a_rollout_with_no_state_in_a_recorded_folder_is_refused(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """F2: a rollout with no state (written before per-rollout state, or copied in by hand) is not this
    record's, whatever its files hold."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.005, n_rollouts=2)
    _rollouts(b, 0.1)
    shutil.copytree(_ro_dir(b) / "r00002", _ro_dir(a) / "r00002")
    (_ro_dir(a) / "r00002" / "rollout_state.json").unlink(missing_ok=True)
    before = _hashes(_ro_dir(a))
    with pytest.raises(RuntimeError, match=r"r00002 \(no rollout_state\.json\).*No rollout was deleted"):
        _rollouts(a, 0.005)
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_a_rollout_cut_off_after_its_video_is_made_again(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: the RGB video is written before the other modes. A run killed between them left a rollout the next
    run counted as finished. The rollout is made in a private build, so the cut leaves nothing under its name
    (the video was in the build, which its writer removes); the next run makes it, equal to a clean run's."""
    from world2.render import compositor

    a, clean = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "clean", thin_room, proxy_artifact)
    modes = ["rgb", "depth"]
    real = compositor.save_npz
    had_video: list[bool] = []

    def killed(path: Any, **arrays: Any) -> None:
        if Path(path).parent.name.startswith(".r00001."):  # r00001's build
            had_video.append((Path(path).parent / "rgb.mp4").exists())
            raise RuntimeError("killed after the video")
        real(path, **arrays)

    with monkeypatch.context() as m:
        m.setattr(compositor, "save_npz", killed)
        with pytest.raises(RuntimeError, match="killed after the video"):
            _rollouts(a, 0.1, modes=modes)
    assert had_video == [True]
    assert sorted(p.name for p in _ro_dir(a).iterdir()) == ["generation.json", "r00000"]
    out = _rollouts(a, 0.1, modes=modes)
    assert out["complete"] and out["n_rollouts"] == 3
    _rollouts(clean, 0.1, modes=modes)
    assert _content(_ro_dir(a)) == _content(_ro_dir(clean))


@pytest.mark.slow
def test_seg_only_rollouts_finish_and_resume_without_rendering(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: a rollout rendered with ``modes: [seg]`` has no RGB file; it is finished by its state, not by RGB."""
    from world2.render import compositor

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    out = _rollouts(a, 0.1, n_rollouts=2, modes=["seg"])
    assert out["complete"] and out["n_rollouts"] == 2
    before = _hashes(_ro_dir(a))

    def no_render(*args: Any, **kw: Any) -> None:
        raise AssertionError("a finished rollout was rendered again")

    monkeypatch.setattr(compositor, "render_rollout", no_render)
    again = _rollouts(a, 0.1, n_rollouts=2, modes=["seg"])
    assert again["complete"] and again["n_rollouts"] == 2
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_a_seed_copy_cut_off_does_not_read_finished(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4: a copy from a mounted run cut off after part of a video left a rollout the next run counted as
    finished. The copy is made in a private build, so nothing is under the rollout's name, and the next run
    copies it again whole."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    real = shutil.copyfile

    def cut(src: Any, dst: Any, *args: Any, **kw: Any) -> Any:
        if Path(src).name == "rgb.mp4" and Path(src).parent.name == "r00001":
            data = Path(src).read_bytes()
            Path(dst).write_bytes(data[: len(data) // 2])
            raise OSError("cut off mid-copy")
        return real(src, dst, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(shutil, "copyfile", cut)
        with pytest.raises(OSError, match="cut off mid-copy"):
            _rollouts(b, 0.1, n_rollouts=2)
    assert sorted(p.name for p in _ro_dir(b).iterdir()) == ["generation.json", "r00000"]
    out = _rollouts(b, 0.1, n_rollouts=2)
    assert out["complete"] and out["n_rollouts"] == 2 and out["n_seeded"] == 1
    assert _hashes(_ro_dir(b)) == _hashes(_ro_dir(a))


def _second_writer(ws: Workspace, frac: float, n: int, real: Any, seen: list[dict[str, str]]) -> Any:
    """``real`` wrapped: the first call runs another rollouts run in ``ws`` (its files go in ``seen``), then
    every call calls through."""

    def call(*args: Any, **kw: Any) -> Any:
        if not seen:
            seen.append({})  # before the run: its own calls go straight through
            _rollouts(ws, frac, n_rollouts=n)
            seen[0] = _hashes(_ro_dir(ws))
        return real(*args, **kw)

    return call


def _no_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filesystem that takes no ``flock``: the run goes on with a warning and nothing stops a second writer."""
    import errno
    import fcntl

    def refuse(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setattr(fcntl, "flock", refuse)


@pytest.mark.slow
def test_a_second_writer_is_refused_while_the_first_holds_the_folder(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8 where the folder takes a lock: a 0.005 writer that starts while the 0.1 writer runs is refused before it
    moves or writes anything, and the 0.1 writer finishes the folder as a run alone would."""
    from world2.sim import occupancy

    a, fresh = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "fresh", thin_room, proxy_artifact)
    real, refused = occupancy.coverage_grid, []

    def call(*args: Any, **kw: Any) -> Any:
        if not refused:
            before = _hashes(_ro_dir(a).parent)
            with pytest.raises(RuntimeError, match=r"another run of rollouts/simroom holds") as e:
                _rollouts(a, 0.005, n_rollouts=2)
            assert _hashes(_ro_dir(a).parent) == before
            refused.append(str(e.value))
        return real(*args, **kw)

    monkeypatch.setattr(occupancy, "coverage_grid", call)
    out = _rollouts(a, 0.1)
    monkeypatch.undo()
    assert refused and out["complete"] and out["n_rollouts"] == 3
    assert not (_ro_dir(a).parent / "_history").exists()
    _rollouts(fresh, 0.1)
    assert _starts(a) == _starts(fresh)


@pytest.mark.slow
def test_a_stale_writer_stops_at_another_generations_rollout(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8, the review's reproduction, on a folder that takes no lock: a 0.1 writer held after it claimed the folder,
    a 0.005 writer claims the empty folder and finishes, then the first resumes. It stops at the first rollout of
    the other generation and writes no rollout; a 0.005 run then finishes the folder as a fresh one would."""
    from world2.sim import occupancy

    a, fresh = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "fresh", thin_room, proxy_artifact)
    seen: list[dict[str, str]] = []
    _no_locks(monkeypatch)
    monkeypatch.setattr(occupancy, "coverage_grid", _second_writer(a, 0.005, 2, occupancy.coverage_grid, seen))
    with pytest.raises(RuntimeError, match=r"r00000 \(another generation\)"):
        _rollouts(a, 0.1)
    monkeypatch.undo()
    assert seen[0] and _hashes(_ro_dir(a)) == seen[0]  # the first writer wrote nothing after the second
    out = _rollouts(a, 0.005)
    assert out["complete"] and out["n_rollouts"] == 3
    _rollouts(fresh, 0.005)
    assert _starts(a) == _starts(fresh)


@pytest.mark.slow
def test_a_finished_state_whose_payload_is_gone_is_refused(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Round 3, P2-8 b: a finished state whose payload is gone is refused by the next run, not counted. (The
    window it came from, a writer at work under another generation's rollout on a folder that takes no lock, is
    closed by the private build: ``test_a_writer_installs_nothing_under_another_generations_record``.)"""
    a, fresh = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "fresh", thin_room, proxy_artifact)
    _rollouts(a, 0.005, n_rollouts=2)
    ro = _ro_dir(a)
    shutil.copytree(ro / "r00000", tmp_path / "kept")
    for p in (ro / "r00000").iterdir():
        if p.name != "rollout_state.json":
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    before = _hashes(ro)
    with pytest.raises(RuntimeError, match=r"r00000 \(missing: .*No rollout was deleted"):
        _rollouts(a, 0.005)
    assert _hashes(ro) == before
    shutil.rmtree(ro / "r00000")
    shutil.copytree(tmp_path / "kept", ro / "r00000")
    out = _rollouts(a, 0.005)
    assert out["complete"] and out["n_rollouts"] == 3
    _rollouts(fresh, 0.005)
    assert _content(ro) == _content(_ro_dir(fresh))


@pytest.mark.slow
def test_an_integer_and_its_float_are_one_setting(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """F11: ``duration_s: 1`` and ``1.0`` are one generation with one digest, the digest of the stored record."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    first = _rollouts(a, 0.1, n_rollouts=2, duration_s=1)
    before = _hashes(_ro_dir(a))
    out = _rollouts(a, 0.1, duration_s=1.0)
    assert out["complete"] and out["n_rollouts"] == 3
    assert out["generation_sha256"] == first["generation_sha256"]
    assert out["generation_sha256"] == sha256_json(load_json(_ro_dir(a) / "generation.json"))
    assert all(_hashes(_ro_dir(a))[k] == v for k, v in before.items())


@pytest.mark.slow
def test_a_non_finite_setting_is_refused_before_anything_is_written(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    with pytest.raises(RuntimeError, match=r"coverage_min_frac is nan, a non-finite number"):
        _rollouts(a, float("nan"))
    assert not _ro_dir(a).exists() or not any(_ro_dir(a).iterdir())


@pytest.mark.slow
def test_recovery_after_dead_shards_keeps_the_first_source(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F9: the parent seeds from the first root with rollouts it lacks (A: one of this generation); when every
    shard dies it finishes the rest itself and does not look for a source again (B: three of another cut)."""
    a, b, run, fresh = (_ws(tmp_path, n, thin_room, proxy_artifact) for n in ("a", "b", "run", "fresh"))
    _rollouts(a, 0.1, n_rollouts=1)
    _rollouts(b, 0.005)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", os.pathsep.join([str(a.artifacts), str(b.artifacts)]))
    monkeypatch.setattr(stages, "_launch_shards", lambda ctx, n_gpus: [1] * n_gpus)
    out = _rollouts(run, 0.1, n_gpus=2)
    assert out["complete"] and out["n_rollouts"] == 3 and out["n_seeded"] == 1
    monkeypatch.delenv("WORLD2_INPUT_ROOTS")
    _rollouts(fresh, 0.1)
    assert _content(_ro_dir(run)) == _content(_ro_dir(fresh))


# the features and training chain: 6 latent steps per rollout (12 frames, clip_len 4), two training steps
LONG = {"duration_s": 3.0}
TRAIN = [
    "train.steps=2",
    "train.checkpoint_every=2",
    "train.log_every=1",
    "train.context=2",
    "train.horizon=2",
    "train.batch_size=2",
]


def _train(ws: Workspace) -> dict[str, Any]:
    cfg = stages.load_stage_config("jepa_train", "simroom", TRAIN)
    return stages.run("jepa_train", "simroom", cfg, ws, TimeBudget.unlimited())


@pytest.mark.slow
@pytest.mark.parametrize("reader", ["jepa_features", "jepa_train", "jepa_plan_eval"])
def test_reader_refuses_a_finished_manifest_of_another_generation(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, reader: str
) -> None:
    """A pull stopped after the second run's complete record arrived. All the old rollout files still agree
    with each other and with their own proxy, and the second manifest still matches its metrics."""
    from world2.kaggle.artifacts import read_run_record

    a, b = (_ws(tmp_path, name, thin_room, proxy_artifact) for name in "ab")
    first = _rollouts(a, 0.1, **LONG)
    if reader != "jepa_features":
        _features(a)
    if reader == "jepa_plan_eval":
        _train(a)
    second = _rollouts(b, 0.005, **LONG)
    assert first["generation_sha256"] != second["generation_sha256"]
    for name in ("manifest.json", "metrics.json"):
        shutil.copy2(_ro_dir(b).parent / name, _ro_dir(a).parent / name)
    assert read_run_record(_ro_dir(a).parent).metrics["generation_sha256"] == second["generation_sha256"]
    before = _hashes(_ro_dir(a).parent)
    with pytest.raises(RuntimeError, match="generation_sha256"):
        if reader == "jepa_features":
            _features(a)
        elif reader == "jepa_train":
            _train(a)
        else:
            plan = stages.load_stage_config(reader, "simroom", ["clip_len=4", "n_goals=1", "max_steps=2"])
            stages.run(reader, "simroom", plan, a, TimeBudget.unlimited())
    assert _hashes(_ro_dir(a).parent) == before
    assert _status(a, reader) == "failed"
    assert not (a.stage_dir(reader, "simroom") / "metrics.json").exists()


@pytest.mark.slow
def test_partial_rollout_manifest_cannot_downgrade_to_legacy(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """A partial run also names its generation. Losing all the records must not turn it into a legacy run."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=1)
    cfg = {**CFG, "coverage_min_frac": 0.1}
    stages.run("rollouts", "simroom", cfg, a, TimeBudget(deadline=0.0))
    assert _status(a) == "partial"
    assert _features(a)["n_rollouts"] == 1
    (_ro_dir(a) / "generation.json").unlink()
    (_ro_dir(a) / "r00000" / "rollout_state.json").unlink()
    with pytest.raises(RuntimeError, match="generation_sha256"):
        _features(a)


def _latents(ws: Workspace) -> Path:
    return ws.stage_dir("jepa_features", "simroom", create=False) / "latents"


def _record(path: Path) -> Any:
    """The source record inside a latent."""
    return json.loads(str(load_npz(path)["source_record"]))


def _set_record(path: Path, record: Any) -> None:
    """Rewrite a latent with ``record`` as its source record, or with none (a legacy latent) when it is None."""
    arrays = {k: v for k, v in load_npz(path).items() if k != "source_record"}
    if record is not None:
        arrays["source_record"] = np.array(json.dumps(record, sort_keys=True))
    save_npz(path, **arrays)


@pytest.mark.slow
def test_training_and_planning_refuse_stale_mounted_features(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: a workspace with new rollouts and a mounted earlier run whose features were made from other
    rollouts. Training and plan evaluation read both and stop before reading a latent."""
    old, new = _ws(tmp_path, "old", thin_room, proxy_artifact), _ws(tmp_path, "new", thin_room, proxy_artifact)
    _rollouts(old, 0.1, **LONG)
    _features(old)
    trained = _train(old)
    _rollouts(new, 0.005, **LONG)  # the same names, other trajectories
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(old.artifacts))
    before = _hashes(old.artifacts)
    with pytest.raises(RuntimeError, match=r"jepa_train: the latents .* do not match.*r00000 \(rollout_files"):
        _train(new)
    assert not list(new.stage_dir("jepa_train", "simroom", create=False).glob("*.pt"))
    plan = stages.load_stage_config("jepa_plan_eval", "simroom", ["n_goals=2", "max_steps=6", "image=[64,48]"])
    with pytest.raises(RuntimeError, match=r"jepa_plan_eval: the latents .* do not match"):
        stages.run("jepa_plan_eval", "simroom", plan, new, TimeBudget.unlimited())
    assert _hashes(old.artifacts) == before
    assert trained["latents_verified"] is True  # the features of its own rollouts


@pytest.mark.slow
def test_training_checks_its_latents_against_its_rollouts(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """F1: training stops on a latent whose rollout is not in the rollouts input, and on a mix of recorded and
    legacy latents; latents with no record at all (features made before records) are read with
    ``latents_verified: false``."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    latents, ro = _latents(a), _ro_dir(a)
    before = _hashes(latents)
    shutil.move(ro / "r00002", tmp_path / "r00002")
    with pytest.raises(RuntimeError, match=r"not in this run's input \(r00002\)"):
        _train(a)
    shutil.move(tmp_path / "r00002", ro / "r00002")
    assert _hashes(latents) == before
    _set_record(latents / "r00001.npz", None)
    mixed = _hashes(latents)
    with pytest.raises(RuntimeError, match=r"mix latents with and without source records \(no record: r00001\)"):
        _train(a)
    assert _hashes(latents) == mixed
    for p in latents.glob("*.npz"):
        _set_record(p, None)
    out = _train(a)
    assert out["latents_verified"] is False and out["complete"]


@pytest.mark.slow
def test_sharded_features_stop_when_the_children_refuse(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """F3: latents recorded under another encoder class (an ``auto`` run that fell back to TinyEncoder, then a
    run where V-JEPA 2 loads; simulated by rewriting the records' class). Each child refuses; the parent then
    checks the class itself and fails the stage, and no latent is written."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    _features(a)
    latents = _latents(a)
    for p in latents.glob("*.npz"):
        record = _record(p)
        record["encoder"]["class"] = "HfVjepa2Encoder"
        _set_record(p, record)
    before = _hashes(latents)
    with pytest.raises(RuntimeError, match=r"encoder\.class"):
        _features(a, n_gpus=2)
    assert _hashes(latents) == before
    for name in ("r00001", "r00002"):  # partial: one child has nothing of its own to reuse, and still refuses
        (latents / f"{name}.npz").unlink()
    before = _hashes(latents)
    with pytest.raises(RuntimeError, match=r"encoder\.class"):
        _features(a, n_gpus=2)
    assert _hashes(latents) == before


@pytest.mark.slow
@pytest.mark.parametrize("restore", [True, False], ids=["restored", "left"])
def test_a_rollout_replaced_while_it_is_encoded_is_not_reused(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, restore: bool
) -> None:
    """F7, round 3 (P1-2): the latent is encoded from a private copy of the rollout's files, and its record is
    taken from that copy. r00001's files replaced by r00000's once the encode has begun change neither: the
    stored latent is the one a clean run makes. Left replaced, the next run refuses the rollout (its state no
    longer matches it); replaced and restored, the folder reads as it was and the latent is still right."""
    from world2.jepa import features

    a, clean = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "clean", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _rollouts(clean, 0.1, n_rollouts=2)
    _features(clean)
    ro = _ro_dir(a)
    shutil.copytree(ro / "r00001", tmp_path / "saved")
    real = features.encode_rollout

    def replace_during(encoder: Any, rollout_dir: Any, *args: Any, **kw: Any) -> Any:
        if Path(rollout_dir).name != "r00001":
            return real(encoder, rollout_dir, *args, **kw)
        for f in ("rgb.mp4", "rollout.npz"):
            shutil.copy2(ro / "r00000" / f, ro / "r00001" / f)
        z = real(encoder, rollout_dir, *args, **kw)
        if restore:
            for f in ("rgb.mp4", "rollout.npz"):
                shutil.copy2(tmp_path / "saved" / f, ro / "r00001" / f)
        return z

    with monkeypatch.context() as m:
        m.setattr(features, "encode_rollout", replace_during)
        _features(a)
    got, want = _arrays(_latents(a) / "r00001.npz"), _arrays(_latents(clean) / "r00001.npz")
    assert "source_record" in got and got == want  # every array, the record among them
    if restore:
        again = _features(a)
        assert again["complete"] and again["encoded"] == 0
    else:
        with pytest.raises(RuntimeError, match=r"r00001 \(changed: rgb\.mp4, rollout\.npz\)"):
            _features(a)


@pytest.mark.slow
def test_a_rollout_changed_before_its_encode_publishes_nothing(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """Round 3 (P1-2): a rollout whose files no longer match its state when its private copy is taken (changed
    after the stage listed it) is refused; no latent of it is written."""
    from world2.jepa import features
    from world2.jepa.encoder import get_encoder

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    ro, out = _ro_dir(a), tmp_path / "latents"
    listing = gen.listed_rollouts(ro)  # what the stage sees when it starts
    shutil.copy2(ro / "r00000" / "rgb.mp4", ro / "r00001" / "rgb.mp4")
    with pytest.raises(RuntimeError, match=r"r00001 \(changed: rgb\.mp4\)"):
        features.encode_rollouts(
            get_encoder("tiny"),
            [ro / "r00000", ro / "r00001"],
            out,
            clip_len=4,
            encoding={"kind": "tiny", "kwargs": {}},
            listing=listing,
        )
    assert sorted(p.name for p in out.iterdir()) == ["r00000.npz"]


# ---- round 3 (2026-12-14): a state vouches only for its own files; one seed source; latents from a snapshot ----


@pytest.mark.slow
def test_a_state_vouches_only_for_its_own_files(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1: a finished state lists its rollout's files with their hashes. Files swapped in from another
    rollout, a file gone or one added stop the generating stage, a seeded run and a reader, naming the rollout and
    the files; nothing is deleted, made again or copied."""
    a, c = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "c", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    ro = _ro_dir(a)
    shutil.copytree(ro / "r00000", tmp_path / "saved")
    for f in ("rgb.mp4", "rollout.npz"):
        shutil.copy2(ro / "r00001" / f, ro / "r00000" / f)
    before = _hashes(ro)
    with pytest.raises(RuntimeError, match=r"r00000 \(changed: rgb\.mp4, rollout\.npz\)"):
        _features(a)  # the folder's manifest still reads done: the reader's own check stops it
    with pytest.raises(RuntimeError, match=r"r00000 \(changed: rgb\.mp4, rollout\.npz\).*No rollout was deleted"):
        _rollouts(a, 0.1, n_rollouts=2)
    assert _hashes(ro) == before
    with pytest.raises(RuntimeError, match=FAILED_INPUT):
        _features(a)  # round 5: the refused rerun's folder is no input without a word
    with pytest.raises(RuntimeError, match=r"r00000 \(changed: rgb\.mp4, rollout\.npz\)"):
        _features(a, accept_failed_rollouts=True)  # and the word does not pass the reader's check
    assert not _latents(a).exists() or not list(_latents(a).glob("*.npz"))
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    with pytest.raises(RuntimeError, match=r"r00000 \(changed: rgb\.mp4, rollout\.npz\).*Nothing was copied"):
        _rollouts(c, 0.1, n_rollouts=2)
    assert not any(d.is_dir() for d in _ro_dir(c).iterdir())
    monkeypatch.delenv("WORLD2_INPUT_ROOTS")
    shutil.rmtree(ro / "r00000")
    shutil.copytree(tmp_path / "saved", ro / "r00000")
    (ro / "r00001" / "rgb.mp4").unlink()
    (ro / "r00001" / "notes.txt").write_text("not the writer's")
    before = _hashes(ro)
    with pytest.raises(RuntimeError, match=r"r00001 \(missing: rgb\.mp4; extra: notes\.txt\)"):
        _rollouts(a, 0.1, n_rollouts=2)
    assert _hashes(ro) == before


@pytest.mark.slow
def test_a_seed_copy_that_lands_short_is_not_finished(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1, the destination side of a seed copy: a copy that returns without error but leaves a short file is
    compared with the source's state before it is marked finished; the run stops, and the next run copies it
    again whole."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    real = shutil.copyfile

    def short(src: Any, dst: Any, *args: Any, **kw: Any) -> Any:
        if Path(src).name == "rgb.mp4" and Path(src).parent.name == "r00001":
            data = Path(src).read_bytes()
            Path(dst).write_bytes(data[: len(data) // 2])
            return dst
        return real(src, dst, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(shutil, "copyfile", short)
        with pytest.raises(RuntimeError, match=r"r00001 \(changed: rgb\.mp4\)"):
            _rollouts(b, 0.1, n_rollouts=2)
    assert sorted(p.name for p in _ro_dir(b).iterdir()) == ["generation.json", "r00000"]
    out = _rollouts(b, 0.1, n_rollouts=2)
    assert out["complete"] and out["n_rollouts"] == 2
    assert _hashes(_ro_dir(b)) == _hashes(_ro_dir(a))


def _killed_render(name: str) -> Any:
    from world2.render import compositor

    real = compositor.render_rollout

    def call(ro: Any, assets: Any, renderer: Any, out_dir: Any, *args: Any, **kw: Any) -> Any:
        if Path(out_dir).name == name or Path(out_dir).name.startswith(f".{name}."):  # the name or its build
            raise RuntimeError(f"killed while {name} renders")
        return real(ro, assets, renderer, out_dir, *args, **kw)

    return call


@pytest.mark.slow
def test_files_put_under_an_unmade_rollouts_name_stop_the_run(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-8 a, as the private build has it: a killed render leaves nothing under the rollout's name, and a run
    never removes anything there. A file someone puts under that name stops the run with nothing deleted; an
    empty folder there is taken, and the rollout is made, equal to a clean run's."""
    from world2.render import compositor

    a, clean = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "clean", thin_room, proxy_artifact)
    with monkeypatch.context() as m:
        m.setattr(compositor, "render_rollout", _killed_render("r00001"))
        with pytest.raises(RuntimeError, match="killed while r00001 renders"):
            _rollouts(a, 0.1, n_rollouts=2)
    cut = _ro_dir(a) / "r00001"
    assert sorted(p.name for p in _ro_dir(a).iterdir()) == ["generation.json", "r00000"]
    cut.mkdir()
    (cut / "notes.txt").write_text("the owner's notes")
    before = _hashes(_ro_dir(a))
    with pytest.raises(RuntimeError, match=r"r00001 \(no rollout_state\.json\).*No rollout was deleted"):
        _rollouts(a, 0.1, n_rollouts=2)
    assert _hashes(_ro_dir(a)) == before
    (cut / "notes.txt").unlink()  # the empty folder stays: a blank name, which the rename takes
    out = _rollouts(a, 0.1, n_rollouts=2)
    assert out["complete"] and out["n_rollouts"] == 2
    _rollouts(clean, 0.1, n_rollouts=2)
    assert _content(_ro_dir(a)) == _content(_ro_dir(clean))


@pytest.mark.slow
def test_the_seed_source_stays_the_first_root_once_it_is_used_up(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-5: the seed source is the first root that holds rollouts in the wanted range, whether or not this run
    already has them. A run that took A's one rollout and stopped resumes without consulting B (three rollouts of
    another cut) and finishes as a fresh run would."""
    a, b, run, fresh = (_ws(tmp_path, n, thin_room, proxy_artifact) for n in ("a", "b", "run", "fresh"))
    _rollouts(a, 0.1, n_rollouts=1)
    _rollouts(b, 0.005)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", os.pathsep.join([str(a.artifacts), str(b.artifacts)]))
    cfg = {**CFG, "coverage_min_frac": 0.1}
    first = stages.run("rollouts", "simroom", cfg, run, TimeBudget(deadline=0.0))
    assert not first["complete"] and first["n_rollouts"] == 1 and first["n_seeded"] == 1
    out = _rollouts(run, 0.1)
    assert out["complete"] and out["n_rollouts"] == 3 and out["n_seeded"] == 0
    monkeypatch.delenv("WORLD2_INPUT_ROOTS")
    _rollouts(fresh, 0.1)
    assert _content(_ro_dir(run)) == _content(_ro_dir(fresh))


@pytest.mark.slow
def test_a_budget_stop_counts_finished_rollouts_only(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-6: r00000 unfinished (cut in its render), r00001 finished (by a shard child). A run whose budget is
    spent at once reports one rollout and the actions of one, in one process and sharded alike."""
    from world2.render import compositor

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    cfg = {**CFG, "coverage_min_frac": 0.1, "n_rollouts": 2}
    with monkeypatch.context() as m:
        m.setattr(compositor, "render_rollout", _killed_render("r00000"))
        with pytest.raises(RuntimeError, match="killed while r00000 renders"):
            stages.run("rollouts", "simroom", cfg, a, TimeBudget.unlimited())
    child = {**cfg, "shard": 1, "n_shards": 2, stages.SHARD_CHILD: True}
    stages.run("rollouts", "simroom", child, a, TimeBudget.unlimited())
    single = stages.run("rollouts", "simroom", cfg, a, TimeBudget(deadline=0.0))
    monkeypatch.setattr(stages, "_launch_shards", lambda ctx, n_gpus: [0] * n_gpus)
    sharded = stages.run("rollouts", "simroom", {**cfg, "n_gpus": 2}, a, TimeBudget(deadline=0.0))
    for out in (single, sharded):
        assert (out["n_rollouts"], out["actions"]["n_rollouts"], out["complete"]) == (1, 1, False)


@pytest.mark.slow
def test_state_files_without_a_generation_record_are_not_legacy(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """P3-9: a folder whose rollouts carry states but whose generation record is gone is not a legacy folder;
    a reader stops and reads, writes and deletes nothing."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    (_ro_dir(a) / "generation.json").unlink()
    before = _hashes(_ro_dir(a))
    with pytest.raises(RuntimeError, match=r"rollout_state\.json.*generation\.json"):
        gen.listed_rollouts(_ro_dir(a))
    with pytest.raises(RuntimeError, match=r"generation_sha256.*generation\.json"):
        _features(a)
    assert _hashes(_ro_dir(a)) == before
    assert not _latents(a).exists() or not list(_latents(a).glob("*.npz"))


@pytest.mark.slow
def test_features_stop_on_a_rollouts_input_with_no_finished_rollout(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P3-10: a rollouts input with no finished rollout stops jepa_features; no manifest reads it complete with
    nothing encoded."""
    from world2.render import compositor

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    with monkeypatch.context() as m:
        m.setattr(compositor, "render_rollout", _killed_render("r00000"))
        with pytest.raises(RuntimeError, match="killed while r00000 renders"):
            _rollouts(a, 0.1, n_rollouts=1)
    with pytest.raises(RuntimeError, match=FAILED_INPUT):
        _features(a)  # round 5: the killed run's manifest reads failed, which stops the reader first
    assert _status(a, "jepa_features") == "failed"
    with pytest.raises(RuntimeError, match=r"no finished rollout"):
        _features(a, accept_failed_rollouts=True)
    assert _status(a, "jepa_features") == "failed"


def test_no_latent_is_not_verified(tmp_path: Path) -> None:
    """P2-3: a check that checked no latent does not read verified; it gives the reason a consumer records."""
    from world2.jepa.features import verify_latents

    (tmp_path / "latents").mkdir()
    result = verify_latents(tmp_path / "latents", gen.Listing(tmp_path / "rollouts", [], None, {}), "jepa_train")
    assert result is not True
    verified, reason = result
    assert verified is False and reason and "no latent" in reason


def test_readers_compare_encoders_as_features_does(tmp_path: Path) -> None:
    """Two records that spell one value two ways (``seed: 7`` and ``seed: 7.0``, as two config files can) are one
    encoder's to ``check_latents``, so the stages that read them take the folder as one encoder's and a reader
    configured either way finds no difference. The records here are written by hand: no run of ``TinyEncoder``
    made them (it takes an integer seed). A boolean is never a number: ``seed: true`` beside ``seed: 1`` is two
    encoders."""
    from world2.jepa.features import SOURCE_SCHEMA, encoding_differences, verify_latents

    d = tmp_path / "latents"
    d.mkdir()

    def record(seed: object) -> dict[str, Any]:
        return {
            "schema": SOURCE_SCHEMA,
            "clip_len": 4,
            "encoder": {"kind": "tiny", "kwargs": {"seed": seed}, "class": "TinyEncoder"},
            "rollout_files": {"rollout.npz": "0" * 64, "rgb.mp4": "1" * 64},
        }

    for name, seed in (("r00000", 7), ("r00001", 7.0)):
        save_npz(d / f"{name}.npz", z=np.zeros((2, 1, 3), np.float16))
        _set_record(d / f"{name}.npz", record(seed))
    verified, reason = verify_latents(d, None, "jepa_train")
    assert verified is False and "no rollouts input" in reason
    for seed in (7, 7.0):
        assert encoding_differences(d, 4, record(seed)["encoder"], "jepa_train") == []
    assert encoding_differences(d, 4, record(8)["encoder"], "jepa_train") != []
    for name, seed in (("r00000", 1), ("r00001", True)):
        _set_record(d / f"{name}.npz", record(seed))
    with pytest.raises(RuntimeError, match=r"more than one encoder"):
        verify_latents(d, None, "jepa_train")
    assert encoding_differences(d, 4, record(True)["encoder"], "jepa_train") != []


def test_a_reader_setting_given_as_a_tuple_is_the_list_the_record_holds(tmp_path: Path) -> None:
    """Review of the fix wave, P3: a record is JSON, so ``grid: (4, 4)`` given in code is saved as ``[4, 4]``. The
    reader compared its own tuple with that list, reported a difference between two equal spellings and the stage
    wrote ``latents_verified: false``. A reader's setting is read as the record would hold it."""
    from world2.jepa.features import SOURCE_SCHEMA, encoding_differences

    d = tmp_path / "latents"
    d.mkdir()
    made = {"kind": "tiny", "kwargs": {"seed": 7, "grid": [4, 4]}, "class": "TinyEncoder"}
    save_npz(d / "r00000.npz", z=np.zeros((2, 1, 3), np.float16))
    files = {"rollout.npz": "0" * 64, "rgb.mp4": "1" * 64}
    _set_record(d / "r00000.npz", {"schema": SOURCE_SCHEMA, "clip_len": 4, "encoder": made, "rollout_files": files})
    assert encoding_differences(d, 4, {**made, "kwargs": {"seed": 7, "grid": (4, 4)}}, "jepa_train") == []
    assert encoding_differences(d, 4, {**made, "kwargs": {"seed": 7, "grid": (4, 5)}}, "jepa_train") != []


def test_a_setting_given_as_a_numpy_value_is_the_number_the_record_holds(tmp_path: Path) -> None:
    """Review of the second wave, P3: a setting that reaches the reader or the writer as a NumPy scalar or array
    (``np.int64(7)``, a grid from ``np.array``) raised ``TypeError`` in the JSON round trip that stands for the
    record. It is the plain number or list ``save_json`` would have written."""
    from world2.jepa.features import SOURCE_SCHEMA, encoding_differences, latent_source

    d = tmp_path / "latents"
    d.mkdir()
    made = {"kind": "tiny", "kwargs": {"seed": 7, "grid": [4, 4]}, "class": "TinyEncoder"}
    save_npz(d / "r00000.npz", z=np.zeros((2, 1, 3), np.float16))
    files = {"rollout.npz": "0" * 64, "rgb.mp4": "1" * 64}
    _set_record(d / "r00000.npz", {"schema": SOURCE_SCHEMA, "clip_len": 4, "encoder": made, "rollout_files": files})
    given = {**made, "kwargs": {"seed": np.int64(7), "grid": np.array([4, 4])}}
    assert encoding_differences(d, np.int64(4), given, "jepa_train") == []
    assert encoding_differences(d, np.int64(5), given, "jepa_train") != []
    assert encoding_differences(d, 4, {**made, "kwargs": {"seed": np.int64(8), "grid": [4, 4]}}, "jepa_train") != []
    rollout = tmp_path / "r00000"
    rollout.mkdir()
    save_npz(rollout / "rollout.npz", t=np.zeros(2))
    (rollout / "rgb.mp4").write_bytes(b"b")
    src = latent_source(rollout, np.int64(4), given)
    assert src["clip_len"] == 4 and type(src["clip_len"]) is int and src["encoder"] == made


def test_every_latent_record_is_validated(tmp_path: Path) -> None:
    """P2-4, round 4 (finding 14): each source record is checked, not the first only, by one reader with one
    message on reuse (``check_latents``) and on consumption (``verify_latents``, with or without a rollouts
    input): a float or bool ``clip_len``, an encoder without its fields, ``rollout_files`` that are not one
    rollout's files with digests, and a record that is not a JSON string are refused, and nothing is changed.
    With no rollouts input a folder that mixes clip lengths or encoder classes is refused."""
    from world2.jepa.features import SOURCE_SCHEMA, check_latents, verify_latents

    d, ro = tmp_path / "latents", tmp_path / "rollouts"
    d.mkdir()
    for name in ("r00000", "r00001"):  # rollouts the records' digests do not need to match: a record is read first
        (ro / name).mkdir(parents=True)
        np.savez(ro / name / "rollout.npz", t=np.arange(2))
        (ro / name / "rgb.mp4").write_bytes(b"video")
    good = {
        "schema": SOURCE_SCHEMA,
        "clip_len": 4,
        "encoder": {"kind": "tiny", "kwargs": {}, "class": "TinyEncoder"},
        "rollout_files": {"rollout.npz": "0" * 64, "rgb.mp4": "1" * 64},
    }
    for name in ("r00000", "r00001"):
        save_npz(d / f"{name}.npz", z=np.zeros((2, 1, 3), np.float16))
        _set_record(d / f"{name}.npz", good)
    verified, reason = verify_latents(d, None, "jepa_train")
    assert verified is False and "no rollouts input" in reason
    rollouts = [ro / "r00000", ro / "r00001"]
    for bad in (
        {"clip_len": 0},
        {"clip_len": True},
        {"clip_len": 4.0},
        {"encoder": {"kind": "tiny"}},
        {"rollout_files": {"a": 1}},
        {"rollout_files": {"oops": "wrong"}},
        {"rollout_files": {"rollout.npz": "0" * 64, "rgb.mp4": "x"}},
        {"extra": 1},
    ):
        _set_record(d / "r00001.npz", {**good, **bad})
        before = _hashes(d)
        whole = r"the source record in .*r00001\.npz is not a whole world2\.latent-source/2 record"
        with pytest.raises(RuntimeError, match=r"jepa_features: " + whole):
            check_latents(d, rollouts, 4, good["encoder"])
        for given in (None, gen.Listing(ro, rollouts, None, {})):  # a rollouts folder from before records
            with pytest.raises(RuntimeError, match=r"jepa_train: " + whole):
                verify_latents(d, given, "jepa_train")
        assert _hashes(d) == before
    arrays = load_npz(d / "r00001.npz")
    save_npz(d / "r00001.npz", **{**arrays, "source_record": np.frombuffer(b"{}", np.uint8)})
    with pytest.raises(RuntimeError, match=r"r00001\.npz is not a whole .* not a JSON string"):
        verify_latents(d, None, "jepa_train")
    _set_record(d / "r00001.npz", {**good, "clip_len": 8})
    with pytest.raises(RuntimeError, match=r"clip_len"):
        verify_latents(d, None, "jepa_train")
    _set_record(d / "r00001.npz", {**good, "encoder": {**good["encoder"], "class": "HfVjepa2Encoder"}})
    with pytest.raises(RuntimeError, match=r"encoder"):
        verify_latents(d, None, "jepa_train")


@pytest.mark.slow
def test_planning_records_a_clip_length_other_than_the_latents(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """P2-4: plan evaluation compares the encoder and ``clip_len`` the latents were made with to its own. The
    committed SimRoom configs differ (features ``clip_len`` 8, planning 16), so a difference is recorded and the
    latents do not read verified; the stage is not stopped."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)  # clip_len 4
    _train(a)
    plan = stages.load_stage_config("jepa_plan_eval", "simroom", ["n_goals=2", "max_steps=6", "image=[64,48]"])
    out = stages.run("jepa_plan_eval", "simroom", plan, a, TimeBudget.unlimited())
    assert out["latents_verified"] is False
    assert "clip_len 4 in the latents' records, 16 here" in out["latents_reason"]


@pytest.mark.slow
def test_refiner_lists_finished_rollouts_only(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-7: the refiner's rollout list goes through the finished-rollout check; a rollout cut off after its
    videos (before its depth) is not listed. The writer is killed outright here (it does not get to remove its
    build), so the videos stay on disk, in a build no reader lists. The same videos under the rollout's name
    with no state (Codex pass 4: the visible case) are not listed either."""
    from world2.refiner.data import list_rollouts
    from world2.render import compositor

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    real = compositor.save_npz

    def killed(path: Any, **arrays: Any) -> None:
        if Path(path).parent.name.startswith(".r00001."):  # r00001's build
            raise RuntimeError("killed after the videos")
        real(path, **arrays)

    with monkeypatch.context() as m:
        m.setattr(compositor, "save_npz", killed)
        m.setattr(gen, "drop", lambda bdir: None)
        with pytest.raises(RuntimeError, match="killed after the videos"):
            _rollouts(a, 0.1, n_rollouts=2, modes=["rgb", "proxy", "depth"])
    (left,) = _builds(_ro_dir(a))
    assert (left / "proxy.mp4").exists() and (left / "rgb.mp4").exists()
    assert list_rollouts(_ro_dir(a).parent) == [_ro_dir(a) / "r00000"]
    # the same videos under the rollout's own name, with no state: visible, in a recorded folder, and not finished
    shutil.copytree(left, _ro_dir(a) / "r00001")
    assert (_ro_dir(a) / "r00001" / "rgb.mp4").exists() and not (_ro_dir(a) / "r00001" / gen.STATE_FILE).exists()
    assert list_rollouts(_ro_dir(a).parent) == [_ro_dir(a) / "r00000"]


@pytest.mark.slow
def test_sharded_features_recover_on_the_encoders_device(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P3-11 a: when every child dies the parent encodes the rest itself on the device the ordinary path uses
    for that encoder (TinyEncoder: the CPU), not on the stage's GPU."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    monkeypatch.setattr(stages.StageContext, "device", lambda self: "cuda")
    monkeypatch.setattr(stages, "_launch_shards", lambda ctx, n_gpus: [1] * n_gpus)
    out = _features(a, n_gpus=2)
    assert out["complete"] and out["n_rollouts"] == 2


@pytest.mark.slow
def test_latent_dim_comes_from_a_latent_that_exists(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """P3-11 b: a shard stopped by its budget with its first latent missing and a later one present reads the
    latent size from the one present."""
    from world2.jepa import features
    from world2.jepa.encoder import get_encoder

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _features(a)
    latents, ro = _latents(a), _ro_dir(a)
    (latents / "r00000.npz").unlink()
    info = features.encode_rollouts(
        get_encoder("tiny"),
        [ro / "r00000", ro / "r00001"],
        latents,
        clip_len=4,
        budget=TimeBudget(deadline=0.0),
        write_norm_json=False,
        encoding={"kind": "tiny", "kwargs": {}},
        listing=gen.listed_rollouts(ro),
    )
    assert info["n_rollouts"] == 1 and info["latent_dim"] == load_npz(latents / "r00001.npz")["z"].shape[-1]


# ---- round 4 (2026-12-14): the source record travels inside the latent; a latent is never deleted ------------


def _arrays(path: Path) -> dict[str, Any]:
    """Every array of an ``.npz``, by name: dtype, shape and the hash of its bytes."""
    return {k: (v.dtype.str, v.shape, hashlib.sha256(v.tobytes()).hexdigest()) for k, v in load_npz(path).items()}


@pytest.mark.slow
def test_a_latent_from_another_run_is_refused_by_reuse_and_by_training(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """Round 4 (finding 1): the latent file of another run (coverage 0.1) left in place of this run's (0.005),
    as an interrupted download or a copy leaves it. Its record goes with it, so features reuse refuses it, and
    training refuses it before reading a latent; nothing is deleted or encoded again."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    _rollouts(b, 0.005, **LONG)
    _features(b)
    old, new = _latents(a) / "r00000.npz", _latents(b) / "r00000.npz"
    assert not np.array_equal(load_npz(old)["z"], load_npz(new)["z"])  # the premise: another trajectory
    shutil.copy2(old, new)
    before = _hashes(_latents(b))
    with pytest.raises(RuntimeError, match=r"made from other rollouts or settings \(r00000 \(rollout_files"):
        _features(b)
    assert _hashes(_latents(b)) == before
    with pytest.raises(RuntimeError, match=r"jepa_train: the latents .* do not match.*r00000 \(rollout_files"):
        _train(b)
    assert _hashes(_latents(b)) == before


@pytest.mark.slow
@pytest.mark.parametrize("arrival", ["same", "other", "save-failed"])
def test_a_latent_that_arrives_during_an_encode_is_not_deleted(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, arrival: str
) -> None:
    """Round 4 (finding 9): r00001's latent is missing, so the run encodes it, and a latent of r00001 arrives in
    the folder while it does (another process, a download). It is never deleted or overwritten: one made from
    the same rollout and settings is kept and counted (``same``); one from elsewhere (``other``: no record)
    stops the run; and when this run's own save fails (``save-failed``) the error is raised with the arrival
    whole."""
    from world2.jepa import features

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _features(a)
    latents = _latents(a)
    target = latents / "r00001.npz"
    made = load_npz(target)
    arrived = {**made, "z": made["z"] + np.float16(1)} if arrival != "other" else {"z": made["z"] + np.float16(1)}
    target.unlink()
    real_encode, real_save = features.encode_rollout, np.savez_compressed
    failing = [False]

    def arrive(encoder: Any, rollout_dir: Any, *args: Any, **kw: Any) -> Any:  # only r00001 is encoded
        d = real_encode(encoder, rollout_dir, *args, **kw)
        real_save(target, **arrived)
        failing[0] = arrival == "save-failed"
        return d

    def save(file: Any, *args: Any, **kw: Any) -> None:
        if failing[0]:
            raise OSError("the save failed")
        real_save(file, *args, **kw)

    with monkeypatch.context() as m:
        m.setattr(features, "encode_rollout", arrive)
        m.setattr(np, "savez_compressed", save)
        if arrival == "same":
            out = _features(a)
            assert out["complete"] and out["n_rollouts"] == 2
        else:
            with pytest.raises((RuntimeError, OSError), match=r"the save failed|Nothing was deleted or overwritten"):
                _features(a)
    got = load_npz(target)
    assert set(got) == set(arrived)
    for k, v in arrived.items():
        np.testing.assert_array_equal(got[k], v)


@pytest.mark.slow
@pytest.mark.parametrize("arrival", ["same", "other"])
def test_a_latent_that_arrives_for_a_later_rollout_is_checked_before_it_is_skipped(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, arrival: str
) -> None:
    """Round 5 (Codex pass 4, finding 1): the latents of r00001 and r00002 are missing, and a latent of r00002
    arrives while r00001 is encoded, after the check of the folder. It is not skipped unread: one made from the
    same rollout and settings is kept and counted (``same``); one from elsewhere (``other``: no record) stops the
    run before ``norm.json`` is written over it. It is never deleted or overwritten."""
    from world2.jepa import features

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=3)
    _features(a)
    latents = _latents(a)
    later = latents / "r00002.npz"
    made = load_npz(later)
    arrived = {**made, "z": made["z"] + np.float16(1)} if arrival == "same" else {"z": made["z"] + np.float16(1)}
    (latents / "r00001.npz").unlink()
    later.unlink()
    norm_before = sha256_file(latents / "norm.json")
    real_encode = features.encode_rollout

    def arrive(encoder: Any, rollout_dir: Any, *args: Any, **kw: Any) -> Any:  # only r00001 is encoded
        d = real_encode(encoder, rollout_dir, *args, **kw)
        if not later.exists():
            np.savez_compressed(later, **arrived)
        return d

    with monkeypatch.context() as m:
        m.setattr(features, "encode_rollout", arrive)
        if arrival == "same":
            out = _features(a)
            assert out["complete"] and out["n_rollouts"] == 3 and out["encoded"] == 1
        else:
            with pytest.raises(RuntimeError, match=r"no source record inside them.*r00002.*No latent was deleted"):
                _features(a)
            assert sha256_file(latents / "norm.json") == norm_before
    got = load_npz(later)
    assert set(got) == set(arrived)
    for k, v in arrived.items():
        np.testing.assert_array_equal(got[k], v)


@pytest.mark.slow
def test_an_overwrite_that_fails_keeps_the_old_latent_whole(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4 (finding 9), in place of round 3's ``test_an_overwrite_cut_off_leaves_no_old_latent_under_a_new_
    record``: ``encode_rollouts(skip_existing=False)`` replaces a latent with one atomic save after the encode. An
    encode that fails and a save that fails both leave the old latent as it was, readable and verified against
    its own record; a reuse run then encodes nothing."""
    from world2.jepa import features
    from world2.jepa.encoder import get_encoder

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _features(a)
    ro, latents = _ro_dir(a), _latents(a)
    before = _hashes(latents)

    def overwrite() -> None:  # clip_len 2: a record that differs from the stored one
        features.encode_rollouts(
            get_encoder("tiny"),
            [ro / "r00000"],
            latents,
            clip_len=2,
            skip_existing=False,
            write_norm_json=False,
            encoding={"kind": "tiny", "kwargs": {}},
            listing=gen.listed_rollouts(ro),
        )

    def failed(*args: Any, **kw: Any) -> Any:
        raise RuntimeError("the encode failed")

    def killed(*args: Any, **kw: Any) -> None:
        raise OSError("killed during the save")

    with monkeypatch.context() as m:
        m.setattr(features, "encode_rollout", failed)
        with pytest.raises(RuntimeError, match="the encode failed"):
            overwrite()
    assert _hashes(latents) == before
    with monkeypatch.context() as m:
        m.setattr(np, "savez_compressed", killed)
        with pytest.raises(OSError, match="killed during the save"):
            overwrite()
    assert _hashes(latents) == before
    assert features.verify_latents(latents, gen.listed_rollouts(ro), "jepa_train") == (True, features.VERIFIED)
    out = _features(a)
    assert out["complete"] and out["encoded"] == 0


def test_every_latent_reader_reads_a_recorded_latent_as_a_legacy_one(tmp_path: Path) -> None:
    """Round 4 (finding 1): the record is one more array of the latent file. Every reader of latents reads the
    same numbers from a latent with it and from the same latent without it: the training windows
    (``LatentWindowDataset``), the normaliser (``write_norm``) and the cached blocked-motion calibration."""
    from world2.eval import blocked_motion as bm
    from world2.jepa.data import LatentWindowDataset
    from world2.jepa.features import RECORD, write_norm
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig

    g = torch.Generator().manual_seed(5)
    arrays = {
        "z": torch.randn(8, 16, 64, generator=g).numpy().astype(np.float16),
        "action": np.linspace(-1, 1, 16, dtype=np.float32).reshape(8, 2),
        "pose": np.linspace(0, 1, 24, dtype=np.float32).reshape(8, 3),
        "blocked": np.array([0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 0.0, 1.0], np.float32),
    }
    record = np.array(json.dumps({"schema": "world2.latent-source/2", "clip_len": 4}, sort_keys=True))
    recorded, legacy = tmp_path / "recorded", tmp_path / "legacy"
    for d, extra in ((recorded, {RECORD: record}), (legacy, {})):
        for name in ("r00000", "r00001"):
            save_npz(d / f"{name}.npz", **arrays, **extra)
    norms = [write_norm(d, ["r00000", "r00001"]) for d in (recorded, legacy)]
    assert norms[0] == norms[1]
    sets = [LatentWindowDataset(d, context=2, horizon=2) for d in (recorded, legacy)]
    assert (sets[0].names, sets[0].has_pose, sets[0].has_blocked) == (sets[1].names, True, True)
    assert (sets[0].n_tokens, sets[0].latent_dim, sets[0].action_dim, len(sets[0])) == (
        sets[1].n_tokens,
        sets[1].latent_dim,
        sets[1].action_dim,
        len(sets[1]),
    )
    for i in range(len(sets[0])):
        for x, y in zip(sets[0][i], sets[1][i], strict=True):
            assert torch.equal(x, y)
    torch.manual_seed(0)
    model = ActionConditionedPredictor(PredictorConfig(d_model=32, n_layers=1, n_heads=4)).eval()
    runs = [
        bm.calibrate_posterior_cached(model, d, ["r00000", "r00001"], norms[0], 2, None, 0) for d in (recorded, legacy)
    ]
    for out in runs:
        out.pop("seconds", None)
    assert runs[0] == runs[1] and runs[0]["n_steps"] > 0


# ---- round 4 Unit A (2026-12-14): a rollout is built in a private folder and installed by one rename -----------


def _visible(files: dict[str, Any]) -> dict[str, Any]:
    """``files`` without what lies in a private build folder (``.rNNNNN.<hex>.tmp``)."""
    return {k: v for k, v in files.items() if not k.startswith(".")}


def _builds(ro: Path) -> list[Path]:
    return sorted(p for p in ro.iterdir() if p.name.startswith("."))


@pytest.mark.slow
def test_a_folder_under_a_rollouts_name_is_never_cleared(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Round 4, finding 2: a folder under a rollout's name that is not a finished rollout of this generation
    stops the run with nothing changed, whatever its state file says. The earlier writer took an unfinished
    state as leave to remove the recorder's names under it, the owner's files in ``rgb/`` and ``proxy/``
    included."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=1)
    ro = _ro_dir(a)
    cut = ro / "r00001"
    (cut / "rgb").mkdir(parents=True)
    (cut / "proxy").mkdir()
    (cut / "rgb" / "review.txt").write_text("the owner's review notes")
    (cut / "proxy" / ".DS_Store").write_bytes(b"\0")
    shutil.copy(ro / "r00000" / "rollout.npz", cut / "rollout.npz")
    writes = ["cameras.json", "depth.npz", "meta.json", "proxy", "proxy.mp4", "render_meta.json", "rgb", "rgb.mp4"]
    state = {
        "schema": "world2.rollout-state/2",
        "generation_sha256": _state(ro / "r00000")["generation_sha256"],
        "name": "r00001",
        "complete": False,
        "writes": [*writes, "rollout.npz", "seg.npz"],
    }
    (cut / "rollout_state.json").write_text(json.dumps(state))
    before = _hashes(ro)
    with pytest.raises(RuntimeError, match=r"r00001 \(rollout_state\.json is not a finished .*No rollout was deleted"):
        _rollouts(a, 0.1, n_rollouts=2)
    assert _hashes(ro) == before
    assert _status(a) == "failed"


@pytest.mark.slow
def test_a_writer_installs_nothing_under_another_generations_record(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 3: with no lock, a 0.1 run stopped before its first rollout is in place and a 0.005 run
    claims the folder, still empty of rollouts, and finishes. The 0.1 run then installs nothing: the folder's
    record is no longer its own. The earlier writer wrote its files in place, over the other run's rollout."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _no_locks(monkeypatch)
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(gen, "mark", _second_writer(a, 0.005, 2, gen.mark, seen))
    with pytest.raises(RuntimeError, match="record changed"):
        _rollouts(a, 0.1)
    ro = _ro_dir(a)
    assert seen and _visible(seen[0])
    assert _hashes(ro) == _visible(seen[0])  # the other run's rollouts, whole, and no build left behind
    assert not _builds(ro)


@pytest.mark.slow
def test_two_writers_of_one_generation_keep_each_others_rollouts(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 3, the legitimate case: a second run of the same inputs finishes rollouts while the
    first is still building its own. The first keeps them as they are (the same files, not rewritten), drops
    its build and makes the rest; the folder equals a clean run's."""
    a, clean = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "clean", thin_room, proxy_artifact)
    _no_locks(monkeypatch)
    real, other = gen.mark, {}

    def mark(*args: Any, **kw: Any) -> Any:
        if not other:
            other["running"] = True
            _rollouts(a, 0.1, n_rollouts=2)
            ro = _ro_dir(a)
            other["inodes"] = {k: (ro / k).stat().st_ino for k in _visible(_hashes(ro))}
        return real(*args, **kw)

    monkeypatch.setattr(gen, "mark", mark)
    out = _rollouts(a, 0.1)
    ro = _ro_dir(a)
    assert out["complete"] and out["n_rollouts"] == 3
    assert {"r00000/rollout.npz", "r00001/rollout_state.json"} <= set(other["inodes"])
    assert {k: (ro / k).stat().st_ino for k in other["inodes"]} == other["inodes"]
    assert not _builds(ro)
    monkeypatch.setattr(gen, "mark", real)
    _rollouts(clean, 0.1)
    assert _content(ro) == _content(_ro_dir(clean))


def test_a_failed_video_leaves_no_partial_file_beside_its_png_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 7: an encoder that dies after it began the file left a cut ``rgb.mp4`` beside the PNG
    folder, and a reader that prefers the video took the cut file."""
    import imageio.v2 as iio

    from world2.common.io import write_mp4

    class Cut:
        def __init__(self, path: str) -> None:
            Path(path).write_bytes(b"a cut video")

        def append_data(self, frame: Any) -> None:
            raise OSError("the encoder died")

        def close(self) -> None:
            pass

    monkeypatch.setattr(iio, "get_writer", lambda path, **kw: Cut(path))
    out = write_mp4(tmp_path / "rgb.mp4", [np.zeros((4, 4, 3), np.uint8)] * 2, fps=4)
    assert out == tmp_path / "rgb" and sorted(p.name for p in out.iterdir()) == ["00000.png", "00001.png"]
    assert not (tmp_path / "rgb.mp4").exists()


@pytest.mark.parametrize("outcome", ["video", "frames", "failed", "failed_without_frames"])
def test_video_writer_preserves_unrelated_staging_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """A pre-existing file or backup beside the output belongs to the caller, even on a failed fallback."""
    import imageio.v2 as iio

    from world2.common import io

    video = tmp_path / "rgb.mp4"
    video.write_bytes(b"earlier video")
    (tmp_path / ".rgb.part.mp4").write_bytes(b"another video")
    for name in (".rgb.part", ".rgb.old"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "keep.txt").write_text(name)
    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    if outcome != "failed_without_frames":
        io.write_image(tmp_path / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    before = _hashes(tmp_path)

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    def no_image(path: Any, img: Any) -> None:
        raise OSError("the disk is full")

    if outcome != "video":
        monkeypatch.setattr(iio, "get_writer", no_writer)
    if outcome.startswith("failed"):
        monkeypatch.setattr(io, "write_image", no_image)
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(video, frames)
        assert _hashes(tmp_path) == before
    elif outcome == "frames":
        assert io.write_mp4(video, frames) == tmp_path / "rgb"
        assert not video.exists() and int(io.read_mp4(tmp_path / "rgb").max()) == 0
    else:
        assert io.write_mp4(video, frames) == video and len(io.read_mp4(video)) == 2
    assert {k: v for k, v in _hashes(tmp_path).items() if k.startswith(".")} == {
        k: v for k, v in before.items() if k.startswith(".")
    }


def test_a_video_that_cannot_be_written_at_all_keeps_the_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole-branch review, finding 7: with no encoder and no PNG fallback either, nothing new exists, so the
    earlier video at the path stays as it was (a caller that writes to its final path, the refiner's evaluation,
    loses nothing), and no temporary file or folder is left."""
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    def no_image(path: Any, img: Any) -> None:
        raise OSError("the disk is full")

    video = tmp_path / "rgb.mp4"
    video.write_bytes(b"an earlier video")
    monkeypatch.setattr(iio, "get_writer", no_writer)
    monkeypatch.setattr(io, "write_image", no_image)
    with pytest.raises(OSError, match="the disk is full"):
        io.write_mp4(video, [np.zeros((4, 4, 3), np.uint8)] * 2, fps=4)
    assert video.read_bytes() == b"an earlier video"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["rgb.mp4"]


def test_a_png_fallback_replaces_an_earlier_frames_folder_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole-branch review, finding 7: a fallback into a folder that already holds frames left the earlier
    frames past the new count in place, and a reader took old and new as one clip. The folder holds this call's
    frames only, the earlier video is gone once they are in place, and an encoder that only begins its file never
    touches the earlier video before that."""
    import imageio.v2 as iio

    from world2.common import io

    seen: list[bytes] = []

    class Cut:
        def __init__(self, path: str) -> None:
            Path(path).write_bytes(b"a cut video")

        def append_data(self, frame: Any) -> None:
            seen.append((tmp_path / "rgb.mp4").read_bytes())
            raise OSError("the encoder died")

        def close(self) -> None:
            pass

    video, folder = tmp_path / "rgb.mp4", tmp_path / "rgb"
    video.write_bytes(b"an earlier video")
    folder.mkdir()
    for i in range(3):
        io.write_image(folder / f"{i:05d}.png", np.full((4, 4, 3), 255, np.uint8))
    monkeypatch.setattr(iio, "get_writer", lambda path, **kw: Cut(path))
    out = io.write_mp4(video, [np.zeros((4, 4, 3), np.uint8)] * 2, fps=4)
    assert seen == [b"an earlier video"]
    assert out == folder and sorted(p.name for p in tmp_path.iterdir()) == ["rgb"]
    assert sorted(p.name for p in folder.iterdir()) == ["00000.png", "00001.png"]
    assert int(io.read_mp4(folder).max()) == 0


def test_a_video_that_the_encoder_did_not_finish_is_not_put_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-review of the fix wave, P2 #4: a writer whose ``close`` returns is not proof of a video. An encoder
    that writes nothing leaves the staged file of an interrupted earlier call, and one that stops before its
    index leaves a cut file. The frames go to the PNG folder as for any failed video.

    Review of the second wave, P2 3: an index box of size 0 ("to the end of the file") was taken for a finished
    one, and a file with no ``ftyp`` or no ``mdat`` passed. A whole video under an earlier staging name must
    stay untouched and can never supply this call's output.

    Review of the third wave, P2: the walk stopped when fewer than eight bytes were left and never asked whether it
    had reached the end, so a whole video followed by one to seven bytes of a next header passed. ``no_index`` lacks
    the index alone, and a box that overruns the file after the three names is refused as one before them is."""
    import imageio.v2 as iio

    from world2.common import io

    class Silent:
        def __init__(self, path: str, body: bytes | None) -> None:
            if body is not None:
                Path(path).write_bytes(body)

        def append_data(self, frame: Any) -> None:
            pass

        def close(self) -> None:
            pass

    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    ftyp = (16).to_bytes(4, "big") + b"ftypisom" + bytes(4)
    cut = ftyp + (1 << 20).to_bytes(4, "big") + b"mdat" + bytes(32)  # the data box runs past the end, no index
    mdat, moov = (8).to_bytes(4, "big") + b"mdat", (8).to_bytes(4, "big") + b"moov"
    whole = ftyp + mdat + moov
    open_data = ftyp + bytes(4) + b"mdat" + bytes(32)  # what ffmpeg leaves when it stops: the data box never sized
    open_index = ftyp + mdat + bytes(4) + b"moov" + bytes(16)
    more = (1 << 20).to_bytes(4, "big") + b"free" + bytes(8)  # a further box that says more than the file holds
    bodies = {"stale": None, "empty": b"", "cut": cut, "bare": ftyp, "no_index": ftyp + mdat,
              "open_data": open_data, "open_index": open_index, "no_ftyp": mdat + moov, "no_data": ftyp + moov,
              "overrun_after": whole + more}  # fmt: skip
    bodies |= {f"tail_{n}": whole + ((16).to_bytes(4, "big") + b"fre")[:n] for n in range(1, 8)}
    for name, body in bodies.items():
        d = tmp_path / name
        d.mkdir()
        video = d / "rgb.mp4"
        video.write_bytes(b"an earlier video")
        (d / ".rgb.part.mp4").write_bytes(whole)  # left by an interrupted call, and a whole video by its boxes
        monkeypatch.setattr(iio, "get_writer", lambda path, body=body, **kw: Silent(path, body))
        out = io.write_mp4(video, frames, fps=4)
        assert out == d / "rgb", name
        assert sorted(q.name for q in d.iterdir()) == [".rgb.part.mp4", "rgb"], name
        assert (d / ".rgb.part.mp4").read_bytes() == whole, name
        assert sorted(q.name for q in out.iterdir()) == ["00000.png", "00001.png"], name

    wide = (1).to_bytes(4, "big") + b"mdat" + (24).to_bytes(8, "big") + bytes(8)
    long = ftyp + wide + moov
    for name, body in (("whole", whole), ("long_box", long)):
        video = tmp_path / name / "rgb.mp4"
        monkeypatch.setattr(iio, "get_writer", lambda path, body=body, **kw: Silent(path, body))
        assert io.write_mp4(video, frames, fps=4) == video and video.read_bytes() == body, name
        assert sorted(q.name for q in video.parent.iterdir()) == ["rgb.mp4"], name


def test_a_png_fallback_that_fails_keeps_the_earlier_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-review of the fix wave, P2 #3: the fallback moves the earlier folder aside before it puts the new one
    in place. A call that stopped between the two left the earlier frames only under the aside name, and the next
    call deleted them before it had frames of its own. The earlier folder is put back first, and a failed second
    move puts it back too."""
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    def no_image(path: Any, img: Any) -> None:
        raise OSError("the disk is full")

    def names(d: Path) -> list[str]:
        return sorted(q.name for q in d.iterdir())

    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    monkeypatch.setattr(iio, "get_writer", no_writer)

    # 1. Interrupt both publication and rollback. The only copy now belongs to the interrupted write.
    a = tmp_path / "a"
    for i in range(3):
        io.write_image(a / "rgb" / f"{i:05d}.png", np.full((4, 4, 3), 255, np.uint8))
    real = os.replace
    backups: list[Path] = []

    def interrupt(src: Any, dst: Any) -> None:
        if Path(dst) == a / "rgb":
            raise OSError("interrupted")
        if Path(src) == a / "rgb":
            backups.append(Path(dst))
        real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(io.os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            io.write_mp4(a / "rgb.mp4", frames, fps=4)
    assert not (a / "rgb").exists()
    with monkeypatch.context() as m:
        m.setattr(io, "write_image", no_image)
        # A different directory at the backup path must stay there, even when the marker survived.
        backup = backups[0]
        backup.rename(tmp_path / "saved")
        backup.mkdir()
        (backup / "keep").write_text("unrelated")
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(a / "rgb.mp4", frames, fps=4)
        assert not (a / "rgb").exists() and (backup / "keep").read_text() == "unrelated"
        backup.rename(tmp_path / "other")
        (tmp_path / "saved").rename(backup)
        # A write for a different target must also leave the backup alone.
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(a / "proxy.mp4", frames, fps=4)
        assert not (a / "proxy").exists() and backup.is_dir()
        with pytest.raises(OSError, match="the disk is full"):
            io.write_mp4(a / "rgb.mp4", frames, fps=4)
    assert names(a) == ["rgb"] and names(a / "rgb") == ["00000.png", "00001.png", "00002.png"]
    assert int(io.read_mp4(a / "rgb").min()) == 255
    assert io.write_mp4(a / "rgb.mp4", frames, fps=4) == a / "rgb"  # and a call that works replaces them whole
    assert names(a) == ["rgb"] and names(a / "rgb") == ["00000.png", "00001.png"]

    # 2. the second move fails: the earlier folder is back, and nothing of this call is left
    b = tmp_path / "b"
    (b / "rgb").mkdir(parents=True)
    io.write_image(b / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    failed = False

    def replace(src: Any, dst: Any) -> None:
        nonlocal failed
        if Path(dst) == b / "rgb" and not failed:
            failed = True
            raise OSError("the move failed")
        real(src, dst)

    with monkeypatch.context() as m:
        m.setattr(io.os, "replace", replace)
        with pytest.raises(OSError, match="the move failed"):
            io.write_mp4(b / "rgb.mp4", frames, fps=4)
    assert names(b) == ["rgb"] and names(b / "rgb") == ["00000.png"]
    assert int(io.read_mp4(b / "rgb").min()) == 255

    # 3. A folder with an old staging name, even one containing frames, has no proof of ownership.
    c = tmp_path / "c"
    (c / "rgb").mkdir(parents=True)
    (c / ".rgb.old").mkdir()
    io.write_image(c / ".rgb.old" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    assert io.write_mp4(c / "rgb.mp4", frames, fps=4) == c / "rgb"
    assert names(c) == [".rgb.old", "rgb"] and names(c / "rgb") == ["00000.png", "00001.png"]
    assert int(io.read_mp4(c / ".rgb.old").min()) == 255
    assert int(io.read_mp4(c / "rgb").max()) == 0


def test_video_stages_beside_the_actual_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Staging and readback must traverse the same parent when the path has a link followed by '..'."""
    import imageio.v2 as iio

    from world2.common import io

    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real / "nested", target_is_directory=True)
    dst = alias / ".." / "out" / "rgb.mp4"
    io.write_image(real / "out" / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    frames = [np.zeros((4, 4, 3), np.uint8)] * 2
    video = io.write_mp4(dst, frames)
    assert video == dst and len(io.read_mp4(video)) == 2

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    monkeypatch.setattr(iio, "get_writer", no_writer)
    folder = io.write_mp4(dst, frames)
    assert folder == dst.with_suffix("") and int(io.read_mp4(folder).max()) == 0
    assert [p.name for p in (real / "out").iterdir()] == ["rgb"] and not (tmp_path / "out").exists()


def test_png_fallback_does_not_discard_files_in_an_unrelated_output_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(path: str, **kw: Any) -> Any:
        raise OSError("no ffmpeg")

    monkeypatch.setattr(iio, "get_writer", no_writer)
    (tmp_path / "rgb").mkdir()
    (tmp_path / "rgb" / "notes.txt").write_text("keep")
    video = tmp_path / "rgb.mp4"
    video.write_bytes(b"previous clip")
    before = _hashes(tmp_path)
    with pytest.raises(FileExistsError, match="rgb"):
        io.write_mp4(video, [np.zeros((4, 4, 3), np.uint8)])
    assert _hashes(tmp_path) == before


@pytest.mark.slow
def test_a_rollout_missing_an_output_is_not_installed(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 7: a video writer that returns without having written reads as success to the renderer.
    The build is checked for the outputs of its modes before it gets a state, so nothing appears under the
    rollout's name, and a rerun makes it, equal to a clean run's."""
    from world2.render import compositor

    a, clean = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "clean", thin_room, proxy_artifact)
    with monkeypatch.context() as m:
        m.setattr(compositor, "write_mp4", lambda path, frames, fps=24: Path(path))
        with pytest.raises(RuntimeError, match=r"r00000 .*rgb"):
            _rollouts(a, 0.1, n_rollouts=2)
    assert sorted(p.name for p in _ro_dir(a).iterdir()) == ["generation.json"]
    assert _status(a) == "failed"
    out = _rollouts(a, 0.1, n_rollouts=2)
    assert out["complete"] and out["n_rollouts"] == 2
    _rollouts(clean, 0.1, n_rollouts=2)
    assert _content(_ro_dir(a)) == _content(_ro_dir(clean))


@pytest.mark.slow
def test_a_symlinked_rollout_folder_stops_writers_and_readers(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """Round 4, finding 8: a rollout folder is an ordinary directory. A link under a rollout's name (to a whole
    finished rollout, so its state and inventory agree) stops the rollouts run and the readers; nothing is
    changed on either side of the link."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    ro, away = _ro_dir(a), tmp_path / "away" / "r00001"
    away.parent.mkdir()
    shutil.move(str(ro / "r00001"), away)
    os.symlink(away, ro / "r00001")
    before = _hashes(ro), _hashes(away)
    with pytest.raises(RuntimeError, match="r00001 is a symbolic link"):
        _features(a)  # the folder's manifest still reads done: the reader's own check stops it
    with pytest.raises(RuntimeError, match=r"r00001 is a symbolic link.*No rollout was deleted"):
        _rollouts(a, 0.1, n_rollouts=2)
    with pytest.raises(RuntimeError, match=FAILED_INPUT):
        _features(a)  # round 5: the refused rerun's folder is no input without a word
    with pytest.raises(RuntimeError, match="r00001 is a symbolic link"):
        _features(a, accept_failed_rollouts=True)
    assert (_hashes(ro), _hashes(away)) == before and (ro / "r00001").is_symlink()


@pytest.mark.slow
def test_a_symbolic_link_inside_a_rollout_stops_the_run(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 8: the inventory does not follow a linked folder and reads a linked file as the file, so
    a state cannot vouch for a rollout with links in it. It is refused where it lies and as a seed source."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=1)
    ro = _ro_dir(a)
    r = ro / "r00000"
    (tmp_path / "extra").mkdir()
    (tmp_path / "extra" / "frame.png").write_bytes(b"not a frame of this rollout")
    os.symlink(tmp_path / "extra", r / "extra")
    with pytest.raises(RuntimeError, match=r"r00000 \(symbolic links: extra\).*No rollout was deleted"):
        _rollouts(a, 0.1, n_rollouts=2)
    (r / "extra").unlink()
    shutil.move(str(r / "meta.json"), tmp_path / "meta.json")
    os.symlink(tmp_path / "meta.json", r / "meta.json")
    before = _hashes(ro)
    with pytest.raises(RuntimeError, match=r"r00000 \(symbolic links: meta\.json\).*No rollout was deleted"):
        _rollouts(a, 0.1, n_rollouts=2)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    with pytest.raises(RuntimeError, match=r"r00000 \(symbolic links: meta\.json\).*Nothing was copied"):
        _rollouts(b, 0.1, n_rollouts=1)
    assert not any(d.is_dir() for d in _ro_dir(b).iterdir())
    assert _hashes(ro) == before and (r / "meta.json").is_symlink()


@pytest.mark.slow
def test_a_killed_build_is_never_read_and_never_deleted(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, findings 2 and 3: a run killed while it builds a rollout leaves its private build folder and
    nothing under the rollout's name. No reader lists the build, no later run deletes it (the stage counts it
    as ``leftover_builds``), and the rerun makes the rollout, equal to a clean run's."""
    from world2.render import compositor

    a, clean = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "clean", thin_room, proxy_artifact)
    with monkeypatch.context() as m:
        m.setattr(compositor, "render_rollout", _killed_render("r00001"))
        m.setattr(gen, "drop", lambda build: None)  # the process died: it removes nothing
        with pytest.raises(RuntimeError, match="killed while r00001 renders"):
            _rollouts(a, 0.1, n_rollouts=2)
    ro = _ro_dir(a)
    (left,) = _builds(ro)
    assert left.name.startswith(".r00001.") and (left / "rollout.npz").is_file()
    assert not (ro / "r00001").exists()
    assert [d.name for d in gen.finished_rollouts(ro)] == ["r00000"]
    kept = _hashes(left)
    out = _rollouts(a, 0.1, n_rollouts=2)
    assert out["complete"] and out["n_rollouts"] == 2 and out["leftover_builds"] == 1
    assert _builds(ro) == [left] and _hashes(left) == kept
    _features(a)
    assert sorted(p.name for p in _latents(a).glob("*.npz")) == ["r00000.npz", "r00001.npz"]
    _rollouts(clean, 0.1, n_rollouts=2)
    assert _visible(_content(ro)) == _content(_ro_dir(clean))


# ---- round 4, Unit C (2026-12-14): a snapshot is held to what the run listed; labels only from finished rollouts ----


def _legacy(ro: Path, away: Path) -> None:
    """Simulate a run made before generation records, including its unbound manifest and metrics."""
    from world2.common.io import save_json

    manifest, metrics = ro.parent / "manifest.json", ro.parent / "metrics.json"
    record, values = load_json(manifest), load_json(metrics)
    del record["metrics"]["generation_sha256"], record["metrics_sha256"], values["generation_sha256"]
    save_json(manifest, record)
    save_json(metrics, values)
    away.mkdir()
    shutil.move(str(ro / "generation.json"), away / "generation.json")
    for p in sorted(ro.glob("r*/rollout_state.json")):
        shutil.move(str(p), away / f"{p.parent.name}.json")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("legacy", "change", "problem"),
    [
        (False, "state", r"r00001 \(no finished world2\.rollout-state/2 state of its own\)"),
        (False, "record", r"r00001 \(the folder's generation\.json is gone or cannot be read\)"),
        (False, "folder", r"r00001 \(no longer an ordinary folder\)"),
        (False, "link", r"r00001 \(symbolic links: extra\.bin\)"),
        (True, "state", r"r00001 \(it gained a rollout_state\.json\)"),
        (True, "record", r"r00001 \(the folder gained a generation\.json\)"),
    ],
    ids=["state-gone", "record-gone", "folder-linked", "link-inside", "legacy-gains-state", "legacy-gains-record"],
)
def test_a_rollout_that_changes_class_after_listing_is_not_encoded(
    tmp_path: Path,
    thin_room: Any,
    proxy_artifact: Any,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
    change: str,
    problem: str,
) -> None:
    """Round 4, finding 4: the features stage lists its rollouts once, and the private copy a latent is made from
    is held to that listing: the folder's class (recorded or from before records), its generation and the
    rollout's file list. A recorded rollout that loses its state or its folder's record after the listing, one
    replaced by a link or given a link, and a rollout of a legacy folder that gains a state or a record are
    refused when their copy is taken; no latent of them is written and nothing is deleted."""
    from world2.jepa import features

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    ro, away = _ro_dir(a), tmp_path / "away"
    if legacy:
        _legacy(ro, away)
    else:
        away.mkdir()

    def alter() -> None:
        r = ro / "r00001"
        if change == "state" and legacy:
            shutil.copy2(away / "r00001.json", r / "rollout_state.json")
        elif change == "record" and legacy:
            shutil.copy2(away / "generation.json", ro / "generation.json")
        elif change == "state":
            shutil.move(str(r / "rollout_state.json"), away / "r00001.json")
        elif change == "record":
            shutil.move(str(ro / "generation.json"), away / "generation.json")
        elif change == "folder":
            shutil.move(str(r), away / "r00001")
            os.symlink(away / "r00001", r)
        else:
            (away / "extra.bin").write_bytes(b"not a file of this rollout")
            os.symlink(away / "extra.bin", r / "extra.bin")

    real, seen = features.snapshot, []

    def snapshot_after_the_change(rdir: Any, *args: Any, **kw: Any) -> Any:
        if Path(rdir).name == "r00001" and not seen:
            seen.append(Path(rdir).name)
            alter()
            seen.append(_hashes(ro))
        return real(rdir, *args, **kw)

    monkeypatch.setattr(features, "snapshot", snapshot_after_the_change)
    with pytest.raises(RuntimeError, match=problem + r".*changed after this run listed it.*Nothing was deleted"):
        _features(a)
    assert sorted(p.name for p in _latents(a).glob("*.npz")) == ["r00000.npz"]
    assert _hashes(ro) == seen[1] and _status(a, "jepa_features") == "failed"


@pytest.mark.slow
def test_legacy_latents_take_no_labels_from_an_unfinished_rollout(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any
) -> None:
    """Round 4, finding 6: latents with no source record are read with a warning, and their readers take labels
    and trajectories from the rollouts input by name. Beside a recorded rollouts input every latent must be of a
    finished rollout of that input: a latent of a rollout that is there but not finished (or not there) stops
    training, plan evaluation and blocked motion before a latent is read; nothing is changed. With every rollout
    finished the same latents are read, unverified, as before."""
    from world2.jepa import features

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    latents, ro = _latents(a), _ro_dir(a)
    for p in latents.glob("*.npz"):
        _set_record(p, None)
    out = _train(a)
    assert out["latents_verified"] is False and out["complete"]
    plan = stages.load_stage_config("jepa_plan_eval", "simroom", ["n_goals=2", "max_steps=6", "image=[64,48]"])
    refusal = r"the latents in .* are not all of finished rollouts of the rollouts input \(r00002\).*Nothing was"
    for unfinished in (True, False):
        if unfinished:  # there, with its files, and no finished state
            shutil.move(str(ro / "r00002" / "rollout_state.json"), tmp_path / "state.json")
        else:  # not there at all
            shutil.move(str(tmp_path / "state.json"), ro / "r00002" / "rollout_state.json")
            shutil.move(str(ro / "r00002"), tmp_path / "r00002")
        before = _hashes(latents), _hashes(ro)
        with pytest.raises(RuntimeError, match=r"jepa_train: " + refusal):
            _train(a)
        with pytest.raises(RuntimeError, match=r"jepa_plan_eval: " + refusal):
            stages.run("jepa_plan_eval", "simroom", plan, a, TimeBudget.unlimited())
        with pytest.raises(RuntimeError, match=r"blocked_motion: " + refusal):
            features.verify_latents(latents, gen.listed_rollouts(ro), "blocked_motion")
        assert (_hashes(latents), _hashes(ro)) == before
    shutil.move(str(tmp_path / "r00002"), ro / "r00002")
    verified, reason = features.verify_latents(latents, gen.listed_rollouts(ro), "jepa_train")
    assert verified is False and "no source record" in reason


def test_simroom_trajectory_tripwire(tmp_path: Path, simroom: Any, proxy_artifact: Any) -> None:
    """F13: the generation record names the generator by ``GENERATION_SCHEMA`` (world2.sim.generation), not by
    its code. A change to the simulator, the timeline sampler, the policies or the robot that moves these
    trajectories must bump that schema in the same commit, so rollouts made before it are not reused as this
    generation's; then record the new values here. Values recorded 2026-12-14 on macOS (arm64)."""
    from world2.sim.generation import GENERATION_SCHEMA

    ws = Workspace(tmp_path / "w")
    proxy_artifact(ws.root, simroom.program, simroom.gaussians)
    cfg = {**CFG, "n_rollouts": 2, "fps": 2, "duration_s": 4.0}
    stages.run("rollouts", "simroom", cfg, ws, TimeBudget.unlimited())
    objects = [
        [-1.8, 1.4, 0.25],
        [1.9, 1.9, 0.375],
        [1.9, 1, 0.4499867],
        [2.5, -1.9, 0.89999998],
        [0, -0.40000001, 0.22499999],
        [-1.9, -1.8, 0.40000001],
        [0.89999998, -1.9, 0.19998668],
        [-0.5, 1.5, 0.19998668],
    ]
    expected = {
        "r00000": {
            "pose": [
                [1.05, -0.25, 0.12836695, -0.99172676],
                [1.05, -0.25, 0.29909819, 0.95422232],
                [1.1875792, -0.34564453, 0.29909819, 0.95422232],
                [1.3251584, -0.4412891, 0.29909819, 0.95422232],
                [1.3251584, -0.4412891, 0.53513676, 0.84476542],
                [1.2024925, -0.18171276, 0.53513676, 0.84476542],
                [1.0798266, 0.077863567, 0.53513676, 0.84476542],
                [0.95716077, 0.33743989, 0.53513676, 0.84476542],
            ],
            "action": [
                [0, -0.96104348],
                [-0.41889665, 0],
                [-0.41889665, 0],
                [0, -0.57982713],
                [0.71775162, 0],
                [0.71775162, 0],
                [0.71775162, 0],
                [0.74843359, 0],
            ],
            "objects": objects,
        },
        "r00001": {
            "pose": [
                [1.45, 0.34999999, 0.4375667, -0.89918596],
                [1.45, 0.34999999, 0.4375667, -0.89918596],
                [1.45, 0.34999999, 0.7041896, -0.71001202],
                [1.45, 0.34999999, 0.49014273, -0.87164217],
                [1.45, 0.34999999, 0.24083488, -0.97056609],
                [1.2652479, 0.25229591, 0.24083488, -0.97056609],
                [1.080496, 0.1545918, 0.24083488, -0.97056609],
                [1.080496, 0.1545918, 0.13208026, 0.99123901],
            ],
            "action": [
                [0, 0],
                [0, 0.72975624],
                [0, -0.59783906],
                [0, -0.59783906],
                [0.52249038, 0],
                [0.52249038, 0],
                [0, -0.83487397],
                [0, -0.86600989],
            ],
            "objects": objects,
        },
    }
    for name, want in expected.items():
        r = load_npz(_ro_dir(ws) / name / "rollout.npz")
        got = {"pose": r["robot_base"][:, [0, 1, 3, 6]], "action": r["action"], "objects": r["obj_pose"][-1, :, :3]}
        for k, v in want.items():
            np.testing.assert_allclose(
                got[k],
                np.asarray(v, dtype=np.float64),
                rtol=0,
                atol=1e-6,
                err_msg=f"{name} {k} moved: bump {GENERATION_SCHEMA} (GENERATION_SCHEMA) and record the new values",
            )


@pytest.mark.slow
def test_a_run_given_a_shard_by_hand_claims_its_folder(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Round 4, finding 10 a: ``n_shards`` and ``shard`` given by hand (no launcher, ``shard_child`` unset) is a
    run like any other: it takes the empty folder, makes its share and is recorded. Before, it was read as a
    child and stopped because no parent had written ``generation.json``. A launcher's child on a folder no parent
    claimed is still refused and writes nothing."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    cfg = {**CFG, "coverage_min_frac": 0.1, "n_shards": 2, "shard": 0}
    out = stages.run("rollouts", "simroom", cfg, a, TimeBudget.unlimited())
    assert (out["n_rollouts"], out["requested"], out["complete"], out["leftover_builds"]) == (2, 3, True, 0)
    assert (_ro_dir(a) / "generation.json").exists()
    assert sorted(d.name for d in _ro_dir(a).iterdir() if d.is_dir()) == ["r00000", "r00002"]
    assert _status(a) == "done"
    rest = stages.run("rollouts", "simroom", {**cfg, "shard": 1}, a, TimeBudget.unlimited())
    assert rest["n_rollouts"] == 1 and rest["complete"]
    whole = _rollouts(a, 0.1)
    assert whole["n_rollouts"] == 3 and whole["complete"]
    with pytest.raises(RuntimeError, match=r"no generation record"):
        stages.run("rollouts", "simroom", {**cfg, stages.SHARD_CHILD: True}, b, TimeBudget.unlimited())
    assert not any(_ro_dir(b).iterdir())


@pytest.mark.slow
def test_a_run_that_lacks_nothing_consults_no_seed_source(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 10 b: a workspace that holds every rollout it asks for needs no seed, so a mounted root
    of another generation does not stop it; nothing is copied and nothing changes. A run that still lacks a
    rollout reads the same root and is refused, as before."""
    a, b = _ws(tmp_path, "a", thin_room, proxy_artifact), _ws(tmp_path, "b", thin_room, proxy_artifact)
    _rollouts(a, 0.1)
    _rollouts(b, 0.005)
    before = _hashes(_ro_dir(a))
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(b.artifacts))
    out = _rollouts(a, 0.1)
    assert out["complete"] and out["n_rollouts"] == 3 and out["n_seeded"] == 0
    assert _hashes(_ro_dir(a)) == before
    with pytest.raises(RuntimeError, match="coverage_min_frac"):
        _rollouts(a, 0.1, n_rollouts=4)
    assert _hashes(_ro_dir(a)) == before


@pytest.mark.slow
def test_a_parent_that_recovers_every_latent_keeps_its_metrics(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 4, finding 13: every shard dies before it writes a latent and the parent encodes them all. Its
    metrics keep ``latent_dim`` and ``finite``; before, both were dropped because "what is missing" was read
    before the recovery."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    monkeypatch.setattr(stages, "_launch_shards", lambda ctx, n_gpus: [1] * n_gpus)
    out = _features(a, n_gpus=2)
    assert out["complete"] and out["n_rollouts"] == 2
    z = load_npz(_latents(a) / "r00000.npz")["z"]
    assert out["latent_dim"] == z.shape[-1] and out["finite"] is True
    assert load_json(_latents(a) / "norm.json")["latent_dim"] == z.shape[-1]


@pytest.mark.slow
@pytest.mark.parametrize("n_gpus", [1, 2])
def test_features_stop_on_an_empty_rollouts_input_on_one_device_and_on_two(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, n_gpus: int
) -> None:
    """Round 4 (review note): the stop on a rollouts input with no finished rollout comes before any child is
    launched, on one device and on two."""
    from world2.render import compositor

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    with monkeypatch.context() as m:
        m.setattr(compositor, "render_rollout", _killed_render("r00000"))
        with pytest.raises(RuntimeError, match="killed while r00000 renders"):
            _rollouts(a, 0.1, n_rollouts=1)
    launched: list[int] = []
    monkeypatch.setattr(stages, "_launch_shards", lambda ctx, n: launched.append(n) or [0] * n)
    with pytest.raises(RuntimeError, match=FAILED_INPUT):
        _features(a, n_gpus=n_gpus)  # round 5: the killed run's manifest reads failed
    assert not launched and _status(a, "jepa_features") == "failed"
    with pytest.raises(RuntimeError, match=r"no finished rollout"):
        _features(a, n_gpus=n_gpus, accept_failed_rollouts=True)
    assert not launched and _status(a, "jepa_features") == "failed"


def _inline_children(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Shard children run in this process from the launcher's own command line (no stand-in for
    ``_launch_shards``); returns the command lines as they are launched."""
    import subprocess

    from world2.kaggle import stage as entry

    cmds: list[list[str]] = []
    real = subprocess.Popen

    class Inline:
        def __init__(self, cmd: list[str]) -> None:
            self.code = entry.main(cmd[cmd.index("world2.kaggle.stage") + 1 :])

        def wait(self) -> int:
            return self.code

    def popen(cmd: Any, *args: Any, **kw: Any) -> Any:
        if "world2.kaggle.stage" not in cmd:
            return real(cmd, *args, **kw)
        cmds.append(cmd)
        return Inline(cmd)

    monkeypatch.setattr(subprocess, "Popen", popen)
    return cmds


def _spent(kind: str) -> TimeBudget:
    import time

    now = time.time()
    return TimeBudget(0.0) if kind == "past" else TimeBudget(now + 50.0, 600.0, now)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["past", "in_margin"])
@pytest.mark.parametrize("n_gpus", [1, 2])
def test_no_rollout_is_made_after_the_runs_stop_on_one_device_and_on_two(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, kind: str, n_gpus: int
) -> None:
    """Round 5 (Codex pass 4, finding 8): a run whose budget says stop makes no rollout, on one device and on two.
    Before, each child got at least a second and a margin capped against that second, so two children made every
    rollout where one process made none."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    cmds = _inline_children(monkeypatch)
    cfg = {**CFG, "coverage_min_frac": 0.1, "n_rollouts": 2, "n_gpus": n_gpus}
    out = stages.run("rollouts", "simroom", cfg, a, _spent(kind))
    assert out["n_rollouts"] == 0 and not out["complete"] and _status(a) == "partial"
    assert not cmds and not gen.rollout_states(_ro_dir(a), out["generation_sha256"])


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["past", "in_margin"])
@pytest.mark.parametrize("n_gpus", [1, 2])
def test_no_latent_is_made_after_the_runs_stop_on_one_device_and_on_two(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, kind: str, n_gpus: int
) -> None:
    """Round 5 (Codex pass 4, finding 8), the features stage: no latent after the run's stop, on one device and
    on two."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    cmds = _inline_children(monkeypatch)
    out = stages.run("jepa_features", "simroom", {**FEATS, "n_gpus": n_gpus}, a, _spent(kind))
    assert not out["complete"] and _status(a, "jepa_features") == "partial"
    assert not cmds and not list(_latents(a).glob("r*.npz"))


@pytest.mark.slow
def test_a_shard_child_stops_when_its_parent_does(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5 (Codex pass 4, finding 8): a child's whole budget is the time left before its parent's stop, with
    no margin of its own, so the two stop at one instant; with time left, two devices make what one makes."""
    import time

    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    cmds = _inline_children(monkeypatch)
    now = time.time()
    budget = TimeBudget(now + 4000.0, 600.0, now)
    cfg = {**CFG, "coverage_min_frac": 0.1, "n_rollouts": 2, "n_gpus": 2}
    out = stages.run("rollouts", "simroom", cfg, a, budget)
    assert out["n_rollouts"] == 2 and out["complete"] and out["shard_exit_codes"] == [0, 0]
    assert len(cmds) == 2
    for cmd in cmds:
        timeout = float(cmd[cmd.index("--timeout-s") + 1])
        assert cmd[cmd.index("--margin-s") + 1] == "0"
        assert 3000.0 < timeout <= 3400.0  # the parent's stop is 3400 s after its start


@pytest.mark.slow
def test_a_failed_rollouts_run_is_no_input_without_a_word(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Round 5 (Codex pass 4, finding 9): a rollouts run that was refused leaves the folder as it was and a manifest
    that reads ``failed``. The stages that read rollouts stop on that input, where before they went on with the old
    files and reported success with ``latents_verified`` true, as if the refused run had been made. The reader's
    explicit ``accept_failed_rollouts`` reads the finished rollouts the folder holds, and its manifest says what
    it read. Nothing is deleted on either path."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    _train(a)
    with pytest.raises(RuntimeError, match="coverage_min_frac"):
        _rollouts(a, 0.005, **LONG)
    assert _status(a) == "failed"
    rollouts, latents = _hashes(_ro_dir(a)), _hashes(_latents(a))
    with pytest.raises(RuntimeError, match=r"jepa_features.*rollouts.*failed run.*accept_failed_rollouts"):
        _features(a)
    with pytest.raises(RuntimeError, match=r"jepa_train.*rollouts.*failed run.*accept_failed_rollouts"):
        _train(a)
    assert _status(a, "jepa_features") == "failed" and _status(a, "jepa_train") == "failed"
    assert _hashes(_ro_dir(a)) == rollouts and _hashes(_latents(a)) == latents
    out = _features(a, accept_failed_rollouts=True)
    assert out["complete"] and out["n_rollouts"] == 3 and _hashes(_latents(a)) == latents
    manifest = load_json(a.stage_dir("jepa_features", "simroom", create=False) / "manifest.json")
    assert [i["status"] for i in manifest["inputs"] if i["stage"] == "rollouts"] == ["failed"]
    assert manifest["config"]["accept_failed_rollouts"] is True
    # the rollouts stage run again with the folder's own settings finishes, and the folder is an input again
    assert _rollouts(a, 0.1, **LONG)["complete"] and _status(a) == "done"
    assert _features(a)["complete"]


@pytest.mark.slow
def test_planning_reads_a_null_coverage_cut_as_the_default(tmp_path: Path, thin_room: Any, proxy_artifact: Any) -> None:
    """Round 4, finding 11: ``coverage_min_frac: null`` in the planning config is the default cut, as in the
    rollouts stage; before, the stage stopped in ``float(None)``."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    _train(a)
    over = ["n_goals=2", "max_steps=6", "image=[64,48]"]
    plan = stages.load_stage_config("jepa_plan_eval", "simroom", over)
    default = stages.run("jepa_plan_eval", "simroom", {**plan, "coverage_min_frac": 0.1}, a, TimeBudget.unlimited())
    null = stages.run("jepa_plan_eval", "simroom", {**plan, "coverage_min_frac": None}, a, TimeBudget.unlimited())
    assert null["planning"]["n_goals"] == default["planning"]["n_goals"]
    assert null["success_rate"] == default["success_rate"]


@pytest.mark.slow
def test_planning_refuses_rollouts_of_another_proxy(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole-branch review, P2-4: rollouts, features and a checkpoint made from one proxy were read by a plan
    evaluation whose own proxy had the same scene program and other splats; it finished with
    ``latents_verified: true``. The rollouts folder's generation record names the proxy it was made from, so the
    evaluation is held to it before any metric: another proxy stops the stage and changes nothing, the same proxy
    reads ``rollouts_proxy_verified: true``, and a folder with no record (or no rollouts input) reads false with
    the reason. ``blocked_motion`` takes the same check."""
    program, splats = thin_room
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    _train(a)
    plan = stages.load_stage_config("jepa_plan_eval", "simroom", ["n_goals=2", "max_steps=6", "image=[64,48]"])
    same = stages.run("jepa_plan_eval", "simroom", plan, a, TimeBudget.unlimited())
    assert same["rollouts_proxy_verified"] is True and same["rollouts_proxy_reason"] == ""

    moved = splats.subset(torch.arange(len(splats)))
    moved.means = moved.means + 0.01
    moved.meta = dict(splats.meta)
    b = Workspace(tmp_path / "b")
    proxy_artifact(b.root, program, moved)
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(a.artifacts))
    before = _hashes(a.artifacts)
    refusal = r"the rollouts input .* was made from another proxy .*proxy\.splats_content_sha256.*Nothing was changed"
    with pytest.raises(RuntimeError, match=r"jepa_plan_eval: " + refusal):
        stages.run("jepa_plan_eval", "simroom", plan, b, TimeBudget.unlimited())
    assert _status(b, "jepa_plan_eval") == "failed"
    assert _hashes(a.artifacts) == before

    ro = a.stage_dir("rollouts", "simroom", create=False)
    with pytest.raises(RuntimeError, match=r"blocked_motion: " + refusal):
        stages._rollouts_proxy(ro, program, moved, "blocked_motion")
    assert stages._rollouts_proxy(ro, program, splats, "blocked_motion") == (True, "")
    assert stages._rollouts_proxy(None, program, moved, "jepa_plan_eval") == (False, "no rollouts input")
    legacy = tmp_path / "legacy"  # a rollouts artifact from before generation records: nothing names its proxy
    (legacy / "rollouts").mkdir(parents=True)
    verified, reason = stages._rollouts_proxy(legacy, program, moved, "jepa_plan_eval")
    assert verified is False and "no generation record" in reason


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["past", "in_margin"])
@pytest.mark.parametrize("n_gpus", [1, 2])
def test_a_spent_run_does_not_certify_latents_of_another_encoder_class(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, monkeypatch: pytest.MonkeyPatch, kind: str, n_gpus: int
) -> None:
    """Whole-branch review, P2-5: a complete cache recorded under another encoder class (an ``auto`` run that fell
    back to TinyEncoder, then a kernel where V-JEPA 2 loads; simulated by rewriting the records' class), read by a
    run whose budget already says stop. On one device the stage refuses. On two it launched no child, so nobody
    held the class, and it reported the cache complete."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, n_rollouts=2)
    _features(a)
    latents = _latents(a)
    for p in latents.glob("r*.npz"):
        record = _record(p)
        record["encoder"]["class"] = "HfVjepa2Encoder"
        _set_record(p, record)
    before = _hashes(latents)
    cmds = _inline_children(monkeypatch)
    with pytest.raises(RuntimeError, match=r"encoder\.class"):
        stages.run("jepa_features", "simroom", {**FEATS, "n_gpus": n_gpus}, a, _spent(kind))
    assert not cmds and _hashes(latents) == before and _status(a, "jepa_features") == "failed"


@pytest.mark.slow
@pytest.mark.parametrize("word", ["false", "true", 1, "no"])
def test_only_the_boolean_true_reads_a_failed_rollouts_run(
    tmp_path: Path, thin_room: Any, proxy_artifact: Any, word: Any
) -> None:
    """Whole-branch review, P2-3: the word that reads a failed rollouts run was tested for truth, so the string
    ``"false"`` (a quoted override) read it and the manifest recorded a word that says no. Only the boolean
    ``true`` is the word; any other value stops the reader before it lists anything, naming the key."""
    a = _ws(tmp_path, "a", thin_room, proxy_artifact)
    _rollouts(a, 0.1, **LONG)
    _features(a)
    with pytest.raises(RuntimeError, match="coverage_min_frac"):
        _rollouts(a, 0.005, **LONG)
    assert _status(a) == "failed"
    rollouts, latents = _hashes(_ro_dir(a)), _hashes(_latents(a))
    with pytest.raises(ValueError, match=r"accept_failed_rollouts must be true or false"):
        _features(a, accept_failed_rollouts=word)
    assert _status(a, "jepa_features") == "failed"
    assert _hashes(_ro_dir(a)) == rollouts and _hashes(_latents(a)) == latents
    with pytest.raises(RuntimeError, match=FAILED_INPUT):
        _features(a, accept_failed_rollouts=False)


@pytest.mark.parametrize("previous_frames", [False, True])
def test_failed_video_removal_rolls_back_png_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, previous_frames: bool
) -> None:
    """The fallback has not finished until readers can see the new frames in preference to the old video."""
    import imageio.v2 as iio

    from world2.common import io

    dst = tmp_path / "rgb.mp4"
    dst.write_bytes(b"previous video")
    if previous_frames:
        io.write_image(tmp_path / "rgb" / "00000.png", np.full((4, 4, 3), 255, np.uint8))
    before = _hashes(tmp_path)
    unlink = Path.unlink

    def no_writer(*args: Any, **kwargs: Any) -> None:
        raise OSError("no codec")

    def fail_removal(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == dst:
            raise PermissionError("previous video cannot be removed")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(iio, "get_writer", no_writer)
    monkeypatch.setattr(Path, "unlink", fail_removal)
    with pytest.raises(PermissionError, match="previous video"):
        io.write_mp4(dst, [np.zeros((4, 4, 3), np.uint8)])
    assert (tmp_path / "rgb").exists() == previous_frames
    assert _hashes(tmp_path) == before


@pytest.mark.parametrize("marker_target", [None, "rgb", "RGB"])
def test_recovery_cannot_restore_an_obsolete_frame_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker_target: str | None
) -> None:
    """A successful swap can leave its backup behind. A later interrupted swap owns the latest prior frames."""
    import imageio.v2 as iio

    from world2.common import io

    dst, folder = tmp_path / "rgb.mp4", tmp_path / "rgb"
    remove, move, glob = shutil.rmtree, os.replace, Path.glob

    def frames(value: int) -> list[np.ndarray]:
        return [np.full((4, 4, 3), value, np.uint8)]

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OSError("unavailable")

    def leave_backup(path: Any, *args: Any, **kwargs: Any) -> None:
        if not Path(path).name.startswith(".world2-frames-"):
            remove(path, *args, **kwargs)

    def interrupt(src: Any, dest: Any) -> None:
        if Path(dest) == folder:
            raise OSError("interrupted")
        move(src, dest)

    monkeypatch.setattr(iio, "get_writer", unavailable)
    io.write_mp4(dst, frames(1))
    with monkeypatch.context() as m:
        m.setattr(shutil, "rmtree", leave_backup)
        io.write_mp4(dst, frames(2))
    assert int(io.read_mp4(folder).max()) == 2
    old = set(tmp_path.glob(".world2-frames-*"))
    assert old  # the completed swap's backup survived cleanup
    (backup,) = old
    marker = backup / "owner.json"
    if marker_target:
        # A previous process could have stopped after installing the new sequence, before retiring its marker.
        st = (backup / "previous").stat()
        io.save_json(marker, {"target": marker_target, "device": st.st_dev, "inode": st.st_ino})
    else:
        assert not marker.exists()
    same_target = bool(marker_target and (tmp_path / marker_target).is_dir())
    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError):
            io.write_mp4(dst, frames(3))
    assert marker.exists() == bool(marker_target and not same_target)

    def older_first(path: Path, pattern: str, **kwargs: Any) -> Any:
        return iter(sorted(glob(path, pattern, **kwargs), key=lambda p: p not in old))

    with monkeypatch.context() as m:
        m.setattr(Path, "glob", older_first)
        m.setattr(io, "write_image", unavailable)
        with pytest.raises(OSError):
            io.write_mp4(dst, frames(4))
    assert int(io.read_mp4(folder).max()) == 2


@pytest.mark.parametrize("other", ["rgb", "RGB"])
def test_png_recovery_preserves_ambiguous_backups(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: str) -> None:
    """Older writers could leave multiple matching backups with no reliable order."""
    import imageio.v2 as iio

    from world2.common import io

    def no_writer(*args: Any, **kwargs: Any) -> None:
        raise OSError("no codec")

    monkeypatch.setattr(iio, "get_writer", no_writer)
    (tmp_path / "rgb").mkdir()
    same_target = (tmp_path / other).is_dir()
    (tmp_path / "rgb").rmdir()
    for value, target in enumerate(("rgb", other), start=1):
        backup = tmp_path / f".world2-frames-{value}"
        old = backup / "previous"
        io.write_image(old / "00000.png", np.full((4, 4, 3), value, np.uint8))
        st = old.stat()
        io.save_json(backup / "owner.json", {"target": target, "device": st.st_dev, "inode": st.st_ino})
    before = _hashes(tmp_path)
    if not same_target:
        monkeypatch.setattr(io, "write_image", no_writer)
        with pytest.raises(OSError, match="no codec"):
            io.write_mp4(tmp_path / "rgb.mp4", [np.zeros((4, 4, 3), np.uint8)])
        assert int(io.read_mp4(tmp_path / "rgb").max()) == 1
        assert (tmp_path / ".world2-frames-2" / "owner.json").is_file()
        return
    with pytest.raises(FileExistsError, match="multiple"):
        io.write_mp4(tmp_path / "rgb.mp4", [np.zeros((4, 4, 3), np.uint8)])
    assert not (tmp_path / "rgb").exists() and _hashes(tmp_path) == before


def test_png_recovery_accepts_another_spelling_of_the_same_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single interrupted swap should recover even if the retry spells the same path differently."""
    import imageio.v2 as iio

    from world2.common import io

    folder = tmp_path / "rgb"
    alias = tmp_path / "RGB"
    frames = [np.full((4, 4, 3), 123, np.uint8)]
    move = os.replace

    def unavailable(*args: Any, **kwargs: Any) -> None:
        raise OSError("unavailable")

    def interrupt(src: Any, dest: Any) -> None:
        if Path(dest).name.lower() == "rgb" and Path(dest).parent == tmp_path:
            raise OSError("interrupted")
        move(src, dest)

    monkeypatch.setattr(iio, "get_writer", unavailable)
    io.write_mp4(folder.with_suffix(".mp4"), frames)
    if not alias.is_dir():
        pytest.skip("case-sensitive filesystem")
    assert alias.samefile(folder)
    with monkeypatch.context() as m:
        m.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            io.write_mp4(alias.with_suffix(".mp4"), [np.zeros_like(frames[0])])
    assert not folder.exists()
    monkeypatch.setattr(io, "write_image", unavailable)
    with pytest.raises(OSError, match="unavailable"):
        io.write_mp4(folder.with_suffix(".mp4"), [np.zeros_like(frames[0])])
    assert folder.is_dir()
    assert np.array_equal(io.read_mp4(folder), np.stack(frames))
