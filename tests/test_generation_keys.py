"""The rollout generation key and the latent source record, without running a stage: every rollouts config key
has a recorded decision (content or operational), content keys change the key, operational keys do not, the
reuse checks refuse without writing, and the latent check names what differs."""

from __future__ import annotations

import inspect
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from world2 import stages
from world2.common.config import load_yaml
from world2.common.io import load_json, save_json, save_npz, sha256_json
from world2.jepa.features import RECORD, check_latents, latent_source
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import get_renderer
from world2.sim import generation as gen
from world2.sim.rollout import RolloutConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RC_FIELDS = set(RolloutConfig.__dataclass_fields__)
CFG_KEY = re.compile(r"cfg(?:\.get\(|\[)\s*[\"'](\w+)[\"']")


def _config_keys() -> set[str]:
    keys = set(load_yaml(CONFIGS / "rollouts.yaml"))
    for scene in sorted((CONFIGS / "scene").glob("*.yaml")):
        keys |= set(load_yaml(scene).get("rollouts") or {})
    return keys


def _code_keys() -> set[str]:
    fns: list[Callable[..., Any]] = [
        stages.stage_rollouts,
        stages._rollouts_single,
        stages._rollouts_sharded,
        stages._seed_rollouts,
        stages._n_gpus,
        stages.StageContext.renderer,
        gen.RolloutSettings.from_cfg,
    ]
    return {k for fn in fns for k in CFG_KEY.findall(inspect.getsource(fn))}


def test_every_rollouts_key_has_a_decision() -> None:
    content = set(gen.CONTENT_KEYS) | (RC_FIELDS - {"camera"})
    operational = set(gen.OPERATIONAL_KEYS)
    assert not content & operational, "a key is both content and operational"
    assert set(gen.CONTENT_KEYS) & RC_FIELDS == {"seed"}  # seed is read per rollout (seed + i), not passed through
    for key in sorted(_config_keys() | _code_keys() | {"scene_meta"}):
        assert key in content | operational, (
            f"rollouts config key {key!r} has no decision: add it to CONTENT_KEYS (it changes what a rollout "
            "contains; record it in RolloutSettings.identity) or OPERATIONAL_KEYS (it does not), with the reason"
        )


def _perturbed(v: Any) -> Any:
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1
    if isinstance(v, float):
        return v * 2 + 0.1
    if isinstance(v, (list, tuple)):
        return [*v[1:], v[0]] if len(set(map(str, v))) > 1 else [*v, *v]
    raise AssertionError(f"no perturbation for {v!r}")


def _base() -> dict[str, Any]:
    cfg = load_yaml(CONFIGS / "rollouts.yaml")
    for f in RC_FIELDS - {"camera"}:  # every field set, so each one has a value to perturb
        cfg.setdefault(f, getattr(RolloutConfig(), f))
    return cfg


def test_content_settings_change_the_key_and_operational_ones_do_not() -> None:
    base = _base()
    ident = gen.RolloutSettings.from_cfg(base).identity()
    content = (set(gen.CONTENT_KEYS) | RC_FIELDS) - {"camera", "renderer", "renderer_eps2d"}
    for key in sorted(content):
        other = gen.RolloutSettings.from_cfg({**base, key: _perturbed(base[key])}).identity()
        assert any(d.startswith(key) for d in _diff(ident, other)), key
    changed = {"n_rollouts": 900, "shard": 1, "n_shards": 2, "n_gpus": 2, "scene_meta": {"private": True}}
    assert set(changed) == set(gen.OPERATIONAL_KEYS)
    for key, value in changed.items():
        assert gen.RolloutSettings.from_cfg({**base, key: value}).identity() == ident, key


def test_the_density_cut_counts_only_with_the_mask_on() -> None:
    off = {**_base(), "coverage_mask": False}
    a = gen.RolloutSettings.from_cfg({**off, "coverage_min_frac": 0.1}).identity()
    b = gen.RolloutSettings.from_cfg({**off, "coverage_min_frac": 0.005}).identity()
    assert a == b


def test_defaults_are_recorded_as_their_values() -> None:
    """A key left out and the same key set to its default give one key, so a config that spells a default out
    reuses the rollouts of one that does not."""
    bare = gen.RolloutSettings.from_cfg({}).identity()
    spelled = {f: getattr(RolloutConfig(), f) for f in RC_FIELDS - {"camera", "seed"}}
    spelled |= {"seed": 0, "cameras": ["follow", "first", "orbit"], "modes": ["rgb", "depth", "proxy", "seg"]}
    spelled |= {"coverage_mask": True, "coverage_min_frac": 0.1}
    assert gen.RolloutSettings.from_cfg(spelled).identity() == bare


def _diff(a: Any, b: Any) -> list[str]:
    from world2.eval.relocalize_real import key_differences

    return key_differences(a, b)


def _splats(seed: int = 0) -> GaussianSet:
    rng = np.random.default_rng(seed)
    s = GaussianSet.from_points(rng.random((5, 3)), rng.random((5, 3)))
    s.meta["spacing"] = 0.1
    return s


def test_splat_hash_reads_content_not_file_bytes(tmp_path: Path) -> None:
    a = _splats()
    a.save_pt(tmp_path / "a.pt")
    a.save_pt(tmp_path / "b.pt")
    one, two = GaussianSet.load_pt(tmp_path / "a.pt"), GaussianSet.load_pt(tmp_path / "b.pt")
    assert gen.splats_content_sha256(one) == gen.splats_content_sha256(two) == gen.splats_content_sha256(a)
    moved = _splats()
    moved.means[0, 0] += 1e-3
    assert gen.splats_content_sha256(moved) != gen.splats_content_sha256(a)
    meta = _splats()
    meta.meta["spacing"] = 0.2
    assert gen.splats_content_sha256(meta) != gen.splats_content_sha256(a)
    wider = _splats()
    wider.object_ids = wider.object_ids.to(torch.int32)
    assert gen.splats_content_sha256(wider) != gen.splats_content_sha256(a)


def _key(name: str = "a", eps2d: float = 0.3, **cfg: Any) -> dict[str, Any]:
    renderer = get_renderer("cpu", eps2d=eps2d)
    return gen.generation_key(SceneProgram(name=name), _splats(), renderer, gen.RolloutSettings.from_cfg(cfg))


def test_the_key_names_the_proxy_and_the_renderer() -> None:
    base = _key()
    assert base["renderer"]["kind"] == "cpu"
    assert _diff(base, _key(name="b")) == ["proxy.program_sha"]
    assert _diff(base, _key(eps2d=0.5)) == ["renderer.eps2d"]
    assert _diff(base, _key(coverage_min_frac=0.005)) == ["settings.coverage_min_frac"]
    assert _diff(base, _key(n_rollouts=900, shard=1, n_shards=2, n_gpus=2)) == []


def test_one_number_has_one_digest() -> None:
    """``key_differences`` reads 1 and 1.0 as equal, so the digest must too: a run set to ``duration_s: 1`` and
    one set to ``1.0`` are one generation, and the digest a run reports is the digest of the record it wrote."""
    assert gen.canonical({"a": 1.0, "b": [2.0, 0.25], "c": True, "d": {"e": -3.0}}) == {
        "a": 1,
        "b": [2, 0.25],
        "c": True,
        "d": {"e": -3},
    }
    assert type(gen.canonical({"a": 1.0})["a"]) is int
    whole, floated = _key(duration_s=1), _key(duration_s=1.0)
    assert gen.generation_digest(whole) == gen.generation_digest(floated)
    assert gen.generation_digest(_key(duration_s=1.5)) != gen.generation_digest(whole)


def test_claim_writes_the_record_its_digest_names(tmp_path: Path) -> None:
    key = gen.generation_key(
        SceneProgram(name="a"),
        _splats(),
        get_renderer("cpu", eps2d=0.3),
        gen.RolloutSettings.from_cfg({"duration_s": 1.0, "coverage_min_frac": 0.5}),
    )
    gen.claim(tmp_path, {**key, "settings": {**key["settings"], "duration_s": 1.0}})
    record = load_json(tmp_path / gen.GENERATION_FILE)
    assert record["settings"]["duration_s"] == 1 and type(record["settings"]["duration_s"]) is int
    assert sha256_json(record) == gen.generation_digest(key)


def test_claim_writes_an_equal_record_again_in_one_form_over_no_rollout(tmp_path: Path) -> None:
    """A record written before numbers had one form (``duration_s: 1.0``) reads equal to this key; over no rollout
    claim stores it again in the one form, so the stage's digest is the digest of the record. Over rollouts it
    leaves the record as it is: those rollouts carry no state and the run refuses them."""
    key = _key(duration_s=1)
    old = {**key, "settings": {**key["settings"], "duration_s": 1.0}}
    save_json(tmp_path / gen.GENERATION_FILE, old)
    gen.claim(tmp_path, key)
    assert sha256_json(load_json(tmp_path / gen.GENERATION_FILE)) == gen.generation_digest(key)
    save_json(tmp_path / gen.GENERATION_FILE, old)
    (tmp_path / "r00000").mkdir()
    before = (tmp_path / gen.GENERATION_FILE).read_bytes()
    gen.claim(tmp_path, key)
    assert (tmp_path / gen.GENERATION_FILE).read_bytes() == before


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_key_value_is_refused(value: float) -> None:
    """NaN equals nothing, not even itself: a record holding one could be neither resumed nor refused."""
    with pytest.raises(RuntimeError, match=r"settings\.coverage_min_frac is .*non-finite"):
        _key(coverage_min_frac=value)


def test_a_numpy_scalar_is_one_value_with_its_python_number() -> None:
    """Round 3 (P3-12): a NumPy scalar in a key digests as the Python value it holds, a non-finite one is refused
    like a float, and ``coverage_min_frac: null`` reads as its default. A key of Python values keeps the digest it
    had before (recorded at b8d05fb), so no folder recorded then reads as another generation."""
    assert gen.generation_digest(
        {"a": np.float32(1), "b": np.int64(2), "c": np.bool_(True), "d": np.float64(0.25)}
    ) == (gen.generation_digest({"a": 1, "b": 2, "c": True, "d": 0.25}))
    canon = gen.canonical({"a": np.float32(1), "b": np.int64(2), "c": np.bool_(True), "d": [np.float32(0.5)]})
    assert canon == {"a": 1, "b": 2, "c": True, "d": [0.5]}
    assert [type(canon[k]) for k in "abc"] == [int, int, bool]
    for bad in (np.float32("inf"), np.float64("nan")):
        with pytest.raises(RuntimeError, match=r"settings\.x is .*non-finite"):
            gen.canonical({"settings": {"x": bad}})
    assert gen.RolloutSettings.from_cfg({"coverage_min_frac": None}) == gen.RolloutSettings.from_cfg({})
    off = gen.RolloutSettings.from_cfg({"coverage_mask": False, "coverage_min_frac": None})
    assert off.identity() == gen.RolloutSettings.from_cfg({"coverage_mask": False}).identity()
    python = {
        "schema": "world2.rollout-generation/1",
        "proxy": {"program_sha": "a" * 64},
        "settings": {
            "fps": 4,
            "duration_s": 1.0,
            "coverage_min_frac": 0.1,
            "modes": ["rgb", "depth"],
            "coverage_mask": True,
            "k": [2.0, 0.25, -0.0],
        },
    }
    assert gen.generation_digest(python) == "e58a7384298eda092a36701d696cb20c8a5fb526e8f7255237a9dd853b773127"


def test_a_numpy_setting_runs_as_the_value_its_key_records(tmp_path: Path) -> None:
    """Round 5 (Codex pass 4, finding 5): a setting given as a NumPy scalar is run as the Python value its key
    records, so the process that got the config in memory and a shard child that got it through JSON make the
    same rollout. ``np.float32(0.85)`` at 10 fps was 8 frames in ``float32`` arithmetic and 9 as the child read
    it, under one generation digest."""
    cfg = {"fps": 10, "duration_s": np.float32(0.85), "press_frames": (np.int64(6), np.int64(18))}
    save_json(tmp_path / "shard0_config.json", cfg)
    here = gen.RolloutSettings.from_cfg(cfg)
    child = gen.RolloutSettings.from_cfg(load_json(tmp_path / "shard0_config.json"))
    assert here.identity() == child.identity()  # the premise: one generation
    assert here.config(0).n_frames == child.config(0).n_frames == 9
    assert type(here.config(0).duration_s) is float
    assert [type(v) for v in here.config(0).press_frames] == [int, int]
    assert here.identity()["duration_s"] == float(np.float32(0.85))


def test_only_a_writers_build_folder_counts_as_a_leftover(tmp_path: Path) -> None:
    """Codex pass 4 (P3): the count the stage reports is of builds a writer left, named as a writer names them
    (``.rNNNNN.<16 hex>.tmp``). Another hidden folder that ends in ``.tmp`` is not a killed build."""
    d = tmp_path / "rollouts"
    real = d / ".r00002.0123456789abcdef.tmp"
    for name in (real.name, ".manual.tmp", ".r00002.tmp", ".r2.0123456789abcdef.tmp", ".r00004.0123456789ABCDEF.tmp"):
        (d / name).mkdir(parents=True)
    (d / ".r00003.fedcba9876543210.tmp").write_text("a file, not a build folder")
    assert gen.leftovers(d) == [real]


def test_an_npz_is_read_by_its_arrays(tmp_path: Path) -> None:
    """Round 3: a rollout's inventory hashes an ``.npz`` by its arrays, as the latent source record does, so the
    zip container (stored or deflated) does not enter it: the same arrays in other bytes read as one inventory, and
    one value changed reads as another."""
    from world2.common.io import save_npz

    arrays = {"t": np.arange(4.0), "a": np.ones((2, 3), np.float32)}
    d = tmp_path / "r00000"
    d.mkdir()
    save_npz(d / "rollout.npz", **arrays)
    first_bytes, first = (d / "rollout.npz").read_bytes(), gen.inventory(d)
    with open(d / "rollout.npz", "wb") as f:
        np.savez(f, **arrays)
    assert (d / "rollout.npz").read_bytes() != first_bytes
    assert gen.inventory(d) == first
    save_npz(d / "rollout.npz", **{**arrays, "t": np.array([0.0, 1.0, 2.0, 3.5])})
    assert gen.inventory(d) != first


def _state_folder(tmp_path: Path, digest: str) -> Path:
    """A rollouts folder: r00000 finished, r00001 blank (empty), and a build some writer left. A finished state
    lists the rollout's files, so they are in place before the state is written."""
    d = tmp_path / "rollouts"
    for name in ("r00000", "r00001", ".r00001.0123456789abcdef.tmp"):
        (d / name).mkdir(parents=True)
    (d / "r00000" / "rgb.mp4").write_bytes(b"video")
    (d / ".r00001.0123456789abcdef.tmp" / "rgb.mp4").write_bytes(b"half")
    gen.mark(d / "r00000", digest)
    return d


def _unfinished(rdir: Path, digest: str) -> None:
    """What an unmerged revision of the writer left under a rollout's name: files and an unfinished state."""
    rdir.mkdir()
    (rdir / "rgb.mp4").write_bytes(b"half")
    save_json(
        rdir / gen.STATE_FILE,
        {"schema": gen.STATE_SCHEMA, "generation_sha256": digest, "name": rdir.name, "complete": False},
    )


def test_save_npz_new_never_replaces_a_file_where_there_are_no_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 5 (Codex pass 4, finding 2): on a file system that refuses hard links two ``save_npz_new`` calls for
    one name never both report that they wrote it. The second call is made here from inside the first one's
    rename (the latest moment another writer can come): it returns False and writes nothing, the first call's
    arrays are the file, a later call returns False with the file as it was, a rename that fails leaves no file
    under the name, and nothing temporary is left behind."""
    from world2.common import io

    target = tmp_path / "r00000.npz"
    real_replace = io.os.replace
    second: list[bool] = []

    def no_links(src: Any, dst: Any, **kw: Any) -> None:
        raise PermissionError(1, "Operation not permitted")

    def replace(src: Any, dst: Any, **kw: Any) -> None:
        if not second:
            second.append(True)  # before the call below, so that its own rename does not come here again
            second[0] = io.save_npz_new(target, z=np.full(3, 7.0))
        real_replace(src, dst, **kw)

    monkeypatch.setattr(io.os, "link", no_links)
    monkeypatch.setattr(io.os, "replace", replace)
    assert io.save_npz_new(target, z=np.arange(3)) is True
    assert second == [False]
    np.testing.assert_array_equal(io.load_npz(target)["z"], np.arange(3))
    assert io.save_npz_new(target, z=np.zeros(3)) is False
    np.testing.assert_array_equal(io.load_npz(target)["z"], np.arange(3))
    assert sorted(q.name for q in tmp_path.iterdir()) == ["r00000.npz"]

    def failing(src: Any, dst: Any, **kw: Any) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(io.os, "replace", failing)
    other = tmp_path / "r00001.npz"
    with pytest.raises(OSError, match="Input/output error"):
        io.save_npz_new(other, z=np.zeros(3))
    assert sorted(q.name for q in tmp_path.iterdir()) == ["r00000.npz"]


def test_rollout_states_read_each_rollout_against_the_digest(tmp_path: Path) -> None:
    d = _state_folder(tmp_path, "abc")
    assert gen.rollout_states(d, "abc") == {"r00000": True, "r00001": False}  # the build is not a rollout
    assert gen.rollout_states(d, "abc", names=["r00001", "r00009"]) == {"r00001": False}
    (d / "r00003").mkdir()
    (d / "r00003" / "rgb.mp4").write_bytes(b"legacy")
    (d / "r00004").mkdir()
    gen.mark(d / "r00004", "other")
    _unfinished(d / "r00005", "abc")
    (d / "r00006").mkdir()
    (d / "r00006" / "rgb.mp4").write_bytes(b"video")
    gen.mark(d / "r00006", "abc", name="r00000")
    before = sorted(p.relative_to(d) for p in d.rglob("*"))
    with pytest.raises(
        RuntimeError,
        match=r"r00003 \(no rollout_state\.json\), r00004 \(another generation\), "
        r"r00005 \(rollout_state\.json is not a finished world2\.rollout-state/2 state\), "
        r"r00006 \(its state is r00000's\).*No rollout was deleted or overwritten",
    ):
        gen.rollout_states(d, "abc")
    with pytest.raises(RuntimeError, match="Nothing was copied"):
        gen.rollout_states(d, "abc", source=True)
    assert sorted(p.relative_to(d) for p in d.rglob("*")) == before
    assert gen.rollout_states(d, "abc", names=["r00000"]) == {"r00000": True}  # a shard reads its own only
    assert gen.leftovers(d) == [d / ".r00001.0123456789abcdef.tmp"]


def test_only_finished_rollouts_of_the_record_are_read(tmp_path: Path) -> None:
    d = _state_folder(tmp_path, "abc")
    save_json(d / gen.GENERATION_FILE, {"schema": gen.GENERATION_SCHEMA})
    digest = gen.generation_digest(load_json(d / gen.GENERATION_FILE))
    assert gen.finished_rollouts(d) == []  # the state names another digest than the record's
    gen.mark(d / "r00000", digest)
    _unfinished(d / "r00002", digest)
    assert gen.finished_rollouts(d) == [d / "r00000"]  # not the blank folder, the unfinished one or the build
    (d / gen.GENERATION_FILE).unlink()  # states without a record: not a legacy folder, the reader stops
    with pytest.raises(RuntimeError, match=r"rollout_state\.json.*generation\.json"):
        gen.finished_rollouts(d)
    for name in ("r00000", "r00002"):
        (d / name / gen.STATE_FILE).unlink()  # a legacy folder: the RGB rule of before records
    assert gen.finished_rollouts(d) == [d / "r00000", d / "r00002"]


def test_a_copy_gets_its_name_only_when_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src" / "r00000"
    src.mkdir(parents=True)
    for name in ("a.npz", "b.json", "rgb.mp4"):
        (src / name).write_bytes(name.encode())
    gen.mark(src, "abc")
    save_json(tmp_path / "dst" / gen.GENERATION_FILE, {"schema": gen.GENERATION_SCHEMA})
    digest = gen.generation_digest(load_json(tmp_path / "dst" / gen.GENERATION_FILE))
    dst = tmp_path / "dst" / "r00000"
    with pytest.raises(RuntimeError, match=r"not a finished rollout of this generation.*Nothing was copied"):
        gen.copy_rollout(src, dst, digest)  # the source is another generation's
    gen.mark(src, digest)
    real = shutil.copyfile

    def cut(a: Any, b: Any, *args: Any, **kw: Any) -> Any:
        if Path(a).name == "rgb.mp4":
            raise OSError("cut off")
        return real(a, b, *args, **kw)

    monkeypatch.setattr(shutil, "copyfile", cut)
    with pytest.raises(OSError, match="cut off"):
        gen.copy_rollout(src, dst, digest)
    assert sorted(p.name for p in dst.parent.iterdir()) == [gen.GENERATION_FILE]  # no name taken, no build left
    monkeypatch.setattr(shutil, "copyfile", real)
    assert gen.copy_rollout(src, dst, digest) is True
    assert gen.rollout_states(dst.parent, digest) == {"r00000": True}
    assert {p.name: p.read_bytes() for p in dst.iterdir()} == {p.name: p.read_bytes() for p in src.iterdir()}
    inodes = {p.name: p.stat().st_ino for p in dst.iterdir()}
    assert gen.copy_rollout(src, dst, digest) is False  # there already: kept as it is
    assert {p.name: p.stat().st_ino for p in dst.iterdir()} == inodes
    assert sorted(p.name for p in dst.parent.iterdir()) == [gen.GENERATION_FILE, "r00000"]


def _built(done: Path, name: str, digest: str) -> Path:
    b = gen.build(done, name)
    (b / "rgb.mp4").write_bytes(b"video")
    gen.mark(b, digest, name=name)
    return b


def test_install_takes_a_free_or_empty_name_and_nothing_else(tmp_path: Path) -> None:
    """One rename gives a build its name. It takes a free name or an empty folder; a finished rollout of this
    generation there is kept (``False``); anything else stops the writer, and neither side changes."""
    done = tmp_path / "rollouts"
    done.mkdir()
    save_json(done / gen.GENERATION_FILE, {"schema": gen.GENERATION_SCHEMA})
    digest = gen.generation_digest(load_json(done / gen.GENERATION_FILE))
    assert gen.install(_built(done, "r00000", digest), done / "r00000", digest) is True
    (done / "r00001").mkdir()  # an empty folder under the name
    assert gen.install(_built(done, "r00001", digest), done / "r00001", digest) is True
    assert gen.rollout_states(done, digest) == {"r00000": True, "r00001": True} and not gen.leftovers(done)
    again = _built(done, "r00000", digest)
    kept = (done / "r00000" / "rgb.mp4").stat().st_ino
    assert gen.install(again, done / "r00000", digest) is False
    assert (done / "r00000" / "rgb.mp4").stat().st_ino == kept and again.is_dir()
    gen.drop(again)
    (done / "r00002").mkdir()
    (done / "r00002" / "notes.txt").write_text("the owner's notes")
    mine = _built(done, "r00002", digest)
    before = sorted((p.relative_to(done), p.read_bytes() if p.is_file() else b"") for p in done.rglob("*"))
    with pytest.raises(RuntimeError, match=r"r00002 \(no rollout_state\.json\) holds the name.*not installed"):
        gen.install(mine, done / "r00002", digest)
    (done / "r00003").write_text("a file under a rollout's name")
    with pytest.raises(RuntimeError, match="r00003 is a symbolic link or a file"):
        gen.install(mine, done / "r00003", digest)
    (done / "r00003").unlink()
    assert sorted((p.relative_to(done), p.read_bytes() if p.is_file() else b"") for p in done.rglob("*")) == before
    save_json(done / gen.GENERATION_FILE, {"schema": gen.GENERATION_SCHEMA, "seed": 1})  # another run took the folder
    with pytest.raises(RuntimeError, match=r"record changed.*r00004 was not installed"):
        gen.install(mine, done / "r00004", digest)
    assert not (done / "r00004").exists() and mine.is_dir()


def _rollouts(tmp_path: Path, key: dict[str, Any], record: bool = True) -> Path:
    d = tmp_path / "rollouts"
    (d / "r00000").mkdir(parents=True)
    if record:
        save_json(d / gen.GENERATION_FILE, key)
    return d


def test_claim_records_an_empty_folder_and_refuses_other_rollouts(tmp_path: Path) -> None:
    key, other = _key(), _key(coverage_min_frac=0.005)
    empty = tmp_path / "empty"
    empty.mkdir()
    gen.claim(empty, other)  # a record over no rollout is replaced
    gen.claim(empty, key)
    assert load_json(empty / gen.GENERATION_FILE) == key
    done = _rollouts(tmp_path, other)
    with pytest.raises(RuntimeError, match=r"settings\.coverage_min_frac.*No rollout was deleted"):
        gen.claim(done, key)
    assert load_json(done / gen.GENERATION_FILE) == other
    gen.claim(done, other)  # the same key resumes


def test_claim_refuses_rollouts_without_a_record(tmp_path: Path) -> None:
    done = _rollouts(tmp_path, _key(), record=False)
    with pytest.raises(RuntimeError, match="no generation record"):
        gen.claim(done, _key())
    assert not (done / gen.GENERATION_FILE).exists()


def test_a_shard_checks_and_never_writes(tmp_path: Path) -> None:
    empty = tmp_path / "rollouts"
    empty.mkdir()
    with pytest.raises(RuntimeError, match="parent recorded"):
        gen.check_shard(empty, _key())
    assert not (empty / gen.GENERATION_FILE).exists()
    save_json(empty / gen.GENERATION_FILE, _key())
    gen.check_shard(empty, _key())
    with pytest.raises(RuntimeError, match=r"renderer\.eps2d"):
        gen.check_shard(empty, _key(eps2d=0.5))


def test_a_source_root_needs_the_same_record(tmp_path: Path) -> None:
    src = _rollouts(tmp_path, _key(), record=False)
    with pytest.raises(RuntimeError, match="Nothing was copied"):
        gen.check_source(src, _key())
    save_json(src / gen.GENERATION_FILE, _key(name="b"))
    with pytest.raises(RuntimeError, match=r"proxy\.program_sha.*Nothing was copied"):
        gen.check_source(src, _key())
    gen.check_source(src, _key(name="b"))


TINY = {"kind": "tiny", "kwargs": {}}


def _latents(tmp_path: Path, n: int = 2) -> tuple[Path, list[Path]]:
    dirs = []
    for i in range(n):
        rd = tmp_path / "rollouts" / f"r{i:05d}"
        rd.mkdir(parents=True)
        np.savez(rd / "rollout.npz", t=np.arange(i + 1))
        (rd / "rgb.mp4").write_bytes(bytes([i]) * 8)
        dirs.append(rd)
    out = tmp_path / "latents"
    for rd in dirs:
        _save_latent(out, rd, {**TINY, "class": "TinyEncoder"})
    return out, dirs


def _save_latent(out: Path, rd: Path, encoder: dict[str, Any] | None) -> None:
    """A latent of ``rd`` with its source record inside (none when ``encoder`` is None), as ``encode_rollouts``
    writes it."""
    arrays: dict[str, Any] = {"z": np.zeros((1, 1, 1), np.float16)}
    if encoder is not None:
        arrays[RECORD] = np.array(json.dumps(latent_source(rd, 4, encoder), sort_keys=True))
    save_npz(out / f"{rd.name}.npz", **arrays)


def test_latents_of_the_same_sources_pass(tmp_path: Path) -> None:
    out, dirs = _latents(tmp_path)
    check_latents(out, dirs, 4, TINY)
    check_latents(out, dirs, 4, {**TINY, "class": "TinyEncoder"})
    check_latents(tmp_path / "nowhere", dirs, 4, TINY)


def test_latents_name_the_rollout_file_that_changed(tmp_path: Path) -> None:
    out, dirs = _latents(tmp_path)
    before = (out / "r00001.npz").read_bytes()
    (dirs[1] / "rgb.mp4").write_bytes(b"another video")
    with pytest.raises(RuntimeError, match=r"r00001 \(rollout_files\.rgb\.mp4\)"):
        check_latents(out, dirs, 4, TINY)
    assert (out / "r00001.npz").read_bytes() == before


def test_latents_refuse_another_clip_len_or_encoder(tmp_path: Path) -> None:
    out, dirs = _latents(tmp_path)
    with pytest.raises(RuntimeError, match="clip_len"):
        check_latents(out, dirs, 8, TINY)
    with pytest.raises(RuntimeError, match=r"encoder\.kind"):
        check_latents(out, dirs, 4, {"kind": "auto", "kwargs": {}})
    with pytest.raises(RuntimeError, match=r"encoder\.class"):
        check_latents(out, dirs, 4, {**TINY, "class": "HfVjepa2Encoder"})


def test_latents_of_two_encoder_classes_are_refused(tmp_path: Path) -> None:
    out, dirs = _latents(tmp_path)
    _save_latent(out, dirs[1], {**TINY, "class": "HfVjepa2Encoder"})
    with pytest.raises(RuntimeError, match="2 encoder classes"):
        check_latents(out, dirs, 4, TINY)


def test_orphan_and_unrecorded_latents_are_refused(tmp_path: Path) -> None:
    out, dirs = _latents(tmp_path)
    with pytest.raises(RuntimeError, match=r"r00001.*training reads every latent"):
        check_latents(out, dirs[:1], 4, TINY)
    check_latents(out, dirs[:1], 4, TINY, orphans=False)
    _save_latent(out, dirs[0], None)
    with pytest.raises(RuntimeError, match=r"no source record.*\(r00000\)"):
        check_latents(out, dirs, 4, TINY)
    assert (out / "r00000.npz").exists()


def test_numpy_scalars_in_the_settings_read_as_the_values_they_hold() -> None:
    """Round 4, finding 11: a setting given as a NumPy scalar (a config built in code) goes through
    ``RolloutSettings.from_cfg`` and gives the key of the Python value it holds. Before, ``identity`` stopped in
    ``json.dumps`` with a ``TypeError`` before the canonical form was reached."""
    plain = {"fps": 4, "turn_frac": 0.125, "random_heading": True, "coverage_min_frac": 0.25, "seed": 3}
    scalars = {
        "fps": np.int64(4),
        "turn_frac": np.float32(0.125),
        "random_heading": np.bool_(True),
        "coverage_min_frac": np.float64(0.25),
        "seed": np.int32(3),
    }
    want = gen.RolloutSettings.from_cfg(plain).identity()
    got = gen.RolloutSettings.from_cfg(scalars).identity()
    assert got == want
    assert sha256_json(got) == sha256_json(want)
    assert [type(got[k]) for k in ("fps", "turn_frac", "random_heading")] == [int, float, bool]


def test_a_non_finite_numpy_setting_is_refused_by_its_name() -> None:
    """Round 4, finding 11: the refusal names the field; it is not a serialization error."""
    with pytest.raises(RuntimeError, match=r"settings\.turn_frac is nan, a non-finite number"):
        gen.RolloutSettings.from_cfg({"turn_frac": np.float32("nan")}).identity()


def test_a_null_coverage_cut_reads_as_the_default() -> None:
    """Round 4, finding 11: ``coverage_min_frac: null`` is the default cut in every stage that reads it (one
    rule, ``occupancy.coverage_cut``), as ``blocked_motion._run_config`` already reads a recorded null."""
    from world2.sim.occupancy import coverage_cut

    assert coverage_cut({}) == coverage_cut({"coverage_min_frac": None}) == 0.1
    assert coverage_cut({"coverage_min_frac": "0.005"}) == 0.005
    assert gen.RolloutSettings.from_cfg({"coverage_min_frac": None}).coverage_min_frac == 0.1


def _old_npz_sha256(path: Path) -> str:
    """``npz_sha256`` as rounds 1 to 3 wrote it (the hash in every rollout state and latent record so far)."""
    import hashlib

    from world2.common.io import load_npz

    h = hashlib.sha256()
    for name, a in sorted(load_npz(path).items()):
        a = np.ascontiguousarray(a)
        h.update(json.dumps([name, a.dtype.str, list(a.shape)]).encode())
        h.update(a.data)
    return h.hexdigest()


def test_the_npz_hash_tells_a_scalar_from_a_one_element_array(tmp_path: Path) -> None:
    """Round 4, finding 12: ``object_ids=np.array(4)`` is not ``np.array([4])`` (``Rollout.load`` cannot iterate
    the first); the hash read both as shape ``(1,)``."""
    save_npz(tmp_path / "a.npz", object_ids=np.array([4], dtype=np.int64))
    save_npz(tmp_path / "b.npz", object_ids=np.array(4, dtype=np.int64))
    assert gen.npz_sha256(tmp_path / "a.npz") != gen.npz_sha256(tmp_path / "b.npz")


def test_the_npz_hash_tells_structured_dtypes_apart(tmp_path: Path) -> None:
    """Round 4, finding 12: two record dtypes of the same size share ``dtype.str`` (``|V8``); with the same bytes
    they hashed alike."""
    a = np.zeros(3, dtype=[("x", "<i4"), ("y", "<i4")])
    save_npz(tmp_path / "a.npz", rec=a)
    save_npz(tmp_path / "b.npz", rec=a.view([("y", "<i4"), ("z", "<f4")]))
    assert gen.npz_sha256(tmp_path / "a.npz") != gen.npz_sha256(tmp_path / "b.npz")


def test_the_npz_hash_of_ordinary_arrays_is_unchanged(tmp_path: Path) -> None:
    """Round 4, finding 12: the arrays a rollout holds (one or more dimensions, plain dtypes, also empty and
    non-contiguous as given) hash as before, so no state or latent record written so far changes."""
    rng = np.random.default_rng(0)
    save_npz(
        tmp_path / "r.npz",
        t=np.arange(5, dtype=np.float64),
        obj_pose=rng.normal(size=(5, 2, 7)),
        robot_base=rng.normal(size=(5, 3)).astype(np.float32),
        action=np.asfortranarray(rng.normal(size=(5, 2))),
        object_ids=np.array([4, 9], dtype=np.int64),
        none=np.zeros((0,), dtype=np.int64),
        blocked=np.array([True, False, True, False, False]),
    )
    assert gen.npz_sha256(tmp_path / "r.npz") == _old_npz_sha256(tmp_path / "r.npz")
