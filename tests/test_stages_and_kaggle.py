import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from world2 import stages
from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz
from world2.common.paths import Workspace
from world2.kaggle.artifacts import (
    RecordError,
    find_input,
    latest_metrics,
    preserve_record,
    read_manifest,
    read_run_record,
    write_manifest,
)
from world2.kaggle.cli import kernel_slug, render_kernel, stage_kaggle_config
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import GaussianSet
from world2.recon.train import ReconConfig, train_cpu


@pytest.mark.slow
def test_recon_cpu_fit_improves_psnr(capture_dir: Path, tmp_path: Path) -> None:
    from world2.recon.eval import evaluate_nvs
    from world2.render.backend import CpuSplatRenderer

    ds = ColmapDataset(capture_dir / "cameras.json", capture_dir / "frames" / "images", "train", val_every=4)
    init = GaussianSet.load_pt(capture_dir / "gt" / "splats.pt")
    noisy = init.clone()
    noisy.sh0 = noisy.sh0 + 0.3 * torch_randn_like(noisy.sh0)
    r = CpuSplatRenderer()
    before = evaluate_nvs(noisy, ds, r, max_views=2)["psnr"]
    out = train_cpu(
        ReconConfig(max_steps=25, checkpoint_every=10, log_every=10, ssim_weight=0.0, lr_sh0=0.05),
        ds,
        noisy,
        tmp_path / "run",
        steps=25,
    )
    after = evaluate_nvs(out, ds, r, max_views=2)["psnr"]
    assert after > before
    assert out.meta["spacing"] == init.meta["spacing"]
    assert (tmp_path / "run" / "ckpt_latest.pt").exists() and load_json(tmp_path / "run" / "state.json")["step"] == 25


@pytest.mark.slow
def test_recon_resume_matches_uninterrupted(capture_dir: Path, tmp_path: Path) -> None:
    from world2.recon.eval import evaluate_nvs
    from world2.recon.train import steps_done
    from world2.render.backend import CpuSplatRenderer

    ds = ColmapDataset(capture_dir / "cameras.json", capture_dir / "frames" / "images", "train", val_every=4)
    init = GaussianSet.load_pt(capture_dir / "gt" / "splats.pt")
    cfg = ReconConfig(max_steps=8, checkpoint_every=4, log_every=100, ssim_weight=0.0)
    full = train_cpu(cfg, ds, init, tmp_path / "full")
    train_cpu(cfg, ds, init, tmp_path / "resumed", steps=4)
    resumed = train_cpu(cfg, ds, init, tmp_path / "resumed")
    renderer = CpuSplatRenderer()
    delta = abs(
        evaluate_nvs(full, ds, renderer, max_views=2)["psnr"] - evaluate_nvs(resumed, ds, renderer, max_views=2)["psnr"]
    )
    assert delta < 0.1
    np.testing.assert_allclose(full.means.numpy(), resumed.means.numpy(), atol=1e-7)
    # Calling a completed run is a no-op, including its persisted step counter.
    repeated = train_cpu(cfg, ds, init, tmp_path / "resumed")
    assert steps_done(tmp_path / "resumed") == 8
    np.testing.assert_array_equal(repeated.means.numpy(), resumed.means.numpy())


def torch_randn_like(t):  # type: ignore[no-untyped-def]
    import torch

    return torch.randn_like(t)


def test_stage_config_merging(tmp_path: Path) -> None:
    cfg = stages.load_stage_config("rollouts", "simroom", ["n_rollouts=2", "fps=3"])
    assert cfg["n_rollouts"] == 2 and cfg["fps"] == 3 and cfg["image_w"] == 64  # scene override + defaults
    base = stages.load_stage_config("recon", "mipnerf360_room")
    assert base["max_steps"] == 7000 and base["backend"] == "auto"


def test_manifest_and_find_input(tmp_path: Path) -> None:
    ws = Workspace(tmp_path)
    d = ws.stage_dir("recon", "x")
    write_manifest(d, "recon", "x", "partial", {}, [])
    assert find_input("recon", "x", ws) == d and find_input("recon", "x", ws, require_done=True) is None
    write_manifest(d, "recon", "x", "done", {}, [], {"psnr": 1.0})
    assert find_input("recon", "x", ws, require_done=True) == d and find_input("proxy", "x", ws) is None


def test_write_manifest_extra_and_diagnostics(tmp_path: Path) -> None:
    m = write_manifest(tmp_path / "a", "capture", "x", "done", {}, [], extra={"note": 1}, diagnostics={"k": 2})
    assert m["note"] == 1 and m["diagnostics"] == {"k": 2}
    assert load_json(tmp_path / "a" / "manifest.json")["note"] == 1
    for diagnostics in (None, {"k": 2}):
        with pytest.raises(ValueError, match="diagnostics"):
            write_manifest(
                tmp_path / "b", "capture", "x", "done", {}, [], extra={"diagnostics": {}}, diagnostics=diagnostics
            )
    with pytest.raises(ValueError, match="stage"):
        write_manifest(tmp_path / "c", "capture", "x", "done", {}, [], extra={"stage": "x"})
    assert not (tmp_path / "b").exists() and not (tmp_path / "c").exists()


def test_find_input_under_nested_kaggle_mounts(tmp_path: Path) -> None:
    """Kaggle mounts datasets at /kaggle/input/datasets/<user>/<slug>/ (seen 2026-11-03), kernel
    outputs possibly at /kaggle/input/<slug>/; both layouts must be found, by slug and by stage."""
    from world2.common.paths import kaggle_mount, kaggle_mounts

    kin = tmp_path / "input"
    ds = kin / "datasets" / "someone" / "world2-artifacts-recon"
    write_manifest(ds / "artifacts" / "recon" / "x", "recon", "x", "done", {}, [])
    kern = kin / "world2-proxy-x"
    write_manifest(kern / "artifacts" / "proxy" / "x", "proxy", "x", "partial", {}, [])
    (kin / "datasets" / "someone" / "world2-models" / "hf").mkdir(parents=True)
    ws = Workspace(tmp_path / "ws")
    assert find_input("recon", "x", ws, kaggle_input=kin) == ds / "artifacts" / "recon" / "x"
    assert find_input("proxy", "x", ws, kaggle_input=kin) == kern / "artifacts" / "proxy" / "x"
    assert find_input("proxy", "x", ws, require_done=True, kaggle_input=kin) is None
    assert kaggle_mount("world2-models", kin) == kin / "datasets" / "someone" / "world2-models"
    assert kaggle_mount("world2-wheels", kin) is None
    assert ds in kaggle_mounts(kin) and kern in kaggle_mounts(kin)
    assert kaggle_mounts(tmp_path / "missing") == []


def test_a_rerun_keeps_the_record_before_it_in_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``stages.run`` on a toy stage: a done run, a rerun that fails, then a done rerun. The
    failed rerun leaves its own manifest and no metrics.json; each run's record moves whole to ``_history/<n>``
    before the next writes; a finished manifest records its metrics.json's sha256."""
    from world2.common.io import sha256_file

    def toy(ctx: stages.StageContext) -> dict[str, object]:
        if ctx.cfg.get("boom"):
            raise RuntimeError("boom")
        (ctx.out / "data.txt").write_text(str(ctx.cfg["x"]))  # a stage's data file stays where it is
        return {"x": ctx.cfg["x"], "per_goal": [1, 2]}

    monkeypatch.setitem(stages.REGISTRY, "toy", toy)
    ws = Workspace(tmp_path)
    d = ws.stage_dir("toy", "s", create=False)

    def run(**cfg: object) -> None:
        stages.run("toy", "s", dict(cfg), ws, TimeBudget.unlimited())

    run(x=1)
    first = {n: (d / n).read_bytes() for n in ("manifest.json", "metrics.json")}
    rec = read_run_record(d)
    assert rec.status == "done" and rec.metrics["x"] == 1 and rec.sha256_bound and rec.n_scalars == 2
    assert rec.manifest["metrics_sha256"] == sha256_file(d / "metrics.json") and not (d / "_history").exists()
    with pytest.raises(RuntimeError):
        run(x=2, boom=True)
    failed = read_manifest(d)
    assert failed is not None and failed["status"] == "failed" and failed["config"]["x"] == 2
    assert not (d / "metrics.json").exists() and (d / "data.txt").read_text() == "1"
    with pytest.raises(RecordError, match="status 'failed' \\(RuntimeError\\('boom'\\)\\)"):
        read_run_record(d)
    assert {p.name: p.read_bytes() for p in (d / "_history" / "0001").iterdir()} == first
    assert latest_metrics(d) == d / "_history" / "0001" / "metrics.json"  # what an edit index carries on from
    run(x=3)
    assert sorted(p.name for p in (d / "_history").iterdir()) == ["0001", "0002"]
    assert (read_manifest(d / "_history" / "0002") or {})["status"] == "failed"
    assert read_run_record(d).metrics["x"] == 3 and latest_metrics(d) == d / "metrics.json"
    # a stage that does not shard reads no n_shards: the run keeps the record before it like any rerun
    third = {n: (d / n).read_bytes() for n in ("manifest.json", "metrics.json")}
    run(x=4, shard=1, n_shards=2)
    assert sorted(p.name for p in (d / "_history").iterdir()) == ["0001", "0002", "0003"]
    assert {p.name: p.read_bytes() for p in (d / "_history" / "0003").iterdir()} == third
    assert read_run_record(d).metrics["x"] == 4


def _files(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("stage", ["rollouts", "jepa_features"])
@pytest.mark.parametrize("fails", [False, True])
def test_a_shard_child_leaves_the_stage_record_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, fails: bool
) -> None:
    """A shard child (``_launch_shards`` sets ``shard_child``) is one part of its parent's run: whether it finishes
    or fails, it writes no manifest.json or metrics.json and moves nothing, so the folder's record stays the
    parent's alone. It takes no lock of its own: it runs while the folder is held, as its parent holds it."""
    import fcntl

    def part(ctx: stages.StageContext) -> dict[str, object]:
        if ctx.cfg.get("boom"):
            raise RuntimeError("boom")
        (ctx.out / f"part{ctx.cfg.get('shard', 0)}.txt").write_text("part")
        return {"x": ctx.cfg["x"]}

    monkeypatch.setitem(stages.REGISTRY, stage, part)
    ws = Workspace(tmp_path)
    d = ws.stage_dir(stage, "s", create=False)
    stages.run(stage, "s", {"x": 1}, ws, TimeBudget.unlimited())
    before = _files(d)
    child = {"x": 2, "shard": 1, "n_shards": 2, "n_gpus": 1, "shard_child": True, "boom": fails}
    fd = os.open(d, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the parent's lock, held while its children run
        if fails:
            with pytest.raises(RuntimeError, match="boom"):
                stages.run(stage, "s", child, ws, TimeBudget.unlimited())
            assert _files(d) == before
        else:
            assert stages.run(stage, "s", child, ws, TimeBudget.unlimited())["x"] == 2
            assert _files(d) == {**before, "part1.txt": b"part"}
    finally:
        os.close(fd)
    assert read_run_record(d).metrics["x"] == 1


@pytest.mark.parametrize("stage", ["rollouts", "jepa_features"])
def test_n_shards_without_the_launchers_key_is_an_ordinary_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Only ``shard_child``, which ``_launch_shards`` sets, makes a run a child. A run given
    ``n_shards > 1`` by hand (an override, a copied shard config) is recorded and locked like any run."""
    monkeypatch.setitem(stages.REGISTRY, stage, lambda ctx: {"x": ctx.cfg["x"]})
    ws = Workspace(tmp_path)
    d = ws.stage_dir(stage, "s", create=False)
    stages.run(stage, "s", {"x": 1}, ws, TimeBudget.unlimited())
    first = _files(d)
    stages.run(stage, "s", {"x": 2, "shard": 1, "n_shards": 2, "n_gpus": 1}, ws, TimeBudget.unlimited())
    assert read_run_record(d).metrics["x"] == 2 and read_run_record(d).manifest["config"]["n_shards"] == 2
    assert {p.name: p.read_bytes() for p in (d / "_history" / "0001").iterdir()} == first


def _features_parent(tmp_path: Path) -> tuple[Workspace, Path]:
    """A workspace where ``jepa_features`` runs as the parent of two shard children over a finished rollouts stage
    whose one rollout is encoded already (the parent's own encoding has nothing to do). A rollouts input with no
    finished rollout stops the stage before it launches anything."""
    from world2.jepa.features import RECORD, latent_source

    ws = Workspace(tmp_path)
    ro = ws.stage_dir("rollouts", "s")
    rd = ro / "rollouts" / "r00000"
    rd.mkdir(parents=True)
    np.savez(rd / "rollout.npz", t=np.arange(2))
    (rd / "rgb.mp4").write_bytes(b"video")
    write_manifest(ro, "rollouts", "s", "done", {}, [])
    d = ws.stage_dir("jepa_features", "s", create=False)
    latents = d / "latents"
    latents.mkdir(parents=True)
    source = latent_source(rd, 16, {"kind": "auto", "kwargs": {}, "class": "X"})
    np.savez(latents / "r00000.npz", z=np.zeros((2, 4), np.float32), **{RECORD: np.array(json.dumps(source))})
    return ws, d


def test_a_rerun_reads_no_shard_summary_of_the_run_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The shard summaries a parent reads (``shard<i>_metrics.json``) move to ``_history/<n>`` with
    the record they belong to, so a rerun whose children write none reports none of the run before's numbers."""
    ws, d = _features_parent(tmp_path)
    summaries = iter([{0: {"n_encoded": 111}, 1: {"n_encoded": 222}}, {}])

    def launch(ctx: stages.StageContext, n_gpus: int) -> list[int]:
        for i, summary in next(summaries).items():
            (ctx.out / f"shard{i}_metrics.json").write_text(json.dumps(summary))
        return [0] * n_gpus

    monkeypatch.setattr(stages, "_launch_shards", launch)
    first = stages.run("jepa_features", "s", {"n_gpus": 2}, ws, TimeBudget.unlimited())
    assert first["shard0"] == {"n_encoded": 111} and first["shard1"] == {"n_encoded": 222}
    second = stages.run("jepa_features", "s", {"n_gpus": 2}, ws, TimeBudget.unlimited())
    assert "shard0" not in second and "shard1" not in second and not list(d.glob("shard*_metrics.json"))
    entry = d / "_history" / "0001"
    assert load_json(entry / "shard0_metrics.json") == {"n_encoded": 111}
    assert load_json(entry / "shard1_metrics.json") == {"n_encoded": 222}
    assert read_run_record(entry).metrics["shard0"] == {"n_encoded": 111}


def test_shard_children_hold_the_parents_lock_until_they_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``_launch_shards`` passes the parent's locked descriptor to each child (``pass_fds``), so the
    folder stays held while any child runs, even once the parent's own descriptor is closed (a parent killed with
    its children running). Real children: small Python processes in place of the stage, which wait for a file."""
    import subprocess
    import sys

    ws, d = _features_parent(tmp_path)
    release = tmp_path / "release"
    wait = "import pathlib, sys, time\nwhile not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.02)"
    real = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []
    configs: list[dict[str, object]] = []

    class Detached:
        """The parent goes on as if killed: it does not wait, and its children keep running."""

        def wait(self) -> int:
            return 0

    def popen(cmd: list[str], *args: object, **kw: object) -> object:
        if "world2.kaggle.stage" not in cmd:
            return real(cmd, *args, **kw)  # type: ignore[call-overload]
        configs.append(load_json(cmd[cmd.index("--config-file") + 1]))
        children.append(real([sys.executable, "-c", wait, str(release)], *args, **kw))  # type: ignore[call-overload]
        return Detached()

    monkeypatch.setattr(subprocess, "Popen", popen)
    try:
        stages.run("jepa_features", "s", {"n_gpus": 2}, ws, TimeBudget.unlimited())
        assert len(children) == 2 and all(c.poll() is None for c in children)
        assert [c["shard_child"] for c in configs] == [True, True] and [c["shard"] for c in configs] == [0, 1]
        before = _files(d)
        with pytest.raises(RuntimeError, match="another run of jepa_features/s holds"):
            stages.run("jepa_features", "s", {"n_gpus": 2}, ws, TimeBudget.unlimited())
        assert _files(d) == before
    finally:
        release.touch()
        for c in children:
            c.wait(timeout=30)
    with stages._sole_run(d, "jepa_features/s"):  # every holder has exited: the folder is free
        pass


@pytest.mark.parametrize("how", ["flock", "open"])
def test_a_folder_that_takes_no_lock_launches_its_children_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    """No lock (``flock`` refused, or the folder cannot be opened to lock it): the run goes on with the warning, and
    its children launch with no descriptor passed."""
    import errno
    import fcntl
    import subprocess

    ws, d = _features_parent(tmp_path)
    if how == "flock":

        def no_locks(fd: int, op: int) -> None:
            raise OSError(errno.ENOLCK, "no locks available")

        monkeypatch.setattr(fcntl, "flock", no_locks)
    else:
        real_open = os.open

        def no_open(path: object, flags: int, *args: object, **kw: object) -> int:
            if Path(str(path)) == d:
                raise PermissionError(errno.EACCES, "permission denied")
            return real_open(path, flags, *args, **kw)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "open", no_open)
    real = subprocess.Popen
    launched: list[dict[str, object]] = []

    class Done:
        def wait(self) -> int:
            return 0

    def popen(cmd: list[str], *args: object, **kw: object) -> object:
        if "world2.kaggle.stage" not in cmd:
            return real(cmd, *args, **kw)  # type: ignore[call-overload]
        launched.append(kw)
        return Done()

    monkeypatch.setattr(subprocess, "Popen", popen)
    with caplog.at_level("WARNING", logger="world2.stages"):
        stages.run("jepa_features", "s", {"n_gpus": 2}, ws, TimeBudget.unlimited())
    assert len(launched) == 2 and all(not kw.get("pass_fds") for kw in launched)
    assert read_run_record(d).metrics["shard_exit_codes"] == [0, 0]
    assert any("takes no lock" in r.getMessage() and "run one at a time" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("status", ["done", "failed"])
@pytest.mark.parametrize("copied", [None, [], False, 0, "", ["error"]], ids=["null", "[]", "false", "0", "''", "list"])
def test_a_manifest_whose_metrics_is_not_an_object_is_refused(tmp_path: Path, status: str, copied: object) -> None:
    """The manifest's ``metrics``, when present, is an object; anything else is refused for what it
    is, on a finished record and in a failed one's diagnostic (where ``["error"]`` raised AttributeError)."""
    from world2.common.io import sha256_file

    (tmp_path / "metrics.json").write_text(json.dumps({"x": 1}))
    digest = sha256_file(tmp_path / "metrics.json")
    manifest = {"stage": "s", "scene": "x", "status": status, "metrics_sha256": digest, "metrics": copied}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RecordError, match=re.escape(f"the manifest's metrics {copied!r} is not a JSON object")):
        read_run_record(tmp_path)


def test_a_manifest_with_no_metrics_reads_by_its_hash(tmp_path: Path) -> None:
    from world2.common.io import sha256_file

    (tmp_path / "metrics.json").write_text(json.dumps({"x": 1}))
    manifest = {"stage": "s", "scene": "x", "status": "done", "metrics_sha256": sha256_file(tmp_path / "metrics.json")}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rec = read_run_record(tmp_path)
    assert rec.sha256_bound and rec.n_scalars == 0 and rec.metrics == {"x": 1}
    (tmp_path / "manifest.json").write_text(json.dumps({**manifest, "status": "failed"}))
    with pytest.raises(RecordError, match=r"status 'failed', not done or partial"):
        read_run_record(tmp_path)


def test_a_strict_receipts_null_ties_only_to_the_non_finite_value_it_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run on a spherical capture writes a strict manifest (``finite_report``): a NaN metric is null there and its
    path is listed. That null agrees with the file's NaN. A null the manifest does not list, or one that stands
    beside a finite value, does not."""

    def toy(ctx: stages.StageContext) -> dict[str, Any]:
        return {"auroc": float("nan"), "x": 1, "projection": "equirectangular"}

    monkeypatch.setitem(stages.REGISTRY, "toy", toy)
    ws = Workspace(tmp_path)
    stages.run("toy", "s", {}, ws, TimeBudget.unlimited())
    d = ws.stage_dir("toy", "s", create=False)
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["metrics"]["auroc"] is None and manifest["nonfinite_nulls"] == ["metrics.auroc"]
    rec = read_run_record(d)
    assert rec.sha256_bound and rec.metrics["auroc"] != rec.metrics["auroc"]
    unlisted = {**manifest, "nonfinite_nulls": ["metrics.other"]}
    finite = {
        **manifest,
        "metrics": {**manifest["metrics"], "x": None},
        "nonfinite_nulls": ["metrics.auroc", "metrics.x"],
    }
    for changed, key in ((unlisted, "auroc"), (finite, "x")):
        (d / "manifest.json").write_text(json.dumps(changed))
        with pytest.raises(RecordError, match=re.escape(f"disagrees with the manifest's copy of ['{key}']")):
            read_run_record(d)


def test_a_second_run_on_a_held_folder_stops_before_it_moves_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs of one stage and scene at once (two shells, or a CLI run beside a kernel) would each move the other's
    record: the second finds the folder held, stops with a message, and moves and writes nothing."""
    import fcntl

    monkeypatch.setitem(stages.REGISTRY, "toy", lambda ctx: {"x": ctx.cfg["x"]})
    ws = Workspace(tmp_path)
    d = ws.stage_dir("toy", "s", create=False)
    stages.run("toy", "s", {"x": 1}, ws, TimeBudget.unlimited())
    before = _files(d)
    fd = os.open(d, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # what the first run holds while it runs
        with pytest.raises(RuntimeError, match=r"another run of toy/s holds .*; this run moved and wrote nothing"):
            stages.run("toy", "s", {"x": 2}, ws, TimeBudget.unlimited())
        assert _files(d) == before
    finally:
        os.close(fd)
    stages.run("toy", "s", {"x": 2}, ws, TimeBudget.unlimited())  # released: the next run goes ahead
    assert read_run_record(d).metrics["x"] == 2
    assert {p.name: p.read_bytes() for p in (d / "_history" / "0001").iterdir()} == before


def test_a_folder_that_takes_no_lock_runs_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import errno
    import fcntl

    def no_locks(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "no locks available")

    monkeypatch.setitem(stages.REGISTRY, "toy", lambda ctx: {"x": ctx.cfg["x"]})
    monkeypatch.setattr(fcntl, "flock", no_locks)
    ws = Workspace(tmp_path)
    with caplog.at_level("WARNING", logger="world2.stages"):
        stages.run("toy", "s", {"x": 1}, ws, TimeBudget.unlimited())
    assert read_run_record(ws.stage_dir("toy", "s", create=False)).metrics["x"] == 1
    assert any("takes no lock" in r.getMessage() and "run one at a time" in r.getMessage() for r in caplog.records)


def test_preserve_record_finishes_a_cut_short_move_and_overwrites_nothing(tmp_path: Path) -> None:
    def entry(folder: Path) -> dict[str, str]:
        return {p.name: p.read_text() for p in folder.iterdir()}

    d = tmp_path / "stage"
    assert preserve_record(d) is None
    d.mkdir()
    (d / "frames.bin").write_bytes(b"data")
    assert preserve_record(d) is None and not (d / "_history").exists()  # no record, nothing to keep
    incoming = d / "_history" / ".incoming"
    # cut short after the manifest moved: the next call moves metrics.json after it, into one entry
    incoming.mkdir(parents=True)
    (incoming / "manifest.json").write_text("A")
    (d / "metrics.json").write_text("a")
    assert preserve_record(d) == d / "_history" / "0001" and not incoming.exists()
    assert entry(d / "_history" / "0001") == {"manifest.json": "A", "metrics.json": "a"}
    # cut short, and a newer record of the same names was written since: the two stay apart
    incoming.mkdir()
    (incoming / "manifest.json").write_text("B")
    (d / "manifest.json").write_text("C")
    (d / "metrics.json").write_text("c")
    assert preserve_record(d) == d / "_history" / "0003"
    assert (d / "_history" / "0002" / "manifest.json").read_text() == "B"
    assert entry(d / "_history" / "0003") == {"manifest.json": "C", "metrics.json": "c"}
    assert (d / "frames.bin").read_bytes() == b"data" and not (d / "manifest.json").exists()


def test_jit_cache_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.kaggle import bootstrap

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext"))
    build = tmp_path / "ext" / "py313_cu128" / "gsplat_cuda"
    build.mkdir(parents=True)
    (build / "gsplat_cuda.so").write_bytes(b"\x7fELF")
    (build / "lock").write_text("")
    (build / "x.o").write_bytes(b"obj")
    assert bootstrap.save_jit_cache(tmp_path / "wheels").startswith("saved 1 .so")
    saved = tmp_path / "wheels" / bootstrap.JIT_CACHE_NAME / "py313_cu128" / "gsplat_cuda"
    assert (saved / "gsplat_cuda.so").exists() and not (saved / "lock").exists() and (saved / "x.o").exists()
    import os
    import time

    old = time.time() - 86400
    for p in saved.rglob("*"):
        os.utime(p, (old, old))
    # without a ninja log: outputs are simply stamped newer than any installed source
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext2"))
    assert bootstrap.restore_jit_cache(tmp_path / "wheels", source_trees=[]).startswith("restored 1 .so, 1 .o")
    so = tmp_path / "ext2" / "py313_cu128" / "gsplat_cuda" / "gsplat_cuda.so"
    assert so.exists() and so.stat().st_mtime > old + 3600
    assert bootstrap.restore_jit_cache(tmp_path / "empty") == "none"
    # with a ninja log (v6, ns): outputs get the logged mtime, sources are aged a day older than it
    t_so, t_o = 1_793_805_243_755_539_707, 1_793_805_243_725_383_642
    (saved / ".ninja_log").write_text(f"# ninja log v6\n92\t118\t{t_so}\tgsplat_cuda.so\tabc\n1\t90\t{t_o}\tx.o\tdef\n")
    srcs = tmp_path / "site-packages" / "gsplat"
    (srcs / "cuda" / "csrc").mkdir(parents=True)
    (srcs / "cuda" / "csrc" / "k.cu").write_text("//")
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "ext3"))
    msg = bootstrap.restore_jit_cache(tmp_path / "wheels", source_trees=[srcs])
    assert "2 outputs stamped" in msg and "1 source files aged" in msg
    ext3 = tmp_path / "ext3" / "py313_cu128" / "gsplat_cuda"
    assert (ext3 / "gsplat_cuda.so").stat().st_mtime_ns == t_so and (ext3 / "x.o").stat().st_mtime_ns == t_o
    assert (srcs / "cuda" / "csrc" / "k.cu").stat().st_mtime_ns == t_o - 86400 * 10**9


@pytest.mark.slow
def test_capture_and_proxy_stages_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = Workspace(tmp_path / "ws")
    cap = stages.run(
        "capture",
        "simroom",
        {
            "source": {"kind": "simroom", "spacing": 0.25, "image_w": 64, "image_h": 48, "n_ring": 8, "n_corner": 0},
            "renderer": "cpu",
        },
        ws,
        TimeBudget.unlimited(),
    )
    assert cap["n_frames"] == 8
    rec = stages.run(
        "recon",
        "simroom",
        {"backend": "cpu", "max_steps": 5, "checkpoint_every": 5, "init": "gt", "sh_degree": 0, "max_val_views": 1},
        ws,
        TimeBudget.unlimited(),
    )
    assert rec["n_gaussians"] > 0 and (ws.artifacts / "recon" / "simroom" / "splats.ply").exists()
    prox = stages.run(
        "proxy",
        "simroom",
        {"segmenter": "synthetic", "refine": False, "n_render_views": 1, "renderer": "cpu"},
        ws,
        TimeBudget.unlimited(),
    )
    assert prox["n_objects"] >= 3 and (ws.artifacts / "proxy" / "simroom" / "scene.xml").exists()
    geo = load_json(ws.artifacts / "proxy" / "simroom" / "geometry.json")
    assert any(g["layer"] == "objects" for g in geo)
    man = load_json(ws.artifacts / "proxy" / "simroom" / "manifest.json")
    assert man["status"] == "done" and [i["stage"] for i in man["inputs"]] == ["capture", "recon"]
    assert prox["n_views_used"] == 8 and prox["n_views_total"] == 8 and "segment_s" in prox["timings"]
    # view subsampling (real scenes: SAM 2 on every view is too slow) keeps an even spread
    prox5 = stages.run(
        "proxy",
        "simroom",
        {"segmenter": "synthetic", "refine": True, "n_render_views": 1, "renderer": "cpu", "max_views": 5},
        ws,
        TimeBudget.unlimited(),
    )
    masks = load_npz(ws.artifacts / "proxy" / "simroom" / "masks.npz")
    assert prox5["n_views_used"] == 5 and len(masks) == 5 and prox5["n_views_total"] == 8
    assert prox5["mask_agreement_median"] is not None and len(prox5["per_object_iou"]) == prox5["n_objects"]
    assert prox5["mask_agreement_geometry"] == "fitted"
    assert prox5["mask_agreement_median_before"] is not None and prox5["mask_agreement_median_exported"] is not None
    assert (
        prox5["per_object_iou_before"].keys()
        == prox5["per_object_iou"].keys()
        == prox5["per_object_iou_exported"].keys()
    )
    assert prox5["layout"] == "room" and prox5["n_walls"] == 4 and prox5["floor_area_m2"] == 30.0
    # the open layout on the same capture: floor polygon from the dense floor Gaussians, no walls
    ws_open = Workspace(tmp_path / "open")
    for st in ("capture", "recon"):
        import shutil

        shutil.copytree(ws.artifacts / st / "simroom", ws_open.artifacts / st / "simroom")
    prox_open = stages.run(
        "proxy",
        "simroom",
        {
            "segmenter": "synthetic",
            "refine": False,
            "n_render_views": 1,
            "renderer": "cpu",
            "align": "floor",
            "layout": "open",
            "metric_scale": "none",
            "max_views": 5,
        },
        ws_open,
        TimeBudget.unlimited(),
    )
    assert prox_open["layout"] == "open" and prox_open["n_walls"] == 0 and prox_open["room_height"] is None
    assert 10.0 < prox_open["floor_area_m2"] <= 40.0 and prox_open["sim_sanity"]["ok"]
    xml_open = (ws_open.artifacts / "proxy" / "simroom" / "scene.xml").read_text()
    assert "wall_" not in xml_open and 'name="floor"' in xml_open
    geo_open = load_json(ws_open.artifacts / "proxy" / "simroom" / "geometry.json")
    assert {g["layer"] for g in geo_open} <= {"objects", "floor"}
    # rollouts sharded over two child processes (the dual-T4 kernel path), then a resumed run that
    # seeds the finished rollouts from the first workspace and renders only the missing one
    rcfg = {"fps": 2, "duration_s": 1.0, "image_w": 32, "image_h": 24, "renderer": "cpu", "modes": ["rgb", "seg"]}
    ro = stages.run("rollouts", "simroom", {**rcfg, "n_rollouts": 2, "n_gpus": 2}, ws, TimeBudget.unlimited())
    assert ro["n_rollouts"] == 2 and ro["complete"] and ro["shard_exit_codes"] == [0, 0] and ro["n_gpus"] == 2
    rdir = ws.artifacts / "rollouts" / "simroom" / "rollouts"
    assert (rdir / "r00000" / "rgb.mp4").exists() and (rdir / "r00001" / "seg.npz").exists()
    assert load_json(ws.artifacts / "rollouts" / "simroom" / "manifest.json")["status"] == "done"
    ws2 = Workspace(tmp_path / "resume")
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(ws.artifacts))
    ro2 = stages.run("rollouts", "simroom", {**rcfg, "n_rollouts": 3, "n_gpus": 1}, ws2, TimeBudget.unlimited())
    rdir2 = ws2.artifacts / "rollouts" / "simroom" / "rollouts"
    assert ro2["n_rollouts"] == 3 and ro2["complete"] and (rdir2 / "r00002" / "rgb.mp4").exists()
    assert load_json(rdir2 / "r00001" / "meta.json") == load_json(rdir / "r00001" / "meta.json")
    # jepa_features sharded the same way: each child encodes every other rollout, the parent
    # writes norm.json over all of them
    jf = stages.run(
        "jepa_features", "simroom", {"encoder": "tiny", "clip_len": 4, "n_gpus": 2}, ws2, TimeBudget.unlimited()
    )
    lat = ws2.artifacts / "jepa_features" / "simroom" / "latents"
    assert jf["complete"] and jf["n_rollouts"] == 3 and jf["shard_exit_codes"] == [0, 0] and jf["finite"]
    assert sorted(p.name for p in lat.glob("*.npz")) == ["r00000.npz", "r00001.npz", "r00002.npz"]
    assert (
        load_json(lat / "norm.json")["n_rollouts"] == 3
        and jf["latent_dim"] == load_npz(lat / "r00000.npz")["z"].shape[-1]
    )
    # a run with no budget left encodes nothing and reports partial
    jf2 = stages.run(
        "jepa_features",
        "simroom",
        {"encoder": "tiny", "clip_len": 4, "n_gpus": 1},
        Workspace(tmp_path / "nb"),
        TimeBudget(deadline=0.0),
    )
    assert jf2["encoded"] == 0 and not jf2["complete"]


def test_render_kernel_rejects_oversized_title_before_writing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="50 characters"):
        render_kernel("jepa_plan_eval", "mipnerf360_room", user="tester", suffix="-clean-20261109", out_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_render_kernel_accepts_exactly_50_character_title(tmp_path: Path) -> None:
    base = kernel_slug("jepa_plan_eval", "mipnerf360_room")
    suffix = "-" + "x" * (49 - len(base))
    folder = render_kernel("jepa_plan_eval", "mipnerf360_room", user="tester", suffix=suffix, out_root=tmp_path)
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    assert len(metadata["title"]) == 50
    assert metadata["id"] == "tester/" + metadata["title"]


def test_render_kernel_metadata(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    folder = render_kernel("recon", "mipnerf360_room", timeout_s=1234, overrides=["max_steps=10"], out_root=tmp_path)
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert (
        meta["id"] == "tester/world2-recon-mipnerf360-room"
        and meta["machine_shape"] == "NvidiaTeslaT4"
        and meta["kernel_type"] == "script"
    )
    assert (
        meta["kernel_sources"] == ["tester/world2-capture-mipnerf360-room"]
        and "tester/world2-src" in meta["dataset_sources"]
    )
    script = (folder / "run.py").read_text()
    assert 'STAGE = "recon"' in script and "TIMEOUT_S = 1234" in script and "max_steps=10" in script
    # a re-run under a new id mounts the re-run upstream kernels and the unchanged ones by their plain ids
    f2 = render_kernel(
        "jepa_plan_eval", "simroom", suffix="-v5", upstream_suffix="jepa_features=-v5,jepa_train=-v5", out_root=tmp_path
    )
    m2 = json.loads((f2 / "kernel-metadata.json").read_text())
    assert m2["id"] == "tester/world2-jepa-plan-eval-simroom-v5" and m2["kernel_sources"] == [
        "tester/world2-proxy-simroom",
        "tester/world2-rollouts-simroom",
        "tester/world2-jepa-features-simroom-v5",
        "tester/world2-jepa-train-simroom-v5",
    ]
    compile(script, "run.py", "exec")
    # every GPU kernel builds a gsplat wheel its torch/CUDA tag lacks; the smoke kernel refreshes the cache
    assert 'build_missing_wheel_to=None if STAGE == "smoke" else "/kaggle/working/wheels"' in script
    assert (
        stage_kaggle_config("fetch_data")["accelerator"] is None
        and kernel_slug("jepa_train", "simroom") == "world2-jepa-train-simroom"
    )


@pytest.mark.slow
def test_gsplat_csrc_status_reports_import_failure(tmp_path: Path) -> None:
    from world2.kaggle.bootstrap import cuda_tag, find_gsplat_wheel, gsplat_csrc_status

    ok, info = gsplat_csrc_status()  # no gsplat in the CPU dev env: the status names the error
    assert not ok and ("gsplat" in info or "No module" in info)
    assert cuda_tag() == "cpu" or cuda_tag().startswith("cu")
    # wheels are filed per CUDA tag; a legacy root wheel is the fallback
    name = "gsplat-1.5.3-cp313-cp313-linux_x86_64.whl"
    (tmp_path / name).write_bytes(b"")
    assert find_gsplat_wheel(tmp_path, "cu130") == tmp_path / name
    (tmp_path / "cu130").mkdir()
    (tmp_path / "cu130" / name).write_bytes(b"")
    assert find_gsplat_wheel(tmp_path, "cu130") == tmp_path / "cu130" / name
    assert (
        find_gsplat_wheel(tmp_path, "cu128") == tmp_path / name and find_gsplat_wheel(tmp_path / "x", "cu128") is None
    )


def test_time_budget() -> None:
    b = TimeBudget.from_timeout(100.0, margin_s=20 * 60)
    assert 0 < b.remaining() <= 10.5  # margin capped at 90% of the timeout
    assert not TimeBudget.unlimited().should_stop() and np.isinf(TimeBudget.unlimited().remaining())


def test_resolve_model_prefers_local_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from world2.common.paths import resolve_model
    from world2.kaggle.bootstrap import kaggle_env

    mid = "facebook/sam2.1-hiera-small"
    assert resolve_model(mid, root=tmp_path / "missing") == mid
    snap = tmp_path / "mount" / "hf" / mid
    snap.mkdir(parents=True)
    (snap / "sam2.1_hiera_small.pt").write_bytes(b"x")
    assert resolve_model(mid, root=tmp_path / "mount") == str(snap)
    # the flat dataset may also keep the artifacts layout (<...>/models/hf/<id>)
    nested = tmp_path / "nested" / "fetch_models" / "models" / "hf" / "facebook" / "vjepa2-vitl-fpc64-256"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}")
    assert resolve_model("facebook/vjepa2-vitl-fpc64-256", root=tmp_path / "nested") == str(nested)
    monkeypatch.setenv("WORLD2_MODELS_DIR", str(tmp_path / "mount"))
    assert resolve_model(mid) == str(snap)
    # kaggle_env only points HF_HOME / TORCH_HOME at caches that exist on the mount
    for k in ("HF_HOME", "TORCH_HOME", "MENAGERIE_CACHE_DIR", "WORLD2_MODELS_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("world2.kaggle.bootstrap.kaggle_mount", lambda slug: tmp_path / "mount")
    env = kaggle_env()
    assert env["WORLD2_MODELS_DIR"] == str(tmp_path / "mount") and "HF_HOME" not in env and "TORCH_HOME" not in env


def test_render_kernel_pins_dataset_versions(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A pinned dataset is listed as ``<user>/<slug>/<version>`` (the Kaggle CLI's form), the others as
    ``<user>/<slug>``; ``--pin`` parses numbers and ``current``, and ``current`` falls back to unpinned
    when the version cannot be read."""
    from world2.kaggle import cli as kcli

    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    folder = render_kernel("recon", "mipnerf360_room", out_root=tmp_path, pins={"world2-wheels": 8})
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert "tester/world2-wheels/8" in meta["dataset_sources"] and "tester/world2-src" in meta["dataset_sources"]
    assert not any(
        s.startswith("tester/world2-wheels/") and s != "tester/world2-wheels/8" for s in meta["dataset_sources"]
    )
    assert kcli.parse_pins(["world2-wheels=8", "world2-models=current"]) == {
        "world2-wheels": 8,
        "world2-models": "current",
    }
    with pytest.raises(SystemExit):
        kcli.parse_pins(["world2-wheels"])
    monkeypatch.setattr(kcli, "dataset_current_version", lambda ref: 12 if ref.endswith("world2-models") else None)
    refs = kcli.dataset_source_refs(
        "tester", ["world2-src", "world2-models", "world2-data"], {"world2-models": "current", "world2-data": "current"}
    )
    assert refs == ["tester/world2-src", "tester/world2-models/12", "tester/world2-data"]
    assert stage_kaggle_config("recon")["dataset_versions"] == {}  # nothing pinned by default


def test_report_sources_versions_and_summary_tables(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The eval report records where each stage came from (kernel slug from the mount path, manifest commit /
    status, the kernel version passed by the push) and renders the scoreboard, the planning protocol with its
    ablation columns and the refiner LPIPS table from the metrics alone."""
    from world2.eval.report import collect, kernel_of, to_markdown, write_report

    scene = "simroom"
    art = tmp_path / "ws" / "artifacts"
    metrics = {
        "recon": {"psnr": 31.87, "ssim": 0.9375, "n_gaussians": 600000, "steps": 7000, "n_views": 8},
        "proxy": {
            "n_objects": 67,
            "n_dynamic": 9,
            "mask_agreement_median": 0.528,
            "mask_agreement_before": 0.288,
            "mask_agreement": 0.515,
            "sim_sanity": {"ok": True, "max_penetration": 1.06e-4, "max_speed": 2.7e-3},
        },
        "name_objects": {"n_objects": 67, "n_named": 24, "classes": {"sofa": 6, "shelf": 5}},
        "jepa_plan_eval": {
            "critic": {"auroc_mean": 0.877, "auroc_shuffle": 1.0, "auroc_reverse": 1.0, "auroc_wrong_actions": 0.63},
            "held_out": {
                "trained_split": "window",
                "window": {"improvement_at_h4": 0.381},
                "rollout": {"improvement_at_h4": 0.402},
            },
            "planning": {
                "success_rate": 1.0,
                "n_goals": 20,
                "astar_success_rate": 1.0,
                "localization": "deadreckon",
                "yaw_source": "command",
                "reloc": {"every": 5},
                "backoff_after": 3,
                "image": [256, 192],
                "mean_closest": 0.438,
                "mean_start_dist": 1.588,
                "mean_drift_m": 0.072,
                "mean_drift_deg": 0.25,
                "total_relocs": 47,
                "total_backoffs": 7,
                "total_replans": 29,
                "total_blocked_moves": 52,
                "blocked_head": {"auroc": 0.475},
            },
            "planning_gt": {"success_rate": 0.95, "n_goals": 20, "localization": "gt", "total_blocked_moves": 75},
        },
        "refiner_eval": {
            "lpips_refined": 0.364,
            "lpips_refined_nocfg": 0.365,
            "lpips_proxy": 0.792,
            "lpips_vae_roundtrip": 0.044,
            "psnr_refined": 15.1,
            "psnr_proxy": 7.8,
            "ssim_refined": 0.42,
            "ssim_proxy": 0.34,
            "wins": 30,
            "wins_nocfg": 30,
            "n_clips": 30,
            "infer_s_per_clip": 12.9,
            "peak_gb": 4.42,
            "frames": 17,
            "width": 256,
            "height": 192,
            "gate": "pass: lpips_alex(refined, target) 0.3640 vs lpips_alex(proxy, target) 0.7920 over 30 clips",
        },
    }
    for stage, m in metrics.items():
        d = art / stage / scene
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(m))
        write_manifest(d, stage, scene, "done", {}, [], m)
    rep = collect(art, scene, versions={"jepa_plan_eval": 1, "recon": "1"})
    assert set(rep["stages"]) == set(metrics)
    assert rep["sources"]["recon"]["version"] == "1" and rep["sources"]["jepa_plan_eval"]["version"] == 1
    assert (
        rep["sources"]["proxy"]["status"] == "done" and rep["sources"]["proxy"]["commit"] and rep["generated"]["commit"]
    )
    assert "version" not in rep["sources"]["proxy"]
    md = to_markdown(rep)
    for needle in (
        "## Sources",
        "## Scoreboard",
        "## Planning protocol and ablations (M4)",
        "| headline | true pose |",
        "**20 / 20** dead-reckoned",
        "re-localisation every 5 steps",
        "| success | 20 / 20 | 19 / 20 |",
        "## Refiner (M5)",
        "refined (nocfg)",
        "| LPIPS | 0.364 | 0.365 | 0.792 | 0.044 |",
        "24 of 67 (sofa 6, shelf 5)",
        "### jepa_plan_eval",
    ):
        assert needle in md, needle
    # the mounted-kernel slug is read from Kaggle's mount layout; a pulled local folder has none
    assert kernel_of("/kaggle/input/notebooks/u/world2-recon-mipnerf360-room/artifacts/recon/x/metrics.json") == (
        "u/world2-recon-mipnerf360-room"
    )
    assert (
        kernel_of("/kaggle/input/datasets/u/world2-artifacts-recon/recon/x/metrics.json") == "u/world2-artifacts-recon"
    )
    assert kernel_of(str(art / "recon" / scene / "metrics.json")) is None
    out = write_report(art, scene, tmp_path / "eval", versions={"recon": 1})
    assert (tmp_path / "eval" / "report.md").exists() and out["sources"]["recon"]["version"] == 1
    # an eval kernel for a scene without refiner kernels mounts only the stages named with --upstream
    monkeypatch.setenv("WORLD2_KAGGLE_USER", "tester")
    f = render_kernel(
        "eval",
        "mipnerf360_garden",
        suffix="-final",
        upstream_suffix="jepa_plan_eval=-v8",
        out_root=tmp_path,
        upstream=["recon", "proxy", "name_objects", "jepa_plan_eval"],
    )
    meta = json.loads((f / "kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == [
        "tester/world2-recon-mipnerf360-garden",
        "tester/world2-proxy-mipnerf360-garden",
        "tester/world2-name-objects-mipnerf360-garden",
        "tester/world2-jepa-plan-eval-mipnerf360-garden-v8",
    ]
    full = render_kernel("eval", "mipnerf360_room", out_root=tmp_path)
    assert (
        "tester/world2-refiner-eval-mipnerf360-room"
        in json.loads((full / "kernel-metadata.json").read_text())["kernel_sources"]
    )
