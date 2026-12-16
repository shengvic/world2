"""The campaign must never use a completed rollout or a new prefix as fresh evidence."""

from pathlib import Path

import numpy as np
import pytest

from world2.common.camera import Camera, save_cameras
from world2.common.io import load_json, save_json, save_npz, write_image


@pytest.mark.slow
def test_one_uninterrupted_run_plus_separate_resume_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_resume import compare

    cap = tmp_path / "inputs" / "capture" / "simroom"
    cams = [Camera.look_at(f"c{i}", [2, i / 10, 1], [0, 0, 0], 16, 12) for i in range(9)]
    save_cameras(cap / "cameras.json", cams)
    for cam in cams:
        write_image(cap / "frames" / "images" / (cam.name + ".png"), np.full((12, 16, 3), 0.4))
    save_npz(cap / "points.npz", xyz=np.random.default_rng(0).uniform(-0.3, 0.3, (120, 3)), rgb=np.full((120, 3), 0.4))
    save_json(cap / "manifest.json", {"status": "done", "commit": "test"})
    monkeypatch.setenv("WORLD2_INPUT_ROOTS", str(tmp_path / "inputs"))
    ws = tmp_path / "primary"
    audit = tmp_path / "audit"
    result = compare(ws, audit, scene="simroom", steps=4, interrupt=2, smoke=True)
    assert result["resume"]["interrupted_step"] == 2
    assert result["resume"]["full_steps"] == result["resume"]["resumed_steps"] == result["resume"]["noop_steps"] == 4
    assert result["same_eval_cameras_and_configs"]
    assert result["steps_all"] == 4
    assert len(result["shared_prefix_sha256_verified"]) == 64
    assert max(result["paired_psnr_differences_db"].values()) < 0.001
    assert result["restore_state_reports"]["resume-a"]["exact"] is None  # no CUDA claim
    assert load_json(ws / "artifacts/recon/simroom/manifest.json")["status"] == "done"
    with pytest.raises(ValueError, match="fresh"):
        compare(ws, tmp_path / "retry", scene="simroom", steps=4, interrupt=2, smoke=True)


def test_workload_refuses_incomplete_or_stale_modalities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_workload import inspect_workload
    from world2.common.io import write_mp4

    directory = tmp_path / "r00000"
    meta = dict(fps=12, w=32, h=16, n_frames=3, modes=["seg", "depth", "rgb", "proxy"])
    save_json(directory / "render_meta.json", meta)
    for video in ["rgb", "proxy"]:
        write_mp4(directory / (video + ".mp4"), np.full((3, 16, 32, 3), 0.4), 12)
    save_npz(directory / "seg.npz", seg=np.zeros((3, 16, 32), np.int16))
    save_npz(directory / "depth.npz", depth=np.zeros((3, 16, 32), np.float16))
    assert inspect_workload(tmp_path, 1, (3, 16, 32)) == [meta]
    with pytest.raises(ValueError, match="rollout"):
        inspect_workload(tmp_path, 2, (3, 16, 32))
    save_npz(directory / "seg.npz", seg=np.zeros((2, 16, 32), np.int16))
    with pytest.raises(ValueError, match="seg"):
        inspect_workload(tmp_path, 1, (3, 16, 32))
    save_npz(directory / "seg.npz", seg=np.zeros((3, 16, 32), np.int16))
    write_mp4(directory / "proxy.mp4", np.full((2, 16, 32, 3), 0.4), 12)
    with pytest.raises(ValueError, match="proxy"):
        inspect_workload(tmp_path, 1, (3, 16, 32))


def test_private_dag_never_mounts_learning_rollouts_for_throughput(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_campaign import metadata

    config = metadata("owner", "check", "frozen")
    assert set(config) == {"build", "budget", "learn", "names", "report"}
    for role, m in config.items():
        assert m["is_private"] == "true"
        assert m["machine_shape"] == ("NvidiaTeslaT4" if role in {"build", "budget", "learn"} else "")
        assert m["enable_gpu"] == ("true" if m["machine_shape"] else "false")
        assert "owner/frozen/1" in m["dataset_sources"]
        assert all(s.rsplit("/", 1)[1].isdigit() for s in m["dataset_sources"])
    assert not config["build"]["kernel_sources"]
    assert config["budget"]["kernel_sources"] == config["learn"]["kernel_sources"] == [config["build"]["id"]]
    assert set(config["report"]["kernel_sources"]) == {config[k]["id"] for k in ["build", "names", "learn"]}


def test_capture_preflight_filters_warnings_and_does_not_round_the_fraction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_campaign import validate_capture

    m = {
        "status": "done",
        "stage": "capture",
        "scene": "living_room",
        "commit": "revision",
        "config": {"preflight": "enforce", "min_registered_frac": 0.9},
    }
    metrics = dict(
        n_frames=610, registered=549, registered_frac=0.9, n_clips=2, crop_unsuitable=False, preflight_status="warn"
    )
    names = [
        "format",
        "projection",
        "orientation",
        "frame_count",
        "sharpness",
        "exposure",
        "overlap",
        "parallax",
        "loop",
        "join",
    ]
    passed = [{"name": name, "status": "pass"} for name in names]
    warn = {
        "schema": "world2.preflight/1",
        "status": "warn",
        "checks": [*passed, {"name": "soft_run", "status": "warn"}],
        "soft_runs": [{"seconds": length} for length in [2.7, 2.1, 2.1, 2.1, 3.6, 2.1, 5.7]],
    }
    validate_capture(m, metrics, warn, "revision")
    with pytest.raises(ValueError, match="registration"):
        validate_capture(m, dict(metrics, registered=548), warn, "revision")
    with pytest.raises(ValueError, match="warning"):
        validate_capture(m, metrics, {"status": "warn", "checks": [{"status": "warn", "name": "overlap"}]}, "revision")
    with pytest.raises(ValueError, match="source"):
        validate_capture(m, metrics, warn, "new revision")
    with pytest.raises(ValueError, match="warning"):
        validate_capture(m, metrics, dict(warn, checks=warn["checks"][1:]), "revision")
    with pytest.raises(ValueError, match="warning"):
        validate_capture(m, metrics, dict(warn, checks=[*warn["checks"], passed[0]]), "revision")
    with pytest.raises(ValueError, match="warning"):
        validate_capture(m, metrics, dict(warn, soft_runs=[{"seconds": 14.0}]), "revision")
    with pytest.raises(ValueError, match="registration"):
        validate_capture(m, dict(metrics, registered_frac=1.0), warn, "revision")


def test_phone_colour_guard_rejects_unbaked_bands_under_a_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import torch

    from experiments.phone_colour import validate_bake
    from world2.recon.gaussians import GaussianSet

    gs = GaussianSet.from_points(np.ones((3, 3)), np.ones((3, 3)), sh_degree=3)
    gs.shN[:, 0, :] = 0.2
    t = np.array([[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    proxy = gs.aligned_to_world(t)
    proxy.object_ids = torch.ones(3, dtype=torch.int64)
    validate_bake(gs, proxy, t)
    proxy.shN = gs.shN.clone()
    with pytest.raises(ValueError, match="shN"):
        validate_bake(gs, proxy, t)


def test_private_package_retains_media_rights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.phone_campaign import package_metadata

    metadata = package_metadata("operator", "world2-lr-fixture")
    assert metadata["id"] == "operator/world2-lr-fixture"
    assert metadata["licenses"] == [{"name": "other"}]
    assert "Private" in metadata["description"] and "All rights reserved" in metadata["description"]
    assert "Apache-2.0" not in metadata["description"]
    assert "No public licence is granted" in metadata["description"]
