"""Real-photo re-localisation (S4 §6.7): the planar pose helpers, the three arms on SimRoom views rendered by the CPU
stand-in (the "real" image is the render at the reference, so both controls have a known answer), the `reloc_real`
stage on a SimRoom workspace, the report section and the two logged S4 gates reading `real-reloc.json`."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from world2.capture.synthetic import SimRoom, SimRoomSpec, make_simroom, write_simroom
from world2.common.budget import TimeBudget
from world2.common.camera import Camera
from world2.common.io import load_json, save_json
from world2.common.paths import Workspace
from world2.common.se3 import matrix_to_pose, quat_from_yaw, quat_to_rotmat, transform_points
from world2.eval import acceptance_report as ar
from world2.eval import relocalize_real as rr
from world2.eval import report as rp
from world2.eval.gates import Gate, load_register
from world2.eval.relocalize_real import RealRelocConfig
from world2.kaggle.artifacts import write_manifest
from world2.proxy.program import Pose, SceneProgram
from world2.recon.dataset import ColmapDataset
from world2.recon.gaussians import GaussianSet
from world2.recon.train import ReconConfig
from world2.render.backend import SplatRenderer
from world2.stages import load_stage_config, run

ROOT = Path(__file__).resolve().parents[1]
W, H = 64, 48
SPEC = SimRoomSpec(spacing=0.5, image_w=W, image_h=H, n_ring=8, n_corner=0)  # coarse splat: fast CPU renders
STAGE_SPEC = SimRoomSpec(spacing=0.5, image_w=W, image_h=H, n_ring=16, n_corner=0)  # val split: ring_00, ring_08
ARMS = ("real", "control_rendered", "control_no_offset")
ARM_KEYS = {"median_position_m", "worst_position_m", "median_rotation_deg", "worst_rotation_deg", "per_frame"}
ROW_KEYS = {"name", "position_m", "rotation_deg", "start_position_m", "start_rotation_deg", "n_renders"}
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".mov"}
SENTENCE = "Reference poses are COLMAP's; the start is the reference moved 0.10–0.25 m and 5–12° in the plane."
CLEAN = {"commit": "abc123", "when": "2026-11-26T00:00:00+00:00", "dirty": False}


class CachedRender:
    """The CPU stand-in's RGB at a camera, memoised by pose and intrinsics: arms that ask for the same pose (the real
    and rendered arms here see the same image from the same start) share the render."""

    def __init__(self, gs: GaussianSet, renderer: SplatRenderer) -> None:
        self.gs, self.renderer = gs, renderer
        self.cache: dict[tuple[Any, ...], np.ndarray] = {}

    def __call__(self, cam: Camera) -> np.ndarray:
        key = (cam.R.tobytes(), cam.t.tobytes(), cam.w, cam.h, cam.fx, cam.fy, cam.cx, cam.cy)
        if key not in self.cache:
            self.cache[key] = np.asarray(self.renderer.render(self.gs, cam).rgb, dtype=np.float32)
        return self.cache[key]


@pytest.fixture(scope="module")
def room() -> SimRoom:
    return make_simroom(SPEC)


@pytest.fixture(scope="module")
def render(room: SimRoom, renderer: SplatRenderer) -> CachedRender:
    return CachedRender(room.gaussians, renderer)


@pytest.fixture(scope="module")
def sim_frames(room: SimRoom, render: CachedRender) -> list[tuple[str, np.ndarray, Camera]]:
    """Three ring views; the "real" image is the render at the reference pose."""
    return [(room.cameras[i].name, render(room.cameras[i]), room.cameras[i]) for i in (0, 3, 6)]


@pytest.fixture(scope="module")
def sim_run(sim_frames: list[tuple[str, np.ndarray, Camera]], render: CachedRender) -> dict[str, Any]:
    return rr.run_real_reloc(sim_frames, render, RealRelocConfig(min_frames=3))


def _rolled(cam: Camera, angle: float) -> Camera:
    """``cam`` turned about its own optical axis (the forward axis and the centre stay)."""
    c, s = math.cos(angle), math.sin(angle)
    rc = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return cam.with_pose(rc @ cam.R, rc @ cam.t)


def _same_camera(a: Camera, b: Camera, tol: float) -> None:
    assert (a.name, a.w, a.h, a.fx, a.fy, a.cx, a.cy) == (b.name, b.w, b.h, b.fx, b.fy, b.cx, b.cy)
    np.testing.assert_allclose(a.R, b.R, rtol=0, atol=tol)
    np.testing.assert_allclose(a.t, b.t, rtol=0, atol=tol)


# --- planar pose helpers ------------------------------------------------------------------------------------------


def test_planar_roundtrip_keeps_height_pitch_roll() -> None:
    level = Camera.look_at("level", (1.0, -0.5, 1.2), (3.0, 0.5, 1.2), W, H)
    pitched = Camera.look_at("pitched", (0.3, 0.2, 1.5), (-1.0, 2.0, 0.4), W, H)
    rolled = _rolled(pitched, 0.3)
    assert abs(pitched.forward[2]) > 0.2  # the axis points down at the floor
    assert abs(rolled.R[0][2]) > 0.05  # the right axis leaves the horizontal: rolled
    for cam in (level, pitched, rolled):
        p = rr.planar_pose(cam)
        np.testing.assert_allclose(p[:2], cam.position[:2], rtol=0, atol=1e-12)
        _same_camera(rr.pose_from_planar(p, cam), cam, 1e-9)
        target = p + np.array([0.2, -0.15, 0.7])
        moved = rr.pose_from_planar(target, cam)
        np.testing.assert_allclose(rr.planar_pose(moved), target, rtol=0, atol=1e-9)
        assert moved.position[2] == pytest.approx(cam.position[2], abs=1e-9)  # height
        assert moved.forward[2] == pytest.approx(cam.forward[2], abs=1e-9)  # axis-to-floor angle (pitch)
        assert moved.R[0][2] == pytest.approx(cam.R[0][2], abs=1e-9)  # roll
        assert (moved.w, moved.h, moved.fx, moved.cx) == (cam.w, cam.h, cam.fx, cam.cx)


def test_start_offsets_in_range_and_seeded() -> None:
    cfg = RealRelocConfig()
    off = rr.start_offsets(200, cfg)
    assert off.shape == (200, 3)
    dist = np.hypot(off[:, 0], off[:, 1])
    assert dist.min() >= 0.10 - 1e-12 and dist.max() <= 0.25 + 1e-12
    yaw = np.degrees(np.abs(off[:, 2]))
    assert yaw.min() >= 5.0 - 1e-9 and yaw.max() <= 12.0 + 1e-9
    assert (off[:, 2] > 0).any() and (off[:, 2] < 0).any()
    np.testing.assert_array_equal(rr.start_offsets(200, cfg), off)
    assert not np.array_equal(rr.start_offsets(200, RealRelocConfig(seed=1)), off)


def test_planar_error_wraps_yaw() -> None:
    m, deg = rr.planar_error(np.array([1.0, 2.0, math.radians(179.0)]), np.array([1.0, 2.0, math.radians(-179.0)]))
    assert m == pytest.approx(0.0, abs=1e-12) and deg == pytest.approx(2.0, abs=1e-9)
    m, deg = rr.planar_error(np.array([0.3, 0.4, 0.0]), np.zeros(3))
    assert m == pytest.approx(0.5) and deg == pytest.approx(0.0, abs=1e-12)


# --- the three arms -----------------------------------------------------------------------------------------------


def test_control_rendered_recovers_offset(sim_run: dict[str, Any]) -> None:
    arm = sim_run["arms"]["control_rendered"]
    assert arm["median_position_m"] <= 0.1, arm
    assert arm["median_rotation_deg"] <= 5.0, arm
    starts = [r["start_position_m"] for r in arm["per_frame"]]
    assert min(starts) >= 0.10 - 1e-9  # every frame started off the reference


def test_control_no_offset_within_one_step(sim_run: dict[str, Any]) -> None:
    arm = sim_run["arms"]["control_no_offset"]
    assert all(r["start_position_m"] == 0.0 and r["start_rotation_deg"] == 0.0 for r in arm["per_frame"])
    assert arm["within_one_step_share"] == 1.0


def test_output_schema_and_too_few_frames(
    sim_run: dict[str, Any], sim_frames: list[tuple[str, np.ndarray, Camera]]
) -> None:
    assert sim_run["schema"] == "world2.real-reloc/1"
    assert sim_run["status"] == "ok" and sim_run["n_frames"] == 3
    assert sim_run["frames"] == [name for name, _, _ in sim_frames]
    assert {"seed", "offset_m", "offset_deg", "min_frames", "fine", "fine_xy_m", "fine_yaw_deg", "gain_offset"} <= set(
        sim_run["config"]
    )
    assert sim_run["config"]["reloc"]["xy_m"] == 0.3 and sim_run["config"]["reloc_fine"]["xy_m"] == 0.1
    assert isinstance(sim_run["seconds"], float)
    assert set(sim_run["arms"]) == set(ARMS)
    for name in ARMS:
        arm = sim_run["arms"][name]
        assert set(arm) >= ARM_KEYS, name
        assert len(arm["per_frame"]) == 3 and all(set(r) >= ROW_KEYS for r in arm["per_frame"]), name
        assert arm["worst_position_m"] >= arm["median_position_m"]
        assert all(r["n_renders"] > 60 for r in arm["per_frame"])  # the coarse search and the finer pass
    assert "within_one_step_share" in sim_run["arms"]["control_no_offset"]
    assert sim_run["median_position_m"] == sim_run["arms"]["real"]["median_position_m"]
    assert sim_run["median_rotation_deg"] == sim_run["arms"]["real"]["median_rotation_deg"]

    def no_render(cam: Camera) -> np.ndarray:
        raise AssertionError("no arm runs on too few frames")

    nine = (sim_frames * 3)[:9]
    few = rr.run_real_reloc(nine, no_render, RealRelocConfig())
    assert few["status"] == "too_few_frames" and few["n_frames"] == 9
    assert few["median_position_m"] is None and few["median_rotation_deg"] is None
    assert few["schema"] == "world2.real-reloc/1" and few["arms"] == {}


def test_gain_offset_applies_to_every_arm(
    sim_run: dict[str, Any],
    sim_frames: list[tuple[str, np.ndarray, Camera]],
    render: CachedRender,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    fit = rr.fit_gain_offset

    def counting(observed: np.ndarray, target: np.ndarray) -> np.ndarray:
        calls.append(1)
        return fit(observed, target)

    monkeypatch.setattr(rr, "fit_gain_offset", counting)
    scaled = [(n, img.astype(np.float64) * 0.8 + 10.0, cam) for n, img, cam in sim_frames]
    out = rr.run_real_reloc(scaled, render, RealRelocConfig(min_frames=3, gain_offset=True))
    assert len(calls) == len(ARMS) * len(sim_frames)
    for name in ARMS:
        for a, b in zip(out["arms"][name]["per_frame"], sim_run["arms"][name]["per_frame"], strict=True):
            assert a["position_m"] == pytest.approx(b["position_m"], abs=1e-6), name
            assert a["rotation_deg"] == pytest.approx(b["rotation_deg"], abs=1e-6), name


# --- the stage ----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stage_ws(
    tmp_path_factory: pytest.TempPathFactory,
    renderer: SplatRenderer,
    proxy_artifact: Callable[[Path, Any, GaussianSet, str], Path],
) -> Workspace:
    """A capture (frames, cameras.json, meta.json) and a proxy (scene_program.json, splats.pt) of SimRoom."""
    root = tmp_path_factory.mktemp("reloc_real")
    room = make_simroom(STAGE_SPEC)
    ws = Workspace(root)
    cap = ws.stage_dir("capture", "simroom")
    write_simroom(room, cap, renderer)
    write_manifest(cap, "capture", "simroom", "done", {}, [])
    proxy_artifact(root, room.program, room.gaussians, "simroom")
    return ws


@pytest.fixture(scope="module")
def stage_out(stage_ws: Workspace) -> tuple[dict[str, Any], Path]:
    cfg = load_stage_config("reloc_real", "simroom", ["min_frames=2", "fine=false", "renderer=cpu"])
    metrics = run("reloc_real", "simroom", cfg, stage_ws, TimeBudget())
    return metrics, stage_ws.stage_dir("reloc_real", "simroom", create=False)


def test_holdout_is_recon_val_split(stage_ws: Workspace, stage_out: tuple[dict[str, Any], Path]) -> None:
    cap = stage_ws.stage_dir("capture", "simroom", create=False)
    rcfg = load_stage_config("recon", "simroom")
    cfg = ReconConfig(**{k: v for k, v in rcfg.items() if k in ReconConfig.model_fields})
    images = cap / "frames" / "images"
    kw: dict[str, Any] = {"downscale": cfg.downscale, "max_image_side": cfg.max_image_side}
    val = [c.name for c in ColmapDataset(cap / "cameras.json", images, "val", **kw).cameras]
    train = [c.name for c in ColmapDataset(cap / "cameras.json", images, "train", **kw).cameras]
    out = load_json(stage_out[1] / "real-reloc.json")
    assert out["frames"] == val and len(val) == 2
    assert not set(out["frames"]) & set(train)


def test_stage_reloc_real_on_simroom(stage_out: tuple[dict[str, Any], Path]) -> None:
    metrics, d = stage_out
    out = load_json(d / "real-reloc.json")
    assert out["schema"] == "world2.real-reloc/1" and out["status"] == "ok"
    assert out["scene"] == "simroom" and out["renderer"] == "cpu" and out["n_frames"] == 2
    assert set(out["arms"]) == set(ARMS) and out["config"]["reloc_fine"] is None
    manifest = load_json(d / "manifest.json")
    assert manifest["status"] == "done"
    for key in ("median_position_m", "median_rotation_deg", "n_frames", "seconds"):
        assert isinstance(manifest["metrics"][key], (int, float)), key
    assert manifest["metrics"]["median_position_m"] == out["median_position_m"] == metrics["median_position_m"]
    controls = manifest["diagnostics"]["controls"]
    assert set(controls) == {"control_rendered", "control_no_offset"}
    assert "within_one_step_share" in controls["control_no_offset"]
    assert not [p for p in d.rglob("*") if p.suffix.lower() in MEDIA_SUFFIXES]


def test_stage_names_the_clip_of_each_frame(tmp_path: Path, stage_ws: Workspace) -> None:
    """A capture whose meta.json has `clips` (an own capture of several clips) gives each row its clip."""
    import shutil

    ws = Workspace(tmp_path)
    for stage in ("capture", "proxy"):
        shutil.copytree(stage_ws.stage_dir(stage, "simroom", create=False), ws.stage_dir(stage, "simroom"),
                        dirs_exist_ok=True)  # fmt: skip
    meta_path = ws.stage_dir("capture", "simroom") / "frames" / "meta.json"
    meta = load_json(meta_path)
    meta["clips"] = [{"name": "IMG_0001.MOV", "names": ["ring_00"]}, {"name": "IMG_0002.MOV", "names": ["ring_08"]}]
    save_json(meta_path, meta)
    cfg = load_stage_config("reloc_real", "simroom", ["min_frames=3", "renderer=cpu"])
    run("reloc_real", "simroom", cfg, ws, TimeBudget())
    out = load_json(ws.stage_dir("reloc_real", "simroom", create=False) / "real-reloc.json")
    assert out["status"] == "too_few_frames" and out["arms"] == {}  # 2 held-out frames < 3: the stage is done
    assert out["clips"] == {"ring_00": "IMG_0001.MOV", "ring_08": "IMG_0002.MOV"}
    manifest = load_json(ws.stage_dir("reloc_real", "simroom", create=False) / "manifest.json")
    assert manifest["status"] == "done" and "median_position_m" not in manifest["metrics"]


def _planar_transform(yaw_deg: float, x: float, y: float) -> np.ndarray:
    """world ← recon: a turn of ``yaw_deg`` about z, then a shift (x, y) in the floor plane (z-up, floor at z = 0)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rotmat(quat_from_yaw(math.radians(yaw_deg)))
    T[:2, 3] = (x, y)
    return T


def _moved_program(program: SceneProgram, T: np.ndarray) -> SceneProgram:
    """``program`` moved by ``T``: floor polygon, walls, object and robot poses; ``world_T_recon`` becomes
    ``T · world_T_recon``."""

    def xy(p: list[float]) -> list[float]:
        return [float(v) for v in transform_points(T, np.array([p[0], p[1], 0.0]))[:2]]

    def pose(p: Pose) -> Pose:
        pos, quat = matrix_to_pose(T @ p.matrix())
        return Pose(pos=pos.tolist(), quat=quat.tolist())

    room = program.room.model_copy(
        update={
            "floor_polygon": [xy(p) for p in program.room.floor_polygon],
            "walls": [w.model_copy(update={"p0": xy(w.p0), "p1": xy(w.p1)}) for w in program.room.walls],
        }
    )
    return program.copy_with(
        world_T_recon=(T @ np.asarray(program.world_T_recon)).tolist(),
        room=room,
        objects=[o.model_copy(update={"pose": pose(o.pose)}) for o in program.objects],
        robots=[r.model_copy(update={"pose": pose(r.pose)}) for r in program.robots],
    )


def test_stage_moves_the_reference_poses_to_the_world_frame(
    tmp_path: Path, stage_ws: Workspace, proxy_artifact: Callable[[Path, Any, GaussianSet, str], Path]
) -> None:
    """The proxy's splat and program moved by a non-identity world_T_recon (a turn about z and a shift in the plane);
    the capture's cameras.json stays in the recon frame. The stage moves each reference pose by world_T_recon, so the
    photo matches the render at its reference (no-offset control at 0) and the rendered control finds its start."""
    import shutil

    ws = Workspace(tmp_path)
    shutil.copytree(stage_ws.stage_dir("capture", "simroom", create=False), ws.stage_dir("capture", "simroom"),
                    dirs_exist_ok=True)  # fmt: skip
    prox = stage_ws.stage_dir("proxy", "simroom", create=False)
    program = SceneProgram.load(prox / "scene_program.json")
    assert np.allclose(program.world_T_recon, np.eye(4))  # SimRoom's proxy: the recon frame is the world frame
    T = _planar_transform(35.0, 0.7, -0.4)
    proxy_artifact(tmp_path, _moved_program(program, T), GaussianSet.load_pt(prox / "splats.pt").transformed(T),
                   "simroom")  # fmt: skip
    assert not np.allclose(SceneProgram.load(ws.stage_dir("proxy", "simroom") / "scene_program.json").world_T_recon,
                           np.eye(4))  # fmt: skip
    cfg = load_stage_config("reloc_real", "simroom", ["min_frames=2", "renderer=cpu"])  # fine search on (default)
    run("reloc_real", "simroom", cfg, ws, TimeBudget())
    out = load_json(ws.stage_dir("reloc_real", "simroom", create=False) / "real-reloc.json")
    assert out["status"] == "ok" and out["n_frames"] == 2
    rendered, no_offset = out["arms"]["control_rendered"], out["arms"]["control_no_offset"]
    assert rendered["median_position_m"] <= 0.1, rendered
    assert rendered["median_rotation_deg"] <= 5.0, rendered
    assert no_offset["median_position_m"] == pytest.approx(0.0, abs=1e-6), no_offset
    assert no_offset["median_rotation_deg"] == pytest.approx(0.0, abs=1e-6), no_offset


def test_reloc_real_is_an_accelerator_stage() -> None:
    assert "reloc_real" in rp.accelerator_stages(ROOT / "configs")
    assert "reloc_real" in rp.STAGES and rp.STAGES.index("reloc_real") == rp.STAGES.index("jepa_plan_eval") + 1
    kcfg = yaml.safe_load((ROOT / "configs" / "kaggle" / "reloc_real.yaml").read_text())
    assert kcfg["upstream"] == ["proxy"] and kcfg["accelerator"] == "NvidiaTeslaT4"


# --- the report ---------------------------------------------------------------------------------------------------


def test_report_section_reads_the_file(stage_ws: Workspace, stage_out: tuple[dict[str, Any], Path]) -> None:
    rep = rp.collect(stage_ws.artifacts, "simroom")
    rr_ = rep["real_reloc"]
    assert rr_["status"] == "ok" and rr_["n_frames"] == 2
    assert set(rr_["arms"]) == set(ARMS)
    assert set(rr_["arms"]["real"]) == set(rp.REAL_RELOC_KEYS)
    written = load_json(stage_out[1] / "real-reloc.json")
    assert rr_["within_one_step_share"] == written["arms"]["control_no_offset"]["within_one_step_share"]
    page = rp.to_markdown(rep)
    assert "## Real-photo re-localisation" in page and SENTENCE in page
    for name in ARMS:
        assert f"| {name} |" in page


def test_report_without_the_stage_has_no_real_reloc_section(tmp_path: Path) -> None:
    """No `real_reloc` key and no page section; the GPU-hours block lists the stage as not found, as it does every
    accelerator stage outside the scene's chain. One accelerator stage with seconds (recon) is written so the page
    has a GPU-hours block at all: an empty artifacts folder gives none."""
    ws = Workspace(tmp_path)
    write_manifest(ws.stage_dir("recon", "simroom"), "recon", "simroom", "done", {}, [], metrics={"seconds": 3600.0})
    rep = rp.collect(ws.artifacts, "simroom")
    assert "real_reloc" not in rep
    page = rp.to_markdown(rep)
    assert "Real-photo re-localisation" not in page
    assert rp.real_reloc_section(rep) == [] and rp.real_reloc_section({"real_reloc": None}) == []
    hours = rep["gpu_hours"]
    assert "reloc_real" in hours["not_found"] and "reloc_real" not in hours["per_stage"]
    assert hours["per_stage"] == {"recon": pytest.approx(1.0)}
    prefix = "Not found (listed, not counted): "
    listed = [ln.removeprefix(prefix).rstrip(".").split(", ") for ln in page.splitlines() if ln.startswith(prefix)]
    assert len(listed) == 1 and "reloc_real" in listed[0]


# --- the two logged gates -----------------------------------------------------------------------------------------


def _committed(*ids: str) -> list[Gate]:
    by_id = {g.id: g for g in load_register(ROOT / "configs" / "gates.yaml")}
    return [by_id[i] for i in ids]


def _gate_report(tmp_path: Path, value: dict[str, Any]) -> dict[str, Any]:
    ev = tmp_path / "ev"
    save_json(ev / "reloc_real" / "den" / "real-reloc.json", {"schema": "world2.real-reloc/1", **value})
    path = tmp_path / "den.yaml"
    path.write_text(yaml.safe_dump({
        "scene": "den", "kind": "real", "stages": ["capture", "recon", "proxy", "reloc_real", "eval"],
        "synthetic": "simroom",
        "sources": {"real_reloc": {"path": "reloc_real/den/real-reloc.json", "base": "evidence"}},
    }, sort_keys=False))  # fmt: skip
    sim = tmp_path / "simroom.yaml"
    sim.write_text(yaml.safe_dump({"scene": "simroom", "kind": "synthetic", "stages": ["proxy"],
                                   "synthetic": None, "sources": {}}))  # fmt: skip
    context = ar.Context(evidence_root=ev, repo_root=tmp_path, attestations=[], attestations_path="a.yaml")
    gates = _committed("S4.real_reloc_position", "S4.real_reloc_rotation")
    return ar.build_report(gates, [], ar.load_evidence_map(path), context, reference=ar.load_evidence_map(sim),
                           generated=CLEAN)  # fmt: skip


@pytest.mark.parametrize(
    ("position", "rotation", "status"), [(0.08, 4.0, "pass"), (0.12, 6.0, "fail"), (None, None, "pending")]
)
def test_real_reloc_gates_read_the_file(
    tmp_path: Path, position: float | None, rotation: float | None, status: str
) -> None:
    report = _gate_report(tmp_path, {"median_position_m": position, "median_rotation_deg": rotation})
    got = {g["id"]: g["status"] for g in report["gates"]}
    assert got == {"S4.real_reloc_position": status, "S4.real_reloc_rotation": status}


# --- the time budget: stop between frames, partial record, resume ----------------------------------------------------


class StopAfter(TimeBudget):
    """A budget whose ``should_stop`` answers no ``n`` times, then yes."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.left = n

    def should_stop(self) -> bool:
        self.left -= 1
        return self.left < 0


def _without_seconds(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k != "seconds"}


def _stopped_run(
    sim_frames: list[tuple[str, np.ndarray, Camera]], render: CachedRender, k: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The three frames with a budget that lets ``k`` frames run; returns the record and the checkpoint the
    ``on_frame`` callback was given last (through JSON, as the stage writes and reads it)."""
    import json

    saved: dict[str, Any] = {}

    def on_frame(done: dict[str, Any]) -> None:
        saved.clear()
        saved.update(json.loads(json.dumps(done)))

    out = rr.run_real_reloc(
        sim_frames, render, RealRelocConfig(min_frames=3), should_stop=StopAfter(k).should_stop, on_frame=on_frame
    )
    return out, saved


def test_budget_stop_gives_a_partial_record(
    sim_run: dict[str, Any], sim_frames: list[tuple[str, np.ndarray, Camera]], render: CachedRender
) -> None:
    out, saved = _stopped_run(sim_frames, render, 1)
    assert out["schema"] == "world2.real-reloc/1" and out["status"] == "partial"
    assert out["n_frames"] == 3 and out["n_done"] == 1 and out["frames"] == sim_run["frames"]
    assert out["median_position_m"] is None and out["median_rotation_deg"] is None  # the gates read pending
    assert out["arms"] == {}
    measured = out["partial_arms"]  # what was measured, under another key
    assert set(measured) == set(ARMS)
    for name in ARMS:
        assert [r["name"] for r in measured[name]["per_frame"]] == [sim_run["frames"][0]], name
        assert measured[name]["per_frame"][0] == sim_run["arms"][name]["per_frame"][0], name
    assert sorted(saved) == ["0"] and saved["0"]["name"] == sim_run["frames"][0]


def test_resume_gives_the_uninterrupted_record(
    sim_run: dict[str, Any], sim_frames: list[tuple[str, np.ndarray, Camera]], render: CachedRender
) -> None:
    _, saved = _stopped_run(sim_frames, render, 1)
    calls: list[int] = []

    def counting(cam: Camera) -> np.ndarray:
        calls.append(1)
        return render(cam)

    done = rr.run_real_reloc(sim_frames, counting, RealRelocConfig(min_frames=3), done=saved)
    assert _without_seconds(done) == _without_seconds(sim_run)
    first = sum(r["n_renders"] for arm in ARMS for r in sim_run["arms"][arm]["per_frame"][:1])
    every = sum(r["n_renders"] for arm in ARMS for r in sim_run["arms"][arm]["per_frame"])
    assert len(calls) == every - first + 2  # the frame done before is not searched again (one reference render each)
    # a checkpoint of other frames is not used
    other = {"0": {**saved["0"], "name": "not_this_frame"}}
    again = rr.run_real_reloc(sim_frames, render, RealRelocConfig(min_frames=3), done=other)
    assert _without_seconds(again) == _without_seconds(sim_run)


def test_a_complete_record_reads_as_before(sim_run: dict[str, Any]) -> None:
    """The keys of a complete record are those it had before the budget (``n_done`` is the one addition)."""
    before = {"schema", "status", "n_frames", "frames", "config", "arms", "median_position_m",
              "median_rotation_deg", "seconds"}  # fmt: skip
    assert set(sim_run) == before | {"n_done"} and sim_run["n_done"] == sim_run["n_frames"]
    assert sim_run["status"] == "ok" and "partial_arms" not in sim_run


def test_a_partial_record_reads_pending_and_the_page_says_so(
    tmp_path: Path, sim_frames: list[tuple[str, np.ndarray, Camera]], render: CachedRender
) -> None:
    out, _ = _stopped_run(sim_frames, render, 2)
    report = _gate_report(tmp_path, {k: v for k, v in out.items() if k != "schema"})
    got = {g["id"]: g["status"] for g in report["gates"]}
    assert got == {"S4.real_reloc_position": "pending", "S4.real_reloc_rotation": "pending"}
    ws = Workspace(tmp_path / "ws")
    save_json(ws.stage_dir("reloc_real", "den") / "real-reloc.json", out)
    write_manifest(ws.stage_dir("reloc_real", "den"), "reloc_real", "den", "partial", {}, [])
    rep = rp.collect(ws.artifacts, "den")
    assert rep["real_reloc"]["status"] == "partial" and rep["real_reloc"]["n_done"] == 2
    section = "\n".join(rp.real_reloc_section(rep))
    assert "Status: partial" in section and "2 of 3 held-out frames" in section and "no arm ran" not in section


def test_stage_stops_on_the_budget_and_resumes(
    tmp_path: Path, stage_ws: Workspace, stage_out: tuple[dict[str, Any], Path]
) -> None:
    """The stage asks the budget before each frame: stopped after one of two frames, the manifest reads `partial`
    and the record has no median; a second run in the same workspace resumes from the checkpoint and writes the
    record of the uninterrupted run (`stage_out`, same settings)."""
    import shutil

    ws = Workspace(tmp_path)
    for stage in ("capture", "proxy"):
        shutil.copytree(stage_ws.stage_dir(stage, "simroom", create=False), ws.stage_dir(stage, "simroom"),
                        dirs_exist_ok=True)  # fmt: skip
    cfg = load_stage_config("reloc_real", "simroom", ["min_frames=2", "fine=false", "renderer=cpu"])
    d = ws.stage_dir("reloc_real", "simroom")
    run("reloc_real", "simroom", cfg, ws, StopAfter(1))
    first = load_json(d / "real-reloc.json")
    assert first["status"] == "partial" and first["n_done"] == 1 and first["median_position_m"] is None
    manifest = load_json(d / "manifest.json")
    assert manifest["status"] == "partial" and "median_position_m" not in manifest["metrics"]
    assert (d / "real-reloc.progress.json").is_file()
    run("reloc_real", "simroom", cfg, ws, TimeBudget())
    second = load_json(d / "real-reloc.json")
    assert _without_seconds(second) == _without_seconds(load_json(stage_out[1] / "real-reloc.json"))
    assert load_json(d / "manifest.json")["status"] == "done"
    # a checkpoint made with other settings is not used
    other = load_stage_config("reloc_real", "simroom", ["min_frames=2", "fine=false", "renderer=cpu", "seed=1"])
    run("reloc_real", "simroom", other, ws, StopAfter(0))
    assert load_json(d / "real-reloc.json")["n_done"] == 0
