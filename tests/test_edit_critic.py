"""The critic on paired possible and impossible edits (S3 Task 6; S3-R7, S3-R8, S3-A11).

One small baseline run (3 slots: floating, embedded, ghost) is made per module; the resume and recompute tests
copy it. The predictor is an untrained, seeded one: the tests pin the protocol, not the AUROC value.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from world2.cli import app
from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, save_json, save_npz, save_torch
from world2.eval import edit_critic as ec
from world2.eval.jepa_metrics import critic_metrics
from world2.jepa.critic import auroc, bootstrap_auroc
from world2.jepa.encoder import TinyEncoder
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
from world2.jepa.train import load_predictor
from world2.proxy.edit import placement_report
from world2.proxy.program import SceneProgram
from world2.recon.gaussians import GaussianSet
from world2.render.backend import CpuSplatRenderer
from world2.sim.world import SettleReport

ROLLOUT_CFG: dict[str, Any] = {
    "fps": 8,
    "duration_s": 3.0,
    "image_w": 48,
    "image_h": 36,
    "fov_x_deg": 70.0,
    "cameras": ["follow"],
    "seed": 0,
}
RANKED = [7, 6, 7]  # slot 0 floating box, slot 1 embedded bin, slot 2 ghost box
CTX, HOR = 2, 2
runner = CliRunner()


@dataclass
class Env:
    program: SceneProgram
    splats: GaussianSet
    renderer: CpuSplatRenderer
    model: ActionConditionedPredictor
    ck: dict[str, Any]
    encoder: TinyEncoder
    cfg: dict[str, Any]
    pred: Path
    base: Path
    summary: dict[str, Any]

    def run(self, out: Path, budget: TimeBudget | None = None, **over: Any) -> dict[str, Any]:
        cfg = {**self.cfg, **over}
        same = cfg["predictor_path"] == self.pred
        model, ck = (self.model, self.ck) if same else load_predictor(cfg["predictor_path"])
        return ec.run_pairs(
            self.program, self.splats, self.renderer, model, ck, self.encoder, ROLLOUT_CFG, out, cfg,
            budget or TimeBudget.unlimited(),
        )  # fmt: skip


def _save_predictor(path: Path, seed: int) -> None:
    torch.manual_seed(seed)
    model = ActionConditionedPredictor(PredictorConfig())
    prov = {"context": CTX, "horizon": HOR}
    save_torch(
        path,
        {
            "state_dict": model.state_dict(),
            "cfg": PredictorConfig().model_dump(),
            "train_cfg": prov,
            "split_provenance": prov,
            "norm": None,
        },
    )


@pytest.fixture(scope="module")
def env(
    tmp_path_factory: pytest.TempPathFactory,
    edit_room: tuple[Any, SceneProgram, GaussianSet],
    renderer: CpuSplatRenderer,
) -> Env:
    root = tmp_path_factory.mktemp("critic")
    _, program, splats = edit_room
    pred = root / "predictor.pt"
    _save_predictor(pred, 0)
    model, ck = load_predictor(pred)
    enc = TinyEncoder()
    cfg = {
        "critic_pairs": 3,
        "critic_max_tries": 9,
        "settle_s": 0.5,
        "settle_gate_m": 0.02,
        "fps": 8,
        "image_w": 48,
        "image_h": 36,
        "clip_len": 16,
        "scan": {"ranked": RANKED},
        "predictor_path": pred,
        "encoder_config": {"encoder": "tiny"},
        "device": "cpu",
    }
    base = root / "base"
    e = Env(program, splats, renderer, model, ck, enc, cfg, pred, base, {})
    e.summary = e.run(base)
    return e


def _settle(penetration: float) -> SettleReport:
    return SettleReport(seconds=0.5, max_penetration=penetration, max_speed=0.0, moved={})


def _copy(env: Env, tmp_path: Path) -> Path:
    out = tmp_path / "critic"
    shutil.copytree(env.base, out)
    return out


def _valid(d: Path) -> list[dict[str, Any]]:
    return [r for r in (load_json(p) for p in sorted(d.glob("*/pair.json"))) if r["valid"]]


def _pair_bytes(d: Path) -> dict[str, bytes]:
    return {p.parent.name: p.read_bytes() for p in sorted(d.glob("*/pair.json"))}


@dataclass
class Spy:
    encoded: list[str]  # pair dir names, one per encoded clip
    scored: list[int]  # start steps, one per scored clip


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Iterator[Spy]:
    import world2.jepa.features as features

    s = Spy([], [])
    enc, score = features.encode_rollout, ec.score_clip

    def encode(encoder: Any, rollout_dir: Path, *a: Any, **k: Any) -> dict[str, np.ndarray]:
        s.encoded.append(Path(rollout_dir).parent.name)
        return enc(encoder, rollout_dir, *a, **k)

    def scored(*a: Any, **k: Any) -> float:
        s.scored.append(int(a[3]))
        return score(*a, **k)

    monkeypatch.setattr(features, "encode_rollout", encode)
    monkeypatch.setattr(ec, "score_clip", scored)
    yield s


# ---- protocol units --------------------------------------------------------------------------------------------


def test_auroc_direction_pinned() -> None:
    pos, neg = [0.1, 0.2, 0.3], [0.5, 0.6, 0.7]
    assert auroc(np.array(pos), np.array(neg)) == 1.0  # impossible scores higher: separated = 1.0
    b = bootstrap_auroc(pos, neg, n=200, seed=0)
    assert b == {"auroc": 1.0, "lo": 1.0, "hi": 1.0, "n_pos": 3, "n_neg": 3}
    r = bootstrap_auroc(neg, pos, n=200, seed=0)
    assert r["auroc"] == 0.0 and r["hi"] == 0.0
    mixed = bootstrap_auroc([0.1, 0.5, 0.3, 0.7], [0.2, 0.6, 0.4, 0.2], n=300, seed=1)
    assert mixed == bootstrap_auroc([0.1, 0.5, 0.3, 0.7], [0.2, 0.6, 0.4, 0.2], n=300, seed=1)
    assert mixed["lo"] <= mixed["auroc"] <= mixed["hi"]
    assert bootstrap_auroc([], [0.5]) == {"auroc": None, "lo": None, "hi": None, "n_pos": 0, "n_neg": 1}
    assert auroc(np.array([0.5] * 3), np.array([0.5] * 3)) == 0.5  # identical scores: no separation
    tie = bootstrap_auroc([0.5] * 3, [0.5] * 3, n=200, seed=0)
    assert tie["lo"] <= 0.5 <= tie["hi"]
    s = ec.summarise([])
    assert s["threshold"] is None and s["threshold_status"] == ec.THRESHOLD_STATUS and s["a11_met"] is False


def test_bootstrap_auroc_pairing_is_stated_not_inferred_from_equal_lengths() -> None:
    """``paired=True`` resamples by pair index; unpaired lists, equal in length or not, are resampled each on its
    own; ``paired=True`` with lists of unequal length is refused."""
    pos, neg = [0.1, 0.5, 0.3, 0.7, 0.2], [0.2, 0.6, 0.4, 0.2, 0.9]
    p, q = np.asarray(pos), np.asarray(neg)

    def interval(paired: bool, seed: int) -> tuple[float, float]:
        rng, stats = np.random.default_rng(seed), []
        for _ in range(300):
            if paired:
                k = rng.integers(0, p.size, size=p.size)
                stats.append(auroc(p[k], q[k]))
            else:
                stats.append(auroc(p[rng.integers(0, p.size, size=p.size)], q[rng.integers(0, q.size, size=q.size)]))
        return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))

    for seed in (0, 1):
        joint = bootstrap_auroc(pos, neg, n=300, seed=seed, paired=True)
        apart = bootstrap_auroc(pos, neg, n=300, seed=seed)
        assert (joint["lo"], joint["hi"]) == interval(True, seed)
        assert (apart["lo"], apart["hi"]) == interval(False, seed)
        assert (apart["lo"], apart["hi"]) != (joint["lo"], joint["hi"])  # equal lengths, still resampled apart
        assert joint["auroc"] == apart["auroc"] == auroc(p, q)
    with pytest.raises(ValueError, match="paired"):
        bootstrap_auroc([0.1, 0.2], [0.3], paired=True)
    with pytest.raises(ValueError, match="paired"):
        bootstrap_auroc([], [0.3], paired=True)
    assert bootstrap_auroc([], [], paired=True) == {"auroc": None, "lo": None, "hi": None, "n_pos": 0, "n_neg": 0}
    assert bootstrap_auroc([0.1, 0.2], [0.3], n=50)["n_neg"] == 1  # unpaired, unequal: still allowed


def _row(i: int, cls: str, sha: str | None = None, valid: bool = True) -> dict[str, Any]:
    clip = None if sha is None else {side: {"rgb.mp4": f"{sha}-{side}"} for side in ec.SIDES}
    return {
        "valid": valid,
        "cls": cls,
        "index": i,
        "clip_sha256": clip,
        "e_possible": 0.1 + 0.01 * i,
        "e_impossible": 0.3 + 0.013 * ((i * 7) % 11),
    }


def _rows(n: int, repeats: int) -> list[dict[str, Any]]:
    """``n`` valid rows over the three classes; the last ``repeats`` repeat the clips of the first ones."""
    rows = [_row(i, ec.IMPOSSIBLE_CLASSES[i % 3], f"sha{i}") for i in range(n - repeats)]
    rows += [_row(n - repeats + j, rows[j]["cls"], f"sha{j}") for j in range(repeats)]
    return rows


def test_summarise_counts_distinct_pairs() -> None:
    rows = _rows(22, 2)
    s = ec.summarise(rows)
    assert (s["n_pairs_valid"], s["n_pairs_distinct"], s["a11_met"], s["a11_status"]) == (22, 20, True, "met")
    assert sum(s["distinct_per_class"].values()) == 20 and set(s["distinct_per_class"]) == set(ec.IMPOSSIBLE_CLASSES)
    assert s["auroc_distinct"]["overall"]["n_pos"] == 20 and s["auroc"]["overall"]["n_pos"] == 22
    s = ec.summarise(_rows(21, 2))
    assert (s["n_pairs_valid"], s["n_pairs_distinct"], s["a11_met"]) == (21, 19, False)
    assert s["a11_status"] == "S3-A11 not met"
    assert s["valid_per_class"] == {c: sum(1 for r in _rows(21, 2) if r["cls"] == c) for c in ec.IMPOSSIBLE_CLASSES}


def test_summarise_auroc_unchanged_and_distinct_in_row_order() -> None:
    rows = _rows(22, 2)
    s = ec.summarise(rows)
    assert s["auroc"]["overall"] == bootstrap_auroc(
        [r["e_possible"] for r in rows], [r["e_impossible"] for r in rows], paired=True
    )
    keep = ec.distinct_valid(rows)
    assert keep == rows[:20]
    assert s["auroc_distinct"]["overall"] == bootstrap_auroc(
        [r["e_possible"] for r in keep], [r["e_impossible"] for r in keep], paired=True
    )


def test_distinct_valid_rules() -> None:
    a, b = _row(0, "ghost", "x"), _row(1, "ghost", "y")
    dup = {**_row(2, "ghost", "x"), "e_possible": 9.0}
    bare1, bare2 = _row(3, "ghost"), _row(4, "ghost")
    bad = _row(5, "ghost", "x", valid=False)
    assert ec.distinct_valid([a, b, dup, bare1, bare2, bad]) == [a, b, bare1, bare2]
    assert ec.distinct_valid([dup, a]) == [dup]  # the first occurrence in row order is kept
    assert ec.summarise([bare1, bare2])["n_pairs_distinct"] == 2


def test_pair_records_in_run_order(tmp_path: Path) -> None:
    for i in (104, 8, 10, 9):
        save_json(tmp_path / f"{i:02d}" / "pair.json", {"index": i})
    save_json(tmp_path / "11" / "pair.json", {"pair_id": "no-index"})  # no index: the folder name
    got = [p.parent.name for p in ec._pair_records(tmp_path)]
    assert got == ["08", "09", "10", "11", "104"]
    assert sorted(p.parent.name for p in tmp_path.glob("*/pair.json")) != got


@pytest.mark.slow  # the first user of the module-scoped `env` pays its baseline run (about 4 s)
def test_pairs_balanced_and_deterministic(env: Env) -> None:
    slots = ec.pair_specs(24, 72, [2, 3, 4, 6, 7])
    assert len(slots) == 24 and all(len(t) == 3 for t in slots)
    first = [t[0] for t in slots]
    assert {c: sum(1 for p in first if p.cls == c) for c in ec.IMPOSSIBLE_CLASSES} == dict.fromkeys(
        ec.IMPOSSIBLE_CLASSES, 8
    )
    flat = [p for t in slots for p in t]
    assert len({p.pair_id for p in flat}) == len({p.seed for p in flat}) == len({p.index for p in flat}) == 72
    assert slots == ec.pair_specs(24, 72, [2, 3, 4, 6, 7])
    assert slots[1][2].pair_id == "05-1-6-49-embedded"  # R2-fix: try k of slot s takes object (s + k) mod n
    assert ec.pair_objects(env.program, {"ranked": [7, 6, 4, 3]}, k=2) == [7, 6]
    assert ec.pair_objects(env.program, None, counts={2: 600, 3: 10, 7: 501}, min_gaussians=500) == [2, 7]
    a, b = (ec.make_pair(env.program, 7, 3, "floating") for _ in range(2))
    assert a is not None and b is not None
    assert (a.possible.sha(), a.impossible_sim.sha()) == (b.possible.sha(), b.impossible_sim.sha())


@pytest.mark.slow
def test_possible_place_is_clean_and_held(env: Env) -> None:
    for oid, cls in ((7, "floating"), (6, "embedded"), (4, "ghost")):
        pp = ec.make_pair(env.program, oid, 0, cls)
        assert pp is not None
        old, new = env.program.object_by_id(oid), pp.possible.object_by_id(oid)
        assert placement_report(pp.possible, [oid])["possible"]
        assert new.pose.pos[2] == old.pose.pos[2] and new.pose.quat == old.pose.quat
        assert np.hypot(new.pose.pos[0] - old.pose.pos[0], new.pose.pos[1] - old.pose.pos[1]) >= 0.5 - 1e-9
        for p in (pp.possible, pp.impossible_sim, pp.impossible_render):
            assert p.object_by_id(oid).mobility == "static"
        assert ec.settle_report(pp.possible, 0.5).max_penetration <= 0.02


@pytest.mark.slow
def test_floating_and_embedded_geometry(env: Env) -> None:
    for seed in range(3):
        fl = ec.make_pair(env.program, 7, seed, "floating")
        assert fl is not None and fl.impossible_sim.sha() == fl.impossible_render.sha()
        a, b = fl.possible.object_by_id(7).pose.pos, fl.impossible_sim.object_by_id(7).pose.pos
        assert a[:2] == b[:2] and 0.3 <= b[2] - a[2] <= 0.6
        em = ec.make_pair(env.program, 6, seed, "embedded")
        assert em is not None and em.impossible_sim.sha() == em.impossible_render.sha()
        obj = em.impossible_sim.object_by_id(6)
        p0, n, thickness = ec.nearest_wall(em.possible, np.asarray(em.possible.object_by_id(6).pose.pos[:2]))
        T = obj.pose.matrix()
        half = np.asarray(obj.bbox_size(), dtype=np.float64) / 2
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=np.float64)
        corners = (signs * half) @ T[:3, :3].T + T[:3, 3]
        depth = float(np.max(thickness / 2 - (corners[:, :2] - p0) @ n))  # past the inner face
        n3 = np.array([n[0], n[1], 0.0])
        extent = float(np.sum(np.abs(T[:3, :3].T @ n3) * half))
        assert depth == pytest.approx(extent, abs=0.02)
        assert not placement_report(em.impossible_sim, [6])["possible"]


@pytest.mark.slow
def test_ghost_programs_and_shas(env: Env) -> None:
    pp = ec.make_pair(env.program, 7, 2, "ghost")
    assert pp is not None
    assert pp.impossible_render.sha() == pp.possible.sha()
    sim = pp.impossible_sim.object_by_id(7)
    assert sim.pose.model_dump() == env.program.object_by_id(7).pose.model_dump() and sim.mobility == "static"
    assert pp.impossible_sim.sha() != pp.possible.sha()
    ghost = next(r for r in _valid(env.base) if r["cls"] == "ghost")
    assert ghost["render_program_sha"]["possible"] == ghost["render_program_sha"]["impossible"]
    assert ghost["sim_program_sha"]["possible"] != ghost["sim_program_sha"]["impossible"]
    for r in _valid(env.base):
        assert r["predictor_sha256"] and r["encoder_config_sha256"] and r["seed"] is not None
        assert set(r["clip_sha256"]) == {"possible", "impossible"}
        assert not any(isinstance(v, str) and "/" in v for v in r.values())  # no paths in a record


@pytest.mark.slow
def test_pair_clips_share_the_spec_seed(env: Env) -> None:
    """Final review M9: both clips of a pair come from one drive plan on the pair's seed (``s + k * n_slots``), so
    the same route seed holds by construction; each saved clip records it as ``route_seed``."""
    for r in _valid(env.base):
        d = env.base / f"{r['index']:02d}"
        seeds = {load_json(d / side / "meta.json")["route_seed"] for side in ec.SIDES}
        assert seeds == {r["seed"]} and r["seed"] == r["slot"]  # try 0 of each baseline slot


@pytest.mark.slow
def test_ghost_crossing_inside_window(env: Env) -> None:
    ghost = next(r for r in _valid(env.base) if r["cls"] == "ghost")
    w0, w1 = ghost["window_frames"]
    assert ghost["crossing_frames"] and any(w0 <= f < w1 for f in ghost["crossing_frames"])
    pp = ec.make_pair(env.program, 7, 2, "ghost")
    assert pp is not None
    ok = _settle(0.0)
    assert ec.pair_valid(pp, ok, np.array([5]), (0, 8)) == (True, None)
    assert ec.pair_valid(pp, ok, np.array([12]), (0, 8)) == (False, "window")
    assert ec.pair_valid(pp, ok, np.array([], dtype=np.int64), (0, 8)) == (False, "no_crossing")
    assert ec.pair_valid(pp, _settle(0.05), np.array([5]), (0, 8)) == (False, "settle")
    assert ec.choose_window(12, 4, 2, np.array([20, 21, 22])) == 8
    assert ec.choose_window(12, 4, 2, None) == 0
    with pytest.raises(ValueError):
        ec.choose_window(3, 4, 2, None)


@pytest.mark.slow
def test_invalid_pair_resampled_and_counted(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = ec.settle_report
    calls: list[int] = []

    def settle(program: SceneProgram, settle_s: float) -> Any:
        calls.append(1)
        return _settle(0.05) if len(calls) == 1 else real(program, settle_s)

    monkeypatch.setattr(ec, "settle_report", settle)
    out = tmp_path / "c"
    s = env.run(out, critic_pairs=1, critic_max_tries=3)
    rows = load_json(out / "energies.json")
    assert [r["reason"] for r in rows] == ["settle", None]
    assert s["tries_per_class"]["floating"] == 2 and s["valid_per_class"]["floating"] == 1
    assert s["n_pairs_valid"] == 1 and s["a11_met"] is False
    bad = load_json(out / "00" / "pair.json")
    assert bad["clip_sha256"] is None and not (out / "00" / "possible").exists()
    assert rows[1]["seed"] == 1  # try 1 of slot 0 uses seed 0 + 1 * n_slots


@pytest.mark.slow
def test_score_clip_matches_critic_metrics_window(env: Env, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(8, 16, 64)).astype(np.float16)
    a = rng.uniform(-1, 1, size=(8, 2)).astype(np.float32)
    norm = {"mean": rng.normal(size=64).tolist(), "std": rng.uniform(0.5, 2.0, size=64).tolist()}
    save_npz(tmp_path / "clip.npz", z=z, action=a)
    ref = critic_metrics(env.model, tmp_path, modes=("shuffle",), context=max(1, CTX // 2), window=CTX + HOR, norm=norm)
    assert ec.score_clip(env.model, z, a, 0, CTX, HOR, norm) == pytest.approx(ref["energy_real"], abs=1e-6)
    assert ec.score_clip(env.model, z, a, 4, CTX, HOR, None) != ec.score_clip(env.model, z, a, 0, CTX, HOR, None)
    with pytest.raises(ValueError):
        ec.score_clip(env.model, z, a, 5, CTX, HOR, None)


@pytest.mark.slow
def test_objects_source_recorded(env: Env) -> None:
    """Fix B: the pair objects name their source exactly: ``ranked_file``, ``scan`` or ``fallback``."""
    counts = {2: 600, 3: 10, 7: 501}
    src = {"critic_min_gaussians": 500}
    rf = ec.choose_objects(env.program, {**src, "scan": {"ranked": [6, 7]}, "objects_source": "ranked_file",
                                         "scan_sha256": "ab" * 32}, counts)  # fmt: skip
    assert rf == {"objects_source": "ranked_file", "objects": [6, 7], "scan_sha256": "ab" * 32, "not_placeable": []}
    assert ec.choose_objects(env.program, {**src, "scan": {"ranked": [6]}}, counts) == {
        "objects_source": "scan",
        "objects": [6],
        "not_placeable": [],
    }
    for scan in (None, {"ranked": []}):  # a scan without a ranked list falls back
        assert ec.choose_objects(env.program, {**src, "scan": scan, "objects_source": "scan"}, counts) == {
            "objects_source": "fallback",
            "objects": [2, 7],
            "not_placeable": [],
        }
    with pytest.raises(ValueError, match="objects_source"):
        ec.choose_objects(env.program, {**src, "scan": {"ranked": [6]}, "objects_source": "other"}, counts)


def test_rollout_config_mismatch_raises() -> None:
    rc = ec.pair_rollout_config(ROLLOUT_CFG, {"fps": 8, "settle_s": 0.5})
    assert (rc.fps, rc.camera, rc.image_w, rc.image_h, rc.n_frames, rc.settle_s) == (8, "follow", 48, 36, 24, 0.5)
    with pytest.raises(ValueError, match="follow"):
        ec.pair_rollout_config({**ROLLOUT_CFG, "cameras": ["orbit"]}, {})
    for key, v in (("fps", 12), ("image_w", 64), ("image_h", 48)):
        with pytest.raises(ValueError, match=key):
            ec.pair_rollout_config(ROLLOUT_CFG, {key: v})


# ---- runs ------------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_baseline_summary(env: Env) -> None:
    s = env.summary
    assert s["n_pairs_valid"] == 3 and s["valid_per_class"] == dict.fromkeys(ec.IMPOSSIBLE_CLASSES, 1)
    assert s["threshold"] is None and s["stopped"] is False and s["a11_met"] is False
    assert s["auroc"]["overall"]["n_pos"] == 3
    assert s["objects_source"] == "scan" and s["objects"] == RANKED and "scan_sha256" not in s
    assert load_json(env.base / "energies.json")[-1]["cls"] == "ghost"


@pytest.mark.slow
def test_recompute_matches_and_detects_tamper(env: Env, tmp_path: Path) -> None:
    summary, bad = ec.recompute(env.base, env.pred)
    assert bad == [] and summary["auroc"] == env.summary["auroc"]
    assert (summary["objects_source"], summary["objects"]) == ("scan", RANKED)  # carried through unchanged
    out = tmp_path / "local"
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(env.base), "--predictor", str(env.pred),
                              "--out", str(out)])  # fmt: skip
    assert res.exit_code == 0, res.output
    local = load_json(out / "recomputed.json")
    assert local["auroc"] == env.summary["auroc"] and local["objects"] == RANKED
    for target in (out, env.base / "inside"):  # --out exists, --out inside --dir
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(env.base), "--predictor", str(env.pred),
                                  "--out", str(target)])  # fmt: skip
        assert res.exit_code == 2, res.output
    assert not (env.base / "inside").exists()
    tampered = _copy(env, tmp_path)
    p = sorted(tampered.glob("*/pair.json"))
    rec = next(load_json(q) for q in p if load_json(q)["valid"])
    rec["e_possible"] += 1.0
    save_json(tampered / f"{rec['index']:02d}" / "pair.json", rec)
    _, bad = ec.recompute(tampered, env.pred)
    assert len(bad) == 1 and rec["pair_id"] in bad[0]
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(tampered), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local2")])  # fmt: skip
    assert res.exit_code == 1 and rec["pair_id"] in res.output


@pytest.mark.slow
def test_resume_skips_done_pairs(env: Env, tmp_path: Path, spy: Spy) -> None:
    out = _copy(env, tmp_path)
    energies = (out / "energies.json").read_bytes()
    s = env.run(out)
    assert spy.encoded == [] and spy.scored == []
    assert s == env.summary
    assert (out / "energies.json").read_bytes() == energies


@pytest.mark.slow
def test_resume_never_republishes_a_duplicate_critic_index(env: Env, tmp_path: Path, spy: Spy) -> None:
    """A cached pair with a valid ID but another try's index would make the new listing unreadable."""
    out = _copy(env, tmp_path)
    first, second, *_ = _valid(out)
    name = f"{first['index']:02d}"
    save_json(out / name / "pair.json", {**first, "index": second["index"]})
    env.run(out)
    assert load_json(out / "energies.json") == load_json(env.base / "energies.json")
    assert set(spy.encoded) == {name}
    summary, bad = ec.recompute(out, env.pred)
    assert not bad and summary["auroc"] == env.summary["auroc"]


@pytest.mark.slow
def test_resume_recomputes_on_changed_predictor(env: Env, tmp_path: Path, spy: Spy) -> None:
    out = _copy(env, tmp_path)
    pred = tmp_path / "other.pt"
    _save_predictor(pred, 1)
    env.run(out, predictor_path=pred)
    n = len(_valid(env.base))
    assert len(spy.scored) == 2 * n and len(set(spy.encoded)) == n
    assert {r["predictor_sha256"] for r in _valid(out)} != {r["predictor_sha256"] for r in _valid(env.base)}


@pytest.mark.slow
def test_resume_recomputes_on_changed_clip(env: Env, tmp_path: Path, spy: Spy) -> None:
    out = _copy(env, tmp_path)
    target = _valid(env.base)[0]
    name = f"{target['index']:02d}"
    with (out / name / "impossible" / "rgb.mp4").open("ab") as f:
        f.write(b"\0")
    env.run(out)
    assert set(spy.encoded) == {name} and len(spy.scored) == 2
    assert _pair_bytes(out) == _pair_bytes(env.base)  # recomputed bytes equal the uninterrupted run's


@pytest.mark.slow
def test_resume_recomputes_on_changed_rollouts_config(env: Env, tmp_path: Path, spy: Spy) -> None:
    """Whole-branch review, finding 1: a pair's clips are made from the rollouts config, so a saved pair made with
    another one (here a longer rollout) is not this run's pair. Before, the saved three-second clips were reused
    while the result named the new config."""
    out = _copy(env, tmp_path)
    longer = {**ROLLOUT_CFG, "duration_s": 4.0}
    ec.run_pairs(
        env.program, env.splats, env.renderer, env.model, env.ck, env.encoder, longer, out, env.cfg,
        TimeBudget.unlimited(),
    )  # fmt: skip
    assert spy.encoded, "the saved clips of the three-second config were reused"
    base, new = _pair_bytes(env.base), _pair_bytes(out)
    assert set(new) & set(base), "no pair was made again under a name the saved run used"
    assert all(new[k] != base[k] for k in base if k in new)


@pytest.mark.slow
@pytest.mark.parametrize("over", [{"settle_s": 0.75}, {"settle_gate_m": 0.05}, {"clip_len": 8}])
def test_resume_recomputes_on_changed_pair_settings(env: Env, tmp_path: Path, over: dict[str, Any]) -> None:
    """Whole-branch review, finding 1: the settle time, the settle gate and the clip length decide a pair too."""
    out = _copy(env, tmp_path)
    env.run(out, **over)
    base, new = _pair_bytes(env.base), _pair_bytes(out)
    assert set(new) & set(base), "no pair was made again under a name the saved run used"
    assert all(new[k] != base[k] for k in base if k in new)


@pytest.mark.slow
def test_resume_recomputes_a_pair_saved_before_the_config_binding(env: Env, tmp_path: Path, spy: Spy) -> None:
    """A ``pair.json`` written before pairs recorded their config (no ``pair_config_sha256``) says nothing about the
    config it was made with: it is made again, in the stage's own working folder."""
    out = _copy(env, tmp_path)
    target = _valid(env.base)[0]
    name = f"{target['index']:02d}"
    rec = load_json(out / name / "pair.json")
    del rec["pair_config_sha256"]
    save_json(out / name / "pair.json", rec)
    env.run(out)
    assert set(spy.encoded) == {name}
    assert _pair_bytes(out) == _pair_bytes(env.base)


@pytest.mark.slow
def test_crash_between_latents_and_scores(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ruling 2: latents without a valid pair.json are re-encoded, never reused."""
    valid = [f"{r['index']:02d}" for r in _valid(env.base)]
    assert len(valid) == 3
    out = tmp_path / "crash"
    real = ec.score_clip
    n = {"calls": 0}

    def crash(*a: Any, **k: Any) -> float:
        n["calls"] += 1
        if n["calls"] == 3:  # the first clip of the second valid pair, after its latents are written
            raise RuntimeError("crash")
        return real(*a, **k)

    monkeypatch.setattr(ec, "score_clip", crash)
    with pytest.raises(RuntimeError, match="crash"):
        env.run(out)
    assert (out / valid[1] / "possible" / "latents.npz").is_file() and not (out / valid[1] / "pair.json").exists()
    monkeypatch.setattr(ec, "score_clip", real)
    # review of the second wave, P2 2: the recompute names the pair the run stopped on, it does not leave it out
    _, bad = ec.recompute(out, env.pred)
    assert len(bad) == 1 and _valid(env.base)[1]["pair_id"] in bad[0] and "stopped" in bad[0]
    import world2.jepa.features as features

    enc = features.encode_rollout
    encoded: list[str] = []
    scored: list[int] = []

    def encode(encoder: Any, rollout_dir: Path, *a: Any, **k: Any) -> dict[str, np.ndarray]:
        encoded.append(Path(rollout_dir).parent.name)
        return enc(encoder, rollout_dir, *a, **k)

    def score(*a: Any, **k: Any) -> float:
        scored.append(1)
        return real(*a, **k)

    monkeypatch.setattr(features, "encode_rollout", encode)
    monkeypatch.setattr(ec, "score_clip", score)
    env.run(out)
    assert valid[0] not in encoded  # pair 1: neither encoded nor scored
    assert encoded.count(valid[1]) == 2 and encoded.count(valid[2]) == 2  # pairs 2 and 3 encoded
    assert len(scored) == 4  # pairs 2 and 3 scored, pair 1 not
    assert _pair_bytes(out) == _pair_bytes(env.base)


def _files(d: Path) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.mark.slow
def test_recompute_reads_only_the_pairs_of_the_last_run(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of the fix wave, P2 1: a rerun with another setting makes its pairs again and stops a slot at its
    first valid one, so a later try of the earlier run can stay on disk unvisited. The recompute reads the run's
    own list (``energies.json``), not every ``pair.json`` in the folder. Before, it counted both and read as a
    success with two valid pairs where the run reported one."""
    real = ec.settle_report
    calls: list[int] = []

    def settle(program: SceneProgram, settle_s: float) -> Any:
        calls.append(1)
        return _settle(0.03) if len(calls) == 1 else real(program, settle_s)

    monkeypatch.setattr(ec, "settle_report", settle)
    out = tmp_path / "c"
    env.run(out, critic_pairs=1, critic_max_tries=3)  # gate 0.02: try 0 fails the settle, try 1 is valid
    assert [r["valid"] for r in load_json(out / "energies.json")] == [False, True]
    calls.clear()
    s = env.run(out, critic_pairs=1, critic_max_tries=3, settle_gate_m=0.05)  # try 0 passes now; try 1 not visited
    assert (s["n_tries"], s["n_pairs_valid"]) == (1, 1)
    assert load_json(out / "01" / "pair.json")["valid"]  # the earlier run's pair is still on disk
    summary, bad = ec.recompute(out, env.pred)
    assert bad == []
    assert (summary["n_tries"], summary["n_pairs_valid"]) == (1, 1)
    assert summary["auroc"] == s["auroc"]


@pytest.mark.slow
def test_superseded_pair_is_kept_when_its_replacement_fails(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of the fix wave, P2 2: a finished pair that the current run cannot reuse is moved aside whole, never
    deleted, so a replacement that fails midway costs nothing of record. Before, its folder was removed first."""
    out = _copy(env, tmp_path)
    names = [f"{r['index']:02d}" for r in load_json(env.base / "energies.json")]
    first = names[0]
    before = {n: _files(out / n) for n in names}
    real = ec.score_clip

    def crash(*a: Any, **k: Any) -> float:
        raise RuntimeError("crash")

    monkeypatch.setattr(ec, "score_clip", crash)
    with pytest.raises(RuntimeError, match="crash"):
        env.run(out, settle_gate_m=0.05)
    kept = out / "_superseded" / "0001"
    assert _files(kept / first) == before[first]
    assert (out / first).is_dir() and not (out / first / "pair.json").exists()  # the unfinished replacement
    monkeypatch.setattr(ec, "score_clip", real)
    s = env.run(out, settle_gate_m=0.05)
    assert {n: _files(kept / n) for n in names} == before  # every earlier pair, whole, under one number
    # the unfinished try was removed; the folder holds one number and its mark
    assert sorted(p.name for p in (out / "_superseded").iterdir()) == ["0001", "SET_ASIDE"]
    summary, bad = ec.recompute(out, env.pred)
    assert bad == [] and summary["auroc"] == s["auroc"]
    assert (summary["n_tries"], summary["n_pairs_valid"]) == (s["n_tries"], s["n_pairs_valid"])
    env.run(out)  # back to the first setting: the pairs of the second run are moved aside under the next number
    assert sorted(p.name for p in (out / "_superseded").iterdir()) == ["0001", "0002", "SET_ASIDE"]
    assert _pair_bytes(out) == _pair_bytes(env.base)


@pytest.mark.slow
@pytest.mark.parametrize("duplicate", ["index", "pair_id"])
def test_recompute_refuses_duplicate_critic_tries(env: Env, tmp_path: Path, duplicate: str) -> None:
    """A copied row or the same ID in two different folders would weight one pair twice in the AUROC."""
    out = _copy(env, tmp_path)
    rows = load_json(out / "energies.json")
    extra = dict(rows[0])
    if duplicate == "pair_id":
        extra["index"] = 99
        shutil.copytree(out / f"{rows[0]['index']:02d}", out / "99")
        save_json(out / "99" / "pair.json", extra)
    save_json(out / "energies.json", [*rows, extra])
    summary, bad = ec.recompute(out, env.pred)
    assert len(bad) == 1 and "duplicate" in bad[0] and duplicate in bad[0]
    assert summary["n_tries"] == len(rows) and summary["auroc"] == env.summary["auroc"]
    dest = tmp_path / "local"
    res = runner.invoke(
        app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred), "--out", str(dest)]
    )
    assert res.exit_code == 1 and "duplicate" in res.output and not dest.exists()


@pytest.mark.slow
def test_recompute_refuses_a_listed_pair_that_is_not_the_runs_record(env: Env, tmp_path: Path) -> None:
    """The recompute names a pair of the run's list whose record is missing, or is not the one the run listed
    (another binding value), instead of scoring what it finds. A folder with no list is read as before."""
    rec = _valid(env.base)[0]
    name = f"{rec['index']:02d}"
    gone = _copy(env, tmp_path / "gone")
    (gone / name / "pair.json").unlink()
    _, bad = ec.recompute(gone, env.pred)
    assert len(bad) == 1 and rec["pair_id"] in bad[0] and "no record" in bad[0]
    other = _copy(env, tmp_path / "other")
    save_json(other / name / "pair.json", {**rec, "pair_config_sha256": "0" * 64})
    _, bad = ec.recompute(other, env.pred)
    assert len(bad) == 1 and rec["pair_id"] in bad[0] and "pair_config_sha256" in bad[0]
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(other), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 1 and rec["pair_id"] in res.output and not (tmp_path / "local").exists()
    legacy = _copy(env, tmp_path / "legacy")
    (legacy / "energies.json").unlink()
    summary, bad = ec.recompute(legacy, env.pred)
    assert bad == [] and summary["auroc"] == env.summary["auroc"]


def _strip_config(d: Path) -> None:
    """Make a critic folder the one an earlier version wrote: no record and no row names a pair config."""
    for p in d.glob("*/pair.json"):
        save_json(p, {k: v for k, v in load_json(p).items() if k != "pair_config_sha256"})
    rows = [{k: v for k, v in r.items() if k != "pair_config_sha256"} for r in load_json(d / "energies.json")]
    save_json(d / "energies.json", rows)


@pytest.mark.slow
def test_recompute_reads_a_folder_an_earlier_version_wrote(env: Env, tmp_path: Path) -> None:
    """Review of the second wave, test gap: a stored critic folder has no ``pair_config_sha256`` in its records or
    its list. It recomputes as it did, with its list and without one."""
    listed = _copy(env, tmp_path / "listed")
    _strip_config(listed)
    assert all("pair_config_sha256" not in r for r in load_json(listed / "energies.json"))
    summary, bad = ec.recompute(listed, env.pred)
    assert bad == [] and summary["auroc"] == env.summary["auroc"]
    assert (summary["n_tries"], summary["n_pairs_valid"]) == (env.summary["n_tries"], env.summary["n_pairs_valid"])
    bare = _copy(env, tmp_path / "bare")
    _strip_config(bare)
    (bare / "energies.json").unlink()
    summary, bad = ec.recompute(bare, env.pred)
    assert bad == [] and summary["auroc"] == env.summary["auroc"]


@pytest.mark.slow
def test_a_run_that_stops_before_its_first_try_lists_no_pair(env: Env, tmp_path: Path) -> None:
    """Review of the second wave, P2 1: a run whose budget is spent before its first try wrote its own
    ``objects.json`` and left the earlier run's ``energies.json``, so the recompute gave the earlier run's scores
    under the new run's objects. The list is the run's from its first write: empty until a pair is made."""
    out = _copy(env, tmp_path)
    before = _pair_bytes(out)
    s = env.run(out, budget=TimeBudget(deadline=0.0), scan={"ranked": [6, 7, 6]})
    assert s["stopped"] and s["n_tries"] == 0
    assert s["objects"] != env.summary["objects"]
    assert load_json(out / "energies.json") == []
    assert load_json(out / "objects.json")["objects"] == s["objects"]
    assert _pair_bytes(out) == before  # the earlier run's pairs stay on disk, unlisted
    summary, bad = ec.recompute(out, env.pred)
    assert bad == []
    assert (summary["n_tries"], summary["n_pairs_valid"], summary["objects"]) == (0, 0, s["objects"])


@pytest.mark.slow
def test_recompute_names_a_pair_whose_listing_the_run_did_not_finish(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spy: Spy
) -> None:
    """Review of the second wave, P2 2: a run that stops after a pair's ``pair.json`` and before the list names it
    left a finished pair the recompute did not read and did not mention. The list names a pair before the pair is
    made, so the recompute reports the stop (exit 1, nothing written); the next run reuses the pair and lists it.

    Review of the third wave: equal bytes at the end do not show the reuse (a pair made again has the same bytes),
    so the encoder is watched: the next run encodes no clip of a pair that was finished, and it does encode the
    pairs after them."""
    rows = load_json(env.base / "energies.json")
    second = rows[1]
    out = tmp_path / "c"
    real = ec.save_json

    def crash(path: Path, obj: Any, *a: Any, **k: Any) -> None:
        if Path(path).name == "energies.json" and len([r for r in obj if not r.get("pending")]) == 2:
            raise RuntimeError("crash")
        real(path, obj, *a, **k)

    monkeypatch.setattr(ec, "save_json", crash)
    with pytest.raises(RuntimeError, match="crash"):
        env.run(out)
    monkeypatch.setattr(ec, "save_json", real)
    name = f"{second['index']:02d}"
    assert (out / name / "pair.json").read_bytes() == (env.base / name / "pair.json").read_bytes()
    _, bad = ec.recompute(out, env.pred)
    assert len(bad) == 1 and second["pair_id"] in bad[0] and "stopped" in bad[0]
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 1 and second["pair_id"] in res.output and not (tmp_path / "local").exists()
    done = {f"{r['index']:02d}" for r in rows[:2]}
    later = {f"{r['index']:02d}" for r in rows[2:] if r["valid"]}
    spy.encoded.clear()
    env.run(out)
    assert later and later <= set(spy.encoded) and not done & set(spy.encoded)
    assert load_json(out / "energies.json") == rows
    summary, bad = ec.recompute(out, env.pred)
    assert bad == [] and summary["auroc"] == env.summary["auroc"]
    assert _pair_bytes(out) == _pair_bytes(env.base)


@pytest.mark.slow
def test_recompute_refuses_the_folder_of_superseded_pairs(env: Env, tmp_path: Path) -> None:
    """Review of the second wave, P3: a numbered folder under ``_superseded`` holds pairs set aside one index at a
    time, so it can hold pairs of more than one run and has no list. Read whole it would pass for a run. It is
    refused, and so is ``_superseded`` itself (exit 2)."""
    out = _copy(env, tmp_path)
    name = f"{_valid(env.base)[0]['index']:02d}"
    kept = out / "_superseded" / "0001"
    kept.mkdir(parents=True)
    shutil.copytree(out / name, kept / name)
    for root in (kept, kept.parent):
        with pytest.raises(ValueError, match="_superseded"):
            ec.recompute(root, env.pred)
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(root), "--predictor", str(env.pred),
                                  "--out", str(tmp_path / "local")])  # fmt: skip
        assert res.exit_code == 2 and not (tmp_path / "local").exists()
    summary, bad = ec.recompute(out, env.pred)  # the run's own folder reads as before, the set-aside pairs unread
    assert bad == [] and summary["n_tries"] == env.summary["n_tries"]


@pytest.mark.slow
def test_recompute_knows_the_superseded_folder_by_any_spelling(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of the third wave, P3: the refusal compared the path's last two names as written. A relative path
    from inside the numbered folder has neither name, and on a filesystem that ignores case ``_SUPERSEDED`` is the
    same folder under another spelling; both reached the set-aside pairs and read them as a run."""
    out = _copy(env, tmp_path)
    name = f"{_valid(env.base)[0]['index']:02d}"
    kept = out / "_superseded" / "0001"
    kept.mkdir(parents=True)
    shutil.copytree(out / name, kept / name)
    monkeypatch.chdir(kept)
    for root in (Path("."), Path(".."), Path("../0001")):
        with pytest.raises(ValueError, match="_superseded"):
            ec.recompute(root, env.pred)
    monkeypatch.chdir(tmp_path)
    alias = out / "_SUPERSEDED"
    if not alias.is_dir():
        pytest.skip("this filesystem tells _SUPERSEDED from _superseded: the other spelling names no folder")
    for root in (alias, alias / "0001"):
        with pytest.raises(ValueError, match="_superseded"):
            ec.recompute(root, env.pred)
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(root), "--predictor", str(env.pred),
                                  "--out", str(tmp_path / "local")])  # fmt: skip
        assert res.exit_code == 2 and not (tmp_path / "local").exists()


@pytest.mark.slow
def test_recompute_reads_a_run_kept_in_a_folder_named_superseded(env: Env, tmp_path: Path) -> None:
    """Review of the third wave, P3: the refusal took every folder directly under a ``_superseded`` for set-aside
    pairs. The critic sets pairs aside under numbered folders only, so a whole run that someone copied to
    ``backup/_superseded/critic`` is a run and reads as one."""
    out = tmp_path / "backup" / "_superseded" / "critic"
    shutil.copytree(env.base, out)
    summary, bad = ec.recompute(out, env.pred)
    assert bad == [] and summary["auroc"] == env.summary["auroc"]
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 0 and (tmp_path / "local").exists()


@pytest.mark.slow
def test_recompute_knows_set_aside_pairs_wherever_they_are_kept(env: Env, tmp_path: Path) -> None:
    """Review of the fourth wave, P3: the refusal knew the set-aside pairs by the name ``_superseded`` alone. Moved
    under another name they read as a run, and so they did through a ``_superseded`` that is a link to where they
    went. The critic now leaves a mark in the folder and in each numbered folder, and the mark goes with them."""
    out = _copy(env, tmp_path)
    env.run(out, settle_gate_m=0.05)  # another setting: every finished pair of the copy is set aside
    moved = tmp_path / "backup" / "old-pairs"
    moved.parent.mkdir()
    shutil.move(out / "_superseded", moved)
    (out / "_superseded").symlink_to(moved, target_is_directory=True)
    for root in (moved, moved / "0001", out / "_superseded" / "0001"):
        with pytest.raises(ValueError, match="_superseded"):
            ec.recompute(root, env.pred)
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(root), "--predictor", str(env.pred),
                                  "--out", str(tmp_path / "local")])  # fmt: skip
        assert res.exit_code == 2 and not (tmp_path / "local").exists()
    _, bad = ec.recompute(out, env.pred)  # the run that set them aside reads as before
    assert bad == []


def test_recompute_refuses_a_folder_that_is_not_there(env: Env, tmp_path: Path) -> None:
    """Review of the fourth wave, P2: a path that names no folder (a numbered folder of ``_superseded`` after the
    edit folder was cleared, say) gave a summary of no tries and exit 0. It is refused (exit 2)."""
    for root in (tmp_path / "nowhere", tmp_path / "critic" / "_superseded" / "0001"):
        with pytest.raises(ValueError, match="no such folder"):
            ec.recompute(root, env.pred)
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(root), "--predictor", str(env.pred),
                                  "--out", str(tmp_path / "local")])  # fmt: skip
        assert res.exit_code == 2 and not (tmp_path / "local").exists()


@pytest.mark.slow
def test_recompute_cli_reads_the_path_it_was_given(env: Env, tmp_path: Path) -> None:
    """Review of the fifth wave, P2: the command resolved ``--dir`` before the check that the folder is there, and
    resolving drops a name that is missing together with the ``..`` after it. ``active/../critic``, where the link
    ``active`` is gone, became the ``critic`` beside it: another run, read with exit 0. The path is read as given
    (exit 2), and a link that leads to itself is a refusal too, not an error the command does not catch."""
    out = _copy(env, tmp_path)
    root = tmp_path / "active" / ".." / "critic"
    with pytest.raises(ValueError, match="no such folder"):
        ec.recompute(root, env.pred)
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(root), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 2 and not (tmp_path / "local").exists()
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    (tmp_path / "file").write_text("not a folder\n")
    for args in (["--dir", str(tmp_path / "loop" / "critic"), "--out", str(tmp_path / "local")],
                 ["--dir", str(out), "--out", str(tmp_path / "loop" / "local")],
                 ["--dir", str(out), "--out", str(tmp_path / "file" / "local")]):  # fmt: skip
        res = runner.invoke(app, ["edit-critic-recompute", *args, "--predictor", str(env.pred)])
        assert res.exit_code == 2 and isinstance(res.exception, SystemExit)  # refused, not an error left uncaught
        assert not (tmp_path / "local").exists()
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(tmp_path / "critic" / ".." / "critic"),
                              "--predictor", str(env.pred), "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 0 and (tmp_path / "local" / "recomputed.json").is_file()  # a spelling that is there


@pytest.mark.slow
def test_setting_pairs_aside_again_leaves_the_mark_as_it_is(env: Env, tmp_path: Path) -> None:
    """Review of the fifth wave, P3: every pair set aside wrote the mark of ``_superseded`` again, so a mark that
    cannot be written (a pulled folder made read-only) stopped a rerun with another setting. A mark that is there
    is left alone, and a missing one is made."""
    out = _copy(env, tmp_path)
    env.run(out, settle_gate_m=0.05)  # another setting: the copy's pairs go under 0001, both marks are written
    mark = out / "_superseded" / "SET_ASIDE"
    mark.write_text("kept by hand\n")
    mark.chmod(0o444)
    env.run(out)  # the first setting again: the second run's pairs go under 0002
    assert mark.read_text() == "kept by hand\n"
    assert sorted(p.name for p in (out / "_superseded").iterdir()) == ["0001", "0002", "SET_ASIDE"]
    assert (out / "_superseded" / "0002" / "SET_ASIDE").is_file()
    assert _pair_bytes(out) == _pair_bytes(env.base)


@pytest.mark.slow
def test_run_refuses_a_folder_of_set_aside_pairs_as_its_output(env: Env, tmp_path: Path) -> None:
    """Review of the fifth wave, P3: a run made in a copy of a numbered folder of ``_superseded`` finished and wrote
    its list, and the mark the copy brought along then made the recompute refuse the run. The run is refused
    before it writes anything: the folder is not a run's, and the critic removes no mark."""
    out = tmp_path / "critic"
    shutil.copytree(env.base, out)
    (out / "energies.json").unlink()
    (out / "SET_ASIDE").write_text("finished pairs\n")
    before = _files(out)
    with pytest.raises(ValueError, match="set aside"):
        env.run(out)
    assert _files(out) == before
    kept = tmp_path / "run" / "_superseded" / "0001"  # known by its place, with no mark
    kept.mkdir(parents=True)
    with pytest.raises(ValueError, match="set aside"):
        env.run(kept)
    assert list(kept.iterdir()) == []


@pytest.mark.slow
@pytest.mark.parametrize("subpath", ["_superseded", "_superseded/0001"])
def test_critic_refuses_fresh_archive_paths(env: Env, tmp_path: Path, subpath: str) -> None:
    """A new path must be refused before creating the folder that would make the recompute refuse it."""
    root = tmp_path / "new"
    with pytest.raises(ValueError, match="set aside"):
        env.run(root / subpath, budget=TimeBudget(deadline=0.0))
    assert not root.exists()


@pytest.mark.slow
def test_critic_cannot_create_a_missing_parent_to_reach_a_marked_folder(env: Env, tmp_path: Path) -> None:
    marked = tmp_path / "critic"
    marked.mkdir()
    (marked / "SET_ASIDE").touch()
    with pytest.raises(ValueError):
        env.run(tmp_path / "missing" / ".." / "critic", budget=TimeBudget(deadline=0.0))
    assert not (tmp_path / "missing").exists() and _files(marked) == {"SET_ASIDE": b""}


@pytest.mark.slow
def test_critic_writes_an_ordinary_run_through_a_link_before_dotdot(env: Env, tmp_path: Path) -> None:
    """A real parent step after a link must stay valid when the writer stages its JSON files."""
    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(real / "nested", target_is_directory=True)
    out = alias / ".." / "critic"
    env.run(out, budget=TimeBudget(deadline=0.0))
    assert load_json(real / "critic" / "energies.json") == []
    assert (real / "critic" / "objects.json").is_file() and not (tmp_path / "critic").exists()


@pytest.mark.slow
def test_recompute_never_loses_the_archive_parent_on_a_resolution_error(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unreadable link before '..' must not make an unmarked archive look like a regular run."""
    root = tmp_path.resolve()
    real = root / "real"
    (real / "nested").mkdir(parents=True)
    alias = root / "alias"
    alias.symlink_to(real / "nested", target_is_directory=True)
    kept = real / "_superseded" / "0001"
    shutil.copytree(env.base, kept)
    spelled = alias / ".." / "_superseded" / "0001"
    assert spelled.samefile(kept)
    original = os.lstat

    def unreadable(path: Any, *args: Any, **kw: Any) -> os.stat_result:
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) == str(alias):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return original(path, *args, **kw)

    monkeypatch.setattr(os, "lstat", unreadable)
    dest = root / "local"
    res = runner.invoke(
        app, ["edit-critic-recompute", "--dir", str(spelled), "--predictor", str(env.pred), "--out", str(dest)]
    )
    assert res.exit_code == 2 and isinstance(res.exception, SystemExit) and not dest.exists()


@pytest.mark.slow
def test_recompute_cli_judges_out_against_the_folder_it_reads(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of the sixth wave, P2: the command read ``--dir`` as written but judged ``--out`` against the path
    resolved without checks, and that resolution drops a link it could not read together with the ``..`` after it.
    With ``alias`` a link into ``real`` and one I/O error on the link, ``alias/../critic`` was checked as a folder
    beside the link that is not there while ``real/critic`` was read, and an ``--out`` inside the run was written.
    ``--out`` is compared with the folder that is read, by asking the filesystem."""
    real = tmp_path / "real"
    (real / "nested").mkdir(parents=True)
    out = real / "critic"
    shutil.copytree(env.base, out)
    alias = tmp_path / "alias"
    alias.symlink_to(real / "nested", target_is_directory=True)
    name = f"{_valid(env.base)[0]['index']:02d}"
    before = _files(out)
    lstat = os.lstat

    def unreadable(path: Any, *a: Any, **k: Any) -> os.stat_result:
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) == str(alias):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return lstat(path, *a, **k)

    monkeypatch.setattr(os, "lstat", unreadable)
    for inside in (out / "new", out / name / "new" / "deeper"):  # beside the pairs, and under one of them
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(alias / ".." / "critic"),
                                  "--predictor", str(env.pred), "--out", str(inside)])  # fmt: skip
        assert res.exit_code == 2 and isinstance(res.exception, SystemExit)
        assert _files(out) == before
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(alias / ".." / "critic"),
                              "--predictor", str(env.pred), "--out", str(real / "local")])  # fmt: skip
    assert res.exit_code == 0 and (real / "local" / "recomputed.json").is_file()  # beside the run: written


@pytest.mark.slow
def test_recompute_cli_knows_dir_in_out_under_another_spelling(env: Env, tmp_path: Path) -> None:
    """Review of the sixth wave, P2 (older than the wave): ``--out`` was compared with ``--dir`` name by name, so
    on a filesystem that ignores case ``CRITIC/new`` beside ``--dir critic`` passed and was written inside the run."""
    out = _copy(env, tmp_path)
    alias = tmp_path / "CRITIC"
    if not alias.is_dir():
        pytest.skip("this filesystem tells CRITIC from critic: the other spelling is another folder")
    before = _files(out)
    for inside in (alias / "new", alias / "new" / "deeper"):
        res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred),
                                  "--out", str(inside)])  # fmt: skip
        assert res.exit_code == 2 and _files(out) == before


@pytest.mark.slow
def test_a_mark_that_is_a_link_to_nothing_is_still_the_mark(env: Env, tmp_path: Path) -> None:
    """Review of the sixth wave, P2: the critic leaves a ``SET_ASIDE`` that is there as it is, a link that leads
    nowhere included, but the check followed the link and read "no mark". A numbered folder with such a link,
    moved out of its place, was read as a run. The name is the mark, whatever it leads to."""
    out = _copy(env, tmp_path)
    env.run(out, settle_gate_m=0.05)  # another setting: the copy's pairs go under 0001, with both marks
    kept = out / "_superseded" / "0001"
    (kept / "SET_ASIDE").unlink()
    (kept / "SET_ASIDE").symlink_to(tmp_path / "gone")
    moved = tmp_path / "elsewhere"
    kept.rename(moved)
    with pytest.raises(ValueError, match="_superseded"):
        ec.recompute(moved, env.pred)
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(moved), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 2 and not (tmp_path / "local").exists()
    with pytest.raises(ValueError, match="set aside"):
        env.run(moved)  # and the critic does not run there


@pytest.mark.slow
def test_recompute_does_not_take_a_failed_check_for_no(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of the fourth wave, P2: when the filesystem could not say whether a folder is ``_superseded`` (an I/O
    error on its metadata), the check answered no and the set-aside pairs were read as a run. The error is raised."""
    out = _copy(env, tmp_path)
    name = f"{_valid(env.base)[0]['index']:02d}"
    kept = out / "_superseded" / "0001"
    kept.mkdir(parents=True)
    shutil.copytree(out / name, kept / name)
    real = os.stat
    archive = {str(out / "_superseded"), str((out / "_superseded").resolve())}

    def stat(path: Any, *a: Any, **k: Any) -> os.stat_result:
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) in archive:
            raise OSError(errno.EIO, "Input/output error", os.fspath(path))
        return real(path, *a, **k)

    monkeypatch.setattr(os, "stat", stat)
    with pytest.raises(OSError, match="Input/output error"):
        ec.recompute(kept, env.pred)
    res = runner.invoke(app, ["edit-critic-recompute", "--dir", str(kept), "--predictor", str(env.pred),
                              "--out", str(tmp_path / "local")])  # fmt: skip
    assert res.exit_code == 2 and not (tmp_path / "local").exists()


# ---- the stage's critic branch (fix round 1: A, B, gap #23, minor 2) -------------------------------------------

SCENE = "simroom"
BOX_MOVE = {"op": "move", "id": 7, "by": {"dpos": [0.6, -0.6]}}
UPSTREAMS = ("rollouts", "jepa_features", "jepa_train")


def _ranked_file(path: Path, program: SceneProgram, **over: Any) -> Path:
    rec = {
        "schema": "world2.edit-ranked/1",
        "scene": SCENE,
        "scan_sha256": "ab" * 32,
        "program_sha": program.sha(),
        "ranked": RANKED,
        **over,
    }
    save_json(path, rec)
    return path


def _critic_ws(root: Path, env: Env, write_proxy: Any, upstreams: tuple[str, ...] = UPSTREAMS) -> dict[str, Any]:
    """A workspace with the proxy and small fabricated critic upstreams; returns the edit stage config."""
    from world2.common.paths import Workspace
    from world2.kaggle.artifacts import write_manifest
    from world2.proxy.edit import EditFile

    ws = Workspace(root)
    write_proxy(root, env.program, env.splats, SCENE)
    confs = {"rollouts": ROLLOUT_CFG, "jepa_features": {"encoder": "tiny", "clip_len": 16}, "jepa_train": {}}
    for name in upstreams:
        d = ws.stage_dir(name, SCENE)
        if name == "jepa_train":
            _save_predictor(d / "predictor.pt", 0)
        write_manifest(d, name, SCENE, "done", confs[name], [])
    edits = root / "edits" / "c.json"
    EditFile.model_validate(
        {"schema": "world2.edits/1", "scene": SCENE, "name": "c", "base_program_sha": env.program.sha(),
         "ops": [BOX_MOVE]}
    ).save(edits)  # fmt: skip
    from world2 import stages

    cfg = stages.load_stage_config("edit", SCENE, None)
    cfg.update(
        {
            "edits": str(edits),
            "renderer": "cpu",
            "fps": 8,
            "image_w": 48,
            "image_h": 36,
            "orbit_views": 2,
            "drive_frames": 8,
            "settle_s": 0.5,
            "critic_enabled": True,
            "critic_pairs": 3,
            "critic_max_tries": 9,
            "critic_ranked": str(_ranked_file(root / "demo.ranked.json", env.program)),
        }
    )
    return cfg


def _stage(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    from world2 import stages
    from world2.common.paths import Workspace

    return stages.run("edit", SCENE, cfg, Workspace(root), TimeBudget.unlimited())


@pytest.mark.slow
def test_critic_refuses_a_rejected_feature_encoder_before_replacing_the_edit(
    env: Env, tmp_path: Path, proxy_artifact: Any
) -> None:
    """A rejected feature rerun records the requested encoder while the latents still name the original one."""
    from world2 import stages
    from world2.common.paths import Workspace
    from world2.jepa.features import read_record

    cfg = _critic_ws(tmp_path, env, proxy_artifact, upstreams=("jepa_train",))
    cfg.update(critic_pairs=1, critic_max_tries=1)
    ws = Workspace(tmp_path)
    ro = {**ROLLOUT_CFG, "n_rollouts": 1, "renderer": "cpu", "modes": ["rgb"], "n_gpus": 1, "settle_s": 0.2}
    stages.run("rollouts", SCENE, ro, ws, TimeBudget.unlimited())
    features = {"encoder": "tiny", "encoder_kwargs": {"seed": 11}, "clip_len": 16, "n_gpus": 1}
    stages.run("jepa_features", SCENE, features, ws, TimeBudget.unlimited())
    _stage(tmp_path, cfg)
    edit = ws.stage_dir("edit", SCENE) / "c"
    before = _files(edit)
    assert load_json(edit / "metrics.json")["critic"]["n_pairs_valid"] == 1
    refused = {**features, "encoder_kwargs": {"seed": 22}}
    with pytest.raises(RuntimeError, match=r"encoder\.kwargs\.seed"):
        stages.run("jepa_features", SCENE, refused, ws, TimeBudget.unlimited())
    feat = ws.stage_dir("jepa_features", SCENE)
    rec = read_record(feat / "latents" / "r00000.npz", "test")
    assert rec and rec["encoder"]["kwargs"]["seed"] == 11
    assert load_json(feat / "manifest.json")["status"] == "failed"
    with pytest.raises(ValueError, match=r"jepa_features.*failed"):
        _stage(tmp_path, cfg)
    assert _files(edit) == before


@pytest.mark.slow
@pytest.mark.parametrize("change", ["seed", "clip_len", "class", "running", "mixed"])
def test_critic_checks_the_feature_manifest_against_every_latent(
    env: Env, tmp_path: Path, proxy_artifact: Any, change: str
) -> None:
    """Even a done manifest can arrive separately from a latent. Only the second record disagrees."""
    from world2.jepa.features import SOURCE_SCHEMA

    cfg = _critic_ws(tmp_path, env, proxy_artifact)
    cfg.update(critic_pairs=1, critic_max_tries=1)
    feat = tmp_path / "artifacts" / "jepa_features" / SCENE
    if change == "running":
        manifest = load_json(feat / "manifest.json")
        save_json(feat / "manifest.json", {**manifest, "status": "running"})
    for i in range(2):
        if i and change == "mixed":
            save_npz(feat / "latents" / "r00001.npz", z=np.zeros((2, 3)))
            continue
        encoder = {"kind": "tiny", "class": "TinyEncoder", "kwargs": {}}
        if i and change == "seed":
            encoder["kwargs"] = {"seed": 123}
        if i and change == "class":
            encoder["class"] = "DifferentEncoder"
        record = {
            "schema": SOURCE_SCHEMA,
            "encoder": encoder,
            "clip_len": 8 if i and change == "clip_len" else 16,
            "rollout_files": {"rollout.npz": "a" * 64, "rgb.mp4": "b" * 64},
        }
        save_npz(feat / "latents" / f"r{i:05d}.npz", source_record=np.array(json.dumps(record)))
    with pytest.raises(ValueError, match="jepa_features.*" + ("running" if change == "running" else "r00001")):
        _stage(tmp_path, cfg)
    assert not (tmp_path / "artifacts" / "edit" / SCENE / "c").exists()


@pytest.mark.slow
def test_critic_checks_the_resolved_encoder_class(env: Env, tmp_path: Path, proxy_artifact: Any) -> None:
    """The machine scoring the clips must load the same encoder class as the one that made the features."""
    from world2.jepa.features import SOURCE_SCHEMA

    cfg = _critic_ws(tmp_path, env, proxy_artifact)
    cfg.update(critic_pairs=1, critic_max_tries=1)
    feat = tmp_path / "artifacts" / "jepa_features" / SCENE
    record = {
        "schema": SOURCE_SCHEMA,
        "encoder": {"kind": "tiny", "class": "DifferentEncoder", "kwargs": {}},
        "clip_len": 16,
        "rollout_files": {"rollout.npz": "a" * 64, "rgb.mp4": "b" * 64},
    }
    save_npz(feat / "latents" / "r00000.npz", source_record=np.array(json.dumps(record)))
    with pytest.raises(ValueError, match=r"jepa_features.*class"):
        _stage(tmp_path, cfg)
    assert not (tmp_path / "artifacts" / "edit" / SCENE / "c" / "critic" / "00").exists()


@pytest.mark.slow
@pytest.mark.parametrize("skip", ["time_budget", "no_edit_site"])
def test_edit_skipping_critic_clears_the_previous_run_listing(
    env: Env, tmp_path: Path, proxy_artifact: Any, skip: str
) -> None:
    """A skipped critic must expose neither the earlier run's pairs nor its object selection."""
    from world2 import stages
    from world2.common.paths import Workspace

    cfg = _critic_ws(tmp_path, env, proxy_artifact)
    ws = Workspace(tmp_path)
    d = ws.stage_dir("edit", SCENE) / "c"
    critic = _copy(env, d)
    before = _pair_bytes(critic)
    assert before and load_json(critic / "energies.json")
    if skip == "time_budget":
        stages.run("edit", SCENE, cfg, ws, TimeBudget(deadline=0.0))
    else:
        edit = load_json(cfg["edits"])
        edit["ops"] = [{"op": "set", "id": 7, "name": "relabelled"}]
        save_json(cfg["edits"], edit)
        _stage(tmp_path, cfg)
    metrics = load_json(d / "metrics.json")
    assert metrics["critic"] is None
    assert skip in metrics["incomplete_reason"] or metrics["clips_skipped_reason"] == skip
    summary, bad = ec.recompute(critic, env.pred)
    assert not bad and summary["n_tries"] == 0 and summary["n_pairs_valid"] == 0
    assert "objects" not in summary and _pair_bytes(critic) == before


@pytest.mark.slow
def test_stage_critic_resumes_and_records_source(env: Env, tmp_path: Path, proxy_artifact: Any, spy: Spy) -> None:
    """A: a second stage call keeps ``<edit>/critic`` and reuses its valid pairs (no re-encode, same bytes)."""
    cfg = _critic_ws(tmp_path, env, proxy_artifact)
    _stage(tmp_path, cfg)
    d = tmp_path / "artifacts" / "edit" / SCENE / "c"
    first, n_enc, n_scored = _pair_bytes(d / "critic"), len(spy.encoded), len(spy.scored)
    assert n_enc > 0 and first
    (d / "stale.txt").write_text("x", encoding="utf-8")  # every other entry is still wiped
    _stage(tmp_path, cfg)
    assert (len(spy.encoded), len(spy.scored)) == (n_enc, n_scored)
    assert _pair_bytes(d / "critic") == first and not (d / "stale.txt").exists()
    m = load_json(d / "metrics.json")
    c = m["critic"]
    assert c["objects_source"] == "ranked_file" and c["objects"] == RANKED and c["scan_sha256"] == "ab" * 32
    assert c["n_pairs_valid"] >= 1 and "stopped" not in c
    assert set(m["inputs"]) == {"proxy", *UPSTREAMS}
    from world2.eval import edit_plan as eplan

    # (d) the dry plan made from this run's rollouts manifest records the stage's hash
    prog = tmp_path / "scene_program.json"
    env.program.save(prog)
    man = tmp_path / "artifacts" / "rollouts" / SCENE / "manifest.json"
    over = ["fps=8", "image_w=48", "image_h=36", "settle_s=0.5", "orbit_views=2", "drive_frames=8", "critic_pairs=1",
            "critic_max_tries=1"]  # fmt: skip
    args = ["edit-plan", "--program", str(prog), "--edits", cfg["edits"], "--scene", SCENE, "--critic",
            "--ranked", cfg["critic_ranked"], "--rollouts-manifest", str(man), "--out", str(tmp_path / "plan.json"),
            *[a for o in over for a in ("-o", o)]]  # fmt: skip
    res = runner.invoke(app, args)
    assert res.exit_code in (0, 1), res.output
    plan = load_json(tmp_path / "plan.json")["critic"]
    assert plan["rollouts_config_source"] == "manifest"
    assert c["rollouts_config_sha256"] == plan["rollouts_config_sha256"] == eplan.rollouts_config_sha256(ROLLOUT_CFG)


@pytest.mark.slow
@pytest.mark.parametrize("missing", UPSTREAMS)
def test_stage_critic_missing_upstream_raises_early(
    env: Env, tmp_path: Path, proxy_artifact: Any, missing: str
) -> None:
    """Minor 2: a missing critic upstream raises before any edit output is written."""
    cfg = _critic_ws(tmp_path, env, proxy_artifact, tuple(u for u in UPSTREAMS if u != missing))
    with pytest.raises(ValueError, match=missing):
        _stage(tmp_path, cfg)
    assert not (tmp_path / "artifacts" / "edit" / SCENE / "c").exists()


@pytest.mark.slow
def test_stage_critic_ranked_file_checked_early(env: Env, tmp_path: Path, proxy_artifact: Any) -> None:
    """B: a wrong sidecar schema or program hash, or a missing sidecar, raises before any edit output."""
    cfg = _critic_ws(tmp_path, env, proxy_artifact)
    side = Path(cfg["critic_ranked"])
    for over, match in (({"program_sha": "0" * 64}, "program_sha"), ({"schema": "world2.edit-ranked/0"}, "schema")):
        _ranked_file(side, env.program, **over)
        with pytest.raises(ValueError, match=match):
            _stage(tmp_path, cfg)
        assert not (tmp_path / "artifacts" / "edit" / SCENE / "c").exists()
    with pytest.raises(ValueError, match="critic_ranked"):
        _stage(tmp_path, {**cfg, "critic_ranked": str(tmp_path / "absent.ranked.json")})


@pytest.mark.slow
def test_stage_critic_refuses_a_manifest_that_is_not_the_folders_rollouts(
    env: Env, tmp_path: Path, proxy_artifact: Any, spy: Spy
) -> None:
    """Whole-branch review, finding 1, through the stage lifecycle: a three-second rollouts run finishes and the
    critic makes its pairs; a six-second rerun is refused (the folder holds another generation), which leaves a
    manifest that reads ``failed`` with the six-second config beside the three-second rollouts. Before, the edit
    read with ``accept_failed_rollouts`` reported done with the six-second config hash on the saved three-second
    pairs. The same holds for a manifest left ``running`` by an interrupted rerun."""
    from world2 import stages
    from world2.common.paths import Workspace
    from world2.eval import edit_plan as eplan
    from world2.kaggle.artifacts import write_manifest

    cfg = _critic_ws(tmp_path, env, proxy_artifact, upstreams=("jepa_features", "jepa_train"))
    ws = Workspace(tmp_path)
    ro = {**ROLLOUT_CFG, "n_rollouts": 2, "renderer": "cpu", "modes": ["rgb"], "n_gpus": 1, "settle_s": 0.2}

    def rollouts(**over: Any) -> dict[str, Any]:
        return stages.run("rollouts", SCENE, {**ro, **over}, ws, TimeBudget.unlimited())

    assert rollouts()["complete"]
    _stage(tmp_path, cfg)
    d = tmp_path / "artifacts" / "edit" / SCENE / "c"
    first, n_enc = _pair_bytes(d / "critic"), len(spy.encoded)
    c = load_json(d / "metrics.json")["critic"]
    assert n_enc > 0 and c["rollouts_config_sha256"] == eplan.rollouts_config_sha256(ro)

    with pytest.raises(RuntimeError, match="duration_s"):
        rollouts(duration_s=6.0)
    ro_dir = ws.stage_dir("rollouts", SCENE, create=False)
    assert load_json(ro_dir / "manifest.json")["status"] == "failed"
    with pytest.raises(RuntimeError, match="failed"):
        _stage(tmp_path, cfg)
    with pytest.raises(ValueError, match=r"manifest.*duration_s"):
        _stage(tmp_path, {**cfg, "accept_failed_rollouts": True})
    write_manifest(ro_dir, "rollouts", SCENE, "running", {**ro, "duration_s": 6.0}, [])  # an interrupted rerun
    with pytest.raises(ValueError, match=r"manifest.*duration_s"):
        _stage(tmp_path, cfg)
    assert len(spy.encoded) == n_enc and _pair_bytes(d / "critic") == first  # no pair was made or replaced

    # the rollouts stage run again with the folder's own settings finishes, and the critic reuses its pairs
    assert rollouts()["complete"]
    _stage(tmp_path, cfg)
    assert len(spy.encoded) == n_enc and _pair_bytes(d / "critic") == first


@pytest.mark.slow
@pytest.mark.parametrize("link", ["critic", "edit", "dangling"])
def test_skipped_edit_cannot_reset_a_linked_critic_run(
    env: Env, tmp_path: Path, proxy_artifact: Any, link: str
) -> None:
    """Refuse the link before changing either the edit or another run's pair listing."""
    from world2 import stages
    from world2.common.paths import Workspace

    ws = Workspace(tmp_path / "ws")
    cfg = _critic_ws(ws.root, env, proxy_artifact)
    sibling = _copy(env, tmp_path / "previous")
    edit = ws.stage_dir("edit", SCENE) / "c"
    if link == "edit":
        edit.symlink_to(sibling.parent, target_is_directory=True)
    else:
        edit.mkdir()
        target = sibling if link == "critic" else tmp_path / "missing"
        (edit / "critic").symlink_to(target, target_is_directory=True)
    (edit / "keep").write_text("previous edit")
    before = _files(sibling)
    assert load_json(sibling / "energies.json") and "objects.json" in before
    with pytest.raises(ValueError, match="edit" if link == "edit" else "critic"):
        stages.run("edit", SCENE, cfg, ws, TimeBudget(deadline=0.0))
    assert (edit / "keep").read_text() == "previous edit" and not (edit / "metrics.json").exists()
    assert _files(sibling) == before


@pytest.mark.slow
def test_critic_can_read_but_cannot_reset_a_linked_run(env: Env, tmp_path: Path) -> None:
    sibling = _copy(env, tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(sibling, target_is_directory=True)
    before = _files(sibling)
    with pytest.raises(ValueError, match="critic"):
        env.run(alias, budget=TimeBudget(deadline=0.0))
    assert _files(sibling) == before
    summary, bad = ec.recompute(alias, env.pred)
    assert not bad and summary["auroc"] == env.summary["auroc"]


@pytest.mark.slow
@pytest.mark.parametrize("duplicate", ["index", "pair_id", "folder_index"])
def test_unlisted_critic_run_rejects_duplicate_tries(env: Env, tmp_path: Path, duplicate: str) -> None:
    """A legacy directory scan should apply the same uniqueness rules as a run with a listing."""
    out = _copy(env, tmp_path)
    _strip_config(out)
    (out / "energies.json").unlink()
    first = _valid(out)[0]
    original = out / f"{first['index']:02d}"
    copy = out / ("!copy" if duplicate == "folder_index" else "99")
    shutil.copytree(original, copy)
    copied = dict(first)
    if duplicate == "pair_id":
        copied["index"] = 99
    else:
        copied["pair_id"] = "other-try"
    if duplicate == "folder_index":
        # The original uses its folder index. A copy that sorts before it must never be scored.
        save_json(original / "pair.json", {k: v for k, v in first.items() if k != "index"})
        copied["e_possible"] += 1
    save_json(copy / "pair.json", copied)

    dest = tmp_path / "report"
    res = runner.invoke(
        app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred), "--out", str(dest)]
    )
    assert res.exit_code == 1 and "duplicate" in res.output and not dest.exists(), res.output
    summary, bad = ec.recompute(out, env.pred)
    assert len(bad) == 1 and duplicate.removeprefix("folder_") in bad[0] and copy.name in bad[0]
    assert summary["n_tries"] == env.summary["n_tries"] and summary["auroc"] == env.summary["auroc"]


@pytest.mark.slow
@pytest.mark.parametrize("side", ec.SIDES)
def test_critic_resume_repairs_a_pair_with_one_missing_latent(env: Env, tmp_path: Path, spy: Spy, side: str) -> None:
    """After an incomplete copy a pair record and both clips can survive without one scoring input."""
    out = _copy(env, tmp_path)
    name = f"{_valid(out)[0]['index']:02d}"
    lost = out / name / side / "latents.npz"
    lost.unlink()
    before = _files(out / name)
    resumed = env.run(out)
    assert resumed["n_pairs_valid"] == env.summary["n_pairs_valid"] and not resumed["stopped"]
    assert lost.is_file() and spy.encoded == [name, name]
    assert _files(out / "_superseded" / "0001" / name) == before
    summary, bad = ec.recompute(out, env.pred)
    assert not bad and summary["auroc"] == env.summary["auroc"]


@pytest.mark.slow
@pytest.mark.parametrize("archive", ["_superseded", "_superseded/0001"])
def test_critic_archive_cannot_mark_another_run(env: Env, tmp_path: Path, archive: str) -> None:
    """Rebuilding a pair must leave a separate run available for recomputation."""
    out = _copy(env, tmp_path / "current")
    sibling = tmp_path / "previous" / "critic"
    env.run(sibling, critic_pairs=1, critic_max_tries=1)
    before = _files(sibling)
    summary, bad = ec.recompute(sibling, env.pred)
    assert not bad and summary["n_pairs_valid"] == 1

    name = f"{_valid(out)[1]['index']:02d}"
    assert not (sibling / name).exists()
    link = out / archive
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(sibling, target_is_directory=True)
    (out / name / "possible" / "latents.npz").unlink()
    current = _files(out)
    with pytest.raises(ValueError, match=r"linked.*_superseded"):
        env.run(out)
    assert link.is_symlink() and _files(out) == current
    assert not (sibling / "SET_ASIDE").exists()
    assert _files(sibling) == before
    assert ec.recompute(sibling, env.pred) == (summary, [])


@pytest.mark.slow
def test_skipped_critic_keeps_cache_with_alternate_casing(env: Env, tmp_path: Path, proxy_artifact: Any) -> None:
    from world2 import stages
    from world2.common.paths import Workspace

    ws = Workspace(tmp_path / "ws")
    cfg = _critic_ws(ws.root, env, proxy_artifact)
    edit = ws.stage_dir("edit", SCENE) / "c"
    cache = _copy(env, edit)
    (cache / "_superseded").mkdir()
    (cache / "_superseded" / "SET_ASIDE").write_text("older pairs")
    cache.rename(edit / "CRITIC")
    same = cache.is_dir()
    before = _files(edit / "CRITIC")
    (edit / "alias").symlink_to(edit / "CRITIC", target_is_directory=True)
    stages.run("edit", SCENE, cfg, ws, TimeBudget(deadline=0.0))
    assert not (edit / "alias").is_symlink()
    if not same:
        assert not (edit / "CRITIC").exists()  # a separate, stale edit entry on a case-sensitive filesystem
        return
    after = _files(cache)
    assert "objects.json" not in after
    for key in ("objects.json", "energies.json"):
        before.pop(key)
    after.pop("energies.json")
    assert after == before
    assert load_json(cache / "energies.json") == []


@pytest.mark.slow
@pytest.mark.parametrize(
    "damage", ["empty", "truncated", "nonfinite", "overflow", "action", "missing", "shape", "short", "energy"]
)
def test_critic_resume_rebuilds_unusable_latents(env: Env, tmp_path: Path, damage: str, spy: Spy) -> None:
    out = _copy(env, tmp_path)
    name = f"{_valid(out)[0]['index']:02d}"
    latent = out / name / "possible" / "latents.npz"
    if damage == "empty":
        latent.write_bytes(b"")
    elif damage == "truncated":
        latent.write_bytes(latent.read_bytes()[:128])
    elif damage == "energy":
        record = out / name / "pair.json"
        save_json(record, {**load_json(record), "e_impossible": float("nan")})
    else:
        arrays = load_npz(latent)
        if damage == "nonfinite":
            arrays["z"].fill(np.nan)
        elif damage == "overflow":
            arrays["z"] = np.full(arrays["z"].shape, 1e100)  # finite on disk, infinite as predictor input
        elif damage == "action":
            arrays["action"][-1, 0] = np.inf  # even outside the scored window
        elif damage == "missing":
            del arrays["action"]
        elif damage == "shape":
            arrays["z"] = arrays["z"][:, :-1]
        elif damage == "short":
            arrays = {key: value[:1] for key, value in arrays.items()}
        save_npz(latent, **arrays)
    before = _files(out / name)
    dest = tmp_path / "report"
    res = runner.invoke(
        app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred), "--out", str(dest)]
    )
    assert res.exit_code == 2 and not dest.exists(), res.output
    resumed = env.run(out)
    assert resumed["n_pairs_valid"] == env.summary["n_pairs_valid"] and not resumed["stopped"]
    assert spy.encoded == [name, name]
    assert _files(out / "_superseded" / "0001" / name) == before
    assert np.isfinite(load_npz(latent)["z"]).all()
    summary, bad = ec.recompute(out, env.pred)
    assert not bad and summary["auroc"] == env.summary["auroc"]


@pytest.mark.slow
@pytest.mark.parametrize("source", ["latent", "record", "listing", "predictor"])
def test_recompute_does_not_publish_nonfinite_scores(
    env: Env, tmp_path: Path, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _copy(env, tmp_path)
    name = f"{_valid(out)[0]['index']:02d}"
    if source == "latent":
        latent = out / name / "possible" / "latents.npz"
        arrays = load_npz(latent)
        arrays["z"].fill(np.nan)
        save_npz(latent, **arrays)
    elif source == "record":
        record = out / name / "pair.json"
        save_json(record, {**load_json(record), "e_possible": float("nan")})
    elif source == "listing":
        rows = load_json(out / "energies.json")
        rows[0]["e_impossible"] = float("inf")
        save_json(out / "energies.json", rows)
    else:
        monkeypatch.setattr(ec, "score_clip", lambda *args: float("nan"))
    dest = tmp_path / "report"
    res = runner.invoke(
        app, ["edit-critic-recompute", "--dir", str(out), "--predictor", str(env.pred), "--out", str(dest)]
    )
    assert res.exit_code in (1, 2) and "finite" in res.output and not dest.exists(), res.output


@pytest.mark.slow
def test_critic_never_finishes_a_pair_with_nonfinite_energy(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "critic"
    monkeypatch.setattr(ec, "energy", lambda *args: float("inf"))
    with pytest.raises(ValueError, match="finite"):
        env.run(out, critic_pairs=1, critic_max_tries=1)
    assert not (out / "00" / "pair.json").exists()
    assert load_json(out / "energies.json")[0]["pending"] is True
