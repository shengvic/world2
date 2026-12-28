"""The critic on paired possible and impossible edits (S3 §5.6, S3-R7/R8; plan Task 6).

A pair moves one object to a clean place (``possible``) and makes an impossible twin of it: the object raised
off its support (``floating``), half sunk into the nearest wall (``embedded``), or seen at its new place while
the simulated world keeps it at the old one, so the robot drives through it (``ghost``). Both clips of a pair
drive the same route candidate with the follow camera of the training rollouts, are encoded like the training
clips, and are scored by the predictor's energy on one training window (``score_clip``). The AUROC treats the
impossible clip as positive (higher energy = less plausible). No threshold is set here: it is P1, by ADR after
the first measurement.

Layout under ``out_dir``: ``<index:02d>/{possible,impossible}/{rollout.npz,cameras.json,rgb.mp4,latents.npz}``,
``<index:02d>/pair.json`` (written last, atomically), ``energies.json`` (one row per try, rewritten after
each pair) and ``objects.json`` (the pair objects and their source: ``ranked_file``, ``scan`` or
``fallback``). A ``pair.json`` is reused only when its index and five binding values match the current try
(``pair_id``, ``clip_sha256``, ``predictor_sha256``, ``encoder_config_sha256`` and ``pair_config_sha256``: the
pair clips' rollout config, the settle time and gate, the clip length and the unedited program). A valid pair
also needs finite energies and two readable, finite clips that fit the predictor and scoring window.
A ``pair.json`` with no ``pair_config_sha256`` (written before 2026-12-15)
says nothing about the config it was made with and is made again. A finished pair that is made again is first
moved, whole, to ``_superseded/<n>/<index:02d>`` (the first free ``n``): nothing of record is deleted, and the
owner clears that folder by hand. ``energies.json`` is the run's list of its pairs: ``recompute`` reads the
pairs it names and no other. A run writes the list empty before its ``objects.json``, and names a pair in it
(a row marked ``pending``) before it makes or reuses the pair, so a run that stops before its first try lists no
pair, and a run that stops on a pair leaves a row that ``recompute`` reports. ``_superseded`` and its numbered
folders are not runs: ``recompute`` refuses them. The splat content and the renderer are not bound: a rerun on
another splat set of the same program wants a fresh output folder.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import zipfile
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.budget import TimeBudget
from world2.common.io import load_json, load_npz, save_json, save_npz, sha256_file, sha256_json
from world2.jepa.critic import bootstrap_auroc, energy
from world2.jepa.data import normalize_latents
from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
from world2.proxy.edit import placement_report
from world2.proxy.program import Pose, SceneProgram

IMPOSSIBLE_CLASSES = ("floating", "embedded", "ghost")
THRESHOLD_STATUS = "P1: set by ADR after this measurement"
A11_MIN_VALID = 20  # S3-A11
FLOAT_RANGE_M = (0.3, 0.6)
SETTLE_GATE_M = 0.02
MIN_GAUSSIANS = 500  # [estimate] objects eligible without a scan
OBJECT_SOURCES = ("ranked_file", "scan", "fallback", "config")
CLIP_FILES = ("rollout.npz", "cameras.json", "rgb.mp4")
SIDES = ("possible", "impossible")
PAIR_FIELDS = (
    "pair_id",
    "index",
    "slot",
    "object_id",
    "seed",
    "cls",
    "valid",
    "reason",
    "e_possible",
    "e_impossible",
    "s",
    "window_frames",
    "crossing_frames",
    "sim_program_sha",
    "render_program_sha",
    "clip_sha256",
    "predictor_sha256",
    "encoder_config_sha256",
)
# what ties a record to the run that listed it: a record that differs from its ``energies.json`` row in one of
# these was written by another run
BINDING = ("pair_config_sha256", "predictor_sha256", "encoder_config_sha256", "clip_sha256")
SUPERSEDED = "_superseded"  # finished pairs that a later run made again, kept whole
SET_ASIDE = "SET_ASIDE"  # a file in _superseded and in each numbered folder of it: its mark, which goes with it
PENDING = "pending"  # a row of ``energies.json`` for a pair the run has named and not finished


@dataclass(frozen=True)
class PairSpec:
    index: int
    slot: int
    object_id: int
    seed: int
    cls: str

    @property
    def pair_id(self) -> str:
        return f"{self.index:02d}-{self.slot}-{self.object_id}-{self.seed}-{self.cls}"


@dataclass
class PairPrograms:
    possible: SceneProgram  # object at the new clean place, mobility static
    impossible_sim: SceneProgram  # program simulated for the impossible clip
    impossible_render: SceneProgram  # program rendered for the impossible clip
    object_id: int
    cls: str


# ---- pairs -----------------------------------------------------------------------------------------------------


def placeable(program: SceneProgram, object_id: int) -> bool:
    """True when some candidate of ``scan_offsets(64)`` at the object's own z and orientation gives a
    clean placement (``placement_report(...)["possible"]``). ``make_pair`` tries the same 64 candidates in a
    seed-dependent order and takes the first clean one, so it returns a pair for every seed and class exactly when
    this is true. An ID that is not an object of ``program`` is not placeable. (S3 §5.6 amendment (p), Objects.)"""
    from world2.stages import SCAN_ANGLES, SCAN_RINGS_M, scan_offsets

    if object_id not in {o.id for o in program.objects}:
        return False
    obj = program.object_by_id(object_id)
    old = [float(x) for x in obj.pose.pos]
    quat = [float(x) for x in obj.pose.quat]
    for dx, dy in scan_offsets(len(SCAN_RINGS_M) * SCAN_ANGLES):
        cand = _with_object(program, object_id, [old[0] + dx, old[1] + dy, old[2]], quat)
        if placement_report(cand, [object_id])["possible"]:
            return True
    return False


def pair_objects(
    program: SceneProgram,
    scan: dict[str, Any] | None,
    k: int = 8,
    *,
    counts: dict[int, int] | None = None,
    min_gaussians: int = MIN_GAUSSIANS,
    excluded: list[int] | None = None,
) -> list[int]:
    """The first ``k`` placeable IDs of the scan's ``ranked`` list, in ranked order (duplicates kept); without
    one, every placeable object with ``min_gaussians`` Gaussians (``counts``; every object when ``counts`` is
    ``None``), by ID and not capped. IDs left out as not placeable are appended to ``excluded`` when given."""
    cache: dict[int, bool] = {}

    def ok(i: int) -> bool:
        if i not in cache:
            cache[i] = placeable(program, i)
            if not cache[i] and excluded is not None:
                excluded.append(i)
        return cache[i]

    if scan and scan.get("ranked"):
        out: list[int] = []
        for i in (int(x) for x in scan["ranked"]):
            if len(out) >= k:
                break
            if ok(i):
                out.append(i)
        return out
    ids = sorted(o.id for o in program.objects)
    return [i for i in ids if (counts is None or counts.get(i, 0) >= min_gaussians) and ok(i)]


def config_object_ids(program: SceneProgram, ids: Any) -> list[int]:
    """``critic_objects_ids`` checked against ``program``: a non-empty list of its object IDs, else ``ValueError``."""
    known = {o.id for o in program.objects}
    listed = [int(i) for i in (ids or [])]
    missing = sorted({i for i in listed if i not in known})
    if not listed or missing:
        raise ValueError(f"edit: critic_objects_ids must name objects of the program; unknown {missing or ids}")
    return listed


def choose_objects(program: SceneProgram, cfg: dict[str, Any], counts: dict[int, int] | None) -> dict[str, Any]:
    """The pair objects and their source: ``{"objects_source", "objects", "not_placeable"}`` (plus
    ``scan_sha256`` for a ranked file). ``cfg["objects_ids"]`` (``critic_objects_ids``) is used as given, not
    filtered, with source ``config``. Else ``cfg["objects_source"]`` names where ``cfg["scan"]`` came from
    (``ranked_file`` or ``scan``, default ``scan``); without a ranked list the source is ``fallback``.
    ``not_placeable`` lists the IDs left out by ``placeable``, in the order they were met."""
    if cfg.get("objects_ids") is not None:
        return {"objects_source": "config", "objects": [int(i) for i in cfg["objects_ids"]], "not_placeable": []}
    scan = cfg.get("scan")
    src = str(cfg.get("objects_source") or "scan")
    if src not in OBJECT_SOURCES:
        raise ValueError(f"critic: objects_source must be one of {OBJECT_SOURCES}, got {src!r}")
    if not (scan and scan.get("ranked")):
        src = "fallback"
    excluded: list[int] = []
    objects = pair_objects(
        program,
        scan,
        int(cfg.get("critic_objects", 8)),
        counts=counts,
        min_gaussians=int(cfg.get("critic_min_gaussians", MIN_GAUSSIANS)),
        excluded=excluded,
    )
    out: dict[str, Any] = {"objects_source": src, "objects": objects, "not_placeable": excluded}
    if src == "ranked_file":
        out["scan_sha256"] = cfg.get("scan_sha256")
    return out


def pair_specs(n_slots: int, max_tries: int, objects: list[int]) -> list[list[PairSpec]]:
    """Per slot, its tries in order: slot ``s`` has class ``s mod 3``; try ``k`` of slot ``s`` takes object
    ``(s + k) mod len(objects)`` (S3 amendment (p), Rotation), seed ``s + k * n_slots`` and index ``s * tries + k``
    (``tries = max_tries // n_slots``)."""
    if n_slots < 1 or not objects:
        raise ValueError("critic: needs at least one slot and one object")
    tries = max(1, max_tries // n_slots)
    return [
        [
            PairSpec(
                index=s * tries + k,
                slot=s,
                object_id=int(objects[(s + k) % len(objects)]),
                seed=s + k * n_slots,
                cls=IMPOSSIBLE_CLASSES[s % len(IMPOSSIBLE_CLASSES)],
            )
            for k in range(tries)
        ]
        for s in range(n_slots)
    ]


def _with_object(program: SceneProgram, oid: int, pos: list[float], quat: list[float]) -> SceneProgram:
    objects = [
        o.model_copy(update={"pose": Pose(pos=pos, quat=quat), "mobility": "static"}, deep=True) if o.id == oid else o
        for o in program.objects
    ]
    return program.copy_with(objects=objects)


def nearest_wall(program: SceneProgram, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """``(p0, n, thickness)`` of the wall nearest ``xy`` (point-to-segment), ``n`` its unit normal towards ``xy``."""
    best: tuple[float, np.ndarray, np.ndarray, float] | None = None
    for w in program.room.walls:
        p0, p1 = np.asarray(w.p0, dtype=np.float64)[:2], np.asarray(w.p1, dtype=np.float64)[:2]
        e = p1 - p0
        t = float(np.clip(np.dot(xy - p0, e) / max(float(np.dot(e, e)), 1e-18), 0.0, 1.0))
        dist = float(np.linalg.norm(xy - (p0 + t * e)))
        n = np.array([-e[1], e[0]]) / max(float(np.linalg.norm(e)), 1e-12)
        if float(np.dot(xy - p0, n)) < 0:
            n = -n
        if best is None or dist < best[0]:
            best = (dist, p0, n, float(w.thickness))
    if best is None:
        raise ValueError("critic: embedded needs a wall")
    return best[1], best[2], best[3]


def make_pair(program: SceneProgram, object_id: int, seed: int, cls: str) -> PairPrograms | None:
    """The pair of ``cls`` for one object and seed; ``None`` when no clean possible place exists."""
    from world2.stages import SCAN_ANGLES, SCAN_RINGS_M, scan_offsets

    if cls not in IMPOSSIBLE_CLASSES:
        raise ValueError(f"critic: unknown class {cls!r}")
    obj = program.object_by_id(object_id)
    rng = np.random.default_rng(seed)
    offsets = scan_offsets(len(SCAN_RINGS_M) * SCAN_ANGLES)
    old = [float(x) for x in obj.pose.pos]
    quat = [float(x) for x in obj.pose.quat]
    possible = None
    for j in rng.permutation(len(offsets)):
        dx, dy = offsets[int(j)]
        cand = _with_object(program, object_id, [old[0] + dx, old[1] + dy, old[2]], quat)
        if placement_report(cand, [object_id])["possible"]:
            possible = cand
            break
    if possible is None:
        return None
    new = [float(x) for x in possible.object_by_id(object_id).pose.pos]
    if cls == "floating":
        up = float(rng.uniform(*FLOAT_RANGE_M))
        imp = _with_object(possible, object_id, [new[0], new[1], new[2] + up], quat)
        return PairPrograms(possible, imp, imp, object_id, cls)
    if cls == "embedded":
        p = np.asarray(new[:2], dtype=np.float64)
        p0, n, thickness = nearest_wall(possible, p)
        dist = float(np.dot(p - p0, n)) - thickness / 2  # centre to the inner face
        c = p - dist * n
        imp = _with_object(possible, object_id, [float(c[0]), float(c[1]), new[2]], quat)
        return PairPrograms(possible, imp, imp, object_id, cls)
    ghost_sim = _with_object(program, object_id, old, quat)  # the unedited world, object static at its old pose
    return PairPrograms(possible, ghost_sim, possible, object_id, cls)


def settle_report(program: SceneProgram, settle_s: float) -> Any:
    """``World.settle`` on a copy of ``program`` (the possible world's validity check)."""
    from world2.sim.world import World

    return World.from_program(program).settle(settle_s)


def pair_valid(
    pp: PairPrograms,
    settle: Any,
    crossing_frames: np.ndarray,
    window_frames: tuple[int, int],
    *,
    gate_m: float = SETTLE_GATE_M,
) -> tuple[bool, str | None]:
    """``(True, None)`` or ``(False, reason)``: placement, settle, mobility; for ghost no_crossing, window.

    The same route seed (§5.6) is not checked here: ``plan_pair`` makes both clips from one drive plan on the
    pair's seed, so it holds by construction, and each clip records it as ``route_seed``."""
    oid = pp.object_id
    if not placement_report(pp.possible, [oid])["possible"]:
        return False, "placement"
    if float(settle.max_penetration) > gate_m:
        return False, "settle"
    mob = {p.object_by_id(oid).mobility for p in (pp.possible, pp.impossible_sim, pp.impossible_render)}
    if mob != {"static"}:
        return False, "mobility"
    if pp.cls == "ghost":
        frames = np.asarray(crossing_frames, dtype=np.int64)
        if frames.size == 0:
            return False, "no_crossing"
        if not bool(((frames >= window_frames[0]) & (frames < window_frames[1])).any()):
            return False, "window"
    return True, None


# ---- scoring ---------------------------------------------------------------------------------------------------


def choose_window(n_steps: int, window: int, tb: int, crossing_frames: np.ndarray | None) -> int:
    """Start step ``s`` of the scored window: 0 without crossings, else the window around the middle crossing."""
    if n_steps < window:
        raise ValueError(f"critic: {n_steps} latent steps < window {window}")
    if crossing_frames is None or len(crossing_frames) == 0:
        return 0
    mid = int(np.asarray(crossing_frames)[len(crossing_frames) // 2])
    return int(np.clip(mid // tb - window // 2, 0, n_steps - window))


def score_clip(
    model: Any,
    z: np.ndarray,
    a: np.ndarray,
    s: int,
    train_context: int,
    train_horizon: int,
    norm: dict[str, Any] | None,
) -> float:
    """``energy`` on ``z[s:s + window]``, ``window = c + h``, context ``max(1, c // 2)`` (as ``critic_metrics``)."""
    window = int(train_context) + int(train_horizon)
    if z.shape[0] < s + window:
        raise ValueError(f"critic: {z.shape[0]} latent steps < s + window = {s + window}")
    zt = normalize_latents(torch.from_numpy(np.asarray(z[s : s + window], dtype=np.float32)), norm)
    at = torch.from_numpy(np.asarray(a[s : s + window], dtype=np.float32))
    return energy(model, zt, at, max(1, int(train_context) // 2))


def train_window(ck: dict[str, Any]) -> tuple[int, int]:
    """``(context, horizon)`` of the checkpoint's provenance (fallback: its training config)."""
    src = ck.get("split_provenance") or ck.get("train_cfg") or {}
    if "context" not in src or "horizon" not in src:
        raise ValueError("critic: the checkpoint carries no training context/horizon")
    return int(src["context"]), int(src["horizon"])


def distinct_valid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The valid rows without repeats, in row order. Two valid rows are one pair when both carry a
    ``clip_sha256`` and the two are equal (canonical JSON); a row without one is distinct from every other.
    The first occurrence is kept."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in rows:
        if not r.get("valid"):
            continue
        shas = r.get("clip_sha256")
        if shas is not None:
            key = json.dumps(shas, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
        out.append(r)
    return out


def _auroc_groups(valid: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {"overall": valid, **{c: [r for r in valid if r["cls"] == c] for c in IMPOSSIBLE_CLASSES}}
    return {  # a row is one pair: possible and impossible are resampled together
        k: bootstrap_auroc([r["e_possible"] for r in g], [r["e_impossible"] for r in g], paired=True)
        for k, g in groups.items()
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts per class and AUROC (bootstrap interval) overall and per class, over all valid pairs and over the
    distinct ones; S3-A11 counts distinct pairs; no threshold (P1)."""
    valid = [r for r in rows if r.get("valid")]
    distinct = distinct_valid(rows)
    out: dict[str, Any] = {
        "n_pairs_valid": len(valid),
        "n_pairs_distinct": len(distinct),
        "n_tries": len(rows),
        "valid_per_class": {c: sum(1 for r in valid if r["cls"] == c) for c in IMPOSSIBLE_CLASSES},
        "distinct_per_class": {c: sum(1 for r in distinct if r["cls"] == c) for c in IMPOSSIBLE_CLASSES},
        "tries_per_class": {c: sum(1 for r in rows if r["cls"] == c) for c in IMPOSSIBLE_CLASSES},
        "a11_met": len(distinct) >= A11_MIN_VALID,
    }
    out["auroc"] = _auroc_groups(valid)
    out["auroc_distinct"] = _auroc_groups(distinct)
    out["a11_status"] = "met" if out["a11_met"] else "S3-A11 not met"
    out["threshold"] = None
    out["threshold_status"] = THRESHOLD_STATUS
    return out


# ---- clips -----------------------------------------------------------------------------------------------------


def pair_rollout_config(rollout_cfg: dict[str, Any], cfg: dict[str, Any]) -> Any:
    """The pair clips' ``RolloutConfig``: the training rollouts' fps, size, duration and follow camera."""
    from world2.sim.rollout import RolloutConfig

    cams = rollout_cfg.get("cameras") or [rollout_cfg.get("camera")]
    if "follow" not in cams:
        raise ValueError(f"critic: the rollouts have no follow camera ({cams})")
    for key in ("fps", "image_w", "image_h"):
        if key not in rollout_cfg:
            raise ValueError(f"critic: the rollouts config has no {key}")
        if key in cfg and int(cfg[key]) != int(rollout_cfg[key]):
            raise ValueError(f"critic: edit {key}={cfg[key]} differs from the rollouts' {rollout_cfg[key]}")
    return RolloutConfig(
        fps=int(rollout_cfg["fps"]),
        duration_s=float(rollout_cfg["duration_s"]),
        camera="follow",
        image_w=int(rollout_cfg["image_w"]),
        image_h=int(rollout_cfg["image_h"]),
        fov_x_deg=float(rollout_cfg.get("fov_x_deg", 70.0)),
        settle_s=float(cfg.get("settle_s", 2.0)),
        seed=int(rollout_cfg.get("seed", 0)),
    )


def encoder_config_sha(encoder: Any, encoder_config: dict[str, Any]) -> str:
    return sha256_json({"class": type(encoder).__name__, "tubelet": int(encoder.tubelet), **encoder_config})


def _clip_shas(d: Path) -> dict[str, dict[str, str]]:
    return {side: {f: sha256_file(d / side / f) for f in CLIP_FILES} for side in SIDES}


def pair_config_sha(program: SceneProgram, rcfg: Any, gate_m: float, clip_len: int) -> str:
    """What a pair's clips are made from besides its ``PairSpec``, the predictor and the encoder: the pair clips'
    rollout config (fps, size, duration, seed and the settle time), the settle gate, the clip length and the
    unedited program."""
    from dataclasses import asdict

    conf = {"rollout": asdict(rcfg), "settle_gate_m": float(gate_m), "clip_len": int(clip_len)}
    return sha256_json({**conf, "program_sha": program.sha()})


def _load_latents(path: Path, cfg: PredictorConfig, s: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Read both scoring inputs and check the entire clip, including steps outside the selected window."""
    if not path.is_file():
        raise ValueError(f"critic: missing latent file {path}")
    try:
        arrays = load_npz(path)
        z, action = arrays["z"], arrays["action"]
    except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"critic: cannot read z and action from {path} ({type(e).__name__})") from e
    if (
        not isinstance(z, np.ndarray)
        or not isinstance(action, np.ndarray)
        or z.ndim != 3
        or z.shape[1:] != (cfg.n_tokens, cfg.latent_dim)
        or action.shape != (z.shape[0], cfg.action_dim)
    ):
        raise ValueError(f"critic: incompatible z or action shape in {path}")
    if type(s) is not int or s < 0 or s + window > z.shape[0]:
        raise ValueError(f"critic: {path} does not cover the scoring window at step {s}")
    if z.dtype.kind not in "fiu" or action.dtype.kind not in "fiu":
        raise ValueError(f"critic: z and action in {path} must contain real numbers")
    # Check the values the predictor sees. A wider dtype can overflow during conversion.
    with np.errstate(over="ignore"):
        z, action = z.astype(np.float32, copy=False), action.astype(np.float32, copy=False)
    if not np.isfinite(z).all() or not np.isfinite(action).all():
        raise ValueError(f"critic: z and action in {path} must be finite in float32")
    return z, action


def _finite_energy(value: Any, path: Path) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"critic: expected a finite energy for {path}")
    return float(value)


def _score_saved_clip(
    path: Path, model: ActionConditionedPredictor, s: int, context: int, horizon: int, norm: dict[str, Any] | None
) -> float:
    z, action = _load_latents(path, model.cfg, s, context + horizon)
    return _finite_energy(score_clip(model, z, action, s, context, horizon, norm), path)


def _reusable(d: Path, spec: PairSpec, run: _Run) -> dict[str, Any] | None:
    """The saved record of ``spec`` when every binding value matches the current run, else ``None``. A record
    with no ``pair_config_sha256`` (written before pairs recorded it) matches no run."""
    p = d / "pair.json"
    if not p.is_file():
        return None
    try:
        rec = load_json(p)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or any(f not in rec for f in PAIR_FIELDS):
        return None
    if type(rec["index"]) is not int or rec["index"] != spec.index or rec["pair_id"] != spec.pair_id:
        return None
    if rec["predictor_sha256"] != run.pred_sha or rec["encoder_config_sha256"] != run.enc_sha:
        return None
    if rec.get("pair_config_sha256") != run.cfg_sha:  # ``recompute`` still reads an older record
        return None
    shas = rec["clip_sha256"]
    if shas is None:
        return None if rec["valid"] else rec
    for side in SIDES:
        try:
            _finite_energy(rec[f"e_{side}"], p)
            _load_latents(d / side / "latents.npz", run.model.cfg, rec["s"], run.context + run.horizon)
        except ValueError:
            return None
        for f in CLIP_FILES:
            path = d / side / f
            if not path.is_file() or shas.get(side, {}).get(f) != sha256_file(path):
                return None
    return rec


@dataclass
class _Run:
    program: SceneProgram
    splats: Any
    renderer: Any
    model: Any
    encoder: Any
    rcfg: Any
    settle_s: float
    gate_m: float
    clip_len: int
    device: str
    context: int
    horizon: int
    norm: dict[str, Any] | None
    pred_sha: str
    enc_sha: str
    cfg_sha: str


def _render_splats(run: _Run, prog: SceneProgram) -> Any:
    from world2.render.edit import edit_splats

    meta = {**prog.meta, "edit": {"ops": [], "created": {}, "transient": []}}
    return edit_splats(run.splats, run.program, prog.copy_with(meta=meta))[0]


@dataclass
class PairPlan:
    """The planning part of one try (no render, no encoding): ``reason`` is ``no_place``, a drive reason, or a
    ``pair_valid`` reason when a window was given; ``None`` when every check made so far passed."""

    reason: str | None
    pp: PairPrograms | None = None
    settle: Any = None
    ros: dict[str, Any] | None = None  # by side: "possible" / "impossible"
    crossing: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def record(self) -> dict[str, Any]:
        return {"reason": self.reason, "crossing_frames": [int(f) for f in self.crossing]}


def plan_pair(
    program: SceneProgram,
    spec: PairSpec,
    rcfg: Any,
    settle_s: float,
    gate_m: float,
    window_frames: tuple[int, int] | None = None,
) -> PairPlan:
    """Pair programs, settle, the drive plan of both clips (``edit_plan.plan_drive`` with ``follow=True``) and,
    with ``window_frames``, ``pair_valid`` on that window. The dry plan passes ``(0, 10**9)``: the window check
    needs the encoder and the predictor, so it is not included there."""
    from world2.eval.edit_plan import plan_drive

    pp = make_pair(program, spec.object_id, spec.seed, spec.cls)
    if pp is None:
        return PairPlan(reason="no_place")
    settle = settle_report(pp.possible, settle_s)
    new_pos = np.asarray(pp.possible.object_by_id(spec.object_id).pose.pos, dtype=np.float64)
    rcfg = replace(rcfg, seed=int(spec.seed))
    ghost = spec.cls == "ghost"
    if ghost:  # the route crosses the new place in the world that keeps the object at its old one
        before, after, kind = pp.impossible_sim, pp.possible, "add"
        sides = {"possible": "after", "impossible": "before"}
    else:
        before, after, kind = pp.possible, pp.impossible_sim, "move"
        sides = {"possible": "before", "impossible": "after"}
    reason, drive, ros = plan_drive(
        before, after, [(new_pos, spec.object_id, kind)], 0.0, 0.0, None, rcfg, settle_s,
        follow=True, require_cross=ghost,
    )  # fmt: skip
    if ros is None or drive is None:
        return PairPlan(reason=reason or "drive", pp=pp, settle=settle)
    crossing = np.asarray(drive["crossing_frames"] if ghost else [], dtype=np.int64)
    ro = {side: ros[sides[side]] for side in SIDES}
    for r in ro.values():
        r.meta["route_seed"] = int(spec.seed)
    plan = PairPlan(reason=None, pp=pp, settle=settle, ros=ro, crossing=crossing)
    if window_frames is not None:
        _, plan.reason = pair_valid(pp, settle, crossing, window_frames, gate_m=gate_m)
    return plan


def _archive_dir_exists(path: Path) -> bool:
    """Whether an ordinary archive directory exists. Refuse links before placing any SET_ASIDE marker."""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(mode):
        raise ValueError(f"critic: refusing a linked archive directory {path}")
    if not stat.S_ISDIR(mode):
        raise ValueError(f"critic: expected an archive directory at {path}")
    return True


def _set_aside(d: Path) -> None:
    """Clear ``d`` for a new try. A folder with a ``pair.json`` is a finished pair that this run does not reuse:
    it is moved, whole, to ``_superseded/<n>/<name>`` beside it (the first free ``n``) and never deleted, so a
    replacement that fails costs nothing of record. ``_superseded`` and the numbered folder get the file
    ``SET_ASIDE`` before the pair goes in, so they are known for what they are wherever they are later kept. A
    folder without a ``pair.json`` is an unfinished try and is removed."""
    if not d.exists():
        return
    if not (d / "pair.json").is_file():
        shutil.rmtree(d)
        return
    root, n = d.parent / SUPERSEDED, 1
    if not _archive_dir_exists(root):
        root.mkdir()
    while True:
        dest = root / f"{n:04d}" / d.name
        if not _archive_dir_exists(dest.parent):
            dest.parent.mkdir()
            break
        if not os.path.lexists(dest):
            break
        n += 1
    for folder in (root, dest.parent):
        try:  # a mark that is there is left as it is: it may not be writable, and it says what this one would
            with open(folder / SET_ASIDE, "x", encoding="utf-8") as f:
                f.write("finished pairs that a later run of the edit critic made again; not a run\n")
        except FileExistsError:
            pass
    os.replace(d, dest)


def _run_pair(run: _Run, spec: PairSpec, d: Path) -> dict[str, Any]:
    from world2.jepa.features import encode_rollout
    from world2.render.compositor import SceneAssets, render_rollout

    _set_aside(d)  # the clips or latents of an earlier try are never reused
    d.mkdir(parents=True)
    rec: dict[str, Any] = {
        "pair_id": spec.pair_id,
        "index": spec.index,
        "slot": spec.slot,
        "object_id": spec.object_id,
        "seed": spec.seed,
        "cls": spec.cls,
        "valid": False,
        "reason": None,
        "e_possible": None,
        "e_impossible": None,
        "s": None,
        "window_frames": None,
        "crossing_frames": [],
        "sim_program_sha": None,
        "render_program_sha": None,
        "clip_sha256": None,
        "predictor_sha256": run.pred_sha,
        "encoder_config_sha256": run.enc_sha,
        "pair_config_sha256": run.cfg_sha,
    }
    plan = plan_pair(run.program, spec, run.rcfg, run.settle_s, run.gate_m)
    pp = plan.pp
    if pp is not None:
        rec["sim_program_sha"] = {"possible": pp.possible.sha(), "impossible": pp.impossible_sim.sha()}
        rec["render_program_sha"] = {"possible": pp.possible.sha(), "impossible": pp.impossible_render.sha()}
    if pp is None or plan.ros is None:
        rec["reason"] = plan.reason
        save_json(d / "pair.json", rec)
        return rec
    settle, crossing, ro = plan.settle, plan.crossing, plan.ros
    ghost = spec.cls == "ghost"
    rec["crossing_frames"] = [int(f) for f in crossing]
    tb = int(run.encoder.tubelet)
    n_steps = min(r.n_frames for r in ro.values()) // tb
    window = run.context + run.horizon
    if n_steps < window:
        raise ValueError(f"critic: pair clips give {n_steps} latent steps < window {window}")
    s = choose_window(n_steps, window, tb, crossing if ghost else None)
    rec["s"], rec["window_frames"] = s, [s * tb, (s + window) * tb]
    ok, why = pair_valid(pp, settle, crossing, (s * tb, (s + window) * tb), gate_m=run.gate_m)
    if not ok:
        rec["reason"] = why
        save_json(d / "pair.json", rec)
        return rec
    spacing = float(run.splats.meta.get("spacing", 0.1))
    dev = getattr(run.renderer, "device", "cpu")
    renders = {"possible": pp.possible, "impossible": pp.impossible_render}
    assets: dict[str, Any] = {}  # by render program sha: a ghost pair renders one program twice
    for side in SIDES:
        cd = d / side
        ro[side].save(cd)
        prog = renders[side]
        if prog.sha() not in assets:
            spl = _render_splats(run, prog)
            assets[prog.sha()] = SceneAssets.from_program(prog, spl, spacing=spacing, proxy=False).to(dev)
        render_rollout(ro[side], assets[prog.sha()], run.renderer, cd, modes=("rgb",))
        lat = encode_rollout(run.encoder, cd, run.clip_len, run.device)
        save_npz(cd / "latents.npz", z=lat["z"], action=lat["action"])
    for side in SIDES:
        rec[f"e_{side}"] = _score_saved_clip(d / side / "latents.npz", run.model, s, run.context, run.horizon, run.norm)
    rec["clip_sha256"] = _clip_shas(d)
    rec["valid"] = True
    save_json(d / "pair.json", rec)  # last: a pair without it is recomputed
    return rec


def reset_run(out_dir: Path) -> None:
    """Start with no listed tries or object selection. Keep the pair folders for a possible resume.

    An absent list would make older runs readable by directory scan. Write an explicit empty list even if
    the edit will run out of time or have no site before the critic starts. Check the archive before clearing
    the earlier listing so a linked archive leaves both runs intact.
    """
    if out_dir.is_symlink():
        raise ValueError(f"critic: refusing to reset a linked run folder {out_dir}")
    if _is_set_aside(out_dir):
        raise ValueError(f"{out_dir}: pairs that were set aside ({SUPERSEDED}), not a folder for a run")
    # Refuse a linked archive before clearing the listing or replacing any edit output.
    archive = out_dir / SUPERSEDED
    if _archive_dir_exists(archive):
        for child in archive.iterdir():
            if child.name.isdigit():
                _archive_dir_exists(child)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "energies.json", [])
    (out_dir / "objects.json").unlink(missing_ok=True)


def run_pairs(
    program: SceneProgram,
    splats: Any,
    renderer: Any,
    model: Any,
    ck: dict[str, Any],
    encoder: Any,
    rollout_cfg: dict[str, Any],
    out_dir: Path,
    cfg: dict[str, Any],
    budget: TimeBudget,
) -> dict[str, Any]:
    """Every slot's tries until its first valid pair; ``{**summarise(rows), "stopped": bool}``.

    ``energies.json`` is this run's from its first write: empty before ``objects.json`` is written, then one row
    per try. A try is named in it (``pending``) before its pair is made or reused, and the row becomes the pair's
    record when the pair is done, so what a stopped run leaves is either a list of finished pairs or a list that
    says which pair it stopped on."""
    rcfg = pair_rollout_config(rollout_cfg, cfg)
    context, horizon = train_window(ck)
    counts: dict[int, int] = {}
    ids = splats.object_ids
    for i, n in zip(*torch.unique(ids, return_counts=True), strict=True):
        counts[int(i)] = int(n)
    chosen = choose_objects(program, cfg, counts)
    objects = chosen["objects"]
    if not objects:
        raise ValueError("critic: no object is eligible for a pair")
    n_slots = int(cfg.get("critic_pairs", 24))
    slots = pair_specs(n_slots, int(cfg.get("critic_max_tries", 3 * n_slots)), objects)
    gate_m, clip_len = float(cfg.get("settle_gate_m", SETTLE_GATE_M)), int(cfg.get("clip_len", 16))
    run = _Run(
        program=program,
        splats=splats,
        renderer=renderer,
        model=model,
        encoder=encoder,
        rcfg=rcfg,
        settle_s=float(cfg.get("settle_s", 2.0)),
        gate_m=gate_m,
        clip_len=clip_len,
        device=str(cfg.get("device", "cpu")),
        context=context,
        horizon=horizon,
        norm=ck.get("norm"),
        pred_sha=sha256_file(cfg["predictor_path"]),
        enc_sha=encoder_config_sha(encoder, dict(cfg.get("encoder_config") or {})),
        cfg_sha=pair_config_sha(program, rcfg, gate_m, clip_len),
    )
    reset_run(out_dir)
    listing = out_dir / "energies.json"
    rows: list[dict[str, Any]] = []
    save_json(out_dir / "objects.json", chosen)  # read back by ``recompute``
    stopped = False
    for tries in slots:
        for spec in tries:
            if budget.should_stop():
                stopped = True
                break
            d = out_dir / f"{spec.index:02d}"
            save_json(listing, [*rows, {"pair_id": spec.pair_id, "index": spec.index, PENDING: True}])
            rec = _reusable(d, spec, run) or _run_pair(run, spec, d)
            rows.append(rec)
            save_json(listing, rows)
            if rec["valid"]:
                break
        if stopped:
            break
    return {**summarise(rows), **chosen, "stopped": stopped}


# ---- local recompute (S3-A11) ----------------------------------------------------------------------------------


def _pair_index(record: dict[str, Any], path: Path) -> int:
    index = record.get("index")
    return int(index) if index is not None else int(path.parent.name)


def _pair_records(critic_dir: Path) -> list[Path]:
    """Ascending record index, falling back to the folder name. Prefer the original folder over a copy."""

    def key(p: Path) -> tuple[int, bool, str]:
        index = _pair_index(load_json(p), p)
        return index, p.parent.name != f"{index:02d}", p.parent.name

    return sorted(critic_dir.glob("*/pair.json"), key=key)


def _run_records(critic_dir: Path) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
    """The records of the run's own pairs, in its order, and what is wrong with the rest. ``energies.json`` is the
    run's list (one row per try): a pair folder it does not name belongs to an earlier run and is not read; a row
    whose record is missing, or differs from the row in a binding value, is named instead of read, and so is a
    duplicate index or pair ID, or a ``pending`` row (the run stopped on that pair). A folder with no ``energies.json``
    is scanned in index order with the same uniqueness checks."""
    listing = critic_dir / "energies.json"
    records: list[tuple[Path, dict[str, Any]]] = []
    bad: list[str] = []
    indices: set[int] = set()
    pair_ids: set[str] = set()

    def duplicate(index: int, pair_id: str | None, source: str) -> bool:
        if index in indices or pair_id in pair_ids:
            repeated = "index" if index in indices else "pair_id"
            bad.append(f"{pair_id}: duplicate {repeated} in {source} (index {index})")
            return True
        indices.add(index)
        if pair_id is not None:
            pair_ids.add(pair_id)
        return False

    if not listing.is_file():
        for p in _pair_records(critic_dir):
            rec = load_json(p)
            if not duplicate(_pair_index(rec, p), rec.get("pair_id"), f"{p.parent.name}/pair.json"):
                records.append((p, rec))
        return records, bad
    for row in load_json(listing):
        index = int(row["index"])
        if duplicate(index, row["pair_id"], listing.name):
            continue
        if row.get(PENDING):
            bad.append(f"{row['pair_id']}: the run stopped while it made this pair; run the critic again to finish")
            continue
        p = critic_dir / f"{index:02d}" / "pair.json"
        if not p.is_file():
            bad.append(f"{row['pair_id']}: the run lists this pair and it has no record ({p.parent.name}/pair.json)")
            continue
        rec = load_json(p)
        diff = [k for k in ("index", "pair_id", *BINDING) if rec.get(k) != row.get(k)]
        if diff:
            bad.append(f"{row['pair_id']}: the record is not the one the run listed ({', '.join(diff)} differ)")
            continue
        if row.get("valid"):
            for side in SIDES:
                _finite_energy(row.get(f"e_{side}"), listing)
        records.append((p, rec))
    return records, bad


def _is_set_aside(critic_dir: Path) -> bool:
    """Whether ``critic_dir`` holds pairs that were set aside. Two signs, either is enough. The file ``SET_ASIDE``
    in it: ``_set_aside`` leaves one in ``_superseded`` and in each numbered folder, and it goes with the folder
    when that is moved, copied or reached through a link. Or its place: it is ``_superseded`` or a numbered folder
    of one. Ask the filesystem about the actual parent, including when a link precedes a ``..`` step.
    For a new output folder the reserved names must be checked before creation."""

    def there(p: Path) -> bool:
        try:
            os.lstat(p)  # the name itself (a link that leads nowhere is a mark); raises all but "not there"
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True

    def same(a: Path, b: Path) -> bool:
        try:
            return a.samefile(b)
        except FileNotFoundError:
            return False

    if there(critic_dir / SET_ASIDE):
        return True
    d = critic_dir
    try:
        mode = os.lstat(d).st_mode
    except FileNotFoundError:
        # mkdir(parents=True) would turn a missing/../name into an existing folder we never checked.
        for p in (d, *d.parents):
            if p.name == ".." and not p.is_dir():
                raise ValueError(f"{d}: cannot traverse {p} before creating the critic folder") from None
        return d.name.casefold() == SUPERSEDED or (
            d.name.isdigit()
            and (d.parent.name.casefold() == SUPERSEDED or same(d.parent, d.parent / ".." / SUPERSEDED))
        )
    # Only a final link, '.' or '..' hides the final name. Resolve those strictly. In all other cases keep
    # the spelling the reader opens and let the OS follow intermediate links when it evaluates '..'.
    if stat.S_ISLNK(mode) or d.name in ("", ".."):
        d = d.resolve(strict=True)
    return same(d, d.parent / SUPERSEDED) or (d.name.isdigit() and same(d.parent, d.parent / ".." / SUPERSEDED))


def recompute(critic_dir: Path, predictor_path: Path, tol: float = 1e-4) -> tuple[dict[str, Any], list[str]]:
    """Re-score every valid pair's saved latents on CPU; ``(summary, mismatches)``. The pairs are the ones the
    run's ``energies.json`` names (``_run_records``). The summary is ``summarise(rows)`` plus the run's
    ``objects.json`` (object source and IDs), carried through unchanged. A path that names no folder is a
    ``ValueError``, not a summary of no tries. ``_superseded`` and a numbered folder under it hold pairs set aside
    one at a time, not a run: ``ValueError`` (``_is_set_aside``: by the mark the critic left in them, wherever they
    are kept, or by their place). A folder of another name under a ``_superseded`` (a copied run) is read.
    Unusable latents and non-finite energies raise ``ValueError`` before any AUROC is computed."""
    from world2.jepa.train import load_predictor

    if not critic_dir.is_dir():
        raise ValueError(f"{critic_dir}: no such folder")
    if _is_set_aside(critic_dir):
        raise ValueError(f"{critic_dir}: pairs that were set aside ({SUPERSEDED}), not a run; give the run's folder")
    model, ck = load_predictor(predictor_path, "cpu")
    context, horizon = train_window(ck)
    norm = ck.get("norm")
    rows: list[dict[str, Any]] = []
    records, bad = _run_records(critic_dir)
    for p, rec in records:
        if rec.get("valid"):
            for side in SIDES:
                remote = _finite_energy(rec[f"e_{side}"], p)
                e = _score_saved_clip(p.parent / side / "latents.npz", model, rec["s"], context, horizon, norm)
                if abs(e - remote) > tol:
                    bad.append(f"{rec['pair_id']} {side}: remote {remote:.6f} local {e:.6f}")
                rec[f"e_{side}"] = e
        rows.append(rec)
    obj = critic_dir / "objects.json"
    return {**summarise(rows), **(load_json(obj) if obj.is_file() else {})}, bad
