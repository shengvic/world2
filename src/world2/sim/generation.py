"""The generation identity of a rollouts folder: every input that decides what rollout ``rNNNNN`` contains.

Rollout ``i`` is a function of the proxy (scene program and splats), the renderer and the settings below, and of
nothing else the stage reads: it does not depend on how many rollouts are asked for, how they are split over
processes or GPUs, or how long the run may take. So a folder of rollouts made from one generation key can be
topped up, resumed or seeded from by any run with the same key, and by no other. The key is written to
``rollouts/generation.json`` before the first rollout and checked by every path that reuses a rollout: the local
resume, seeding from an input root (``_seed_rollouts``), the shard children and the parent that finishes after
them. A mismatch or a folder with rollouts but no record is refused; no rollout is deleted, overwritten or copied.

The folder record does not vouch for the rollouts in it: a download of another run into the same folder leaves
rollouts the record does not describe. So every rollout carries its own state, ``rNNNNN/rollout_state.json``
(``world2.rollout-state/2``): the digest of the generation it was made under, the rollout's name, ``complete:
true`` and every file of the rollout with its hash (``files``; an ``.npz`` by its arrays, ``inventory``).

Nothing unfinished is ever written under a rollout's name. A writer (a render or a seed copy) makes the rollout
in a private folder of its own, ``rollouts/.rNNNNN.<random>.tmp`` (``build``), checks what it made
(``check_build``, or the source's file list for a copy), writes the finished state into it (``mark``) and gives it
its name with one rename (``install``). The rename takes a free name or an empty folder and fails on anything
else, so it both publishes the rollout whole and finds a name that was taken meanwhile: a finished rollout of this
generation there is kept and counted (another writer of the same generation made it), anything else stops the run.
No path deletes or overwrites anything under a rollout's name; a writer removes only its own build (``drop``), in
the process that made it. A build left by a killed writer stays where it is: no reader lists it (hidden folders
are not rollouts), no code deletes it, and the stage counts it (``leftovers``) for the operator to remove.

In a recorded folder a rollout counts as finished only with a finished state of this generation's digest and its
own name, exactly the files the state lists, and no symbolic link in it. A writer stops, with nothing written, on
any other non-empty folder under a rollout's name: no state, an unfinished or malformed state, another digest,
files that differ from the list, a symbolic link in place of the folder or inside it. A folder whose rollouts
carry states but that has no record is not a legacy folder: a reader stops there. A reader that makes something
from a rollout's files (the latents of ``jepa_features``) lists the folder once (``listed_rollouts``) and reads a
private copy of each rollout held to what that listing saw (``snapshot``): the folder's class (recorded or
legacy), its digest and the rollout's file list. A rollout that changed since the listing stops the reader, so
what it makes describes one version of those files. State ``world2.rollout-state/1`` (no file
list) and a ``/2`` state with ``complete: false`` read as no finished state; this module writes neither, and there
is no migration.

On a filesystem without locks two runs can be in one folder. Each installs whole rollouts or nothing, and
``install`` reads the folder record just before its rename; a second run that takes the still rollout-free folder
for another generation between that read and the rename leaves one whole rollout of the first generation under
the second's record, which the second writer refuses ("another generation") and readers skip with a warning.

``GENERATION_SCHEMA`` is the version of the generator, not only of this record. Anything that changes what a
rollout contains and is not in the key bumps it to ``world2.rollout-generation/N+1``: the MuJoCo timestep, the
controller constants, the coverage smoothing and grid geometry, the robot geometry and camera defaults, the
renderer or the video encoding. A bump makes every earlier folder read as made from other inputs. The tripwire
``tests/test_rollout_generation.py::test_simroom_trajectory_tripwire`` fails when SimRoom trajectories move.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import zipfile
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from world2.common.io import load_json, load_npz, save_json, sha256_file, sha256_json

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.sim.rollout import RolloutConfig

GENERATION_SCHEMA = "world2.rollout-generation/1"
GENERATION_FILE = "generation.json"
STATE_SCHEMA = "world2.rollout-state/2"
STATE_FILE = "rollout_state.json"
DEFAULT_CAMERAS = ("follow", "first", "orbit")
DEFAULT_MODES = ("rgb", "depth", "proxy", "seg")

# Rollouts stage keys outside ``RolloutConfig`` that change what a rollout contains. Every ``RolloutConfig`` field
# but ``camera`` is one too: index i runs ``RolloutConfig(camera=cameras[i % len(cameras)], seed=seed + i, ...)``.
CONTENT_KEYS = {
    "seed": "rollout i draws its timeline, start and camera path from seed + i",
    "cameras": "rollout i is filmed by cameras[i % len(cameras)]",
    "modes": "which videos and maps are rendered into each rollout",
    "coverage_mask": "turns the low-density floor mask on or off: where rollouts start, drive and plan",
    "coverage_min_frac": "the mask's density cut, read only when the mask is on (recorded only then)",
    "renderer": "the splat renderer; recorded as the kind it resolves to (auto becomes gsplat or cpu)",
    "renderer_eps2d": "the renderer's screen-space blur; recorded from the renderer it builds",
}
# Keys of the rollouts stage config that do not change what rollout i contains.
OPERATIONAL_KEYS = {
    "n_rollouts": "how many indices to make; rollout i does not read it, so a larger count tops a folder up",
    "shard": "which indices this process makes, not what they contain",
    "n_shards": "how the indices are split over processes",
    "n_gpus": "how many processes share the indices",
    "scene_meta": "scene facts outside the stage blocks; the rollouts stage reads none of them",
    "cache_by_proxy": "sets an outdated rollouts folder aside instead of refusing it (SimRoom)",
}


@dataclass(frozen=True)
class RolloutSettings:
    """The rollouts stage settings that decide rollout content, read from a stage config with the stage's
    defaults. ``rollout`` holds the ``RolloutConfig`` keyword arguments as the config gives them (no camera,
    no seed)."""

    seed: int
    cameras: tuple[str, ...]
    modes: tuple[str, ...]
    coverage_mask: bool
    coverage_min_frac: float
    rollout: Mapping[str, Any]

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> RolloutSettings:
        from world2.sim.occupancy import coverage_cut
        from world2.sim.rollout import RolloutConfig

        fields = RolloutConfig.__dataclass_fields__
        return cls(
            seed=int(cfg.get("seed", 0)),
            cameras=tuple(str(c) for c in cfg.get("cameras", DEFAULT_CAMERAS)),
            modes=tuple(cfg.get("modes", DEFAULT_MODES)),
            coverage_mask=bool(cfg.get("coverage_mask", True)),
            coverage_min_frac=coverage_cut(cfg),
            rollout=_plain({k: v for k, v in cfg.items() if k in fields and k not in ("camera", "seed")}),
        )

    def config(self, i: int) -> RolloutConfig:
        """The ``RolloutConfig`` of rollout ``i``."""
        from world2.sim.rollout import RolloutConfig

        return RolloutConfig(camera=self.cameras[i % len(self.cameras)], seed=self.seed + i, **self.rollout)

    def identity(self) -> dict[str, Any]:
        """The settings as recorded: effective values (defaults filled in), JSON types."""
        rc = {k: v for k, v in asdict(self.config(0)).items() if k not in ("camera", "seed")}
        out: dict[str, Any] = {
            "seed": self.seed,
            "cameras": list(self.cameras),
            "modes": [str(m) for m in self.modes],
            "coverage_mask": self.coverage_mask,
            **rc,
        }
        if self.coverage_mask:
            out["coverage_min_frac"] = self.coverage_min_frac
        # canonical first: a NumPy scalar reads as the value it holds, and a non-finite one is refused by its name
        return dict(json.loads(json.dumps(_canonical(out, "settings"))))


def splats_content_sha256(splats: GaussianSet) -> str:
    """Content hash of a splat set (tensor names, dtypes, shapes, values and ``meta``). ``splats.pt`` bytes are not
    used: ``torch.save`` writes different bytes for the same tensors on every save."""
    h = hashlib.sha256()
    for name, t in sorted(splats.tensors().items()):
        a = np.ascontiguousarray(t.detach().cpu().numpy())
        h.update(json.dumps([name, a.dtype.str, list(a.shape)]).encode())
        h.update(a.data)
    h.update(sha256_json(dict(splats.meta)).encode())
    return h.hexdigest()


def renderer_identity(renderer: Any) -> dict[str, Any]:
    """The renderer's kind and the attributes that change the rendered image."""
    from world2.eval.relocalize_real import renderer_settings
    from world2.render.edit_clips import renderer_kind

    return {"kind": renderer_kind(renderer), **renderer_settings(renderer)}


def generation_key(
    program: SceneProgram, splats: GaussianSet, renderer: Any, settings: RolloutSettings
) -> dict[str, Any]:
    """The generation key of the rollouts these inputs make."""
    key = {
        "schema": GENERATION_SCHEMA,
        "proxy": {"program_sha": program.sha(), "splats_content_sha256": splats_content_sha256(splats)},
        "renderer": renderer_identity(renderer),
        "settings": settings.identity(),
    }
    return canonical(json.loads(json.dumps(key)))


def canonical(key: Mapping[str, Any]) -> dict[str, Any]:
    """``key`` with one form per number, as ``key_differences`` compares them: a NumPy scalar becomes the Python
    value it holds, and a float with an integer value becomes that integer (``1.0`` reads as ``1``). A non-finite
    number is refused (``RuntimeError`` naming the field): NaN equals nothing, not even itself, so a key holding
    one could neither be resumed nor refused."""
    return dict(_canonical(key, ""))


def _plain(obj: Any) -> Any:
    """A setting as the plain Python value its key records, which is also what a shard child reads from its JSON
    config. A setting may arrive as a NumPy scalar, and the rollout has to be made from the number in the key:
    ``np.float32(0.85)`` at 10 fps is 8 frames in ``float32`` arithmetic and 9 as a child reads it. Nothing else
    changes: a Python value, an integral float included, stays as it is."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_plain(v) for v in obj)
    return obj


def _canonical(obj: Any, path: str) -> Any:
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, Mapping):
        return {str(k): _canonical(v, f"{path}.{k}" if path else str(k)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RuntimeError(
                f"rollouts: {path or 'the generation key'} is {obj}, a non-finite number; a generation key holds "
                "finite numbers only. Nothing was written. Set a finite value."
            )
        return int(obj) if obj.is_integer() else obj
    return obj


def generation_digest(key: Mapping[str, Any]) -> str:
    """The digest of a generation key, the same for every key ``key_differences`` reads as equal: the
    ``generation_sha256`` of the stage metrics and of every rollout state."""
    return sha256_json(canonical(key))


def check_manifest_generation(folder: Path, manifest: Mapping[str, Any]) -> None:
    """Check the link from a finished run to its rollout folder, independently of each rollout's state.

    A pull can replace the manifest and metrics together while leaving an internally consistent older tree.
    A legacy manifest makes no digest claim. A run that made one cannot fall back to legacy on a missing file.
    """
    from world2.kaggle.artifacts import FINISHED

    if manifest.get("status") not in FINISHED:
        return
    metrics = manifest.get("metrics", {})
    if not isinstance(metrics, Mapping):
        raise RuntimeError(f"rollouts: invalid manifest metrics in {folder.parent}")
    if "generation_sha256" not in metrics:
        return
    path = folder / GENERATION_FILE
    try:
        key = load_json(path)
        if isinstance(key, dict) and generation_digest(key) == metrics["generation_sha256"]:
            return
    except (OSError, ValueError, RuntimeError) as e:
        raise RuntimeError(
            f"rollouts: cannot verify the manifest's generation_sha256 against {path} ({type(e).__name__})"
        ) from e
    raise RuntimeError(
        f"rollouts: the manifest's generation_sha256 does not match {path}. "
        "Pull the entire run into a fresh folder or rerun rollouts with this folder's settings."
    )


def recorded_differences(folder: Path, key: Mapping[str, Any]) -> list[str] | None:
    """``None`` when ``folder`` has no generation record, else the fields where its record differs from ``key``
    (names, never values; empty when they are the same)."""
    from world2.eval.relocalize_real import key_differences

    path = folder / GENERATION_FILE
    if not path.is_file():
        return None
    return key_differences(load_json(path), key)


def made_from_proxy(folder: Path, program: SceneProgram, splats: GaussianSet, stage: str) -> tuple[bool, str]:
    """Hold a reader of the rollouts folder ``folder`` to the proxy the rollouts were made from: ``(True, "")``
    when the folder's generation record names this proxy (scene program and splat content), ``(False, reason)``
    when the folder has no record (made before records existed: nothing names its proxy), and ``RuntimeError`` naming
    the fields (never values) when the record names another. The renderer and the rollout settings are not
    compared: a reader does not make the rollouts again."""
    from world2.eval.relocalize_real import key_differences

    path = folder / GENERATION_FILE
    if not path.is_file():
        return False, f"the rollouts input has no generation record ({GENERATION_FILE}), so nothing names its proxy"
    rec = load_json(path)
    recorded = rec.get("proxy") if isinstance(rec, Mapping) else None
    own = {"program_sha": program.sha(), "splats_content_sha256": splats_content_sha256(splats)}
    diffs = key_differences({"proxy": recorded}, {"proxy": own})
    if diffs:
        raise RuntimeError(
            f"{stage}: the rollouts input {folder} was made from another proxy than this stage's ({_fields(diffs)}), "
            "so its rollouts, and the latents and checkpoint made from them, describe another world than the one "
            "this stage would evaluate in. The stage stopped before any metric. Nothing was changed. Run with the "
            "proxy the rollouts were made from, or make rollouts, features and a checkpoint from this proxy."
        )
    return True, ""


def _fields(diffs: list[str], limit: int = 8) -> str:
    more = f" and {len(diffs) - limit} more" if len(diffs) > limit else ""
    return ", ".join(diffs[:limit]) + more


def _mismatch(done_dir: Path, diffs: list[str]) -> RuntimeError:
    return RuntimeError(
        f"rollouts: {done_dir} holds rollouts made from other inputs ({_fields(diffs)}); making the rest with "
        "this run's inputs would mix two generations in one folder. No rollout was deleted or overwritten. Run in "
        f"a fresh workspace, move that folder aside, or rerun with the inputs recorded in its {GENERATION_FILE}."
    )


def claim(done_dir: Path, key: Mapping[str, Any]) -> None:
    """Make ``done_dir`` (a run's ``rollouts/`` folder) hold rollouts of ``key`` only. A folder with no rollout
    folder takes ``key`` as its record (a record there describes no rollout, so it is replaced); a folder with
    rollouts must record ``key``, else ``RuntimeError``: no record (made before records existed) or another
    key. Nothing is deleted, and no rollout is overwritten. Over no rollout, a record equal to ``key`` in another
    number form (``1.0`` for ``1``) is written again in the one form, so the stage's
    ``generation_sha256`` is the digest of the stored record."""
    diffs = recorded_differences(done_dir, key)
    if _rollout_dirs(done_dir, done=_WRITER):
        if diffs is None:
            raise RuntimeError(
                f"rollouts: {done_dir} holds rollouts but no generation record ({GENERATION_FILE}), so nothing "
                "shows they were made from this run's inputs. No rollout was deleted or overwritten. Run in a fresh "
                "workspace or move that folder aside."
            )
        if diffs:
            raise _mismatch(done_dir, diffs)
        return
    if diffs != [] or sha256_json(load_json(done_dir / GENERATION_FILE)) != generation_digest(key):
        save_json(done_dir / GENERATION_FILE, canonical(key))


def check_shard(done_dir: Path, key: Mapping[str, Any]) -> None:
    """A shard child's check: the parent wrote the record before launching it, and the child's inputs (its own
    renderer included) must give the same key. A child never writes the record."""
    diffs = recorded_differences(done_dir, key)
    if diffs is None:
        raise RuntimeError(
            f"rollouts: {done_dir} has no generation record ({GENERATION_FILE}); a shard writes into a folder only "
            "after its parent recorded the generation there. No rollout was deleted or overwritten."
        )
    if diffs:
        raise _mismatch(done_dir, diffs)


def check_source(prev: Path, key: Mapping[str, Any]) -> None:
    """Raise ``RuntimeError`` unless the rollouts folder ``prev`` of an input root records ``key``."""
    diffs = recorded_differences(prev, key)
    if diffs is None:
        raise RuntimeError(
            f"rollouts: the finished rollouts under the input root {prev} have no generation record "
            f"({GENERATION_FILE}), so nothing shows they were made from this run's inputs. Nothing was copied. "
            "Remove that root from this run's inputs (dataset_sources, WORLD2_INPUT_ROOTS)."
        )
    if diffs:
        raise RuntimeError(
            f"rollouts: the finished rollouts under the input root {prev} were made from other inputs "
            f"({_fields(diffs)}). Nothing was copied. Remove that root from this run's inputs (dataset_sources, "
            f"WORLD2_INPUT_ROOTS) or rerun with the inputs recorded in its {GENERATION_FILE}."
        )


def npz_sha256(path: Path) -> str:
    """Hash of an ``.npz`` by its arrays (names, dtypes, shapes, values), not by the zip container's bytes, so the
    container (stored or deflated, the zlib that wrote it) does not enter it. The latent source record hashes
    ``rollout.npz`` by the same rule. The shape is the array's own (a scalar is ``[]``, not the ``[1]`` a
    contiguous copy has) and the dtype is its full description (the fields of a record dtype, not only its size);
    for an array of one or more dimensions with a plain dtype, which is all a rollout holds, both read as before."""
    h = hashlib.sha256()
    for name, a in sorted(load_npz(path).items()):
        dtype = np.lib.format.dtype_to_descr(a.dtype)
        h.update(json.dumps([name, dtype, list(a.shape)]).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _file_sha256(p: Path) -> str:
    if p.suffix == ".npz":
        try:
            return npz_sha256(p)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):
            return "bytes:" + sha256_file(p)  # not an array archive: read by its bytes
    return sha256_file(p)


def _links(rdir: Path) -> list[str]:
    """The symbolic links in rollout ``rdir``, as paths relative to it (a linked folder is named, not entered)."""
    return sorted(p.relative_to(rdir).as_posix() for p in rdir.rglob("*") if p.is_symlink())


def inventory(rdir: Path) -> dict[str, str]:
    """``{path: hash}`` of every file in rollout ``rdir`` but its state: paths relative to ``rdir`` with ``/``, an
    ``.npz`` hashed by its arrays (``npz_sha256``), any other file by its bytes. What a state lists, and what it is
    compared with."""
    out: dict[str, str] = {}
    for p in sorted(rdir.rglob("*")):
        rel = p.relative_to(rdir)
        if rel.as_posix() == STATE_FILE:
            continue
        if p.is_file():
            out[rel.as_posix()] = _file_sha256(p)
    return out


_BUILD_NAME = re.compile(r"\.r\d{5}\.[0-9a-f]{16}\.tmp")  # the name ``build`` gives


def build(done_dir: Path, name: str) -> Path:
    """A new private folder in ``done_dir`` in which one writer makes rollout ``name``: hidden, so no reader lists
    it, and with a random part, so no two writers share one. It gets its name from ``install``; the process that
    made it removes it with ``drop``."""
    bdir = done_dir / f".{name}.{secrets.token_hex(8)}.tmp"
    os.mkdir(bdir)
    return bdir


def drop(bdir: Path) -> None:
    """Remove a build of this process (nothing to do after ``install`` gave it its name). Never called on anything
    but the caller's own ``build``."""
    shutil.rmtree(bdir, ignore_errors=True)


def leftovers(done_dir: Path) -> list[Path]:
    """The builds in ``done_dir`` that no writer finished (a writer was killed before it could remove its own).
    They are not rollouts, no reader lists them and no code deletes them; the stage counts them and the operator
    may delete them when no run is at work in the folder. Only a folder named as ``build`` names one counts: another
    hidden folder is not a writer's."""
    if not done_dir.is_dir():
        return []
    return sorted(p for p in done_dir.iterdir() if _BUILD_NAME.fullmatch(p.name) and p.is_dir() and not p.is_symlink())


def check_build(bdir: Path, modes: Iterable[str], name: str) -> None:
    """Raise ``RuntimeError`` unless the build ``bdir`` of rollout ``name`` holds what the recorder and the
    renderer make for ``modes``, each as an ordinary non-empty file or folder: ``rollout.npz``, ``cameras.json``,
    ``meta.json`` and ``render_meta.json``; for ``rgb`` or ``depth`` the RGB video (exactly one of ``rgb.mp4`` and
    the frame folder ``rgb/``) and ``depth.npz``; for ``proxy`` exactly one of ``proxy.mp4`` and ``proxy/``; for
    ``seg`` ``seg.npz``. A writer that returned without its output is found here, before the rollout gets a
    state."""
    wanted = set(modes)

    def is_file(n: str) -> bool:
        p = bdir / n
        return p.is_file() and not p.is_symlink() and p.stat().st_size > 0

    def is_frames(n: str) -> bool:
        p = bdir / n
        return p.is_dir() and not p.is_symlink() and any(p.iterdir())

    files = ["rollout.npz", "cameras.json", "meta.json", "render_meta.json"]
    videos = []
    if wanted & {"rgb", "depth"}:
        videos.append("rgb")
        files.append("depth.npz")
    if "proxy" in wanted:
        videos.append("proxy")
    if "seg" in wanted:
        files.append("seg.npz")
    wrong = [f"{n} (missing or empty)" for n in files if not is_file(n)]
    for v in videos:
        video, frames = os.path.lexists(bdir / f"{v}.mp4"), os.path.lexists(bdir / v)
        if video and frames:
            wrong.append(f"both {v}.mp4 and {v}/ (one video or one frame folder, not both)")
        elif not (is_file(f"{v}.mp4") or is_frames(v)):
            wrong.append(f"{v}.mp4 or the frame folder {v}/ (missing or empty)")
    if wrong:
        raise RuntimeError(
            f"rollouts: {name} was made without what modes {sorted(wanted)} need: {_fields(wrong)}. It was not "
            f"given its name, so no reader takes it for a rollout; this run's build of it is removed. No rollout "
            "was deleted or overwritten."
        )


def mark(rdir: Path, digest: str, *, name: str | None = None, files: Mapping[str, str] | None = None) -> None:
    """Write the state of the finished rollout in ``rdir``, atomically: this generation's ``digest``, the
    rollout's ``name`` (by default the folder's; a build passes the name it is to take) and every file with its
    hash (``files``, by default the folder's ``inventory``). There is no unfinished state: a writer calls this
    once, after its last file, in its private build."""
    save_json(
        rdir / STATE_FILE,
        {
            "schema": STATE_SCHEMA,
            "generation_sha256": digest,
            "name": rdir.name if name is None else name,
            "complete": True,
            "files": dict(inventory(rdir) if files is None else files),
        },
    )


def _plain_name(name: object) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and "/" not in name and "\\" not in name


def _state(rdir: Path) -> dict[str, Any] | None:
    """Rollout ``rdir``'s state when it is a well-formed finished ``world2.rollout-state/2`` state, else ``None``.
    Every path in it is a plain relative path inside the rollout, so no state can name a file elsewhere."""
    p = rdir / STATE_FILE
    try:
        s = load_json(p) if p.is_file() and not p.is_symlink() else None
    except (OSError, ValueError):
        return None
    if not isinstance(s, Mapping) or s.get("schema") != STATE_SCHEMA or s.get("complete") is not True:
        return None
    if not isinstance(s.get("generation_sha256"), str) or not isinstance(s.get("name"), str):
        return None
    files = s.get("files")
    if not isinstance(files, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) and all(_plain_name(part) for part in k.split("/"))
        for k, v in files.items()
    ):
        return None
    return dict(s)


def blank(rdir: Path) -> bool:
    """A rollout folder that holds nothing: gone or empty. It counts as not made yet, and ``install`` replaces
    it."""
    try:
        return not any(rdir.iterdir())
    except FileNotFoundError:
        return True


def _differences(recorded: Mapping[str, str], actual: Mapping[str, str]) -> str:
    """Where the files ``actual`` differ from those a state lists, by kind (``changed: ...; missing: ...; extra:
    ...``); empty when they are the same."""
    changed = sorted(k for k in recorded.keys() & actual.keys() if recorded[k] != actual[k])
    missing = sorted(recorded.keys() - actual.keys())
    extra = sorted(actual.keys() - recorded.keys())
    kinds = (("changed", changed), ("missing", missing), ("extra", extra))
    return "; ".join(f"{kind}: {_fields(names)}" for kind, names in kinds if names)


def _verdict(d: Path, digest: str) -> tuple[bool, str | None]:
    """``(finished, problem)`` of rollout folder ``d`` read against this generation's ``digest``. ``problem``
    names the rollout and what stops a run there; ``(False, None)`` is a blank folder, not made yet."""
    if blank(d):
        return False, None
    links = _links(d)
    if links:
        return False, f"{d.name} (symbolic links: {_fields(links)})"
    s = _state(d)
    if s is None:
        if os.path.lexists(d / STATE_FILE):
            return False, f"{d.name} ({STATE_FILE} is not a finished {STATE_SCHEMA} state)"
        return False, f"{d.name} (no {STATE_FILE})"
    if s["generation_sha256"] != digest:
        return False, f"{d.name} (another generation)"
    if s["name"] != d.name:
        return False, f"{d.name} (its state is {s['name']}'s)"
    diff = _differences(s["files"], inventory(d))
    return (False, f"{d.name} ({diff})") if diff else (True, None)


def install(bdir: Path, rdir: Path, digest: str) -> bool:
    """Give the finished build ``bdir`` its name ``rdir`` with one rename, which takes a free name or an empty
    folder and fails on anything else: the rollout appears whole or not at all, and nothing under ``rdir`` is
    deleted or overwritten. ``True`` when the build was installed; ``False`` when ``rdir`` already holds a
    finished rollout of this generation (another writer of the same generation made it), which is kept, and the
    caller drops its build. ``RuntimeError`` with nothing installed when the folder's record is no longer this
    generation's (another run took the folder after this one claimed it) or when ``rdir`` holds anything else."""
    record = rdir.parent / GENERATION_FILE
    try:
        recorded = generation_digest(load_json(record)) if record.is_file() else None
    except (OSError, ValueError):
        recorded = None
    if recorded != digest:
        raise RuntimeError(
            f"rollouts: the generation record changed in {rdir.parent} after this run claimed it ({GENERATION_FILE} "
            f"is gone, unreadable or another generation's), so {rdir.name} was not installed and nothing under a "
            "rollout's name was changed. Another run is at work in this folder (a filesystem without locks lets a "
            "second run in); let it finish, then run in a fresh workspace or with that folder's inputs."
        )
    try:
        os.rename(bdir, rdir)
        return True
    except OSError:
        if not os.path.lexists(rdir):
            raise
    if rdir.is_symlink() or not rdir.is_dir():
        problem: str | None = f"{rdir.name} is a symbolic link or a file, not a rollout folder"
    else:
        finished, problem = _verdict(rdir, digest)
        if finished:
            return False
    raise RuntimeError(
        f"rollouts: {rdir.parent} changed after this run read it: {problem or rdir.name + ' (in use)'} holds the "
        "name this run's rollout was to take. Nothing under it was changed and this run's rollout was not "
        "installed. Another writer is at work in this folder (a filesystem without locks lets a second run in) or "
        "files were put there by hand; let the other run finish, then rerun."
    )


_WRITER = "No rollout was deleted or overwritten."
_SOURCE = "Nothing was copied."
_READER = "Nothing was read, written or deleted."


def _rollout_dirs(folder: Path, names: Iterable[str] | None = None, *, done: str = _READER) -> list[Path]:
    """The rollout folders of ``folder`` (or those of ``names`` that exist), in name order: its ordinary
    directories but the hidden ones (a writer's private build is not a rollout). A symbolic link under a
    rollout's name raises ``RuntimeError`` (``done`` says what the caller did not do): a rollout is an ordinary
    folder, so that what its state lists is what is read, copied and kept."""
    if not folder.is_dir():
        return []
    entries = sorted(folder.iterdir()) if names is None else [folder / n for n in names]
    entries = [p for p in entries if not p.name.startswith(".")]
    links = [p.name for p in entries if p.is_symlink() and not p.is_file()]
    if links:
        raise RuntimeError(
            f"rollouts: {folder} holds a link where a rollout folder belongs: "
            f"{_fields([f'{n} is a symbolic link' for n in links])}. A rollout is an ordinary folder of ordinary "
            f"files, so that what its state lists is what is read and copied. {done} Put the folder itself there or "
            "move the link away."
        )
    return [p for p in entries if p.is_dir()]


def rollout_states(
    folder: Path, digest: str, *, names: list[str] | None = None, source: bool = False
) -> dict[str, bool]:
    """``{name: finished}`` for every rollout folder in the recorded rollouts folder ``folder`` (or those of
    ``names`` that exist), read against this generation's ``digest``: a finished state of this generation and this
    name with exactly the files it lists is finished; a blank (empty) folder is not made yet. Anything else stops
    the run (``RuntimeError`` naming each rollout and, where files differ, the files): no state, a state that is
    not a finished one, another generation's digest, another rollout's state, files that changed, went missing or
    were added, or a symbolic link in the rollout or in its place. Nothing is deleted. ``source`` words the message
    for an input root that is being seeded from."""
    out: dict[str, bool] = {}
    bad: list[str] = []
    for d in _rollout_dirs(folder, names, done=_SOURCE if source else _WRITER):
        finished, problem = _verdict(d, digest)
        if problem:
            bad.append(problem)
        else:
            out[d.name] = finished
    if bad:
        what = (
            "A rollout with no state was written before per-rollout state existed (or before "
            f"{STATE_SCHEMA}), by another writer or by hand; a state that is not a finished one was not "
            "left by this writer, which writes only finished ones; a rollout of another generation was made from "
            "other inputs than "
            f"the {GENERATION_FILE} there records (a download of another run into the same folder leaves both); a "
            "rollout whose files changed, went missing or were added no longer holds what its state lists; a "
            "symbolic link makes a rollout hold something its state does not list."
        )
        if source:
            raise RuntimeError(
                f"rollouts: the input root's rollouts folder {folder} holds rollouts its {GENERATION_FILE} does "
                f"not describe: {_fields(bad)}. {what} {_SOURCE} Remove that root from this run's inputs "
                "(dataset_sources, WORLD2_INPUT_ROOTS) or move those rollouts away."
            )
        raise RuntimeError(
            f"rollouts: {folder} holds rollouts its {GENERATION_FILE} does not describe: {_fields(bad)}. {what} "
            f"{_WRITER} Move those rollouts away, or pull each run into its own folder (one --dest per suffix) "
            "and run in a fresh workspace."
        )
    return out


def copy_rollout(src: Path, dst: Path, digest: str) -> bool:
    """Seed one finished rollout of this generation: copy every entry ``src``'s state lists into a private build,
    compare the copy with that list, write the finished state (the source's list) and ``install`` it as ``dst``.
    ``True`` when the copy was installed, ``False`` when ``dst`` held a finished rollout of this generation
    already. A source that is not finished under ``digest`` or holds a symbolic link raises ``RuntimeError``
    before anything is written; a copy that is cut off or lands different from the list raises with nothing under
    ``dst``, and the next run copies it again."""
    s = _state(src)
    links = _links(src)
    if src.is_symlink() or links or s is None or s["generation_sha256"] != digest or s["name"] != src.name:
        raise RuntimeError(
            f"rollouts: {src} is not a finished rollout of this generation (its {STATE_FILE} is missing, malformed, "
            "not a finished state, of another generation or of another rollout, or the rollout holds symbolic "
            f"links{': ' + _fields(links) if links else ''}). {_SOURCE} Remove that root from this run's inputs "
            "(dataset_sources, WORLD2_INPUT_ROOTS)."
        )
    files: dict[str, str] = dict(s["files"])
    bdir = build(dst.parent, dst.name)
    try:
        for n in sorted({f.split("/", 1)[0] for f in files}):
            if (src / n).is_dir():
                shutil.copytree(src / n, bdir / n)
            else:
                shutil.copy2(src / n, bdir / n)
        diff = _differences(files, inventory(bdir))
        if diff or _links(bdir):
            raise RuntimeError(
                f"rollouts: the copy of {src} for {dst.parent} is not what its source's state lists: {dst.name} "
                f"({diff or 'symbolic links'}). Nothing was put under {dst.name}; the next run copies it again. "
                "No rollout was deleted."
            )
        mark(bdir, digest, name=dst.name, files=files)
        return install(bdir, dst, digest)
    finally:
        drop(bdir)


@dataclass(frozen=True)
class Listing:
    """What one reader saw when it listed a rollouts folder: the class of the folder and, for a recorded folder,
    what each finished rollout held. ``snapshot`` holds a rollout to it, so a rollout that changes class or
    content after the listing is not read as the one that was listed."""

    folder: Path
    dirs: list[Path]  # the finished rollouts, in name order
    digest: str | None  # the digest of the folder's record; None for a folder from before records
    files: dict[str, dict[str, str]]  # rollout name -> the file list of its state (empty for a legacy folder)


def listed_rollouts(folder: Path) -> Listing:
    """The rollouts a stage may read as its input from the rollouts folder ``folder``, with what the listing
    saw. In a recorded folder, those finished under its record (rollouts of another generation, with no state or
    unfinished are skipped with a warning); a finished rollout of the record whose files differ from its state's
    list stops the reader (``RuntimeError``), which reads, writes and deletes nothing. In a legacy folder (no
    record and no rollout state), those with an RGB video or frame folder, as before records existed; rollout
    states without a record stop the reader."""
    dirs = _rollout_dirs(folder)
    if not (folder / GENERATION_FILE).is_file():
        stated = [d.name for d in dirs if os.path.lexists(d / STATE_FILE)]
        if stated:
            raise RuntimeError(
                f"rollouts: {folder} holds rollouts with a {STATE_FILE} ({_fields(stated)}) but no "
                f"{GENERATION_FILE}: it is not a folder made before records existed, and nothing says which "
                f"generation those states name. Nothing was read, written or deleted. Restore its {GENERATION_FILE} "
                "(pull that run again into a fresh folder) or read a run that holds one."
            )
        return Listing(folder, [d for d in dirs if (d / "rgb.mp4").exists() or (d / "rgb").exists()], None, {})
    digest = generation_digest(load_json(folder / GENERATION_FILE))
    out: list[Path] = []
    files: dict[str, dict[str, str]] = {}
    bad: list[str] = []
    skipped: list[str] = []
    for d in dirs:
        s = _state(d)
        if s is not None and s["generation_sha256"] == digest:
            finished, problem = _verdict(d, digest)
            if finished:
                out.append(d)
                files[d.name] = dict(s["files"])
            else:
                bad.append(str(problem))
        elif not blank(d):
            skipped.append(d.name)
    if bad:
        raise RuntimeError(
            f"rollouts: {folder} holds finished rollouts that do not hold what their state lists: {_fields(bad)}. "
            "Files were swapped in, removed or added after the rollout was finished. Nothing was read, written or "
            "deleted. Pull that run again into a fresh folder, or make the rollouts again in a fresh workspace."
        )
    if skipped:
        log.warning(
            "%s: %d rollouts are not finished under its %s and are not read: %s",
            folder,
            len(skipped),
            GENERATION_FILE,
            _fields(skipped),
        )
    return Listing(folder, out, digest, files)


def finished_rollouts(folder: Path) -> list[Path]:
    """The finished rollouts of ``listed_rollouts(folder)``, for a reader that makes nothing from their files."""
    return listed_rollouts(folder).dirs


def _since_listing(rdir: Path, listing: Listing) -> str:
    """Why rollout ``rdir`` is no longer the rollout ``listing`` saw ("" when it still is): the folder's class,
    its generation, and the rollout's own state and file list. File contents are compared on the copy."""
    record, state = listing.folder / GENERATION_FILE, rdir / STATE_FILE
    if rdir.is_symlink() or not rdir.is_dir():
        return "no longer an ordinary folder"
    if listing.digest is None:  # listed as a folder from before records: it must still be one
        if os.path.lexists(record):
            return f"the folder gained a {GENERATION_FILE}"
        return f"it gained a {STATE_FILE}" if os.path.lexists(state) else ""
    if rdir.name not in listing.files:
        return "not a rollout this run listed as finished"
    try:
        digest = generation_digest(load_json(record)) if record.is_file() and not record.is_symlink() else None
    except (OSError, ValueError, TypeError):
        digest = None
    if digest is None:
        return f"the folder's {GENERATION_FILE} is gone or cannot be read"
    if digest != listing.digest:
        return f"the folder's {GENERATION_FILE} names another generation"
    links = _links(rdir)
    if links:
        return f"symbolic links: {_fields(links)}"
    s = _state(rdir)
    if s is None or s["name"] != rdir.name:
        return f"no finished {STATE_SCHEMA} state of its own"
    if s["generation_sha256"] != digest:
        return "a state of another generation"
    return "" if dict(s["files"]) == listing.files[rdir.name] else "its state lists other files"


def snapshot(rdir: Path, dest: Path, names: Iterable[str], *, reader: str, listing: Listing) -> Path:
    """Copy the entries ``names`` of rollout ``rdir`` into ``dest / rdir.name`` and return that folder, for a
    reader that makes something from a rollout and records what it was made from: both then come from this one
    copy, so files replaced in the rollout while the reader works cannot give a product of one version under
    the record of another.

    The copy is held to ``listing``, what the reader saw when it chose its rollouts. A rollout of a recorded
    folder must still stand under the same record with the same finished state and no symbolic link, and the
    copied entries must be what that state listed; a rollout of a folder from before records must still have
    neither a record nor a state, and is copied unchecked (nothing lists its files). Anything else raises
    ``RuntimeError`` (``reader`` names the stage) with the copy removed: the rollout changed after it was
    listed. Nothing in the rollouts folder is written or deleted."""
    wanted = set(names)
    problem = _since_listing(rdir, listing)
    out = dest / rdir.name
    if not problem:
        out.mkdir(parents=True)
        for n in sorted(wanted):
            p = rdir / n
            if p.is_dir() and not p.is_symlink():
                shutil.copytree(p, out / n)
            elif p.is_file() and not p.is_symlink():
                shutil.copy2(p, out / n)
        if listing.digest is not None:
            listed = {k: v for k, v in listing.files[rdir.name].items() if k.split("/", 1)[0] in wanted}
            problem = _differences(listed, inventory(out))
            if problem:
                shutil.rmtree(out)
    if problem:
        raise RuntimeError(
            f"{reader}: a rollout of {rdir.parent} is not what this run listed: {rdir.name} ({problem}). It changed "
            "after this run listed it (a record or state removed or added, files swapped in, removed or added, or "
            "a link put there), so nothing made from it was written. Nothing was deleted. Pull that run again into "
            "a fresh folder, or make the rollouts again in a fresh workspace."
        )
    return out
