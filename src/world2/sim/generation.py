"""The generation identity of a rollouts folder: every input that decides what rollout ``rNNNNN`` contains.

Rollout ``i`` is a function of the proxy (scene program and splats), the renderer and the settings below, and of
nothing else the stage reads: it does not depend on how many rollouts are asked for, how they are split over
processes or GPUs, or how long the run may take. So a folder of rollouts made from one generation key can be
topped up, resumed or seeded from by any run with the same key, and by no other. The key is written to
``rollouts/generation.json`` before the first rollout and checked by every path that reuses a rollout: the local
resume, seeding from an input root (``_seed_rollouts``), the shard children and the parent that finishes after
them. A mismatch or a folder with rollouts but no record is refused; no rollout is deleted, overwritten or copied.

The folder record does not vouch for the rollouts in it: a download of another run into the same folder, or a
writer killed half way, leaves rollouts the record does not describe. So every rollout carries its own state,
``rNNNNN/rollout_state.json`` (``world2.rollout-state/2``): the digest of the generation it was made under, the
rollout's name and ``complete``. A writer (a render or a seed copy) writes ``complete: false`` first, with the
names it writes (``writes``), then the rollout's files, then ``complete: true`` last, with every file of the
rollout and its hash (``files``; an ``.npz`` by its arrays, ``inventory``). In a recorded folder a rollout counts
as finished only with ``complete: true``, this generation's digest, its own name and exactly the files its state
lists. A rollout with no state, another digest, files that differ from its list, or (unfinished) a file its writer
does not make stops the run before anything is written; a run makes an unfinished rollout again only after
removing what its writer makes (``clear``), and refuses with nothing deleted when the rollout changed after it was
read. A folder whose rollouts carry states but that has no record is not a legacy folder: a reader stops there.
A reader that makes something from a rollout's files (the latents of ``jepa_features``) reads a private copy of
them checked against the state (``snapshot``), so what it makes describes one version of those files.
State ``world2.rollout-state/1`` (no file list) reads as no state; there is no migration.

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
# What the rollouts stage's writers put in a rollout folder: ``Rollout.save`` (rollout.npz, cameras.json,
# meta.json) and ``render_rollout`` (rgb.mp4 and proxy.mp4, or the PNG folders rgb/ and proxy/ where H.264 is
# missing; depth.npz, seg.npz, render_meta.json). An unfinished rollout is made again after these are removed.
RECORDER_FILES = frozenset(
    {
        "cameras.json",
        "depth.npz",
        "meta.json",
        "proxy",
        "proxy.mp4",
        "render_meta.json",
        "rgb",
        "rgb.mp4",
        "rollout.npz",
        "seg.npz",
    }
)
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
        from world2.sim.rollout import RolloutConfig

        fields = RolloutConfig.__dataclass_fields__
        min_frac = cfg.get("coverage_min_frac")
        return cls(
            seed=int(cfg.get("seed", 0)),
            cameras=tuple(str(c) for c in cfg.get("cameras", DEFAULT_CAMERAS)),
            modes=tuple(cfg.get("modes", DEFAULT_MODES)),
            coverage_mask=bool(cfg.get("coverage_mask", True)),
            coverage_min_frac=0.1 if min_frac is None else float(min_frac),
            rollout={k: v for k, v in cfg.items() if k in fields and k not in ("camera", "seed")},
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
        return dict(json.loads(json.dumps(out)))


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


def recorded_differences(folder: Path, key: Mapping[str, Any]) -> list[str] | None:
    """``None`` when ``folder`` has no generation record, else the fields where its record differs from ``key``
    (names, never values; empty when they are the same)."""
    from world2.eval.relocalize_real import key_differences

    path = folder / GENERATION_FILE
    if not path.is_file():
        return None
    return key_differences(load_json(path), key)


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
    number form (``1.0`` for ``1``, as written before 2026-12-14) is written again in the one form, so the stage's
    ``generation_sha256`` is the digest of the stored record."""
    diffs = recorded_differences(done_dir, key)
    if any(p.is_dir() for p in done_dir.iterdir()):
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
    ``rollout.npz`` by the same rule."""
    h = hashlib.sha256()
    for name, a in sorted(load_npz(path).items()):
        a = np.ascontiguousarray(a)
        h.update(json.dumps([name, a.dtype.str, list(a.shape)]).encode())
        h.update(a.data)
    return h.hexdigest()


def _file_sha256(p: Path) -> str:
    if p.suffix == ".npz":
        try:
            return npz_sha256(p)
        except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):
            return "bytes:" + sha256_file(p)  # not an array archive: read by its bytes
    return sha256_file(p)


def _state_temp(name: str) -> bool:
    return name.startswith(f".{STATE_FILE}.") and name.endswith(".tmp")


def inventory(rdir: Path) -> dict[str, str]:
    """``{path: hash}`` of every file in rollout ``rdir`` but its state (and the temporary file of a state write):
    paths relative to ``rdir`` with ``/``, an ``.npz`` hashed by its arrays (``npz_sha256``), any other file by its
    bytes. What a finished state lists, and what it is compared with."""
    out: dict[str, str] = {}
    for p in sorted(rdir.rglob("*")):
        rel = p.relative_to(rdir)
        if len(rel.parts) == 1 and (p.name == STATE_FILE or _state_temp(p.name)):
            continue
        if p.is_file():
            out[rel.as_posix()] = _file_sha256(p)
    return out


def mark(
    rdir: Path,
    digest: str,
    *,
    complete: bool,
    files: Mapping[str, str] | None = None,
    writes: Iterable[str] | None = None,
) -> None:
    """Write rollout ``rdir``'s state, atomically. ``complete=False`` goes before the writer's first file and names
    what that writer makes (``writes``, by default ``RECORDER_FILES``): a later run removes those and nothing else
    before it makes the rollout again. ``complete=True`` goes after the last file and lists every file of the
    rollout with its hash (``files``, by default the folder's ``inventory``): the state vouches for those files
    and no others."""
    state: dict[str, Any] = {
        "schema": STATE_SCHEMA,
        "generation_sha256": digest,
        "name": rdir.name,
        "complete": complete,
    }
    if complete:
        state["files"] = dict(inventory(rdir) if files is None else files)
    else:
        state["writes"] = sorted(RECORDER_FILES if writes is None else set(writes))
    save_json(rdir / STATE_FILE, state)


def _plain_name(name: object) -> bool:
    return isinstance(name, str) and name not in ("", ".", "..") and "/" not in name and "\\" not in name


def _state(rdir: Path) -> dict[str, Any] | None:
    """Rollout ``rdir``'s state when it is a well-formed ``world2.rollout-state/2`` state, else ``None``. Every
    path in it is a plain relative path inside the rollout, so no state can name a file elsewhere."""
    p = rdir / STATE_FILE
    try:
        s = load_json(p) if p.is_file() else None
    except (OSError, ValueError):
        return None
    if not isinstance(s, Mapping) or s.get("schema") != STATE_SCHEMA:
        return None
    if not isinstance(s.get("generation_sha256"), str) or not isinstance(s.get("name"), str):
        return None
    if s.get("complete") is True:
        files = s.get("files")
        if not isinstance(files, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) and all(_plain_name(part) for part in k.split("/"))
            for k, v in files.items()
        ):
            return None
    elif s.get("complete") is False:
        writes = s.get("writes")
        if not isinstance(writes, list) or not all(_plain_name(w) for w in writes):
            return None
    else:
        return None
    return dict(s)


def read_state(rdir: Path) -> tuple[str, bool] | None:
    """``(generation digest, complete)`` from rollout ``rdir``'s state, ``None`` when it has none (or none of
    this schema)."""
    s = _state(rdir)
    return None if s is None else (s["generation_sha256"], s["complete"])


def blank(rdir: Path) -> bool:
    """A rollout folder that holds nothing of a rollout: empty, gone, or only the temporary file of a state
    write that was cut off. It counts as not made yet."""
    try:
        return all(_state_temp(p.name) for p in rdir.iterdir())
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


def _ours(name: str, writes: set[str]) -> bool:
    """An entry an unfinished rollout's writer may have left: its state, one of ``writes``, or the temporary file
    of an atomic write of either."""
    if name == STATE_FILE or name in writes or _state_temp(name):
        return True
    return name.endswith(".tmp") and any(name.startswith(f".{w}.") for w in writes)


def _verdict(d: Path, digest: str) -> tuple[bool, str | None]:
    """``(finished, problem)`` of rollout folder ``d`` read against this generation's ``digest``. ``problem``
    names the rollout and what stops a run there; ``(False, None)`` is this generation's unfinished work (blank, or
    unfinished with only its writer's files)."""
    if blank(d):
        return False, None
    s = _state(d)
    if s is None:
        if (d / STATE_FILE).exists():
            return False, f"{d.name} ({STATE_FILE} is not a {STATE_SCHEMA} state)"
        return False, f"{d.name} (no {STATE_FILE})"
    if s["generation_sha256"] != digest:
        return False, f"{d.name} (another generation)"
    if s["name"] != d.name:
        return False, f"{d.name} (its state is {s['name']}'s)"
    if s["complete"]:
        diff = _differences(s["files"], inventory(d))
        return (False, f"{d.name} ({diff})") if diff else (True, None)
    foreign = [p.name for p in sorted(d.iterdir()) if not _ours(p.name, set(s["writes"]))]
    if foreign:
        return False, f"{d.name} (unfinished, with files its writer does not make: {_fields(foreign)})"
    return False, None


def clear(rdir: Path, digest: str) -> None:
    """Make the unfinished rollout ``rdir`` ready to be written again: remove what its writer makes (its state's
    ``writes``) and the temporary files of their writes, and keep its state, which keeps reading unfinished if the
    removal is cut off. A rollout that is not this generation's unfinished work with only its writer's files (no
    state, another generation's or another rollout's state, finished, files changed, or a file its writer does not
    make) raises ``RuntimeError`` and nothing in it is deleted: it changed after the caller read it."""
    if not rdir.is_dir():
        return
    finished, problem = _verdict(rdir, digest)
    if finished:
        problem = f"{rdir.name} (finished)"
    if problem:
        raise RuntimeError(
            f"rollouts: {rdir.parent} changed after this run read it: {problem}, so it is not this run's unfinished "
            "rollout to make again. Nothing in it was deleted. Another writer is at work in this folder (a "
            "filesystem without locks lets a second run in) or files were put there by hand; let the other run "
            "finish, then rerun."
        )
    s = _state(rdir)
    writes = set(s["writes"]) if s is not None else set()
    for p in sorted(rdir.iterdir()):
        if p.name == STATE_FILE or not _ours(p.name, writes):
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()


def _rollout_dirs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


def rollout_states(
    folder: Path, digest: str, *, names: list[str] | None = None, source: bool = False
) -> dict[str, bool]:
    """``{name: finished}`` for every rollout folder in the recorded rollouts folder ``folder`` (or those of
    ``names`` that exist), read against this generation's ``digest``: ``complete: true`` with exactly the files its
    state lists is finished; ``complete: false`` with only its writer's files, and a blank folder, are this
    generation's unfinished work. Anything else stops the run (``RuntimeError`` naming each rollout and, where
    files differ, the files): no state, another generation's digest, another rollout's state, finished files that
    changed, went missing or were added, or an unfinished rollout holding a file its writer does not make. Nothing
    is deleted. ``source`` words the message for an input root that is being seeded from."""
    out: dict[str, bool] = {}
    bad: list[str] = []
    dirs = _rollout_dirs(folder) if names is None else [folder / n for n in names if (folder / n).is_dir()]
    for d in dirs:
        finished, problem = _verdict(d, digest)
        if problem:
            bad.append(problem)
        else:
            out[d.name] = finished
    if bad:
        what = (
            "A rollout with no state was written before per-rollout state existed (or before "
            f"{STATE_SCHEMA}) or by another writer; a rollout of another generation was made from other inputs than "
            f"the {GENERATION_FILE} there records (a download of another run into the same folder leaves both); a "
            "finished rollout whose files changed, went missing or were added no longer holds what its state lists; "
            "an unfinished rollout with a file its writer does not make holds something a run would have to delete."
        )
        if source:
            raise RuntimeError(
                f"rollouts: the input root's rollouts folder {folder} holds rollouts its {GENERATION_FILE} does "
                f"not describe: {_fields(bad)}. {what} Nothing was copied. Remove that root from this run's inputs "
                "(dataset_sources, WORLD2_INPUT_ROOTS) or move those rollouts away."
            )
        raise RuntimeError(
            f"rollouts: {folder} holds rollouts its {GENERATION_FILE} does not describe: {_fields(bad)}. {what} "
            "No rollout was deleted or overwritten. Move those rollouts away, or pull each run into its own "
            "folder (one --dest per suffix) and run in a fresh workspace."
        )
    return out


def copy_rollout(src: Path, dst: Path, digest: str) -> None:
    """Seed one finished rollout of this generation. ``dst`` reads unfinished, naming the files it is to hold,
    until every file ``src``'s state lists is copied and the copy compared with that list; only then is it marked
    finished, with the source's list. A ``dst`` left by an earlier copy that was cut off is cleared first
    (``clear``). A source that is not finished under ``digest`` raises ``RuntimeError`` before anything is
    written; a copy that lands different from the list raises and stays unfinished, for the next run to copy
    again."""
    s = _state(src)
    if s is None or s["generation_sha256"] != digest or s["complete"] is not True or s["name"] != src.name:
        raise RuntimeError(
            f"rollouts: {src} is not a finished rollout of this generation (its {STATE_FILE} is missing, malformed, "
            "unfinished, of another generation or of another rollout). Nothing was copied. Remove that root from "
            "this run's inputs (dataset_sources, WORLD2_INPUT_ROOTS)."
        )
    files: dict[str, str] = dict(s["files"])
    names = sorted({f.split("/", 1)[0] for f in files})
    clear(dst, digest)
    mark(dst, digest, complete=False, writes=names)
    for n in names:
        if (src / n).is_dir() and not (src / n).is_symlink():
            shutil.copytree(src / n, dst / n)
        else:
            shutil.copy2(src / n, dst / n)
    diff = _differences(files, inventory(dst))
    if diff:
        raise RuntimeError(
            f"rollouts: the copy of {src} into {dst.parent} is not what its source's state lists: {dst.name} "
            f"({diff}). It stays unfinished, and the next run clears it and copies it again. No rollout was deleted."
        )
    mark(dst, digest, complete=True, files=files)


def finished_rollouts(folder: Path) -> list[Path]:
    """The rollouts a stage may read as its input from the rollouts folder ``folder``. In a recorded folder, those
    finished under its record (rollouts of another generation, with no state or unfinished are skipped with a
    warning); a finished rollout of the record whose files differ from its state's list stops the reader
    (``RuntimeError``), which reads, writes and deletes nothing. In a legacy folder (no record and no rollout
    state), those with an RGB video or frame folder, as before records existed; rollout states without a record
    stop the reader."""
    dirs = _rollout_dirs(folder)
    if not (folder / GENERATION_FILE).is_file():
        stated = [d.name for d in dirs if (d / STATE_FILE).exists()]
        if stated:
            raise RuntimeError(
                f"rollouts: {folder} holds rollouts with a {STATE_FILE} ({_fields(stated)}) but no "
                f"{GENERATION_FILE}: it is not a folder made before records existed, and nothing says which "
                f"generation those states name. Nothing was read, written or deleted. Restore its {GENERATION_FILE} "
                "(pull that run again into a fresh folder) or read a run that holds one."
            )
        return [d for d in dirs if (d / "rgb.mp4").exists() or (d / "rgb").exists()]
    digest = generation_digest(load_json(folder / GENERATION_FILE))
    out: list[Path] = []
    bad: list[str] = []
    skipped: list[str] = []
    for d in dirs:
        s = _state(d)
        if s is not None and s["generation_sha256"] == digest and s["complete"]:
            finished, problem = _verdict(d, digest)
            if finished:
                out.append(d)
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
    return out


def snapshot(rdir: Path, dest: Path, names: Iterable[str], *, reader: str) -> Path:
    """A private copy of the entries ``names`` of rollout ``rdir`` (those it has) in ``dest/<rdir.name>``, for a
    reader that must read one version of them: whatever happens to ``rdir`` afterwards, the copy holds what was
    checked. A rollout with a state must be finished, its own and, in a recorded folder, of the record's
    generation, and the copy must hold what its state lists for those entries; otherwise ``RuntimeError`` naming
    the rollout and the files, and the copy is removed. A rollout with no state (a legacy folder, made before
    states existed) is copied unchecked."""
    out = dest / rdir.name
    out.mkdir(parents=True)
    wanted = set(names)
    for n in sorted(wanted):
        p = rdir / n
        if p.is_dir() and not p.is_symlink():
            shutil.copytree(p, out / n)
        elif p.is_file():
            shutil.copy2(p, out / n)
    if not (rdir / STATE_FILE).exists():
        return out
    s = _state(rdir)
    record = rdir.parent / GENERATION_FILE
    digest = generation_digest(load_json(record)) if record.is_file() else None
    if s is None or s["complete"] is not True or s["name"] != rdir.name:
        problem = f"{rdir.name} (not a finished {STATE_SCHEMA} rollout of its own)"
    elif digest is not None and s["generation_sha256"] != digest:
        problem = f"{rdir.name} (another generation)"
    else:
        listed = {k: v for k, v in s["files"].items() if k.split("/", 1)[0] in wanted}
        diff = _differences(listed, inventory(out))
        problem = f"{rdir.name} ({diff})" if diff else ""
    if problem:
        shutil.rmtree(out)
        raise RuntimeError(
            f"{reader}: a rollout of {rdir.parent} does not hold what its state lists: {problem}. It changed after "
            "this run listed it (files swapped in, removed or added), so nothing made from it was written. Nothing "
            "was deleted. Pull that run again into a fresh folder, or make the rollouts again in a fresh workspace."
        )
    return out
