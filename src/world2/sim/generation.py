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
``rNNNNN/rollout_state.json`` (``world2.rollout-state/1``): the digest of the generation it was made under and
``complete``. A writer (a render or a seed copy) writes ``complete: false`` first, then the rollout's files, then
``complete: true`` last. In a recorded folder a rollout counts as finished only with ``complete: true`` and this
generation's digest; a rollout with no state or another digest stops the run before anything is written.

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
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from world2.common.io import load_json, save_json, sha256_json

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.sim.rollout import RolloutConfig

GENERATION_SCHEMA = "world2.rollout-generation/1"
GENERATION_FILE = "generation.json"
STATE_SCHEMA = "world2.rollout-state/1"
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
        return cls(
            seed=int(cfg.get("seed", 0)),
            cameras=tuple(str(c) for c in cfg.get("cameras", DEFAULT_CAMERAS)),
            modes=tuple(cfg.get("modes", DEFAULT_MODES)),
            coverage_mask=bool(cfg.get("coverage_mask", True)),
            coverage_min_frac=float(cfg.get("coverage_min_frac", 0.1)),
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
    """``key`` with one form per number, as ``key_differences`` compares them: a float with an integer value
    becomes that integer (``1.0`` reads as ``1``). A non-finite number is refused (``RuntimeError`` naming the
    field): NaN equals nothing, not even itself, so a key holding one could neither be resumed nor refused."""
    return dict(_canonical(key, ""))


def _canonical(obj: Any, path: str) -> Any:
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


def mark(rdir: Path, digest: str, *, complete: bool) -> None:
    """Write rollout ``rdir``'s state, atomically: ``complete=False`` before any of its files, ``True`` after
    the last."""
    save_json(rdir / STATE_FILE, {"schema": STATE_SCHEMA, "generation_sha256": digest, "complete": complete})


def read_state(rdir: Path) -> tuple[str, bool] | None:
    """``(generation digest, complete)`` from rollout ``rdir``'s state, ``None`` when it has none (or none of
    this schema)."""
    p = rdir / STATE_FILE
    try:
        s = load_json(p) if p.is_file() else None
    except (OSError, ValueError):
        return None
    if not isinstance(s, Mapping) or s.get("schema") != STATE_SCHEMA:
        return None
    digest, complete = s.get("generation_sha256"), s.get("complete")
    if not isinstance(digest, str) or not isinstance(complete, bool):
        return None
    return digest, complete


def blank(rdir: Path) -> bool:
    """A rollout folder that holds nothing of a rollout: empty, gone, or only the temporary file of a state
    write that was cut off. It counts as not made yet."""
    try:
        return all(p.name.startswith(f".{STATE_FILE}.") and p.name.endswith(".tmp") for p in rdir.iterdir())
    except FileNotFoundError:
        return True


def clear(rdir: Path) -> None:
    """Remove every file of the unfinished rollout ``rdir`` but its state, which keeps reading unfinished
    (this generation) if the removal is cut off."""
    for p in sorted(rdir.iterdir()) if rdir.is_dir() else []:
        if p.name == STATE_FILE:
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
    ``names`` that exist), read against this generation's ``digest``: ``complete: true`` is finished,
    ``complete: false`` and a blank folder are this generation's unfinished work. A rollout with no state or
    another generation's digest stops the run (``RuntimeError`` naming each): the folder holds rollouts its
    record does not describe. ``source`` words the message for an input root that is being seeded from."""
    out: dict[str, bool] = {}
    bad: list[str] = []
    dirs = _rollout_dirs(folder) if names is None else [folder / n for n in names if (folder / n).is_dir()]
    for d in dirs:
        if blank(d):
            out[d.name] = False
            continue
        st = read_state(d)
        if st is None:
            bad.append(f"{d.name} (no {STATE_FILE})")
        elif st[0] != digest:
            bad.append(f"{d.name} (another generation)")
        else:
            out[d.name] = st[1]
    if bad:
        what = (
            "A rollout with no state was written before per-rollout state existed or by another writer; a rollout of "
            f"another generation was made from other inputs than the {GENERATION_FILE} there records (a download "
            "of another run into the same folder leaves both)."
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
    """Seed one finished rollout: ``dst`` reads unfinished until every file of ``src`` is copied. A ``dst``
    left by an earlier copy that was cut off (unfinished, this generation) is cleared first."""
    clear(dst)
    mark(dst, digest, complete=False)
    for p in sorted(src.iterdir()):
        if p.name == STATE_FILE:
            continue
        if p.is_dir():
            shutil.copytree(p, dst / p.name)
        else:
            shutil.copy2(p, dst / p.name)
    mark(dst, digest, complete=True)


def finished_rollouts(folder: Path) -> list[Path]:
    """The rollouts a stage may read as its input from the rollouts folder ``folder``. In a recorded folder,
    those that are finished under its record (the others are skipped with a warning); in a legacy folder (no
    record), those with an RGB video or frame folder, as before records existed."""
    dirs = _rollout_dirs(folder)
    if not (folder / GENERATION_FILE).is_file():
        return [d for d in dirs if (d / "rgb.mp4").exists() or (d / "rgb").exists()]
    digest = generation_digest(load_json(folder / GENERATION_FILE))
    out = [d for d in dirs if read_state(d) == (digest, True)]
    skipped = [d.name for d in dirs if d not in out and not blank(d)]
    if skipped:
        log.warning(
            "%s: %d rollouts are not finished under its %s and are not read: %s",
            folder,
            len(skipped),
            GENERATION_FILE,
            _fields(skipped),
        )
    return out
