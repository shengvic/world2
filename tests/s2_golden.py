"""SimRoom runs of the closed-loop planning eval for the S2 golden tests (``test_s2_helpers``).

The goldens in ``tests/goldens/s2_golden_simroom*.json`` are the output of the code before the S2 helper
refactor (base ``1d4d1d7``) with S3's stable tie order applied to that base (one line in
``src/world2/render/backend.py``: ``order = idx[torch.argsort(z[idx], stable=True)]``, S3 commit ``e0aa1ed``).
They were recorded by this file's recorder, ``python tests/s2_golden.py <empty scratch dir>``, run from a
``git archive`` export of that base with ``world2`` imported from the export (``PYTHONPATH=<export>/src``).
Recording from the current tree instead adds the three per-goal keys S2 added (``start_full``,
``goal_full``, ``yaw0_full``), which the tests refuse. The tests run the same functions on the current
code and compare. Timing keys (``seconds``, at any depth) are dropped before recording and comparing.
Re-record only when a change of the planning output is intended.

The values are compared only on the platform the goldens were recorded on (``s2_golden_env.json`` names
it: ``system`` and ``machine``); on any other platform the value tests skip and only the structure is
checked (``assert_structure``). Measured on linux/arm64 and linux/amd64 (2026-11-16): the same code gives
the same output on one platform, but across platforms the BLAS floats differ in the last digits and the
CEM and the closed loop amplify them (floats up to rel 2, replan and blocked-move counts differ), so no
honest cross-platform tolerance exists. The episode draws (goal, start, goal_xy, yaw_off) are equal on
all three platforms."""

from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

DATA = Path(__file__).parent / "goldens"  # not tests/data: `data/` is git-ignored (real data)
GOLDEN_PLAIN = DATA / "s2_golden_simroom.json"
GOLDEN_WEIGHTED = DATA / "s2_golden_simroom_weighted.json"
GOLDEN_STAGE = DATA / "s2_golden_simroom_stage.json"
ENV_FILE = DATA / "s2_golden_env.json"  # the platform and versions the goldens were recorded with
BASE = "1d4d1d7"  # recorded from this base plus S3's stable tie order (e0aa1ed's backend.py line); see the docstring
TIMING_KEYS = frozenset({"seconds"})
# the production planner weights of configs/jepa_plan_eval.yaml:11–16
PRODUCTION_WEIGHTS: dict[str, Any] = {
    "pose_weight": 2.0,
    "heading_weight": 0.3,
    "collision_weight": 4.0,
    "pose_anchor": "current",
    "blocked_weight": 2.0,
    "blocked_threshold": 0.5,
}
TINY_CEM: dict[str, Any] = {"horizon": 3, "n_samples": 16, "n_elite": 4, "n_iter": 1}


def strip_timing(obj: Any) -> Any:
    """``obj`` without the timing keys, at any depth."""
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def _tiny_world() -> tuple[Any, Any, Any, Any]:
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.jepa.encoder import TinyEncoder
    from world2.jepa.predictor import ActionConditionedPredictor, PredictorConfig
    from world2.render.compositor import SceneAssets

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0))
    assets = SceneAssets.from_program(room.program, room.gaussians, spacing=0.25)
    enc = TinyEncoder()  # 64-d latents on a 4 × 4 token grid, tubelet 2
    torch.manual_seed(0)
    model = ActionConditionedPredictor(PredictorConfig(d_model=32, n_layers=1, n_heads=4)).eval()
    return room, assets, enc, model


def simroom_plan_eval(weighted: bool) -> dict[str, Any]:
    """``planning_success`` on SimRoom at tiny settings under the headline protocol (dead reckoning,
    commanded heading, back-off, re-localisation); ``weighted`` adds the production planner weights
    (SimRoom's own ``cem`` block leaves them at the ``CemConfig`` zero defaults)."""
    from world2.eval.planning_eval import planning_success
    from world2.eval.relocalize import RelocConfig
    from world2.jepa.planner import CemConfig
    from world2.render.backend import CpuSplatRenderer

    room, assets, enc, model = _tiny_world()
    cem = CemConfig(**TINY_CEM, **(PRODUCTION_WEIGHTS if weighted else {}))
    norm = {"mean": [0.0] * 64, "std": [1.0] * 64}
    return planning_success(
        room.program,
        assets,
        CpuSplatRenderer(),
        enc,
        model,
        norm,
        n_goals=2,
        max_steps=6,
        image=(64, 48),
        cem=cem,
        seed=0,
        context=2,
        clip_len=8,
        localization="deadreckon",
        yaw_source="command",
        backoff_after=3,
        reloc=RelocConfig(every=5),
    )


def _write_proxy(ws: Any, scene: str) -> None:
    """The SimRoom ground truth as a done proxy artifact (program + splats)."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom
    from world2.kaggle.artifacts import write_manifest

    room = make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=4, n_corner=0))
    d = ws.stage_dir("proxy", scene)
    room.program.save(d / "scene_program.json")
    room.gaussians.save_pt(d / "splats.pt")
    write_manifest(d, "proxy", scene, "done", {}, [], {})


def simroom_stage_metrics(root: Path) -> dict[str, Any]:
    """``stage_jepa_plan_eval`` on SimRoom: the ground-truth program as the proxy, then the real
    rollouts / jepa_features / jepa_train / jepa_plan_eval stages at tiny settings under ``root``.
    Returns the plan-eval ``metrics.json`` as written."""
    from world2 import stages
    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace

    scene = "simroom"
    ws = Workspace(root)
    _write_proxy(ws, scene)
    overrides = {
        "rollouts": ["n_rollouts=4", "duration_s=1.5", "image_w=64", "image_h=48"],
        "jepa_features": [],
        "jepa_train": ["train.steps=20", "train.checkpoint_every=20", "train.log_every=10"],
        "jepa_plan_eval": [
            "n_goals=2",
            "max_steps=6",
            "image=[64,48]",
            "cem.horizon=3",
            "cem.n_samples=16",
            "cem.n_elite=4",
            "cem.n_iter=1",
            "clip_len=8",
        ],
    }
    for st, ov in overrides.items():
        cfg = stages.load_stage_config(st, scene, ov)
        stages.run(st, scene, cfg, ws, TimeBudget.unlimited())
    return json.loads((ws.stage_dir("jepa_plan_eval", scene, create=False) / "metrics.json").read_text())


def assert_matches(golden: Any, new: Any, path: str = "") -> None:
    """Every key of ``golden`` is in ``new`` with the same value (floats to 1e-9 relative, NaN = NaN);
    ``new`` may hold extra dict keys."""
    if isinstance(golden, dict):
        assert isinstance(new, dict), f"{path}: dict expected, got {type(new).__name__}"
        for k, v in golden.items():
            assert k in new, f"{path}/{k}: missing"
            assert_matches(v, new[k], f"{path}/{k}")
    elif isinstance(golden, list):
        assert isinstance(new, list) and len(new) == len(golden), f"{path}: list length differs"
        for i, (a, b) in enumerate(zip(golden, new, strict=True)):
            assert_matches(a, b, f"{path}[{i}]")
    elif isinstance(golden, float) and not isinstance(new, bool) and isinstance(new, (int, float)):
        if math.isnan(golden):
            assert math.isnan(new), f"{path}: {new} != NaN"
        else:
            assert math.isclose(golden, new, rel_tol=1e-9, abs_tol=1e-12), f"{path}: {new} != {golden}"
    else:
        assert golden == new and type(golden) is type(new), f"{path}: {new!r} != {golden!r}"


def current_env() -> dict[str, str]:
    """The platform (``system``, ``machine``) and the ``python``, ``torch``, ``numpy`` versions."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def env_label(env: dict[str, str]) -> str:
    return f"{env['system']}/{env['machine']} (python {env['python']}, torch {env['torch']}, numpy {env['numpy']})"


def compare_values(golden: Any, new: Any) -> None:
    """``assert_matches`` on the recording platform; elsewhere ``pytest.skip`` naming both environments.
    A version difference on the same platform does not skip; a failure then names both environments."""
    rec, cur = json.loads(ENV_FILE.read_text()), current_env()
    if (rec["system"], rec["machine"]) != (cur["system"], cur["machine"]):
        pytest.skip(
            f"S2 golden values recorded on {env_label(rec)}, this is {env_label(cur)}: "
            "values compared on the recording platform only, structure checked by test_golden_structure"
        )
    try:
        assert_matches(golden, new)
    except AssertionError as e:
        raise AssertionError(
            f"{e}\ngolden recorded with {env_label(rec)}; current {env_label(cur)}. If the change is intended, "
            f"re-record from an export of base {BASE} with S3's stable tie order (e0aa1ed) applied, world2 imported "
            "from the export: python tests/s2_golden.py <empty scratch dir> (not from the current tree; see the "
            "docstring of tests/s2_golden.py)"
        ) from e


def _json_type(v: Any) -> str:
    for t, name in ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"), (dict, "dict"), (list, "list")):
        if isinstance(v, t):
            return name
    return "null" if v is None else type(v).__name__


def assert_structure(golden: Any, new: Any, path: str = "", *, trace: bool = False) -> None:
    """Every dict key of ``golden`` is in ``new`` and each value has the same JSON type (float, int, str, bool,
    null, dict, list); ``new`` may hold extra dict keys. Lists must have the golden's length (an empty list cannot
    pass vacuously), except the value of a dict key ending in ``_trace`` (``trace``): a per-step closed-loop trace
    runs other step counts on another platform, so it is walked pairwise over the shorter length; its items are
    compared strictly again."""
    tg, tn = _json_type(golden), _json_type(new)
    assert tg == tn, f"{path}: {tn} != {tg}"
    if isinstance(golden, dict):
        for k, v in golden.items():
            assert k in new, f"{path}/{k}: missing"
            assert_structure(v, new[k], f"{path}/{k}", trace=k.endswith("_trace"))
    elif isinstance(golden, list):
        if not trace:
            assert len(new) == len(golden), f"{path}: length {len(new)} != {len(golden)}"
        for i, (a, b) in enumerate(zip(golden, new, strict=False)):
            assert_structure(a, b, f"{path}[{i}]")


def extra_keys(golden: Any, new: Any, path: str = "") -> set[str]:
    """Dict keys present in ``new`` but not in ``golden``, as ``.../key`` paths with list indices
    replaced by ``[*]``."""
    out: set[str] = set()
    if isinstance(golden, dict) and isinstance(new, dict):
        for k, v in new.items():
            if k not in golden:
                out.add(f"{path}/{k}")
            else:
                out |= extra_keys(golden[k], v, f"{path}/{k}")
    elif isinstance(golden, list) and isinstance(new, list):
        for a, b in zip(golden, new, strict=False):
            out |= extra_keys(a, b, f"{path}[*]")
    return out


def _dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(strip_timing(obj), indent=1, sort_keys=True) + "\n")


def record(scratch: Path) -> None:
    """Record the three goldens from the code as it is now (``scratch`` holds the stage run)."""
    _dump(simroom_plan_eval(weighted=False), GOLDEN_PLAIN)
    _dump(simroom_plan_eval(weighted=True), GOLDEN_WEIGHTED)
    _dump(simroom_stage_metrics(scratch), GOLDEN_STAGE)
    ENV_FILE.write_text(json.dumps(current_env(), indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python tests/s2_golden.py <empty scratch dir outside the repository>")
    record(Path(sys.argv[1]))
