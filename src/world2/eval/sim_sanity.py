"""Simulation sanity: objects at rest after settling, no deep penetration, determinism."""

from __future__ import annotations

from typing import Any

from world2.proxy.program import SceneProgram
from world2.sim.world import World


def sim_sanity(
    program: SceneProgram, settle_s: float = 2.0, max_penetration: float = 0.005, max_speed: float = 0.05
) -> dict[str, Any]:
    w = World.from_program(program)
    rep = w.settle(settle_s)
    w2 = World.from_program(program)
    w2.settle(settle_s)
    deterministic = w.state_hash() == w2.state_hash()
    return {
        "max_penetration": rep.max_penetration,
        "max_speed": rep.max_speed,
        "moved": rep.moved,
        "deterministic": deterministic,
        "ok": rep.max_penetration <= max_penetration and rep.max_speed <= max_speed and deterministic,
        "n_dynamic": len(w.obj_body),
    }
