"""Class priors: mass, friction, mobility for scene objects (used when nothing better is known)."""

from __future__ import annotations

from dataclasses import dataclass

from world2.render.palette import canonical_category


@dataclass(frozen=True)
class ClassPrior:
    mass: float
    friction: float
    mobility: str  # static | dynamic


PRIORS: dict[str, ClassPrior] = {
    "bed": ClassPrior(60.0, 0.8, "static"),
    "desk": ClassPrior(25.0, 0.6, "static"),
    "table": ClassPrior(15.0, 0.6, "static"),
    "chair": ClassPrior(6.0, 0.6, "dynamic"),
    "armchair": ClassPrior(25.0, 0.7, "static"),
    "sofa": ClassPrior(35.0, 0.7, "static"),
    "cabinet": ClassPrior(40.0, 0.7, "static"),
    "bedside_table": ClassPrior(8.0, 0.6, "dynamic"),
    "side_table": ClassPrior(8.0, 0.6, "dynamic"),
    "vanity": ClassPrior(30.0, 0.6, "static"),
    "television": ClassPrior(4.2, 0.5, "static"),
    "trash_bin": ClassPrior(1.0, 0.5, "dynamic"),
    "electric_kettle": ClassPrior(1.2, 0.5, "dynamic"),
    "box": ClassPrior(2.0, 0.6, "dynamic"),
    "door": ClassPrior(20.0, 0.5, "static"),
    "window": ClassPrior(10.0, 0.5, "static"),
    "curtain": ClassPrior(2.0, 0.5, "static"),
    "toilet": ClassPrior(30.0, 0.6, "static"),
    "shower": ClassPrior(30.0, 0.6, "static"),
    "mirror": ClassPrior(5.0, 0.5, "static"),
    "picture": ClassPrior(1.0, 0.5, "static"),
    "monitor": ClassPrior(4.2, 0.5, "dynamic"),
    "apple": ClassPrior(0.2, 0.5, "dynamic"),
}
DEFAULT_DENSITY = 150.0  # kg/m^3 for unknown objects (furniture-like)


def prior_for(cls: str, size: tuple[float, float, float] | None = None) -> ClassPrior:
    key = canonical_category(cls)
    if key in PRIORS:
        return PRIORS[key]
    if size is None:
        return ClassPrior(5.0, 0.6, "dynamic")
    vol = max(size[0] * size[1] * size[2], 1e-4)
    mobility = "dynamic" if vol < 0.15 else "static"
    return ClassPrior(DEFAULT_DENSITY * vol, 0.6, mobility)
