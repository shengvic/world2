"""Flat colours for proxy renders. Category palette mirrors Mundo's project page (boxColor)."""

from __future__ import annotations

import colorsys

# Mundo's box palette (project page world.js), hex → category list
BOX_PALETTE: dict[str, str] = {
    "bed": "#a591ef",
    "desk": "#ef936d",
    "chair": "#e98bac",
    "armchair": "#e98bac",
    "bedside_table": "#e6bd65",
    "side_table": "#e6bd65",
    "cabinet": "#e6bd65",
    "vanity": "#e6bd65",
    "curtain": "#85aedf",
    "window": "#72cbb0",
    "glass_door": "#72cbb0",
    "mirror": "#72cbb0",
    "door": "#d79a6b",
    "television": "#58b9ee",
    "picture": "#58b9ee",
    "toilet": "#aec976",
    "shower": "#aec976",
    "trash_bin": "#aec976",
    "electric_kettle": "#aec976",
}
BOX_FALLBACK = "#b7b3a8"
ALIASES: dict[str, str] = {
    "nightstand": "bedside_table",
    "painting": "picture",
    "tv": "television",
    "sofa": "armchair",
    "couch": "armchair",
    "shoe_cabinet": "cabinet",
    "washing_cabinet": "cabinet",
    "bathroom_cabinet": "cabinet",
    "shower_room": "shower",
    "bin": "trash_bin",
    "table": "desk",
    "box": "cabinet",
}
# Mundo's proxy layer palette (PALETTE in world.js)
LAYER_PALETTE: dict[str, str] = {
    "object": "#eeeeee",
    "new_object": "#f39442",
    "floor": "#707070",
    "wall": "#a9b6c6",
    "ceiling": "#bba2dc",
    "window": "#56c8d8",
    "door": "#ad7756",
    "unknown": "#30343b",
}


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def canonical_category(name: str) -> str:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    return ALIASES.get(key, key)


def category_color(name: str) -> tuple[float, float, float]:
    return hex_to_rgb(BOX_PALETTE.get(canonical_category(name), BOX_FALLBACK))


def layer_color(layer: str) -> tuple[float, float, float]:
    return hex_to_rgb(LAYER_PALETTE.get(layer, LAYER_PALETTE["unknown"]))


def id_color(i: int) -> tuple[float, float, float]:
    """Distinct, deterministic colour per integer id (golden-ratio hue walk)."""
    if i < 0:
        return (0.2, 0.2, 0.2)
    hue = (i * 0.618033988749895) % 1.0
    return colorsys.hsv_to_rgb(hue, 0.65, 0.95)
