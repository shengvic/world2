"""YAML configs → pydantic models, with dotted overrides (``a.b=1``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from world2.common.io import note_read

T = TypeVar("T", bound=BaseModel)


def load_yaml(path: Path | str) -> dict[str, Any]:
    note_read(path)
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def apply_overrides(data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return data


def load_config(model: type[T], path: Path | str | None, overrides: list[str] | None = None) -> T:
    data = load_yaml(path) if path else {}
    return model.model_validate(apply_overrides(data, overrides))
