"""Which scene program a rollout was recorded against (ruling 9) and the label overlay check (ruling 6).

A rollout records ``meta.program_sha`` = ``SceneProgram.sha()`` of the program it was simulated in.
Rollouts recorded before ADR-015 hashed a program whose objects had no ``cls_source`` /
``cls_confidence``; the current model fills those keys with their defaults, so the same program now
hashes differently. Each such historical form is named here, with the object defaults that must hold
for it to apply, so a track attaches only when one named form reproduces the recorded hash.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from world2.common.io import sha256_json
from world2.proxy.program import SceneProgram

# the object fields the naming pass (name_objects) may change; everything else must be identical
NAMING_FIELDS = ("cls", "name", "cls_source", "cls_confidence")


@dataclass(frozen=True)
class LegacyForm:
    """A historical serialisation: drop these object keys before hashing; it applies only when every
    object holds the listed default values (a non-default value could not have been serialised)."""

    drop_object_keys: tuple[str, ...]
    requires_object_defaults: Mapping[str, Any] = field(default_factory=dict)


LEGACY_FORMS: dict[str, LegacyForm] = {
    "pre-adr015": LegacyForm(
        drop_object_keys=("cls_source", "cls_confidence"),
        requires_object_defaults={"cls_source": "prior", "cls_confidence": None},
    ),
}


def accepted_program_hashes(program: SceneProgram) -> dict[str, str]:
    """``{form: sha}``, ``"current"`` first, then every legacy form whose defaults hold."""
    dump = program.model_dump(mode="json")
    out = {"current": sha256_json(dump)}
    for name, form in LEGACY_FORMS.items():
        if not all(k in o and o[k] == v for o in dump["objects"] for k, v in form.requires_object_defaults.items()):
            continue
        legacy = copy.deepcopy(dump)
        for o in legacy["objects"]:
            for k in form.drop_object_keys:
                o.pop(k, None)
        out[name] = sha256_json(legacy)
    return out


def match_program(recorded_sha: str, program: SceneProgram) -> str | None:
    """The form under which ``program`` hashes to ``recorded_sha``, or None."""
    for form, sha in accepted_program_hashes(program).items():
        if sha == recorded_sha:
            return form
    return None


@dataclass(frozen=True)
class LabelCheck:
    ok: bool
    reason: str | None = None  # the first differing path, e.g. "objects[1].mass"

    def __bool__(self) -> bool:
        return self.ok


def _strip_naming(program: SceneProgram) -> dict[str, Any]:
    dump = program.model_dump(mode="json")
    for o in dump["objects"]:
        for k in NAMING_FIELDS:
            o.pop(k, None)
    return dump


def _first_difference(a: Any, b: Any, path: str) -> str | None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            sub = f"{path}.{k}" if path else str(k)
            if k not in a or k not in b:
                return sub
            d = _first_difference(a[k], b[k], sub)
            if d is not None:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            d = _first_difference(x, y, f"{path}[{i}]")
            if d is not None:
                return d
        return f"{path} (length {len(a)} vs {len(b)})" if len(a) != len(b) else None
    return None if a == b and type(a) is type(b) else (path or "<root>")


def labels_compatible(base: SceneProgram, named: SceneProgram) -> LabelCheck:
    """The named program may differ from the base only in the naming fields of its objects."""
    reason = _first_difference(_strip_naming(base), _strip_naming(named), "")
    return LabelCheck(reason is None, reason)
