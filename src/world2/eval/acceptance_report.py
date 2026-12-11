"""The acceptance report: gates of the register measured against one scene's evidence (spec S1 §5.2, §5.3).

An evidence map (`configs/evidence/<scene>.yaml`) resolves the register's symbolic sources to files
under the evidence root (or committed files under the repository). Every value read is recorded with
the file's relative path, its SHA-256 and the key, so `--verify` can re-check it later. A missing
source, file or key is `pending` with the reason; nothing here ever turns missing evidence into `pass`.
A map's `overrides` point a gate at another source or key; an override of a gate that reads its
threshold from a key may also move that key (`threshold_key`), never replace a fixed threshold.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import yaml

from world2.common.io import finite_report
from world2.eval import check_record
from world2.eval.gates import (
    SPLIT_LABELS,
    Condition,
    EvidenceRef,
    Gate,
    GateException,
    GateRegisterError,
    Measurement,
    _check_fields,
    _judge,
    _str,
    accepted_adrs,
    check_exceptions,
    evaluate_gate,
    is_contained,
    load_exceptions,
    load_register,
    overall_status,
    parse_evidence_ref,
    parse_key,
    profile_problem,
    read_yaml,
    sha256_file,
    verify_hashes,
)

SCHEMA = "world2.acceptance/1"
KINDS = ("synthetic", "real")
BASES = ("evidence", "repo")
ATTESTATIONS = "attestations"  # the reserved evidence source of attestation gates
CONFIG_ERROR = 3
_SHA256 = re.compile(r"[0-9a-f]{64}")

_MAP_FIELDS = {"scene", "kind", "stages", "synthetic", "sources", "overrides"}
_SOURCE_FIELDS = {"path", "base", "kernel", "split_key", "split"}
_ATTESTATION_FIELDS = {"gate", "scene", "who", "when", "source", "sha256", "note"}


@dataclass(frozen=True)
class EvidenceSource:
    """One file of evidence: `path` relative to its base (the evidence root, or the repository)."""

    path: str
    base: str = "evidence"
    kernel: str | None = None
    split_key: str | None = None
    split: str | None = None


@dataclass(frozen=True)
class EvidenceMap:
    """`configs/evidence/<scene>.yaml`: which stages a scene declares and where each source lives."""

    scene: str
    kind: str
    stages: tuple[str, ...]
    synthetic: str | None
    sources: dict[str, EvidenceSource]
    overrides: dict[str, EvidenceRef]
    threshold_keys: dict[str, str] = field(default_factory=dict)  # gate id -> threshold key of its override


@dataclass(frozen=True)
class Attestation:
    """A person's record that a gate without a number holds (`configs/attestations.yaml`)."""

    gate: str
    scene: str
    who: str
    when: str
    source: str | None = None
    sha256: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Context:
    """Where evidence is read: the evidence root, the repository and the attestations file."""

    evidence_root: Path
    repo_root: Path
    attestations: Sequence[Attestation]
    attestations_path: str  # relative to repo_root; recorded as the attestation gates' evidence path
    head: str | None = None  # git HEAD at report time (`build_report` fills it from `generated.commit`)


# --- loading -----------------------------------------------------------------------------------------


def _optional_str(entry: dict[str, Any], field: str, name: str) -> str | None:
    return _str(entry, field, name, optional=True)  # type: ignore[no-any-return]


def _parse_source(name: str, entry: Any, where: str) -> EvidenceSource:
    label = f"{where}: source {name}"
    if not isinstance(entry, dict):
        raise GateRegisterError(f"{label}: expected a mapping with a path")
    _check_fields(entry, label, _SOURCE_FIELDS, {"path"})
    path = _str(entry, "path", label)
    if Path(path).is_absolute():
        raise GateRegisterError(f"{label}: path {path!r} must be relative to its base")
    if not is_contained(path):
        raise GateRegisterError(f"{label}: path {path!r} must not leave its base ('..')")
    base = entry.get("base") or "evidence"
    if not isinstance(base, str) or base not in BASES:
        raise GateRegisterError(f"{label}: base must be one of {list(BASES)}, got {base!r}")
    split_key = entry.get("split_key")
    split = entry.get("split")
    if split is not None and (not isinstance(split, str) or split not in SPLIT_LABELS):
        raise GateRegisterError(f"{label}: split must be one of {sorted(SPLIT_LABELS)} or null, got {split!r}")
    return EvidenceSource(
        path=path,
        base=base,
        kernel=_optional_str(entry, "kernel", label),
        split_key=parse_key(split_key, label, "split_key", wildcard=False) if split_key is not None else None,
        split=split,
    )


def load_evidence_map(path: Path, gate_ids: set[str] | None = None) -> EvidenceMap:
    """Load and validate an evidence map; any problem is a `GateRegisterError` (a configuration error)."""
    where = str(path)
    data = read_yaml(path)
    if not isinstance(data, dict):
        raise GateRegisterError(f"{where}: expected a mapping")
    _check_fields(data, where, _MAP_FIELDS, {"scene", "kind", "stages", "sources"})
    scene = _str(data, "scene", where)
    kind = data["kind"]
    if not isinstance(kind, str) or kind not in KINDS:
        raise GateRegisterError(f"{where}: kind must be one of {list(KINDS)}, got {kind!r}")
    stages = data["stages"]
    if not isinstance(stages, list) or not all(isinstance(s, str) and s for s in stages):
        raise GateRegisterError(f"{where}: stages must be a list of stage names")
    synthetic = _optional_str(data, "synthetic", where)
    if kind == "real" and synthetic is None:
        raise GateRegisterError(f"{where}: a real scene must name its synthetic reference scene (synthetic:)")
    if kind == "synthetic" and synthetic is not None:
        raise GateRegisterError(f"{where}: a synthetic scene takes synthetic: null")
    raw_sources = data["sources"]
    if not isinstance(raw_sources, dict):
        raise GateRegisterError(f"{where}: sources must be a mapping of source name to file")
    sources: dict[str, EvidenceSource] = {}
    for name, entry in raw_sources.items():
        if not isinstance(name, str) or not name:
            raise GateRegisterError(f"{where}: source names must be strings, got {name!r}")
        if name == ATTESTATIONS:
            raise GateRegisterError(f"{where}: '{ATTESTATIONS}' is reserved for configs/attestations.yaml")
        sources[name] = _parse_source(name, entry, where)
    raw_overrides = data.get("overrides") or {}
    if not isinstance(raw_overrides, dict):
        raise GateRegisterError(f"{where}: overrides must be a mapping of gate id to evidence reference")
    overrides: dict[str, EvidenceRef] = {}
    threshold_keys: dict[str, str] = {}
    for gate_id, ref in raw_overrides.items():
        if not isinstance(gate_id, str) or (gate_ids is not None and gate_id not in gate_ids):
            raise GateRegisterError(f"{where}: override for unknown gate {gate_id!r}")
        label = f"{where}: override {gate_id}"
        if isinstance(ref, dict) and "threshold_key" in ref:
            ref = dict(ref)
            threshold_keys[gate_id] = parse_key(ref.pop("threshold_key"), label, "threshold_key", wildcard=False)
        overrides[gate_id] = parse_evidence_ref(ref, label)
    return EvidenceMap(scene, kind, tuple(stages), synthetic, sources, overrides, threshold_keys)


def load_attestations(path: Path) -> list[Attestation]:
    """Load `configs/attestations.yaml` (a list; empty until a person attests a gate)."""
    data = read_yaml(path)
    if data is None:
        return []
    if not isinstance(data, list):
        raise GateRegisterError(f"{path}: expected a list of attestations")
    entries: list[Attestation] = []
    for i, entry in enumerate(data):
        name = f"{path}: attestation {i}"
        _check_fields(entry, name, _ATTESTATION_FIELDS, {"gate", "scene", "who", "when"})
        when = entry["when"]
        if isinstance(when, date):
            when = when.isoformat()
        sha = entry.get("sha256")
        source = _optional_str(entry, "source", name)
        if sha is not None and (not isinstance(sha, str) or not _SHA256.fullmatch(sha)):
            raise GateRegisterError(f"{name}: sha256 must be 64 lowercase hex digits, got {sha!r}")
        if source is not None and sha is None:
            raise GateRegisterError(f"{name}: an attestation that names a source needs its sha256")
        attestation = Attestation(
            gate=_str(entry, "gate", name),
            scene=_str(entry, "scene", name),
            who=_str(entry, "who", name),
            when=_str({"when": when}, "when", name),
            source=source,
            sha256=sha if isinstance(sha, str) else None,
            note=_optional_str(entry, "note", name),
        )
        if any((a.gate, a.scene) == (attestation.gate, attestation.scene) for a in entries):
            raise GateRegisterError(f"{name}: duplicate attestation for {attestation.gate} on {attestation.scene}")
        entries.append(attestation)
    return entries


def check_attestations(attested: Sequence[Attestation], gate_ids: set[str], maps_dir: Path) -> None:
    """Every attestation names a gate of the register and a scene with an evidence map (else a config error)."""
    for a in attested:
        if a.gate not in gate_ids:
            raise GateRegisterError(f"attestation for {a.gate} on {a.scene}: gate {a.gate} is not in the register")
        if not (Path(maps_dir) / f"{a.scene}.yaml").is_file():
            raise GateRegisterError(f"attestation for {a.gate} on {a.scene}: scene {a.scene} has no evidence map "
                                    f"in {Path(maps_dir).name}/")  # fmt: skip


# --- reading values ------------------------------------------------------------------------------------


def select_values(data: Any, key: str) -> list[Any]:
    """Values at a dotted key; a `*` segment takes every child of a mapping or list. Raises `LookupError`."""
    nodes = [data]
    for segment in key.split("."):
        found: list[Any] = []
        for node in nodes:
            if segment == "*":
                if isinstance(node, dict):
                    found.extend(node[k] for k in sorted(node, key=str))
                elif isinstance(node, list):
                    found.extend(node)
                else:
                    raise LookupError(f"key {key} absent: {segment!r} needs a mapping or a list")
            elif isinstance(node, dict) and segment in node:
                found.append(node[segment])
            elif isinstance(node, list) and segment.isdigit() and int(segment) < len(node):
                found.append(node[int(segment)])
            else:
                raise LookupError(f"key {key} absent")
        nodes = found
    if not nodes:
        raise LookupError(f"key {key} selects no value")
    if any(v is None for v in nodes):
        raise LookupError(f"key {key} holds a null value")
    return nodes


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _reduce(reduce: str, values: list[Any], label: str) -> Any:
    if reduce == "max":
        if not all(_is_number(v) for v in values):
            raise LookupError(f"{label}: max needs finite numbers, got {values!r}")
        return max(values)
    if reduce == "all_equal":
        if len(values) < 2:
            raise LookupError(f"{label}: all_equal needs at least two values")
        return all(v == values[0] for v in values[1:])
    if reduce == "distinct":
        if not all(isinstance(v, str | int | float | bool) for v in values):
            raise LookupError(f"{label}: distinct needs plain values, got {values!r}")
        return sorted(set(values), key=lambda v: (type(v).__name__, v))
    if reduce == "is_sha256":
        return all(isinstance(v, str) and _SHA256.fullmatch(v) is not None for v in values)
    raise LookupError(f"{label}: unknown reduce {reduce!r}")


def read_value(data: Any, ref: EvidenceRef) -> Any:
    """The value an evidence reference selects in parsed evidence; `LookupError` names what is missing."""
    if ref.keys is not None:
        values = [v for key in ref.keys for v in select_values(data, key)]
        return _reduce(ref.reduce or "", values, ", ".join(ref.keys))
    assert ref.key is not None
    values = select_values(data, ref.key)
    if ref.reduce is None:
        return values[0]
    return _reduce(ref.reduce, values, ref.key)


def _parse_file(raw: bytes, path: str) -> Any:
    text = raw.decode("utf-8")
    if path.endswith((".yaml", ".yml")):
        return yaml.safe_load(text)
    return json.loads(text)


def _load_source(emap: EvidenceMap, name: str, ctx: Context) -> tuple[EvidenceSource | None, Path | None]:
    source = emap.sources.get(name)
    if source is None:
        return None, None
    root = ctx.evidence_root if source.base == "evidence" else ctx.repo_root
    return source, Path(root) / source.path


def _read_count(data: Any, count_key: str, path: str) -> dict[str, Any]:
    """The count at `count_key` (or why it is missing) and the `not_measurable_reason` next to it."""
    try:
        count = select_values(data, count_key)[0]
    except LookupError as exc:
        return {"count": None, "count_reason": f"{path}: count {exc.args[0]}"}
    parent = count_key.rpartition(".")[0]
    try:
        note = select_values(data, f"{parent}.not_measurable_reason" if parent else "not_measurable_reason")[0]
    except LookupError:
        note = None
    return {"count": count, "not_measurable_reason": note if isinstance(note, str) else None}


def _read_control(data: Any, control_key: str, path: str) -> dict[str, Any]:
    """The control at `control_key`, or why it is missing (ADR-048); `gates._control_problem` judges it."""
    try:
        return {"control": select_values(data, control_key)[0]}
    except LookupError as exc:
        return {"control_reason": f"{path}: control {exc.args[0]}"}


def _stage_names(value: Any, key: str) -> tuple[str, ...]:
    if isinstance(value, list) and all(isinstance(s, str) for s in value):
        return tuple(value)
    raise LookupError(f"{key}: expected a list of stage names, got {value!r}")


def _at(data: Any, key: str) -> tuple[bool, Any]:
    """(present, value) at a dotted key without a wildcard, its segments read as `select_values` reads them (a
    numeric segment indexes a list); unlike `select_values`, a null value is present."""
    parent, _, leaf = key.rpartition(".")
    try:
        node = select_values(data, parent)[0] if parent else data
    except LookupError:
        return False, None
    if isinstance(node, dict) and leaf in node:
        return True, node[leaf]
    if isinstance(node, list) and leaf.isdigit() and int(leaf) < len(node):
        return True, node[int(leaf)]
    return False, None


def _read_list(data: Any, missing_key: str, stages: Sequence[str], path: str) -> dict[str, Any]:
    """The list at `missing_key`, or for an older file its `not_found` split by `stages`, as `_read_gaps` says."""
    parent = missing_key.rpartition(".")[0]
    present, value = _at(data, missing_key)
    if present:
        if value is None:
            return {"gaps_reason": f"no declared chain ({missing_key} is null)"}
        try:
            return {"gaps": _stage_names(value, missing_key), "gaps_from": missing_key}
        except LookupError as exc:
            return {"gaps_reason": f"{path}: {exc.args[0]}"}
    older = f"{parent}.not_found" if parent else "not_found"
    try:
        not_found = _stage_names(select_values(data, older)[0], older)
    except LookupError as exc:
        return {"gaps_reason": f"{path}: key {missing_key} absent, and no list to split in its place ({exc.args[0]})"}
    if not stages:
        return {"gaps_reason": f"no declared chain (the evidence map names no stages to split {older} by)"}
    declared = set(stages)
    return {
        "gaps": tuple(s for s in not_found if s in declared),
        "gaps_from": f"{older}, split by the declared stages",
    }


def _read_chain(data: Any, chain_key: str, stages: Sequence[str], path: str) -> dict[str, Any]:
    """The chain at `chain_key` compared with the map's `stages` as sets; a mismatch or a chain that cannot be read
    gives `gaps_reason`, which holds the verdict back before the list's own reason (ADR-046).

    A null or an absent chain compares nothing: the list is then read as ADR-045 rules. The reason names the file's
    own source of the chain, read beside it at `<chain_key>_source`, when it is a string.
    """
    present, value = _at(data, chain_key)
    if not present or value is None:
        return {}
    try:
        chain = _stage_names(value, chain_key)
    except LookupError as exc:
        return {"gaps_reason": f"{path}: {exc.args[0]}"}
    found: dict[str, Any] = {"chain": chain}
    in_chain, in_map = set(chain), set(stages)
    in_map_only = list(dict.fromkeys(s for s in stages if s not in in_chain))
    in_report_only = list(dict.fromkeys(s for s in chain if s not in in_map))
    if in_map_only or in_report_only:
        source = _at(data, f"{chain_key}_source")[1]
        where = f"{chain_key}, from {source}" if isinstance(source, str) else chain_key
        found["gaps_reason"] = (
            f"declared chain changed since the report: in the map only: {', '.join(in_map_only) or 'none'}; "
            f"in the report only: {', '.join(in_report_only) or 'none'} ({where})"
        )
    return found


def _read_gaps(
    data: Any, missing_key: str, stages: Sequence[str], path: str, chain_key: str | None = None
) -> dict[str, Any]:
    """The list at `missing_key` of what the value leaves out (`gaps`, `gaps_from`), or why there is none
    (`gaps_reason`); ADR-045. With `chain_key`, also the chain the list was made against (ADR-046).

    The key holds the declared stages whose manifest the sum did not find. A null there is the file's own statement
    that the scene had no declared chain when it was written. A file from before the key existed has only the
    sibling `not_found` list (every stage without a manifest); the declared ones among it are taken with the
    evidence map's `stages`, the same split the report makes now, so the file's age alone holds nothing back.
    """
    found = _read_list(data, missing_key, stages, path)
    if chain_key is not None:
        found.update(_read_chain(data, chain_key, stages, path))
    return found


def measure(
    ref: EvidenceRef,
    threshold_key: str | None,
    emap: EvidenceMap,
    ctx: Context,
    profile_sha256: str | None = None,
    n_views: int | None = None,
    commit_key: str | None = None,
    stages_key: str | None = None,
    count_key: str | None = None,
    missing_key: str | None = None,
    chain_key: str | None = None,
    control_key: str | None = None,
) -> Measurement:
    """Read one evidence reference (and the threshold key, if any) from the map's source file.

    With `profile_sha256` (an exception that names a profile), the file counts only when it records
    that hash, no override, the GPU and the profile's `n_views` (`gates.profile_problem`); otherwise the
    measurement is missing. With `commit_key` the value counts only when the file's commit at that key is
    `ctx.head` (A7). With `stages_key` every declared stage `report.STAGES` knows must be a key under it;
    a missing one adds `missing` to the value, so a `subset` comparison fails, and is named (A10).
    With `count_key` the count at that key (and the `not_measurable_reason` beside it) is read from the
    same file, also when the value is missing, so the gate can say why (`gates._count_problem`).
    With `missing_key` the list of what the value leaves out is read from the same file, or made for an older
    file from its `not_found` list and the map's stages (`_read_gaps`); the gate is judged only when it is empty.
    With `chain_key` the chain that list was made against is compared with the map's stages (`_read_chain`).
    With `control_key` the control measured beside the value is read from the same file (`_read_control`).
    """
    source, file = _load_source(emap, ref.source, ctx)
    selected: dict[str, Any] = {"key": ref.key, "keys": ref.keys, "reduce": ref.reduce}
    if source is None or file is None:
        return Measurement(value=None, reason=f"source {ref.source} is not in the evidence map of {emap.scene}",
                           record={"source": ref.source}, **selected)  # fmt: skip
    record: dict[str, Any] = {"source": ref.source}
    if source.kernel is not None:
        record["kernel"] = source.kernel
    if source.base == "repo":
        record["base"] = "repo"
    if not file.is_file():
        return Measurement(value=None, path=source.path, reason=f"evidence file missing: {source.path}",
                           record=record, **selected)  # fmt: skip
    try:
        raw = file.read_bytes()
    except OSError as exc:
        return Measurement(value=None, path=source.path, reason=f"evidence file unreadable: {exc.strerror}",
                           record=record, **selected)  # fmt: skip
    sha = hashlib.sha256(raw).hexdigest()
    found: dict[str, Any] = {"path": source.path, "sha256": sha, "record": record, **selected}
    try:
        data = _parse_file(raw, source.path)
    except (UnicodeDecodeError, ValueError, yaml.YAMLError) as exc:
        return Measurement(value=None, reason=f"evidence file unreadable: {type(exc).__name__}", **found)
    if profile_sha256 is not None:
        problem = profile_problem(data, profile_sha256, n_views)
        if problem is not None:
            return Measurement(value=None, reason=f"{source.path}: {problem}", **found)
    if count_key is not None:
        found.update(_read_count(data, count_key, source.path))
    if missing_key is not None:
        found.update(_read_gaps(data, missing_key, emap.stages, source.path, chain_key))
    if control_key is not None:
        found.update(_read_control(data, control_key, source.path))
    try:
        value = read_value(data, ref)
    except LookupError as exc:
        return Measurement(value=None, reason=f"{source.path}: {exc.args[0]}", **found)
    if commit_key is not None:
        try:
            commit = select_values(data, commit_key)[0]
        except LookupError as exc:
            return Measurement(value=None, reason=f"{source.path}: commit {exc.args[0]}", **found)
        if commit != ctx.head:
            return Measurement(value=None, reason=f"record is of commit {commit}, HEAD is {ctx.head}", **found)
    reason: str | None = None
    if stages_key is not None:
        from world2.eval.report import STAGES

        try:
            listed = select_values(data, stages_key)[0]
        except LookupError as exc:
            return Measurement(value=None, reason=f"{source.path}: {exc.args[0]}", **found)
        present = set(listed) if isinstance(listed, dict) else set()
        missing = [s for s in emap.stages if s in STAGES and s not in present]
        if missing:
            value = sorted({*value, "missing"}) if isinstance(value, list) else value
            found["record"] = {**record, "missing_stages": missing}
            reason = f"declared stage(s) not in the report's {stages_key}: {', '.join(missing)}"
    threshold: float | None = None
    if threshold_key is not None:
        try:
            threshold = select_values(data, threshold_key)[0]
        except LookupError as exc:
            return Measurement(value=value, reason=f"{source.path}: threshold {exc.args[0]}", **found)
    return Measurement(value=value, threshold=threshold, reason=reason, **found)


def attest(gate: Gate, scene: str, emap: EvidenceMap, ctx: Context) -> Measurement:
    """An attestation gate: an entry for (gate, scene) whose attested file, if present, is unchanged."""
    entry = next((a for a in ctx.attestations if a.gate == gate.id and a.scene == scene), None)
    if entry is None:
        return Measurement(value=None, key=gate.id, reason=f"no attestation for {gate.id} on {scene}",
                           record={"source": ATTESTATIONS})  # fmt: skip
    attestations_file = Path(ctx.repo_root) / ctx.attestations_path
    record: dict[str, Any] = {"source": ATTESTATIONS, "base": "repo", "who": entry.who, "when": entry.when}
    sha = sha256_file(attestations_file) if attestations_file.is_file() else None
    found: dict[str, Any] = {"path": ctx.attestations_path, "sha256": sha, "key": gate.id, "record": record}
    if entry.source is None or entry.sha256 is None:  # A1: the inspected file and its hash are part of it
        return Measurement(value=None, reason="attestation names no file and SHA-256", **found)
    record.update({"attested_source": entry.source, "attested_sha256": entry.sha256})
    source, file = _load_source(emap, entry.source, ctx)
    if source is None or file is None:
        reason = f"attested source {entry.source} is not in the evidence map of {emap.scene}"
        return Measurement(value=None, reason=reason, **found)
    record.update({"attested_path": source.path, "attested_base": source.base})
    if not file.is_file():
        return Measurement(value=None, reason=f"attested file missing: {source.path}", **found)
    if sha256_file(file) != entry.sha256:
        return Measurement(value=None, reason="attested file changed", **found)
    return Measurement(value=True, **found)


def _split(gate: Gate, ref: EvidenceRef, emap: EvidenceMap, ctx: Context) -> tuple[str | None, bool]:
    """(split kind, declared): from the file's `split_key`, else the map's declared `split`."""
    source, file = _load_source(emap, ref.source, ctx)
    if source is None or file is None:
        return None, False
    if source.split_key is not None and file.is_file():
        try:
            value = select_values(_parse_file(file.read_bytes(), source.path), source.split_key)[0]
        except (OSError, LookupError, UnicodeDecodeError, ValueError, yaml.YAMLError):
            value = None
        if isinstance(value, str) and value in SPLIT_LABELS:
            return value, False
    if source.split is not None:
        return source.split, True
    return None, False


# --- the report ------------------------------------------------------------------------------------------


def _evaluate(
    gate: Gate, scene: str, emap: EvidenceMap, exception: GateException | None, ctx: Context
) -> dict[str, Any]:
    ref = emap.overrides.get(gate.id, gate.evidence)
    if gate.id in emap.threshold_keys:  # the report records the key actually read
        gate = replace(gate, threshold_key=emap.threshold_keys[gate.id])
    if ref.source == ATTESTATIONS:
        default = attest(gate, scene, emap, ctx)
    else:
        default = measure(
            ref, gate.threshold_key, emap, ctx, commit_key=gate.commit_key, stages_key=gate.stages_key,
            **_value_conditions(gate),
        )  # fmt: skip
    exception_measurement = None
    profile_sha256: str | None = None
    conditions: list[dict[str, Any]] = []
    withheld: str | None = None  # A5's reason, when an unshown condition held the exception's value back
    if exception is not None:
        if exception.profile is None:
            exception_measurement = measure(
                exception.evidence, exception.threshold_key, emap, ctx, **_value_conditions(gate)
            )  # fmt: skip
        else:
            profile_file = Path(ctx.repo_root) / exception.profile
            if profile_file.is_file():
                profile_sha256 = sha256_file(profile_file)
                exception_measurement = measure(
                    exception.evidence, exception.threshold_key, emap, ctx, profile_sha256=profile_sha256,
                    n_views=_profile_views(profile_file), **_value_conditions(gate),
                )  # fmt: skip
            else:
                exception_measurement = Measurement.missing(f"profile file missing: {exception.profile}")
        conditions = [_condition(c, emap, ctx) for c in exception.conditions]
        unshown = next((c for c in conditions if c["passes"] is not True), None)
        if unshown is not None and exception_measurement.value is not None:  # A5: never an exception on trust
            withheld = f"condition not shown: {unshown['text']}"
            exception_measurement = replace(exception_measurement, value=None, reason=withheld)
    split, declared = _split(gate, ref, emap, ctx) if gate.learned_model else (None, False)
    result = evaluate_gate(gate, default, exception, exception_measurement, split=split)
    if exception is not None and exception.profile is not None:
        result["exception"]["profile_sha256"] = profile_sha256
    if conditions:
        result["exception"]["conditions"] = conditions
    if withheld is not None:  # A5's reason leads; a problem found after it (a short count) follows, never replaces it
        later = result["exception"].get("reason")
        result["exception"]["reason"] = withheld if later in (None, withheld) else f"{withheld}; {later}"
    if declared:
        result["split_declared"] = True
    return result


def _value_conditions(gate: Gate) -> dict[str, Any]:
    """The keys of the gate's conditions on its value, read from the same file as the value: under an exception, from
    the exception's own file (ADR-043, ADR-045, ADR-046, ADR-048)."""
    return {
        "count_key": gate.count_key,
        "missing_key": gate.missing_key,
        "chain_key": gate.chain_key,
        "control_key": gate.control_key,
    }


def _profile_views(profile_file: Path) -> int | None:
    """The profile's `n_views`, when it names one (the dense profile does: ADR-024 compares every view)."""
    try:
        data = yaml.safe_load(profile_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    views = data.get("n_views") if isinstance(data, dict) else None
    return views if isinstance(views, int) and not isinstance(views, bool) else None


def _condition(condition: Condition, emap: EvidenceMap, ctx: Context) -> dict[str, Any]:
    """One condition of an exception's ADR measured on the evidence: shown (passes true) or not."""
    m = measure(condition.evidence, None, emap, ctx)
    passes, reason = _judge(condition.comparator, condition.threshold, m)
    entry: dict[str, Any] = {
        "text": condition.text,
        "value": m.value,
        "comparator": condition.comparator,
        "threshold": condition.threshold,
        "passes": passes,
        "evidence": m.evidence(),
    }
    if reason or m.reason:
        entry["reason"] = reason or m.reason
    return entry


def _scope(gate: Gate, emap: EvidenceMap, reference: EvidenceMap | None) -> tuple[EvidenceMap | None, str | None]:
    """(map to evaluate the gate with, or None and the reason it is not in scope)."""
    stage = gate.requires_stage
    if emap.kind == "synthetic":
        if gate.scope != "synthetic":
            return None, f"scope {gate.scope}: measured in real-scene reports"
        if stage is not None and stage not in emap.stages:
            return None, f"profile {emap.scene} runs no {stage} stage"
        return emap, None
    if gate.scope == "repo":
        return emap, None
    if gate.scope == "scene":
        if stage is not None and stage not in emap.stages:
            return None, f"scene declares no {stage} stage"
        return emap, None
    if reference is None:
        return None, f"no evidence map loaded for the synthetic reference {emap.synthetic}"
    if stage is not None and stage not in reference.stages:
        return None, f"synthetic reference {reference.scene} declares no {stage} stage"
    return reference, None


def build_report(
    gates: Sequence[Gate],
    exceptions: Sequence[GateException],
    emap: EvidenceMap,
    ctx: Context,
    reference: EvidenceMap | None = None,
    generated: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The report of spec §5.3 for `emap.scene`; `reference` is the map named by a real map's `synthetic:`."""
    by_gate = {e.gate: e for e in exceptions}
    generated = generated or git_state(ctx.repo_root)
    if ctx.head is None:
        ctx = replace(ctx, head=generated.get("commit"))
    fixed = {g.id for g in gates if g.threshold_key is None}
    for checked in (m for m in (emap, reference) if m is not None):
        for gate_id in sorted(set(checked.threshold_keys) & fixed):
            raise GateRegisterError(f"evidence map of {checked.scene}: override {gate_id} gives a threshold_key, "
                                    "but the gate has a fixed threshold")  # fmt: skip
    results: list[dict[str, Any]] = []
    not_in_scope: list[dict[str, str]] = []
    for gate in gates:
        use, reason = _scope(gate, emap, reference)
        if use is None:
            not_in_scope.append({"id": gate.id, "reason": reason or "not in scope"})
            continue
        result = _evaluate(gate, use.scene, use, by_gate.get(gate.id), ctx)
        if use is not emap:
            result["reference"] = use.scene
        results.append(result)
    status, _ = overall_status(results)
    counts = {s: sum(1 for r in results if r["binding"] and r["status"] == s) for s in ("pass", "fail", "pending")}
    counts["exception"] = sum(1 for r in results if r["binding"] and r["status"] == "exception")
    return {
        "schema": SCHEMA,
        "scene": emap.scene,
        "generated": generated,
        "status": status,
        "counts": counts,
        "gates": results,
        "not_in_scope": not_in_scope,
    }


def docs_copy(report: dict[str, Any]) -> dict[str, Any]:
    """The report without any evidence `path` (source name, hash, key and kernel stay); safe for git."""
    copied = copy.deepcopy(report)
    for result in copied["gates"]:
        for part in ("default", "exception"):
            block = result.get(part)
            if not block:
                continue
            evidences = [block.get("evidence")] + [c.get("evidence") for c in block.get("conditions") or []]
            for evidence in (e for e in evidences if isinstance(e, dict)):
                evidence.pop("path", None)
                evidence.pop("attested_path", None)
    return copied


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return "[" + ", ".join(str(v) for v in value) + "]"
    return str(value).lower() if isinstance(value, bool) else str(value)


def to_markdown(report: dict[str, Any]) -> str:
    """A human-readable page of the report (gates, values, evidence hashes and what is out of scope)."""
    gen = report["generated"]
    counts = report["counts"]
    lines = [
        f"# Acceptance report — {report['scene']}",
        "",
        f"Status: **{report['status']}** (binding gates: {counts['pass']} pass, {counts['fail']} fail, "
        f"{counts['pending']} pending, {counts['exception']} exception)",
        "",
        f"Generated from commit `{gen.get('commit')}` at {gen.get('when')}"
        + (" — **dirty tree**" if gen.get("dirty") else ""),
        "",
        "| Gate | Status | Binding | Value | Condition | Split | Evidence | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in report["gates"]:
        block = result["default"]
        evidence = block["evidence"]
        key = evidence.get("key") or ", ".join(evidence.get("keys") or [])
        if evidence.get("reduce"):
            key = f"{evidence['reduce']}({key})"
        sha = (evidence.get("sha256") or "")[:12]
        where = f"{evidence.get('source', '')}:{key} `{sha}`" if sha else f"{evidence.get('source', '')}:{key}"
        threshold = block.get("threshold_key") and f"{_fmt(block['threshold'])} ({block['threshold_key']})"
        condition = f"{block['comparator']} {threshold or _fmt(block['threshold'])}"
        if block.get("count"):  # a gate judged only on enough items: what it needs and what the file gives
            count = block["count"]
            condition += f" on {count['key']} >= {count['required']} ({_fmt(count['value'])})"
        if block.get("control"):  # a gate judged only when its control meets the same limit
            control = block["control"]
            condition += f" control {control['key']} {block['comparator']} {_fmt(block['threshold'])} "
            condition += f"({_fmt(control['value'])})"
        if block.get("missing"):  # a gate judged only on a complete value: the list of what it leaves out
            condition += f" on {block['missing']['key']} empty ({_fmt(block['missing']['value'])})"
        notes = [block.get("reason") or ""]
        if result.get("exception"):
            exc = result["exception"]
            notes.append(f"{exc['adr']} {exc['protocol']}: {_fmt(exc['value'])} ({exc.get('reason') or 'measured'})")
        if result.get("reference"):
            notes.append(f"from {result['reference']}")
        if result.get("split_declared"):
            notes.append("split declared")
        if result.get("note"):
            notes.append(str(result["note"]))
        lines.append(
            f"| {result['id']} | {result['status']} | {'yes' if result['binding'] else 'logged'} | "
            f"{_fmt(block['value'])} | {condition} | {_fmt(result.get('split'))} | {where} | "
            f"{'; '.join(n for n in notes if n)} |"
        )
    if report["not_in_scope"]:
        lines += ["", "## Not in scope", ""]
        lines += [f"- {entry['id']}: {entry['reason']}" for entry in report["not_in_scope"]]
    return "\n".join(lines) + "\n"


_GENERATED_REPORT_COPY = re.compile(r"docs/results/[^/]+\.acceptance\.json")


def _dirty_outside_report_copies(repo_root: Path) -> bool | None:
    """Whether a tracked file other than a `docs/results/*.acceptance.json` copy differs from HEAD (None: no git)."""
    try:
        porcelain = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain=v1", "-z", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    fields = porcelain.split("\0")
    paths: list[str] = []
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if len(entry) < 4:
            continue
        paths.append(entry[3:])
        if entry[0] in "RC" or entry[1] in "RC":  # a rename or copy names its source in the next field
            paths.append(fields[i] if i < len(fields) else "")
            i += 1
    return any(not _GENERATED_REPORT_COPY.fullmatch(p) for p in paths)


def git_state(repo_root: Path) -> dict[str, Any]:
    """`{commit, when, dirty}` of `repo_root`. The commit is `check_record.git_head`'s (the HEAD `M0.check_green`
    compares with). Dirty means a tracked file differs from HEAD, except the tracked acceptance-report copies
    `docs/results/*.acceptance.json` that `make acceptance` itself rewrites (so a later scene's run does not see
    an earlier one's output as a change); untracked files do not count; None: not a git checkout.
    `check_record.git_head` keeps the strict meaning (every tracked file) for its own record."""
    commit, dirty = check_record.git_head(repo_root)
    if dirty:  # only narrows a dirty tree; an unreadable status keeps it dirty
        dirty = _dirty_outside_report_copies(repo_root) is not False
    return {"commit": commit, "when": datetime.now(UTC).isoformat(timespec="seconds"), "dirty": dirty}


# --- the command -------------------------------------------------------------------------------------------


def _json_text(obj: Any) -> str:
    """The report as `world2.common.io.save_json_strict` writes it (indent 2, sorted keys, strict JSON): a NaN or
    infinite number raises (pass the report through `world2.common.io.finite_report` first)."""
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)


def _verify(report_path: Path, evidence_root: Path, repo_root: Path, echo: Callable[[str], None]) -> int:
    if not report_path.is_file():
        echo(f"configuration error: no report to verify at {report_path}")
        return CONFIG_ERROR
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        echo(f"configuration error: cannot read {report_path}: {exc}")
        return CONFIG_ERROR
    if not isinstance(report, dict) or report.get("schema") != SCHEMA or not isinstance(report.get("gates"), list):
        echo(f"configuration error: {report_path} is not a {SCHEMA} report; nothing to verify")
        return CONFIG_ERROR
    problems = verify_hashes(report, evidence_root, repo_root)
    for problem in problems:
        echo(f"{problem['id']} ({problem['part']}): {problem['problem']}: {problem['path']}")
    if problems:
        echo(f"verify: {len(problems)} evidence file(s) changed, missing or not verifiable")
        return 1
    echo("verify: every evidence file is unchanged")
    return 0


def run_acceptance(
    scene: str,
    evidence_root: Path,
    out: Path,
    evidence_map: Path,
    docs_out: Path | None,
    register: Path,
    exceptions_path: Path,
    decisions: Path,
    attestations: Path,
    repo_root: Path,
    require_clean: bool = False,
    verify: bool = False,
    echo: Callable[[str], None] = print,
) -> int:
    """`world2 acceptance`: 0 pass, 1 fail, 2 pending; 3 for a configuration error or any other error while
    building or writing the report (nothing written; 1 means only that a binding gate failed)."""
    if verify:
        return _verify(out / f"{scene}.json", evidence_root, repo_root, echo)
    try:
        gates = load_register(register)
        exceptions = load_exceptions(exceptions_path, gates)
        check_exceptions(exceptions, accepted_adrs(decisions))
        ids = {g.id for g in gates}
        emap = load_evidence_map(evidence_map, ids)
        if emap.scene != scene:
            raise GateRegisterError(f"{evidence_map}: the map is for scene {emap.scene}, not {scene}")
        reference = None
        if emap.kind == "real":
            assert emap.synthetic is not None
            reference_path = evidence_map.parent / f"{emap.synthetic}.yaml"
            reference = load_evidence_map(reference_path, ids)
            if reference.kind != "synthetic":
                raise GateRegisterError(
                    f"{evidence_map}: synthetic: {emap.synthetic} names {reference_path}, "
                    f"which is kind {reference.kind}, not synthetic"
                )
        attested = load_attestations(attestations)
        check_attestations(attested, ids, evidence_map.parent)
        generated = git_state(repo_root)
        if require_clean and generated["dirty"] is not False:
            state = "dirty" if generated["dirty"] else "of unknown state (not a git checkout)"
            raise GateRegisterError(f"--require-clean: the working tree is {state}")
    except GateRegisterError as exc:
        echo(f"configuration error: {exc}")
        return CONFIG_ERROR
    try:
        attestations_rel = attestations.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        attestations_rel = attestations.name
    ctx = Context(evidence_root, repo_root, attested, attestations_rel)
    # Exit 1 means only "a binding gate failed": any other error building or writing the report is
    # reported as a configuration error (3) and leaves no report behind.
    written: list[Path] = []
    try:
        # strict JSON: a NaN or infinite number becomes null, its path listed under `nonfinite_nulls`
        report = finite_report(build_report(gates, exceptions, emap, ctx, reference=reference, generated=generated))
        outputs: list[tuple[Path, str]] = [
            (out / f"{scene}.json", _json_text(report)),
            (out / f"{scene}.md", to_markdown(report)),
        ]
        if docs_out is not None:
            outputs.append((docs_out / f"{scene}.acceptance.json", _json_text(docs_copy(report))))
        for path, text in outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            written.append(path)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
    except Exception as exc:  # every unexpected error becomes exit 3, never exit 1
        for path in written:
            path.with_name(path.name + ".tmp").unlink(missing_ok=True)
            path.unlink(missing_ok=True)
        echo(f"error: the acceptance report for {scene} could not be built or written: {type(exc).__name__}: {exc}")
        return CONFIG_ERROR
    counts = report["counts"]
    echo(
        f"acceptance {scene}: {report['status']} ({counts['pass']} pass, {counts['fail']} fail, "
        f"{counts['pending']} pending, {counts['exception']} exception; {len(report['not_in_scope'])} not in scope)"
        f" -> {out / f'{scene}.json'}"
    )
    _, code = overall_status(report["gates"])
    return code
