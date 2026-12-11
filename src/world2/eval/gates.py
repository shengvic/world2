"""Gate register, exceptions and status logic for the acceptance report (spec S1 §5.1–§5.3).

The register (`configs/gates.yaml`) holds every gate of `docs/03` §2 as data; exceptions
(`configs/gate_exceptions.yaml`) bind a gate to the protocol of an accepted ADR. Nothing here reads
evidence files: callers hand `evaluate_gate` a `Measurement`, and a missing or unreadable one is
`pending`, never `pass`.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from world2.common.io import note_read

STATUSES = ("pass", "fail", "pending", "exception")
EXIT_CODES = {"pass": 0, "fail": 1, "pending": 2}
SCOPES = ("scene", "synthetic", "repo")
COMPARATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": lambda value, threshold: value >= threshold,
    ">": lambda value, threshold: value > threshold,
    "<=": lambda value, threshold: value <= threshold,
    "<": lambda value, threshold: value < threshold,
    "==": lambda value, threshold: value == threshold,
    # every measured string is one the threshold accepts (M6: the distinct stage statuses are done or partial)
    "subset": lambda value, threshold: set(value) <= set(threshold),
}
REDUCERS = ("max", "all_equal", "distinct", "is_sha256")
# Reducers over several values (a `*` key or `keys`); `is_sha256` reads one plain key: true when it holds a
# 64-character lowercase hex digest (ADR-023: the shared prefix was verified by its hash).
_SINGLE_REDUCERS = ("is_sha256",)
# Split kinds come from `world2.jepa.splits.SPLITS`; a window split is not a clean holdout (S1-R6).
SPLIT_LABELS = {"rollout": "rollout", "window": "legacy"}

_GATE_ID = re.compile(r"[MS]\d\.[a-z0-9_]+")
_ADR_ID = re.compile(r"ADR-\d{3}")
_ADR_HEADING = re.compile(r"^## (ADR-\d{3})\b.*\((\w+)[^()]*\)\s*$")
_KEY_SEGMENT = re.compile(r"[A-Za-z0-9_\-]+|\*")

# A number, a boolean, or (for `==` over a `distinct` reduction) a tuple of strings.
Threshold = float | bool | tuple[str, ...]


class GateRegisterError(ValueError):
    """The register or the exceptions file is malformed, or an exception lacks an accepted ADR."""


@dataclass(frozen=True)
class EvidenceRef:
    """A symbolic evidence source (resolved to a file by the per-scene evidence map) and what is read in it.

    Either one dotted `key` (which may hold one `*` segment, then `reduce` is needed) or several `keys`
    combined by `reduce` (one of `REDUCERS`).
    """

    source: str
    key: str | None = None
    keys: tuple[str, ...] | None = None
    reduce: str | None = None


@dataclass(frozen=True)
class Gate:
    """One register entry: one separately checkable condition of `docs/03` §2."""

    id: str
    milestone: str
    text: str
    scope: str
    comparator: str
    threshold: Threshold | None
    binding: bool
    evidence: EvidenceRef
    requires_stage: str | None = None
    learned_model: bool = False
    threshold_key: str | None = None  # read the threshold from this key of the evidence source instead
    note: str | None = None  # shown in the report's Note column; never changes the status
    commit_key: str | None = None  # the record's commit at this key must equal git HEAD at report time
    stages_key: str | None = None  # every declared stage `report.STAGES` knows must be a key under this one
    # how many items the value was measured on (an integer at this key of the same source) and how many it needs:
    # fewer is `pending` (insufficient measurement), never pass or fail; both or neither, numeric comparators only
    count_key: str | None = None
    min_count: int | None = None
    # the list (at this key of the same source) of what the value leaves out: the gate is judged only when the list
    # is empty; a name in it, or no list, is `pending`, never pass or fail (ADR-045); numeric comparators only
    missing_key: str | None = None
    # the chain (at this key of the same source) the list at `missing_key` was made against: when the file holds one,
    # it must name the evidence map's `stages` as a set, else `pending` (ADR-046); only beside `missing_key`
    chain_key: str | None = None
    # a control measured beside the value (at this key of the same source): it must meet the gate's comparator and
    # limit before the value is judged, else `pending` (ADR-048, C2 B); numeric comparators only
    control_key: str | None = None


@dataclass(frozen=True)
class Condition:
    """One condition an exception's ADR states, read from evidence like a gate (spec §5.2)."""

    text: str
    evidence: EvidenceRef
    comparator: str
    threshold: Threshold


@dataclass(frozen=True)
class GateException:
    """A gate measured under the protocol an accepted ADR names (spec §5.2)."""

    gate: str
    adr: str
    protocol: str
    evidence: EvidenceRef
    comparator: str
    threshold: Threshold | None
    profile: str | None = None
    threshold_key: str | None = None
    conditions: tuple[Condition, ...] = ()


@dataclass(frozen=True)
class Measurement:
    """A value with its evidence record, or the reason it is missing (`value is None`).

    `threshold` is the value read from a gate's `threshold_key`; `record` holds further evidence
    fields the report keeps (source name, kernel, base, attestation who/when/hash).
    """

    value: Any
    path: str | None = None
    sha256: str | None = None
    key: str | None = None
    reason: str | None = None
    keys: tuple[str, ...] | None = None
    reduce: str | None = None
    threshold: float | None = None
    record: dict[str, Any] = field(default_factory=dict)
    count: Any = None  # the value at the gate's `count_key` (None: not read, or missing: `count_reason` says why)
    count_reason: str | None = None
    not_measurable_reason: str | None = None  # the file's own `not_measurable_reason` next to the count key
    # what the value leaves out, for a gate with a `missing_key` (None: no list, `gaps_reason` says why), and where
    # the list was read (`gaps_from`: the key itself, or the list an older file was split from)
    gaps: tuple[str, ...] | None = None
    gaps_reason: str | None = None
    gaps_from: str | None = None
    chain: tuple[str, ...] | None = None  # the chain at the gate's `chain_key`, when the file holds a list of names
    control: Any = None  # the value at the gate's `control_key` (None: not read, `control_reason` says why)
    control_reason: str | None = None

    @classmethod
    def missing(cls, reason: str, path: str | None = None, key: str | None = None) -> Measurement:
        return cls(value=None, path=path, key=key, reason=reason)

    def evidence(self) -> dict[str, Any]:
        evidence: dict[str, Any] = {"path": self.path, "sha256": self.sha256}
        if self.keys is not None:
            evidence["keys"] = list(self.keys)
        else:
            evidence["key"] = self.key
        if self.reduce is not None:
            evidence["reduce"] = self.reduce
        evidence.update(self.record)
        return evidence


# --- loading ----------------------------------------------------------------------------------------

_GATE_FIELDS = {f for f in Gate.__dataclass_fields__}
_GATE_REQUIRED = {"id", "milestone", "text", "scope", "comparator", "binding", "evidence"}
_EXCEPTION_FIELDS = {f for f in GateException.__dataclass_fields__}
_EXCEPTION_REQUIRED = {"gate", "adr", "protocol", "evidence", "comparator"}
_EVIDENCE_FIELDS = {"source", "key", "keys", "reduce"}
_CONDITION_FIELDS = {"text", "evidence", "comparator", "threshold"}


def read_yaml(path: Path) -> Any:
    """Parse a configuration file; a missing, unreadable or invalid file is a `GateRegisterError` naming it."""
    note_read(path)
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise GateRegisterError(f"{path}: cannot read: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise GateRegisterError(f"{path}: not UTF-8 text") from exc
    except yaml.YAMLError as exc:
        raise GateRegisterError(f"{path}: not valid YAML: {exc}") from exc


def _read_list(path: Path) -> list[Any]:
    data = read_yaml(path)
    if data is None:
        return []
    if not isinstance(data, list):
        raise GateRegisterError(f"{path}: expected a list of entries, got {type(data).__name__}")
    return data


def _check_fields(entry: Any, name: str, allowed: set[str], required: set[str]) -> None:
    if not isinstance(entry, dict):
        raise GateRegisterError(f"{name}: expected a mapping")
    if missing := sorted(required - entry.keys(), key=str):
        raise GateRegisterError(f"{name}: missing field(s) {missing}")
    if unknown := sorted(entry.keys() - allowed, key=str):
        raise GateRegisterError(f"{name}: unknown field(s) {unknown}")


def _str(entry: dict[str, Any], field: str, name: str, optional: bool = False) -> Any:
    value = entry.get(field)
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise GateRegisterError(f"{name}: {field} must be a non-empty string")
    return value


def parse_key(value: Any, name: str, field_name: str = "key", wildcard: bool = True) -> str:
    """A dotted key such as `gates.camera_pose.details.translation_m`; at most one `*` segment if `wildcard`."""
    if not isinstance(value, str) or not all(_KEY_SEGMENT.fullmatch(s) for s in value.split(".")):
        raise GateRegisterError(f"{name}: {field_name} must be a dotted key such as 'a.b.c', got {value!r}")
    stars = value.split(".").count("*")
    if stars > (1 if wildcard else 0):
        allowed = "at most one '*' segment" if wildcard else "no '*' segment"
        raise GateRegisterError(f"{name}: {field_name} {value!r} may hold {allowed}")
    return value


def parse_evidence_ref(ref: Any, name: str) -> EvidenceRef:
    """`{source, key}` or `{source, keys: [...], reduce}`; a `*` key needs `reduce` (one of `REDUCERS`)."""
    if not isinstance(ref, dict):
        raise GateRegisterError(f"{name}: evidence must be a mapping with source and key (or keys and reduce)")
    _check_fields(ref, f"{name}: evidence", _EVIDENCE_FIELDS, {"source"})
    source = _str(ref, "source", name)
    if ("key" in ref) == ("keys" in ref):
        raise GateRegisterError(f"{name}: evidence must give exactly one of key and keys")
    reduce = ref.get("reduce")
    if reduce is not None and (not isinstance(reduce, str) or reduce not in REDUCERS):
        raise GateRegisterError(f"{name}: unknown evidence reduce {reduce!r}; use one of {list(REDUCERS)}")
    if "keys" in ref:
        keys = ref["keys"]
        if reduce in _SINGLE_REDUCERS:
            raise GateRegisterError(f"{name}: evidence reduce {reduce!r} reads one plain key, not keys")
        if not isinstance(keys, list) or not keys:
            raise GateRegisterError(f"{name}: evidence keys must be a non-empty list of dotted keys")
        parsed = tuple(parse_key(k, name, "keys", wildcard=False) for k in keys)
        if reduce is None:
            raise GateRegisterError(f"{name}: evidence keys need a reduce ({', '.join(REDUCERS)})")
        return EvidenceRef(source, keys=parsed, reduce=reduce)
    key = parse_key(ref["key"], name)
    if "*" in key.split(".") and reduce is None:
        raise GateRegisterError(f"{name}: evidence key {key!r} selects several values and needs a reduce")
    if reduce in _SINGLE_REDUCERS:
        if "*" in key.split("."):
            raise GateRegisterError(f"{name}: evidence reduce {reduce!r} reads one plain key, not a '*' key")
    elif "*" not in key.split(".") and reduce is not None:
        raise GateRegisterError(f"{name}: evidence reduce applies only to a '*' key or to keys")
    return EvidenceRef(source, key=key, reduce=reduce)


def _evidence(entry: dict[str, Any], name: str) -> EvidenceRef:
    return parse_evidence_ref(entry["evidence"], name)


def _comparison(entry: dict[str, Any], name: str) -> tuple[str, Threshold | None, str | None]:
    """(comparator, threshold, threshold_key): exactly one of threshold and threshold_key is given."""
    comparator = entry["comparator"]
    if not isinstance(comparator, str) or comparator not in COMPARATORS:
        raise GateRegisterError(f"{name}: unknown comparator {comparator!r}; use one of {sorted(COMPARATORS)}")
    threshold, threshold_key = entry.get("threshold"), entry.get("threshold_key")
    if (threshold is None) == (threshold_key is None):
        raise GateRegisterError(f"{name}: give exactly one of threshold and threshold_key")
    if threshold_key is not None:
        if comparator in ("==", "subset"):
            raise GateRegisterError(f"{name}: threshold_key needs a numeric comparator, not {comparator!r}")
        return comparator, None, parse_key(threshold_key, name, "threshold_key", wildcard=False)
    if comparator == "subset":
        if isinstance(threshold, list) and threshold and all(isinstance(t, str) for t in threshold):
            return comparator, tuple(threshold), None
        raise GateRegisterError(f"{name}: comparator 'subset' takes a non-empty list of strings")
    if comparator == "==":
        if isinstance(threshold, bool):
            return comparator, threshold, None
        if isinstance(threshold, list) and threshold and all(isinstance(t, str) for t in threshold):
            return comparator, tuple(threshold), None
        raise GateRegisterError(f"{name}: comparator '==' takes a boolean threshold or a list of strings")
    if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not math.isfinite(threshold):
        raise GateRegisterError(f"{name}: comparator {comparator!r} takes a finite numeric threshold")
    return comparator, float(threshold), None


def _parse_gate(entry: Any, index: int) -> Gate:
    name = f"entry {index}"
    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
        name = f"gate {entry['id']}"
    _check_fields(entry, name, _GATE_FIELDS, _GATE_REQUIRED)
    gate_id = _str(entry, "id", name)
    if not _GATE_ID.fullmatch(gate_id):
        raise GateRegisterError(f"{name}: id must look like 'M1.psnr' or 'S3.locality_psnr'")
    milestone = _str(entry, "milestone", name)
    if gate_id.split(".", 1)[0] != milestone:
        raise GateRegisterError(f"{name}: milestone {milestone!r} does not match the id")
    if not isinstance(entry["scope"], str) or entry["scope"] not in SCOPES:
        raise GateRegisterError(f"{name}: unknown scope {entry['scope']!r}; use one of {list(SCOPES)}")
    for flag in ("binding", "learned_model"):
        if flag in entry and not isinstance(entry[flag], bool):
            raise GateRegisterError(f"{name}: {flag} must be true or false")
    comparator, threshold, threshold_key = _comparison(entry, name)
    stages_key = entry.get("stages_key")
    if stages_key is not None:
        stages_key = parse_key(stages_key, name, "stages_key", wildcard=False)
        if comparator != "subset":
            raise GateRegisterError(f"{name}: stages_key goes with comparator 'subset', not {comparator!r}")
    commit_key = entry.get("commit_key")
    if commit_key is not None:
        commit_key = parse_key(commit_key, name, "commit_key", wildcard=False)
    count_key, min_count = entry.get("count_key"), entry.get("min_count")
    if (count_key is None) != (min_count is None):
        raise GateRegisterError(f"{name}: give both count_key and min_count, or neither")
    if count_key is not None:
        count_key = parse_key(count_key, name, "count_key", wildcard=False)
        if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count <= 0:
            raise GateRegisterError(f"{name}: min_count must be a positive integer, got {min_count!r}")
        if comparator in ("==", "subset"):
            raise GateRegisterError(f"{name}: count_key needs a numeric comparator, not {comparator!r}")
    missing_key = entry.get("missing_key")
    if missing_key is not None:
        missing_key = parse_key(missing_key, name, "missing_key", wildcard=False)
        if comparator in ("==", "subset"):
            raise GateRegisterError(f"{name}: missing_key needs a numeric comparator, not {comparator!r}")
    chain_key = entry.get("chain_key")
    if chain_key is not None:
        chain_key = parse_key(chain_key, name, "chain_key", wildcard=False)
        if missing_key is None:
            raise GateRegisterError(f"{name}: chain_key needs missing_key")
    control_key = entry.get("control_key")
    if control_key is not None:
        control_key = parse_key(control_key, name, "control_key", wildcard=False)
        if comparator in ("==", "subset"):
            raise GateRegisterError(f"{name}: control_key needs a numeric comparator, not {comparator!r}")
    return Gate(
        id=gate_id,
        milestone=milestone,
        text=_str(entry, "text", name),
        scope=entry["scope"],
        comparator=comparator,
        threshold=threshold,
        binding=entry["binding"],
        evidence=_evidence(entry, name),
        requires_stage=_str(entry, "requires_stage", name, optional=True),
        learned_model=entry.get("learned_model", False),
        threshold_key=threshold_key,
        note=_str(entry, "note", name, optional=True) if "note" in entry else None,
        commit_key=commit_key,
        stages_key=stages_key,
        count_key=count_key,
        min_count=min_count,
        missing_key=missing_key,
        chain_key=chain_key,
        control_key=control_key,
    )


def load_register(path: Path) -> list[Gate]:
    """Load `configs/gates.yaml`; raise `GateRegisterError` naming the bad entry."""
    gates = [_parse_gate(entry, i) for i, entry in enumerate(_read_list(path))]
    if not gates:
        raise GateRegisterError(f"{path}: the register is empty")
    seen: set[str] = set()
    for gate in gates:
        if gate.id in seen:
            raise GateRegisterError(f"{path}: duplicate gate id {gate.id}")
        seen.add(gate.id)
    return gates


def _conditions(value: Any, name: str) -> tuple[Condition, ...]:
    """The `conditions` of an exception: a list of `{text, evidence, comparator, threshold}`."""
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise GateRegisterError(f"{name}: conditions must be a non-empty list of mappings")
    conditions: list[Condition] = []
    for i, entry in enumerate(value):
        cname = f"{name}: condition {i}"
        if isinstance(entry, dict) and "threshold_key" in entry:
            raise GateRegisterError(f"{cname}: a condition takes a threshold, not a threshold_key")
        _check_fields(entry, cname, _CONDITION_FIELDS, _CONDITION_FIELDS)
        comparator, threshold, _ = _comparison(entry, cname)
        assert threshold is not None
        conditions.append(Condition(_str(entry, "text", cname), _evidence(entry, cname), comparator, threshold))
    return tuple(conditions)


def load_exceptions(path: Path, gates: Sequence[Gate] | None = None) -> list[GateException]:
    """Load `configs/gate_exceptions.yaml`, checked against `gates` (default: `gates.yaml` beside it)."""
    known = {g.id: g for g in (gates if gates is not None else load_register(Path(path).parent / "gates.yaml"))}
    exceptions: list[GateException] = []
    for i, entry in enumerate(_read_list(path)):
        name = f"exception {i}"
        if isinstance(entry, dict) and isinstance(entry.get("gate"), str):
            name = f"exception for {entry['gate']}"
        _check_fields(entry, name, _EXCEPTION_FIELDS, _EXCEPTION_REQUIRED)
        gate_id = _str(entry, "gate", name)
        if gate_id not in known:
            raise GateRegisterError(f"{name}: no gate {gate_id} in the register")
        if any(e.gate == gate_id for e in exceptions):
            raise GateRegisterError(f"{path}: duplicate exception for {gate_id}")
        adr = _str(entry, "adr", name)
        if not _ADR_ID.fullmatch(adr):
            raise GateRegisterError(f"{name}: adr must look like 'ADR-023'")
        comparator, threshold, threshold_key = _comparison(entry, name)
        gate = known[gate_id]
        if (comparator, threshold, threshold_key) != (gate.comparator, gate.threshold, gate.threshold_key):
            raise GateRegisterError(
                f"{name}: comparator and threshold must equal the gate's ({gate.comparator} "
                f"{gate.threshold if gate.threshold_key is None else gate.threshold_key}); "
                "an exception changes the protocol, never the threshold"
            )
        profile = _str(entry, "profile", name, optional=True)
        if profile is not None and not is_contained(profile):
            raise GateRegisterError(f"{name}: profile must be a repository-relative path, got {profile!r}")
        exceptions.append(
            GateException(
                gate=gate_id,
                adr=adr,
                protocol=_str(entry, "protocol", name),
                evidence=_evidence(entry, name),
                comparator=comparator,
                threshold=threshold,
                profile=profile,
                threshold_key=threshold_key,
                conditions=_conditions(entry.get("conditions"), name),
            )
        )
    return exceptions


def accepted_adrs(decisions_path: Path) -> set[str]:
    """ADR ids whose heading in `memory/DECISIONS.md` carries the status `accepted`.

    Headings read `## ADR-023 — Title (accepted, 2026-11-14)`; the status is the first word of the
    last parenthesis on the heading line. Prose in the body never counts.
    """
    accepted: set[str] = set()
    try:
        text = Path(decisions_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise GateRegisterError(f"{decisions_path}: cannot read the decisions file: {exc}") from exc
    for line in text.splitlines():
        match = _ADR_HEADING.match(line)
        if match and match.group(2).lower() == "accepted":
            accepted.add(match.group(1))
    return accepted


def check_exceptions(exceptions: Iterable[GateException], accepted: set[str]) -> None:
    """Refuse exceptions whose ADR is missing from the decisions file or not accepted (S1-R4, S1-A4)."""
    for exception in exceptions:
        if exception.adr not in accepted:
            raise GateRegisterError(
                f"exception for {exception.gate}: {exception.adr} is missing from the decisions file or not accepted"
            )


# --- evaluation --------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _judge(
    comparator: str, threshold: Threshold | None, measurement: Measurement | None
) -> tuple[bool | None, str | None]:
    """(passes, reason): passes is None when the measurement is missing or cannot be compared."""
    if measurement is None:
        return None, "no measurement"
    value = measurement.value
    if value is None:
        return None, measurement.reason or "no measurement"
    if not measurement.path or not measurement.sha256 or (measurement.key is None and measurement.keys is None):
        return None, "no evidence record"  # S1-R5: a verdict without path, hash and key cannot be re-checked
    if threshold is None:
        if measurement.threshold is None:
            return None, measurement.reason or "no threshold value"
        if not _is_number(measurement.threshold):
            return None, f"threshold: expected a finite number, got {measurement.threshold!r}"
        threshold = measurement.threshold
    if isinstance(threshold, bool):
        if not isinstance(value, bool):
            return None, f"expected a boolean, got {value!r}"
    elif isinstance(threshold, tuple):
        if not isinstance(value, list | tuple) or not all(isinstance(v, str) for v in value):
            return None, f"expected a list of strings, got {value!r}"
        if comparator == "subset":
            if not value:
                return None, "empty list: nothing was found"
            return bool(COMPARATORS["subset"](value, threshold)), None
        return sorted(value) == sorted(threshold), None
    elif not _is_number(value):
        return None, f"expected a finite number, got {value!r}"
    return bool(COMPARATORS[comparator](value, threshold)), None


def _count_problem(count_key: str, min_count: int, measurement: Measurement) -> tuple[str | None, bool]:
    """(reason, not measurable) when the count at `count_key` holds the verdict back, else (None, False).

    A count the file does not give, or not a non-negative integer, holds it back; so does a count below
    `min_count` ("insufficient measurement"). A count of 0 means nothing was measured: the value is dropped.
    """
    noun = count_key.rsplit(".", 1)[-1].removeprefix("n_")
    count = measurement.count
    if count is None:
        return measurement.count_reason or f"count {count_key} not read", False
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return f"count {count_key}: expected a non-negative integer, got {count!r}", False
    if count == 0:
        reason = f"not measurable: 0 of the {min_count} required {noun} completed ({count_key})"
        if measurement.not_measurable_reason:
            reason += f"; {measurement.not_measurable_reason}"
        return reason, True
    if count < min_count:
        return f"insufficient measurement: {count} of the {min_count} required {noun} completed ({count_key})", False
    return None, False


def _control_problem(
    control_key: str, comparator: str, limit: Threshold | None, measurement: Measurement
) -> str | None:
    """Why the control at `control_key` holds the verdict back, or None when it meets the gate's own limit.

    The control is the method measured where the answer is known (for `S4.real_reloc_position`, the rendered views):
    when it misses the limit, the value cannot tell the capture from the method, so it is neither pass nor fail.
    """
    control = measurement.control
    if control is None:
        return measurement.control_reason or f"control {control_key} not read"
    if not _is_number(control):
        return f"control {control_key}: expected a finite number, got {control!r}"
    assert isinstance(limit, int | float)  # a numeric comparator's limit, already checked by `_judge`
    if not COMPARATORS[comparator](control, limit):
        return f"control misses the limit: {control_key} is {control:.4g}, not {comparator} {limit:.4g}"
    return None


def _gaps_problem(missing_key: str, measurement: Measurement) -> str | None:
    """Why the list at `missing_key` holds the verdict back, or None when it is an empty list.

    A name in the list means the value leaves that item out: for a sum it is a lower bound, so neither a pass under
    the threshold nor a fail over it is known ("incomplete sum"). No list at all holds the verdict back too. A stage
    is in the list when it has no manifest or a manifest without numeric `metrics.seconds`, hence the wording.
    """
    if measurement.gaps_reason is not None:  # no list, a list that cannot be read, or a chain that changed (ADR-046)
        return measurement.gaps_reason
    gaps = measurement.gaps
    if gaps is None:
        return f"{missing_key} not read"
    if gaps:
        where = measurement.gaps_from or missing_key
        return f"incomplete sum: no manifest with metrics.seconds for {', '.join(gaps)} ({where})"
    return None


def _block(
    comparator: str,
    threshold: Threshold | None,
    threshold_key: str | None,
    measurement: Measurement | None,
    gate: Gate,
) -> dict[str, Any]:
    """One verdict block: the comparison, then the gate's conditions on the value, in ADR-048's order: the count
    (`count_key`), the control (`control_key`), then the chain and the list (`chain_key`, `missing_key`)."""
    count_key, min_count, missing_key = gate.count_key, gate.min_count, gate.missing_key
    passes, reason = _judge(comparator, threshold, measurement)
    value = measurement.value if measurement is not None else None
    count: dict[str, Any] | None = None
    if count_key is not None and min_count is not None:
        recorded = measurement.count if measurement is not None else None
        is_count = isinstance(recorded, int) and not isinstance(recorded, bool)
        count = {"key": count_key, "value": recorded if is_count else None, "required": min_count}
        # judged only on enough items; checked once the file was read (else the file's own reason stands)
        if measurement is not None and (measurement.count is not None or measurement.count_reason is not None):
            problem, not_measurable = _count_problem(count_key, min_count, measurement)
            if problem is not None:
                passes, reason = None, problem
                if not_measurable:
                    value = None
    control: dict[str, Any] | None = None
    if gate.control_key is not None:
        read = measurement.control if measurement is not None else None
        control = {"key": gate.control_key, "value": read if _is_number(read) else None}
        # judged only when the method meets the limit on its own control; a value not judged keeps its own reason
        if measurement is not None and passes is not None:
            limit = measurement.threshold if threshold_key is not None else threshold
            problem = _control_problem(gate.control_key, comparator, limit, measurement)
            if problem is not None:
                passes, reason = None, problem
    missing: dict[str, Any] | None = None
    if missing_key is not None:
        gaps = measurement.gaps if measurement is not None else None
        missing = {"key": missing_key, "value": None if gaps is None else list(gaps)}
        if measurement is not None and gaps is not None and measurement.gaps_from is not None:
            missing["read_from"] = measurement.gaps_from
        if gate.chain_key is not None and measurement is not None and measurement.chain is not None:
            missing["chain"] = {"key": gate.chain_key, "value": list(measurement.chain)}
        # judged only on a complete value; a value that was not judged keeps its own reason, and it stays shown
        if measurement is not None and passes is not None:
            problem = _gaps_problem(missing_key, measurement)
            if problem is not None:
                passes, reason = None, problem
    if threshold_key is not None:
        threshold = measurement.threshold if measurement is not None else None
    block: dict[str, Any] = {
        "value": value,
        "comparator": comparator,
        "threshold": list(threshold) if isinstance(threshold, tuple) else threshold,
        "passes": passes,
        "evidence": (measurement or Measurement(value=None)).evidence(),
    }
    if threshold_key is not None:
        block["threshold_key"] = threshold_key
    if count is not None:
        block["count"] = count
    if control is not None:
        block["control"] = control
    if missing is not None:
        block["missing"] = missing
    if reason is not None:
        block["reason"] = reason
    elif measurement is not None and measurement.reason is not None:
        block["reason"] = measurement.reason  # a judged value may still say why (M6: stages missing)
    return block


def _split_label(gate: Gate, split: str | None) -> str | None:
    if not gate.learned_model:
        return None
    if split is None:
        return "unknown"
    if split not in SPLIT_LABELS:
        raise ValueError(f"{gate.id}: split must be one of {sorted(SPLIT_LABELS)} or None, got {split!r}")
    return SPLIT_LABELS[split]


def profile_problem(data: Any, expected_sha256: str, n_views: int | None = None) -> str | None:
    """Why a run's evidence does not count for an exception that names a profile (spec §5.2), or None.

    The run must record the SHA-256 of the committed profile file as `profile.sha256`, an empty
    `overrides` list and `device: cuda` (`renderer: auto` may fall back to the CPU); `expected_sha256` is
    the hash of that file as committed now. With `n_views` (the profile's view count) the run must
    record that many views and a per-view value for each of them (ADR-024: every view is compared).
    """
    if not isinstance(data, dict):
        return "the evidence file records no profile"
    profile = data.get("profile")
    recorded = profile.get("sha256") if isinstance(profile, dict) else None
    if recorded != expected_sha256:
        return f"profile.sha256 {recorded} is not the committed profile's {expected_sha256}"
    overrides = data.get("overrides")
    if overrides != []:
        return f"the run took overrides {overrides!r}; it must record an empty list"
    if data.get("device") != "cuda":
        return f"the run recorded device {data.get('device')!r}; the profile is measured on 'cuda'"
    if n_views is not None:
        if data.get("n_views") != n_views:
            return f"the run recorded n_views {data.get('n_views')!r}; the profile names {n_views}"
        for part in ("default", "dense"):
            block = data.get(part)
            if part == "default" and block is None:
                continue
            per_view = block.get("per_view") if isinstance(block, dict) else None
            if not isinstance(per_view, list) or len(per_view) != n_views:
                count = len(per_view) if isinstance(per_view, list) else None
                return f"{part}.per_view holds {count} views; the profile names {n_views}"
    return None


def evaluate_gate(
    gate: Gate,
    default: Measurement | None,
    exception: GateException | None = None,
    exception_measurement: Measurement | None = None,
    split: str | None = None,
) -> dict[str, Any]:
    """One entry of the report's `gates` list (spec §5.3). Missing evidence is `pending`, never `pass`."""
    if exception is not None and exception.gate != gate.id:
        raise ValueError(f"exception for {exception.gate} given to gate {gate.id}")
    default_block = _block(gate.comparator, gate.threshold, gate.threshold_key, default, gate)
    exception_block: dict[str, Any] | None = None
    if exception is not None:
        exception_block = {
            "adr": exception.adr,
            "protocol": exception.protocol,
            # an exception changes the protocol, never the conditions on its value: the same `count_key` and
            # `min_count` (ADR-043), the same `missing_key` (ADR-045), `chain_key` (ADR-046) and `control_key` (ADR-048)
            **_block(exception.comparator, exception.threshold, exception.threshold_key, exception_measurement, gate),
        }
        if exception.profile is not None:
            exception_block["profile"] = exception.profile
    if default_block["passes"] is None:
        status = "pending"
    elif default_block["passes"]:
        status = "pass"
    elif exception_block is None:
        status = "fail"
    elif exception_block["passes"] is None:
        status = "pending"
    else:
        status = "exception" if exception_block["passes"] else "fail"
    result = {
        "id": gate.id,
        "status": status,
        "binding": gate.binding,
        "default": default_block,
        "exception": exception_block,
        "split": _split_label(gate, split),
    }
    if gate.note is not None:
        result["note"] = gate.note
    return result


def overall_status(gate_results: Iterable[dict[str, Any]]) -> tuple[str, int]:
    """(status, exit code): fail 1 if a binding gate fails, else pending 2 if one is pending, else pass 0.

    Logged gates never count. A report without a binding gate has nothing that passed, so it is pending.
    """
    binding: list[str] = []
    for result in gate_results:
        if result["status"] not in STATUSES:
            raise ValueError(f"{result.get('id')}: unknown status {result['status']!r}")
        if result["binding"]:
            binding.append(result["status"])
    if "fail" in binding:
        status = "fail"
    elif "pending" in binding or not binding:
        status = "pending"
    else:
        status = "pass"
    return status, EXIT_CODES[status]


def is_contained(rel: str) -> bool:
    """True when `rel` is a relative path that stays under the directory it is joined to."""
    path = Path(rel)
    return bool(rel) and not path.is_absolute() and ".." not in path.parts


def _check_file(problems: list[dict[str, Any]], entry: dict[str, Any], rel: Any, expected: Any, root: Path) -> None:
    entry = {**entry, "path": rel, "expected": expected}
    if not isinstance(rel, str) or not is_contained(rel):
        problems.append({**entry, "problem": "outside the evidence root", "actual": None})
        return
    path = Path(root) / rel
    if not path.is_file():
        problems.append({**entry, "problem": "missing", "actual": None})
    elif (actual := sha256_file(path)) != expected:
        problems.append({**entry, "problem": "changed", "actual": actual})


def verify_hashes(report: dict[str, Any], evidence_root: Path, repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Re-hash every file a report's verdicts rest on; return the ones that changed or disappeared (S1-A5).

    Checked: each block's evidence file, an exception's profile (`profile_sha256`, under `repo_root`), the
    file an attestation names (`attested_path`/`attested_sha256`) and each exception condition's file. A
    judged block (`passes` true or false) whose evidence names no path or hash is "not verifiable", so a
    docs copy (paths removed) or a legacy file never verifies. Evidence recorded with `base: repo` is read
    under `repo_root`; everything else under `evidence_root`. A path that is absolute or leaves its root is
    reported and never read.
    """
    problems: list[dict[str, Any]] = []

    def root_of(base: Any) -> Path:
        return Path(repo_root) if base == "repo" and repo_root is not None else Path(evidence_root)

    for result in report.get("gates", []):
        for part in ("default", "exception"):
            block = result.get(part) or {}
            evidence = block.get("evidence") or {}
            rel, expected = evidence.get("path"), evidence.get("sha256")
            entry = {"id": result["id"], "part": part}
            if rel is None or expected is None:
                if block.get("passes") is not None:
                    problems.append({**entry, "path": rel, "expected": expected, "problem": "not verifiable",
                                     "actual": None})  # fmt: skip
            else:
                _check_file(problems, entry, rel, expected, root_of(evidence.get("base")))
            if "attested_sha256" in evidence and evidence.get("attested_path") is not None:
                _check_file(
                    problems, {**entry, "part": f"{part} attested file"}, evidence["attested_path"],
                    evidence["attested_sha256"], root_of(evidence.get("attested_base")),
                )  # fmt: skip
            if part == "exception" and block.get("profile") is not None and block.get("profile_sha256"):
                _check_file(problems, {**entry, "part": "exception profile"}, block["profile"],
                            block["profile_sha256"], root_of("repo"))  # fmt: skip
            for i, condition in enumerate(block.get("conditions") or []):
                cev = condition.get("evidence") or {}
                if cev.get("path") is not None and cev.get("sha256") is not None:
                    _check_file(problems, {**entry, "part": f"exception condition {i}"}, cev["path"],
                                cev["sha256"], root_of(cev.get("base")))  # fmt: skip
    return problems
