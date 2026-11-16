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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

STATUSES = ("pass", "fail", "pending", "exception")
EXIT_CODES = {"pass": 0, "fail": 1, "pending": 2}
SCOPES = ("scene", "synthetic", "repo")
COMPARATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">=": lambda value, threshold: value >= threshold,
    ">": lambda value, threshold: value > threshold,
    "<=": lambda value, threshold: value <= threshold,
    "<": lambda value, threshold: value < threshold,
    "==": lambda value, threshold: value == threshold,
}
# Split kinds come from `world2.jepa.splits.SPLITS`; a window split is not a clean holdout (S1-R6).
SPLIT_LABELS = {"rollout": "rollout", "window": "legacy"}

_GATE_ID = re.compile(r"M\d\.[a-z0-9_]+")
_ADR_ID = re.compile(r"ADR-\d{3}")
_ADR_HEADING = re.compile(r"^## (ADR-\d{3})\b.*\((\w+)[^()]*\)\s*$")

Threshold = float | bool


class GateRegisterError(ValueError):
    """The register or the exceptions file is malformed, or an exception lacks an accepted ADR."""


@dataclass(frozen=True)
class EvidenceRef:
    """A symbolic evidence source (resolved to a file by the per-scene evidence map) and the key read in it."""

    source: str
    key: str


@dataclass(frozen=True)
class Gate:
    """One register entry: one separately checkable condition of `docs/03` §2."""

    id: str
    milestone: str
    text: str
    scope: str
    comparator: str
    threshold: Threshold
    binding: bool
    evidence: EvidenceRef
    requires_stage: str | None = None
    learned_model: bool = False


@dataclass(frozen=True)
class GateException:
    """A gate measured under the protocol an accepted ADR names (spec §5.2)."""

    gate: str
    adr: str
    protocol: str
    evidence: EvidenceRef
    comparator: str
    threshold: Threshold
    profile: str | None = None


@dataclass(frozen=True)
class Measurement:
    """A value with its evidence record, or the reason it is missing (`value is None`)."""

    value: float | bool | None
    path: str | None = None
    sha256: str | None = None
    key: str | None = None
    reason: str | None = None

    @classmethod
    def missing(cls, reason: str, path: str | None = None, key: str | None = None) -> Measurement:
        return cls(value=None, path=path, key=key, reason=reason)

    def evidence(self) -> dict[str, str | None]:
        return {"path": self.path, "sha256": self.sha256, "key": self.key}


# --- loading ----------------------------------------------------------------------------------------

_GATE_FIELDS = {f for f in Gate.__dataclass_fields__}
_GATE_REQUIRED = {"id", "milestone", "text", "scope", "comparator", "threshold", "binding", "evidence"}
_EXCEPTION_FIELDS = {f for f in GateException.__dataclass_fields__}
_EXCEPTION_REQUIRED = {"gate", "adr", "protocol", "evidence", "comparator", "threshold"}


def _read_list(path: Path) -> list[Any]:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as exc:
        raise GateRegisterError(f"{path}: not valid YAML: {exc}") from exc
    if data is None:
        return []
    if not isinstance(data, list):
        raise GateRegisterError(f"{path}: expected a list of entries, got {type(data).__name__}")
    return data


def _check_fields(entry: Any, name: str, allowed: set[str], required: set[str]) -> None:
    if not isinstance(entry, dict):
        raise GateRegisterError(f"{name}: expected a mapping")
    if missing := sorted(required - entry.keys()):
        raise GateRegisterError(f"{name}: missing field(s) {missing}")
    if unknown := sorted(entry.keys() - allowed):
        raise GateRegisterError(f"{name}: unknown field(s) {unknown}")


def _str(entry: dict[str, Any], field: str, name: str, optional: bool = False) -> Any:
    value = entry.get(field)
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise GateRegisterError(f"{name}: {field} must be a non-empty string")
    return value


def _evidence(entry: dict[str, Any], name: str) -> EvidenceRef:
    ref = entry["evidence"]
    if not isinstance(ref, dict) or set(ref) != {"source", "key"}:
        raise GateRegisterError(f"{name}: evidence must have exactly the fields source and key")
    return EvidenceRef(_str(ref, "source", name), _str(ref, "key", name))


def _comparison(entry: dict[str, Any], name: str) -> tuple[str, Threshold]:
    comparator, threshold = entry["comparator"], entry["threshold"]
    if comparator not in COMPARATORS:
        raise GateRegisterError(f"{name}: unknown comparator {comparator!r}; use one of {sorted(COMPARATORS)}")
    if comparator == "==":
        if not isinstance(threshold, bool):
            raise GateRegisterError(f"{name}: comparator '==' takes a boolean threshold")
        return comparator, threshold
    if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not math.isfinite(threshold):
        raise GateRegisterError(f"{name}: comparator {comparator!r} takes a finite numeric threshold")
    return comparator, float(threshold)


def _parse_gate(entry: Any, index: int) -> Gate:
    name = f"entry {index}"
    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
        name = f"gate {entry['id']}"
    _check_fields(entry, name, _GATE_FIELDS, _GATE_REQUIRED)
    gate_id = _str(entry, "id", name)
    if not _GATE_ID.fullmatch(gate_id):
        raise GateRegisterError(f"{name}: id must look like 'M1.psnr'")
    milestone = _str(entry, "milestone", name)
    if gate_id.split(".", 1)[0] != milestone:
        raise GateRegisterError(f"{name}: milestone {milestone!r} does not match the id")
    if entry["scope"] not in SCOPES:
        raise GateRegisterError(f"{name}: unknown scope {entry['scope']!r}; use one of {list(SCOPES)}")
    for flag in ("binding", "learned_model"):
        if flag in entry and not isinstance(entry[flag], bool):
            raise GateRegisterError(f"{name}: {flag} must be true or false")
    comparator, threshold = _comparison(entry, name)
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


def load_exceptions(path: Path, gates: Sequence[Gate] | None = None) -> list[GateException]:
    """Load `configs/gate_exceptions.yaml`, checked against `gates` (default: `gates.yaml` beside it)."""
    known = {g.id for g in (gates if gates is not None else load_register(Path(path).parent / "gates.yaml"))}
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
        comparator, threshold = _comparison(entry, name)
        exceptions.append(
            GateException(
                gate=gate_id,
                adr=adr,
                protocol=_str(entry, "protocol", name),
                evidence=_evidence(entry, name),
                comparator=comparator,
                threshold=threshold,
                profile=_str(entry, "profile", name, optional=True),
            )
        )
    return exceptions


def accepted_adrs(decisions_path: Path) -> set[str]:
    """ADR ids whose heading in `memory/DECISIONS.md` carries the status `accepted`.

    Headings read `## ADR-023 — Title (accepted, 2026-11-14)`; the status is the first word of the
    last parenthesis on the heading line. Prose in the body never counts.
    """
    accepted: set[str] = set()
    for line in Path(decisions_path).read_text().splitlines():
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


def _judge(comparator: str, threshold: Threshold, measurement: Measurement | None) -> tuple[bool | None, str | None]:
    """(passes, reason): passes is None when the measurement is missing or cannot be compared."""
    if measurement is None:
        return None, "no measurement"
    value = measurement.value
    if value is None:
        return None, measurement.reason or "no measurement"
    if not measurement.path or not measurement.sha256:
        return None, "no evidence record"  # S1-R5: a verdict without path and hash cannot be re-checked
    if isinstance(threshold, bool):
        if not isinstance(value, bool):
            return None, f"expected a boolean, got {value!r}"
    elif isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None, f"expected a finite number, got {value!r}"
    return bool(COMPARATORS[comparator](value, threshold)), None


def _block(comparator: str, threshold: Threshold, measurement: Measurement | None) -> dict[str, Any]:
    passes, reason = _judge(comparator, threshold, measurement)
    block: dict[str, Any] = {
        "value": measurement.value if measurement is not None else None,
        "comparator": comparator,
        "threshold": threshold,
        "passes": passes,
        "evidence": (measurement or Measurement(value=None)).evidence(),
    }
    if reason is not None:
        block["reason"] = reason
    return block


def _split_label(gate: Gate, split: str | None) -> str | None:
    if not gate.learned_model:
        return None
    if split is None:
        return "unknown"
    if split not in SPLIT_LABELS:
        raise ValueError(f"{gate.id}: split must be one of {sorted(SPLIT_LABELS)} or None, got {split!r}")
    return SPLIT_LABELS[split]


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
    default_block = _block(gate.comparator, gate.threshold, default)
    exception_block: dict[str, Any] | None = None
    if exception is not None:
        exception_block = {
            "adr": exception.adr,
            "protocol": exception.protocol,
            **_block(exception.comparator, exception.threshold, exception_measurement),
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
    return {
        "id": gate.id,
        "status": status,
        "binding": gate.binding,
        "default": default_block,
        "exception": exception_block,
        "split": _split_label(gate, split),
    }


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


def verify_hashes(report: dict[str, Any], evidence_root: Path) -> list[dict[str, Any]]:
    """Re-hash every evidence file a report names; return the ones that changed or disappeared (S1-A5)."""
    problems: list[dict[str, Any]] = []
    for result in report.get("gates", []):
        for part in ("default", "exception"):
            evidence = (result.get(part) or {}).get("evidence") or {}
            rel, expected = evidence.get("path"), evidence.get("sha256")
            if rel is None or expected is None:
                continue
            path = Path(evidence_root) / rel
            entry = {"id": result["id"], "part": part, "path": rel, "expected": expected}
            if not path.is_file():
                problems.append({**entry, "problem": "missing", "actual": None})
            elif (actual := sha256_file(path)) != expected:
                problems.append({**entry, "problem": "changed", "actual": actual})
    return problems
