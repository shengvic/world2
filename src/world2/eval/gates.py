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
REDUCERS = ("max", "all_equal", "distinct")
# Split kinds come from `world2.jepa.splits.SPLITS`; a window split is not a clean holdout (S1-R6).
SPLIT_LABELS = {"rollout": "rollout", "window": "legacy"}

_GATE_ID = re.compile(r"M\d\.[a-z0-9_]+")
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


def read_yaml(path: Path) -> Any:
    """Parse a configuration file; a missing, unreadable or invalid file is a `GateRegisterError` naming it."""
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
        if not isinstance(keys, list) or not keys:
            raise GateRegisterError(f"{name}: evidence keys must be a non-empty list of dotted keys")
        parsed = tuple(parse_key(k, name, "keys", wildcard=False) for k in keys)
        if reduce is None:
            raise GateRegisterError(f"{name}: evidence keys need a reduce ({', '.join(REDUCERS)})")
        return EvidenceRef(source, keys=parsed, reduce=reduce)
    key = parse_key(ref["key"], name)
    if "*" in key.split(".") and reduce is None:
        raise GateRegisterError(f"{name}: evidence key {key!r} selects several values and needs a reduce")
    if "*" not in key.split(".") and reduce is not None:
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
        raise GateRegisterError(f"{name}: id must look like 'M1.psnr'")
    milestone = _str(entry, "milestone", name)
    if gate_id.split(".", 1)[0] != milestone:
        raise GateRegisterError(f"{name}: milestone {milestone!r} does not match the id")
    if not isinstance(entry["scope"], str) or entry["scope"] not in SCOPES:
        raise GateRegisterError(f"{name}: unknown scope {entry['scope']!r}; use one of {list(SCOPES)}")
    for flag in ("binding", "learned_model"):
        if flag in entry and not isinstance(entry[flag], bool):
            raise GateRegisterError(f"{name}: {flag} must be true or false")
    comparator, threshold, threshold_key = _comparison(entry, name)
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
        return list(value) == list(threshold), None
    elif not _is_number(value):
        return None, f"expected a finite number, got {value!r}"
    return bool(COMPARATORS[comparator](value, threshold)), None


def _block(
    comparator: str, threshold: Threshold | None, threshold_key: str | None, measurement: Measurement | None
) -> dict[str, Any]:
    passes, reason = _judge(comparator, threshold, measurement)
    if threshold_key is not None:
        threshold = measurement.threshold if measurement is not None else None
    block: dict[str, Any] = {
        "value": measurement.value if measurement is not None else None,
        "comparator": comparator,
        "threshold": list(threshold) if isinstance(threshold, tuple) else threshold,
        "passes": passes,
        "evidence": (measurement or Measurement(value=None)).evidence(),
    }
    if threshold_key is not None:
        block["threshold_key"] = threshold_key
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


def profile_problem(data: Any, expected_sha256: str) -> str | None:
    """Why a run's evidence does not count for an exception that names a profile (spec §5.2), or None.

    The run must record the SHA-256 of the committed profile file as `profile.sha256` and an empty
    `overrides` list; `expected_sha256` is the hash of that file as committed now.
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
    default_block = _block(gate.comparator, gate.threshold, gate.threshold_key, default)
    exception_block: dict[str, Any] | None = None
    if exception is not None:
        exception_block = {
            "adr": exception.adr,
            "protocol": exception.protocol,
            **_block(exception.comparator, exception.threshold, exception.threshold_key, exception_measurement),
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


def is_contained(rel: str) -> bool:
    """True when `rel` is a relative path that stays under the directory it is joined to."""
    path = Path(rel)
    return bool(rel) and not path.is_absolute() and ".." not in path.parts


def verify_hashes(report: dict[str, Any], evidence_root: Path, repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Re-hash every evidence file a report names; return the ones that changed or disappeared (S1-A5).

    Evidence recorded with `base: repo` is read under `repo_root`; everything else under `evidence_root`.
    A path that is absolute or leaves its root is reported and never read.
    """
    problems: list[dict[str, Any]] = []
    for result in report.get("gates", []):
        for part in ("default", "exception"):
            evidence = (result.get(part) or {}).get("evidence") or {}
            rel, expected = evidence.get("path"), evidence.get("sha256")
            if rel is None or expected is None:
                continue
            entry = {"id": result["id"], "part": part, "path": rel, "expected": expected}
            if not isinstance(rel, str) or not is_contained(rel):
                problems.append({**entry, "problem": "outside the evidence root", "actual": None})
                continue
            root = repo_root if evidence.get("base") == "repo" and repo_root is not None else evidence_root
            path = Path(root) / rel
            if not path.is_file():
                problems.append({**entry, "problem": "missing", "actual": None})
            elif (actual := sha256_file(path)) != expected:
                problems.append({**entry, "problem": "changed", "actual": actual})
    return problems
