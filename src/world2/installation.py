"""Read-only S6 §6.11 installation review. A revision is never activated by this module."""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal
from zipfile import BadZipFile

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat

from world2.common.io import sha256_file, sha256_json
from world2.eval.s6 import (
    UPSTREAM,
    inspect_inputs,
    installation_markdown,
    installation_summary,
    metrics_match,
    read_length,
)

_ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")]
_Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_XY = tuple[int, int]


class _Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        populate_by_name=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class Capture(_Record):
    captured_at: AwareDatetime
    method: Literal["stitched-360"]
    operator_role: str
    camera: str
    lens: str
    camera_height_m: PositiveFloat
    original_sha256: _Hash
    export_sha256: _Hash
    views_sha256: _Hash


class Permission(_Record):
    scope: tuple[Literal["record", "store", "process", "private_review"], ...]
    operator_role: Literal["fixture", "trained_operator"]
    reviewers: tuple[_ID, ...]
    valid_from: AwareDatetime
    retain_until: AwareDatetime
    withdrawn: bool


class Retake(_Record):
    minutes: PositiveFloat
    reason: str
    return_visit: bool
    cost_minor: NonNegativeInt


class Cost(_Record):
    currency: Annotated[str, Field(pattern="^[A-Z]{3}$")]
    basis: str
    base_minor: NonNegativeInt
    total_minor: NonNegativeInt


class Effort(_Record):
    minutes_by_stage: dict[_ID, PositiveFloat]
    retakes: tuple[Retake, ...]
    return_visits: NonNegativeInt
    total_minutes: PositiveFloat
    cost: Cost | None = None


class Artifacts(_Record):
    manifests: dict[_ID, _Hash]
    program_sha256: _Hash
    bundle_sha256: _Hash
    summary_sha256: _Hash
    page_sha256: _Hash
    measurements_sha256: _Hash


class Review(_Record):
    reviewer: _ID
    at: AwareDatetime
    decision: Literal["pending", "rejected", "simulation_only"]
    reason: str
    operator_visible: bool
    privacy_checked: bool
    replay_opened: bool
    candidate_sha256: _Hash


class _Identity(_Record):
    site_id: _ID
    zone_id: _ID
    revision_id: _ID


class CoverageCell(_Record):
    xy: _XY
    state: Literal["observed", "masked", "inaccessible", "unknown"]
    views: tuple[str, ...] = ()
    landmarks: tuple[_ID, ...] = ()
    uncertain_objects: tuple[NonNegativeInt, ...] = ()
    openings: tuple[str, ...] = ()
    reason: str = ""
    next_action: str = ""


class Survey(_Identity):
    """The requested grid and operator annotations, frozen separately before the reviewer narrows it."""

    origin_xy_m: tuple[float, float]
    cell_m: PositiveFloat
    requested: tuple[_XY, ...]
    cells: tuple[CoverageCell, ...]


class SiteRevision(_Identity):
    """First installation of one site and zone. The S5 program and viewer schemas stay unchanged."""

    schema_version: Literal["world2.site-revision/1"] = Field(alias="schema")
    parent: None
    scene: _ID
    synthetic: bool
    capture: Capture
    permission: Permission | None = None
    survey_sha256: _Hash
    approved_cells: tuple[_XY, ...]
    omitted_area_m2: Annotated[float, Field(ge=0)]
    opening_decisions: dict[str, Literal["simulated_route", "unresolved"]]
    effort: Effort | None = None
    artifacts: Artifacts
    review: Review | None = None

    @classmethod
    def read(cls, path: Path) -> SiteRevision:
        return cls.model_validate_json(_checked_json(path))

    def candidate_sha256(self) -> str:
        """Bind a review to the evidence, permissions, costs and approved subset it actually considered."""
        return sha256_json(self.model_dump(mode="json", by_alias=True, exclude={"review"}))


@dataclass(frozen=True)
class RevisionCheck:
    status: Literal["rejected", "verified_fixture", "ready_for_review"]
    issues: tuple[str, ...] = ()
    requested_area_m2: float = 0
    approved_area_m2: float = 0
    omitted_area_m2: float = 0
    areas_m2: dict[str, float] = field(default_factory=dict)
    operator_minutes: float = 0
    retakes: int = 0
    return_visits: int = 0
    cost_minor: int = 0
    currency: str | None = None
    reference_m: float | None = None
    opening_errors_m: dict[str, float | None] = field(default_factory=dict)
    unresolved_openings: int = 0
    replays: int = 0
    field_approved: Literal[False] = False
    physical_clearance: Literal[False] = False

    @property
    def ok(self) -> bool:
        return not self.issues and self.status != "rejected"


class _InvalidEvidenceError(ValueError):
    """A fixed, non-identifying explanation safe for the result."""


def _require(condition: object, issue: str) -> None:
    if not condition:
        raise _InvalidEvidenceError(issue)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _checked_json(path: Path) -> bytes:
    _require(not path.is_symlink() and path.is_file(), "missing or linked JSON")
    raw = path.read_bytes()
    value = json.loads(raw, object_pairs_hook=_unique)
    json.dumps(value, allow_nan=False)
    return raw


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(_checked_json(path))
    _require(isinstance(value, dict), "expected a JSON object")
    return value


def _member(root: Path, relative: str) -> Path:
    """Keep every reader under its private root, including S5 files named by the bundle."""
    name = PurePosixPath(relative)
    _require(
        name.parts
        and not name.is_absolute()
        and ".." not in name.parts
        and str(name) == relative
        and "\\" not in relative,
        "unsafe path",
    )
    path = root
    for part in name.parts:
        path /= part
        _require(not path.is_symlink(), "linked artifact")
    _require(path.is_file(), "missing artifact")
    return path


def _pin(root: Path, relative: str, digest: str) -> Path:
    path = _member(root, relative)
    _require(sha256_file(path) == digest, "artifact hash mismatch")
    return path


class _ViewerEntry(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: set[str] = set()
        self.styles: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "script":
            self.scripts.add((values.get("src") or "").removeprefix("./"))
        elif tag == "link" and values.get("rel") == "stylesheet":
            self.styles.add((values.get("href") or "").removeprefix("./"))


def _viewer_digest(root: Path, files: dict[str, str]) -> str:
    core = {"index.html", "build-info.json"}
    _require(core <= files.keys(), "missing static viewer")
    assets = files.keys() - core
    for name in assets:
        asset = PurePosixPath(name)
        _require(asset.parent == PurePosixPath("assets") and asset.suffix in {".js", ".css"}, "unexpected viewer file")
    entry = _ViewerEntry()
    entry.feed(_member(root, "index.html").read_text(encoding="utf-8"))
    entry.close()
    _require(
        entry.scripts
        and entry.scripts <= assets
        and entry.styles <= assets
        and all(name.endswith(".js") for name in entry.scripts)
        and all(name.endswith(".css") for name in entry.styles)
        and all(_member(root, name).stat().st_size > 0 for name in entry.scripts | entry.styles),
        "missing viewer entry asset",
    )
    return sha256_json(files)


def viewer_inventory_sha256(dist: Path) -> str:
    """Take the expected file inventory from an independently built stock viewer before eval and export."""
    _require(dist.is_dir() and not dist.is_symlink(), "missing trusted viewer")
    files = {}
    for path in dist.rglob("*"):
        _require(not path.is_symlink(), "linked viewer file")
        if path.is_file():
            files[path.relative_to(dist).as_posix()] = sha256_file(path)
    return _viewer_digest(dist, files)


def _rights(record: SiteRevision) -> None:
    permission, review = record.permission, record.review
    if not permission or not review:
        raise _InvalidEvidenceError("missing permission or decision")
    now = datetime.now(UTC)
    _require(
        not permission.withdrawn
        and record.capture.operator_role
        == permission.operator_role
        == ("fixture" if record.synthetic else "trained_operator")
        and review.reviewer in permission.reviewers
        and set(permission.scope) == {"record", "store", "process", "private_review"}
        and permission.valid_from <= record.capture.captured_at <= review.at <= now < permission.retain_until,
        "permission or review date",
    )
    _require(
        review.decision == "simulation_only" and review.replay_opened and review.reason.strip(), "review incomplete"
    )
    _require(not review.operator_visible and review.privacy_checked, "privacy")
    _require(review.candidate_sha256 == record.candidate_sha256(), "stale decision")
    cap = record.capture
    _require(all(s.strip() for s in (cap.operator_role, cap.camera, cap.lens)), "missing capture details")


def _effort(effort: Effort | None) -> dict[str, Any]:
    if not effort or not effort.cost:
        raise _InvalidEvidenceError("missing time or cost")
    cost = effort.cost
    _require(
        {"capture", "processing", "review"} <= effort.minutes_by_stage.keys()
        and all(r.reason.strip() for r in effort.retakes),
        "missing stage time or retake reason",
    )
    minutes = math.fsum(effort.minutes_by_stage.values()) + math.fsum(r.minutes for r in effort.retakes)
    _require(
        math.isclose(effort.total_minutes, minutes, rel_tol=0, abs_tol=1e-8)
        and effort.return_visits == sum(r.return_visit for r in effort.retakes),
        "attempt totals",
    )
    _require(
        cost.basis.strip() and cost.base_minor + sum(r.cost_minor for r in effort.retakes) == cost.total_minor,
        "incomplete cost",
    )
    return dict(
        operator_minutes=minutes,
        retakes=len(effort.retakes),
        return_visits=effort.return_visits,
        cost_minor=cost.total_minor,
        currency=cost.currency,
    )


def _coverage(record: SiteRevision, sheet: Survey, views: set[str], objects: set[int], checks: dict) -> dict[str, Any]:
    requested, approved = set(sheet.requested), set(record.approved_cells)
    cells = {c.xy: c for c in sheet.cells}
    _require(
        len(requested) == len(sheet.requested) == len(sheet.cells)
        and requested == cells.keys()
        and approved
        and approved <= requested
        and len(approved) == len(record.approved_cells),
        "incomplete or duplicate coverage",
    )
    area = sheet.cell_m**2
    omitted = (len(requested) - len(approved)) * area
    _require(math.isclose(omitted, record.omitted_area_m2, rel_tol=0, abs_tol=1e-9), "omitted area")
    counts = dict.fromkeys(("observed", "masked", "inaccessible", "unknown"), 0)
    openings: dict[str, _XY] = {}
    for cell in sheet.cells:
        counts[cell.state] += 1
        if cell.state == "observed":
            _require(cell.views and set(cell.views) <= views, "unsupported observation")
        else:
            _require(cell.xy not in approved, "gap in approved area")
        if cell.xy not in approved:
            _require(cell.reason.strip() and cell.next_action.strip(), "unexplained omission")
        _require(set(cell.uncertain_objects) <= objects, "unknown object")
        for name in cell.openings:
            _require(name.strip() and name not in openings, "duplicate opening")
            openings[name] = cell.xy
    results = {o["opening"]["name"]: o for o in checks["openings"]}
    _require(openings.keys() == results.keys() == record.opening_decisions.keys(), "missing opening")
    for name, claim in record.opening_decisions.items():
        if claim == "simulated_route":
            _require(
                openings[name] in approved
                and results[name]["status"] == "supported"
                and results[name]["physical_clearance"] is False,
                "unsupported clearance",
            )
    return dict(
        requested_area_m2=len(requested) * area,
        approved_area_m2=len(approved) * area,
        omitted_area_m2=omitted,
        areas_m2={k: n * area for k, n in counts.items()},
        opening_errors_m={k: r["absolute_error_m"] for k, r in results.items()},
        unresolved_openings=sum(v == "unresolved" for v in record.opening_decisions.values()),
    )


def _evidence(record: SiteRevision, root: Path) -> tuple[dict[str, Path], dict, dict, set[str]]:
    from world2.capture.views import capture_views, read_masked_frame
    from world2.eval.scale_check import scene_measurements

    files = record.artifacts
    _require(files.manifests.keys() == UPSTREAM.keys(), "stage set")
    paths, manifests = {}, {}
    for stage, digest in files.manifests.items():
        prefix = f"artifacts/{stage}/{record.scene}"
        path = _pin(root, f"{prefix}/manifest.json", digest)
        manifest = _json(path)
        _require(manifest["scene"] == record.scene and manifest["stage"] == stage, "scene identity")
        _pin(root, f"{prefix}/metrics.json", manifest["metrics_sha256"])
        paths[stage], manifests[stage] = path.parent, manifest
    evaluation = manifests["eval"]
    binding = evaluation["config"]["installation"]
    _require(
        {k: v for k, v in binding.items() if k != "viewer_inventory_sha256"}
        == {k: getattr(record, k) for k in ("site_id", "zone_id", "revision_id", "survey_sha256")},
        "revision identity",
    )
    cap, proxy, out = paths["capture"], paths["proxy"], paths["eval"]
    _pin(proxy, "scene_program.json", files.program_sha256)
    _pin(cap, "views.json", record.capture.views_sha256)
    for name in ("points.npz", "cameras.json"):
        _member(cap, name)
    for directory in ("frames", "frames/images", "frames/masks"):
        _require(not (cap / directory).is_symlink(), "linked capture data")
    index = capture_views(cap, projection="equirectangular")
    assert index is not None
    _require(
        index.source.original_sha256 == record.capture.original_sha256
        and index.source.export_sha256 == record.capture.export_sha256,
        "source identity",
    )
    solved = set(manifests["capture"]["diagnostics"]["registration"]["solved_ids"])
    posed = set(manifests["recon"]["view_split"]["train"] + manifests["recon"]["view_split"]["val"])
    views = {name for name in posed if index.group(name)[1] in solved}
    for name in index.frames:
        read_masked_frame(cap / "frames", index, name)
    checks = _json(_pin(out, "scale_check.json", files.measurements_sha256))
    recalculated = scene_measurements(cap, proxy, evaluation["config"])
    _require(sha256_json(checks) == sha256_json(recalculated), "changed measurements")
    metrics = _json(out / "metrics.json")
    reported = [stage for stage in UPSTREAM["eval"] if stage != "capture"]
    _require(
        metrics_match(metrics, evaluation)
        and metrics["projection"] == "equirectangular"
        and metrics["stages"] == reported
        and metrics["n_stages"] == len(reported)
        and metrics["scale_status"] == checks["length"]["status"]
        and metrics["scale_error"] == checks["length"]["scale_error"]
        and metrics["unresolved_openings"] == sum(o["status"] == "unresolved" for o in checks["openings"]),
        "inconsistent evaluation metrics",
    )
    verified = inspect_inputs({k: v for k, v in paths.items() if k != "eval"}, checks)
    _require(verified == evaluation["diagnostics"]["installation"], "changed eval inputs")
    summary = installation_summary(manifests, read_length(checks))
    page = _pin(out, "installation.md", files.page_sha256)
    saved = _json(_pin(out, "installation.json", files.summary_sha256))
    _require(
        sha256_json(saved) == sha256_json(summary) and page.read_bytes() == installation_markdown(summary).encode(),
        "changed aggregate report",
    )
    _require(
        summary["status"] == "ready_for_review"
        and summary["scale_status"] == "pass"
        and summary["camera_height_m"] == record.capture.camera_height_m
        and summary["synthetic"] is record.synthetic,
        "unverified installation evidence",
    )
    return paths, checks, manifests, views


def _bundle(record: SiteRevision, root: Path, paths: dict[str, Path], manifests: dict) -> tuple[int, set[int]]:
    import torch

    from world2.proxy.program import SceneProgram
    from world2.recon.gaussians import GaussianSet
    from world2.sim.rollout import Rollout
    from world2.viewer.bundle import Bundle, geometry_matches
    from world2.viewer.programs import NAMING_FIELDS, labels_compatible, match_program
    from world2.viewer.tracks import ROLLOUT_FILES, rollout_to_track

    pins = record.artifacts
    replay = _pin(root, "replay/bundle.json", pins.bundle_sha256)
    folder = replay.parent
    bundle = Bundle.model_validate_json(_checked_json(replay), strict=True)
    source = bundle.source
    _require(
        bundle.scene == record.scene
        and source.edit is None
        and bundle.worlds is None
        and source.proxy_manifest_sha == pins.manifests["proxy"]
        and source.rollouts_manifest_sha == pins.manifests["rollouts"]
        and source.name_objects_manifest_sha == pins.manifests["name_objects"],
        "wrong replay source",
    )
    viewer = bundle.viewer
    if viewer is None:
        raise _InvalidEvidenceError("missing static viewer")
    _require(not bundle.files.keys() & viewer.files.keys(), "overlapping bundle files")
    declared = {**bundle.files, **viewer.files}
    actual = set()
    for path in folder.rglob("*"):
        _require(not path.is_symlink(), "linked replay file")
        if path.is_file():
            actual.add(path.relative_to(folder).as_posix())
    _require(actual == {*declared, "bundle.json"} and "bundle.json" not in declared, "unlisted replay content")
    for rel, digest in declared.items():
        _pin(folder, rel, digest)
    trusted = manifests["eval"]["config"]["installation"]["viewer_inventory_sha256"]
    _require(_viewer_digest(folder, viewer.files) == trusted, "unexpected viewer build")
    info = _json(folder / "build-info.json")
    _require(
        info["commit"] == viewer.build_commit
        and info["lock_sha256"] == viewer.lock_sha256
        and info["dirty"] is viewer.build_dirty,
        "viewer identity",
    )

    _require(
        bundle.program == "program.json" and bundle.files.get(bundle.program) == pins.program_sha256, "program file"
    )
    program = SceneProgram.model_validate_json(_checked_json(folder / bundle.program))
    _require(
        program.name == record.scene and program.version == 1 and bundle.program_sha == program.sha(), "wrong program"
    )
    ids = {o.id for o in program.objects}
    if bundle.labels is None or bundle.labels_status != "applied":
        raise _InvalidEvidenceError("unverified labels")
    named = SceneProgram.model_validate_json(_checked_json(_member(paths["name_objects"], "scene_program.json")))
    labels = manifests["name_objects"]["metrics"]
    _require(
        labels_compatible(program, named)
        and labels["source_program_sha"] == program.sha()
        and labels["program_sha"] == bundle.labels.labels_program_sha == named.sha()
        and bundle.labels.file == "labels.json"
        and bundle.labels.file in bundle.files,
        "label source",
    )
    expected = {str(o.id): {k: getattr(o, k) for k in NAMING_FIELDS} for o in named.objects}
    _require(_json(folder / bundle.labels.file) == expected, "label mismatch")
    path = _pin(paths["proxy"], "splats.pt", manifests["proxy"]["diagnostics"]["splats_sha256"])
    try:
        # A downloaded package must never invoke the trusted-workspace pickle loader.
        tensors = torch.load(path, map_location="cpu", weights_only=True)["tensors"]
        _require(geometry_matches(bundle, program, named, GaussianSet(**tensors)), "replay geometry")
    except (pickle.UnpicklingError, EOFError, AssertionError, AttributeError, RuntimeError) as exc:
        raise _InvalidEvidenceError("invalid source splats") from exc
    tracks = bundle.rollouts
    _require(tracks and len({t.name for t in tracks}) == len(tracks), "missing or duplicate replay")
    inventory = manifests["rollouts"]["diagnostics"]["replay_sources"]
    _require(
        isinstance(inventory, dict) and len(inventory) == manifests["rollouts"]["metrics"]["n_rollouts"],
        "incomplete rollout inventory",
    )
    referenced = {bundle.program, bundle.labels.file, *(p.file for p in bundle.pieces)}
    referenced.update(t.file for t in tracks)
    referenced.update(t.media for t in tracks if t.media is not None)
    _require(bundle.files.keys() == referenced, "unexpected replay data")
    for track in tracks:
        _require(
            track.origin == "rollouts"
            and track.file == f"tracks/{track.name}.json"
            and track.file in bundle.files
            and track.name.isascii()
            and track.name.isalnum()
            and match_program(track.program_sha_recorded, program) == track.program_sha_form,
            "track identity",
        )
        stage = paths["rollouts"]
        prefix = f"rollouts/{track.name}"
        original = inventory[track.name]
        for name in ROLLOUT_FILES:
            _pin(stage, f"{prefix}/{name}", original[name])
        ro = Rollout.load(stage / prefix)
        index = ro.meta["index"]
        _require(
            type(index) is int
            and 0 <= index < len(inventory)
            and track.name == f"r{index:05d}"
            and ro.meta["program_sha"] == track.program_sha_recorded
            and track.frames == ro.n_frames > 0
            and track.blocked_steps == int(ro.blocked_flags().sum())
            and sha256_json(_json(folder / track.file)) == sha256_json(rollout_to_track(ro)),
            "changed replay",
        )
        if track.media is not None:
            _pin(stage, f"{prefix}/rgb.mp4", original["rgb.mp4"])
            _require(
                track.media == f"media/{track.name}.mp4" and bundle.files.get(track.media) == original["rgb.mp4"],
                "replay media",
            )
    return len(tracks), ids


def validate_revision(record: SiteRevision, root: Path) -> RevisionCheck:
    """Inspect only. This neither edits the active pointer nor makes a field or physical-clearance decision."""
    try:
        # Revalidate even after a model_copy update, which Pydantic accepts without validation.
        record = SiteRevision.model_validate(record)
        _rights(record)
        effort = _effort(record.effort)
        _require(root.is_dir() and not root.is_symlink(), "unsafe package root")
        sheet = Survey.model_validate_json(_checked_json(_pin(root, "survey.json", record.survey_sha256)))
        _require(all(getattr(sheet, k) == getattr(record, k) for k in _Identity.model_fields), "survey identity")
        paths, checks, manifests, views = _evidence(record, root)
        replays, objects = _bundle(record, root, paths, manifests)
        extent = _coverage(record, sheet, views, objects, checks)
        return RevisionCheck(
            "verified_fixture" if record.synthetic else "ready_for_review",
            replays=replays,
            reference_m=checks["length"]["observation"]["metres"],
            **effort,
            **extent,
        )
    except _InvalidEvidenceError as exc:
        return RevisionCheck("rejected", (str(exc),))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, ArithmeticError, BadZipFile):
        return RevisionCheck("rejected", ("invalid or incomplete private evidence",))
