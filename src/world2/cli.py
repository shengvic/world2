"""world2 command line: run stages locally, build the synthetic room, drive Kaggle."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer

from world2.common.budget import TimeBudget
from world2.common.paths import Workspace

app = typer.Typer(
    help="world2: customized world model from photos of one place", no_args_is_help=True, add_completion=False
)
kaggle_app = typer.Typer(help="Drive Kaggle T4 kernels", no_args_is_help=True)
app.add_typer(kaggle_app, name="kaggle")

Scene = Annotated[str, typer.Option("--scene", "-s", help="scene name (configs/scene/<scene>.yaml)")]
Overrides = Annotated[list[str] | None, typer.Option("--override", "-o", help="config override key.sub=value")]
Workspace_ = Annotated[
    Path | None, typer.Option("--workspace", "-w", help="artifacts root (default: cwd or /kaggle/working)")
]
Timeout = Annotated[float | None, typer.Option("--timeout", help="wall-clock budget in seconds")]


def _run(stage: str, scene: str, overrides: list[str] | None, workspace: Path | None, timeout: float | None) -> None:
    from world2 import stages

    ws = Workspace(workspace) if workspace else Workspace.default()
    cfg = stages.load_stage_config(stage, scene, overrides)
    stages.run(stage, scene, cfg, ws, TimeBudget.from_timeout(timeout))


@app.command()
def stage(
    name: Annotated[
        str,
        typer.Argument(
            help="capture|recon|proxy|name_objects|rollouts|jepa_features|jepa_train|jepa_plan_eval|eval|smoke|refiner_probe|refiner_train|refiner_eval|fetch_data"
            "|edit (see `world2 edit`)"
        ),
    ],
    scene: Scene = "simroom",
    override: Overrides = None,
    workspace: Workspace_ = None,
    timeout: Timeout = None,
) -> None:
    """Run one pipeline stage for a scene."""
    _run(name, scene, override, workspace, timeout)


def _make_shortcut(stage_name: str, help_text: str) -> None:
    def cmd(
        scene: Scene = "simroom", override: Overrides = None, workspace: Workspace_ = None, timeout: Timeout = None
    ) -> None:
        _run(stage_name, scene, override, workspace, timeout)

    cmd.__doc__ = help_text
    app.command(name=stage_name.replace("_", "-"))(cmd)


for _name, _help in [
    ("capture", "Frames + cameras.json (synthetic room, photos/video via COLMAP, or fetched dataset)."),
    ("recon", "Train Gaussian splats (gsplat on CUDA, tiny CPU fit otherwise)."),
    ("proxy", "Masks → object Gaussians → boxes → scene_program.json + MJCF."),
    ("rollouts", "Simulate random navigation/pushes and render rgb/proxy/depth/seg videos."),
    ("jepa_features", "Encode rollouts with V-JEPA 2 (or the tiny CPU encoder)."),
    ("jepa_train", "Train the action-conditioned latent predictor."),
    ("jepa_plan_eval", "Predictor horizon curve, critic AUROC and CEM planning success."),
    ("eval", "Collect metrics into report.json / report.md."),
    ("smoke", "GPU dependency probe (run inside Kaggle)."),
    ("name_objects", "CLIP names for the proxy boxes from their mask crops (ADR-015)."),
    ("refiner_probe", "T4 feasibility probe for the optional video refiner."),
    ("refiner_train", "LoRA training of the proxy-conditioned video refiner (M5)."),
    ("refiner_eval", "Refiner quality gate: LPIPS refined vs proxy on held-out rollouts."),
    ("fetch_data", "Download a public scene into the capture layout (Kaggle CPU kernel)."),
]:
    _make_shortcut(_name, _help)


@app.command("synth-room")
def synth_room(
    out: Annotated[Path, typer.Option("--out", help="output directory")] = Path("out/simroom"),
    views: int = 16,
    width: int = 96,
    height: int = 72,
    spacing: float = 0.15,
) -> None:
    """Generate the synthetic SimRoom: photos, cameras.json, GT scene program, masks, splats."""
    from world2.capture.synthetic import SimRoomSpec, make_simroom, write_simroom
    from world2.render.backend import get_renderer

    n_corner = min(4, views // 4)
    spec = SimRoomSpec(
        image_w=width, image_h=height, n_ring=max(1, views - n_corner), n_corner=n_corner, spacing=spacing
    )
    room = make_simroom(spec)
    paths = write_simroom(room, out, get_renderer("auto"))
    typer.echo(f"wrote {len(room.cameras)} views and GT to {out} ({len(room.gaussians)} Gaussians): {paths}")


@app.command("e2e-cpu")
def e2e_cpu(
    out: Annotated[Path, typer.Option("--out")] = Path("out/e2e"),
    scene: str = "simroom",
    stop_after: str | None = None,
    start_from: str | None = None,
) -> None:
    """Full pipeline on the synthetic room with CPU stand-ins (no downloads, no GPU)."""
    from world2 import stages

    ws = Workspace(out)
    order = ["capture", "recon", "proxy", "rollouts", "jepa_features", "jepa_train", "jepa_plan_eval", "eval"]
    if start_from:
        order = order[order.index(start_from) :]
    for st in order:
        cfg = stages.load_stage_config(st, scene, None)
        m = stages.run(st, scene, cfg, ws, TimeBudget.unlimited())
        keys = [
            k
            for k in (
                "n_frames",
                "psnr",
                "n_objects",
                "recovered_frac",
                "n_rollouts",
                "latent_dim",
                "improvement_at_h4",
                "success_rate",
                "auroc_mean",
                "seconds",
            )
            if k in m
        ]
        typer.echo(
            f"[e2e] {st}: " + ", ".join(f"{k}={m[k]:.3g}" if isinstance(m[k], float) else f"{k}={m[k]}" for k in keys)
        )
        if stop_after == st:
            break
    else:
        _run_e2e_edit(ws, scene, out)
        _write_synthetic_acceptance(ws, scene, out)
    typer.echo(f"report: {ws.artifacts / 'eval' / scene / 'report.md'}")


def _run_e2e_edit(ws: Workspace, scene: str, out: Path) -> None:
    """The e2e edit step (S3 Task 4): move, remove and add on the proxy world; locality is printed, not asserted."""
    from world2 import stages
    from world2.common.io import load_json
    from world2.eval.edit_e2e import build_e2e_edits
    from world2.eval.edit_plan import plan_edit
    from world2.proxy.program import SceneProgram

    program = SceneProgram.load(ws.artifacts / "proxy" / scene / "scene_program.json")
    edits = build_e2e_edits(program, scene)
    path = (out / "edits" / f"{edits.name}.json").resolve()
    edits.save(path)
    # gap #23: the critic branch runs on the real e2e upstreams (rollouts, jepa_features, jepa_train)
    # SimRoom proxy objects hold fewer than the room default of 500 Gaussians (fallback object list, no scan).
    critic = ["critic_enabled=true", "critic_pairs=3", "critic_max_tries=9", "critic_min_gaussians=50"]
    cfg = stages.load_stage_config("edit", scene, [f"edits={path}", *critic])
    stages.run("edit", scene, cfg, ws, TimeBudget.unlimited())
    d = ws.artifacts / "edit" / scene / edits.name
    m = load_json(d / "metrics.json")
    loc = m["locality_psnr_db"]
    loc_s = "n/a" if loc is None else f"{loc['min']:.2f} dB ({'pass' if loc['pass'] else 'fail'}, not asserted)"
    settle = m["settle"] or {"max_penetration_m": float("nan"), "gate_applies": False, "pass": None}
    det = m["determinism"]
    drive = m["drive"] or {}
    typer.echo(
        f"[e2e] edit: locality min {loc_s}, source_unchanged={m['source_unchanged']}, "
        f"determinism={None if det is None else det['pass']}, settle max_penetration="
        f"{settle['max_penetration_m']:.4f} m (gate_applies={settle['gate_applies']}, pass={settle['pass']}), "
        f"drive site={drive.get('site_id')} ({drive.get('site_kind')}), skipped={drive.get('sites_skipped')}, "
        f"crosses_edit_site={drive.get('crosses_edit_site')}, complete={m['complete']}"
    )
    missing = [
        p for p in stages.edit_required(m["site"] is not None, bool(cfg.get("compare", True))) if not (d / p).exists()
    ]
    failures = [f"missing:{p}" for p in missing]
    if m["complete"] is not True:
        failures.append(f"incomplete: {m['incomplete_reason']}")
    if m["source_unchanged"] is not True:
        failures.append("source changed")
    if det is None or det["pass"] is not True:
        failures.append("determinism")
    if drive.get("crosses_edit_site") is not True:
        failures.append("drive does not cross the edit site")
    # Ruling 16b, first feasible site in operation order. The measured boxes admit
    # the bin route, as does the reference room. Older proxies needed the crate.
    box, bin_id = (int(getattr(op, "id", -1)) for op in edits.ops[:2])
    skipped = [{"id": box, "kind": "move", "reason": "unreachable"}]
    if all(o.source == "lift+faces" for o in program.objects):
        expected = (bin_id, "remove", skipped)
    else:
        skipped.append({"id": bin_id, "kind": "remove", "reason": "no_route"})
        expected = (max(o.id for o in program.objects) + 1, "add", skipped)
    actual = (drive.get("site_id"), drive.get("site_kind"), drive.get("sites_skipped"))
    if actual != expected:
        failures.append(f"drive site and skipped sites: got {actual}, expected {expected}")
    if settle["gate_applies"] and settle["pass"] is not True:
        failures.append("settle gate")
    # R2-fix: the dry plan is the stage's own planning path, so the two agree
    plan = plan_edit(program, edits, cfg)
    planned = plan["drive"]
    fields = ("sites_skipped", "candidate", "crossing_frames")
    got_plan = (plan["orbit"]["kept"], planned["site"], *(planned[k] for k in fields))
    site = {"id": drive.get("site_id"), "kind": drive.get("site_kind")}
    got_stage = (m["clips"]["orbit_kept"], site, *(drive.get(k) for k in fields))
    if got_plan != got_stage:
        failures.append(f"dry plan {got_plan} differs from the stage {got_stage}")
    c = m.get("critic")
    if not isinstance(c, dict) or c.get("objects_source") not in ("ranked_file", "scan", "fallback"):
        failures.append(f"critic summary or objects_source missing: {c}")
    else:
        typer.echo(
            f"[e2e] edit critic: objects_source={c['objects_source']}, objects={c.get('objects')}, "
            f"valid pairs={c.get('n_pairs_valid')}, auroc overall={(c.get('auroc') or {}).get('overall')} "
            "(not asserted)"
        )
    if failures:
        typer.echo(f"[e2e] edit FAILED: {failures}", err=True)
        raise typer.Exit(1)


def _write_synthetic_acceptance(ws: Workspace, scene: str, out: Path) -> None:
    """The SimRoom evidence of a full e2e run: the proxy program scored against the ground truth (no cameras)."""
    from world2.common.io import save_json
    from world2.eval.acceptance import evaluate_synthetic
    from world2.proxy.program import SceneProgram

    predicted = SceneProgram.load(ws.artifacts / "proxy" / scene / "scene_program.json")
    truth = SceneProgram.load(ws.artifacts / "capture" / scene / "gt" / "scene_program.json")
    path = out / "validation" / "synthetic-acceptance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, evaluate_synthetic(predicted, truth))
    typer.echo(f"[e2e] synthetic acceptance evidence: {path}")


@app.command()
def acceptance(
    scene: Scene,
    evidence_root: Annotated[
        Path, typer.Option("--evidence-root", help="root the evidence map's paths are under")
    ] = Path("out"),
    out: Annotated[Path, typer.Option("--out", help="where <scene>.json and <scene>.md go")] = Path("out/acceptance"),
    evidence_map: Annotated[
        Path | None, typer.Option("--evidence-map", help="default configs/evidence/<scene>.yaml")
    ] = None,
    docs_out: Annotated[Path, typer.Option("--docs-out", help="where the path-free docs copy goes")] = Path(
        "docs/results"
    ),
    no_docs: Annotated[bool, typer.Option("--no-docs", help="do not write the docs copy")] = False,
    require_clean: Annotated[bool, typer.Option("--require-clean", help="refuse a dirty working tree")] = False,
    verify: Annotated[bool, typer.Option("--verify", help="re-hash the evidence of the existing report")] = False,
    register: Annotated[Path | None, typer.Option("--register", hidden=True)] = None,
    exceptions: Annotated[Path | None, typer.Option("--exceptions", hidden=True)] = None,
    decisions: Annotated[Path | None, typer.Option("--decisions", hidden=True)] = None,
    attestations: Annotated[Path | None, typer.Option("--attestations", hidden=True)] = None,
    repo: Annotated[Path | None, typer.Option("--repo-root", hidden=True)] = None,
) -> None:
    """Measure the gate register against one scene's evidence (exit 0 pass, 1 fail, 2 pending, 3 config error)."""
    from world2.common.paths import repo_root
    from world2.eval.acceptance_report import run_acceptance

    root = repo or repo_root()
    code = run_acceptance(
        scene=scene,
        evidence_root=evidence_root,
        out=out,
        evidence_map=evidence_map or root / "configs" / "evidence" / f"{scene}.yaml",
        docs_out=None if no_docs else docs_out,
        register=register or root / "configs" / "gates.yaml",
        exceptions_path=exceptions or root / "configs" / "gate_exceptions.yaml",
        decisions=decisions or root / "memory" / "DECISIONS.md",
        attestations=attestations or root / "configs" / "attestations.yaml",
        repo_root=root,
        require_clean=require_clean,
        verify=verify,
        echo=typer.echo,
    )
    raise typer.Exit(code)


@app.command("check-installation")
def check_installation(root: Annotated[Path, typer.Option("--root", help="Private S6 revision folder")]) -> None:
    """Check a private S6 handoff without activating it. Print only aggregate results."""
    import json
    from dataclasses import asdict

    from world2.installation import RevisionCheck, SiteRevision, validate_revision

    try:
        record = SiteRevision.read(root / "revision.json")
    except (OSError, ValueError):
        result = RevisionCheck("rejected", ("missing or malformed revision",))
    else:
        result = validate_revision(record, root)
    public = asdict(result)
    errors = public.pop("opening_errors_m")
    public["openings"] = len(errors)
    public["max_opening_error_m"] = max((v for v in errors.values() if v is not None), default=None)
    typer.echo(json.dumps(public, allow_nan=False, sort_keys=True))
    if not result.ok:
        raise typer.Exit(2)


@app.command("check-record")
def check_record(
    out: Annotated[Path, typer.Option("--out", help="where the record goes")] = Path(
        "out/validation/check-record.json"
    ),
    local_green: Annotated[
        bool | None,
        typer.Option("--local-green/--local-red", help="the local make check result; without it the record is null"),
    ] = None,
) -> None:
    """Record the local `make check` result plus this commit's CI run (read with gh): M0.check_green's evidence.

    Run it through `make check-record`, which runs `make check` first and calls this with `--local-green`
    only when it passes. Without `--local-green`/`--local-red` the local result is null, so `all_green` is."""
    from world2.common.paths import repo_root
    from world2.eval.check_record import write_check_record

    record = write_check_record(out, repo_root(), local_green=local_green)
    verdict = {True: "true", False: "false", None: "null (pending)"}[record["all_green"]]
    typer.echo(f"check record: all_green {verdict} — {record['reason']} -> {out}")


_T = TypeVar("_T")


def _key_values(items: list[str], option: str, cast: Callable[[str], _T]) -> dict[str, _T]:
    """``key=value`` options as a dict; a malformed item raises ``ValueError`` naming the option."""
    out: dict[str, _T] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise ValueError(f"{option} {item!r}: expected <key>=<value>")
        try:
            out[key] = cast(value)
        except ValueError as e:
            raise ValueError(f"{option} {item!r}: {value!r} does not parse") from e
    return out


def _same_file(a: Path, b: Path) -> bool:
    """``a`` and ``b`` name one file: equal after ``Path.resolve()``, or, when both exist, the same file by
    ``os.path.samefile`` (a hard link, or another spelling on a case-insensitive file system)."""
    if a.resolve() == b.resolve():
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:  # one of them does not exist (or cannot be read): nothing there to overwrite
        return False


@app.command()
def report(
    artifacts: Annotated[
        Path, typer.Option("--artifacts", help="root holding <stage>/<scene>/metrics.json (e.g. out/kaggle)")
    ] = Path("out/kaggle"),
    scene: str = "simroom",
    out: Annotated[Path, typer.Option("--out")] = Path("docs/results/report.md"),
    from_json: Annotated[
        Path | None,
        typer.Option("--json", help="render a pulled eval kernel report.json instead of collecting metrics"),
    ] = None,
    title: str | None = None,
    acceptance: Annotated[
        Path | None,
        typer.Option("--acceptance", help="<scene>.acceptance.json: also write the marked acceptance gate block"),
    ] = None,
    eval_kernel: Annotated[
        str | None, typer.Option("--eval-kernel", help="owner/slug of the eval kernel that wrote --json")
    ] = None,
    eval_version: Annotated[int | None, typer.Option("--eval-version", help="its version")] = None,
    evidence_map: Annotated[
        Path | None,
        typer.Option("--evidence-map", help="configs/evidence/<scene>.yaml: list the gates read outside this page"),
    ] = None,
    evidence_root: Annotated[
        Path, typer.Option("--evidence-root", help="root of the map's `evidence` paths, as shown")
    ] = Path("out"),
    add_artifacts: Annotated[
        Path | None,
        typer.Option(
            "--add-artifacts",
            help="with --json: add the stages found under this root (<stage>/<scene>/metrics.json), e.g. edit",
        ),
    ] = None,
    add_kernel: Annotated[
        list[str] | None,
        typer.Option("--add-kernel", help="<stage>=<user/slug> or <stage>.<upstream>=<user/slug> (repeatable)"),
    ] = None,
    add_version: Annotated[
        list[str] | None,
        typer.Option("--add-version", help="<stage>=<N> or <stage>.<upstream>=<N> (repeatable)"),
    ] = None,
) -> None:
    """Collect stage metrics into one markdown/json report (or re-render a pulled ``report.json``).

    ``--add-artifacts`` merges stages the eval kernel does not mount (the ``edit`` stage) into ``--json``;
    every check runs before anything is written, and a refused merge exits 2. A scene file
    (``configs/scene/<scene>.yaml``) that sets ``private: true`` gives a numbers-only page (ADR-025)."""
    from world2.common.config import load_yaml
    from world2.common.io import finite_report, load_json, recording_reads, save_json_strict
    from world2.common.paths import configs_dir
    from world2.eval.report import ReportMergeError, collect, require_general_report, to_markdown
    from world2.eval.report import add_artifacts as merge_artifacts

    if add_artifacts is None and (add_kernel or add_version):
        typer.echo("--add-kernel / --add-version need --add-artifacts", err=True)
        raise typer.Exit(2)
    if add_artifacts is not None and from_json is None:
        typer.echo("--add-artifacts needs --json (the report to add the stages to)", err=True)
        raise typer.Exit(2)
    # the page and the .json beside it never overwrite an input (a re-render in place replaced its --json)
    written = (out, out.with_suffix(".json"))
    inputs = {"--json": from_json, "--acceptance": acceptance, "--evidence-map": evidence_map}
    for target in written:
        for flag, given in inputs.items():
            if given is not None and _same_file(target, given):
                typer.echo(f"report: {target} is the {flag} input; write elsewhere; nothing written", err=True)
                raise typer.Exit(2)
    with recording_reads() as reads:  # and no file read under --artifacts / --add-artifacts either (review M1)
        scene_file = configs_dir() / "scene" / f"{scene}.yaml"
        private = bool(load_yaml(scene_file).get("private", False)) if scene_file.exists() else False
        try:
            rep = load_json(from_json) if from_json else collect(artifacts, scene, private=private)
            require_general_report(rep)
        except ValueError as exc:
            typer.echo(f"report: {exc}", err=True)
            raise typer.Exit(2) from None
        if add_artifacts is not None:
            try:
                kernels = _key_values(add_kernel or [], "--add-kernel", str)
                versions = _key_values(add_version or [], "--add-version", int)
                rep = merge_artifacts(rep, add_artifacts, scene, kernels, versions)
            except (ReportMergeError, ValueError) as e:
                typer.echo(f"report: {e}; nothing written", err=True)
                raise typer.Exit(2) from e
        if private:
            rep["private"] = True  # the saved <out>.json renders numbers only on its own too
        rep = finite_report(rep)  # strict JSON: NaN and infinities become null, their paths under `nonfinite_nulls`
        acc = dict(load_json(acceptance)) if acceptance else None
        files: dict[str, str] | None = None
        page_file: str | None = None
        if evidence_map is not None:
            from world2.common.paths import repo_root
            from world2.eval.acceptance_report import load_evidence_map

            emap = load_evidence_map(evidence_map)
            files = {
                name: src.path if src.base == "repo" else (evidence_root / src.path).as_posix()
                for name, src in emap.sources.items()
            }
            # where each shown file is, as the acceptance step finds it (a `repo` path is under the repository)
            located = {
                files[name]: repo_root() / src.path if src.base == "repo" else evidence_root / src.path
                for name, src in emap.sources.items()
            }
            # this page's own JSON: the .json written beside the page (the runbook's copy route), else the --json it
            # is rendered from (a page built elsewhere from the committed .json shows that file's figures)
            page_file = next(
                (
                    shown
                    for own in (out.with_suffix(".json"), from_json)
                    if own is not None
                    for shown, where in located.items()
                    if _same_file(where, own)
                ),
                None,
            )
        page = to_markdown(
            rep,
            title=title,
            acceptance=acc,
            eval_kernel=eval_kernel,
            eval_version=eval_version,
            evidence_files=files,
            page_file=page_file,
            private=private,
        )
    for target in written:
        read = next((r for r in reads if _same_file(target, r)), None)
        if read is not None:
            typer.echo(f"report: {target} is {read}, a file it reads; write elsewhere; nothing written", err=True)
            raise typer.Exit(2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    save_json_strict(out.with_suffix(".json"), rep)
    typer.echo(f"{len(rep['stages'])} stages → {out}")


@app.command("docs-sync")
def docs_sync(
    check: Annotated[bool, typer.Option("--check", help="write nothing; print a diff per stale block, exit 1")] = False,
    root: Annotated[Path | None, typer.Option("--repo-root", hidden=True)] = None,
) -> None:
    """Rewrite the generated blocks: each results page's acceptance gates and the README scoreboard (S1 §5.4)."""
    from world2.common.paths import repo_root
    from world2.eval.docs_sync import sync_docs

    raise typer.Exit(sync_docs(root or repo_root(), check=check, echo=typer.echo))


@app.command()
def ingest(
    source: Path,
    out: Annotated[Path, typer.Option("--out")] = Path("out/frames"),
    max_side: int = 1024,
    target_frames: int = 120,
) -> None:
    """Photos folder or video → frames/images (+meta.json)."""
    from world2.capture.ingest import ingest as _ingest
    from world2.capture.settings import CaptureRejected

    try:
        meta = _ingest(source, out, max_side, target_frames)
    except CaptureRejected as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"{meta['n_frames']} frames → {out}")


@app.command()
def colmap(
    images: Path, out: Annotated[Path, typer.Option("--out")] = Path("out/colmap"), matcher: str = "exhaustive"
) -> None:
    """Run pycolmap on a frames folder → sparse/0 + cameras.json + points.npz."""
    from world2.capture.colmap import run_colmap

    sm = run_colmap(images, out, matcher=matcher)  # type: ignore[arg-type]
    typer.echo(f"registered {sm.n_registered}/{sm.n_images} images, {sm.points_xyz.shape[0]} points → {out}")


@app.command("cut-views")
def cut_views(
    scene: Annotated[str, typer.Option("--scene", help="scene with one documented, stitched equirectangular MP4")],
    out: Annotated[Path, typer.Option("--out", help="private export directory for frames and views.json")],
    configs: Annotated[Path | None, typer.Option("--configs", help="configs root (default: repo configs/)")] = None,
    verify: Annotated[
        bool, typer.Option("--verify", help="verify existing crops, masks and source without writing")
    ] = False,
) -> None:
    """Cut calibrated views from a panorama or verify a previous export. Does not estimate poses."""
    import cv2

    from world2.capture.views import export_views, verify_views
    from world2.stages import load_stage_config

    try:
        cfg = load_stage_config("capture", scene, configs_root=configs)
        index = verify_views(cfg, out) if verify else export_views(cfg, out)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
        typer.echo(f"cut-views {scene}: {exc}", err=True)
        raise typer.Exit(2) from None
    action = "verified" if verify else "wrote"
    views = "view" if len(index.frames) == 1 else "views"
    parents = "panorama" if len(index.panoramas) == 1 else "panoramas"
    typer.echo(
        f"{action} {len(index.frames)} {views} from {len(index.panoramas)} {parents}, {len(index.skipped)} skipped"
    )
    if not index.frames:
        typer.echo("No usable views. Inspect the sharpness and masking settings.", err=True)
        raise typer.Exit(1)


@app.command("rehearse-export-only")
def rehearse_export_only(
    mp4: Annotated[Path, typer.Option("--mp4", help="one locally approved, tagged equirectangular MP4")],
    export_sha256: Annotated[str, typer.Option("--export-sha256", help="previously verified MP4 SHA-256")],
    out: Annotated[Path, typer.Option("--out", help="new private workspace for this experiment")],
    panoramas: Annotated[int, typer.Option("--panoramas", min=2, help="source panoramas to sample")] = 30,
) -> None:
    """Test capture and CPU registration locally without a camera original. Ineligible for field acceptance."""
    from world2 import stages
    from world2.capture.settings import CaptureRejected

    try:
        result = stages.rehearse_export_only(mp4, export_sha256, Workspace(out), target_frames=panoramas)
    except CaptureRejected as exc:
        typer.echo(f"Export-only rehearsal rejected. {exc}", err=True)
        raise typer.Exit(1) from None
    except Exception as exc:
        # Any other failure may quote private paths or values. Name its type alone, as the failed manifest does.
        typer.echo(f"Export-only rehearsal failed ({type(exc).__name__}). Check the private workspace.", err=True)
        raise typer.Exit(2) from None
    typer.echo(
        f"Experimental export-only rehearsal registered {result['registered_panoramas']}/"
        f"{result['sampled_panoramas']} panoramas from {result['n_frames']} views. Ineligible for field acceptance."
    )


@app.command("capture-check")
def capture_check(
    scene: Annotated[str, typer.Option("--scene", help="scene whose capture.source is checked")],
    out: Annotated[Path, typer.Option("--out", help="writes <out>/<scene>/preflight.json")] = Path("out/preflight"),
    configs: Annotated[Path | None, typer.Option("--configs", help="configs root (default: repo configs/)")] = None,
) -> None:
    """Pre-flight a video or photo capture (S4 §6.2): exit 0 on pass or warn, 1 on fail, 2 for other kinds
    or for a configuration or source error (several clips of different frame sizes among them)."""
    from world2.capture.ingest import check_clip_sizes
    from world2.capture.preflight import merge_thresholds, run_preflight, write_preflight
    from world2.capture.settings import capture_settings
    from world2.capture.source import resolve_capture_sources
    from world2.common.paths import configs_dir
    from world2.stages import load_stage_config

    try:  # a configuration or source problem is exit 2, not a failed clip (exit 1)
        cfg = load_stage_config("capture", scene, configs_root=configs or configs_dir())
        src = cfg.get("source") or {"kind": "simroom"}
        kind = src.get("kind", "simroom")
        if kind not in ("video", "photos"):
            raise ValueError(f"pre-flight applies to video and photo captures only; scene {scene!r} has kind {kind!r}")
        multi = src.get("paths") is not None  # several clips of one place (S4 §6.1)
        sources, _ = resolve_capture_sources(src)
        missing = [str(p) for p in sources if not p.exists()]
        if missing:  # not there at all; a file that is there and does not open is a format fail (exit 1)
            raise FileNotFoundError(f"capture source not found: {', '.join(missing)}")
        if multi:
            check_clip_sizes(sources)
        settings = capture_settings(cfg)
        merge_thresholds(settings.preflight_thresholds)
    except (KeyError, OSError, ValueError, RuntimeError) as e:
        message = e.args[0] if isinstance(e, KeyError) and e.args else e  # a KeyError's str() is its repr
        typer.echo(f"capture-check {scene}: {message}", err=True)
        raise typer.Exit(2) from None
    report = run_preflight(sources if multi else sources[0], kind, settings)
    path = write_preflight(report, out / scene / "preflight.json")
    typer.echo(f"pre-flight {report['status']} ({report['seconds']:.1f} s) → {path}")
    for clip in report.get("clips", []):
        duration = "?" if clip["duration_s"] is None else f"{clip['duration_s']:.1f}"
        kept = "?" if clip["kept"] is None else clip["kept"]
        typer.echo(f"  clip {clip['name']}: {duration} s, {kept} frames kept")
    for c in report["checks"]:
        typer.echo(f"  {c['name']:<12} {c['status']:<11} {c['sentence']}")
    for run in report["soft_runs"]:
        typer.echo(f"  soft stretch {run['clip']}: {run['start_s']:.1f}–{run['end_s']:.1f} s ({run['seconds']:.1f} s)")
    raise typer.Exit(1 if report["status"] == "fail" else 0)


# ---- kaggle -----------------------------------------------------------------------------------
User = Annotated[
    str | None,
    typer.Option("--user", help="Kaggle username (default: WORLD2_KAGGLE_USER / configs/kaggle/kaggle.yaml)"),
]


Pins = Annotated[
    list[str] | None,
    typer.Option("--pin", help="pin a dataset version in kernel-metadata: slug=N or slug=current (repeatable)"),
]
Datasets = Annotated[
    list[str] | None,
    typer.Option("--dataset", help="extra dataset slug to mount (repeatable), e.g. a promoted latent cache"),
]
Upstream = Annotated[
    str | None,
    typer.Option(
        "--upstream",
        help="comma-separated upstream stages to mount instead of the config's list (an eval without refiner kernels)",
    ),
]


def _upstream_list(upstream: str | None) -> list[str] | None:
    return None if upstream is None else [u.strip() for u in upstream.split(",") if u.strip()]


@kaggle_app.command("render")
def kaggle_render(
    stage: Annotated[str, typer.Option("--stage")],
    scene: Scene = "simroom",
    timeout: Annotated[int | None, typer.Option("--timeout")] = None,
    override: Overrides = None,
    user: User = None,
    source: str = "dataset",
    suffix: str = "",
    upstream_suffix: str = "",
    pin: Pins = None,
    dataset: Datasets = None,
    upstream: Upstream = None,
) -> None:
    """Write kaggle/kernels/<slug>/{kernel-metadata.json,run.py} without pushing."""
    from world2.kaggle.cli import parse_pins, render_kernel

    typer.echo(
        str(
            render_kernel(
                stage,
                scene,
                timeout,
                override,
                user,
                source,
                suffix,
                upstream_suffix,
                pins=parse_pins(pin),
                extra_datasets=dataset,
                upstream=_upstream_list(upstream),
            )
        )
    )


@kaggle_app.command("push")
def kaggle_push(
    stage: Annotated[str, typer.Option("--stage")],
    scene: Scene = "simroom",
    timeout: Annotated[int | None, typer.Option("--timeout")] = None,
    override: Overrides = None,
    user: User = None,
    source: str = "dataset",
    suffix: str = "",
    upstream_suffix: str = "",
    dry_run: bool = False,
    pin: Pins = None,
    dataset: Datasets = None,
    upstream: Upstream = None,
) -> None:
    """Render and push a stage kernel (``--dry-run`` only renders; ``--pin slug=N`` pins dataset versions)."""
    from world2.kaggle.cli import parse_pins, push

    typer.echo(
        push(
            stage,
            scene,
            timeout,
            override,
            user,
            source,
            suffix,
            upstream_suffix,
            dry_run,
            parse_pins(pin),
            dataset,
            upstream=_upstream_list(upstream),
        )
    )


@kaggle_app.command("status")
def kaggle_status(
    stage: Annotated[str, typer.Option("--stage")],
    scene: Scene = "simroom",
    user: User = None,
    suffix: str = "",
    poll: int = 0,
) -> None:
    """Kernel status (``--poll 60`` waits until it finishes)."""
    from world2.kaggle.cli import status

    status(stage, scene, user, suffix, poll)


@kaggle_app.command("output")
def kaggle_output(
    stage: Annotated[str, typer.Option("--stage")],
    scene: Scene = "simroom",
    user: User = None,
    suffix: str = "",
    dest: Path | None = None,
) -> None:
    """Download a kernel's output to out/kaggle/<stage>/<scene>."""
    from world2.kaggle.cli import output

    typer.echo(str(output(stage, scene, user, suffix, dest)))


@kaggle_app.command("promote")
def kaggle_promote(
    stage: Annotated[str, typer.Option("--stage")],
    scene: Scene = "simroom",
    user: User = None,
    suffix: str = "",
    dataset: Annotated[
        str | None, typer.Option("--dataset", help="dataset slug (default world2-artifacts-<stage>)")
    ] = None,
    subdir: Annotated[str | None, typer.Option("--subdir", help="sub-folder of the kernel output to publish")] = None,
    flat: bool = False,
    merge: Annotated[
        bool, typer.Option("--merge", help="keep the dataset's current files (download + overlay)")
    ] = False,
    from_dir: Annotated[
        Path | None,
        typer.Option("--from-dir", help="publish this local stage folder instead of a kernel output (no pull)"),
    ] = None,
) -> None:
    """Copy a kernel output into a versioned private dataset (artifacts layout unless --flat/--subdir).

    With --from-dir a stage folder made on this machine is published instead (its manifest must be done;
    colmap/database.db and frames/distorted/ are left out; text files holding the home path stop the upload).
    """
    from world2.kaggle.cli import promote

    promote(stage, scene, user, suffix, dataset, subdir, flat, merge, from_dir=from_dir)


@kaggle_app.command("src")
def kaggle_src(user: User = None) -> None:
    """Upload the repository snapshot (git archive HEAD) as the private world2-src dataset."""
    from world2.kaggle.cli import src_dataset

    typer.echo(str(src_dataset(user)))


@kaggle_app.command("render-all")
def kaggle_render_all(user: User = None, source: str = "dataset") -> None:
    """Render every stage kernel for the configured scenes (committed for reference)."""
    from world2.kaggle.cli import render_all

    scenes = ["simroom", "mipnerf360_room", "mipnerf360_garden", "playroom"]
    stages_ = [
        "smoke",
        "fetch_data",
        "capture",
        "recon",
        "proxy",
        "rollouts",
        "jepa_features",
        "jepa_train",
        "jepa_plan_eval",
        "refiner_probe",
        "refiner_train",
        "refiner_eval",
        "name_objects",
        "eval",
        "edit",
    ]
    for p in render_all(scenes, stages_, user, source):
        typer.echo(str(p))


# ---- S5 browser viewer: the bundle exporter (ADR-032) --------------------------------------------
viewer_app = typer.Typer(help="Browser viewer: export a world as a viewer bundle", no_args_is_help=True)
app.add_typer(viewer_app, name="viewer")


@viewer_app.command("export")
def viewer_export(
    scene: Scene,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="bundle folder (default: out/viewer/<scene>, or out/viewer/<scene>-edit-<NAME>, under the repo root)",
        ),
    ] = None,
    workspace: Workspace_ = None,
    rollouts: Annotated[
        int,
        typer.Option("--rollouts", help="export the first N rollouts (with --edit, only --with-before uses it)"),
    ] = 3,
    max_gaussians: Annotated[
        int | None, typer.Option("--max-gaussians", help="keep the N highest-opacity Gaussians")
    ] = None,
    sh_degree: Annotated[int, typer.Option("--sh-degree", help="SH bands to keep (<= the source degree)")] = 0,
    data_only: Annotated[bool, typer.Option("--data-only", help="write the data without the built viewer")] = False,
    no_media: Annotated[
        bool, typer.Option("--no-media", help="do not copy rgb.mp4 files (rollouts and edit drive clips)")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="replace an existing bundle folder")] = False,
    edit: Annotated[
        str | None,
        typer.Option(
            "--edit",
            help="export the after world of this `world2 edit` output; its only track is the edit's own drive "
            "clip, and proxy rollouts are never attached to it",
        ),
    ] = None,
    with_before: Annotated[
        bool,
        typer.Option(
            "--with-before",
            help="with --edit: also put the before world (proxy program and splat, drive/before, the first "
            "--rollouts proxy rollouts) in the bundle, so the viewer can switch between the two",
        ),
    ] = False,
) -> None:
    """Export proxy + rollouts (+ name_objects labels) as a world2.viewer-bundle/1 folder; with --edit NAME, the
    after world of that edit instead, and with --with-before both worlds of it."""
    from world2.common.io import load_json, sha256_file
    from world2.common.paths import repo_root
    from world2.viewer.bundle import BundleError, export_bundle

    ws = Workspace(workspace) if workspace else Workspace.default()
    default_out = repo_root() / "out" / "viewer" / (scene if edit is None else f"{scene}-edit-{edit}")
    try:
        path = export_bundle(
            scene,
            ws,
            out if out is not None else default_out,
            rollouts=rollouts,
            max_gaussians=max_gaussians,
            sh_degree=sh_degree,
            data_only=data_only,
            media=not no_media,
            force=force,
            edit=edit,
            with_before=with_before,
        )
    except BundleError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from e
    status = load_json(path / "bundle.json")["labels_status"]
    if status.startswith("refused:"):
        typer.echo(f"label overlay {status}", err=True)
    typer.echo(f"{path}  bundle sha256 {sha256_file(path / 'bundle.json')}")


@viewer_app.command("synth-workspace", hidden=True)
def viewer_synth_workspace(
    out: Annotated[Path, typer.Option("--out", help="workspace root to create")],
    image_w: Annotated[int, typer.Option("--image-w")] = 32,
    image_h: Annotated[int, typer.Option("--image-h")] = 24,
) -> None:
    """Write a small SimRoom workspace (proxy + 2 rollouts) for viewer tests and demos."""
    from world2.viewer.workspace import make_simroom_workspace

    ws = make_simroom_workspace(out, image_w=image_w, image_h=image_h)
    typer.echo(str(ws.root))


@viewer_app.command("conventions")
def viewer_conventions(
    out: Annotated[Path, typer.Option("--out", help="fixture file to write")],
) -> None:
    """Write the golden conventions fixture (asymmetric SimRoom; read by the viewer's tests, S5-A4)."""
    from world2.common.io import save_json
    from world2.viewer.conventions import make_conventions_fixture

    save_json(out, make_conventions_fixture())
    typer.echo(str(out))


# ---- S5 browser viewer: loopback serve (ruling 18, S5-R8) ----------------------------------------
@viewer_app.command("serve")
def viewer_serve(
    scene: Annotated[str | None, typer.Option("--scene", help="serve out/viewer/<scene> under the repo root")] = None,
    directory: Annotated[Path | None, typer.Option("--dir", help="bundle folder to serve")] = None,
    port: Annotated[int, typer.Option("--port", help="port on 127.0.0.1")] = 8080,
) -> None:
    """Serve a viewer bundle on 127.0.0.1 only (no host option); Ctrl-C stops."""
    from world2.common.paths import repo_root
    from world2.viewer.serve import ServeError, serve_dir

    if (scene is None) == (directory is None):
        typer.echo("refused: give exactly one of --scene or --dir", err=True)
        raise typer.Exit(2)
    target = directory if directory is not None else repo_root() / "out" / "viewer" / str(scene)
    try:
        serve_dir(target, port)
    except ServeError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from e


# ---- S5 browser viewer: expected box-corner pixels for the geometry check (ruling 20, S5-A9) ------
@viewer_app.command("corners")
def viewer_corners(
    bundle: Annotated[Path, typer.Option("--bundle", help="viewer bundle folder")],
    rollout: Annotated[str, typer.Option("--rollout", help="rollout name in bundle.json")],
    out: Annotated[Path, typer.Option("--out", help="report file to write")],
    frames: Annotated[int, typer.Option("--frames", min=1, help="distinct frames to check")] = 5,
) -> None:
    """Project each program box at the recorded pose through the recorded camera; exit 1 if too few frames."""
    from world2.common.io import save_json
    from world2.viewer.corners import CornersError, UnknownRolloutError, corners_report

    try:
        report = corners_report(bundle, rollout, frames)
    except UnknownRolloutError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from e
    except CornersError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(1) from e
    save_json(out, report)
    n = sum(len(f["corners"]) for f in report["frames"])
    picked = [f["frame"] for f in report["frames"]]
    typer.echo(f"{out}  frames {picked}  corners {n}  excluded {len(report['excluded'])}")


# ---- S5 browser viewer: bench record and the generated results page (S5-A10, ruling 27) --------------
@viewer_app.command("bench-record")
def viewer_bench_record(
    bench: Annotated[Path, typer.Option("--bench", help="bench-<hash>.json downloaded from ?bench=1")],
    bundle: Annotated[Path, typer.Option("--bundle", help="the bundle folder that was benched")],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out", help="results JSON to create or update (default: docs/results/viewer.json at the repo root)"
        ),
    ] = None,
) -> None:
    """Merge a bench record with this machine and the bundle's sizes into the results JSON (run it on the device)."""
    from world2.common.paths import repo_root
    from world2.viewer.results import BenchError, bench_record

    out = out if out is not None else repo_root() / "docs" / "results" / "viewer.json"
    try:
        doc = bench_record(bench, bundle, out)
    except BenchError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(f"{out}  entries {len(doc['entries'])}")


@viewer_app.command("results")
def viewer_results(
    json_path: Annotated[
        Path | None, typer.Option("--json", help="results JSON (default: docs/results/viewer.json at the repo root)")
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="results page to write (default: docs/results/viewer.md at the repo root)"),
    ] = None,
) -> None:
    """Render the results JSON as the results page (never edited by hand). Exit 2 on a file it cannot read."""
    from world2.common.paths import repo_root
    from world2.viewer.results import BenchError, read_results, render_results, write_text

    json_path = json_path if json_path is not None else repo_root() / "docs" / "results" / "viewer.json"
    out = out if out is not None else repo_root() / "docs" / "results" / "viewer.md"

    try:
        page = render_results(read_results(json_path), name=json_path.name)
    except BenchError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from e
    write_text(out, page)
    typer.echo(str(out))


# ---- S5 browser viewer: the edit-file schema the viewer validates its export against (S5-R6) ------------
@viewer_app.command("schema")
def viewer_schema(
    out: Annotated[
        Path | None,
        typer.Option("--out", help="schema file to write (default: viewer/src/generated/ at the repo root)"),
    ] = None,
) -> None:
    """Write the JSON schema of world2.edits/1, generated from the EditFile model (committed in viewer/)."""
    from world2.common.paths import repo_root
    from world2.viewer.schema import write_schema

    target = out if out is not None else repo_root() / "viewer" / "src" / "generated" / "edits.schema.json"
    typer.echo(str(write_schema(target)))


@app.command("edit")
def edit(
    scene: Annotated[str, typer.Option("--scene", "-s", help="scene name")],
    edits: Annotated[Path | None, typer.Option("--edits", help="edit file (configs/edits/<scene>/<name>.json)")] = None,
    scan: Annotated[bool, typer.Option("--scan", help="scan mode: a trial remove per object -> scan.json")] = False,
    workspace: Workspace_ = None,
    override: Overrides = None,
    timeout: Timeout = None,
) -> None:
    """Object edits on the proxy world: one edit file (--edits) or the scan of every object (--scan).

    Exit 0 when the run is complete, 1 when the stage failed or is incomplete, 2 on bad input.
    """
    from world2 import stages
    from world2.common.io import load_json
    from world2.kaggle.artifacts import find_input
    from world2.proxy.edit import EditFile, apply_edits
    from world2.proxy.program import SceneProgram

    if (edits is None) == (not scan):
        typer.echo("world2 edit: give exactly one of --edits and --scan")
        raise typer.Exit(2)
    ws = Workspace(workspace) if workspace else Workspace.default()
    # validation before anything is written (F6): no artifacts/edit/ on bad input
    prox = find_input("proxy", scene, ws)
    if prox is None:
        typer.echo(f"world2 edit: no proxy artifact for scene {scene!r} under {ws.artifacts}")
        raise typer.Exit(2)
    try:
        program = SceneProgram.load(prox / "scene_program.json")
        name = None
        if edits is not None:
            edits = edits.resolve()
            f = EditFile.load(edits)
            apply_edits(program, f)
            name = f.name
    except (OSError, ValueError) as e:
        typer.echo(f"world2 edit: {e}")
        raise typer.Exit(2) from None
    extra = [f"edits={edits}", "scan=false"] if edits is not None else ["scan=true"]  # last: wins
    try:
        cfg = stages.load_stage_config("edit", scene, [*(override or []), *extra])
        index = stages.run("edit", scene, cfg, ws, TimeBudget.from_timeout(timeout))
    except Exception as e:  # the stage raised: the runner wrote a failed manifest
        typer.echo(f"world2 edit: the edit stage failed: {e!r}")
        raise typer.Exit(1) from None
    out = ws.stage_dir("edit", scene, create=False)
    if name is not None:
        m = load_json(out / name / "metrics.json")
        typer.echo(f"edit dir: {out / name}")
        typer.echo(f"renderer {m['renderer']}")
        typer.echo(f"device {m['device']}")
        for key in ("source_unchanged", "locality_psnr_min_db", "settle_penetration_m", "determinism"):
            typer.echo(f"{key} {m['gates'][key]}")
        typer.echo(f"not_measured {m['gates']['not_measured']}")
        complete, reasons = m["complete"], m["incomplete_reason"]
    else:
        s = load_json(out / "scan.json")
        typer.echo(f"scan: {out / 'scan.json'}")
        typer.echo(f"renderer {s['renderer']}")
        typer.echo(f"device {s['device']}")
        for key in ("n_evaluable", "n_pass", "pass_rate", "demo_ready", "ranked"):
            typer.echo(f"{key} {s[key]}")
        complete, reasons = s["complete"], s["incomplete_reason"]
    typer.echo(f"complete {complete}" + ("" if complete else f" ({', '.join(reasons)})"))
    if complete is not True or index.get("complete") is not True:
        raise typer.Exit(1)


@app.command("edit-pick")
def edit_pick(
    scan: Annotated[Path, typer.Option("--scan", help="scan.json of a scan run")],
    program: Annotated[Path, typer.Option("--program", help="scene_program.json the scan was run on")],
    scene: Annotated[str, typer.Option("--scene", "-s", help="scene name")],
    out: Annotated[Path, typer.Option("--out", help="edit file to write (configs/edits/<scene>/demo.json)")],
    overrides: Overrides = None,
) -> None:
    """Write the demo edit file from a scan: the first ranked pair (move one, remove another) whose file passes
    the dry plan (``world2 edit-plan``); pairs rejected before it are printed with the reason.

    Beside it goes ``<out stem>.ranked.json``: the scan's ranked list for the critic (``-o critic_ranked=…``)."""
    from world2 import stages
    from world2.common.io import load_json, save_json, sha256_file
    from world2.eval.edit_pick import NotDemoReadyError, pick_demo, ranked_path, ranked_record
    from world2.proxy.program import SceneProgram

    try:
        s = load_json(scan)
        prog = SceneProgram.load(program)
        cfg = stages.load_stage_config("edit", scene, overrides)
    except (OSError, ValueError) as e:
        typer.echo(f"world2 edit-pick: {e}")
        raise typer.Exit(2) from None
    if prog.name != scene:
        typer.echo(f"world2 edit-pick: the program is scene {prog.name!r}, not {scene!r}")
        raise typer.Exit(2)
    try:
        pick = pick_demo(s, prog, out.stem, cfg, log=typer.echo)
    except NotDemoReadyError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from None
    pick.edits.save(out)
    side = ranked_path(out)
    save_json(side, ranked_record(s, sha256_file(scan), prog, scene))
    plan = pick.plan
    typer.echo(f"wrote {out}: move {pick.move} to {pick.target}, remove {pick.remove}; ranked list in {side.name}")
    typer.echo(f"placement of {pick.move}: possible {pick.placement['possible']} {pick.placement['objects']}")
    if plan["orbit"] is not None:
        o, d = plan["orbit"], plan["drive"]
        typer.echo(f"dry plan: orbit {o['kept']} kept, {o['dropped']} dropped (minimum {o['minimum']}); "
                   f"drive {d['reason']} at site {d['site']}; {pick.dry_plans} dry plan(s), "
                   f"{len(pick.rejected)} pair(s) rejected")  # fmt: skip
    n_pass = int(s.get("n_pass", 0))
    if n_pass < 2:
        typer.echo(f"only {n_pass} object(s) pass the locality threshold: the owner may veto before R2")


@app.command("edit-compare")
def edit_compare(
    program: Annotated[Path, typer.Option("--program", help="original scene_program.json")],
    edits: Annotated[Path, typer.Option("--edits", help="world2.edits/1 file")],
    requests: Annotated[Path, typer.Option("--requests", help="frozen world2.edit-requests/1 file")],
    out: Annotated[Path, typer.Option("--out", help="world2.edit-comparison/1 report")],
) -> None:
    """Run the same A* requests before and after a scene edit on CPU. Refusals stay in the report."""
    from world2.common.io import save_json_strict, sha256_bytes
    from world2.eval.edit_comparison import EditRequests, compare_edits
    from world2.proxy.edit import EditFile
    from world2.proxy.program import SceneProgram

    try:
        if out.resolve() in {p.resolve() for p in (program, edits, requests)}:
            raise ValueError("the report must be separate from all three inputs")
        raw = requests.read_bytes()
        frozen = EditRequests.model_validate_json(raw)
        result = compare_edits(SceneProgram.load(program), EditFile.load(edits), frozen)
        result["requests_file_sha256"] = sha256_bytes(raw)
        save_json_strict(out, result)
    except (OSError, ValueError) as exc:
        typer.echo(f"world2 edit-compare: {exc}", err=True)
        raise typer.Exit(2) from None
    for side, counts in result["counts"].items():
        typer.echo(f"{side} reached {counts['reached']}/{counts['requested']}, refused {counts['refused']}")
    typer.echo(f"wrote {out}")


@app.command("edit-plan")
def edit_plan(
    program: Annotated[Path, typer.Option("--program", help="scene_program.json the edit applies to")],
    edits: Annotated[Path, typer.Option("--edits", help="world2.edits/1 file")],
    scene: Annotated[str, typer.Option("--scene", "-s", help="scene name")],
    out: Annotated[Path, typer.Option("--out", help="world2.edit-plan/1 record to write")],
    critic: Annotated[bool, typer.Option("--critic", help="also plan the critic pairs (S3 §5.6)")] = False,
    ranked: Annotated[
        Path | None, typer.Option("--ranked", help="ranked sidecar (<edit stem>.ranked.json) for the critic objects")
    ] = None,
    rollouts_manifest: Annotated[
        Path | None,
        typer.Option(
            "--rollouts-manifest", help="manifest.json of the rollouts run the edit will mount (critic config)"
        ),
    ] = None,
    overrides: Overrides = None,
) -> None:
    """The CPU dry plan of an edit (no render, no splat): orbit, drive and with --critic the pair plans.

    With --critic the rollouts config comes from --rollouts-manifest as the stage reads it, else from the local
    config (a warning is printed). Exit 0 when every part passes, 1 when one fails (the record is still written),
    2 on bad input."""
    from world2 import stages
    from world2.common.io import save_json
    from world2.eval import edit_plan as eplan
    from world2.proxy.edit import EditError, EditFile
    from world2.proxy.program import SceneProgram

    try:
        prog = SceneProgram.load(program)
        f = EditFile.load(edits)
        cfg = stages.load_stage_config("edit", scene, overrides)
        if prog.name != scene:
            raise ValueError(f"the program is scene {prog.name!r}, not {scene!r}")
        rec: dict[str, Any] = {"schema": eplan.EDIT_PLAN_SCHEMA, "scene": scene, "program_sha": prog.sha()}
        rec.update(eplan.plan_edit(prog, f, cfg))
        if critic:
            if rollouts_manifest is not None:
                ro_src, ro_cfg = "manifest", eplan.rollouts_config_from_manifest(rollouts_manifest)
            else:
                ro_src, ro_cfg = "local", stages.load_stage_config("rollouts", scene)
                typer.echo("warning: --critic used the local rollouts config (no --rollouts-manifest); the count "
                           "may not predict a run made from different rollouts")  # fmt: skip
            pcfg, rcfg = eplan.critic_plan_config(prog, cfg, ro_cfg, ranked)
            rec["critic"] = {
                **eplan.plan_critic(prog, pcfg, rcfg),
                "rollouts_config_source": ro_src,
                "rollouts_config_sha256": eplan.rollouts_config_sha256(ro_cfg),
            }
    except (OSError, ValueError, EditError) as e:
        typer.echo(f"world2 edit-plan: {e}")
        raise typer.Exit(2) from None
    parts = [rec["pass"], *([rec["critic"]["pass"]] if critic else [])]
    rec["pass"] = all(parts)
    save_json(out, rec)
    o, d = rec["orbit"], rec["drive"]
    typer.echo(f"wrote {out}: pass {rec['pass']}")
    if o is not None:
        typer.echo(f"orbit: {o['kept']} kept, {o['dropped']} dropped, minimum {o['minimum']}, pass {o['pass']}")
        typer.echo(f"drive: {d['reason']} site {d['site']} skipped {len(d['sites_skipped'])}")
    if critic:
        c = rec["critic"]
        typer.echo(f"critic: {c['n_valid']} valid of {len(c['tries'])} tries (minimum {c['min_valid']}), "
                   f"objects {c['objects']} ({c['objects_source']})")  # fmt: skip
        for cls, row in c["per_class"].items():
            typer.echo(f"  {cls}: {row['valid']} valid of {row['tries']}; {row['reasons']}")
    if not rec["pass"]:
        raise typer.Exit(1)


def _made_inside(out: Path, folder: Path) -> bool:
    """Whether ``out`` (resolved, not there yet) would be made in ``folder``, asked of the filesystem. The nearest
    folder of ``out`` that is there, and each folder above it, is compared with ``folder`` as the reader opens it
    (``samefile``): a name compared as written misses another spelling of the folder, and a path resolved without
    checks can name another folder than the one that is read. Any error but "not there" is raised."""
    for p in (out, *out.parents):
        try:
            near = p.resolve(strict=True)
        except (FileNotFoundError, NotADirectoryError):
            continue
        return any(q.samefile(folder) for q in (near, *near.parents))
    return False


@app.command("edit-critic-recompute")
def edit_critic_recompute(
    critic_dir: Annotated[Path, typer.Option("--dir", help="critic/ folder of a pulled edit run")],
    predictor: Annotated[Path, typer.Option("--predictor", help="predictor.pt the pairs were scored with")],
    out: Annotated[Path, typer.Option("--out", help="new folder for recomputed.json (not inside --dir)")],
) -> None:
    """Re-score the run's listed pairs on CPU and compare with the remote energies and records (S3-A11)."""
    from world2.common.io import save_json
    from world2.eval.edit_critic import recompute

    try:
        o = out.resolve()
        inside = o.exists() or _made_inside(o, critic_dir)
    except (OSError, RuntimeError) as e:  # RuntimeError: a link that leads to itself, on Python 3.11
        typer.echo(f"world2 edit-critic-recompute: {e}")
        raise typer.Exit(2) from None
    if inside:
        typer.echo(f"world2 edit-critic-recompute: --out {out} exists or is inside --dir")
        raise typer.Exit(2)
    try:  # the path as given: resolved, a missing name is dropped with the ``..`` after it and names another folder
        summary, bad = recompute(critic_dir, predictor)
    except (OSError, KeyError, ValueError) as e:
        typer.echo(f"world2 edit-critic-recompute: {e}")
        raise typer.Exit(2) from None
    if bad:
        typer.echo(f"{len(bad)} mismatch(es) with the run's records:")
        for line in bad:
            typer.echo(f"  {line}")
        raise typer.Exit(1)
    try:
        o.mkdir(parents=True)
        save_json(o / "recomputed.json", summary)
    except OSError as e:
        typer.echo(f"world2 edit-critic-recompute: --out {out} cannot be written ({e})")
        raise typer.Exit(2) from None
    typer.echo(f"wrote {o / 'recomputed.json'}: auroc {summary['auroc']['overall']}")


if __name__ == "__main__":
    app()
