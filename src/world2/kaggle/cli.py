"""Drive Kaggle from the dev machine: render kernels, push, poll, pull outputs, promote datasets."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from world2.common.config import load_yaml
from world2.common.io import save_json
from world2.common.paths import repo_root
from world2.kaggle.artifacts import HISTORY, git_commit, is_export_only

GPU_STAGES = {
    "smoke",
    "recon",
    "proxy",
    "rollouts",
    "jepa_features",
    "jepa_train",
    "jepa_plan_eval",
    "blocked_motion",
    "refiner_probe",
    "refiner_train",
    "refiner_eval",
    "synthetic_dense_alignment",
    "edit",
}


def kaggle_user(explicit: str | None = None) -> str:
    user = explicit or os.environ.get("WORLD2_KAGGLE_USER") or os.environ.get("KAGGLE_USERNAME")
    if not user:
        cfg = repo_root() / "configs" / "kaggle" / "kaggle.yaml"
        if cfg.exists():
            user = load_yaml(cfg).get("user")
    if not user:
        raise SystemExit("set WORLD2_KAGGLE_USER (or KAGGLE_USERNAME), or `user:` in configs/kaggle/kaggle.yaml")
    return str(user)


def stage_kaggle_config(stage: str) -> dict[str, Any]:
    """``configs/kaggle/<stage>.yaml`` over the defaults. ``dataset_versions`` (slug → version number,
    or ``current`` to resolve the dataset's current version at render time) comes from
    ``configs/kaggle/kaggle.yaml`` first and the stage file second; ``world2 kaggle push --pin`` overrides both.
    ``git_url`` comes from the account file, and a stage file overrides it."""
    base = repo_root() / "configs" / "kaggle"
    cfg: dict[str, Any] = {
        "accelerator": "NvidiaTeslaT4" if stage in GPU_STAGES else None,
        "timeout_s": 7200,
        "margin_s": 1200,  # TimeBudget margin before the kernel timeout (smoke uses a smaller one)
        "dataset_sources": ["world2-src", "world2-wheels", "world2-models", "world2-data"],
        "upstream": [],
        "dataset_versions": {},
    }
    account = base / "kaggle.yaml"
    if account.exists():
        account_cfg = load_yaml(account)
        cfg["dataset_versions"] = dict(account_cfg.get("dataset_versions", {}) or {})
        if account_cfg.get("git_url"):
            cfg["git_url"] = account_cfg["git_url"]
    p = base / f"{stage}.yaml"
    if p.exists():
        stage_cfg = load_yaml(p)
        pins = dict(cfg["dataset_versions"])
        pins.update(stage_cfg.pop("dataset_versions", {}) or {})
        cfg.update(stage_cfg)
        cfg["dataset_versions"] = pins
    return cfg


def parse_pins(pins: list[str] | None) -> dict[str, Any]:
    """``["world2-wheels=8", "world2-models=current"]`` → ``{"world2-wheels": 8, "world2-models": "current"}``."""
    out: dict[str, Any] = {}
    for item in pins or []:
        if "=" not in item:
            raise SystemExit(f"--pin expects slug=version (a number or 'current'), got {item!r}")
        slug, ver = item.split("=", 1)
        out[slug.strip()] = ver.strip() if ver.strip() == "current" else int(ver)
    return out


def dataset_current_version(ref: str) -> int | None:
    """The dataset's current version number from the Kaggle API (``None`` when it cannot be read)."""
    try:
        out = _kaggle(
            "datasets", "status", ref, "--format", "json(status,current_version_number)", check=False, capture=True
        ).stdout
        return int(json.loads(out.strip().splitlines()[-1])["current_version_number"])
    except Exception:
        return None


def dataset_source_refs(user: str, slugs: list[str], pins: dict[str, Any] | None) -> list[str]:
    """``dataset_sources`` entries for kernel-metadata: ``<user>/<slug>`` (the latest version at kernel
    start) or, when ``pins`` names the slug, ``<user>/<slug>/<version>`` (the Kaggle CLI's
    ``{owner}/{dataset}/{version-number}`` form, validated by ``kernels push``), so a kernel pushed
    right after a `promote` never attaches a stale version. ``current`` resolves to the version the API
    reports now; a dataset whose version cannot be read stays unpinned."""
    out = []
    for slug in slugs:
        ver = (pins or {}).get(slug)
        if ver == "current":
            ver = dataset_current_version(f"{user}/{slug}")
        out.append(f"{user}/{slug}/{int(ver)}" if ver not in (None, "", 0) else f"{user}/{slug}")
    return out


def kernel_slug(stage: str, scene: str, suffix: str = "") -> str:
    return f"world2-{stage.replace('_', '-')}-{scene.replace('_', '-')}{suffix}"


def upstream_slug(stage: str, scene: str, upstream_suffix: str = "") -> str:
    """Kernel id of an upstream stage. ``upstream_suffix`` is one suffix for every upstream
    (``-v5``) or per-stage pairs ``rollouts=-v5,jepa_train=-v5`` (stages not named keep the plain
    id, e.g. ``proxy`` when only the JEPA chain was re-run under a new id)."""
    if "=" in upstream_suffix:
        pairs = dict(p.split("=", 1) for p in upstream_suffix.split(",") if p)
        return kernel_slug(stage, scene, pairs.get(stage, ""))
    return kernel_slug(stage, scene, upstream_suffix)


def render_kernel(
    stage: str,
    scene: str,
    timeout_s: int | None = None,
    overrides: list[str] | None = None,
    user: str | None = None,
    source: str = "dataset",
    suffix: str = "",
    upstream_suffix: str = "",
    out_root: Path | None = None,
    pins: dict[str, Any] | None = None,
    extra_datasets: list[str] | None = None,
    upstream: list[str] | None = None,
) -> Path:
    """Write kaggle/kernels/<slug>/{kernel-metadata.json, run.py} and return the folder. ``pins``
    (slug → version or ``current``) override the config's ``dataset_versions``; ``extra_datasets``
    are mounted next to the config's (a promoted latent cache, a per-scene artifact); ``upstream``
    replaces the config's upstream stage list (a scene whose chain lacks a stage — garden has no
    refiner kernels — must not list a kernel source that does not exist)."""
    root = repo_root()
    user = kaggle_user(user)
    kcfg = stage_kaggle_config(stage)
    if upstream is not None:
        kcfg["upstream"] = [u for u in upstream if u]
    versions = {**kcfg.get("dataset_versions", {}), **(pins or {})}
    timeout = int(timeout_s or kcfg["timeout_s"])
    slug = kernel_slug(stage, scene, suffix)
    if len(slug) > 50:
        raise ValueError(
            f"Kaggle kernel title cannot exceed 50 characters (got {len(slug)}: {slug!r}); "
            "shorten the scene name or suffix."
        )
    folder = (out_root or (root / "kaggle" / "kernels")) / slug
    folder.mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(str(root / "kaggle" / "templates")), autoescape=False)
    tpl = env.get_template("run.py.j2")
    script = tpl.render(
        stage=stage,
        scene=scene,
        timeout_s=timeout,
        margin_s=int(kcfg.get("margin_s", 1200)),
        overrides=overrides or [],
        commit=git_commit(),
        source=source,
        git_url=kcfg.get("git_url", "https://github.com/shengvic/world2"),
        needs_gpu_stack=bool(kcfg.get("gpu_stack", stage in GPU_STAGES)),
        extra_pip_json=json.dumps([str(p) for p in kcfg.get("extra_pip", [])]),
        upstream=[upstream_slug(u, scene, upstream_suffix) for u in kcfg.get("upstream", [])],
        configs_subdir="configs",
    )
    (folder / "run.py").write_text(script, encoding="utf-8")
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true" if kcfg.get("accelerator") else "false",
        "enable_internet": "true",
        "machine_shape": kcfg.get("accelerator") or "",
        "dataset_sources": dataset_source_refs(
            user, [*kcfg.get("dataset_sources", []), *(extra_datasets or [])], versions
        ),
        "competition_sources": [],
        "kernel_sources": [f"{user}/{upstream_slug(u, scene, upstream_suffix)}" for u in kcfg.get("upstream", [])],
        "model_sources": [],
    }
    save_json(folder / "kernel-metadata.json", meta)
    return folder


def _kaggle(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = ["kaggle", *args]
    print("[kaggle]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def push(
    stage: str,
    scene: str,
    timeout_s: int | None = None,
    overrides: list[str] | None = None,
    user: str | None = None,
    source: str = "dataset",
    suffix: str = "",
    upstream_suffix: str = "",
    dry_run: bool = False,
    pins: dict[str, Any] | None = None,
    extra_datasets: list[str] | None = None,
    upstream: list[str] | None = None,
) -> str:
    folder = render_kernel(
        stage,
        scene,
        timeout_s,
        overrides,
        user,
        source,
        suffix,
        upstream_suffix,
        pins=pins,
        extra_datasets=extra_datasets,
        upstream=upstream,
    )
    kcfg = stage_kaggle_config(stage)
    timeout = int(timeout_s or kcfg["timeout_s"])
    slug = f"{kaggle_user(user)}/{kernel_slug(stage, scene, suffix)}"
    if dry_run:
        print(f"[kaggle] rendered {folder} (dry run; would push {slug})")
        return slug
    args = ["kernels", "push", "-p", str(folder), "-t", str(timeout)]
    if kcfg.get("accelerator"):
        args += ["--accelerator", str(kcfg["accelerator"])]
    _kaggle(*args)
    return slug


def status(stage: str, scene: str, user: str | None = None, suffix: str = "", poll_s: int = 0) -> str:
    slug = f"{kaggle_user(user)}/{kernel_slug(stage, scene, suffix)}"
    while True:
        out = _kaggle("kernels", "status", slug, capture=True).stdout.strip()
        print(out, flush=True)
        if poll_s <= 0 or any(k in out.lower() for k in ("complete", "error", "cancel")):
            return out
        time.sleep(poll_s)


def output(stage: str, scene: str, user: str | None = None, suffix: str = "", dest: Path | None = None) -> Path:
    slug = f"{kaggle_user(user)}/{kernel_slug(stage, scene, suffix)}"
    dest = dest or (Path("out") / "kaggle" / stage / scene)
    dest.mkdir(parents=True, exist_ok=True)
    _kaggle("kernels", "output", slug, "-p", str(dest), "-o")
    return dest


def dataset_version(folder: Path, slug: str, title: str, message: str, user: str | None = None) -> None:
    """Create or version a private dataset from ``folder``."""
    u = kaggle_user(user)
    meta = {"title": title, "id": f"{u}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    save_json(folder / "dataset-metadata.json", meta)
    exists = _kaggle("datasets", "status", f"{u}/{slug}", check=False, capture=True).returncode == 0
    before = dataset_current_version(f"{u}/{slug}") if exists else None
    if exists:
        _kaggle("datasets", "version", "-p", str(folder), "-m", message, "--dir-mode", "zip")
    else:
        _kaggle("datasets", "create", "-p", str(folder), "--dir-mode", "zip")
    wait_dataset_ready(f"{u}/{slug}", min_version=(before + 1) if before else None)


def wait_dataset_ready(
    ref: str, timeout_s: float = 600, poll_s: float = 15, settle_s: float = 30, min_version: int | None = None
) -> str:
    """Block until Kaggle reports the dataset ``ready`` (a fresh version is processed asynchronously; a
    kernel pushed before that mounts nothing or the previous version), then give the mount a moment.
    With ``min_version`` also wait until the current version number has reached it: right after a
    `datasets version` the status endpoint still answers for the previous version (seen 2026-11-08,
    world2-wheels: `ready` + version 7 printed, version 8 registered a minute later)."""
    t0 = time.time()
    while True:
        out = _kaggle("datasets", "status", ref, check=False, capture=True).stdout.strip()
        print(f"[kaggle] dataset {ref}: {out or '(no status)'}", flush=True)
        if out.lower().endswith("ready"):
            ver = dataset_current_version(ref)
            if min_version is not None and (ver is None or ver < min_version):
                print(f"[kaggle] dataset {ref}: version {ver} still current, waiting for {min_version}", flush=True)
            else:
                if ver is not None:
                    print(
                        f"[kaggle] dataset {ref}: current version {ver} (pin it with --pin {ref.split('/')[-1]}={ver})"
                    )
                time.sleep(settle_s)
                return out
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"dataset {ref} not ready after {timeout_s:.0f}s (status {out!r})")
        time.sleep(poll_s)


def src_dataset(user: str | None = None, build: Path | None = None) -> Path:
    """git archive HEAD → build/src/world2-src.tgz → dataset <user>/world2-src, with a COMMIT file naming the commit
    archived. A kernel records that commit as the source it ran (`kaggle/templates/run.py.j2`), so it is the SHA
    of HEAD itself, never ``WORLD2_COMMIT``."""
    root = repo_root()
    build = build or (root / "kaggle" / "build" / "src")
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, cwd=root, capture_output=True, text=True
    ).stdout.strip()
    tgz = build / "world2-src.tgz"
    subprocess.run(
        ["git", "archive", "--format=tar", "--prefix=world2/", commit, "-o", str(build / "world2-src.tar")],
        check=True,
        cwd=root,
    )
    with tarfile.open(build / "world2-src.tar") as tin, tarfile.open(tgz, "w:gz") as tout:
        for m in tin.getmembers():
            tout.addfile(m, tin.extractfile(m) if m.isfile() else None)
    (build / "world2-src.tar").unlink()
    (build / "COMMIT").write_text(commit + "\n")
    dataset_version(build, "world2-src", "world2 source snapshot", f"commit {commit[:12]}", user)
    return tgz


#: Left out of a promote from a local stage folder (S4 §9, ruling 31), relative to that folder; an entry
#: ending in ``/`` is a folder, any other entry is a file name pattern (``fnmatch``). No later stage reads
#: them: COLMAP's feature database with its journal, WAL and shared-memory files, and the original frames of
#: an undistorted capture.
PROMOTE_EXCLUDE: tuple[str, ...] = ("colmap/database.db*", "frames/distorted/")
#: Text files searched for an absolute local path before a local promote uploads anything (ruling 31).
PROMOTE_TEXT_SUFFIXES: tuple[str, ...] = (".json", ".txt", ".md", ".log", ".yaml", ".yml")

_PATH_CHAR = r"""[^\s/\\"'`<>|:*?]"""  # a character of a path segment
#: An absolute local path (see ``_local_path_hits``).
_LOCAL_PATH = re.compile(
    # POSIX: "/" at the start of a token, then two segments; the first segment is not "kaggle"
    rf"""(?:(?<![^\s"'`=(\[{{,;:<>|])|(?<=file://))/(?!kaggle/){_PATH_CHAR}+/{_PATH_CHAR}"""
    # Windows: a drive letter at the start of a token, ":", then "\", "\\" (JSON-escaped) or "/"
    rf"""|(?<![A-Za-z0-9_])[A-Za-z]:(?:\\{{1,2}}|/){_PATH_CHAR}"""
)


def _promote_ignore(root: Path, exclude: tuple[str, ...]) -> Callable[[str, list[str]], set[str]]:
    """A ``shutil.copytree`` ignore callable dropping ``exclude`` (paths relative to ``root``)."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        rel = Path(os.path.relpath(directory, root))
        dropped: set[str] = set()
        for n in names:
            path = (rel / n).as_posix()
            is_dir = (Path(directory) / n).is_dir()
            for e in exclude:
                if e.endswith("/"):
                    if is_dir and path == e.rstrip("/"):
                        dropped.add(n)
                elif fnmatch.fnmatchcase(path, e):
                    dropped.add(n)
        return dropped

    return ignore


def _local_path_hits(folder: Path) -> list[Path]:
    """Staged text files (``PROMOTE_TEXT_SUFFIXES``) that hold an absolute local path, which may not be uploaded.

    The rule: a ``/`` that starts a token (at the start of the text, or after white space, a quote, a backtick,
    ``=``, ``:``, ``,``, ``;``, ``|``, ``<``, ``>`` or an opening bracket, or right after ``file://``) followed
    by two path segments, ``/a/b``, unless the first segment is ``kaggle`` (``/kaggle/input/…`` and
    ``/kaggle/working/…`` are paths inside a Kaggle session, not on this machine); or a drive letter that starts
    a token, then ``:`` and ``\\``, a JSON-escaped ``\\\\`` or ``/``. So ``/Users/…``, ``/home/…``,
    ``/Volumes/…``, ``/private/…``, ``/mnt/…``, ``/media/…``, ``/tmp/…``, ``C:\\…`` and ``file:///…`` are found;
    a URL (``https://host/a/b``: its path follows the host name), a relative path (``data/…``, ``./…``), a
    fraction (``565/610``) and a single-segment ``/x`` are not. The home directory path is also matched as
    written and JSON-escaped, wherever it stands.
    """
    home = str(Path.home())
    needles = (home, json.dumps(home)[1:-1])
    hits = []
    for p in sorted(folder.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in PROMOTE_TEXT_SUFFIXES):
            continue
        text = p.read_bytes().decode("utf-8", errors="replace")
        if _LOCAL_PATH.search(text) or any(n in text for n in needles):
            hits.append(p)
    return hits


def _check_local_manifest(from_dir: Path, stage: str, scene: str) -> None:
    path = from_dir / "manifest.json"
    if not path.is_file():
        raise ValueError(f"{path}: no manifest.json, so {from_dir} is not a finished {stage}/{scene} stage folder")
    try:
        manifest = json.loads(path.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path}: not a stage manifest (not valid JSON: {e})") from e
    if not isinstance(manifest, dict):
        raise ValueError(f"{path}: not a stage manifest (a JSON {type(manifest).__name__}, not an object)")
    if stage == "capture" and is_export_only(manifest):
        raise ValueError("Export-only rehearsals are local experiments and cannot be promoted.")
    want = {"stage": stage, "scene": scene, "status": "done"}
    differs = [f"{k} {manifest.get(k)!r} (expected {v!r})" for k, v in want.items() if manifest.get(k) != v]
    if differs:
        raise ValueError(f"{path}: " + ", ".join(differs))


def _promote_folder(
    src: Path,
    stage: str,
    scene: str,
    name: str,
    user: str | None,
    flat: bool,
    subdir: str | None,
    merge: bool,
    *,
    exclude: tuple[str, ...] = (),
) -> Path:
    """Stage ``src`` (a pulled kernel output or a local stage folder) as dataset ``name``; return the folder.

    ``exclude`` lists paths left out, relative to the folder that is copied (see ``PROMOTE_EXCLUDE``). A record
    history folder (``HISTORY``, at any depth) is always left out: it holds earlier runs, not this output.
    """
    folder = Path("out") / "kaggle" / "promote" / name
    if folder.exists():
        shutil.rmtree(folder)
    if merge:
        folder.mkdir(parents=True)
        ref = f"{kaggle_user(user)}/{name}"
        if _kaggle("datasets", "status", ref, check=False, capture=True).returncode == 0:
            _kaggle("datasets", "download", "-d", ref, "-p", str(folder), "--unzip")
            for z in folder.glob("*.zip"):
                z.unlink()
            (folder / "dataset-metadata.json").unlink(missing_ok=True)
            if not (flat or subdir):
                # Kaggle extracts the uploaded artifacts.zip at the dataset root, so a download comes
                # back as <stage>/<scene>/… — put it back under artifacts/ next to the new output
                for d in [d for d in folder.iterdir() if d.is_dir() and d.name not in ("artifacts",)]:
                    shutil.copytree(d, folder / "artifacts" / d.name, dirs_exist_ok=True)
                    shutil.rmtree(d)
            print(f"[kaggle] merged the current {ref} ({sum(1 for _ in folder.rglob('*'))} entries)", flush=True)
    if subdir:
        copy = src / subdir
    elif (src / "artifacts" / stage / scene).exists():
        copy = src / "artifacts" / stage / scene
    else:
        copy = src
    excluded = _promote_ignore(copy, exclude)

    def ignore(directory: str, names: list[str]) -> set[str]:
        history = {n for n in names if n == HISTORY and (Path(directory) / n).is_dir()}
        return excluded(directory, names) | history

    target = folder if (flat or subdir) else folder / "artifacts" / stage / scene
    if target == folder:
        # flat: overlay the new output on the merged current version (never delete the folder)
        shutil.copytree(copy, target, dirs_exist_ok=True, ignore=ignore)
    else:
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(copy, target, ignore=ignore)
    return folder


def promote(
    stage: str,
    scene: str,
    user: str | None = None,
    suffix: str = "",
    dataset: str | None = None,
    subdir: str | None = None,
    flat: bool = False,
    merge: bool = False,
    from_dir: Path | None = None,
) -> None:
    """Pull a kernel's output and version it as a dataset.

    Default: ``artifacts/<stage>/<scene>`` → ``<user>/world2-artifacts-<stage>`` keeping the artifacts
    layout (so later kernels find it through ``find_input``). With ``--dataset`` and ``--subdir`` an
    arbitrary output folder (e.g. ``wheels``) becomes its own dataset; ``--flat`` drops the layout.
    A dataset version replaces the whole file set, so ``merge`` first downloads the dataset's current
    version into the folder and overlays the new output (``world2-data`` keeps ``room`` when ``garden``
    is promoted).

    ``from_dir`` publishes a stage folder made on this machine instead of a kernel output (S4 §9: a capture
    run locally, ``world2-capture-<scene>``). Its ``manifest.json`` must name this stage and scene with
    status ``done``; ``PROMOTE_EXCLUDE`` is left out; nothing is uploaded when a staged text file holds an
    absolute local path (``_local_path_hits``). ``subdir`` and ``suffix`` are refused with ``from_dir``, before
    anything is staged: ``subdir`` would apply ``PROMOTE_EXCLUDE`` to a subfolder, where it matches nothing,
    and ``suffix`` names a kernel version, which a local folder does not have.
    """
    name = dataset or f"world2-artifacts-{stage.replace('_', '-')}"
    if from_dir is None:
        folder = _promote_folder(output(stage, scene, user, suffix), stage, scene, name, user, flat, subdir, merge)
    else:
        if subdir is not None:
            raise ValueError(
                "--subdir cannot be used with --from-dir: the exclusion list (colmap/database.db*, "
                "frames/distorted/) is relative to the stage folder and would not apply to a subfolder"
            )
        if suffix:
            raise ValueError(
                f"--suffix cannot be used with --from-dir: it names a kernel version ({suffix!r}), and a local "
                "folder is published as it is"
            )
        _check_local_manifest(from_dir, stage, scene)
        folder = _promote_folder(from_dir, stage, scene, name, user, flat, subdir, merge, exclude=PROMOTE_EXCLUDE)
        hits = _local_path_hits(folder)
        if hits:
            raise ValueError(
                f"not uploaded: {', '.join(p.relative_to(folder).as_posix() for p in hits)} in {folder} "
                "hold an absolute local path"
            )
    dataset_version(folder, name, f"world2 {name}", f"{stage}/{scene} {git_commit()[:12]}", user)


def render_all(scenes: list[str], stages: list[str], user: str | None = None, source: str = "dataset") -> list[Path]:
    return [
        render_kernel(st, sc, user=user, source=source)
        for st in stages
        for sc in scenes
        if not (st in ("fetch_data",) and sc == "simroom")
    ]
