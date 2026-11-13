"""Shared capture registry and per-product ingest records for the ``6.SLI`` data root.

Standard library only, and no ``world2`` imports: a copy of this file lives at ``6.SLI/tools/`` so
other products can run it without world2. Layout under the data root::

    sources/captures.json                registry, one entry per raw capture file
    products/<product>/ingests.jsonl     one line per ingest, append-only

Nothing is ever moved, renamed or deleted; paths in JSON are relative to the root with ``/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_CAPTURE_DIRS = (
    "sources/sli-data/DCIM/Camera01",
    "sources/sli-data/DCIM/Camera02",
    "sources/sli-data/360dataAug19",
    "sources/Insta360Export/ExportfromInsta360Studio",
)
CAPTURE_EXTS = {".mp4", ".insv"}
# Copies outside ``products/<name>/`` that still belong to a product.
COPY_OWNERS = {"sources/sli-data/foundry-fixtures": "spatial-data-foundry"}
BACKFILL_STATUS = "backfilled-from-copy"

_DATE = re.compile(r"_(\d{4})(\d{2})(\d{2})_")
_VID = re.compile(r"^VID_(\d{8})_(\d{6})_00_(\d+)$")


def is_sidecar(path: Path) -> bool:
    """AppleDouble ``._*`` files and ``.DS_Store``: never registered, hashed or reported."""
    return path.name.startswith("._") or path.name == ".DS_Store"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def registry_path(root: Path) -> Path:
    return Path(root) / "sources" / "captures.json"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())  # an external drive can be unplugged: never leave a half-written registry
    os.replace(tmp, path)


def load_registry(root: Path) -> dict[str, Any]:
    path = registry_path(root)
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "captures": []}
    try:
        reg: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"{path}: not valid JSON ({e}); restore it or move it aside and run scan") from e
    if not isinstance(reg, dict) or not isinstance(reg.get("captures"), list):
        raise ValueError(f"{path}: not a capture registry (expected an object with a `captures` list)")
    if reg.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version {reg.get('schema_version')!r}, this tool reads {SCHEMA_VERSION}")
    return reg


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _capture_files(root: Path, capture_dirs: Sequence[str]) -> list[Path]:
    found: list[Path] = []
    for d in capture_dirs:
        folder = root / d
        if not folder.is_dir():
            continue
        found += [p for p in folder.iterdir() if p.is_file() and not is_sidecar(p) and p.suffix.lower() in CAPTURE_EXTS]
    return sorted(found, key=lambda p: _rel(root, p))


def _companions(root: Path, path: Path) -> list[str]:
    names = [path.stem + ".gpx"]
    m = _VID.match(path.stem)
    if m:
        names.append(f"LRV_{m[1]}_{m[2]}_01_{m[3]}.lrv")
    return sorted(_rel(root, path.parent / n) for n in names if (path.parent / n).is_file())


def _walk_files(root: Path) -> Iterator[Path]:
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            p = Path(folder) / name
            if not is_sidecar(p):
                yield p


def _find_copies(root: Path, captures: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Capture id → other files with the same bytes (candidates by size, confirmed by hash)."""
    own = {c["path"] for c in captures}
    by_size: dict[int, list[dict[str, Any]]] = {}
    for c in captures:
        by_size.setdefault(c["bytes"], []).append(c)
    copies: dict[str, list[str]] = {c["id"]: [] for c in captures}
    for p in _walk_files(root):
        rel = _rel(root, p)
        if rel in own:
            continue
        try:
            candidates = by_size.get(p.stat().st_size)
        except OSError:
            continue
        if not candidates:
            continue
        digest = sha256_file(p)
        for c in candidates:
            if c["sha256"] == digest:
                copies[c["id"]].append(rel)
    return {k: sorted(v) for k, v in copies.items()}


def scan(root: Path, capture_dirs: Sequence[str] = DEFAULT_CAPTURE_DIRS, find_copies: bool = True) -> dict[str, Any]:
    """Register new captures, hash them, recompute companions and copies; writes and returns the registry.

    An existing entry keeps its id, size, hash and notes even if its file has changed or gone, so
    ``verify`` reports the difference instead of the registry quietly following the file.
    """
    root = Path(root)
    old = {c["path"]: c for c in load_registry(root)["captures"]}
    files = {_rel(root, p): p for p in _capture_files(root, capture_dirs)}
    captures: list[dict[str, Any]] = [dict(entry) for entry in old.values()]
    ids = {c["id"] for c in captures}
    hashes = {c["sha256"] for c in captures}
    for rel, p in files.items():
        if rel in old:
            continue
        digest = sha256_file(p)
        if digest in hashes:
            continue  # same bytes as a registered capture: it is a copy, found below
        cid = p.stem if p.stem not in ids else f"{p.stem}-{digest[:8]}"
        m = _DATE.search(p.name)
        captures.append(
            {
                "id": cid,
                "path": rel,
                "bytes": p.stat().st_size,
                "sha256": digest,
                "format": p.suffix.lower().lstrip("."),
                "recorded": f"{m[1]}-{m[2]}-{m[3]}" if m else None,
                "companions": [],
                "copies": [],
                "notes": "",
            }
        )
        ids.add(cid)
        hashes.add(digest)
    for c in captures:
        if (root / c["path"]).is_file():
            c["companions"] = _companions(root, root / c["path"])
    if find_copies:
        for cid, paths in _find_copies(root, captures).items():
            next(c for c in captures if c["id"] == cid)["copies"] = paths
    reg = {"schema_version": SCHEMA_VERSION, "captures": sorted(captures, key=lambda c: c["id"])}
    _write_json(registry_path(root), reg)
    return reg


def _entry(root: Path, capture_id: str) -> dict[str, Any]:
    for c in load_registry(root)["captures"]:
        if c["id"] == capture_id:
            return dict(c)
    raise KeyError(f"unknown capture id {capture_id!r} (not in {registry_path(root)})")


def resolve(root: Path, capture_id: str) -> Path:
    """Absolute path of a registered capture. ``KeyError`` if unknown, ``FileNotFoundError`` if gone."""
    path = Path(root) / _entry(Path(root), capture_id)["path"]
    if not path.is_file():
        raise FileNotFoundError(f"capture {capture_id!r} is registered but missing: {path}")
    return path


def _problem(root: Path, entry: dict[str, Any], full: bool) -> str | None:
    path = root / entry["path"]
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["bytes"]:
        return "size-changed"
    if full and sha256_file(path) != entry["sha256"]:
        return "hash-changed"
    return None


def verify(root: Path, full: bool = False) -> list[dict[str, str]]:
    """One ``{"id", "problem"}`` per registered file that is missing or changed (hashes only with ``full``)."""
    root = Path(root)
    out: list[dict[str, str]] = []
    for c in load_registry(root)["captures"]:
        problem = _problem(root, c, full)
        if problem:
            out.append({"id": c["id"], "problem": problem})
    return out


def ingests_path(root: Path, product: str) -> Path:
    return Path(root) / "products" / product / "ingests.jsonl"


def read_ingests(root: Path, product: str, bad: list[str] | None = None) -> list[dict[str, Any]]:
    """The product's records in file order.

    A line that is not a record (a write cut short, a hand edit) raises ``ValueError`` naming the file
    and line; pass ``bad`` to skip such lines instead and collect ``<relative path>:<line>`` for each.
    """
    path = ingests_path(root, product)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict) or "capture_id" not in rec or "ingest_id" not in rec:
                raise ValueError("not an ingest record")
        except ValueError as e:
            if bad is None:
                raise ValueError(f"{path}:{n}: unreadable ingest record ({e})") from e
            bad.append(f"{path.relative_to(root).as_posix()}:{n}")
            continue
        out.append(rec)
    return out


def check(root: Path, capture_id: str, full: bool = True) -> Path:
    """Path of a capture that still matches the registry (size always, content hash with ``full``).

    ``KeyError`` for an unknown id, ``FileNotFoundError`` if the file is gone, ``ValueError`` if it changed.
    """
    root = Path(root)
    path = resolve(root, capture_id)
    problem = _problem(root, _entry(root, capture_id), full=full)
    if problem:
        raise ValueError(f"capture {capture_id!r} no longer matches the registry ({problem}): {path}")
    return path


def record(
    root: Path,
    product: str,
    capture_id: str,
    run: str,
    outputs: str,
    params: dict[str, Any] | None = None,
    status: str = "ok",
    notes: str = "",
    supersedes: str | None = None,
    check_hash: bool = True,
) -> dict[str, Any]:
    """Append one ingest record to the product's own ``ingests.jsonl`` and return it.

    Refuses (nothing written) an unknown capture id, a missing file, or a file that no longer matches
    the registry: size always, content hash unless ``check_hash`` is off (for a caller that has just
    hashed it with ``check``).
    """
    root = Path(root)
    entry = _entry(root, capture_id)
    check(root, capture_id, full=check_hash)
    now = datetime.now(timezone.utc)  # noqa: UP017 - the drive copy must run on Python 3.9
    rec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ingest_id": f"{product}-{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}",
        "product": product,
        "capture_id": capture_id,
        "capture_sha256": entry["sha256"],
        "at": now.isoformat(timespec="seconds"),
        "run": run,
        "outputs": outputs,
        "params": params or {},
        "status": status,
        "notes": notes,
        "supersedes": supersedes,
    }
    path = ingests_path(root, product)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A previous write cut short leaves no final newline; start on a fresh line so this record stays readable.
    torn = path.is_file() and path.stat().st_size > 0 and not path.read_bytes().endswith(b"\n")
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if torn else "") + json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return rec


def _copy_owner(rel: str) -> str | None:
    parts = rel.split("/")
    if parts[0] == "products" and len(parts) > 2:
        return parts[1]
    for prefix, product in COPY_OWNERS.items():
        if rel.startswith(prefix + "/"):
            return product
    return None


def backfill(root: Path) -> int:
    """One ``backfilled-from-copy`` record per copy a product holds; returns how many were added.

    These records only claim "this product holds a copy of this capture", not that a run succeeded.
    """
    root = Path(root)
    seen: dict[str, set[str]] = {}
    added = 0
    for c in load_registry(root)["captures"]:
        for rel in c["copies"]:
            product = _copy_owner(rel)
            if product is None:
                continue
            if product not in seen:
                have = read_ingests(root, product, bad=[])
                seen[product] = {r["outputs"] for r in have if r.get("status") == BACKFILL_STATUS}
            if rel in seen[product]:
                continue
            record(
                root,
                product,
                c["id"],
                run="backfill",
                outputs=rel,
                status=BACKFILL_STATUS,
                notes="inferred: product holds a copy of this capture",
                check_hash=False,  # scan has just hashed both the capture and this copy
            )
            seen[product].add(rel)
            added += 1
    return added


def report(root: Path) -> dict[str, Any]:
    """Per capture, every product's ingest records; plus captures nobody has used, superseded record ids,
    and problems: ``verify`` findings, unreadable record lines, and records that name an unregistered
    capture or were made from content other than what the registry now holds under that id."""
    root = Path(root)
    products_dir = root / "products"
    products = sorted(p.name for p in products_dir.iterdir() if p.is_dir()) if products_dir.is_dir() else []
    by_capture: dict[str, list[dict[str, Any]]] = {}
    bad: list[str] = []
    for product in products:
        for rec in read_ingests(root, product, bad):
            by_capture.setdefault(rec["capture_id"], []).append(rec)
    hashes = {c["id"]: c["sha256"] for c in load_registry(root)["captures"]}
    problems = verify(root) + [{"id": where, "problem": "unreadable-record"} for where in bad]
    for cid, recs in by_capture.items():
        for r in recs:
            if cid not in hashes:
                problems.append({"id": cid, "problem": f"record {r['ingest_id']} names an unregistered capture"})
            elif r.get("capture_sha256") != hashes[cid]:
                problems.append({"id": cid, "problem": f"record {r['ingest_id']} was made from different content"})
    return {
        "captures": [{"id": i, "ingests": by_capture.get(i, [])} for i in hashes],
        "unused": [i for i in hashes if i not in by_capture],
        "superseded": sorted({r["supersedes"] for recs in by_capture.values() for r in recs if r.get("supersedes")}),
        "problems": problems,
    }


def _print_report(rep: dict[str, Any]) -> None:
    old = set(rep["superseded"])
    for c in rep["captures"]:
        print(f"{c['id']}  ({len(c['ingests'])} ingest{'s' if len(c['ingests']) != 1 else ''})")
        for r in c["ingests"]:
            status = "superseded" if r["ingest_id"] in old else r.get("status", "?")
            print(f"    {r.get('product', '?'):<22} {status:<22} {r.get('at', '?')}  {r.get('outputs', '?')}")
    print(f"\nunused captures: {len(rep['unused'])}" + "".join(f"\n    {i}" for i in rep["unused"]))
    print(f"problems: {len(rep['problems'])}" + "".join(f"\n    {p['id']}: {p['problem']}" for p in rep["problems"]))


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0 on success, 1 when ``verify``/``report`` find problems, 2 for a bad root or a refused request."""
    ap = argparse.ArgumentParser(prog="sli_sources.py", description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--root", help="data root (default: $SLI_DATA_ROOT, else the folder above this script's folder)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_scan = sub.add_parser("scan", help="register new captures, find copies, backfill records from copies")
    p_scan.add_argument("--no-backfill", action="store_true")
    p_verify = sub.add_parser("verify", help="check every registered file exists with the recorded size")
    p_verify.add_argument("--full", action="store_true", help="also re-hash every file")
    p_rec = sub.add_parser("record", help="append an ingest record to products/<product>/ingests.jsonl")
    p_rec.add_argument("--product", required=True)
    p_rec.add_argument("--capture", required=True)
    p_rec.add_argument("--run", required=True, help="what ran: a workspace path, a kernel, a run id")
    p_rec.add_argument("--outputs", required=True, help="where the results live")
    p_rec.add_argument("--status", default="ok")
    p_rec.add_argument("--notes", default="")
    p_rec.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    p_rec.add_argument("--supersedes", help="ingest_id of the record this one corrects")
    p_rec.add_argument("--skip-hash", action="store_true", help="check the capture's size only, not its content")
    p_rep = sub.add_parser("report", help="per capture: which product ingested it, with what status")
    p_rep.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    given = args.root or os.environ.get("SLI_DATA_ROOT")
    root = Path(given or Path(__file__).resolve().parent.parent)
    if not root.is_dir():
        print(f"error: data root {root} is not a directory (is the drive mounted?)", file=sys.stderr)
        return 2
    if not given and not (root / "sources").is_dir():
        print(f"error: {root} has no sources/ folder; pass --root or set SLI_DATA_ROOT", file=sys.stderr)
        return 2
    try:
        if args.cmd == "scan":
            reg = scan(root)
            added = 0 if args.no_backfill else backfill(root)
            n_copies = sum(len(c["copies"]) for c in reg["captures"])
            print(f"{len(reg['captures'])} captures, {n_copies} copies, {added} backfilled records added")
            return 0
        if args.cmd == "verify":
            problems = verify(root, full=args.full)
            for p in problems:
                print(f"{p['id']}: {p['problem']}")
            print(f"{len(problems)} problems" + (" (hashes checked)" if args.full else " (sizes only)"))
            return 1 if problems else 0
        if args.cmd == "record":
            bad = [kv for kv in args.param if "=" not in kv]
            if bad:
                raise ValueError(f"--param needs KEY=VALUE, got {bad[0]!r}")
            rec = record(
                root,
                args.product,
                args.capture,
                run=args.run,
                outputs=args.outputs,
                params=dict(kv.split("=", 1) for kv in args.param),
                status=args.status,
                notes=args.notes,
                supersedes=args.supersedes,
                check_hash=not args.skip_hash,
            )
            print(rec["ingest_id"])
            return 0
        rep = report(root)
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            _print_report(rep)
        return 1 if rep["problems"] else 0
    except (KeyError, ValueError, FileNotFoundError) as e:
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
