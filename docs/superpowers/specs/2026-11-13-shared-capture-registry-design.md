# Shared capture registry and per-product ingest records — design

- **Status:** implemented 2026-11-13 (ADR-020; 22 captures registered, not the ~28 estimated below); plan in `docs/superpowers/plans/2026-11-13-shared-capture-registry.md`
- **Last updated:** 2026-11-13
- **Related:** `/Volumes/WD Passport/6.SLI/README.md`, `catalog.json`, `records/path-moves-2026-11-13.json`;
  `docs/04-roadmap-and-risks.md` (step 4, fresh capture)

## Intent

Several products (Spatial Data Foundry, WLdex, world2) digest the same raw captures. The owner wants
one shared pool of captures, and a separate results area per product, so any result can be traced
back to the capture it came from.

Today `6.SLI/sources/` mixes about 8 GB of raw captures with about 50 GB of earlier pipeline output,
products keep private copies of captures (one clip exists five times), and nothing records which
capture a result came from.

## Goals

- Every raw capture has one stable ID and a content hash.
- Every product ingest leaves a record, in that product's own area, naming the capture it used.
- One command answers "what has been done with this capture, by which product, with what result".

## Non-goals

- Moving, renaming, de-duplicating or deleting anything on the drive.
- Hash-verifying the whole drive against the originals.
- Changing Foundry or WLdex code.
- Making world2 able to reconstruct from 360 footage (separate work).

## Anti-goals

- Breaking any path that Foundry or WLdex records already point at.
- A registry that silently disagrees with the files: a missing or changed file must be reported.

## Constraints

- The drive is exFAT: no symlinks, `._*` sidecar files beside every file, paths contain a space.
- The copy is not fully content-verified; originals stay on the internal disk and T9.
- The internal disk has about 15 GB free, so nothing is copied off the drive.
- The drive's own rule: new products go under `products/<name>/` with a catalog entry.

## Approaches

1. **Index only (chosen by the owner).** Leave files in place; add a registry and ingest records.
   Additive, breaks nothing, gives tracking immediately.
2. **Index plus reorganise.** Also move old pipeline output out of `sources/` and replace duplicate
   copies with references. Cleaner, but changes paths other products rely on, on a copy that is not
   yet fully verified. Can follow later, using the registry to do it safely.
3. **Content-addressed store** (files renamed to their hash). Rejected: unreadable for a person
   browsing the drive, and it forces every product to change at once.

## Design

All new files; the only edits to existing files are added entries in `catalog.json` and `README.md`.

```
6.SLI/
  sources/captures.json          registry: one entry per raw capture file
  products/<product>/ingests.jsonl   one line per ingest, append-only
  products/world2/               new, empty apart from ingests.jsonl
  tools/sli_sources.py           the command below (Python standard library only)
```

**Registry entry** (`sources/captures.json`): `id`, `path` (relative to `6.SLI`), `bytes`, `sha256`,
`format` (`insv`, `mp4`), `recorded` (date from the file name where present), `companions` (the
`.lrv` preview, `.gpx` track), `copies` (other places on the drive holding the same bytes), `notes`.

- A capture is one recording file. Initial set, about 28 files: the videos in `sli-data/DCIM/Camera01`
  and `Camera02`, the five in `sli-data/360dataAug19`, and `JewelChangi_027s.mp4`.
- The ID is the original file stem (`VID_20261009_111325_00_017`). The hash, not the name, is the
  identity: two files with the same hash are the same capture.
- Derived trees (`golden*`, `vnm-*`, `sku-b-*`, `sales`, `*-erp`, `*-spike`) are not captures and are
  not registered.

**Ingest record** (`products/<product>/ingests.jsonl`): `ingest_id`, `product`, `capture_id`,
`capture_sha256`, `at` (UTC), `run` (free-form reference: a workspace path, a Kaggle kernel, a run
ID), `outputs` (where the results live), `params`, `status`, `notes`. Records are appended, never
edited; a correction is a new line that names the one it supersedes.

**Command** (`tools/sli_sources.py`):

- `scan` — register new captures, hash them, find copies (candidates by size, confirmed by hash).
- `verify` — re-check that every registered file exists with the recorded size, and hash with `--full`.
- `record` — append an ingest record; refuses an unknown capture ID or a hash mismatch.
- `report` — per capture: every product ingest and its status; also lists captures nobody has used.

**Existing work.** `scan` also writes a starting `ingests.jsonl` for Foundry and WLdex from the
copies it finds inside their trees (for example the four WLdex copies of the August clip), marked
`status: backfilled-from-copy`. This gives tracking for past work without touching their code.

**world2.** The capture stage accepts `source: {kind: video, capture: <id>}`, resolves the path
through the registry (root from `SLI_DATA_ROOT`), and appends an ingest record when the stage
finishes, with the run manifest as `run`. Ingest also skips `._*` files.

## Calls made by the designer (not decided by the owner)

- ID is the file stem, not a new naming scheme.
- JSON and JSON Lines, no database: readable by hand, safe on exFAT, appended atomically.
- The command is one standard-library-only file developed and tested in the world2 repo
  (`src/world2/capture/sli_sources.py`); a copy is placed on the drive, so other products need
  nothing from world2 to run it.
- Foundry's records go in a new `products/spatial-data-foundry/`; the existing `Foundry/` stays put.
- Backfilled records are inferred from copies only; they claim "this product holds this capture",
  not that a run succeeded.

## Left to the builder

- Exact JSON field types and schema version handling.
- How `report` formats its output.
