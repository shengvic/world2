# S5 — Browser viewer (roadmap step 5)

- **Status:** proposed 2026-11-13 (ADR-021); release v1.0, with S5-R12 in v1.1 (ADR-022); built 2026-11-17 (slices 1–6; final-review fix wave): acceptance S5-A1 … A9 met, A12 met (2026-12-12: the owner accepted ADR-033, ADR-049), A10 met on the owner's Mac in Chrome (2026-12-14, ADR-051), A11 met on `main` at `91d6b75` (2026-12-10; its time limit is read against `make check-fast`, ADR-040); see §6.1. The spec is built, not accepted. Hosting is bounded by the owner's decisions of 2026-11-14 (ADR-025, ADR-026). Thresholds tagged `[estimate]` await the owner
- **Last updated:** 2026-12-14 (S5-A10 and Q8), 2026-12-12 (status line, the S5-A12 box and its §6.1 row: ADR-033 accepted by ADR-049); 2026-12-12 (the S5-A12 row of §6.1: ADR-033's runner-up claims measured); 2026-12-10 (status line, the S5-A11 box and its §6.1 row: the fast tier timed on `main` at `91d6b75`); 2026-12-07 (status line and the S5-A11 row of §6.1: ADR-040); 2026-11-23
- **Related:** `docs/05-prd.md` (FR-G1 … FR-G5, NFR-2, NFR-4), `docs/01-architecture.md` (§5 conventions, §6 contracts, §7 compositor), `docs/specs/S3-object-edit.md` (edit file `world2.edits/1`), `docs/specs/S8-single-image-worlds.md` (provenance view, v2.0), `memory/DECISIONS.md` (ADR-025, ADR-026), `src/world2/recon/gaussians.py`, `src/world2/sim/rollout.py`, `src/world2/proxy/program.py`

## 1. Intent

Today a world2 world can be seen only as video files and tables. Nobody can look around it, and
nobody outside the team can check the claim that it is an explicit world and not a clip.
This step makes one thing true: **a person opens a web page, looks around the reconstructed place,
watches a recorded rollout play inside it, drags an object to a new spot, and downloads an edit
file that the pipeline can apply.** The viewer shows and proposes. It never simulates and never
changes the world it was given.

## 2. Where things stand

| Piece | What exists | Gap |
|---|---|---|
| Splat | `GaussianSet.save_ply` writes a standard 3DGS file; per-Gaussian `object_ids`; `subset`, `transformed` | no per-object export; object IDs are not in the `.ply` |
| Scene program | `scene_program.json` v1: objects with boxes, names, poses; `sha()` | read as is |
| Rollouts | `rollout.npz` (`t`, `obj_pose` (T, n, 7), `robot_base` (T, 7), `action`, `object_ids`, `blocked`), per-frame `cameras.json`, `meta.json` with `fps` (12) and `program_sha` | binary format a browser cannot read directly |
| Renderer | gsplat on GPU, a torch stand-in on CPU; one-call compositor | nothing renders in a browser |
| Edit file | specified in S3 §5.1 | the viewer is its second writer |
| Web code | none; `viewer/` does not exist. Node is available on the development machine | new, isolated toolchain |

## 3. Goals, non-goals, anti-goals

**Goals**

- A bundle of static files, exported by one command from existing artifacts.
- A viewer that shows the splat with the proxy's boxes and names over it.
- Replay of a recorded rollout, with objects and robot at the recorded poses.
- Moving an object and exporting the move as an edit file in the S3 format.
- Fast enough to use on the reference device.
- A web toolchain that does not touch `make check`.

**Non-goals**

- Physics in the browser. A dragged object is a preview, and the page says so.
- Running the predictor, planner or critic in the browser.
- Removing and adding objects, public hosting, the robot as a splat (FR-G5, P1 in v1.1).
  No release is public today (ADR-026), so public hosting also needs an ADR that changes that.
- Hosting an own-place world publicly, in any release. The owner has not granted it (ADR-025).
- Showing which parts of a world are generated. That view arrives with completion in v2.0
  (S8-R11, PRD FR-J6); the bundle format must not block it.
- Phones and tablets. Desktop browsers only in v1.
- Accounts, a server, or anything that stores data.

**Anti-goals**

- A viewer that is the source of a published number. Numbers come from the Python renderer; the
  browser's rasteriser differs and is a preview.
- A viewer that writes to its bundle or to pipeline artifacts.
- Requests to other origins. A bundle of a private room must work with the network cable out.
- A second definition of the edit file. The schema comes from the Python model.

## 4. Requirements

All rows belong to release v1.0 unless the Pri cell names another release (PRD §7).

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S5-R1 | `world2 viewer export` writes a static bundle that names its program hash. | P0 | FR-G1 |
| S5-R2 | The splat is exported in pieces: background, and one per object; putting the pieces back gives the source. | P0 | FR-G1 |
| S5-R3 | The viewer loads a bundle and shows splat, boxes and names; orbit and fly cameras. | P0 | FR-G2 |
| S5-R4 | Rollout replay in step with recorded poses; free camera or the robot's camera. | P0 | FR-G2 |
| S5-R5 | Coordinate conventions pinned by one golden fixture read by Python and by the viewer's tests. | P0 | FR-G2 |
| S5-R6 | Move an object on the floor; export `world2.edits/1`; bundle untouched; "not simulated" notice. | P0 | FR-G3 |
| S5-R7 | ≥ 30 frames/s at 1280 × 720 and first frame ≤ 10 s on the reference device; bundle ≤ 100 MB `[estimate]`. | P0 | FR-G4 |
| S5-R8 | No request leaves the page's origin; no CDN; served by any static file server. | P0 | FR-G1, NFR-4 |
| S5-R9 | Web checks live in `make viewer-check`; `make check` needs no Node and gets no slower. | P0 | NFR-2 |
| S5-R10 | Load an edit file to preview it; open the output of `world2 edit` as before and after. | P1 | FR-E2 |
| S5-R11 | The compositor's video beside the viewer, locked to the same timeline. | P1 | FR-G2 |
| S5-R12 | Remove and add in the browser; robot as a splat; public hosting of a benchmark scene. The hosting part needs an ADR that supersedes ADR-026 first, and never covers an own-place world (ADR-025). | P1 (v1.1) | FR-G5 |
| S5-R13 | Physics in the browser; planner and critic overlays; a measuring tool. | P2 | — |

## 5. Design

### 5.1 Bundle

```
uv run world2 viewer export --scene mipnerf360_room [--workspace DIR] [--rollouts 3] [--max-gaussians N]
    [--sh-degree D] [--data-only] [--no-media] [--force] [--out out/viewer/<scene>] [--edit NAME [--with-before]]
```

- `--edit NAME` exports the after world of a `world2 edit` output as an ordinary bundle; tracks attach
  only when recorded under it (`src/world2/viewer/edited.py`, plan ruling 30). The program is
  `program_after.json`, the splat `splats_after.pt`; the only track is the edit's drive clip
  `drive/after/` (`edit-<NAME>-drive-after`, origin `edit-drive-after`), and proxy rollouts are never
  attached. The edit must be `complete` and `source_unchanged` in the stage index; `edit_enabled` is
  false; `source.rollouts_manifest_sha` is null. Default `--out` is `out/viewer/<scene>-edit-<NAME>`.
  The drive clip's `rgb.mp4` is its media (`media/<track>.mp4`), unless `--no-media`.

- `--with-before` (with `--edit NAME` only; alone it exits 2) adds the before world to the same
  bundle (S5-R10, Task 10). The top level stays the after world; `worlds: {before, after}` holds
  the fields that differ between the two (`program`, `program_sha`, `labels`, `labels_status`,
  `splat`, `pieces`, `objects`, `rollouts`, `rollouts_note`), and `worlds.after` repeats the top
  level. The before world is the proxy program and splat, written under `before/` (`before/program.json`,
  `before/pieces/`, `before/tracks/`, `before/media/`); a before piece byte-equal to the after piece
  of the same name points at that file. Its program must hash like the edit's
  `program_before.json`, else the export refuses. Its tracks are the edit's `drive/before/` clip
  (`edit-<NAME>-drive-before`, origin `edit-drive-before`) first, then the first `--rollouts N`
  proxy rollouts, each matched to the proxy program; an edit with no edit site has no drive clip
  on either side. Then `source.rollouts_manifest_sha` names the rollouts manifest read. Both
  worlds have editing disabled. Without `--with-before`, `worlds` is null.

- Module `src/world2/viewer/bundle.py` (built in slice 1, ADR-032). Reads, through `find_input`
  with `require_done`, the program and labelled splat of the proxy stage (`scene_program.json`,
  `splats.pt`), the rollouts of the rollouts stage and, when present, the name_objects program
  (the label overlay). Reads only; `Workspace.stage_dir` is never called.
- Output, never in git. The bundle is assembled in a sibling `.<name>.tmp-<pid>` folder and
  renamed into place; `bundle.json` is written last:

```
out/viewer/<scene>/
  bundle.json                 schema world2.viewer-bundle/1; its sha256 is the bundle hash
  program.json                byte copy of the proxy scene_program.json
  labels.json                 {id: {name, cls, cls_source, cls_confidence}}, only when the overlay applies
  pieces/background.ply       every Gaussian not owned by a program object, world frame
  pieces/obj_<id>.ply         one per object with Gaussians after the cap, in the object's own frame
  tracks/<name>.json          world2.viewer-track/1
  media/<name>.mp4            the rollout's rgb.mp4 when it has one, unless --no-media
  before/…                    --edit NAME --with-before only: the before world's program, pieces, tracks, media
  index.html  assets/  build-info.json   the built viewer (viewer/dist), unless --data-only
```

Pieces are binary little-endian 3DGS `.ply` as `GaussianSet.save_ply` writes them.

```json
{
  "schema": "world2.viewer-bundle/1",
  "scene": "mipnerf360_room",
  "program": "program.json",
  "program_sha": "<SceneProgram.sha() of the proxy program>",
  "labels": {"file": "labels.json", "labels_program_sha": "<sha of the name_objects program>"},
  "labels_status": "applied | no_naming_stage | refused: <first differing path>",
  "splat": {"source_count": 1100000, "count": 600000, "max_gaussians": 600000,
            "sh_degree": 0, "sh_degree_source": 3},
  "pieces": [{"id": -1, "file": "pieces/background.ply", "count": 512004},
             {"id": 7, "file": "pieces/obj_7.ply", "count": 9120}],
  "objects": [{"id": 7, "name": "chair", "cls": "chair", "cls_source": "clip", "cls_confidence": 0.61,
               "mobility": "static", "source_count": 9120, "count": 9120, "drawn": true,
               "movable": true, "not_movable_reason": null}],
  "rollouts": [{"name": "r00000", "file": "tracks/r00000.json", "frames": 64, "blocked_steps": 0,
                "program_sha_recorded": "<meta.program_sha>", "program_sha_form": "current",
                "media": "media/r00000.mp4", "origin": "rollouts"}],
  "rollouts_note": null,
  "edit_enabled": true, "edit_disabled_reason": null,
  "worlds": null,
  "files": {"program.json": "<sha256>", "pieces/background.ply": "<sha256>"},
  "viewer": {"files": {"index.html": "<sha256>"}, "lock_sha256": "<sha256>",
             "build_commit": "<commit>", "build_dirty": false},
  "source": {"proxy_manifest_sha": "<sha256>", "rollouts_manifest_sha": "<sha256>",
             "name_objects_manifest_sha": null, "edit": null, "commit": "<git commit>"}
}
```

`bundle.json` holds no timestamp and no absolute path, so two exports of the same inputs are
byte-identical. `files` hashes the data files only; `viewer` is null with `--data-only`, else it
hashes every copied dist file and copies `commit`, `dirty` and `lock_sha256` from
`viewer/dist/build-info.json` (as `build_commit`, `build_dirty`, `lock_sha256`). Without
`--data-only` the export exits 2 when the dist has no `index.html` or no `build-info.json`.

Rules:

- **Pieces.** Every object that owns at least one Gaussian after the cap becomes a piece, static or
  dynamic, moved into its own frame with `by_object(id).transformed(T⁻¹)` (the inverse taken in
  float64). This differs from the compositor, which splits out dynamic objects only: the viewer
  must be able to move any object. The background piece always comes first.
- **Objects.** One entry per program object, in program order. `source_count` counts the source
  splat, `count` the export. `movable` is false for an articulated object (`articulated`) and
  for an object with no Gaussians in the source (`no_gaussians`); an object emptied by the cap
  only is `drawn: false` and stays movable. The export refuses a program whose `name` is not the
  scene.
- **Frame.** Everything is in the world frame the compositor consumes (z-up, floor at z=0). The
  bundle keeps the repo's conventions; the viewer converts (§5.3).
- **Colour.** Constant colour per Gaussian (`sh_degree: 0`) by default: smaller files, and no
  view-dependent colour that would turn wrongly with a rotated object. `--sh-degree D` keeps SH
  bands up to D and is refused above the source degree.
- **Size.** `--max-gaussians N` keeps the N highest opacity logits over the whole splat: a stable
  descending sort, so the lower index wins a tie, then the kept rows in source order. A room
  splat capped at 600 000 Gaussians is about 37 MB as plain `.ply` at degree 0 `[estimate]`; a
  denser format is the builder's choice after the bake-off (§5.2). The 100 MB limit of S5-R7 and
  S5-A10 is judged on every file `bundle.json` lists, media included (data files and the built
  viewer's files); the data-only size (without `media/`) and the viewer's size are reported beside it.
- **Rollout tracks.** `--rollouts N` takes the first N complete rollout folders
  (`rollout.npz`, `cameras.json`, `meta.json`) in name order. A track holds `t`, `object_ids`,
  `obj_pose`, `robot_base`, `action`, `blocked`, the per-frame cameras (`Camera.to_dict`), the
  events and the meta, copied without resampling; every float is the float64 value of the
  recorded float32. A track holding a NaN or an infinity is refused, naming the rollout and the
  field, and its file is not written.
- **Consistency.** A rollout attaches only when its `meta.program_sha` equals one accepted hash of
  the proxy program: `current` (`SceneProgram.sha()`) or a named legacy form whose object
  defaults hold. Today the one legacy form is `pre-adr015` (the hash without `cls_source` /
  `cls_confidence`, accepted only when every object holds `cls_source: "prior"` and
  `cls_confidence: null`). A rollout with no match, or with no `program_sha`, refuses the whole
  export before any write, naming the rollout, the recorded hash and every accepted hash. A
  replay against a different world would look plausible and be wrong.
- **Label overlay.** The name_objects program is applied only when it differs from the proxy
  program in the naming fields (`cls`, `name`, `cls_source`, `cls_confidence`) of its objects
  alone; tracks still match the proxy program. Otherwise `labels_status` is `refused: <first
  differing path>`, the proxy names stay, the export succeeds and the command prints the status.
- **Output guard.** The export refuses (exit 2) an `--out` that is, contains or lies inside any
  folder it reads, the workspace `artifacts/`, an existing input root (and the folder of a root
  named `artifacts`), or the repository's or workspace's `data/`. Inside a git repository the
  path must be ignored (`git check-ignore`); any git failure refuses. An existing `--out` is
  refused without `--force`; with it, only an empty folder or a `world2.viewer-bundle/1` bundle is
  replaced.

### 5.2 Rendering library: a one-day bake-off

The choice is made by measurement, not here. Candidates `[verify]`: Three.js-based splat
renderers (for example Spark, GaussianSplats3D) and the PlayCanvas engine.

| Criterion | Why |
|---|---|
| Many pieces, each with its own rigid transform updated every frame, blended correctly with each other | replay and editing depend on it; several renderers sort one scene only |
| Frame rate on the room bundle at 1280 × 720 on the reference device | FR-G4 |
| Reads a format the exporter writes (plain 3DGS `.ply` at least) | no lossy step we cannot test |
| Permissive licence; maintained; pinned release | NFR, open source |
| Works offline from local files | S5-R8 |

- Method: SimRoom and room bundles, each candidate given the same two tasks (orbit; move one
  piece every frame), frame times recorded.
- Fallback if no candidate blends moving pieces correctly: one merged buffer, with the moved
  object's Gaussians re-transformed on the CPU when its pose changes.
- The result is recorded as an ADR with the numbers.

### 5.3 Conventions

| Quantity | In the bundle | In the viewer |
|---|---|---|
| Up axis | z | y. One root node rotated −90° about x holds the whole world, so every pose is applied as recorded |
| Quaternion | `w x y z` | `x y z w`. Reordered at the loader, nowhere else |
| Camera | OpenCV axes (x right, y down, z forward), `R` world→camera, `t` | camera→world is `[Rᵀ | −Rᵀt]`, then y and z flipped for a camera that looks down −z |
| Intrinsics | `fx fy cx cy w h` | a projection matrix built from all six, so an off-centre principal point survives |
| Pose (7 numbers) | position, then `w x y z` | as above |

- One golden fixture, `tests/fixtures/viewer_conventions.json`, written by
  `world2 viewer conventions --out <file>` from an asymmetric SimRoom (`world2.viewer.conventions`). A
  Python test regenerates it in memory and compares within 1e-9. It holds the `program_sha`, the `frame`
  conventions, two cameras (`w != h`, `fx != fy`, off-centre principal point, one rolled), the SimRoom
  object poses plus one tilted pose, each object's `corners_world` in `box_corners` order, local points
  with their world images, world points and the pixel and depth each lands on according to
  `world2.common.camera` (`Camera.project`).
- Pixel convention: continuous coordinates from the image's top-left corner, with the centre of pixel
  (0, 0) at (0.5, 0.5).
- The viewer's unit tests read the same file and must land within 0.5 px. A mirrored or
  transposed convention cannot pass on an asymmetric scene.

### 5.4 Viewer

`viewer/` holds a TypeScript project with its own `package.json` and lockfile. The built site
(`viewer/dist`) is not committed.

**Look**

- Orbit and fly cameras; reset; a floor grid; frame-rate readout.
- Overlays, each with a switch: object boxes from the program, names with the naming confidence,
  walls and floor outline.
- An object list. Selecting a row selects the box, and the reverse.
- The header shows scene, program hash (short) and Gaussian count, so a screenshot identifies
  what it shows.
- Before and after (S5-R10, P1): a bundle with `worlds` shows a World switch, Before and After.
  The page opens the after world. A toggle swaps worlds in place: the camera stays; pieces whose
  file is the same stay loaded. The new world's other pieces load together (at most 8 at a time),
  hidden and uncounted; only when every one has loaded are the old pieces removed and the new ones
  shown, in one step. A piece that fails to load leaves the old world shown and usable, the loaded
  new pieces are removed, and the error names every failed file. While a swap runs, the World
  switch, the rollout list and the edit-file input are disabled; of two quick rollout choices the
  later one wins. Then overlays (their geometry and materials freed), object list, labels and
  rollout list are rebuilt; the selection stays when the object
  exists in the new world. A drive clip gives way to the other world's drive clip at the same
  frame (clamped, paused); any other track to the new world's first track at frame 0. The header
  names the world shown and its program hash. A bundle without `worlds` shows no switch.

**Replay**

- Choose a rollout; play, pause, step, scrub, speed.
- Objects and robot take the recorded poses. Between frames: linear position, spherical
  interpolation for rotation. At a frame time the recorded pose is used exactly.
- Camera: free, or the robot's recorded camera.
- Blocked steps are marked on the timeline (by shape and colour).
- The robot is a wire cylinder outline with a heading mark, sized from the program's `RobotSpec`.
- Keys: Space plays or pauses (from the last frame it plays again from the first), ← and → step one
  frame, Home and End go to the first and last frame, `[` and `]` step through the speeds 0.25, 0.5,
  1, 2 and 4×. Keys are left alone in form fields, and Space and Enter on a button press the button.
  Step, seek, Home and End pause and land exactly on a frame time. The counter reads
  `frame k / T` (1-based).
- The clip (S5-R11, P1): a track with `media` shows its video beside the replay, frame-stepped to
  the replay's frame (the middle of frame k), never played: paused, muted, no controls. The clip
  is fetched whole and shown from a Blob URL of type `video/mp4` (the server, `world2 viewer serve`, has no Range
  support; the page's CSP allows `media-src blob:` only); the URL is revoked on a track change. A
  track without media hides the panel; a clip that cannot be fetched or decoded leaves a note and
  no console error.
- The robot camera shows frame k's recorded camera, where k is the last frame at or before the
  replay time. Its `w × h` image is fitted into the canvas with one scale `s = min(W/w, H/h)`,
  centred with offsets `o`; the intrinsics are scaled by `s` and shifted by `o`, so a canvas pixel
  `p` is recorded pixel `(p − o) / s`. Dragging and the wheel do nothing in it. The robot marker is
  hidden in it. The boxes, pieces and robot are drawn at frame k's poses too, so the scene and the
  camera come from one frame (`viewer/tests/world-swap.test.ts`).

**Edit**

- Select an object; drag it on the floor plane; turn it about the vertical axis; or type numbers.
- The pending moves, with one Undo that takes back the last move. A notice stays visible: "Preview only — not simulated.
  Apply with `world2 edit`."
- The hole an object leaves behind is shown as it is. That is what the pipeline will produce too
  (S3 reports it as `hole_fraction`).
- "Export edit file" downloads `<name>.json` (the name is given below):
  `schema: world2.edits/1`, `base_program_sha` from the bundle, one `move` per object with
  `to: {pos: [x, y], yaw_deg}`.
- The JSON schema has one owner, the Python `EditFile` model:
  `uv run world2 viewer schema --out viewer/src/generated/edits.schema.json` writes it (`$id`
  `world2.edits/1`). That copy is committed, and a CPU test asserts it equals the generated one.
  At build time `viewer/scripts/gen-validator.mjs` compiles it into a standalone ajv validator
  (git-ignored, so the page needs no `unsafe-eval`). The viewer validates against it before
  download; the Python loader stays the final judge for the model validators JSON schema cannot
  express. The file is written in the form `EditFile.save` writes, so it carries pydantic's
  defaults `"by": null` and `"quat": null`; the name is `viewer-<yyyymmdd>-<hhmm>` in local time.
- Nothing is written anywhere else. An unsaved draft may be kept in the browser's local storage;
  the page must work when that is unavailable.

**Safety and access**

- Names from the program are inserted as text, never as markup. `viewer/scripts/check-no-html-sinks.mjs`
  (part of `make viewer-check`) refuses the HTML sinks in `viewer/src`, bracket access to them and
  `setHTMLUnsafe`/`parseHTMLUnsafe` included (`viewer/tests/sinks.test.ts`).
- A loaded edit file (P1, S5-R10) is validated before use: it must parse, pass the generated
  `world2.edits/1` validator, and name this bundle's scene and program hash (a foreign hash is
  refused with both hashes). It is offered only on an edit-enabled bundle. Its moves that keep an
  object upright and on its height become a preview of pending moves; every other operation
  (remove, duplicate, add, set, a height change, a tilt, an articulated object, and any later move of
  an object such an operation touched) is listed as "not previewed here", with a hint to run
  `world2 edit` and export with `--edit`. An earlier shown move of an object that a later unpreviewed
  operation touches is listed too, as "a later operation on this object is not previewed here".
  A `set` also holds back the moves of its object, before and after it, because it may change the
  object's mobility, which the preview reads from the bundle's program before the edit.
  Export is blocked only while the loaded file holds an operation
  that is not previewed here (`viewer/src/edit/state.ts` `exportBlockedReason`; `viewer/tests/edit-load.test.ts`);
  *Clear loaded file* drops the preview and unblocks it.
- Play, pause, step and scrub work from the keyboard; controls have visible focus.

### 5.5 Performance

- `?bench=1` runs a fixed ten-second orbit (one turn) at 1280 × 720 CSS pixels with the device pixel
  ratio forced to 1, then shows median frame rate, the slowest 1 % and the time to first frame, and
  exposes them as a `world2.viewer-bench/1` record: on `window.__world2Bench`, in `#bench-result`, and
  as the download `bench-<bundle hash[:12]>.json`. The record also holds `duration_s` (the run length
  used), the Gaussian count, the bundle hash (SHA-256 of `bundle.json`), the browser (`userAgent` and
  the `userAgentData` brands), the WebGL renderer, the window size and the device pixel ratio.
  `bench_s=<n>` shortens the run only together with `test=1` (the smoke test); a recorded run is always
  10 s, and `viewer bench-record` refuses any other `duration_s`.
- `first_frame_s` is the time in seconds from the start of navigation (the page's `performance` time
  origin) to the first frame the viewer draws; it includes fetching and parsing the bundle and its pieces.
- The acceptance figure is taken on the reference device (PRD §11 Q8) and recorded in
  `docs/results/viewer.md` with the device, browser and bundle hash. The page is generated, never
  typed: `world2 viewer bench-record --bench FILE --bundle DIR --out docs/results/viewer.json` merges
  the record with the machine model, the OS and the bundle sizes (all listed files, data only without
  media, the viewer's files) and the date it ran (`recorded`), and replaces the entry with the same
  bundle hash and browser; `world2 viewer results` renders the JSON, its `Last updated` being the newest
  `recorded` date, and a CPU test keeps the committed page equal to that rendering. A bench record,
  bundle or results JSON that is missing, not JSON or lacks a field (a figure that is not a finite
  number, a `browser` that is not an object) is refused by file and field (exit 2), and nothing is
  written.
- The automated smoke test runs on software rendering and checks behaviour only, not speed.

### 5.6 Checks

```
make viewer-check     # npm ci, lint, type check, unit tests, build   (in viewer/)
make viewer-e2e       # browser smoke test on a SimRoom bundle
```

- Python tests for the exporter run inside `make check` and need no Node.
- The smoke test builds a SimRoom bundle, serves it locally and drives one browser.
- The geometry check (S5-A9) runs in the same browser run on the SimRoom bundle, and on the room
  bundle with `make viewer-e2e-room BUNDLE=<dir>`. Its expected pixels come from
  `world2 viewer corners --bundle DIR --rollout NAME --out FILE [--frames 5]`
  (`world2.viewer-corners/1`): frames spread over the rollout, each with at least one box corner in
  front of the camera and inside the image. Tracked objects take the recorded pose, the others the
  program pose; through frame k's camera with `Camera.project`. Every corner left out is listed
  with its reason (`behind_camera`, `outside_image`). Exit 2 when the rollout is not in the bundle
  (`UnknownRolloutError`, caught by type); exit 1 when fewer frames than asked have a corner to
  compare, and for a bundle that lacks `bundle.json`, `program.json` or the track file (a
  `refused: …` message, no traceback).
- The page opened with `?test=1` exposes `window.__world2`: `state()` (scene, program hash,
  frame, rollout, camera, world, pending edits, Gaussians, `piece_loads`: the piece loads started so far),
  `ready` (rejects when the page fails to load), `seek(frame)` (pauses on that frame, draws it at once and
  resolves; a bad frame rejects), `boxCornersPx()` (the drawn box corners, read from the line vertices through
  their world matrix and the active camera, in recorded-camera pixels in the robot camera) and
  `setOverlayFault("offset-5cm" | "yaw-sign" | null)`. A fault moves the box overlays only
  (+5 cm on world x, or the quaternion's z negated). The check passes when every compared corner is
  within 2 px on five distinct frames, and the `offset-5cm` fault must exceed 2 px.

## 6. Acceptance criteria

- [x] **S5-A1** CPU, Python: export on SimRoom writes the bundle; `bundle.json` validates;
      `program_sha` equals `SceneProgram.sha()`; upstream artifact hashes are unchanged.
- [x] **S5-A2** CPU, Python: the pieces, put back at their program poses, equal the source splat
      (centres within 1e-5, same count unless `--max-gaussians` is set).
- [x] **S5-A3** CPU, Python: given a rollout recorded on a different program hash, export fails
      and names both hashes.
- [x] **S5-A4** Viewer unit test: every point in the golden fixture projects within 0.5 px of the
      Python pixel.
- [x] **S5-A5** Viewer unit test: track sampling returns the recorded pose at each frame time and
      a unit quaternion between frames.
- [x] **S5-A6** Viewer unit test: a move of one object exports a file that validates against the
      generated schema, carries the bundle's hash, and is accepted by the Python `EditFile` loader.
- [x] **S5-A7** Browser smoke test on SimRoom: no console error; the canvas is not blank; the
      object list shows the program's names; play advances the frame counter; export downloads a
      valid file; no request goes to another origin.
- [x] **S5-A8** Round trip: an edit file exported from the viewer, run through `world2 edit`,
      puts the object where the viewer showed it (within 1 mm and 0.1°).
      Checked by `viewer/e2e/roundtrip.spec.ts` in `make viewer-e2e` on SimRoom's bin (object 6), not the
      box (object 7): no typed pose of the box gives a complete edit (0 of 81 on the scan grid; the bin 76 of 81).
- [x] **S5-A9** Room bundle: for five frames of one rollout with the robot's camera, box corners
      drawn by the viewer are within 2 px of their projection through `cameras.json`.
- [x] **S5-A10** The room bundle on the reference device delivers a median ≥ 30 frames/s at 1280 × 720, first
      frame ≤ 10 s from a local server, bundle ≤ 100 MB `[estimate]` (every file `bundle.json` lists,
      media included; data-only and viewer sizes reported); figures recorded. The bundle is
      served from `127.0.0.1` on the owner's MacBookPro18,3 (Apple M1 Pro) in regular Google Chrome.
      FR-G4 is measured on that local server.
- [x] **S5-A11** `make check` passes without Node installed and within its time limit;
      `make viewer-check` passes.
- [x] **S5-A12** `docs/01` has a viewer section; a runbook covers export, serve and bench; ADRs
      record the library choice and the bundle format; the glossary has the terms.

### 6.1 Build state (updated 2026-12-14)

A box is ticked only when the test or recorded run named here exists at the commit that ticks it.
Python tests are in `tests/viewer/`, viewer unit tests in `viewer/tests/` (`make viewer-check`), browser tests in
`viewer/e2e/` (`make viewer-e2e` on a SimRoom bundle it exports itself). Numbers and hashes only; the room
bundle is not in git (ADR-025, ADR-026).

| Criterion | State | Evidence, or what it waits on |
|---|---|---|
| S5-A1 | met | `test_viewer_bundle.py::test_export_writes_bundle_and_validates` (schema, every listed hash, `program_sha` equals `SceneProgram.sha()`, byte-identical `bundle.json` on a second export), `::test_export_leaves_upstream_unchanged` |
| S5-A2 | met | `test_viewer_bundle.py::test_pieces_reassemble_source` (centres within 1e-5, same count), `::test_max_gaussians_export_counts`, `::test_cap_indices_exact` |
| S5-A3 | met | `test_viewer_bundle.py::test_unrelated_hash_refused` (names the recorded and the accepted hashes), `::test_missing_program_sha_refused`; accepted forms: `::test_match_current_hash`, `::test_match_pre_adr015_hash` |
| S5-A4 | met | `conventions.test.ts` "projects every camera × world point within 0.5 px, at the fixture's depth" against `tests/fixtures/viewer_conventions.json`; the fixture is pinned to `Camera.project` by `test_viewer_conventions.py` |
| S5-A5 | met | `track.test.ts` "returns the recorded poses bit for bit at every t[k]", "keeps \|q\| = 1 within 1e-6 between frames and lerps the position" |
| S5-A6 | met | `edit.test.ts` "the golden move": validates against the generated schema, carries the fixture's program hash, equals the committed golden edit file; Python side `test_viewer_edit_schema.py::test_viewer_edit_file_loads`, `::test_committed_schema_matches_model` |
| S5-A7 | met | `smoke.spec.ts` (no console error, canvas not blank, object names, play advances, export validates, no request to another origin) in `make viewer-e2e`, 9 of 9 browser tests passing on the fix wave. Local runs only: CI runs `make viewer-check`, not the browser tests |
| S5-A8 | met | `roundtrip.spec.ts` on SimRoom's bin (object 6) in `make viewer-e2e`, within 1 mm and 0.1°; function-level twin `test_viewer_edit_schema.py::test_viewer_edit_applies_where_previewed` |
| S5-A9 | met | `corners.spec.ts` via `make viewer-e2e-room` on a room bundle exported after the fix wave with the viewer built at commit `9132b8c` (`bundle.json` sha256 `98e1b27340629ddc5fc66a2f9a45b7fee46146f3eec32e28f890f63a3ef035ea`): frames [0, 14, 29, 44, 59], 592 corners compared, largest per-frame error 2.571e-6 px (limit 2 px); the `offset-5cm` fault gives 9.75 px and fails the same check. The earlier room bundle (sha256 `fad18da4…eaf95`) carries the viewer built before the fix wave and is not the bundle of this figure. On SimRoom (`make viewer-e2e`): frames [0, 1, 3, 5, 7], 156 corners, largest 1.65e-6 px, fault 7.89 px |
| S5-A10 | met on 2026-12-14 | [Recorded bench](../results/viewer.md) on Apple M1 Pro, Chrome 158, 600,000 Gaussians, bundle `614e648a7451`. Median 59.88 fps, first frame 2.852 s, all files 47,085,019 bytes. The slowest 1% measured 29.94 fps. The criterion uses the median. |
| S5-A11 | met (2026-12-10, on `main` at `91d6b75`; limit read against `make check-fast`, ADR-040) | `test_viewer_make.py::test_make_check_needs_no_node` walks `make check`'s targets for Node; `make check` and `make viewer-check` pass locally on the fix wave. Node-free half met on the merged tree (INT-1, 2026-11-23, `1699afc`): `make check` with `node`, `npm` and `npx` absent from `PATH` exits 0, 986 passed, generated blocks current. Time limit: `make check` took 1283 s, 745 s and 430 s wall (pytest median 425 s, best 376 s at low load; machine not idle), 3.1 times the 120 s limit at best. ADR-038 (proposed) moves the limit to `make check-fast`: 42 to 46 s wall, 848 tests, 141 marked slow (commit `d85f87e`, 2026-11-23, load 8 to 16). The owner accepted this with corrections on 2026-12-07 (ADR-040). On the branch with S4 integrated (`int/s4-adr-038-039`, merged since by PR #5 on 2026-12-10): `make check-fast` took 72 s, 40 s and 40 s wall, 1111 tests, 228 marked slow, and 40 s with `node`, `npm` and `npx` absent from `PATH` (2026-12-07, load average 18 falling to 8). On `main` at `91d6b75` (PR #5, merged 2026-12-10; clean tree, 2026-12-10): `make check-fast` took 39 s, 38 s and 37 s wall, each exit 0 with 1151 passed and 229 deselected of 1380 tests, and 38 s, exit 0, with `node`, `npm` and `npx` absent from `PATH` (1-minute load average 3.66 falling to 3.07; 5-minute 12.96 falling to 8.94). `test_make_check_needs_no_node` (`tests/viewer/test_viewer_make.py`) passes; `make check-record` at `91d6b75` exits 0 with 1379 passed, and CI run 48483506550 on `main` at `91d6b75` succeeds, `viewer` (`make viewer-check`) included. The box is ticked; the spec is not accepted |
| S5-A12 | met (2026-12-12) | `docs/01` §10 (corrected 2026-11-17), the runbook `docs/runbooks/viewer.md` (export, serve, bench), ADR-032 (bundle format, still `proposed`), ADR-033 (library choice; accepted by the owner on 2026-12-12, ADR-049) and the glossary rows (viewer bundle, bundle hash, piece, bench mode, test hook, `first_frame_s`). Until that date the row read partly met, because ADR-033 was still `proposed`. Its two runner-up claims, unmeasured at the note of 2026-11-17 (`[verify]`), were measured on 2026-12-12 on SimRoom with PlayCanvas 2.23.3, and neither holds as written (note of that date): PlayCanvas renders every frame unless the app turns that off, and its camera takes an adapter built from public properties, with no private field |

## 7. Build order

1. Exporter, bundle schema, golden fixture and their Python tests (S5-A1 … A3). No Node.
2. Bake-off on SimRoom and room bundles; ADR (§5.2).
3. Viewer shell: load, splat, cameras, overlays (S5-A4, A9).
4. Replay (S5-A5).
5. Edit and export; round trip (S5-A6, A8). Needs S3 slice 1, the edit file.
6. Bench mode, smoke test, runbook (S5-A7, A10 … A12).

Slices 1–4 do not depend on S3. No GPU time is needed at any point.

## 8. Risks and open questions

| Risk or question | Response |
|---|---|
| No library blends many moving pieces correctly | The bake-off tests this first; the merged-buffer fallback is specified (§5.2). |
| 600 000 Gaussians are too slow on a laptop's built-in graphics | `--max-gaussians`; report the count shown. The target is on the reference device, not every device. |
| The browser picture differs from gsplat's | Stated in the page and the docs: preview only. Geometry is checked (S5-A9), pixels are not. |
| A bundle of a private room is shared by accident | Bundles live under `out/`, never in git; no outbound requests. A bundle of an own-place scene holds the splat, so it is an image of the place: it stays on the owner's machines and is never hosted publicly (ADR-025). Public hosting of a benchmark scene is P1 in v1.1 and needs a new ADR (ADR-026). |
| A web toolchain adds upkeep to a Python project | Isolated in `viewer/`, pinned by lockfile, own make targets, few dependencies. |
| Mirrored or transposed coordinates | One golden fixture on an asymmetric scene, read by both sides. |
| The room's labelled splat is not on the development machine `[verify]` | Slices 1 and 3–6 run on SimRoom; the room bundle needs one pull from Kaggle. |
| Which device is the reference device? | Answered on 2026-12-14. The owner's M1 Pro Mac and Google Chrome (Q8, ADR-051). |
| **Owner:** is a public demo of a benchmark scene wanted? | Not in this step, and not today: no release is public and no licence is chosen (ADR-026, 2026-11-14). If wanted later it needs an ADR that supersedes ADR-026, a licence check on the dataset `[verify]`, and the owner's word. |

## 9. Calls made by the designer, and what is left to the builder

**Calls made**

- The viewer is a static site with no server and no physics.
- The splat is split per object for every object, not only dynamic ones.
- The bundle keeps the repo's conventions; conversion happens once, at the viewer's loader.
- Constant colour per Gaussian by default.
- The edit schema has one owner, the Python model.
- The rendering library is chosen by a time-boxed measurement and recorded as an ADR.
- Speed is judged on one named device.

**Left to the builder**

- The library, the splat file format after the bake-off, and the user-interface toolkit, if any.
- Layout and styling.
- Track file format if JSON proves too large.
- The exact shape of the robot marker and the box labels.
