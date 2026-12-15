# S3 — Object-edit demo (roadmap step 3)

- **Status:** proposed 2026-11-13 (ADR-021); release v1.0, with S3-R9 in v1.1 and fill moved to v2.0 (ADR-022); built and reviewed 2026-11-18, on `main` since PR #3 (`int/v1.0`, merged by the owner on 2026-11-23, which accepts no spec), not accepted: the four S3 gates are in the register, logged (not binding until an ADR) and read the demo edit by name; on the room demo `-s3demo-v2` (move 26, remove 18) `S3.locality_psnr` fails (37.81 dB) and the critic on impossible edits is negative (AUROC 0.573, interval 0.454–0.684, 23 valid pairs); ADR-029, ADR-030 and ADR-031 are proposed; amendments (m)–(p) await the owner. Thresholds tagged `[estimate]` await the owner
- **Last updated:** 2026-12-15 (§5.6 note, after the review of the sixth wave: `--out` is judged against the folder that is read by asking the filesystem, a link named `SET_ASIDE` that leads nowhere is still the mark, and a correction: an unmarked folder is read only once neither sign is left); 2026-12-15 (§5.6 note, after the review of the fifth wave: the recompute command reads `--dir` as written, the critic refuses to run in a folder that is set aside, and two corrections: an unmarked numbered folder in its place is still refused, and the manifest comparison does not ask whether a rerun made a rollout); 2026-12-15 (§5.6 note, after the review of the fourth wave: the pairs set aside are known by the file `SET_ASIDE` or by their place, a path that names no folder is refused, the manifest comparison covers the rollout settings only, a correction to (k)); 2026-12-15 (§5.6 note: `recompute` refuses `_superseded` and its numbered folders by any path that names them); 2026-12-15 (§5.6 note: the critic's list is written empty first and names a pair before it is made; `recompute` reports a `pending` row and refuses `_superseded`); 2026-12-15 (§5.6 note: `pair_config_sha256`, the rollouts manifest held to the generation record); 2026-12-12 (Status: on `main` since PR #3); 2026-11-18 (Status: built and merged locally); 2026-11-17 (amendments (m)–(s), ruling R2-fix: height-aware planning, `edit-plan`, drivable picks; (q) distinct critic pairs; (r) the S3 gates in the register, logged; (s) the S3 gates read the demo edit by name; first critic result and ADR-030, proposed)
- **Related:** `docs/05-prd.md` (FR-E1 … FR-E7), `docs/01-architecture.md` (scene program, compositor), `docs/specs/S5-browser-viewer.md` (reads and writes the edit file), `docs/specs/S8-single-image-worlds.md` (fill of exposed areas, v2.0), `src/world2/proxy/program.py`, `src/world2/recon/gaussians.py`, `src/world2/render/compositor.py`, `src/world2/sim/world.py`, `src/world2/jepa/critic.py`

## 1. Intent

The claim that sets world2 apart from a video model is that its world is explicit and editable.
Today that claim is untested: no code changes a scene after it is built. This step makes one
thing true and measurable: **a person writes a small file that moves, removes or adds an object,
runs one command, and gets the edited world, a before/after video and a metrics file that says how
clean and how physically valid the edit is.**

## 2. Where things stand

| Piece | What exists | Gap |
|---|---|---|
| Scene program | `SceneProgram` (pydantic, v1): objects with stable integer IDs, `Pose` (`pos`, `quat` wxyz, `yaw`), `copy_with`, `sha`, a validator for unique non-negative IDs | no edit operation |
| Splat | `GaussianSet` with per-Gaussian `object_ids`; `by_object`, `subset`, `transformed(T)`, `concat` | nothing moves an object's Gaussians in a saved splat |
| Compositor | `SceneAssets.from_program(program, splats)` splits out only `mobility: dynamic` objects; static objects stay baked into the background | a moved static object needs an edited splat |
| Simulator | `World.from_program`, `settle(2.0)`, `max_penetration`, `state_hash` | used as is |
| Critic | prediction-energy critic, AUROC 0.8578 real vs corrupted; 0.5844 on wrong actions | never run on an edited world |
| Stage | none | new `edit` stage and command |

## 3. Goals, non-goals, anti-goals

**Goals**

- An edit file format that a person, a script and the browser viewer (S5) can all write.
- Edits applied to copies: the source program and splat are never changed.
- One command that produces the edited world, paired renders, a side-by-side video and metrics.
- Numbers for the three things an edit can get wrong: it disturbs the rest of the scene, it leaves
  holes, or it puts an object where it cannot be.
- A first measurement of whether the critic notices an impossible edit.

**Non-goals**

- Filling areas the camera never saw. That is planned for v2.0 (PRD FR-J2, spec S8 mode `fill`).
  In this step they are measured and shown as they are.
- Articulated edits, deformation, appearance or lighting changes.
- Retraining the predictor on the edited world. It is used as trained.
- Edits by text prompt.

**Anti-goals**

- An edit that silently repairs itself. If an object is placed inside a wall, the stage reports it;
  it does not move the object somewhere else.
- A demo video chosen by hand. The video comes from the command, with fixed camera paths.
- Reusing an ID. A removed object's ID is gone for good in that program's lineage.

## 4. Requirements

All rows belong to release v1.0 unless the Pri cell names another release (PRD §7).

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S3-R1 | Edit file `world2.edits/1` with `move`, `remove`, `duplicate`, `add` (and `set`, S3-R10); strict validation. | P0 | FR-E1 |
| S3-R2 | `apply_edits(program, edits)` is a pure function that returns a new program. | P0 | FR-E1 |
| S3-R3 | `edit_splats(splats, before, after)` returns a new splat consistent with the new program. | P0 | FR-E1 |
| S3-R4 | An `edit` stage and `world2 edit` command; outputs and manifest under `artifacts/edit/<scene>/`. | P0 | FR-E2 |
| S3-R5 | Locality, hole and residue metrics on fixed views. | P0 | FR-E3 |
| S3-R6 | Placement report, settle report and a determinism check. | P0 | FR-E4 |
| S3-R7 | Critic scores for paired possible and impossible edits; AUROC reported per class. | P0 | FR-E5 |
| S3-R8 | A threshold for S3-R7, set by ADR after the first measurement (ADR-030, proposed: none accepted yet). | P1 | FR-E5 |
| S3-R9 | A* and the latent planner evaluated on the edited scene with the unedited predictor. | P0 (v1.1) | FR-E6 |
| S3-R10 | A `set` operation for name, class, mobility, mass and colour (built, ADR-031). | P1 | — |
| S3-R11 | An "Edits" section on the results page, generated from `metrics.json`. | P1 | FR-D2 |
| S3-R12 | Fill for exposed areas (plane patch, or the refiner as inpainter). Moved: it is now S8-R5. | v2.0 (S8) | FR-J2 |

## 5. Design

### 5.1 Edit file

```json
{
  "schema": "world2.edits/1",
  "scene": "mipnerf360_room",
  "name": "chair-to-window",
  "base_program_sha": "<SceneProgram.sha() of the program the edit was written against>",
  "ops": [
    {"op": "move", "id": 7, "to": {"pos": [1.20, 0.40], "yaw_deg": 90}},
    {"op": "move", "id": 3, "by": {"dpos": [0.50, 0.0, 0.0], "dyaw_deg": -15}},
    {"op": "remove", "id": 12},
    {"op": "duplicate", "id": 7, "to": {"pos": [2.0, 1.1], "yaw_deg": 0}, "name": "chair_2"},
    {"op": "add", "object": {"name": "crate", "cls": "box", "mobility": "dynamic",
                             "shape": {"type": "box", "size": [0.4, 0.4, 0.4]},
                             "pose": {"pos": [0.5, 2.0, 0.2], "yaw_deg": 0}}}
  ]
}
```

Rules:

- Units are metres and degrees, world frame, z-up, floor at z=0 (repo invariants).
- A `move` has exactly one of `to` (absolute) or `by` (relative). `pos` with two numbers keeps the
  object's height; with three it sets it. Orientation is `yaw_deg`, or a full `quat` (wxyz).
- Operations apply in order. An unknown ID, an ID removed earlier in the same file, an unknown
  field, or a wrong `schema` is an error. Nothing is written when validation fails.
- `base_program_sha` must equal the source program's hash. A mismatch is an error that names both
  hashes: the edit was written against a different world.
- New IDs (for `duplicate` and `add`) are `max(existing IDs) + 1`, assigned in operation order, so
  the same file on the same program always gives the same IDs. *Amended 2026-11-16 (b), ADR-029:*
  "existing IDs" means every ID the lineage has used: new ID = `max(IDs in the input program,
  meta.edit.max_id of the input if present, every ID assigned earlier in the same file) + 1`, and
  `apply_edits` writes `meta.edit.max_id`, which counts IDs created and removed in the same file.
  A removed or transient ID is never given out again, also not by a later file applied to the output.
- A `set` op (S3-R10, ADR-031) is `{"op": "set", "id": 7, "name": ..., "cls": ..., "mobility": "static" |
  "dynamic", "mass": ..., "color": [r, g, b]}` with at least one of the five fields (otherwise `op <i> set:
  nothing to set`), `mass` > 0 and `color` 3 numbers in [0, 1]. Setting the `mobility` of an articulated
  object is an error. It changes program fields only, never a Gaussian: `color` does not recolour the splat.
  A `cls` set marks `cls_source: "manual"`. A file of `set` ops alone has no edit site (amendment (g)).
- The file carries no paths and no free-form code.
- *Amended 2026-11-16 (a), ADR-029:* edit files live at `configs/edits/<scene>/<name>.json`; `name`
  matches `^[a-z0-9][a-z0-9_-]{0,63}$` and names the output directory.

### 5.2 Program

New module `src/world2/proxy/edit.py`:

- `EditFile` (pydantic) with `load` / `save` / `sha`.
- `apply_edits(program: SceneProgram, edits: EditFile) -> SceneProgram`. Pure; the input object is
  not mutated. Untouched objects keep every field. Added and duplicated objects get
  `source: "edit"`. The result records its lineage in `meta.edit`:
  `{name, edits_sha, base_program_sha}`. The schema version stays 1 (only `meta` grows).
  *Amended 2026-11-16 (b), ADR-029:* `meta.edit` also holds `max_id`, `ops` (per op `index`, `kind`,
  `id`, `new_id`), `created` (survivors only: `{"<id>": {"from", "root"}}`) and `transient` (IDs
  created and removed in the same file).
- `placement_report(program, ids) -> dict` for the edited objects, computed from boxes alone:
  - overlap depth against every other object and every wall;
  - whether the footprint lies inside the floor polygon;
  - whether the object is supported (its underside within 2 cm of the floor or of another object's
    top face).
  - *Amended 2026-11-16 (i), ADR-029:* boxes are compared with all 8 corners (15-axis SAT for
    overlaps; floor, ceiling and inside-the-floor checks on every corner). A tilted object (box z
    axis more than 1e-6 rad from world z) is never a supporter, since its top is not a plane at one
    height. A tilted edited object is supported only by the floor; resting on any other object it is
    unsupported, with `support_reason: "tilted_object_needs_floor"`, so the edit is not possible.
  The report describes; it does not reject. This matters because the simulator alone cannot be the
  judge: a static object pushed into a wall produces no contact between two static bodies
  `[verify]`, so `max_penetration` would read zero.

### 5.3 Splat

`edit_splats(splats: GaussianSet, before: SceneProgram, after: SceneProgram) -> tuple[GaussianSet, dict]`
in `src/world2/render/edit.py`, working in the frame the compositor consumes:

| Case | Action on Gaussians with that object ID |
|---|---|
| pose changed | `subset` → `transformed(T_after · T_before⁻¹)` |
| removed | dropped |
| duplicated | copied, given the new ID, transformed to the new pose |
| added (path-free primitive: `box`) | sampled from the proxy shape with the palette colour (`mesh2splat`); reported as `appearance: proxy` |
| untouched, and background (`-1`) | bit-identical |

- *Amended 2026-11-16 (c), ADR-029:* `add` takes path-free primitives only, and the only one today
  is `box`. A mesh needs file paths, which an edit file never carries, so a mesh `add` is an error;
  mesh adds wait for a path-free asset reference.
- The result is consistent with `program_after`, so `SceneAssets.from_program(program_after,
  splats_after)` and `compose` run unchanged for static and dynamic objects alike.
- The quality of an edit is bounded by how well Gaussians were assigned to objects in the proxy
  stage. Two failure shapes are expected and measured (§5.5): Gaussians of the object left behind
  (a ghost at the old place), and background Gaussians carried along (a torn floor at the old
  place, a smear at the new one).
- The returned report lists, per operation, the number of Gaussians affected. Zero Gaussians for a
  moved or removed object is an error, not an empty success.

### 5.4 Stage, command and outputs

```
uv run world2 edit --scene mipnerf360_room --edits configs/edits/mipnerf360_room/chair-to-window.json
make kaggle-push STAGE=edit SCENE=mipnerf360_room -o edits=<path inside world2-src>
```

- *Amended 2026-11-17 (e):* the Makefile forwards no overrides, so no Makefile variable is added and the
  Kaggle form is
  `uv run world2 kaggle push --stage edit --scene mipnerf360_room -o edits=configs/edits/mipnerf360_room/<name>.json`
  plus the push options, `-o renderer=gsplat` among them (`configs/kaggle/edit.yaml`, `upstream: [proxy]`). The
  command is `world2 edit --scene S (--edits PATH | --scan)`: exactly one flag, else exit 2; a missing proxy, a
  missing or invalid edit file or an `EditError` in a dry `apply_edits` exits 2 before `artifacts/edit/` is
  created; a raise, `complete: false` or `scan_no_evaluable` exits 1. `--scan` (`scan=true`) trial-removes every
  object and writes `artifacts/edit/<scene>/scan.json`; `world2 edit-pick` turns a demo-ready scan into
  `configs/edits/<scene>/demo.json` (move the top-ranked object, remove the second). Commands:
  `docs/runbooks/kaggle-run.md` §4a; contract: `docs/01-architecture.md` §6.6.
- *Amended 2026-11-17 (l, run R1; no threshold or gate changes):* a scan visits objects in ID order and stops
  starting new objects when its time budget runs out. It then writes `complete: false` with
  `incomplete_reason: ["time_budget"]`, and its `ranked`, `n_evaluable`, `n_pass` and `pass_rate` cover the
  visited objects only. `edit-pick` does not read `complete`. The room scan (R1, kernel
  `world2-edit-mipnerf360-room-s3scan-v1` version 1) ended this way: it visited 39 of 67 objects in 1,019 s on
  the T4. They are IDs 0–38, which are exactly the objects with at least 1,000 Gaussians (297,233 of the 307,028
  object Gaussians, counted from the proxy's `splats.pt`); the 28 objects it did not visit hold 55–917 Gaussians
  each. The room demo file (move 26, remove 18) comes from that partial ranking (26, 12, 7, 18, …, in
  `demo.ranked.json`): it is the first pair, in the `(i + j, i)` order of `edit-pick` (amendment (o)), whose
  file passes the dry plan, ranks 1 and 4; the four pairs before it (move 26 and remove 12, move 12 and remove
  26, move 26 and remove 7, move 7 and remove 26) were rejected. (Before the R2 fix the file was the top two,
  move 26 and remove 12.) So "a scan of all objects" (§8) is not met on room, and the share that pass, 10 of 36
  evaluable, is the share of the visited objects. A full scan needs about 0.5 session-hours `[estimate]`, which
  does not fit under the §5.7 ceiling beside the demo run.

- A new `edit` stage in `stages.py`. It reads the program and labelled splat from the proxy stage,
  and the predictor weights when the critic part runs, only through `find_input`.
- It hashes the upstream program and splat before and after the run and records that they are
  unchanged.
- Two fixed clips per edit, each rendered before and after with identical cameras and seed:
  - `orbit`: a ring of views around the edit site, nothing moving. Pixel-comparable; the source of
    the image metrics.
  - `drive`: the robot follows an A* route that crosses the old or the new place of the object,
    replanned on each world's own occupancy grid. This is the clip that shows the world changed,
    not only the picture.
- Outputs (never in git):

```
artifacts/edit/<scene>/manifest.json          stage manifest; indexes the edits run
artifacts/edit/<scene>/<edit name>/
  edits.json  program_before.json  program_after.json
  splats_after.pt  splats_after.ply  scene.xml
  orbit/{before,after}/  drive/{before,after}/     frames, rollout.npz, cameras.json
  compare.mp4                                       before | after, side by side
  metrics.json                                      schema world2.edit-metrics/1
```

- `make e2e-cpu` gains one SimRoom edit (a move, a remove and an add) on the CPU renderer. *Amended
  2026-11-17 (ruling 16b):* the added crate stands at the clearance-maximising free cell of the before
  robot grid (largest distance from its centre to the nearest occupied cell centre; ties to the lowest row,
  then column), not in a doorway.
- *Amended 2026-11-17 (g):* a file with no edit site (`primary_site` gives `None`, e.g. a file whose
  only adds are removed again; Task 8's `set` ops) skips the orbit, drive, image metrics, settle and
  `compare.mp4`. It writes `site: null`, `clips: null`, `locality_psnr_db: null` and
  `clips_skipped_reason: "no_edit_site"`, and is complete with only the program, splat and placement
  outputs (`edits.json`, `program_before.json`, `program_after.json`, `splats_after.pt`,
  `splats_after.ply`, `scene.xml`) and `metrics.json`.
- *Amended 2026-11-17 (h, ruling 16a; its site choice is replaced by (i)):* a site
  is reachable when the robot grid of its *absent world* (`after` for a move or remove, `before` for an
  add or duplicate) has a free cell whose centre lies in the target's xy hull inflated by the robot
  radius; the nearest such cell to the site is the waypoint `w`. Each of the 24 candidates snaps its
  start and goal to the nearest cell free in both robot grids and is rejected when a snap moves an
  endpoint by more than half the candidate distance or both land in one cell. The absent world drives
  `start → w → goal`; the other world replans `start → goal`. `drive` in `metrics.json` records
  `site_id`, `site_kind`, `sites_skipped`, `waypoint`, the candidate, its endpoints and both routes.
  Run-time reasons: `orbit_too_few_views`, `drive_site_unreachable` (sites, none with a waypoint),
  `drive_no_route`, `drive_no_camera`, `drive_missed_site`, `time_budget`. Orbit, masks and image
  metrics keep the primary site.
- *Amended 2026-11-17 (i, ruling 16b):* the drive uses the first edit site, in op order, that admits a
  route crossing it: sites in op order and, inside each site with a waypoint, the 24 candidates in
  order; the drive is the first (site, candidate) pair that passes route, camera and the executed
  crossing. The sites passed over (every site when no pair passes) are recorded in op order in
  `drive.sites_skipped` as `{id, kind, reason}`, the reason being the furthest step the site reached:
  `unreachable` (no waypoint), `no_route` (no candidate passes the routes), `no_camera` (routes, but no
  camera) or `missed` (camera, but no executed crossing). With no pair, the stage reason is the furthest
  step any site reached: `drive_missed_site` (the clip is that of the last pair that passed routes and
  camera, and `site_id`/`site_kind` name its site), else `drive_no_camera`, else `drive_no_route`, else
  `drive_site_unreachable`; in the last three `site_id` and `site_kind` are null and no clip is written.
  `site_id`, `site_kind`, `waypoint`, `candidate`, `start`, `goal`, `routes` and `crossing_frames`
  describe the chosen pair.
- *Amended 2026-11-17 (m, ruling R2-fix 1; amends `orbit` above and (e); awaiting the owner, §9; no threshold,
  minimum or gate changes):* the orbit plans on camera grids at its own eye height. A box counts for an eye only
  when its world z range (min and max z of its 8 corners) meets eye height ± `CAMERA_CLEARANCE`; the edit's site
  objects (moved, removed, created) always count, so an eye never stands over a site; walls and `blocked` cells
  are never filtered. An eye whose walk toward the centre finds no free cell (`free_eye(..., fallback=False)`) is
  dropped and never placed on the centre. The minimum stays `ceil(orbit_views / 2)`. The `clips` block of
  `metrics.json` adds `orbit_kept`, `orbit_minimum`, `orbit_min_eye_dist_m` (smallest eye-to-centre distance of a
  kept view) and `orbit_occluded` (kept views whose segment from eye to site centre passes through a proxy box
  that is not a site object); these are diagnostics, not filters. **Locality ranks:** the R1 scan's ranks were
  measured on the old cameras and are not re-measured; the demo run measures its own locality on the new cameras.
- *Amended 2026-11-17 (n, ruling R2-fix 2; amends `drive` above, (h) and (i); awaiting the owner, §9):* for the
  builtin robot (`builtin:diffdrive`) the drive planning grid leaves out every box whose bottom is above the body
  top (`compile_mjcf.builtin_body_top`, from the constants `robot_xml` uses) + `BODY_CLEARANCE_M`; a box with its
  bottom at or under that height still blocks. Any other robot model keeps today's `robot_grid`. The rollout is
  given the planner's grid; MuJoCo still simulates every box, and the executed-crossing check of (i) stays. The
  fixed outside camera (`drive_camera`) and its free-cell check use camera grids at that camera's eye height with
  the site objects always counted, as in (m). The defaults of `occupancy_from_program`, `camera_grid`,
  `robot_grid`, `free_eye` and `camera_fn_for` are unchanged (the rollout stage uses them); a test pins the
  default SimRoom grids byte-equal to their state before this amendment.
- *Amended 2026-11-17 (o, ruling R2-fix 4, 6; amends (e) and (l); awaiting the owner, §9):*
  - **Dry plan.** `world2 edit-plan --program P --edits F --scene S --out J [--critic --ranked R] [-o k=v …]`
    (`world2.eval.edit_plan`) runs the planning path alone (apply, settle, orbit cameras, drive plan and, with
    `--critic`, the pair programs and their drive plans) with no render, splat or GPU, on the config the stage
    takes. The stage, its critic, `make e2e-cpu` and both commands use this one path; the e2e fails when the
    stage's orbit count, drive site or `sites_skipped` differ from the dry plan. `J` is `world2.edit-plan/1`:
    program and edit-file hashes; `orbit` (kept, dropped, minimum, occluded, pass); `drive` (reason or `none`,
    site, candidate, `sites_skipped`, crossing frames); with `--critic`, the objects and their source, the IDs
    left out as not placeable, per class tries, valid and reasons, `n_valid`, `min_valid` (`A11_MIN_VALID`), and
    `not_included`, the validity checks that need a render (the ghost window, latent steps, encoding, energies).
    Exit 0 when every part passes, 1 when one fails (the JSON is still written), 2 on bad input. It is required
    before any `edit` push (`docs/runbooks/kaggle-run.md` §4a). With `--rollouts-manifest M` the critic plans
    from the `config` of the rollouts `manifest.json` `M` through the helper the stage critic uses (else the
    local config, with a warning), and both records carry `rollouts_config_sha256`, the hash of the keys
    `pair_rollout_config` reads; the dry plan also records `rollouts_config_source` (`manifest` or `local`).
  - **Demo pick.** `edit-pick` walks pairs of ranked objects (move rank `i`, remove rank `j`, `i ≠ j`) in order
    of `(i + j, i)` and takes the first pair whose whole file passes the dry plan (placement possible, orbit
    minimum met, drive reason `none`). Cheap checks come first (`demo_ready`, a `move_target` for the move
    object, a dry `apply_edits`, placement) and full dry plans are cached; at most `MAX_DRY_PLANS` (24) full dry
    plans run. It prints each rejected pair with its reason; with no pair passing it exits 1 with the count of
    pairs tried and writes nothing. This replaces "move the top-ranked object, remove the second" of (e).
  - **Metrics first.** With the critic on, the edit's `metrics.json` is written before the critic starts
    (`critic: null`, `critic_pending` in `incomplete_reason`) and again after it, so a crash inside the critic
    never leaves the edit without metrics nor reads as complete.

### 5.5 Metrics

`metrics.json` (schema `world2.edit-metrics/1`):

| Field | Definition | Use |
|---|---|---|
| `source_unchanged` | upstream program and splat hashes equal before and after the run | gate (FR-E1) |
| `locality_psnr_db` | PSNR between before and after `orbit` renders over pixels outside the object's before and after masks, each dilated by 3 % of the image diagonal `[estimate]`; minimum and median over views | gate: minimum ≥ 40 dB `[estimate]` (FR-E3) |
| `hole_fraction` | share of pixels inside the before mask whose accumulated opacity in the after render is below 0.5 | reported (FR-E3) |
| `residue_ratio` | opacity mass of Gaussians still inside the object's old box (shrunk by 10 %) ÷ the mass that was there before | reported; warn above 0.10 `[estimate]` |
| `placement` | the report of §5.2 | reported; decides "possible" in §5.6 |
| `settle` | `max_penetration` and largest displacement after `World.settle(2.0)` | gate for a possible edit: penetration ≤ 2 cm (FR-E4) |
| `determinism` | the stage's `drive/after/rollout.npz` hash equals a second in-process run | gate (FR-E4) |
| `ops` | per operation: kind, ID, Gaussians affected, `appearance` | reported |
| `critic`, `planning` | §5.6 and S3-R9, when run | reported |

Masks are the rendered proxy geometry of the edited objects, before and after, joined and dilated, so
Gaussians that stick out of the proxy box and move with the object lower the number. That is the intended
sensitivity. `residue_ratio` is always an object; when no Gaussian lies inside the object's shrunk box
before the edit, its `max` is `null` and its `measurable` is `false`, and the residue is reported as not
measured, never as a pass.

The four gated fields enter the gate register (S1) as `S3.source_unchanged`, `S3.locality_psnr`,
`S3.settle_penetration` and `S3.determinism`, with `binding: false` until an ADR confirms them.

- *Amended 2026-11-17 (r, Task 7; no threshold or gate wording changes):* the four entries are in
  `configs/gates.yaml` (milestone `S3`, `scope: scene`, `requires_stage: edit`, `binding: false`; the register
  ID pattern now takes `S<n>.` as well as `M<n>.`) and read source `edit_metrics`, the edit-stage index
  `metrics.json` (`gates.source_unchanged`, `gates.locality_psnr_min_db`, `gates.settle_penetration_m`,
  `gates.determinism`). Only the room evidence map lists the `edit` stage, with the R2b run
  `shengruan/world2-edit-mipnerf360-room-s3demo-v2` (the first run `-s3demo-v1` ended `partial` and is not
  evidence); garden and SimRoom list no edit stage, so the four gates are not in scope there. A `null`
  value (for example `settle_penetration_m` when no settle ran or the edit is impossible) reads as `pending`,
  never `pass`. Logged gates do not enter the binding counts or the scene status: on the room
  `S3.locality_psnr` reads `fail` (37.81 dB, `docs/03` §4.7) and the scene status is unchanged.
- *Amended 2026-11-17 (s, final review I1; amends (r); no threshold or gate wording changes):* the four gates
  read the index entry of the edit named `demo` (the file `configs/edits/<scene>/demo.json`):
  `edits.demo.gates.source_unchanged`, `edits.demo.gates.locality_psnr_min_db`,
  `edits.demo.gates.settle_penetration_m` and `edits.demo.gates.determinism`. The top-level `gates` block of
  the index copies the last edit run and is labelled by `gates_of` (the edit it copies); `last_run`
  (`edit:<name>` or `scan`) names the run the top-level `complete`, `renderer`, `device` and `inputs` describe.
  A second edit or a scan in the same output tree therefore cannot change the evidence of these gates, and an
  index without a `demo` edit reads as `pending`, never `pass`.

### 5.6 Critic on impossible edits

The question: does prediction energy rise when the video shows something that cannot happen?

- **Pairs.** For each of at least 20 object-and-seed combinations, render two `drive` clips with
  the same route seed:
  - *possible*: the object moved to a free, supported place (`placement` clean, settle passes);
  - *impossible*, one of three classes, balanced:
    1. **floating** — raised 0.3–0.6 m, held in place;
    2. **embedded** — pushed halfway into a wall or another object, held in place;
    3. **ghost** — the picture shows the object at its new place while the simulator still has it
       at the old one, so the robot drives through what the camera sees.
- **Score.** The existing critic, unchanged, with the unedited predictor. AUROC of impossible
  against possible, overall and per class, with a bootstrap interval over pairs.
- **Why possible against impossible, not edited against unedited:** any edit moves the scene away
  from what the predictor was trained on, so energy rises for possible edits too. Only the paired
  comparison isolates impossibility.
- **Expectation, stated before measuring.** The critic scores dynamics. Classes 1 and 2 are wrong
  layouts with ordinary dynamics, so little separation is expected there. Class 3 is a dynamics
  violation and is the fair test. The measurement is P0; the threshold (0.70 `[estimate]`) is P1
  and is set by ADR after the first result (S3-R8).
- **First result (room, 2026-11-17; ADR-030, proposed).** Overall AUROC 0.573 (95 % interval
  0.454 – 0.684) over 23 valid pairs; embedded 0.469, floating 0.484, ghost 0.816. The expectation
  held: only the ghost class is above chance. ADR-030 proposes that no threshold is accepted yet;
  0.70 stays `[estimate]` and the AUROC stays a reported number, not a gate.
- **What the product promises meanwhile.** Physical validity of an edit is carried by `placement`
  and `settle`, which are geometric and exact. The critic result is a research finding and is
  published as such, whatever it is.
- *Amended 2026-11-17 (j, Task 6; no threshold or gate changes):* the build (`world2.eval.edit_critic`) fixes
  what the text above leaves open:
  - **Objects.** The top 8 `ranked` IDs of `scan.json` when the stage folder holds one; otherwise every object
    with at least `critic_min_gaussians` (500 `[estimate]`) Gaussians, by ID. Slot `s` takes class `s mod 3` and
    object `s mod len(objects)`; try `k` uses seed `s + k·critic_pairs` and folder index `s·tries + k`
    (`tries = critic_max_tries // critic_pairs`). A slot stops at its first valid try.
  - **Clips.** Pair clips follow the training rollouts (fps, size, duration, `follow` camera, read from the
    rollouts manifest `config`), not 64 frames. They reuse the drive planner of §5.4 with two keyword options
    (`follow`, `require_cross`): the ghost route must cross the new footprint in the world that keeps the object
    at its old place; the other classes need no crossing. Pair clips render `rgb` only, through
    `SceneAssets.from_program(..., proxy=False)`, which skips the proxy Gaussians.
  - **Records.** `pair.json` stores the program SHAs and clip SHAs per clip side (`possible`, `impossible`). An
    invalid try writes its record (reason, `clip_sha256: null`) without rendering; a valid pair's `reason` is
    `null`. Saved latents are never reused: a pair without a matching `pair.json` is re-encoded.
    *Note of 2026-12-15 (build record; no threshold or gate changes; ADR-052, proposed):* a `pair.json` also
    carries `pair_config_sha256` (the pair clips' rollout config, the settle time and gate, the clip length and
    the unedited program's hash). Reuse requires both the correct try index and a matching configuration.
    A record without the hash is made again. A valid pair also requires both `possible/latents.npz`
    and `impossible/latents.npz` for recomputation. Both files must contain real `z` and `action` arrays
    with the predictor's dimensions, the same step count within each clip and a complete scoring window.
    All entries must be finite after conversion to float32. Resume rebuilds just the affected pair
    if a file is missing or unusable or the pair record has a non-finite energy. A new pair stays
    pending if scoring fails. Recomputing unusable inputs or encountering a non-finite listed, saved
    or locally computed energy stops the command with exit 2 and leaves the report unwritten.
    A finished pair that is made again is first moved, whole, to `critic/_superseded/<n>/<index>` (the first
    free `n`), so a replacement that fails loses no earlier record; an unfinished try is removed. `recompute`
    reads the pairs that the run's `energies.json` names and no other pair folder, and reports a listed pair
    whose record is missing or differs from its row (`index`, `pair_id`, `pair_config_sha256`, the predictor
    and encoder-config SHAs, `clip_sha256`) as a mismatch. A repeated index or pair ID is a mismatch
    (exit 1, no report). The same rule applies without `energies.json`, when the reader scans
    `*/pair.json` and uses the numeric folder name for a missing index. Repeated tries contribute no score.
    The stage refuses a symbolic link at the edit folder before replacing any contents. With the critic
    enabled it also refuses links at `critic/`, `critic/_superseded/` and the numbered archive directories,
    including dangling links. Direct critic runs check these locations before resetting the listing.
    A read-only recomputation can still follow a link to an ordinary run.
    When a critic-enabled rerun replaces an edit, it writes an empty list and removes the old object
    selection. If the budget runs out before the critic starts or the edit has no site, recomputing
    yields zero tries. Cleanup preserves the critic directory by filesystem identity, including
    the earlier pair folders and archives under another spelling on a case-insensitive volume.
    The critic writes an empty `energies.json` before `objects.json`. It adds a row with `pending: true`
    before making or reusing each pair. If the run stops there, `recompute` reports a mismatch.
    Run the critic again to finish. As its root `recompute` refuses a path that names no folder, and
    `critic/_superseded` or a numbered folder in it: these are known by the file `SET_ASIDE` that the critic
    writes in each before a pair is moved in (so also where the folder was moved, copied or reached through a link;
    any entry of that name counts, a link that leads nowhere included) or, for a folder with no such file, by their
    place under the name `_superseded`. A filesystem error in that check, other than "not there", is raised (exit 2).
    A folder whose `SET_ASIDE` was removed by hand is still refused while it is in its place (a link to it is
    resolved; another number in the same `_superseded` is still its place), and is read once neither sign is left; one
    pair folder copied out of the set is read; so is an empty folder, as a run of no pair. The command reads `--dir`
    as written (a spelling with a missing name before a `..` is refused, exit 2) and refuses an `--out` that exists or
    would be made inside the folder it reads, asked of the filesystem (`samefile`), so another capitalisation of the
    folder or a link into it is known. The critic refuses to run in a folder that is set aside, before it writes, and
    leaves an existing `SET_ASIDE` as it is. It checks the actual parent even through intermediate links
    and reserves `_superseded` and its numbered children before creating any new run directory.
    The rollouts manifest `config` is read only when its rollout settings equal the settings of the folder's
    generation record (`rollouts/generation.json`), where there is one: the config of a rerun with other
    settings is refused, in the stage before any edit output and in `edit-plan --rollouts-manifest` with exit 2.
    This config check covers the effective rollout settings. A separate check compares a finished
    manifest's `generation_sha256` with the complete generation record, including proxy and renderer,
    when the rollout folder is present. A dry plan still accepts a standalone manifest.
    Before replacing an edit, the stage requires a finished (`done` or `partial`) `jepa_features` manifest
    and compares its encoder configuration and clip length with every recorded latent. All records
    must agree on the class. The loaded encoder must have that class before any pair is reused or scored.
    Features without records remain readable as a group. Mixing them with recorded features is refused.
    Correction to (k) below: with the critic off a rerun of the stage removes every entry of the edit folder,
    `critic/` and `critic/_superseded` included, and keeps the folder itself.
  - **Stage.** The critic runs in the `edit` stage after `compare.mp4` and only when the edit has a site; it
    needs the upstreams `rollouts`, `jepa_features` and `jepa_train`, recorded under `inputs`.
- *Amended 2026-11-17 (k, Task 6 fix round 1; no threshold or gate changes):*
  - **Resume.** With `critic_enabled: true` a rerun of the stage keeps `<edits.name>/critic/` and removes every
    other entry of the edit folder, so valid pairs resume as (j) describes; with the critic off the whole folder
    is removed as before. The three upstreams (and `critic_ranked` when set) are checked before any edit output
    is written; a missing one raises `ValueError`.
  - **Object source.** `world2 edit-pick` also writes `<edit stem>.ranked.json` beside the edit file
    (`schema: world2.edit-ranked/1`, `scene`, `scan_sha256` of the scan file's bytes, `program_sha`, the full
    `ranked` list; no path). The edit config key `critic_ranked` (default `null`, repo-relative like `edits`)
    names it; the stage rejects a wrong schema or a `program_sha` other than the mounted program's. The pair
    objects come from `critic_ranked`, else the stage folder's `scan.json`, else the fallback of (j).
    `metrics.json` `critic` (and `edit-critic-recompute`'s output) records `objects_source` (`ranked_file`,
    `scan` or `fallback`) and `objects`, plus the sidecar's `scan_sha256` for `ranked_file`.
  - **e2e.** `make e2e-cpu` runs the SimRoom edit with `critic_enabled=true`, `critic_pairs=3`,
    `critic_max_tries=9` and `critic_min_gaussians=50` (SimRoom objects hold 12–152 Gaussians) on the real e2e
    upstreams, and fails when the critic summary or `objects_source` is missing.
- *Amended 2026-11-17 (p, ruling R2-fix 3, 4; amends (j) and (k); awaiting the owner, §9; `critic_pairs`,
  `critic_max_tries` and `A11_MIN_VALID` unchanged):*
  - **Objects.** The first 8 *placeable* IDs in ranked order (duplicates kept); the fallback list (every object
    with `critic_min_gaussians` Gaussians, by ID) gets the same filter. An ID is placeable when it is an object
    of the program and some candidate of `scan_offsets(64)` (the scan's rings × angles) around the object's own
    xy, at its own z and orientation, gives `placement_report(...)["possible"]`; `make_pair` tries the same 64
    candidates in a seed-dependent order, so it returns a pair for every class and seed exactly when the object is
    placeable. IDs left out are recorded as `not_placeable`. A new config key `critic_objects_ids` (default
    `null`) names the objects explicitly (`objects_source: "config"`); an unknown ID is an error.
  - **Rotation.** Try `k` of slot `s` takes object `(s + k) mod len(objects)`; class and seed rule unchanged.
  - **Follow clips.** When the rollout camera mode is `follow`, a pair's planning grid is the body grid of (n)
    OR the occupied cells of the camera grid at the follow eye height (`FOLLOW_UP_M`, the `up` of
    `follow_camera`), and the follow camera reads that camera grid. Any other camera mode keeps today's grids.
- *Amended 2026-11-17 (q, Task 6b, after the room demo run; amends (j) and (k); no threshold, `critic_pairs`,
  `critic_max_tries`, `A11_MIN_VALID` or gate wording changes):* the room run gave 23 valid pairs, of which two
  (slots 5 and 23, object 48; slots 13 and 22, object 60) record the same `clip_sha256` and energies on both
  sides, so 21 are distinct; and the recompute read the pair folders in lexical order (`00, 08, 09, 10, 104, …`)
  while the run appends rows in ascending `index`, so the seeded bootstrap interval differed (0.4594-0.6862 against
  0.4537-0.6843) at an equal point AUROC. The critic summary now adds `n_pairs_distinct`, `distinct_per_class` and
  `auroc_distinct` (repeats by `clip_sha256`, first occurrence kept, a row without it distinct); `n_pairs_valid`,
  `valid_per_class` and `auroc` keep their meaning; `a11_met` counts distinct pairs (a repeat does not count toward
  the 20 of S3-A11). `recompute` processes pair records in ascending `index`. The run loop is unchanged: no
  repeat is rejected (an owner item).

### 5.7 Compute

One edit on room: two short clips twice, plus the critic pairs (about 48 clips of 64 frames and
their features). Estimated 0.5 GPU-hours per full run `[estimate]`; the step ceiling is 2 GPU-hours.
Everything except the critic part and real-scene rendering runs on CPU.

## 6. Acceptance criteria

- [ ] **S3-A1** CPU: `apply_edits` on SimRoom — a move changes one object's pose and nothing else;
      a remove deletes one object; a duplicate and an add get IDs `max + 1`, `max + 2`; the input
      program object and its file hash are unchanged.
- [ ] **S3-A2** CPU: given a wrong `base_program_sha`, an unknown ID, a `move` with both `to` and
      `by`, or an unknown field, the command fails with a message naming the problem and writes nothing.
- [ ] **S3-A3** CPU: applying the same file twice from the same source gives byte-identical
      `program_after.json`; applying it to its own output fails on the hash check.
- [ ] **S3-A4** CPU: `edit_splats` — the moved object's Gaussian centres equal the originals under
      the rigid transform to 1e-5; all other Gaussians are bit-identical; a move of an object with
      no Gaussians is an error.
- [ ] **S3-A5** CPU: `SceneAssets.from_program(program_after, splats_after)` followed by `compose`
      shows the object at the new pose in `rgb`, `depth` and `seg`, for one static and one dynamic object.
- [ ] **S3-A6** CPU: SimRoom move — `locality_psnr_db` minimum ≥ 40 dB `[estimate]`; `hole_fraction`
      and `residue_ratio` are present; a test edit that drags background Gaussians along fails the
      locality gate.
- [ ] **S3-A7** CPU: an object placed inside a wall is reported by `placement` with a positive
      overlap depth; a floating object is reported as unsupported; neither is moved by the stage.
- [ ] **S3-A8** CPU: a possible edit settles with penetration ≤ 2 cm, and `determinism` is true.
- [ ] **S3-A9** `make e2e-cpu` runs the SimRoom edit and passes.
- [ ] **S3-A10** Room: one `move` and one `remove` of real objects produce every output of §5.4
      from one command; `source_unchanged` is true; the locality gate passes or the failure is
      reported with the view that failed.
- [ ] **S3-A11** Room: critic AUROC over ≥ 20 pairs is reported overall and per class with its
      interval; remote outputs were downloaded and recomputed locally.
- [ ] **S3-A12** `docs/01` describes the edit file and the `edit` stage; `docs/03` lists the edit
      measurements; the glossary has the terms; an ADR records the format.

## 7. Build order

1. `EditFile`, `apply_edits`, `placement_report` and tests (S3-A1 … A3, A7). No rendering.
2. `edit_splats` and tests (S3-A4, A5).
3. The stage on SimRoom with the CPU renderer: clips, metrics, `compare.mp4` (S3-A6, A8, A9).
4. The command and the Kaggle stage config; room run (S3-A10).
5. Critic pairs (S3-A11); then the ADR for S3-R8.
6. Docs (S3-A12). P1 items after the exit.
7. After the v1.0 exit: planning in the edited world (S3-R9), a P0 of release v1.1.

Slices 1–3 need no GPU and no owner input. Slice 1 fixes the format S5 depends on.

## 8. Risks and open questions

| Risk or question | Response |
|---|---|
| Object-to-Gaussian assignment on real scenes is loose, so edits tear or leave ghosts | Measured by `locality_psnr_db` and `residue_ratio`. Choose the demo objects from those that pass; report the share of room objects that pass as a finding. Improving the assignment is outside this step. |
| The critic does not separate impossible edits (wrong-action AUROC is 0.58) | Expected for two of three classes (§5.6). The measurement is the deliverable; validity is carried by geometry. |
| Holes behind a moved object look bad in the video | Shown, with `hole_fraction` on screen in `compare.mp4`. Fill is planned for v2.0 (S8). |
| Colour that depends on view direction does not turn with a rotated object | Checked in `recon/gaussians.py`: `transformed` rotates centres and orientations and passes the colour coefficients through unchanged, so after a rotation the view-dependent part stays aligned to the world, not to the object. Record in `ops` when the splat has view-dependent colour and the edit rotates; rotating the coefficients is not in this step. |
| A removed object was holding something up | `settle` displacement reports what fell. No special handling. |
| The 40 dB threshold is arbitrary | Calibrate on SimRoom, where a clean edit is known, then fix by ADR with the room numbers beside it. |
| **Owner:** which room objects make the demo? | Default: the builder picks the two with the best locality from a scan of all objects. |

## 9. Calls made by the designer, and what is left to the builder

**Calls made**

- Edits change the saved splat, not the compositor. This keeps one render path for everything.
- Validation is strict, and impossible placements are reported, not refused: the critic test needs them.
- The schema of `scene_program.json` stays at v1; lineage goes in `meta`.
- The stage manifest stays at `artifacts/edit/<scene>/manifest.json` and indexes named edits, so
  the one-manifest-per-stage invariant holds.
- The critic threshold is P1 and follows the first measurement.
- Planning in the edited world (S3-R9) is specified here and counted in v1.1; fill of exposed
  areas is specified in S8 and counted in v2.0 (ADR-022).

**Awaiting the owner**

- Amendments (m), (n), (o) and (p) (ruling R2-fix, after the failed room run R2): height-aware orbit and drive
  grids, the CPU dry plan and the drivable demo pick, placeable critic objects with rotating tries. They change
  how clips are planned, not what passes: the orbit minimum, 20 valid pairs, 40 dB and 2 cm stand.

**Left to the builder**

- Camera paths for `orbit` and `drive`, clip length and resolution.
- The exact overlap and support computations.
- How added shapes are sampled, and the layout of `compare.mp4`.
- Whether `edit.py` lives in `proxy/` and `render/` as proposed, or in one module.
