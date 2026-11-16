# S4 — Own-place capture: implementation plan

- **Status:** proposed 2026-11-16, revised after review round 1 (slices 1–4 planned; slice 5 and later wait on the owner's clip). Built in its own git worktree on its own branch, created after S1 Task 2 is committed
- **Last updated:** 2026-11-16
- **Related:** `docs/specs/S4-phone-capture.md` (the binding spec), `docs/01-architecture.md` §6, `docs/05-prd.md` (FR-A1, FR-F1, FR-F2), `memory/DECISIONS.md` (ADR-020, ADR-025, ADR-027, ADR-028), `docs/superpowers/plans/2026-11-16-s1-audited-baseline.md` (format model, gate register)

**Spec:** `docs/specs/S4-phone-capture.md`. Where this plan and the spec disagree, the spec wins.
Where a design ruling below fills a hole in the spec or departs from its text, the task that
implements the ruling also amends the spec in the same commit (ruling 22), so the spec stays the
source of truth. Each task names the spec sections it implements; read those sections, not the
whole plan. Line references are to the spec as committed on 2026-11-16.

This plan covers build slices 1–4 of spec §8: scene-file plumbing and the registration gate,
pre-flight, lens handling, and a CPU rehearsal on a registered flat Insta360 clip. All of it runs
on CPU with synthetic fixtures, except the rehearsal, which reads one real clip from the shared
drive and runs nothing on a GPU. Slice 5 and later wait on the owner's clip (Task 6, a stub).
The work is done in a separate git worktree on its own branch, created after S1 Task 2 is
committed; conflicts with S1 in `src/world2/cli.py` are resolved at merge.

## Global Constraints

These bind every task. They are copied from the spec, `CLAUDE.md` and the owner's decisions.

- Specs are the source of truth. When code diverges from a doc, the doc changes in the same
  commit. Every doc keeps its header block (Status / Last updated / Related); an edited doc gets
  its `Last updated` bumped.
- Real data never goes in git: nothing under `data/`, `artifacts/`, `out/`. No image of the place
  in git: no frame, splat, render or thumbnail (ADR-025, S4-R9). Test clips and frames are
  generated inside `tmp_path`; nothing a test writes is committed.
- Nothing under `out/` is edited or deleted. Earlier result files stay as they are (ADR-016). (A
  stage's own output directory under `artifacts/<stage>/<scene>/` is not `out/` evidence; a stage
  may clear its own scratch subfolders there, as Task 3 does for `frames/distorted/`.)
- Gate thresholds in `docs/03-eval-plan.md` §2 and `configs/gates.yaml` do not change without an
  ADR. The S4 thresholds tagged `[estimate]` (pre-flight table, 0.5 px, 1.0 px, 0.9, 35 dB) are used
  exactly as the spec gives them; a test that cannot meet one is reported, not loosened.
- GPU stacks are imported lazily, behind backend protocols; every module keeps a CPU stand-in.
  The capture code in this plan uses only OpenCV (`cv2`) and `pycolmap`, both core dependencies
  that run on CPU. No test downloads anything or needs a network.
- `make check` (ruff check, ruff format --check, mypy, pytest on CPU) and `make e2e-cpu` pass
  before every commit. New behaviour gets a CPU test that fails before the change. Style: 120
  columns, type annotations on every function, `snake_case`. New tests stay fast: each new test
  module finishes in under 30 s on a laptop CPU; share generated clips through a module-scoped
  fixture.
- No existing scene file changes. The four scene files that exist today are
  `configs/scene/mipnerf360_garden.yaml`, `mipnerf360_room.yaml`, `playroom.yaml` and
  `simroom.yaml` (S4-A6). They must behave exactly as before; new keys get defaults that reproduce
  today's behaviour for kinds `simroom`, `fetched` and `dataset`. Adding a new scene file (Task 5)
  is allowed.
- `cameras.json` (OpenCV axes, `R` world→cam, `t`, `fx fy cx cy`, `w h`) stays the only pose format
  downstream code reads, and stays pinhole: no distortion term is ever written into it (§6.3).
  Quaternions are `wxyz`. The world frame is z-up with the floor at z = 0.
- Every stage writes `artifacts/<stage>/<scene>/manifest.json` and reads upstream artifacts only
  through `world2.kaggle.artifacts.find_input`.
- The shared capture registry (ADR-020) is append-only from world2's side: nothing on the drive is
  moved, renamed or deleted; world2 writes only its own `ingests.jsonl` through
  `sli_sources.record`.
- No paid GPU, no RunPod work, no spend (S4-R14 is P2 with no slice; ADR-027, ADR-028).
- Work in the S4 worktree and branch (see the scope paragraph). S1 owns
  `src/world2/eval/gates.py`, `src/world2/eval/acceptance_report.py`, `configs/gates.yaml`,
  `configs/evidence/`, `tests/test_gates.py`, `tests/test_acceptance_report.py`; do not edit them.
  In `src/world2/cli.py` and `Makefile` add only new, self-contained blocks (a new command, a new
  target) and do not reorder or reformat existing ones.
- Commits: stage files by name (never `git add -A` or `git add .`). `.claude/`, `skills-lock.json`
  and `.github/CODEOWNERS` stay untracked. Do not push. Subjects follow the history with a
  component prefix (`Capture:`, `Docs:`).
- The session log (`memory/SESSION_LOG.md`) is appended once at the end of the working session by
  the orchestrator, not by each task, except where a task says otherwise (Task 5).

## Design rulings (made by the planner; spec §10 leaves these to the builder or the spec conflicts)

Each ruling gives what, why, and the cost if it is wrong. Rulings marked **(spec amendment)** fill
a hole in the spec or depart from its text; the task named in ruling 22 amends the spec sentence.

1. **Pre-flight keys (spec amendment, line 225).** `capture.preflight` stays the scalar mode
   (`enforce | report`, §6.1 line 183). The thresholds go under a sibling key
   `capture.preflight_thresholds` in `configs/capture.yaml`, not under `preflight:` as line 225
   says, because one key cannot be both a string and a mapping. *Cost if wrong:* a key rename in
   one config file and one loader.
2. **Threshold merge.** `load_stage_config` merges a scene file's stage section shallowly, so a
   scene's partial `preflight_thresholds` replaces the whole base mapping. The pre-flight module
   therefore holds `DEFAULT_THRESHOLDS`, a mapping equal to the one in `configs/capture.yaml`, and
   merges the configured mapping over it key by key. A test asserts the YAML and the code defaults
   are equal, so they cannot drift. `load_stage_config` stays shallow (changing it would touch every
   stage). *Cost if wrong:* one duplicated table, guarded by a test.
3. **Defaults (spec amendment, line 181 for `undistort`).** `preflight: enforce` (§10 "a failed
   pre-flight stops the stage by default"); `undistort: auto` (§6.1 line 181 gives no default;
   `auto` is the only value that never ignores distortion silently, S4-R3);
   `min_registered_frac: 0.9`; `min_sharpness: 20.0`; `camera_model: SIMPLE_RADIAL`. All five are
   written in `configs/capture.yaml` and mirrored as code defaults. `max_side` keeps its code
   default 1024; the guide's 1,280 px (§5 line 92) is the value the scene file sets (§6.1 example),
   not the code default (spec amendment, line 92). *Cost if wrong:* one default value.
4. **Where the new checks apply (deviation from spec §6.4 line 253; spec amendment).** The spec
   applies the registration gate by kind (`video`, `photos`). This plan applies it only when COLMAP
   fits the poses: kinds `video` and `photos` with `pose_source: colmap` (the default). Supplied
   poses (`cameras_json`, `colmap_dir`) are not a registration and keep the earlier rule
   (`registered > 0`), as do kinds `simroom`, `fetched` and `dataset`. Task 1 amends the spec
   sentence to "the gate applies when COLMAP fits the poses; supplied poses keep the earlier rule"
   and records it in docs/01 §6.1. The three new checks have these scopes, stated here once:
   - **Registration gate:** kinds `video` and `photos` with `pose_source: colmap`.
   - **Pre-flight inside the stage:** the same scope as the gate. Spec §6.2 line 208 ties the stage
     check to "before COLMAP", which a supplied-pose run never reaches. A run outside the scope
     records `ctx.diagnostics["preflight"] = {"status": "not_checked", "reason": "<why>"}` (reason,
     e.g., "poses supplied by pose_source: cameras_json; pre-flight runs only before COLMAP") and the
     scalar metric `preflight_status: "not_checked"`, using the `not_checked` status of ruling 11.
     Kinds `simroom`, `fetched` and `dataset` record nothing (they never ingest a clip). Task 2
     amends spec line 208 to say this. The `capture-check` command does not depend on pose source:
     it checks any `video` or `photos` clip it is given.
   - **Lens steps 2–4:** kinds `video` and `photos` with `pose_source: colmap`; and
     `pose_source: colmap_dir` only when the supplied model carries a nonzero distortion term
     (§6.3 lines 247–248). Not for `cameras_json` (a `cameras.json` cannot carry distortion),
     `fetched`, `simroom`, or `dataset`. The `dataset` kind with the default `pose_source` does run
     COLMAP today (`stage_capture` sends every non-`simroom`, non-`fetched` kind through the same
     `pose_source` branch); it keeps today's behaviour exactly, with no gate and no lens step.
   This keeps every existing test and scene unchanged (S4-A6). *Cost if wrong:* a supplied-pose clip
   with few poses passes a gate the spec meant to apply; low, since supplied poses are not a phone
   path.
5. **Failure diagnostics in the manifest.** Today `run()` writes only `{"error": repr(e)}` on a
   failure and filters successful metrics to scalars, so the lists that §6.4 lines 255–257 require
   (model sizes, unregistered frame names) cannot reach the manifest. Add
   `StageContext.diagnostics: dict[str, Any]` (starts empty) and a `diagnostics` parameter to
   `write_manifest`; `run()` passes `ctx.diagnostics` on success and on failure, and the manifest
   gains a top-level `"diagnostics"` key only when it is non-empty (existing manifests keep their
   shape). *Cost if wrong:* a manifest field moves; docs/01 §6 is updated in the same commit.
6. **One exception type.** `CaptureRejected(RuntimeError)` in `world2.capture.settings` is raised by
   a failed pre-flight under `enforce`, a failed registration gate, and ignored distortion. Callers
   that catch `RuntimeError` keep working. `run_colmap` raises `ColmapNoModel(RuntimeError)` with
   today's message when COLMAP produces no model; the stage turns it into `registered_frac` 0 with
   full diagnostics. *Cost if wrong:* an exception rename.
7. **Registry record on rejection.** When the source is a capture ID, a rejected run first appends
   a `status: "failed"` record, then raises, so the registry shows the failed attempt as it does
   today for a clip with no frames. What the record's params carry depends on where the run
   stopped: a pre-flight rejection carries `preflight_status` and `preflight_failed` (the list of
   failed check names); a registration rejection carries the registration counts (Task 1); a lens
   rejection carries the registration counts plus `max_distortion_px` and `undistorted: false`
   (Task 3). A lens rejection under `pose_source: colmap_dir` carries no registration counts,
   because no gate runs there (ruling 4); only `max_distortion_px` and `undistorted: false`. A
   failure to write the record is logged and does not mask the rejection. *Cost if
   wrong:* one extra record per failed run.
8. **Pre-flight sampling.** Pre-flight predicts what `ingest` will keep: the same stride rule
   (`max(1, n // target_frames)`), the same Laplacian variance measured on the **full-resolution**
   grey frame (as `ingest` does), the same `min_sharpness`. At most 240 frames are decoded (skipped
   frames use `cap.grab()`, not `read()`); when the stride rule would sample more than 240, sample
   240 evenly and scale the kept count by the sampled share. Every other check runs on frames shrunk
   to 640 px on the long side (frames already narrower stay as they are). For `photos`, the frame
   count is the number of readable images (`ingest` does not blur-filter photos); sharpness is still
   reported. *Cost if wrong:* the frame count check disagrees with the real ingest by a few frames.
9. **Feature matcher and pair tests** (§10 line 479). OpenCV SIFT (≤ 2000 features per frame),
   brute-force L2 with Lowe ratio 0.75. A neighbour pair **links** when it has at least 30 ratio-test
   matches. **Feature shift** of a pair: the median over matches of the pixel displacement divided
   by image width. A linked pair is **explained by a pure rotation** when the homography RANSAC
   inliers are at least 0.9 of the fundamental-matrix RANSAC inliers. Both RANSAC thresholds are
   `1.0 × width / 640` px, where `width` is the width of the frame the check runs on (0.5 px on a
   320 px test frame, 1.0 px on a 640 px frame). **Loop**: any of the first 3 kept frames links to
   any of the last 3. These internal constants are named module constants, not config, and are
   documented in docs/01. The builder may retune these internal constants, and the synthetic walk's
   radius (Task 2), when the synthetic tests demand it, never the §6.2 table thresholds, and reports
   the final values in the commit message and docs/01. *Cost if wrong:* a check misjudges.
10. **Exposure.** A pixel is clipped when its grey value is ≤ 5 or ≥ 250 on the 640 px frame; a frame
    counts when more than 10 % of its pixels are clipped. *Cost if wrong:* the warn fires early or
    late; it never fails a run.
11. **Pre-flight statuses.** Each check ends `pass`, `warn`, `fail` or `not_checked` (a check that
    cannot be computed, e.g. duration for a photo folder, or overlap when fewer than 2 frames
    decode). Overall: `fail` if any check fails, else `warn` if any warns, else `pass`. An overall
    `not_checked` appears only in the stage's diagnostics, when the stage does not run pre-flight
    at all (ruling 4). The report
    also lists, under `not_checked`, the three things §6.2 line 226 says are not detected. Pre-flight
    never raises on a bad file; it reports `fail`. *Cost if wrong:* a status rename.
12. **Synthetic test clip.** Splat-rendered SimRoom frames are too slow on CPU (0.15–0.5 s per frame),
    too soft (Laplacian variance about 9–33, near the default `min_sharpness` of 20) and too
    featureless (5–14 SIFT keypoints per 128 × 96 frame) to drive the overlap and parallax checks,
    so "a SimRoom clip" in S4-A1 (line 380) is built by a new CPU helper that ray-casts the SimRoom
    program geometry (room box plus the oriented object boxes from `simroom_program()`) with a seeded,
    high-frequency procedural texture. It is analytic, fast, sharp, feature-rich and has true
    parallax. *Cost if wrong:* A1 would be shown on geometry, not on splat renders; the geometry and
    cameras are SimRoom's.
13. **Lens figure.** `max_distortion_px` is evaluated at working resolution (the ingested frame
    size) on every border pixel plus an interior grid with an 8 px step: for each distorted pixel
    `p`, `q = K_pinhole · cam_from_img(p)` with the same focal lengths and principal point;
    the figure is `max |p − q|`. Model maths uses `pycolmap.Camera` (`cam_from_img` takes and
    returns `(m, 2)` arrays; `img_from_cam` takes `(m, 3)` points), so every COLMAP model is covered
    by one code path (§10 line 478: the undistortion call). *Cost if wrong:* the figure differs
    from a full-image maximum by under a pixel.
14. **Undistortion and crop.** Keep the focal lengths. The valid rectangle is the largest
    axis-aligned rectangle inside the undistorted image of the source border (left = ceil of the max
    x over the left edge, right = floor of the min x over the right edge, likewise top and bottom),
    so only valid pixels remain (§6.3 step 3). The new principal point is the old one minus the
    crop offset. Build the map with `img_from_cam` and resample with `cv2.remap` (bilinear,
    `BORDER_CONSTANT`). Record `valid_area_frac` = new area ÷ old area, and `crop_unsuitable: true`
    when it is below 2/3 (§9 line 438, ADR-025: more than a third lost); that flag is recorded and
    reported, never a failure. Also record `source_used_frac`, the share of the source frame's area
    the output samples (the output rectangle's border sent through the lens model, clipped to the
    source frame, by shoelace area), and set `crop_unsuitable` when
    `min(valid_area_frac, source_used_frac)` is below 2/3, so a strong barrel that keeps the whole
    output frame but loses the source's outer field is flagged too (amended in review, 2026-11-16).
    One shared camera only (the stage uses `single_camera=True`); several
    distinct distorted cameras fail with a clear message. *Cost if wrong:* a slightly smaller crop
    than optimal.
15. **Frame files after undistortion.** The ingested frames move to `frames/distorted/`; the
    undistorted frames are written to `frames/images/` under the same names, so every later stage
    reads them without change (§6.3 step 3). `cameras.json` and `colmap/cameras.json` get the new
    intrinsics and size; `points.npz` is unchanged (undistortion moves no 3D point). At its start,
    before ingest, the stage removes `frames/distorted/` if it exists, so a re-run never mixes two
    runs' frames; this is the stage's own output directory, not `out/` evidence. *Cost if wrong:*
    disk space for one extra copy of the frames.
16. **Intrinsics read per model.** `read_pycolmap_reconstruction` (`src/world2/capture/
    sparse_model.py`) today reads `params[0..3]` as `fx, fy, cx, cy` for any model whose name lacks
    `SIMPLE`. That is wrong for `RADIAL` and `RADIAL_FISHEYE` (parameters `f, cx, cy, k1, k2`);
    `SIMPLE_RADIAL_FISHEYE` (has `SIMPLE`), `OPENCV`, `OPENCV_FISHEYE` and `FULL_OPENCV` (start with
    `fx, fy, cx, cy`) are read correctly today. Read `focal_length_x`, `focal_length_y`,
    `principal_point_x`, `principal_point_y` from the `pycolmap.Camera` instead (`[verify]` the
    attribute names on the installed pycolmap 4.2.1), and carry the model name and full parameter
    list on `SparseModel`. *Cost if wrong:* none for the existing `SIMPLE_RADIAL` and `PINHOLE`
    paths, which give the same numbers.
17. **Gate register entries deferred.** The five `S4.*` entries (§6.5 lines 268–270) are added in
    slice 6, with their `docs/03` rows, not now: `configs/gates.yaml` is compared with `docs/03` §2
    in both directions by S1, and S1 owns that file. *Cost if wrong:* none; the entries are
    `binding: false` and have no evidence before the team capture.
18. **Registry support for phone clips deferred.** §9 line 446 leaves it to slice 1; the `path`
    route covers slice 5 (ADR-027), so slice 1 does not extend `scan`. *Cost if wrong:* the clip is
    named by path rather than ID until a later change.
19. **Runbook early.** `docs/runbooks/phone-capture.md` is written now (Task 4) because the owner
    records from it (ADR-027). S4-A12 as a whole still waits on slice 7.
20. **Lens test reference.** S4-A2 compares the undistorted frame with the straight render
    cropped to the same valid rectangle: with the focal length kept, that crop is exactly the
    pinhole render at the new intrinsics, so no second render is needed.
21. **`capture-check` exit codes.** 0 for `pass` or `warn`, 1 for `fail` (§6.2 line 207). Exit 2
    for a scene whose kind is not `video` or `photos` is this plan's choice (the spec does not say),
    so a wrong scene is not mistaken for a failed clip. *Cost if wrong:* one exit code.
22. **Spec amendments, and who makes them.** Each lands in the same commit as the code it
    describes, keeps the spec's header block and bumps its `Last updated`:
    - Task 1: §6.4 lines 253–254 (ruling 4: the gate applies when COLMAP fits the poses; supplied
      poses keep the earlier rule); §5 line 92 and §6.1 (ruling 3: 1,280 px is the scene file's
      `max_side`; the code default stays 1024); §9 line 448 (the `.gitignore` patterns now cover
      `.MP4`, `.avi`, `.mkv`).
    - Task 2: §6.2 line 225 (ruling 1: thresholds under `preflight_thresholds`); §6.2 line 208
      (ruling 4: the sentence "The capture stage runs the same checks first." gains "when COLMAP
      fits the poses (kind `video` or `photos` with `pose_source: colmap`); a run with supplied
      poses never reaches COLMAP and records pre-flight as not checked").
    - Task 3: §6.1 line 181 (ruling 3: `undistort` defaults to `auto`).
    *Cost if wrong:* a sentence in the spec to revert.
23. **Order inside `stage_capture` for COLMAP-fitted poses** (kinds `video` and `photos` with
    `pose_source: colmap`). At the start: source resolution → clear `frames/distorted/` (Task 3,
    ruling 15) → pre-flight (Task 2) → ingest. Then: COLMAP → registration report → if the gate
    failed: write the failed registry record (registration counts, no lens fields) and raise → lens
    step (Task 3) → the success registry record (registration counts plus lens fields). For
    `pose_source: colmap_dir` the lens step (only with a nonzero distortion term) runs after the
    model is read and saved, with no gate before it. The lens step never runs for the `dataset`
    kind (ruling 4). Kinds and pose sources outside ruling 4 keep today's order. *Cost if wrong:* a
    reordering inside one function.

---

### Task 1: Scene-file plumbing and the registration gate

**Spec sections:** §6.1 (scene keys), §6.4 (registration gate), §2 (lens row: model and params are
dropped today), §9 lines 446 and 448. Requirements S4-R4, S4-R5 (plumbing part). **Acceptance
criteria covered:** S4-A4.

**Files**

- Create `src/world2/capture/settings.py`.
- Create `src/world2/capture/registration.py`.
- Modify `src/world2/capture/colmap.py` (`run_colmap`, `ColmapNoModel`, `colmap_info.json`).
- Modify `src/world2/capture/sparse_model.py` (`SparseModel` fields, intrinsics per model).
- Modify `src/world2/stages.py` (`StageContext`, `stage_capture`, `run`).
- Modify `src/world2/kaggle/artifacts.py` (`write_manifest` gains `diagnostics`).
- Modify `configs/capture.yaml` (new keys with their defaults).
- Modify `.gitignore`: add `*.MP4`, `*.avi`, `*.mkv` beside the existing `*.mp4`, `*.mov`, `*.MOV`,
  `*.insv`.
- Modify `docs/01-architecture.md` §6 (manifest `diagnostics` key) and §6.1 (registration gate).
- Modify `docs/specs/S4-phone-capture.md`: the amendments ruling 22 assigns to Task 1.
- Create `tests/test_capture_registration.py`.
- `tests/test_sli_sources.py` is not changed by this task.

**What `settings.py` provides** (names are binding; later tasks rely on them)

- `CaptureRejected(RuntimeError)`.
- `CaptureSettings`, a frozen dataclass: `min_sharpness: float = 20.0`, `camera_model: str =
  "SIMPLE_RADIAL"`, `undistort: Literal["auto"] | bool = "auto"`, `min_registered_frac: float = 0.9`,
  `preflight: Literal["enforce", "report"] = "enforce"`, `preflight_thresholds: dict[str, Any] =
  field(default_factory=dict)` (the scene's partial mapping), `matcher: str = "exhaustive"`,
  `target_frames: int = 120`, `max_side: int = 1024`. The last three keep today's defaults in
  `stage_capture`.
- `capture_settings(cfg: dict[str, Any]) -> CaptureSettings`: reads `cfg["source"]` for
  `min_sharpness`, `camera_model`, `undistort`, `matcher`, `target_frames`, `max_side`, and the top
  level of `cfg` for `min_registered_frac`, `preflight`, `preflight_thresholds` (the layout of §6.1).
  YAML gives `undistort` as the string `auto` or a bool; the strings `"true"`/`"false"` are
  accepted too. An unknown value raises `ValueError` naming the key and the allowed values: `preflight`
  outside `enforce | report`; `undistort` outside `auto | true | false`; `camera_model` outside
  `SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV, SIMPLE_RADIAL_FISHEYE,
  RADIAL_FISHEYE, OPENCV_FISHEYE`; `min_registered_frac` outside `[0, 1]`; `matcher` outside
  `exhaustive | sequential`.

**What `registration.py` provides**

- `registration_report(ingested: list[str], registered: list[str], model_sizes: list[int],
  mean_reproj_error: float | None, min_registered_frac: float) -> dict[str, Any]` with keys
  `registered_frac` (len(registered) ÷ len(ingested); 0.0 when nothing was ingested),
  `n_ingested`, `n_registered`, `n_models` (= len(model_sizes)), `model_sizes` (largest first),
  `unregistered` (ingested names not in `registered`, sorted), `mean_reproj_error`,
  `min_registered_frac`, `passed` (`registered_frac >= min_registered_frac`; exactly 0.9 passes).
- Sources of the two name lists (binding):
  - `ingested` is `meta["names"]` as returned by `ingest` (`src/world2/capture/ingest.py`, the
    `meta["names"] = written` line): frame stems such as `"00000"`, no extension.
  - `registered` is the set of image names in the sparse model, i.e. the camera names of the
    returned `SparseModel.cameras` (`read_pycolmap_reconstruction` names each camera by
    `Path(img.name).stem`, so both lists are stems).
  - Do not use `SparseModel.n_images` as the ingested count: it is `len(rec.images)` of the
    reconstruction (`sparse_model.py` line 59, the `return SparseModel(...)` line), not the number
    of frames ingest wrote.
- `lost_stretches(unregistered: list[str]) -> list[str]`: contiguous runs of numeric frame names
  as `"00003–00007"` or a single name, in order. The failure message lists these so the operator
  sees which stretch of the walk was lost (§6.4 line 257).
- `rejection_message(report) -> str`: one message that carries the fraction printed to two
  decimals (a formatting choice of this plan), the threshold, the number of models, the lost
  stretches, and, in this order, the three suggestions of §6.4 lines 259–260: `matcher:
  exhaustive`, a higher `target_frames`, the spare take. No automatic retry anywhere.

**Changes to existing code**

- `run_colmap`: raise `ColmapNoModel(RuntimeError)` (message unchanged: "COLMAP registered no
  images") when `incremental_mapping` returns no model. Add `model_sizes` (every model's
  `num_reg_images()`, largest first), `mean_reproj_error` (of the largest model;
  `compute_mean_reprojection_error()` `[verify]` on pycolmap 4.2.1), `camera_model` and `params`
  (the largest model's single camera) to `colmap_info.json` and to the returned `SparseModel`.
  Keep the existing `colmap_info.json` keys. Accept a `camera_model` argument (it already has one,
  default `"SIMPLE_RADIAL"`).
- `SparseModel` gains, with defaults so every existing constructor call still works:
  `camera_model: str = "PINHOLE"`, `camera_params: list[float] = field(default_factory=list)`,
  `model_sizes: list[int] = field(default_factory=list)`, `mean_reproj_error: float | None = None`.
  `save()` is unchanged (it writes pinhole `cameras.json` and `points.npz` only).
- `read_pycolmap_reconstruction`: fill the new fields; read intrinsics per ruling 16 through a
  small helper `intrinsics_from_camera(cam: pycolmap.Camera) -> tuple[float, float, float, float]`
  so the reading can be tested on a camera alone.
- `StageContext.diagnostics` and `write_manifest(..., diagnostics=None)` per ruling 5; `run()`
  passes `ctx.diagnostics` in both the success and the failure call.
- `stage_capture`: build `CaptureSettings` once at the top; pass `min_sharpness` to `ingest` for
  video (`ingest` already accepts it) and `camera_model` to `run_colmap`. For kinds
  `video`/`photos` with `pose_source: colmap`, follow the order of ruling 23 (Task 3 later inserts
  the lens step at the marked point):
  1. run COLMAP (a `ColmapNoModel` gives `registered=[]`, `model_sizes=[]`);
  2. compute `registration_report`, store it as `ctx.diagnostics["registration"]`, put
     `registered_frac`, `n_models` and `mean_reproj_error` (when not None) into the scalar metrics;
  3. if the gate failed: when a capture ID was used, write the failed registry record (ruling 7;
     params gain `registered_frac`, `n_models`, `model_sizes`, `unregistered`,
     `mean_reproj_error`, `min_sharpness`, `camera_model`; no lens fields), then raise
     `CaptureRejected(rejection_message(report))`;
  4. (Task 3: lens step here);
  5. the success registry record, with the same registration params; its status rule stays as
     today.
  Other kinds and pose sources are untouched (ruling 4).
- `configs/capture.yaml`: add, with comments, `min_registered_frac: 0.9`, `preflight: enforce` and,
  under `source:`, nothing (the `source` mapping is replaced whole by a scene file, so its new keys
  default in code; say so in a comment). `preflight_thresholds` is added by Task 2.

**Docs**

- `docs/01-architecture.md`: §6 states that a manifest may carry `diagnostics` (lists and nested
  values that `metrics` cannot hold), written on success and on failure. §6.1 states the
  registration gate: definition of `registered_frac` and its two name lists, the 0.9 default and
  the scene key, that it applies when COLMAP fits the poses (supplied poses keep the earlier rule;
  ruling 4), the order of ruling 23, what the manifest and the registry record carry, the message.
  Update the header's Last updated.
- `docs/specs/S4-phone-capture.md`: the Task 1 amendments of ruling 22, header kept, `Last updated`
  bumped.

**Tests** (`tests/test_capture_registration.py`; CPU, no network; COLMAP is replaced by a fake)

- Fake COLMAP: monkeypatch `world2.capture.colmap.run_colmap` (the stage imports it inside the
  function, so patching the module attribute works) with a function that writes
  `out_dir/cameras.json` and `out_dir/points.npz` through `SparseModel.save` for a chosen subset of
  the frames in `images_dir`, sets `camera_model="PINHOLE"` and pinhole params (so Task 3's lens
  step later finds no distortion), `model_sizes`, `mean_reproj_error`, and writes a
  `colmap_info.json`.
- Pre-flight in these tests: Task 2 adds pre-flight under the `enforce` default, and a small fixture
  clip fails its frame count. So every stage-level test in this module that runs with
  `pose_source: colmap` sets `preflight: report` in its cfg now (`capture_settings` already accepts
  the key), unless the test is about enforcement (none here is). Runs with supplied poses need
  nothing: the stage runs no pre-flight for them (ruling 4).
- Source: kind `photos`, a `tmp_path` folder of 10 small random-noise JPEGs, `pose_source` default,
  `preflight: report`.
- Registry fixtures: `tests/test_sli_sources.py` keeps its `data_root` fixture, `_clip_source`
  helper and `CAM01` constant module-local, and `_clip_source` hard-codes `pose_source:
  cameras_json`. Copy what is needed (a fake data root in `tmp_path` with `SLI_DATA_ROOT`
  monkeypatched, a registered clip, the source mapping) into `tests/test_capture_registration.py`
  and set `pose_source: colmap` there. Leave `tests/test_sli_sources.py` unchanged.
- `test_registration_below_threshold_fails_with_diagnostics` (S4-A4): 8 of 10 registered, models
  `[8, 2]`. Call `world2.stages.run("capture", ...)` so the manifest path is exercised; it raises
  `CaptureRejected`; `manifest.json` has status `failed`, and `diagnostics.registration` holds
  `registered_frac == 0.8`, `model_sizes == [8, 2]`, `n_models == 2`, the two lost frame names and
  the mean reprojection error; the message names the lost stretch and the three suggestions in order.
- `test_registration_at_95_percent_passes` (S4-A4): 19 of 20 registered; status `done`;
  `metrics.registered_frac == 0.95`; `diagnostics.registration.unregistered` has one name.
- `test_registry_record_carries_registration_counts` (S4-A4, registry half): a capture ID source on
  the copied fake data root (a 10-frame `mp4v` clip of random noise, `target_frames: 10`,
  `min_sharpness: 0`, `pose_source: colmap`, `preflight: report`), fake COLMAP at 8/10: one record with status `failed`
  and params carrying `registered_frac`, `model_sizes`, `unregistered`; a second run at 10/10 gives
  status `ok`.
- `test_no_model_counts_as_zero` (the photos source above, `preflight: report`): the fake raises
  `ColmapNoModel`; the stage fails with
  `registered_frac == 0.0`, `n_models == 0`, all frames listed as unregistered.
- `test_gate_skips_supplied_poses_and_other_kinds`: `pose_source: cameras_json` with fewer cameras
  than frames finishes `done` (today's behaviour; no `preflight` key needed, ruling 4);
  `make_simroom`-backed kind `simroom` is untouched (one existing test path suffices).
- `test_capture_settings_defaults_and_validation`: defaults equal the values above; two default
  instances do not share one `preflight_thresholds` dict; each bad value raises `ValueError` naming
  its key; `undistort` accepts `auto`, `True`, `False`, `"true"`, `"false"`.
- `test_min_sharpness_and_camera_model_reach_their_callees`: with a spy on `ingest` and on the fake
  `run_colmap`, a cfg with `min_sharpness: 55.0`, `camera_model: OPENCV` and `preflight: report`
  (a kind `video` clip, so `ingest` receives `min_sharpness`) delivers both values. The fake returns
  a pinhole model, so no lens step interferes once Task 3 lands.
- `test_read_reconstruction_intrinsics_per_model`: primary route: build a `pycolmap.Camera` for
  `SIMPLE_RADIAL`, `RADIAL`, `RADIAL_FISHEYE` and `OPENCV` and pass it to
  `intrinsics_from_camera`; `fx, fy, cx, cy` match the constructed values. A small in-memory
  `pycolmap.Reconstruction` through `read_pycolmap_reconstruction` is optional, to check that
  `camera_model`/`camera_params` are carried.
- `test_manifest_diagnostics_written_only_when_present`: `write_manifest` without diagnostics has
  no `diagnostics` key.
- Run `make check` and `make e2e-cpu`.

**Interfaces given to later tasks:** `CaptureSettings`, `capture_settings`, `CaptureRejected`,
`StageContext.diagnostics`, `SparseModel.camera_model`/`camera_params`, `ColmapNoModel`, the
stage order of ruling 23 with its marked lens point.

**Out of scope for this task:** pre-flight; undistortion and `max_distortion_px` (Task 3); extending
the registry `scan` to phone clips (ruling 18); gate register entries (ruling 17); any retry.

---

### Task 2: Synthetic clip helper, pre-flight module, `capture-check` command and stage hook

**Spec sections:** §6.2 (the whole section and its table), §6.1 (`preflight` key), §5 (what the
checks stand for), §10 lines 479 and 481. Requirement S4-R2. **Acceptance criteria covered:** S4-A1.

**Files**

- Create `src/world2/capture/synthetic_clip.py` (ruling 12).
- Create `src/world2/capture/source.py` (source resolution shared by the stage and the command).
- Create `src/world2/capture/preflight.py`.
- Modify `src/world2/stages.py` (`stage_capture` uses `source.py` and runs pre-flight).
- Modify `src/world2/cli.py`: add the new command `capture-check` as one self-contained block; do
  not reorder or reformat existing commands (S1 also edits this file; conflicts resolve at merge).
- Modify `configs/capture.yaml` (add `preflight_thresholds`).
- `tests/test_sli_sources.py` is not changed by this task or any other. Its runs that reach ingest
  use `pose_source: cameras_json` (`_clip_source`), so the stage runs no pre-flight for them
  (ruling 4). Its runs without `pose_source` fail in source resolution (missing `SLI_DATA_ROOT`,
  both `capture` and `path`, an `.insv` ID), which comes before pre-flight (ruling 23).
- Create `tests/test_preflight.py`.
- Modify `docs/01-architecture.md` §6.1 (pre-flight), `memory/GLOSSARY.md` ("Pre-flight check": built,
  with the command), `CLAUDE.md` "Dev commands" (one line for `capture-check`).
- Modify `docs/specs/S4-phone-capture.md` §6.2 line 225 (ruling 22: thresholds live under
  `preflight_thresholds`) and §6.2 line 208 (ruling 22: the stage runs pre-flight when COLMAP fits
  the poses; supplied-pose runs record it as not checked), header kept, `Last updated` bumped.

**`synthetic_clip.py`** (CPU, numpy and cv2 only)

- `render_frame(program, cam, texture_seed) -> np.ndarray` (H × W × 3 uint8, BGR): one ray per pixel
  through `Camera` intrinsics and pose; intersect the room box from inside and every object's
  oriented box (pose and `BoxShape.size` from `simroom_program()`); colour the nearest hit with a
  seeded procedural texture of blocky value noise at two scales (about 0.05 m and 0.2 m cells,
  in the hit face's own two coordinates) plus a per-face base tint. Vectorised; a 320 × 240 frame
  in well under 0.1 s.
- `write_clip(path, frames, fps)`: an `mp4v` file through `cv2.VideoWriter`.
- Trajectories, all with `Camera.look_at` and `fov_x_deg` 70. The numbers here are fixture values
  chosen by this plan, not spec values:
  - `walk_loop(n)`: a closed ellipse inside the room at 1.4 m eye height, looking inward at the room
    centre, the last pose equal to the first (translation, so parallax); the ellipse radius may be
    retuned (ruling 9);
  - `turn_only(n)`: a fixed eye at the room centre, yaw through 360°.
- Clip builders used by the tests (fixture values; frames 320 × 240 unless stated): walk loop (160
  frames at 2 fps, so 80 s long and 160 sampled frames: both above the format warn limit of 60 s and
  the frame-count warn limit of 150, so neither warning fires); a blurred copy (same frames through
  a Gaussian blur strong enough that most frames fall below `min_sharpness` 20; choose sigma by
  measurement); turn-only (160 frames at 2 fps); a 2:1 file (320 × 160, any content). All written
  in `tmp_path`.

**`source.py`**

- `resolve_capture_source(src: dict[str, Any]) -> tuple[Path, Path | None]` returns the source path
  and the registry root (None for a `path` source). Move, unchanged in behaviour and messages, the
  logic now in `stage_capture` lines 114–137 (from `capture_id = src.get("capture")` to the
  `sli_sources.check(..., full=True)` call): `capture` and `path` together are refused; a capture ID
  needs `SLI_DATA_ROOT` set to a directory; an ID must resolve to `.mp4` (the `.insv` message stays);
  the file is hashed with `sli_sources.check(..., full=True)` before anything is written. Existing
  tests in `tests/test_sli_sources.py` must pass unchanged.

**`preflight.py`**

- `DEFAULT_THRESHOLDS` (equal to `configs/capture.yaml` `preflight_thresholds`, ruling 2), from the
  table at §6.2 lines 211–220:
  - `format`: `warn_min_duration_s: 60`; fail when the file does not open or its suffix is `.insv`
    (case-insensitive);
  - `projection`: `fail_aspect: 2.0`, `fail_tolerance: 0.02` (fail when |w ÷ h − 2| ≤ 0.02 × 2;
    this comparison is **inclusive**, because the spec says "within 2 %");
  - `frame_count`: `warn_below: 150`, `fail_below: 80`;
  - `sharpness`: `warn_share_above: 0.20`, `fail_share_above: 0.40` (share of sampled frames below
    `min_sharpness`);
  - `exposure`: `clipped_pixel_share: 0.10`, `warn_share_above: 0.20`;
  - `overlap`: `warn_median_shift_above: 0.25`, `fail_unlinked_share_above: 0.10`;
  - `parallax`: `warn_rotation_share_above: 0.50`, `fail_rotation_share_above: 0.80`;
  - `loop`: warn when no match.
  All comparisons other than the projection one are **strict**, as the table words them ("under",
  "over").
- `run_preflight(source: Path, kind: str, settings: CaptureSettings) -> dict[str, Any]`: CPU only;
  at most 240 frames decoded (ruling 8); returns the report below; never raises on a bad input
  (ruling 11). The thresholds are `DEFAULT_THRESHOLDS` merged key by key with
  `settings.preflight_thresholds`. Pair tests follow ruling 9, with RANSAC thresholds of
  `1.0 × width / 640` px.
- Report (`preflight.json`, schema `world2.preflight/1`): `schema`, `source` (file name only, no
  absolute path), `kind`, `status` (`pass | warn | fail`), `seconds`, `checks` (a list; each entry
  `name`, `status`, `value`, `threshold`, `sentence`), `not_checked` (the three sentences for moving
  people, mirrors and something moved mid-capture, §6.2 lines 226–227). Check order: format,
  projection, frame_count, sharpness, exposure, overlap, parallax, loop. When format fails, the
  others are `not_checked`. When projection fails, the sentence is exactly "equirectangular 360
  footage is not supported"; when parallax fails, it is "the camera turns but does not travel"
  (§6.2 table). Other sentences are the builder's (§10 line 481): one plain sentence each, naming
  the measured value and what to do (the guide's advice in §5).
- `write_preflight(report, path)`: writes JSON.

**Command** — `uv run world2 capture-check --scene <name> [--out out/preflight] [--configs PATH]`:
`--configs` is a visible option whose default is `configs_dir()` (`src/world2/common/paths.py`);
the command passes it to `load_stage_config("capture", scene, configs_root=...)`
(`src/world2/stages.py`, `load_stage_config` already takes `configs_root`). Then it builds
`CaptureSettings`, resolves the source with `resolve_capture_source`, runs pre-flight, writes
`<out>/<scene>/preflight.json`, prints the overall status and one line per check, and exits per
ruling 21: 0 for `pass` or `warn`, 1 for `fail`, 2 with a message saying pre-flight applies to
video and photo captures only when the kind is not `video` or `photos`. The command ignores
`pose_source`: it checks any `video` or `photos` clip it is given (ruling 4).

**Stage hook** — in `stage_capture`, for kinds `video` and `photos` with `pose_source: colmap`
(the scope of ruling 4), after source resolution and before `ingest` (so before COLMAP, §6.2
line 208; Task 3 later clears `frames/distorted/` just before this point, ruling 23): run
pre-flight, write `artifacts/capture/<scene>/preflight.json`, add `preflight_status` to the metrics
and the report to `ctx.diagnostics["preflight"]`. Under `enforce` a `fail` first writes the failed
registry record when a capture ID was used (ruling 7: params carry `preflight_status` and
`preflight_failed`, the list of failed check names), then raises `CaptureRejected` naming the failed
checks; under `report` the stage continues. For kinds `video` and `photos` with supplied poses
(`cameras_json`, `colmap_dir`), the stage runs no pre-flight, writes no `preflight.json`, and
records `ctx.diagnostics["preflight"] = {"status": "not_checked", "reason": ...}` plus the metric
`preflight_status: "not_checked"` (ruling 4).

**Docs** — docs/01 §6.1: the command and its options, the stage hook and its scope (ruling 4), the
modes, the report schema,
the thresholds key (ruling 1), the inclusive projection comparison and the internal constants with
their final values (ruling 9). Glossary, CLAUDE.md and the spec amendment as listed.

**Tests** (`tests/test_preflight.py`; clips generated once per module in `tmp_path_factory`)

- `test_walk_loop_passes` (S4-A1): overall `pass` (a `warn` fails the test only if it names a check
  other than loop or exposure; record which in the assertion message), `preflight.json` written, the
  call takes under 120 s.
- `test_blurred_copy_fails_on_sharpness` (S4-A1): `fail`, the sharpness check is `fail`, and
  `preflight.json` is written.
- `test_two_to_one_fails_naming_360` (S4-A1): `fail`; the projection check's sentence contains
  "equirectangular 360 footage is not supported"; `preflight.json` is written.
- `test_turn_only_warns_or_fails_on_parallax` (S4-A1): the parallax check is `warn` or `fail`;
  `preflight.json` is written.
- `test_each_run_under_two_minutes` (S4-A1): assert `seconds < 120` for all four runs (can share
  results with the tests above).
- `test_insv_and_unreadable_fail_on_format`; `test_report_lists_not_checked_items`.
- `test_projection_tolerance_is_inclusive`: an aspect of exactly 2 × 1.02 fails projection; the
  frame-count limit is strict (exactly 150 kept frames does not warn).
- `test_scene_threshold_override_merges_key_by_key`: a partial `preflight_thresholds` changes one
  value and keeps the rest.
- `test_default_thresholds_match_config`: `DEFAULT_THRESHOLDS` equals the YAML mapping.
- `test_capture_check_exit_codes`: through `typer.testing.CliRunner`, passing `--configs <tmp_path
  configs root>` with a `capture.yaml` and scene files whose `capture.source.path` names a
  generated clip: 0 on the walk loop, 1 on the 2:1 file, 2 on kind `simroom`.
- `test_stage_enforce_stops_before_ingest` and `test_stage_report_continues`: kind `video`,
  `path` = the 2:1 clip, `pose_source` default (`colmap`); `enforce` raises `CaptureRejected` and
  `frames/` does not exist; `report` finishes ingest and records `preflight_status: fail`. The
  `report` run reaches COLMAP, so replace `world2.capture.colmap.run_colmap` with a fake that
  registers every frame with a pinhole model. Build it in this module as Task 1 describes: a
  function that writes `out_dir/cameras.json`, `out_dir/points.npz` through `SparseModel.save` and a
  `colmap_info.json`.
- `test_supplied_poses_skip_preflight`: kind `video`, `path` = a tiny clip (4 frames, 32 × 24,
  random noise), `pose_source: cameras_json` with a matching `cameras.json` written in `tmp_path`,
  no `preflight` key (so the `enforce` default): the stage finishes `done`, writes no
  `preflight.json`, and records `diagnostics.preflight.status == "not_checked"` with a reason and
  `metrics.preflight_status == "not_checked"`.
- `test_preflight_rejection_registry_record`: a capture ID source whose clip fails pre-flight under
  `enforce`. The registry fixtures in `tests/test_sli_sources.py` (`data_root`, `_clip_source`,
  `CAM01`) are module-local, and `_clip_source` hard-codes `pose_source: cameras_json`. Copy what is
  needed into `tests/test_preflight.py`: a fake data root in `tmp_path` with `SLI_DATA_ROOT`
  monkeypatched, the clip registered with `sli_sources.scan`, and the source mapping. Set
  `pose_source: colmap` there, so pre-flight runs (ruling 4), and leave `tests/test_sli_sources.py`
  unchanged. Expect one failed record whose params
  carry `preflight_status: "fail"` and `preflight_failed` listing the failed checks.
- Run `make check` and `make e2e-cpu`.

**Interfaces given to later tasks:** `run_preflight`, `resolve_capture_source`,
`synthetic_clip.render_frame` and the trajectories, the `capture-check` command.

**Out of scope for this task:** lens handling; routing 2:1 files to a 360 path (S6, §6.2 line 222);
detection of people, mirrors or moved objects; GPU work of any kind.

---

### Task 3: Lens handling, and the scene-file keys end to end

**Spec sections:** §6.3 (steps 1–5 and lines 247–248), §6.1, §9 line 438, §10 line 478.
Requirements S4-R3, S4-R5. **Acceptance criteria covered:** S4-A2, S4-A3, S4-A5, S4-A6.

**Takes from earlier tasks:** `CaptureSettings` and `CaptureRejected` (Task 1),
`SparseModel.camera_model`/`camera_params` (Task 1), `StageContext.diagnostics` (Task 1), the stage
order of ruling 23 with its marked lens point (Task 1), `run_preflight` (Task 2).

**Files**

- Create `src/world2/capture/lens.py`.
- Modify `src/world2/stages.py` (`stage_capture` runs the lens steps at the point ruling 23 marks,
  and clears `frames/distorted/` at its start).
- Modify `configs/capture.yaml` (comment the lens keys and their defaults; the values default in code
  because `source` is replaced whole by a scene file).
- Create `tests/test_lens.py`.
- Modify `docs/01-architecture.md` §6.1 (lens handling: the invariant, steps, manifest fields).
- Modify `docs/specs/S4-phone-capture.md` §6.1 line 181 (ruling 22: `undistort` defaults to
  `auto`), header kept, `Last updated` bumped.

**What `lens.py` provides** (all `pycolmap.Camera` + `cv2`, CPU)

- `has_distortion(camera_model, params) -> bool`: true when any distortion parameter is nonzero
  (models `SIMPLE_PINHOLE` and `PINHOLE` have none).
- `max_distortion_px(camera_model, params, width, height) -> float` per ruling 13.
- `undistort_plan(camera_model, params, width, height) -> UndistortPlan`: the pinhole intrinsics
  (same focal lengths), the valid rectangle and new size (ruling 14), `valid_area_frac`, and the
  remap tables.
- `undistort_image(img, plan) -> np.ndarray`.
- `measure_lens(camera_model, params, width, height, undistort) -> dict[str, Any]`: the step-5
  record before any decision: `camera_model`, `params`, `undistort` (the setting),
  `max_distortion_px`, `size_before` `[w, h]`, and `undistorted: false`, `size_after: null`,
  `valid_area_frac: null`, `crop_unsuitable: null`.
- `decide(record) -> Literal["undistort", "pass_through", "reject"]`, the rule of §6.3 steps 2–4:
  - `undistort: auto`: undistort when the figure exceeds 0.5 px, else pass through;
  - `undistort: true`: undistort when `has_distortion`; with a zero-distortion model it is a no-op
    (pass through: frames untouched, `undistorted: false`, `max_distortion_px` recorded);
  - `undistort: false`: reject when the figure exceeds 1.0 px, else pass through.
- `apply_undistortion(frames_dir, cameras_json_paths, plan, record) -> dict[str, Any]`: frames move
  per ruling 15, every camera in each `cameras.json` gets the new `fx fy cx cy w h` (pose
  unchanged); returns the record completed with `undistorted: true`, `size_after`,
  `valid_area_frac`, `crop_unsuitable`.
- `rejection_message(record) -> str`: "lens distortion of N px would be ignored" (N to one decimal)
  plus a hint to set `undistort: auto`.

**Stage changes**

- Order at the start of `stage_capture` for kinds `video` and `photos` (ruling 23): source
  resolution, then remove `frames/distorted/` under the stage's output directory if it exists
  (ruling 15), then pre-flight (Task 2, when in its scope), then ingest. Clearing first means a
  re-run never mixes two runs' frames. This is the stage's own output, not `out/` evidence.
- At the lens point of ruling 23 (after the registration gate passed, before the success registry
  record), for kinds `video` and `photos` with `pose_source: colmap`. Not for the `dataset` kind,
  even though it runs COLMAP with the default `pose_source`: dataset runs keep today's behaviour
  exactly (ruling 4).
  1. `measure_lens` with the model and params on the returned `SparseModel` and the ingested frame
     size; store the record in `ctx.diagnostics["lens"]` **before** deciding, so a rejection's
     failed manifest carries it;
  2. `decide`; on `reject`: when a capture ID was used, write the failed registry record (ruling 7:
     registration counts plus `max_distortion_px`, `undistorted: false`), then raise
     `CaptureRejected(rejection_message(record))`. The failure-path record carries exactly the
     fields `measure_lens` sets (`camera_model`, `params`, `undistort`, `max_distortion_px`,
     `size_before`, `undistorted: false`, and `size_after`, `valid_area_frac`, `crop_unsuitable`
     as null);
  3. on `undistort`: `apply_undistortion` on `frames/images/` and on both `out/cameras.json` and
     `out/colmap/cameras.json`; replace `ctx.diagnostics["lens"]` with the completed record;
  4. on `pass_through`: keep the measured record;
  5. then the success registry record (Task 1), whose params also gain `max_distortion_px` and
     `undistorted`.
- `pose_source: colmap_dir`: when the supplied model has no distortion term (`has_distortion` is
  false), behave exactly as today: no lens step, no name check. When it has a nonzero distortion
  term (§6.3 lines 247–248), run the same steps 1–5 after the model is read and saved, without
  the registration gate and without pre-flight (ruling 4). If the model's camera names do not
  match the ingested frame names (`meta["names"]`), fail with a message saying so rather than skip
  the step. (Today `ingest` renames frames to `00000…` while `colmap_dir` keeps the original stems:
  a pre-existing mismatch this task must not paper over.) A lens rejection here writes a failed
  registry record (when a capture ID was used) with `max_distortion_px` and `undistorted: false`
  but no registration counts, since no gate ran (ruling 7).
- `cameras_json`, `fetched`, `simroom` and `dataset` (with any `pose_source`): no lens step
  (ruling 4).
- `camera_model`, `max_distortion_px`, `undistorted`, `valid_area_frac` and `crop_unsuitable` (when
  not null) also go to the scalar metrics. A `crop_unsuitable` run logs a warning that names the
  area lost; it does not fail.

**Tests** (`tests/test_lens.py`; CPU, no network)

- Pre-flight in these tests: the `preflight` default is `enforce`, and a small fixture clip fails
  its frame count. So every stage-level test in this module that runs with `pose_source: colmap`
  sets `preflight: report` in its cfg, unless the test is about enforcement (none here is). Runs
  with supplied poses (`colmap_dir`, `cameras_json`) need nothing, because the stage runs no
  pre-flight for them (ruling 4). The fake COLMAP is the one Task 1 describes (a monkeypatched
  `world2.capture.colmap.run_colmap` that writes through `SparseModel.save`), built in this module
  and returning the model each test names.
- Straight frames: four SimRoom views rendered at 192 × 144 (a fixture value) with
  `CpuSplatRenderer` from `make_simroom` and `render_views` (`tests/conftest.py` shows the
  pattern). Bent frames: for each output pixel, `cam_from_img` of an `OPENCV` model with fixture
  values `k1 = -0.08, k2 = 0.01, p1 = 0.0005, p2 = -0.0005` (chosen by this plan, not the spec;
  same focal lengths and centre as the straight camera) projected through the straight pinhole,
  sampled with `cv2.remap`.
- `test_undistort_restores_straight_render` (S4-A2): undistort the bent frames with the same model
  and params; inside the valid rectangle, minus a 2 px margin, PSNR against the straight render
  cropped to that rectangle (ruling 20) is ≥ 35 dB. If it is not met, do not loosen it; report the
  value.
- `test_written_cameras_are_pinhole_only` (S4-A2): after `apply_undistortion`, every camera in
  `cameras.json` has exactly the pinhole fields (`fx fy cx cy w h` plus pose and name) and no
  distortion key; the sizes match the cropped frames on disk; the originals sit in
  `frames/distorted/`.
- `test_max_distortion_px`: zero for `PINHOLE` and for zero terms; for the test model it is above
  0.5 and matches a brute-force full-image maximum within 0.5 px.
- `test_decide_rule`: `auto` leaves a model below 0.5 px alone and undistorts one above; `true`
  with a zero-distortion model passes through with `undistorted: false` and the figure recorded;
  `false` rejects above 1.0 px and passes through at or below it.
- `test_undistort_false_above_limit_fails_with_figure` (S4-A3): stage run (fake COLMAP as in Task 1,
  returning the `OPENCV` model above, `undistort: false`, `preflight: report`): raises
  `CaptureRejected`; the message matches `lens distortion of \d+\.\d px would be ignored` and the
  number equals the recorded figure; the failed manifest's `diagnostics.lens` holds the
  failure-path fields listed above, and `diagnostics.registration` is present too.
- `test_crop_unsuitable_is_flagged_not_failed`: stage run (fake COLMAP, `preflight: report`); a
  strong barrel model that loses more than a third of the area finishes with
  `crop_unsuitable: true`.
- `test_rerun_clears_distorted_frames`: run the stage twice on the same output with an undistorting
  fake and `preflight: report`; after the second run `frames/distorted/` holds only the second run's frames (plant a stray
  file before the second run and assert it is gone).
- `test_colmap_dir_pinhole_behaves_as_today` and `test_colmap_dir_distorted_name_mismatch_fails`:
  monkeypatch `world2.capture.sparse_model.read_colmap_dir` (the stage imports it inside the
  function) to return a `SparseModel` whose cameras keep original stems. With `camera_model:
  PINHOLE` the stage finishes as today (no lens step, no name check); with an `OPENCV` model with
  nonzero terms it fails with the name-mismatch message. Neither sets `preflight`: with supplied
  poses the stage runs no pre-flight (ruling 4).
- `test_dataset_kind_runs_no_lens_step`: kind `dataset` with `images` = a `tmp_path` folder of small
  JPEGs and the default `pose_source`, with the fake COLMAP returning the `OPENCV` model above. The
  stage finishes `done`; `diagnostics` has no `lens` (and no `registration`) entry; the metrics have
  no `max_distortion_px`; and `frames/distorted/` does not exist. No existing scene uses kind
  `dataset` (the four are `fetched` or `simroom`), so this test, not
  `test_existing_scenes_unchanged`, guards it.
- `test_scene_file_keys_reach_their_code` (S4-A5): write a scene YAML into a `tmp_path` configs root
  that sets `capture.source.min_sharpness`, `camera_model`, `undistort`, `capture.min_registered_frac`
  and `capture.preflight` to non-default values; load it with `load_stage_config("capture", scene,
  configs_root=...)`, run the stage with spies (or fakes) on `ingest`, `run_colmap`, `measure_lens`
  / `decide`, `run_preflight` and the registration check, and assert each value arrives where it is
  used.
- `test_existing_scenes_unchanged` (S4-A6): for a fixed list of the four scenes that exist today,
  `mipnerf360_garden`, `mipnerf360_room`, `playroom`, `simroom` (not a glob over `configs/scene/`,
  which Task 5 adds to), `load_stage_config` plus `capture_settings` succeeds and gives the defaults
  for every new key. The commit must not touch those four files.
- S4-A6 evidence: run `make check` and `make e2e-cpu` and paste both tails into the task report.

**Out of scope for this task:** fisheye-specific crops beyond what the generic path gives; per-image
cameras; a camera file format with distortion terms; any renderer or contract change (§10 line 462).

---

### Task 4: Capture runbook

**Spec sections:** §5 (the guide), §6.1 (the scene file), §6.2 (the command). Requirement S4-R1
(the guide "later kept as" a runbook). **Acceptance criteria covered:** none in full; this is the
runbook part of S4-A12, which stays with slice 7.

**Takes from earlier tasks:** the scene keys and defaults (Tasks 1–3), the `capture-check` command
and its sentences (Task 2).

**Files**

- Create `docs/runbooks/phone-capture.md`, with the header block (Status: active; Last updated;
  Related: the spec, ADR-025, ADR-027).
- Modify `CLAUDE.md` doc map (one row for the runbook).

**Content**

- §5 of the spec, carried over without changing any number or rule: set up the phone, set up the
  room, walk, write down, hand over, what goes wrong. Keep every `[estimate]` and `[verify]` tag.
  Where §5 says frames are shrunk to 1,280 px, say this is the scene file's `max_side: 1280` (the
  code default is 1024; ruling 3).
- A "Before you upload" checklist: look through the clip; nothing sensitive in view (ADR-025);
  the clip lives under `data/captures/` and nowhere else in the repository; who looked through it
  goes in the session log (S4-A11).
- A "Scene file" section: the §6.1 example with `path: data/captures/<file>.mp4`, the keys and their
  defaults as built in Tasks 1–3 (including `preflight_thresholds`, ruling 1, and `undistort: auto`),
  and where the written lens height and taped length go.
- A "Check the clip" section: `uv run world2 capture-check --scene <name>`, what pass, warn and fail
  mean, exit codes 0/1/2 (ruling 21), and what to do on each failed check (the sentences from
  Task 2).
- A placeholder heading "Rehearsal findings" that Task 5 fills.
- No image of any place. Run the docs through `uv run ruff format --check` only if the repo formats
  Markdown code blocks (it does for plans; follow what `make check` runs).

**Tests** — none beyond `make check`.

**Out of scope for this task:** the 360 guide (S6 §5); the ADR on measured thresholds (slice 7).

---

### Task 5: Rehearsal on a registered flat clip (CPU only)

**Spec sections:** §8 slice 4, §6.5 (source, ADR-025), §9 lines 437–438. **Acceptance criteria
covered:** none (slice 4 prepares S4-A7 and S4-A13; it proves the lens path on real footage).

**Takes from earlier tasks:** the capture stage with pre-flight, registration gate and lens step
(Tasks 1–3), `capture-check` (Task 2), the runbook's "Rehearsal findings" heading (Task 4).

**Precondition.** The shared drive is mounted and `SLI_DATA_ROOT` points at it. If it is not,
stop and report BLOCKED with the reason; do not copy any clip into the repository to work around it.

**Steps**

1. `SLI_DATA_ROOT=… python -m world2.capture.sli_sources report` and pick one registered flat `.mp4`
   (3840 × 2176, not the 7680 × 3840 equirectangular one). Note its capture ID only.
2. Write a new scene file `configs/scene/rehearsal_flat.yaml` with kind `video`, `capture: <ID>`,
   `target_frames: 240`, `max_side: 1280`, `matcher: sequential`, `camera_model: OPENCV`,
   `undistort: auto`, and `preflight: report` (§10: report mode exists for rehearsals). It names the
   ID only; commit it (it holds no image). Task 3's `test_existing_scenes_unchanged` names its four
   scenes explicitly, so this file does not affect it.
3. `uv run world2 capture-check --scene rehearsal_flat`; record status, each check's value, and the
   wall time (the two-minute estimate on a 4K clip, §6.2 line 204).
4. Run the capture stage on CPU (`uv run world2 stage capture --scene rehearsal_flat`). Expect a long
   COLMAP run on CPU; let it finish. Outputs stay under `artifacts/` (ignored by git).
5. From `manifest.json` and `metrics.json` record, as numbers only: `registered_frac`, model sizes,
   lost stretches, mean reprojection error, `camera_model` and params, `max_distortion_px`,
   `undistorted`, size before and after, `valid_area_frac`, `crop_unsuitable`, and the stage time.
6. Write the findings under "Rehearsal findings" in `docs/runbooks/phone-capture.md` and append one
   entry to `memory/SESSION_LOG.md`: the capture ID, every number above, whether the clip would
   qualify as the second option under §6.5 (passed pre-flight and registration; crop rule of §9),
   and anything in the code the rehearsal showed to be wrong. Fix bugs found in a separate commit
   with a CPU test that reproduces them.

**Rules.** No GPU, no Kaggle upload, no frame or render copied anywhere in the repository, no
threshold changed on this clip's evidence (anti-goal: tuning defaults until one capture passes).
The owner has not yet looked through this clip; it is not uploaded.

**Out of scope for this task:** recon or any later stage; registering phone clips; choosing the
step-4 source (that is the owner's, ADR-025, ADR-027).

---

### Task 6: Stub — the owner's clip and the run (slices 5–7)

**Spec sections:** §6.5, §6.7, §8 slices 5–7. **Acceptance criteria covered:** none until the clip
exists; S4-A7 … A13 are listed here so they are not lost.

This task is not to be started until the owner hands over a clip recorded to
`docs/runbooks/phone-capture.md` and placed under `data/captures/` (named by `capture.source.path`,
ADR-027). Its detailed plan is written then. Known contents, TBD in detail:

- Slice 5: scene file for the place (`camera_height_m` and the taped length as written down);
  `capture-check`; capture stage under `enforce`; the spare take or the rehearsal clip under the
  rule of §6.5 if both fail (S4-A7, S4-A13).
- Slice 6: the route of the clip's frames and poses to Kaggle (§9 line 447); the chain to `eval`;
  the five `S4.*` register entries with their `docs/03` rows, `binding: false` (ruling 17; by then
  coordinated with S1, which owns `configs/gates.yaml`); the `private: true` scene field and the
  report writer omitting image tiles (§6.5 line 284); real-photo re-localisation with both controls
  (§6.7, S4-A9); summed GPU-hours from manifests (S4-A10); privacy evidence in the session log
  (S4-A11); the report names the source and lens (S4-A13).
- Slice 7: `docs/results/<scene>.md` generated; docs/01 checked; the runbook final; an ADR recording
  the thresholds as measured (S4-A12).
- After v1.0: scale check (S4-R10) and the second place (S4-R12), both v1.1.

---

## Acceptance criteria map

| Criterion | Where |
|---|---|
| S4-A1 pre-flight on synthetic clips | Task 2 |
| S4-A2 undistortion ≥ 35 dB, pinhole `cameras.json` | Task 3 |
| S4-A3 `undistort: false` above the limit fails with the figure | Task 3 |
| S4-A4 registration gate at 80 % fails, 95 % passes, diagnostics | Task 1 |
| S4-A5 scene keys reach their code | Task 3 |
| S4-A6 existing scenes: `make check`, `make e2e-cpu` | Task 3 (kept green by every task) |
| S4-A7 team capture passes pre-flight and registration | waits on the owner's clip (Task 6, slice 5) |
| S4-A8 chain capture → eval, acceptance report | waits on the owner's clip (Task 6, slice 6) |
| S4-A9 real-photo re-localisation | waits on the owner's clip (Task 6, slice 6) |
| S4-A10 summed GPU-hours ≤ 6 | waits on the owner's clip (Task 6, slice 6) |
| S4-A11 privacy evidence | waits on the owner's clip (Task 6, slices 5–6) |
| S4-A12 results page, docs/01, runbook, ADR | waits on the owner's clip (Task 6, slice 7); docs/01 parts and the runbook start in Tasks 1–4 |
| S4-A13 report names source and lens | waits on the owner's clip (Task 6, slice 6) |
| S4-R14 paid compute option | out of the development plan (ADR-027, ADR-028; spec §8 slice 8) |
