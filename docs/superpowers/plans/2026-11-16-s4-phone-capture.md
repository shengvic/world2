# S4 — Own-place capture: implementation plan

- **Status:** proposed 2026-11-16, revised after review round 1 (slices 1–4 planned); Task 6 (several clips of one place) added 2026-11-26 after the owner handed over three clips; Tasks 7–12 (the place and the run, slices 5–7) added 2026-11-26. Built in its own git worktree on its own branch, created after S1 Task 2 is committed
- **Last updated:** 2026-12-02 (ruling 42: the mapper's two options, Task 7e)
- **Related:** `docs/specs/S4-phone-capture.md` (the binding spec), `docs/01-architecture.md` §6, `docs/05-prd.md` (FR-A1, FR-F1, FR-F2), `memory/DECISIONS.md` (ADR-020, ADR-025, ADR-027, ADR-028), `docs/superpowers/plans/2026-11-16-s1-audited-baseline.md` (format model, gate register)

**Spec:** `docs/specs/S4-phone-capture.md`. Where this plan and the spec disagree, the spec wins.
Where a design ruling below fills a hole in the spec or departs from its text, the task that
implements the ruling also amends the spec in the same commit (ruling 22), so the spec stays the
source of truth. Each task names the spec sections it implements; read those sections, not the
whole plan. Line references are to the spec as committed on 2026-11-16.

This plan covers build slices 1–7 of spec §8. Tasks 1–5 are slices 1–4: scene-file plumbing and
the registration gate, pre-flight, lens handling, and a CPU rehearsal on a registered flat Insta360
clip; all of it runs on CPU with synthetic fixtures, except the rehearsal, which reads one real
clip from the shared drive and runs nothing on a GPU. Task 6 adds a source of several clips
(ruling 24). Tasks 7–12 are slices 5–7 (ruling 25): the owner's place, the chain on the free T4,
the gates, the results page and the ADR. Tasks 7 and 11 run real jobs, Task 7 on this machine's
processor and Task 11 on Kaggle; the others run on CPU with synthetic fixtures.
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
- Work in the S4 worktree and branch (see the scope paragraph). The gate machinery stays as S1
  left it: do not edit `src/world2/eval/gates.py`, `src/world2/eval/acceptance_report.py`,
  `tests/test_acceptance_report.py`, or any existing gate, threshold, exception, attestation or
  evidence map. S4 adds only its own entries (ruling 26): five gates at the end of
  `configs/gates.yaml`, their rows at the end of the `docs/03` §2 table, the S4 assertions in one
  test of `tests/test_gates.py`, and the new file `configs/evidence/living_room.yaml`. In
  `src/world2/cli.py`, `src/world2/stages.py` and `Makefile` change only the command, stage or
  target a task names, and do not reorder or reformat the others.
- Commits: stage files by name (never `git add -A` or `git add .`). `.claude/`, `skills-lock.json`
  and `.github/CODEOWNERS` stay untracked. Do not push. Subjects follow the history with a
  component prefix (`Capture:`, `Eval:`, `Docs:`).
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
    `binding: false` and have no evidence before the team capture. (Ruling 26 says who adds them
    and where.)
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

24. **Several clips of one place (spec amendment, §6.1, §6.2, §6.4; added 2026-11-26).** The owner
    recorded the place as three loops at three heights, one file each. A scene names them with
    `capture.source.paths: [a, b, c]` (kind `video` only; exactly one of `capture`, `path`, `paths`).
    `target_frames` is then the total over all clips, taken with one stride shared by every clip, so
    each loop contributes in proportion to its length. Frames go to one `images/` folder, numbered
    without a gap in clip order; `meta.json` records each clip (path, sha256, frame range, rotation,
    decoded size). Clips that decode to different frame sizes are a configuration error. COLMAP
    still fits one shared camera; because a phone turned the other way round puts the lens centre and
    the tangential terms on the opposite side, the registration report carries a reprojection error
    and a registered fraction per clip, and the gate stays the overall fraction of §6.4. Pre-flight
    pools frame count, sharpness and exposure over the clips, warns on the summed duration, keeps
    the overlap, parallax and loop tests inside each clip, and adds one warn-only check, `join`
    (whether the clips share matched views), which appears only for a `paths` source. No threshold
    of §6.2 changes. The single-clip functions and their outputs stay as they are. *Cost if wrong:*
    two code paths (one clip, several clips) to keep in step; the three-clip check may take up to
    three times the two-minute limit of §6.2, recorded as a finding if it does.
25. **Tasks 7–12: the place and the run (slices 5–7; added 2026-11-26).** Task 7 writes the
    `living_room` scene file and runs pre-flight and the capture stage on this machine. Task 8 adds
    the report parts and the five `S4.*` gates. Task 9 adds the route of a local capture to Kaggle,
    the camera height per clip and a test on upright frames. Task 10 adds the real-photo
    re-localisation stage. Task 11 runs the chain on the free T4 and writes the evidence map and the
    acceptance report. Task 12 generates the results page, finishes the documents and records the
    thresholds as measured in an ADR. Tasks 7 and 11 are *operational*: they run long jobs and
    record numbers, and they are run by the orchestrator itself; a reviewer reads what each one
    commits. Tasks 8, 9, 10 and 12 are built by one implementer each and reviewed. The capture
    stage of Task 7 runs while Tasks 8–10 are built. *Cost if wrong:* COLMAP and `make check` share
    the processor, so both take longer; a bug that only the real capture shows is found after the
    code tasks and costs one more fix.
26. **S4 adds its own gates to the register (replaces ruling 17's deferral and the S1-ownership
    constraint for these files only).** S2 and S3 each added their gates to `configs/gates.yaml`,
    `docs/03-eval-plan.md` §2 and `tests/test_gates.py` in their own branch (`035ddd9`, `21c1e93`);
    S1 is closed, and a test keeps the register and `docs/03` equal in both directions, so the
    entries cannot be added anywhere else. S4 may add: its five entries at the end of
    `configs/gates.yaml`, their five rows at the end of the `docs/03` §2 table, the S4 assertions in
    `test_committed_register_and_exceptions_load`, and the new file `configs/evidence/living_room.yaml`.
    S4 does not edit `src/world2/eval/gates.py`, `src/world2/eval/acceptance_report.py`,
    `tests/test_acceptance_report.py`, any existing gate, threshold, exception, attestation or
    evidence map. *Cost if wrong:* a merge conflict at the end of the register, the table and one
    test when another branch adds gates.
27. **The five gates.** All have `milestone: S4`, `scope: scene`, `binding: false`,
    `learned_model: false`, and a text ending "(logged until an ADR)". Stage names in
    `requires_stage` are matched against the `stages` list of a scene's evidence map, so a scene
    without the stage reads `not in scope`. `S4.scale_error` requires the stage `scale_check`,
    which no scene has before v1.1 (§6.6); it is registered now because §6.5 names five entries.
    *Cost if wrong:* one register entry that reads `not in scope` everywhere until v1.1.
28. **`private: true` is a top-level key of a scene file (§6.5 leaves the name to the builder).**
    Every stage already receives top-level scene keys as `cfg["scene_meta"]`. For a private scene
    the report writer puts no image reference in the page (no `![`, no image file name, no link to
    a page of images) and adds one sentence saying so. A test fails when a scene file says
    `private: true` and git tracks an image, a clip or a splat under that scene's name. The default
    is `false` and the page of every existing scene stays byte for byte the same. *Cost if wrong:*
    a private scene's page has no picture even where one would be harmless.
29. **The report names the source and the lens from the capture manifest (S4-A13).** A manifest
    stores its stage's configuration under `config`, so `config.source` holds `kind`, `path` /
    `paths` / `capture` and the free-text key `device` (new, optional, named in §6.1). The lens
    comes from the capture metrics (`camera_model`, `max_distortion_px`, `undistorted`,
    `valid_area_frac`). The page shows the number of clips, never a file path. *Cost if wrong:*
    `device` is typed by hand and can be wrong; it is shown as "as stated in the scene file".
30. **GPU-hours (replaces the `[verify]` of §6.5).** `gpu_hours.total` is the sum of the manifest
    value `metrics.seconds` ÷ 3600 over the stages of this scene whose `configs/kaggle/<stage>.yaml`
    names an accelerator and whose manifest is found; `reloc_real` counts. Limits, stated on the
    page: the value covers the stage's last session only (a resumed stage is under-counted), not
    kernel start-up, not a kernel that was run again, and it is session time on one T4, not Kaggle's
    quota unit. The quota read before and after the chain is written in the session log beside it.
    Stages with an accelerator and no manifest are listed under `gpu_hours.not_found`.
    *Cost if wrong:* the gate reads lower than the quota spent; both numbers are recorded.
31. **The capture travels to Kaggle as its own private dataset (§9, first route).** The capture
    stage runs on this machine; `world2 kaggle promote --from-dir <capture folder>` versions the
    folder as the private dataset `world2-capture-living-room` in the artifacts layout, so every
    kernel that mounts it finds the capture through `find_input`. The clips themselves are not
    uploaded. COLMAP's `database.db` and any `frames/distorted/` folder are left out. The command
    refuses to upload when a text file in the staged folder contains this machine's home directory
    path. *Cost if wrong:* a kernel needs a left-out file and the promote runs once more.
32. **Camera height per clip, and which clip sets the scale (§6.1 amended).** The proxy stage takes
    the metric scale from the median height of all cameras, which is wrong for three loops at three
    heights when `camera_height_m` is the height of one of them. New optional key
    `proxy.camera_height_clip: <clip file name>`: the scale comes from the median height of that
    clip's cameras only. Unset keeps today's behaviour. The proxy stage also records each clip's
    camera heights after scaling (`diagnostics.clip_heights`), which checks the owner's three
    positions (S4-A7 evidence). `living_room` sets the key to the chest-height clip. *Cost if
    wrong:* the world is scaled by the ratio between the true and the assumed height of that loop;
    the per-clip heights make the error visible, and the tape check of v1.1 measures it.
33. **Capture settings for `living_room`.** `target_frames: 720` (one shared stride over 5,341
    frames gives about 765 sampled, of which the sharpness filter keeps about 480), `max_side: 1280`,
    `matcher: exhaustive` (three loops must match across clips; `sequential` would not join them),
    `camera_model: OPENCV`, `undistort: auto`, `min_registered_frac: 0.9`, `preflight: enforce`.
    If COLMAP is still running after 6 hours it is stopped and run once with `target_frames: 480`;
    if `registered_frac` is under 0.9 one more run with `target_frames: 960` is allowed. No
    threshold of §6.2 or §6.4 changes on this capture's evidence. *Cost if wrong:* hours of
    processor time on this machine; no GPU time.
34. **Real-photo re-localisation is a stage, `reloc_real` (§6.7 output path amended).** It needs the
    GPU renderer, so it runs as a T4 kernel after `proxy`, and writes
    `artifacts/reloc_real/<scene>/real-reloc.json` (schema `world2.real-reloc/1`); the pulled copy
    under the evidence root is what the acceptance report reads. It renders the proxy stage's
    world-frame splat, the one every later stage renders, with the held-out cameras moved to the
    world frame. `relocalize` is used unchanged; its default grid ends at 0.1 m and 5°, which equals
    the target, so each arm runs a second, finer `relocalize` from the first result
    (`xy_m: 0.1`, `yaw_deg: 5.0`), the same for the real frames and both controls, and the
    configuration is recorded. *Cost if wrong:* about 0.2 GPU-hours `[estimate]` more in the sum.
35. **Where evidence lives.** Earlier evidence (`validation/check-record.json`, the smoke run) is
    under the main checkout's `out/`, which this worktree does not have. The `living_room` text
    evidence is added there as new files (`kaggle/living_room/<stage>/…`, `capture/living_room/…`),
    and `world2 acceptance` runs from this worktree with `--evidence-root` naming that folder on the
    command line. Only `.json`, `.md` and `.log` files are pulled from a kernel. No committed file
    holds the path. *Cost if wrong:* none found; nothing under `out/` is edited or deleted.
36. **Upright frames.** The owner's clips decode to 1080 × 1920, taller than wide; every scene so
    far is wider than tall. Task 9 adds a CPU test that runs a SimRoom capture with 48 × 64 views
    through the stages that read capture cameras. *Cost if wrong:* a width/height mix-up is found
    on Kaggle instead and costs a kernel run.
37. **Local COLMAP on macOS.** pycolmap and torch each load their own `libomp`, and on macOS the two
    cannot share a process. The first capture run of Task 7 aborted there, because
    `src/world2/stages.py` imported torch at module top. Task 7a moves that import into the
    functions that use it; a test runs the capture stage with the real pycolmap in a torch-free
    child process. `KMP_DUPLICATE_LIB_OK` stays unset. *Why:* the first route of §9 runs the
    capture stage on this machine, and the repository already imports GPU stacks lazily. *Cost if
    wrong:* a later import puts torch back on the capture path; the test fails then.
38. **`S4.gpu_hours` requires the stage `capture`, not `eval`.** The gate measures the chain capture →
    eval of an own place (§6.5). With `eval` it came into scope on room and garden, whose committed
    eval reports hold no `gpu_hours.total`, and would have read `pending` there at their next
    regeneration. Its evidence is unchanged (`{source: eval_report, key: gpu_hours.total}`), and a
    test asserts that the committed room and garden evidence maps put all five S4 gates out of
    scope. *Cost if wrong:* an own-place evidence map that leaves out `capture` loses this gate,
    but it loses `S4.registered_frac` too, so the gap is visible.
39. **Pre-flight names soft stretches (`soft_run`).** Both runs of the owner's first capture stopped
    at the registration gate (0.6482 and 0.6422 against 0.9) after about half an hour and an hour of
    COLMAP, while pre-flight read `warn`. The sharpness check pools one share over the whole capture
    (0.3854, under the 0.40 fail level), and the overlap check compares kept frames only, so a
    stretch where ingest keeps no frame for five to seven seconds shows as one unlinked pair. Task 7b
    adds a check `soft_run`: inside each clip, the longest run of consecutive sampled frames under
    `min_sharpness`, in seconds. It warns above 2.0 s `[estimate]`, has no fail level, and the report
    lists every such stretch with its clip and times (`soft_runs`). The sharpness sentence now names
    plain surfaces too. *Why 2 s:* at the guide's pace (about a third of a metre a second) two seconds
    is about 0.7 m with no frame kept, over half the image width at 2 m with the phone upright, twice
    the overlap warn level; the number comes from the guide, not from this capture. *Why no fail
    level:* it would be tuned on one capture; it waits for a second one. No existing threshold
    changes and the schema stays `world2.preflight/1`. *Cost if wrong:* a warning that should not
    have been printed; a warn never stops a stage.
40. **The lens step refuses a fit with unequal focal lengths (`focal_aspect`).** The rehearsal on a
    registered flat clip (Task 5) registered 252 of 252 frames at 0.527 px, and COLMAP's `OPENCV` fit
    gave fx 431.90 and fy 1902.94: fy is 4.41 times fx on frames with square pixels. `OPENCV` fits
    the two focal lengths separately, and a level walk that only turns left and right leaves one of
    them almost free. Neither the reprojection error nor the registration gate shows the fault, and
    the distortion figure, the crop shares, the poses and the sparse points all rest on that fit.
    The owner's phone clips (three heights) fitted fy/fx = 0.993 on both runs, so `OPENCV` stays the
    model for phone scenes (spec §6.3). Task 7c adds `focal_aspect` = fy ÷ fx to the lens record for
    the models with two focal lengths, and the lens step stops the stage, in every `undistort` mode,
    when it lies more than 0.10 `[estimate]` from 1. The sentence names the figure, the cause and the
    way out: `capture.source.camera_model: RADIAL` (one focal length), or loops at more than one
    camera height. *Why 0.10:* camera pixels are square, so a sound fit sits within about one per
    cent of 1 (0.993 here); ten per cent is far outside any real lens and far inside the fault
    (4.41). The number comes from pixel geometry, not from one capture. *Why a constant and not a
    scene key:* a key that switches the check off would let the fault through again, and no source
    in hand needs it. It is a stage setting, not a gate of `docs/03`; no threshold of
    `configs/gates.yaml` changes. *Cost if wrong:* a source with non-square pixels is refused until
    a scene key is added; a fit that is wrong by less than ten per cent still passes.
41. **Pre-flight warns on a portrait clip (`orientation`).** The capture guide asks for landscape
    (spec §5). Both of the owner's recordings of the living room were portrait (1080 × 1920 as
    decoded) and neither pre-flight nor the orchestrator said so. They registered 0.64 (2026-11-26)
    and 0.50 (2026-12-01, a re-take at one height) against the 0.9 gate. In both, the frames that
    left the main model were close passes by plain surfaces in good light. A portrait frame of the
    fitted camera sees about 34° to the sides against about 57° in landscape, so a wall at arm's
    length fills it sooner. Task 7d adds the check `orientation` after `projection`: `warn` when the
    decoded frame is taller than wide, `pass` otherwise, `not_checked` for a photo folder. It has no
    number and no fail level: portrait is a cause that makes a capture harder, it is not proof that
    a capture fails, and a person may accept the warn in the session log (S4-A7). No existing
    threshold, gate or scene file changes. If wrong: a person reads one warn on a portrait capture
    that would have registered anyway.
42. **The mapper no longer stops a model at 20 shared frames (`max_model_overlap`); the number of
    models is bounded (`max_num_models`).** COLMAP's incremental mapper may start several models.
    By default it stops growing a model once that model shares 20 registered frames with
    the models before it, and it starts up to 50. A capture that breaks at one stretch then stays
    in pieces, however well the pieces link elsewhere. The owner's third recording of the living
    room (2026-12-02, four landscape clips) registered 0.48 and 0.47 against the 0.9 gate, in 3 and
    5 models. In a diagnostic mapping of 962 of its frames with COLMAP's defaults there were 9
    models, the largest of 369 frames, and the later models ended at 20 frames shared with earlier
    ones. With the stop lifted and at most 6 models, the largest model of the same 962 frames held
    715. On the 593 frames the capture stage itself had ingested, lifting the stop changed nothing
    (278 before and after): there the pieces do not link at all, and that recording stays rejected.
    Task 7e makes `run_colmap` pass `pycolmap.IncrementalPipelineOptions` with `max_model_overlap`
    100000 and `max_num_models` 6 `[estimate]` (the two values the diagnostics ran with) and record
    both in `colmap_info.json`. The bound is there because, with the stop lifted, every model may
    grow to the size of the room, so mapping time grows with the number of models (480 s and 638 s
    for 608 and 725 frames with six models on the development machine). These are mapper settings:
    no gate, pre-flight threshold or scene key changes, `registered_frac` is still counted on the
    largest model, and a capture that maps into one model reads as before. If wrong: a capture that
    splits takes longer to map than before and reads the same fraction, or a seventh model that
    would have been the largest is never started.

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
  projection, frame_count, sharpness, exposure, overlap, parallax, loop (Task 7b, ruling 39, puts
  `soft_run` after sharpness and adds the report key `soft_runs`). When format fails, the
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

### Task 6: Several clips of one place (`paths` source, pooled pre-flight, per-clip registration)

**Spec sections:** §6.1 (scene file), §6.2 (pre-flight), §6.4 (registration gate), each amended by
this task under ruling 24. **Acceptance criteria covered:** none on its own; S4-A7 needs it (the
owner's capture is three clips).

**Files**

- Modify `src/world2/capture/source.py` (`resolve_capture_sources`).
- Modify `src/world2/capture/ingest.py` (`ingest_clips`, `check_clip_sizes`).
- Modify `src/world2/capture/preflight.py` (several clips, the `join` check).
- Modify `src/world2/capture/sparse_model.py` (`image_reproj_errors`, `SparseModel.image_reproj_error`).
- Modify `src/world2/capture/registration.py` (`per_clip`).
- Modify `src/world2/stages.py` (`stage_capture`, `_capture_preflight`, `_capture_colmap` only).
- Modify `src/world2/cli.py`: the `capture-check` block only.
- Modify `src/world2/kaggle/artifacts.py` (`write_manifest` reserved keys, see the end of this task).
- Modify `configs/capture.yaml` (`join: {}` under `preflight_thresholds`).
- Create `tests/test_multi_clip.py`; modify `tests/test_capture_registration.py` and
  `tests/test_stages_and_kaggle.py`.
- Modify `docs/specs/S4-phone-capture.md` §6.1, §6.2, §6.4 (ruling 24), `docs/01-architecture.md`
  §6.1, `docs/runbooks/phone-capture.md` (sections "Scene file" and "Check the clip", plus a short
  part on several loops of one place); `Last updated` bumped in each.

A source is *multi-clip* when the scene's `capture.source` has the key `paths`, whatever its
length. Everything below that says "multi-clip" keys on that. A `path` or `capture` source keeps
today's functions, outputs and tests unchanged.

**`source.py`**

- `resolve_capture_sources(src: dict[str, Any]) -> tuple[list[Path], Path | None]`.
  - Exactly one of `capture`, `path`, `paths` must be present; none, or more than one, raises
    `ValueError` naming the three keys.
  - `paths`: kind `video` only (else `ValueError`); a non-empty list of strings without a repeated
    entry (else `ValueError`); returns `([Path(p) for p in paths], None)` in the order given.
  - `path` or `capture`: returns `([p], root)` from `resolve_capture_source(src)`, which stays as
    it is, with its errors.

**`ingest.py`**

- `check_clip_sizes(paths: Sequence[Path]) -> None`: opens each clip and reads its first frame as
  cv2 decodes it (so after the automatic rotation of a phone clip). A clip that does not open or
  gives no frame is skipped (pre-flight's format check reports it). When the clips that decode do
  not all have one size it raises `ValueError` whose text names every clip with its size as
  `<width>x<height>` and says the loops must be recorded at one resolution and orientation.
- `ingest_clips(sources, out_dir, max_side=1024, target_frames=120, min_sharpness=20.0) -> dict`
  with the parameter types of `ingest`. It calls `check_clip_sizes` first.
  - Stride, shared by all clips: `max(1, sum(n_i) // max(target_frames, 1))`, `n_i` being each
    clip's frame count as `ingest` reads it. Each clip is sampled from its own frame 0 as `ingest`
    samples one clip, with the shared stride in place of its own; the per-frame treatment (shrink
    to `max_side`, sharpness test, write) is `ingest`'s own, factored out, not copied.
  - Kept frames go to `out_dir/images/` numbered without a gap in clip order, in the name form
    `ingest` uses.
  - `meta.json` and the return value: `ingest`'s keys with `source` a list of the paths as
    strings, `kind: "video"`, `fps` of the first clip, `stride` the shared stride, `total_frames`
    the sum, `n_frames` and `names` over all clips, plus
    `clips: [{path, name, sha256, total_frames, fps, rotation_deg, decoded_size, n_frames, names}]`
    in clip order: `name` is the file name, `sha256` the hex digest of the whole file,
    `rotation_deg` is `int(cap.get(cv2.CAP_PROP_ORIENTATION_META))`, `decoded_size` is
    `[width, height]` of the first decoded frame before the shrink, `names` that clip's kept frames.
- `ingest` itself: same output as today for the same input, and no `clips` key.

**`preflight.py`**

- `run_preflight(source: Path | Sequence[Path], kind: str, settings: CaptureSettings) -> dict`.
  A `Path` gives exactly today's report (the eight `CHECKS`, no `clips` key). A sequence gives the
  multi-clip report, also for one element.
- `MULTI_CHECKS = CHECKS + ("join",)`; `JOIN_SAMPLES = 12`. `DEFAULT_THRESHOLDS` and
  `configs/capture.yaml` gain `join: {}` (no number: the check uses `MIN_LINK_MATCHES` as the
  loop check does), and `merge_thresholds` accepts it.
- `_decode_video(path, settings, stride: int | None = None)`: `None` keeps today's rule; the
  multi-clip report passes the shared stride of `ingest_clips` (same formula, from the frame
  counts of the clips that open). The `MAX_DECODED` cap applies to each clip.
- The multi-clip report, schema still `world2.preflight/1`:
  - `format`: each clip through `_check_format`. A clip that fails makes the entry `fail`, its
    sentence naming the clip(s), and every other check `not_checked`, as today. Otherwise the value
    is the summed duration and the warn limit applies to the sum.
  - `projection`: each clip; the worst status, its sentence naming the clip(s).
  - `frame_count`: `_check_frame_count` on the sum of each clip's `_kept_count`.
  - `sharpness`, `exposure`: pooled over the clips, each clip's share weighted by its
    `_Sample.total`, against the same thresholds.
  - `overlap`, `parallax`: `_pair_tests` runs once per clip on that clip's kept frames, so no
    pair spans two clips; the pairs are put in one list for `_check_overlap` and `_check_parallax`.
  - `loop`: `_check_loop` per clip. `warn` when any clip warns (sentence names them), else `pass`
    when any passes, else `not_checked`; value: the per-clip values in clip order.
  - `join`: every pair of clips is tested: up to `JOIN_SAMPLES` kept frames of each, evenly spaced,
    each frame of one against each of the other with the same link rule as the loop check
    (`_Matcher.links`), stopping at the first link. Value
    `{"links": [[name_a, name_b], …], "unjoined": [name, …]}`, `unjoined` being the clips with no
    chain of links to the first clip. `pass` when `unjoined` is empty; `warn` otherwise, the
    sentence naming the clips and saying COLMAP may build a separate model for them; never `fail`;
    `not_checked` for one clip, or on a feature error (as ruling 11).
  - Report keys: today's, with `source` the clip file names joined by `", "`, and
    `clips: [{name, duration_s, frames, sampled, kept, blurred_share, loop}]` (`frames` the clip's
    frame count, `sampled` its `_Sample.total`, `kept` its `_kept_count`, `loop` that clip's
    loop status).

**`sparse_model.py`, `registration.py`**

- `image_reproj_errors(rec) -> dict[str, float]`: for each registered image of a pycolmap
  reconstruction, the mean distance in pixels between each observation that has a 3D point and
  that point projected through the image's pose and camera; keyed by the camera name that
  `read_pycolmap_reconstruction` gives the image; an image with no such observation is left out.
- `SparseModel` gains `image_reproj_error: dict[str, float]` (default empty), filled by
  `read_pycolmap_reconstruction`.
- `registration_report(..., clips: Sequence[Mapping[str, Any]] | None = None,
  image_reproj_error: Mapping[str, float] | None = None)`. With `clips` (the `clips` list of
  `meta.json`) the report gains
  `per_clip: [{name, n_ingested, n_registered, registered_frac, mean_reproj_error}]` in clip order;
  `mean_reproj_error` is the mean of the per-image values of the clip's registered frames, `None`
  when there is none. Without `clips` the report is today's, with no `per_clip` key. `passed` and
  `registered_frac` stay the overall figures of §6.4.
- `rejection_message`: with `per_clip` in the report it adds one line per clip,
  `<name>: <n_registered> of <n_ingested> frames registered`.

**`stages.py`, `cli.py`**

- `stage_capture` (kinds `video`, `photos`) and `capture-check` call `resolve_capture_sources`.
  Multi-clip: `check_clip_sizes(sources)` before pre-flight (in `capture-check` inside the existing
  `try`, so a size mismatch and every source error exit 2), then `run_preflight(sources, …)`, then
  in the stage `ingest_clips(sources, …)`. Otherwise today's calls on `sources[0]`.
- `_capture_colmap` passes `meta.get("clips")` and `sm.image_reproj_error` to
  `registration_report`. The stage's `metrics` gain `n_clips` for a multi-clip source only.
- `capture-check` prints one line per clip (name, duration, kept frames) before the checks for a
  multi-clip source.
- The order of ruling 23 holds. The matcher, the single shared camera and the lens step are not
  changed.

**`write_manifest` (two findings deferred from the merge review)**

- `diagnostics` is a reserved manifest key whether or not the `diagnostics` argument is filled:
  `extra` containing `diagnostics`, or any standard key, raises `ValueError` as today's check does
  for the standard keys.

**Tests**

`tests/test_multi_clip.py` (module-scoped clip fixture from `world2.capture.synthetic_clip`,
written under `tmp_path_factory`; fixture values chosen by this plan and open to retuning as in
ruling 9: `walk_a` = `walk_loop(96)` at 256 × 192, `walk_b` = `walk_loop(96, radius=(1.2, 0.9),
target=(0, 0, 0.6))` at 256 × 192 with the same `texture_seed`, `other` = `walk_loop(96)` rendered
with a different `texture_seed`, `small` = `walk_loop(24)` at 160 × 120, 2 fps each; module under
30 s):

- `test_resolve_sources_exactly_one_of`: `path` with `paths`, `capture` with `paths`, and none of
  the three each raise `ValueError`; so do `paths: []`, `paths: "a.mp4"`, `paths: [1]`, a repeated
  entry, and `paths` with kind `photos`; a valid `paths` returns the paths in order and `None`;
  a `path` source returns `([Path(path)], None)`.
- `test_ingest_clips_shared_stride_and_names`: clips of 96 and 24 frames (`walk_a` and a 24-frame
  walk loop at 256 × 192 made for this test), `target_frames=30`,
  `min_sharpness=0.0`: `stride == 4`, `total_frames == 120`, clip `n_frames` are 24 and 6,
  `names` is the two clips' `names` in order and equals the numbering of a 30-frame single ingest,
  every named file exists, each clip entry has exactly the nine keys, `sha256` equals
  `hashlib.sha256` of the file, `decoded_size == [256, 192]`, `rotation_deg == 0`.
- `test_ingest_single_source_unchanged`: `ingest(walk_a, …)` returns exactly the keys
  `source, max_side, kind, fps, stride, total_frames, n_frames, names`, `source` a string.
- `test_check_clip_sizes`: `[walk_a, walk_b]` returns `None`; `[walk_a, small]` raises `ValueError`
  whose text holds both file names, `256x192` and `160x120`; a path that does not exist beside
  `walk_a` does not raise.
- `test_preflight_two_loops_join`: `run_preflight([walk_a, walk_b], "video", settings)` with
  `target_frames=192`: check names equal `MULTI_CHECKS` in order; `join` is `pass` with
  `unjoined == []` and `links == [["walk_a.mp4", "walk_b.mp4"]]`; the `frame_count` value equals
  the sum of `clips[i]["kept"]` and is `pass` while `run_preflight(walk_a, …)` alone with
  `target_frames=96` is `warn` on `frame_count` (pooling); `source == "walk_a.mp4, walk_b.mp4"`;
  `len(clips) == 2`; `status != "fail"`.
- `test_preflight_join_warns_on_unrelated_clip`: `[walk_a, other]`: `join` is `warn`,
  `unjoined == ["other.mp4"]`, the sentence holds `other.mp4`, `"join" not in failed_checks(report)`
  and `status != "fail"`. If the two texture seeds still link, use a noise clip for `other`, drop
  the last assertion and say so in the report.
- `test_pair_tests_stay_inside_a_clip`: with `preflight._pair_tests` wrapped by a recorder, the
  two-clip run calls it once per clip, each call on a matcher holding that clip's kept frames only.
- `test_single_clip_report_unchanged`: `run_preflight(walk_a, …)`: check names equal `CHECKS`,
  no `clips` key, `source == "walk_a.mp4"`.
- `test_one_element_paths`: `run_preflight([walk_a], …)`: nine checks, `join` is `not_checked`,
  one `clips` entry.
- `test_capture_check_multi_exit_codes`: a scene with `paths: [walk_a, small]` exits 2; with
  `path` and `paths` both exits 2; with `paths: [walk_a, walk_b]` exits 0 and writes a
  `preflight.json` with nine checks.

`tests/test_preflight.py`: `test_default_thresholds_match_config` still passes with `join: {}` on
both sides; a test that pins a key set changes only by the `join` key.

`tests/test_capture_registration.py` (its own helpers; noise clips, `preflight: report`):

- `test_registration_report_per_clip`: ten ingested names, clips `a.mp4` (first six) and `b.mp4`
  (last four), registered = the six of `a` and two of `b`, per-image errors 1.0 for `a` and 3.0 for
  `b`: `per_clip` equals `[{a.mp4, 6, 6, 1.0, 1.0}, {b.mp4, 4, 2, 0.5, 3.0}]` under the five keys;
  the same call without `clips` has no `per_clip` key and equals today's report.
- `test_image_reproj_errors`: a small in-memory pycolmap reconstruction (as
  `test_read_reconstruction_intrinsics_per_model` builds one) with image A observed exactly at the
  projections and image B's observations each moved by (3, 4) px: `{A: 0.0, B: 5.0}` within 1e-6;
  `read_pycolmap_reconstruction` puts the same values on `SparseModel.image_reproj_error`.
- `test_stage_capture_multi_clip`: the capture stage on a `paths` scene of two clips with the fake
  COLMAP registering every frame: status ok, `metrics["n_clips"] == 2`, the manifest's
  `diagnostics.registration.per_clip` has two entries named after the files whose `n_ingested` sum
  to `metrics["n_frames"]`, `diagnostics.preflight` has the `join` check, `frames/meta.json` has
  `clips`. With the fake COLMAP registering all of the first clip and none of the second: the
  stage is rejected, `per_clip` reads fractions 1.0 and 0.0, and the rejection text names the
  second clip.

`tests/test_stages_and_kaggle.py`:

- `test_write_manifest_extra_and_diagnostics`: `extra={"note": 1}` with `diagnostics={"k": 2}`
  writes both; `extra={"diagnostics": {}}` raises `ValueError` with and without the `diagnostics`
  argument; `extra={"stage": "x"}` raises `ValueError`.

**Out of scope for this task:** the `living_room` scene file and any run on the owner's clips; the
matcher (a clip-aware matcher is decided after the exhaustive time is measured); a camera per clip;
tone mapping of HLG footage; `paths` for kind `photos` or for registered capture IDs; any threshold
of §6.2 or §6.4; existing scene files.

---

### Task 7: The `living_room` scene and the local capture (operational, CPU)

**Spec sections:** §6.1, §6.2, §6.4, §6.5 (source, privacy), §8 slice 5, §9. **Acceptance criteria
covered:** S4-A7; part of S4-A11 (no capture file tracked) and S4-A13 (the source and device are in
the scene file).

**Run by the orchestrator** (ruling 25). A reviewer reads the commit.

**Takes from earlier tasks:** a `paths` source, pooled pre-flight with the `join` check, per-clip
registration (Task 6); pre-flight, the registration gate and the lens step (Tasks 1–3).

**Precondition.** The three clips are in `data/captures/living_room/` (git-ignored) and their
sha256 values begin `3eeaec5eb02420a4` (`IMG_1622.MOV`), `aaa604e814f138c2` (`IMG_1624.MOV`),
`5d8f2487e045ed07` (`IMG_1625.MOV`). The owner looked through the clips and stated on 2026-11-24
that nothing sensitive is in view.

**Files**

- Create `configs/scene/living_room.yaml`:

  ```yaml
  # The owner's own place: three loops of one room at three heights, one clip each (S4, ADR-025).
  # The clips stay under data/ (git-ignored); no image of the place enters git.
  private: true
  capture:
    source:
      kind: video
      paths:
        - data/captures/living_room/IMG_1622.MOV   # chest height, 1.40 m (owner, 2026-11-24)
        - data/captures/living_room/IMG_1624.MOV   # above head
        - data/captures/living_room/IMG_1625.MOV   # below knee
      device: iPhone 15, main camera
      target_frames: 720
      max_side: 1280
      min_sharpness: 20.0
      matcher: exhaustive
      camera_model: OPENCV
      undistort: auto
    min_registered_frac: 0.9
    preflight: enforce
  recon: {max_steps: 7000, cap_max: 600000}
  proxy: {segmenter: sam2, align: floor, metric_scale: camera_height, camera_height_m: 1.40}
  rollouts: {n_rollouts: 300}
  ```

  (`proxy.camera_height_clip` is added by Task 9, when the key exists.)
- Modify `docs/runbooks/phone-capture.md`: a section "Own-place findings" with the numbers of
  steps 2 and 4; `Last updated` bumped.

**Steps**

1. Check the three sha256 prefixes. Write the scene file. Run the tests that list scene files
   (`tests/test_stages_and_kaggle.py`, `tests/test_capture_registration.py`) to see that a fifth
   scene file breaks none.
2. `/usr/bin/time -p uv run world2 capture-check --scene living_room`. Record the status, each
   check's status and value, the per-clip rows, the `join` links and the wall time. `fail` stops the
   task: no threshold changes; the finding goes to the orchestrator's ledger and the owner. Each
   `warn` is accepted or not in the session log, with the reason (S4-A7).
3. Commit the scene file alone (`Capture: living_room scene (three clips, private)`), so later
   tasks start from a tree that has it.
4. Run `uv run world2 stage capture --scene living_room` detached (`nohup`, log and pid file in
   the scratch directory, never in the repository). Do not set `KMP_DUPLICATE_LIB_OK`. Limits and
   retries: ruling 33.
5. From `artifacts/capture/living_room/` (`manifest.json`, `metrics.json`, `frames/meta.json`,
   `colmap/`), record as numbers only: frames sampled and kept per clip; `registered_frac` overall
   and per clip; the number and sizes of models; lost stretches; mean reprojection error overall
   and per clip; `camera_model` and its parameters; `max_distortion_px`; `undistorted`; size before
   and after; `valid_area_frac`; stage time.
6. Copy `manifest.json`, `metrics.json` and the pre-flight report into the evidence root as new
   files under `capture/living_room/` (ruling 35).
7. Write the findings in the runbook and commit (`Docs: living_room capture findings`).

**Stop conditions (report to the ledger, then rule).** `registered_frac` under 0.9 after the one
allowed retry; a clip that joins no other clip (its registered fraction is near zero); a per-clip
reprojection error above twice the overall mean (the shared camera does not fit the clip that was
recorded the other way up; a camera per clip is then a ruling); a COLMAP abort.

**Out of scope for this task:** any upload; recon or a later stage; a camera per clip; any
threshold; the capture registry.

---

### Task 8: Report parts and the `S4.*` gates (private page, capture section, GPU-hours)

**Spec sections:** §6.5 (register entries, GPU-hours, source, privacy), §7. **Acceptance criteria
covered:** the code for S4-A10, S4-A11 (numbers-only page) and S4-A13; the register side of S4-A8.

**Takes from earlier tasks:** the capture manifest (`config.source`, `metrics.registered_frac`,
`metrics.n_clips`, the lens metrics of Task 3); rulings 26–30.

**Files**

- Modify `src/world2/eval/report.py`.
- Modify `src/world2/stages.py`: `stage_eval` only (passes `private`).
- Modify `src/world2/cli.py`: the `report` command only (reads `private` from the scene file).
- Modify `configs/gates.yaml` (five entries appended after the S3 block), `docs/03-eval-plan.md` §2
  (five rows appended after the S3 rows), `tests/test_gates.py`
  (`test_committed_register_and_exceptions_load` only).
- Create `tests/test_s4_report.py`.
- Modify `docs/specs/S4-phone-capture.md` §6.1 (`private`, `capture.source.device`) and §6.5 (the
  GPU-hours rule of ruling 30 replaces `[verify]`; the field is `private`), `docs/01-architecture.md`
  (the report's new blocks), `memory/GLOSSARY.md` (private scene; GPU-hours as summed);
  `Last updated` bumped in each.

**`src/world2/eval/report.py`**

- `def collect_capture(artifacts: Path, scene: str) -> dict[str, Any] | None`: from the capture
  manifest found the way `find_metrics` finds a stage. Returns `None` when there is none. Keys:
  `source` (`"own clip"` for `path`, `"own clips (N)"` for `paths`, `"registered clip <ID>"` for
  `capture`; never a file path), `kind`, `device` (or `None`), `n_clips` (1 when absent),
  `camera_model`, `max_distortion_px`, `undistorted`, `valid_area_frac`, `registered_frac`.
- `def gpu_hours(artifacts: Path, scene: str, configs_root: Path) -> dict[str, Any]`: ruling 30.
  Returns `{"per_stage": {stage: hours}, "total": float, "not_found": [stage, …], "rule": str}`;
  hours rounded to 4 places; `total` is the sum of the unrounded values, rounded to 4 places. The
  stages considered are every `configs/kaggle/<stage>.yaml` with a non-null `accelerator`, except
  `smoke`, `fetch_data`, `fetch_models` and `synthetic_dense_alignment` (not part of a scene's chain).
- `collect(...)` adds `report["capture"]` (only when not `None`), `report["gpu_hours"]` and
  `report["private"]` (only when true).
- `to_markdown(..., private: bool = False)` and `write_report(..., private: bool = False)`:
  - a section "Capture" when `report["capture"]` exists, with the lines `Source: <source>`,
    `Device: <device> (as stated in the scene file)` when given, `Lens: <camera_model>, largest
    distortion <x> px, undistorted: yes|no`, `Registered: <percent> of ingested frames`;
  - a section "GPU-hours" when `gpu_hours.per_stage` is not empty: one row per stage, the total,
    the `not_found` list when not empty, and the limits of ruling 30 in one sentence;
  - with `private=True`: no `![`, no `.png` / `.jpg` / `.mp4` reference, no "(images and
    commentary)" link, and the sentence "Numbers only: the scene file sets `private: true`; no
    image of the place is published (ADR-025).";
  - with `private=False` and no capture manifest and no accelerator stage found, the output is
    byte for byte what it is today.
- `stage_eval` passes `private=bool((ctx.cfg.get("scene_meta") or {}).get("private", False))`; the
  `report` command reads the same key from `configs/scene/<scene>.yaml`.

**Register entries** (format of the S3 block; all `milestone: S4`, `scope: scene`,
`binding: false`, `learned_model: false`):

| id | `requires_stage` | comparator | threshold | evidence |
|---|---|---|---|---|
| `S4.registered_frac` | `capture` | `>=` | 0.9 | `{source: capture_manifest, key: metrics.registered_frac}` |
| `S4.real_reloc_position` | `reloc_real` | `<=` | 0.10 | `{source: real_reloc, key: median_position_m}` |
| `S4.real_reloc_rotation` | `reloc_real` | `<=` | 5.0 | `{source: real_reloc, key: median_rotation_deg}` |
| `S4.scale_error` | `scale_check` | `<=` | 0.10 | `{source: scale_check, key: scale_error}` |
| `S4.gpu_hours` | `capture` | `<=` | 6.0 | `{source: eval_report, key: gpu_hours.total}` |

Texts: "share of ingested frames registered in the largest model >= 0.9 [estimate] (logged until
an ADR)"; "real-photo re-localisation, median planar position error <= 0.10 m [estimate] (logged
until an ADR)"; "real-photo re-localisation, median yaw error <= 5 deg [estimate] (logged until an
ADR)"; "scale error against one taped length <= 0.10 [estimate] (v1.1; logged until an ADR)";
"summed T4 hours of the chain, from stage manifests <= 6 [estimate] (logged until an ADR)".

**`docs/03` §2 rows** (columns `ID | milestone | area | Gate | evidence`; each Gate cell shows the
comparator and number the register holds, and ends "logged, not binding until an ADR confirms it"):
`≥ 0.9 [estimate]` (S4-R4), `≤ 10 cm [estimate]` (S4-R7), `≤ 5° [estimate]` (S4-R7),
`≤ 10 % [estimate]` (S4-R10, v1.1), `≤ 6 GPU-h [estimate]` (S4-R8). The estimate tags are in
backticks as in the S3 rows. The `docs/03` header counts are not changed by this task (no report
is regenerated).

**`tests/test_gates.py`**, in `test_committed_register_and_exceptions_load`: add
`s4_gates = [g for g in register if g.id.startswith("S4.")]`, assert its sorted IDs equal
`["S4.gpu_hours", "S4.real_reloc_position", "S4.real_reloc_rotation", "S4.registered_frac",
"S4.scale_error"]`, assert none is binding, and extend the union assertion with the S4 IDs. Nothing
else in that file changes.

**Tests** (`tests/test_s4_report.py`; build the workspace in `tmp_path` by writing manifests, no
stage run)

- `test_private_page_has_no_image_reference`: a report that would carry tiles; with `private=True`
  the page holds none of `![`, `.png`, `.jpg`, `.mp4`, "images and commentary", and holds the
  numbers-only sentence; with `private=False` the page equals the page from the unchanged call.
- `test_private_scenes_have_no_tracked_image`: for every `configs/scene/*.yaml` with
  `private: true`: `git ls-files docs/results/<scene>/` is empty, and no tracked path contains the
  scene name with a suffix in `.png .jpg .jpeg .gif .webp .mp4 .mov .ply .splat .pt`.
- `test_capture_section_names_source_and_lens`: a capture manifest with three `paths`, `device`,
  `camera_model: OPENCV` gives "Source: own clips (3)", the device line and "Lens: OPENCV"; no
  path string from `config.source.paths` appears in the page.
- `test_capture_section_absent_without_manifest`: `collect_capture` returns `None` and the page has
  no "Capture" section.
- `test_gpu_hours_sums_accelerator_stages`: manifests `recon` 3600 s, `eval` 600 s, `reloc_real`
  1800 s → `total == 1.5`, `eval` not in `per_stage`, `rollouts` in `not_found`.
- `test_s4_gates_in_register`: each of the five loads with the scope, stage, comparator,
  threshold, `binding is False` and evidence of the table above.
- `test_registered_frac_gate_reads_the_manifest`: with the pattern of `tests/test_acceptance_s2.py`
  (`ar.build_report` on the committed gate and a `tmp_path` evidence map), a manifest with
  `metrics.registered_frac` 0.95 reads `pass`, 0.80 reads `fail`, and a map whose `stages` lacks
  `capture` reads `not in scope`.
- `test_scale_error_not_in_scope_without_stage`.

**Out of scope for this task:** any acceptance report, README scoreboard or results page (none is
regenerated here); `gates.py`, `acceptance_report.py`, `tests/test_acceptance_report.py`; the
`reloc_real` stage; the evidence map of `living_room`.

Commit: `Eval: private scenes, capture source and lens in the report, GPU-hours sum, S4 gates (logged)`.

---

### Task 9: A local capture to Kaggle, camera height per clip, upright frames

**Spec sections:** §6.1 (amended: `proxy.camera_height_clip`), §6.5, §9 (first Kaggle route).
**Acceptance criteria covered:** the code for S4-A8 (the chain can start from a capture made on
this machine); evidence for S4-A7 (the three heights).

**Takes from earlier tasks:** `frames/meta.json` with `clips: [{name, names, …}]` (Task 6);
rulings 31, 32 and 36.

**Files**

- Modify `src/world2/kaggle/cli.py` (`promote`, new `_promote_folder`, `PROMOTE_EXCLUDE`) and
  `src/world2/cli.py` (the `kaggle promote` command only: option `--from-dir`).
- Create `src/world2/proxy/metric_scale.py`; modify `src/world2/stages.py` (`stage_proxy`: the
  metric-scale block and the diagnostics only).
- Modify `configs/scene/living_room.yaml` (adds `camera_height_clip: IMG_1622.MOV` under `proxy`).
- Create `tests/test_promote_local.py`, `tests/test_metric_scale.py`, `tests/test_portrait_frames.py`.
- Modify `docs/specs/S4-phone-capture.md` §6.1, `docs/02-kaggle-orchestration.md` and
  `docs/runbooks/kaggle-run.md` (promote from a local folder), `docs/01-architecture.md` (proxy
  metric scale); `Last updated` bumped in each.

**Local promote**

- `PROMOTE_EXCLUDE: tuple[str, ...] = ("colmap/database.db", "frames/distorted/")`, paths relative
  to the stage folder; an entry ending `/` is a folder.
- `promote(..., from_dir: Path | None = None)`. With `from_dir`: `output()` is not called; the
  folder must hold a `manifest.json` whose `stage`, `scene` and `status` equal the arguments and
  `done`, else `ValueError` naming what differs; the files are staged without the excluded ones
  and versioned through the same code as a pulled output. Without `from_dir` behaviour is unchanged
  (extract the shared part as `_promote_folder(src: Path, stage: str, scene: str, name: str,
  user: str | None, flat: bool, subdir: str | None, merge: bool) -> Path`, which returns the staged
  folder).
- Before the upload of a `from_dir` promote, every staged `.json`, `.txt`, `.md`, `.log` and
  `.yaml` file is searched for `str(Path.home())`; a hit raises `ValueError` naming the file and
  uploads nothing (ruling 31).
- Before writing the exclusion list, list what `stage_recon`, `stage_proxy` and
  `stage_name_objects` read under `ctx.input("capture")` and confirm none of it is excluded; the
  list goes in the report.
- Use: `uv run world2 kaggle promote --stage capture --scene living_room --dataset
  world2-capture-living-room --from-dir artifacts/capture/living_room`.

**`src/world2/proxy/metric_scale.py`** (pure functions)

- `def clip_camera_heights(heights: Mapping[str, float], clips: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]`:
  `heights` maps a camera name to its height above the floor; one row per clip in order,
  `{"name", "n_cameras", "median_height_m", "min_height_m", "max_height_m"}`, over the clip's
  `names` that have a camera; a clip with no camera gives `n_cameras: 0` and `None` values.
- `def metric_scale_height(heights: Mapping[str, float], clips: Sequence[Mapping[str, Any]] | None, camera_height_clip: str | None) -> float`:
  the median over all cameras when `camera_height_clip` is `None` (today's value, bit for bit);
  else the median over that clip's cameras. `ValueError` when the key is set and `clips` is `None`
  or empty, when no clip has that name (the message lists the names), or when that clip has no
  registered camera.

**`stage_proxy`**: with `metric_scale: camera_height`, the height that divides `camera_height_m`
comes from `metric_scale_height`; `clips` is read from the capture's `frames/meta.json` when it has
the key. When `clips` exists, the manifest gets `diagnostics.clip_heights` (heights after scaling,
rounded to 4 places) and one log line per clip. A scene without the key and without `clips`
produces the same `world_T_recon` as before.

**Tests**

- `tests/test_promote_local.py` (the upload is monkeypatched; nothing reaches the network):
  `test_from_dir_stages_without_excluded` (a folder with `manifest.json`, `cameras.json`,
  `frames/images/00000.jpg`, `colmap/database.db`, `frames/distorted/00000.jpg`: the staged folder
  holds the first three under `artifacts/capture/<scene>/` and not the last two; `output` is never
  called); `test_from_dir_rejects_wrong_manifest` (wrong scene, wrong stage, status `failed`);
  `test_from_dir_rejects_home_path` (a manifest holding `str(Path.home())`: `ValueError`, the upload
  function is never called); `test_promote_without_from_dir_unchanged` (the pulled-output path
  stages the same tree as before the change).
- `tests/test_metric_scale.py`: `test_unset_is_all_camera_median`; `test_clip_median` (three clips
  at 1.4, 2.1, 0.4 → 1.4 for the first clip's name, while the all-camera median differs);
  `test_unknown_clip_and_missing_clips_raise`; `test_clip_heights_rows`;
  `test_proxy_scale_follows_named_clip` (SimRoom capture whose `frames/meta.json` is given two
  clips over its camera names: with the key the scale equals `camera_height_m` ÷ that clip's
  median, and `diagnostics.clip_heights` has two rows; without the key `world_T_recon` equals the
  run with no `clips`).
- `tests/test_portrait_frames.py`: `test_upright_capture_runs_the_cpu_chain` — a SimRoom capture
  with `image_w=48, image_h=64` through recon (a few steps), proxy, name_objects and rollouts with
  the CPU stand-ins: every stage ends `done`, and each rendered or saved frame is 64 high and 48
  wide. If the module cannot stay under 30 s, cover recon, proxy and rollouts and say in the report
  what was left out. A width/height mix-up found this way is fixed in this task with the test that
  shows it; anything larger is reported, not fixed.

**Out of scope for this task:** any upload; the Kaggle chain; a camera per clip; `camera_height_m`
per clip; the scale check of §6.6.

Commit: `Capture: promote a local capture, metric scale from one clip, upright frames test`.

---

### Task 10: Real-photo re-localisation (`reloc_real` stage)

**Spec sections:** §6.7 (output path amended), §6.5 (the stage is part of the chain). **Acceptance
criteria covered:** the code for S4-A9.

**Takes from earlier tasks:** the capture artifact (`cameras.json`, `frames/images/`,
`frames/meta.json` with `clips`); the proxy artifact (`splats.pt` in the world frame,
`scene_program.json` with `world_T_recon`); `report["gpu_hours"]` of Task 8, which counts this
stage once its Kaggle config names an accelerator; ruling 34.

**Files**

- Create `src/world2/eval/relocalize_real.py`.
- Modify `src/world2/stages.py`: new `stage_reloc_real` and its registration only.
- Create `configs/reloc_real.yaml` and `configs/kaggle/reloc_real.yaml`.
- Modify `src/world2/eval/report.py`: `STAGES` gains `"reloc_real"` after `"jepa_plan_eval"`;
  `collect` adds `report["real_reloc"]`; `to_markdown` adds one section.
- `configs/kaggle/eval.yaml` is not changed: a kernel source that does not exist breaks the push of
  every scene without the stage, so Task 11 names the eval kernel's upstream list with `--upstream`.
- Create `tests/test_relocalize_real.py`.
- Modify `docs/specs/S4-phone-capture.md` §6.7 (output path; the finer pass and its numbers),
  `docs/01-architecture.md` (the stage and its contract), `docs/02-kaggle-orchestration.md` and
  `docs/runbooks/kaggle-run.md` (stage table: `reloc_real`, T4, after `proxy`); `Last updated`
  bumped in each.

**`src/world2/eval/relocalize_real.py`** (no GPU import; the renderer is passed in)

- `@dataclass(frozen=True) class RealRelocConfig`: `seed: int = 0`,
  `offset_m: tuple[float, float] = (0.10, 0.25)`, `offset_deg: tuple[float, float] = (5.0, 12.0)`,
  `min_frames: int = 10`, `fine: bool = True`, `fine_xy_m: float = 0.1`,
  `fine_yaw_deg: float = 5.0`, `gain_offset: bool = False`.
- `def planar_pose(cam: Camera) -> np.ndarray`: `(x, y, yaw)` of a world-frame camera; `x, y` is
  the camera centre on the floor plane; yaw is the heading of the optical axis on the floor:
  `f = Rᵀ · [0, 0, 1]`, `yaw = atan2(f_y, f_x)`.
- `def pose_from_planar(p: np.ndarray, ref: Camera) -> Camera`: the camera at planar pose `p` that
  keeps `ref`'s height, pitch, roll, intrinsics and size: `ref` turned about the world z axis by
  `p[2] − planar_pose(ref)[2]` and moved in the plane. `pose_from_planar(planar_pose(c), c)` equals
  `c`.
- `def start_offsets(n: int, cfg: RealRelocConfig) -> np.ndarray`: shape `(n, 3)`, from
  `np.random.default_rng(cfg.seed)`: a distance uniform in `offset_m` along a uniform direction,
  and a yaw whose magnitude is uniform in `offset_deg` (stored in radians) with a random sign.
- `def planar_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]`: planar distance in
  metres and the absolute yaw difference in degrees, wrapped to [0, 180].
- `def run_real_reloc(frames: list[tuple[str, np.ndarray, Camera]], render: Callable[[Camera], np.ndarray], cfg: RealRelocConfig) -> dict[str, Any]`:
  `frames` holds name, the real image and the reference camera in the world frame. Three arms on
  the same frames and the same offsets:
  - `real`: observed = the real image; start = reference + offset.
  - `control_rendered`: observed = `render(reference)`; start = reference + offset.
  - `control_no_offset`: observed = the real image; start = the reference.

  Each arm calls the existing `relocalize(observed, est, render_planar, RelocConfig())` unchanged,
  where `render_planar(p) = render(pose_from_planar(p, reference))`; with `cfg.fine` it then calls
  `relocalize` once more from the first result with
  `RelocConfig(xy_m=cfg.fine_xy_m, yaw_deg=cfg.fine_yaw_deg)`. The error of an arm's frame is
  `planar_error(result, planar_pose(reference))`. With `cfg.gain_offset` the observed image of
  every arm is first fitted to `render(reference)` by one gain and one offset per colour channel
  (least squares); `False` leaves images untouched.
- Output (schema `world2.real-reloc/1`): `schema`, `n_frames`, `frames` (names), `config`
  (the dataclass as a dict, plus the two `RelocConfig`s used), `seconds`, and per arm under
  `arms.<name>`: `median_position_m`, `worst_position_m`, `median_rotation_deg`,
  `worst_rotation_deg`, `per_frame` (name, `position_m`, `rotation_deg`, `start_position_m`,
  `start_rotation_deg`, `n_renders`). `arms.control_no_offset` adds `within_one_step_share`: the
  share of frames at most 0.1 m and 5° from the reference. Top-level `median_position_m` and
  `median_rotation_deg` copy the `real` arm (they are what the gates read). `status` is `"ok"`, or
  `"too_few_frames"` when `len(frames) < cfg.min_frames`: then no arm runs and both top-level
  medians are `None`.

**`stage_reloc_real`**

- Inputs through `ctx.input`: `capture` (`cameras.json`, `frames/images/`, `frames/meta.json`) and
  `proxy` (`splats.pt`, `scene_program.json`).
- Held-out frames: the same `ColmapDataset(..., split="val", val_every=…)` call the recon stage
  makes, with the recon stage's `val_every` and image-size settings read the way recon reads them,
  so the frames are ones recon never trained on. State in the report which lines were mirrored.
- Cameras go to the world frame with `world_T_recon` as `stage_name_objects` does. Confirm from the
  proxy stage's code that `splats.pt` holds the whole splat (not objects only); if it does not,
  stop and report.
- Renderer: `get_renderer(ctx.cfg.get("renderer", "auto"))`; its name is stored under `renderer`.
- `configs/reloc_real.yaml`: `seed: 0`, `min_frames: 10`, `max_frames: 40` (evenly spaced over the
  held-out frames when there are more), `fine: true`, `gain_offset: false`, `renderer: auto`.
- Writes `real-reloc.json` in the stage folder (plus `scene` and, per frame, the clip name when
  `meta.json` has `clips`); the stage metrics are `median_position_m`, `median_rotation_deg`,
  `n_frames`, `seconds`; `diagnostics.controls` holds the medians of both controls and
  `within_one_step_share`. No image is written.
- `status: "too_few_frames"` still ends the stage `done` (the gate then reads `pending`, the finding
  is in the file).

**`configs/kaggle/reloc_real.yaml`**: `accelerator: NvidiaTeslaT4`, `timeout_s: 3600`,
`dataset_sources: [world2-src, world2-wheels]`, `upstream: [proxy]`. The capture dataset is mounted
with `--dataset` at push time (Task 11).

**Report**: `report["real_reloc"]` (when the stage's `real-reloc.json` is found) holds the three
arms' medians and worsts, `n_frames`, `within_one_step_share` and `status`; the page gets a section
"Real-photo re-localisation" with one row per arm and the sentence "Reference poses are COLMAP's;
the start is the reference moved 0.10–0.25 m and 5–12° in the plane." A report without the stage has no
`real_reloc` key and no page section; its GPU-hours block lists `reloc_real` under "Not found (listed, not
counted)", as it does every accelerator stage outside the scene's chain.

**Tests** (`tests/test_relocalize_real.py`; SimRoom, CPU renderer at 64 × 48, module-scoped
fixtures, under 30 s)

- `test_planar_roundtrip_keeps_height_pitch_roll`: for SimRoom cameras and a pitched, rolled one,
  `pose_from_planar(planar_pose(c), c)` equals `c` within 1e-9; a planar move changes neither the
  camera height nor the angle between the optical axis and the floor.
- `test_start_offsets_in_range_and_seeded`: 200 draws: every distance in [0.10, 0.25], every yaw
  magnitude in [5°, 12°], both signs present; same seed same array, another seed another array.
- `test_planar_error_wraps_yaw`: 179° against −179° is 2°.
- `test_holdout_is_recon_val_split`: the names the stage picks equal the names of
  `ColmapDataset(..., split="val")` built the way recon builds it, and share none with `train`.
- `test_control_rendered_recovers_offset`: three SimRoom views, `render` = the CPU renderer on the
  fixture's splat: the `control_rendered` medians are at most 0.1 m and 5°. If the stand-in cannot
  reach that, report the value measured and keep the assertion at what the spec says; do not loosen
  it without a ruling.
- `test_control_no_offset_within_one_step`: `within_one_step_share == 1.0` when the observed image
  is the render at the reference.
- `test_output_schema_and_too_few_frames`: every key above is present; nine frames with
  `min_frames=10` give `status == "too_few_frames"` and both top-level medians `None`.
- `test_gain_offset_applies_to_every_arm`: an observed image scaled by 0.8 and shifted by 10 gives,
  with `gain_offset=True`, the errors of the unscaled run within 1e-6 in every arm.
- `test_stage_reloc_real_on_simroom`: the stage on a SimRoom workspace (`min_frames: 2`) ends
  `done`, writes the file with the schema, the manifest metrics hold both medians, and no image
  file is in the stage folder.
- `test_real_reloc_gates_read_the_file` (pattern of `tests/test_acceptance_s2.py`): 0.08 m / 4.0°
  read `pass`, 0.12 m / 6.0° read `fail`, `None` reads `pending`.

**Out of scope for this task:** any change to `relocalize` or `RelocConfig`; any threshold; a
Kaggle run; the evidence map; the scale check.

Commit: `Eval: real-photo re-localisation stage (reloc_real)`.

---

### Task 11: The chain on the free T4, the evidence map and the acceptance report (operational)

**Spec sections:** §6.5, §6.7, §7, §9. **Acceptance criteria covered:** S4-A8, S4-A9, S4-A10;
part of S4-A11 (private dataset, private kernels).

**Run by the orchestrator** (ruling 25). A reviewer reads the commit.

**Takes from earlier tasks:** the capture artifact of Task 7; `promote --from-dir` and
`camera_height_clip` (Task 9); the report parts and gates (Task 8); `reloc_real` (Task 10).

**Precondition.** Tasks 7–10 are complete and reviewed; `make check` passes at HEAD; the tree is
clean. `OUT` below is the evidence root of ruling 35; it is named on the command line only.

**Steps**

1. Read the account state before anything is pushed: the GPU quota left this week (the command or
   page is found at run time and noted), the current versions of `world2-src`, `world2-wheels` and
   `world2-models`, and whether a kernel of another scene is running (the account is shared). Write
   them in the ledger.
2. `make kaggle-src`; note the new version `N`; every push below carries `--pin world2-src=N`.
3. Look through `artifacts/capture/living_room/` as it will be staged: the file list, the sizes,
   and no home directory path in any text file. Then
   `uv run world2 kaggle promote --stage capture --scene living_room --dataset world2-capture-living-room --from-dir artifacts/capture/living_room`.
   Check on Kaggle that the dataset is private.
4. Render the `recon` kernel and check `"is_private": "true"` in its metadata before the first push.
5. Push and wait, one stage at a time, in this order; each push names
   `--dataset world2-capture-living-room` where the stage reads the capture:
   `recon` (capture), `proxy` (capture), `name_objects` (capture), `rollouts`, `jepa_features`,
   `jepa_train`, `jepa_plan_eval`, `reloc_real` (capture), `eval`. `reloc_real` may be pushed as
   soon as `proxy` is done, beside `rollouts`. Wait with
   `uv run world2 kaggle status --stage <stage> --scene living_room --poll`.
6. After each stage, pull text only:
   `uv run kaggle kernels output shengruan/world2-<stage>-living-room -p "$OUT/kaggle/living_room/<stage>" -o --file-pattern '.*\.(json|md|log)$'`.
   If the installed CLI has no pattern option, pull into a scratch folder, copy the `.json`, `.md`
   and `.log` files to the evidence root and delete the scratch folder. No image, splat or weight
   file is kept on this machine outside the scratch folder.
7. After `proxy`: read `diagnostics.clip_heights`. The order must be below knee < chest < above
   head with the chest clip at 1.40 m; record the three medians. If the order differs from the
   owner's description, stop and rule (the clip named in `camera_height_clip` may be the wrong one).
8. Cut rule (§9): when `recon` + `proxy` + `name_objects` have used more than 3.0 GPU-hours,
   `rollouts` is pushed with `-o rollouts.n_rollouts=150`. A stage that fails is read from its log,
   fixed by an implementer when the cause is code (its own brief, review, a new `world2-src`
   version), and pushed once more; the extra session is counted beside `S4.gpu_hours` in the
   findings, since the manifests hold the last session only (ruling 30).
9. `reloc_real`: when the `control_rendered` median misses 0.10 m or 5°, the method is at fault,
   not the scene; record it and do not re-run. When the control passes and the `real` arm misses,
   one re-run with `-o reloc_real.gain_offset=true` is allowed (the fit applies to every arm); both
   results are kept and reported. A miss after that is a finding (S4-A9).
10. `eval` is pushed with `--upstream recon,proxy,name_objects,rollouts,jepa_features,jepa_train,jepa_plan_eval,reloc_real`,
    `--dataset world2-capture-living-room` and `-o kernel_versions.<stage>=<V>` for each stage.
    Before `S4.gpu_hours` is read, `gpu_hours.per_stage` must hold `recon`, `proxy`, `rollouts`,
    `jepa_features`, `jepa_train`, `jepa_plan_eval` and `reloc_real`.
11. Write `configs/evidence/living_room.yaml` in the shape of the garden map: `scene: living_room`,
    `kind: real`, `stages: [capture, recon, proxy, name_objects, rollouts, jepa_features,
    jepa_train, jepa_plan_eval, reloc_real, eval]` (no `scale_check`, no refiner stage, no `edit`),
    `synthetic: simroom`, and `sources` for `capture_manifest`, `real_reloc`, `eval_report` and the
    per-stage metrics, each with `base: evidence` and a path under `kaggle/living_room/` or
    `capture/living_room/`. No absolute path.
12. `uv run world2 acceptance --scene living_room --evidence-root "$OUT"`; the report goes to
    `docs/results/living_room.acceptance.json`. Read every gate: each scene gate passes, or is
    listed failed with its evidence (S4-A8). A binding milestone gate that fails on this place is a
    measured result to report; nothing is tuned. Then `make docs-sync` and `make check`.
13. The three older reports are regenerated only if `world2 acceptance --verify` passes for them
    from this tree; otherwise they are left as they are and that is recorded.
14. Read the quota again; write before, after and `gpu_hours.total` in the ledger.
15. Commit the evidence map, the acceptance report and the generated blocks
    (`Eval: living_room evidence map and acceptance report`).

**Rules.** The free T4 only. Nothing public: dataset and kernels private. If something sensitive
turns up in any output, the dataset version and the kernel outputs are deleted and the owner is
told before anything else (§9). No kernel of another scene is stopped or re-run.

**Out of scope for this task:** the results page (Task 12); any threshold; the refiner; a second
place; the scale check.

---

### Task 12: Results page, documents, ADR-039, close-out

**Spec sections:** §7 (S4-A11, S4-A12, S4-A13), §8 slice 7. **Acceptance criteria covered:**
S4-A12; the page side of S4-A11 and S4-A13.

**Takes from earlier tasks:** the pulled eval `report.json` and the acceptance report (Task 11);
the capture findings (Task 7); the private page (Task 8).

**Files**

- Create `docs/results/living_room.md` (generated) and, when `world2 report` writes one beside the
  page, `docs/results/living_room.json`.
- Modify `README.md` (generated scoreboard block only, through `make docs-sync`).
- Modify `docs/runbooks/phone-capture.md` ("Own-place findings" in its final form: the capture,
  the three heights as measured, what the pre-flight warned about and whether the warning was
  right, the chain's stage times, the re-localisation result with both controls).
- Modify `docs/01-architecture.md` only where a check finds lens handling, the registration gate,
  several clips, `reloc_real` or the private page missing or out of date.
- Modify `docs/03-eval-plan.md` (header state sentence gains `living_room`'s counts; results
  tables gain the scene where they list scenes), `docs/05-prd.md` only where it states S4's
  state, `docs/specs/S4-phone-capture.md` (Status; §7 with each criterion's state; the `[verify]`
  marks this run settled), `CLAUDE.md` ("Current phase"), `memory/GLOSSARY.md` (terms new in S4
  not yet there).
- Modify `memory/DECISIONS.md`: append ADR-039, status proposed.
- Modify `memory/SESSION_LOG.md`: one entry (see below).

**Steps**

1. `uv run world2 report --json "$OUT/kaggle/living_room/eval/<path>/report.json" --scene living_room --out docs/results/living_room.md --acceptance docs/results/living_room.acceptance.json --eval-kernel shengruan/world2-eval-living-room --eval-version <V> --evidence-map configs/evidence/living_room.yaml`,
   then `make docs-sync` and `make docs-check`.
2. Check the page by test and by eye: no image reference, the numbers-only sentence, the Capture
   section naming source and lens (S4-A13), the GPU-hours section, the re-localisation section, the
   gate block. `git ls-files` shows no capture file and no image under the scene's name (S4-A11).
3. **ADR-039 (proposed): S4 thresholds as measured on `living_room`.** For each of
   `S4.registered_frac`, `S4.real_reloc_position`, `S4.real_reloc_rotation`, `S4.gpu_hours`: the
   `[estimate]` threshold, the value measured, and a recommendation (confirm as binding, keep
   logged, or change with the reason). `S4.scale_error` stays for v1.1. It also records the
   rulings that changed a contract: several clips as one source (ruling 24), `private` (28), the
   GPU-hours rule (30), the capture dataset route (31), `camera_height_clip` (32), `reloc_real`
   and its finer pass (34), and S4's own register entries (26). One capture does not set a
   threshold: the ADR proposes, the owner decides.
4. Session log entry: what was built; the pre-flight warnings and for each "accepted" with the
   reason (S4-A7); the owner's statement of 2026-11-24 that they looked through the clips and
   nothing sensitive is in view (S4-A11); quota before and after; what is open (the rehearsal of
   Task 5 if the drive stayed away, the scale check, the second place).
5. `make check` and `make e2e-cpu`; commit
   (`Docs: living_room results page, S4 findings, ADR-039 (proposed)`).

**Rules.** Generated blocks are not edited by hand. A number on a page comes from a pulled file,
never from memory or from a log line read by eye. No path of this machine in a committed file.

**Out of scope for this task:** accepting ADR-039; any merge or push; S6 (360 footage); the scale
check and the second place (v1.1).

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
| S4-A7 team capture passes pre-flight and registration | Task 6 (several clips), Task 7 (the capture); the three heights are read in Task 11 |
| S4-A8 chain capture → eval, acceptance report | Tasks 8 and 9 (code), Task 11 (the run) |
| S4-A9 real-photo re-localisation | Task 10 (code), Task 11 (the run) |
| S4-A10 summed GPU-hours ≤ 6 | Task 8 (the sum), Task 11 (the value) |
| S4-A11 privacy evidence | Task 7 (nothing tracked), Task 8 (numbers-only page), Task 11 (private dataset and kernels), Task 12 (session log) |
| S4-A12 results page, docs/01, runbook, ADR | Task 12; docs/01 parts and the runbook start in Tasks 1–4 |
| S4-A13 report names source and lens | Task 8 (code), Task 12 (the page) |
| S4-R14 paid compute option | out of the development plan (ADR-027, ADR-028; spec §8 slice 8) |
