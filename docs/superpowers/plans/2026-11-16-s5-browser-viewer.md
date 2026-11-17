# S5 — Browser viewer: implementation plan (v2)

- **Status:** v2, 2026-11-16. It replaces `plan-draft.md` and applies `plan-review-1.md` and
  `plan-review-1-addendum.md`, both binding; patched in place after `plan-review-2.md` (findings 1–8 and two
  addenda); scoped re-check passed 2026-11-16; accepted for the build. Not built. The review, check and notes files
  named here are in the git-ignored workspace `.superpowers/sdd/2026-11-16-s5-browser-viewer/` of the main checkout.
  - Slices 1–4 and 6 of spec §7 are planned in full.
  - Slice 5 (edit, round trip, edited-world export) waits on S3. S5 Tasks 7, 12, 8 and 10 start only after the
    controller has merged `s3/object-edit` into `s5/browser-viewer`, once S3 Tasks 1–5 are review-clean.
  - Room steps are controller or owner steps: the bake-off room figures, S5-A9 on the room, S5-A10, INT-1 and the
    A11 Node-free run.
- **Last updated:** 2026-11-16
- **Related:**
  - `docs/specs/S5-browser-viewer.md` (the binding spec; read at `4350654`);
  - `docs/05-prd.md` (FR-G1…G5, NFR-2, NFR-3, NFR-4, §8 v1.0 DoD item 4, §11 Q8);
  - `memory/DECISIONS.md` (ADR-015, ADR-021, ADR-022, ADR-025, ADR-026);
  - `.superpowers/sdd/2026-11-16-s3-object-edit/plan-v3.md` (the S3 contract, not built, and not yet through its own
    check). In this plan every S3 name carries the tag **(S3 contract, not built)** the first time a section uses
    it.
  - `plan-review-1.md`, `plan-review-1-addendum.md`, `plan-check-codex.md` (the rulings and findings);
  - `plan-v2-notes.md` (next to this file): one row per ruling, the probe output and the new findings.

**Spec:** `docs/specs/S5-browser-viewer.md`. Where this plan and the spec disagree, the spec wins. A design ruling
below may fill a hole in the spec or depart from its text. When it does, the task that implements it amends the
named spec sentence in the same commit, so the spec stays the source of truth.

No threshold in the spec, the PRD or `docs/03` changes.

Line references are to files at `4350654`. Every existing Python symbol this plan names was imported and checked
by a scratch probe (`plan-v2-notes.md` §3, 0 names unconfirmed).

## Context

S5 turns one world's artifacts into a static folder that a browser opens. In it, a person can:
- look around;
- replay a recorded rollout in step with its poses;
- move an object to produce an S3 edit file.

There is no server, no physics and no outbound request.

Today nothing of S5 exists at `4350654` (probe):
- there is no `src/world2/viewer/` and no `viewer/`;
- there are no make targets for the viewer;
- CI has no Node step.

S3 (object edit) is planned (v3) and not built: `world2.proxy.edit` does not import at `4350654`.

**The room inputs are pulled.** They sit in `out/s5/room-inputs/` in the main tree, which is git-ignored and
read-only for every task:

| Root (contains `artifacts/`) | Kernel, version | Used for |
|---|---|---|
| `out/s5/room-inputs/proxy-v2/` | `world2-proxy-mipnerf360-room` v2 | program (geometry identity) and `splats.pt` |
| `out/s5/room-inputs/name_objects-v3/` | `world2-name-objects-mipnerf360-room` v3 | label overlay (ruling 6) |
| `out/s5/room-inputs/rollouts-v6-v2/` | `world2-rollouts-mipnerf360-room-v6` v2 | rollouts `r00000`…`r00004` (5 of 300) |

The sizes are 149 MB, 7.2 MB and 23 MB.

Every room command sets this exact value (one line, `:`-separated):

```
WORLD2_INPUT_ROOTS=/Users/Sheng/2026VibeCode/Nov/World2/out/s5/room-inputs/proxy-v2/artifacts:/Users/Sheng/2026VibeCode/Nov/World2/out/s5/room-inputs/name_objects-v3/artifacts:/Users/Sheng/2026VibeCode/Nov/World2/out/s5/room-inputs/rollouts-v6-v2/artifacts
```

It also passes `--workspace out/s5/room-ws`, a fresh empty folder.

- `input_roots` puts the workspace's `artifacts/` first, then the Kaggle mounts, then the `WORLD2_INPUT_ROOTS`
  entries split on `os.pathsep` (`artifacts.py:25–36`).
- `find_input` takes the first candidate whose manifest is `done` (`:39–61`).
- An empty workspace therefore cannot shadow the pulled inputs.
- A probe resolved all three stages this way with `require_done=True`.

**The room bundle program (addendum §3).**
- **Geometry identity: proxy v2.** The five rollouts record `program_sha = 249f48bb…6704`. That is proxy v2 hashed in
  the `pre-adr015` form (ruling 9), so the tracks attach to proxy v2. Today's `sha()` of proxy v2 is
  `16d3e45f…7abc`, which is the bundle's `program_sha`.
- **Names: name_objects v3, as a label overlay.** The probe shows the two programs are identical once the
  naming-only fields are set aside: `True`. The bundle records `labels_program_sha = bc024853…e702`.
- Name_objects v3 cannot be the bundle program: 23 of its objects have `cls_source == "clip"`, so the legacy form
  does not apply and no rollout matches it.

## Global Constraints

These bind every task. They are copied from the spec, `CLAUDE.md`, the owner's decisions and the review.

- **Specs are the source of truth.** When code diverges from a doc, the doc changes in the same commit. Every doc
  keeps its header block (Status / Last updated / Related), and an edited doc gets its `Last updated` bumped.
- **Thresholds are kept exactly as written:**
  - S5-A2: 1e-5;
  - S5-A4: 0.5 px;
  - S5-A8: 1 mm and 0.1°;
  - S5-A9: 2 px;
  - S5-A10: ≥ 30 frames/s, ≤ 10 s and ≤ 100 MB, all `[estimate]`.

  A test that cannot meet one is reported, never loosened.
- **Real data never goes in git.** Nothing under `data/`, `artifacts/` or `out/` is committed.
  - A bundle holds a splat, so a bundle of a real place is an image of that place (ADR-025). No bundle, `.ply`,
    rollout video, screenshot or bench capture of a real scene is committed.
  - Committed fixtures are SimRoom-only and synthetic.
  - `docs/results/viewer.json` holds numbers, hashes and device strings only: no image and no absolute path.
  - Test outputs go under `tmp_path` or a fresh folder under `viewer/.e2e/`, which is git-ignored.
- **No publishing.** No task pushes, uploads, hosts or publishes anything:
  - no `git push`, Kaggle push or upload, `npm publish` or deploy;
  - serving is on `127.0.0.1` only (ruling 18).

  The repo stays private and no licence is chosen (ADR-026).
- **The room inputs are read-only.** No task writes under `out/s5/room-inputs/`. The output guard (ruling 13)
  refuses it.
- **Branch and order (A3).**
  - The S5 branch is `s5/browser-viewer`, started from `4350654`.
  - Before Task 7, the controller **merges** `s3/object-edit` into it (a merge, not a rebase), once S3 Tasks 1–5 are
    review-clean.
  - Tasks name the S3 task they need. No S5 test skips on S3 (ruling 25).
- **Two checks, kept apart.**
  - `make check` stays Node-free (S5-R9, NFR-2): no target it runs may call `node`, `npm`, `npx` or anything under
    `viewer/`.
  - The web checks live only in `make viewer-check` and `make viewer-e2e`.
  - From Task 3 on, `make viewer-check` passes at the end of every task, and each task lists it in its commands.
- **CPU budget (C1).**
  - S5's Python tests in `make check` cost at most **10 s for P0** on the development Mac (the table at the end;
    the tests without a `slow` mark sum to 9.9 s, the `slow`-marked `viewer_edit_ws` run adds about 4 s
    `[estimate]` and is counted by INT-1, and P1 adds 0.5 s — review 2 addendum).
  - The SimRoom workspace is built **once per session**, by the session fixture `viewer_ws` in
    `tests/viewer/conftest.py` (ruling 26).
  - Every new test that takes 3 s or more carries `@pytest.mark.slow`.
  - Every task report includes `uv run pytest tests/viewer -q --durations=10` and the pytest wall time before and
    after.
  - The cross-spec fix is controller item **INT-1**, not an S5 task, and S5-A11 stays `pending` until INT-1 has a
    measurement.
- **Python.**
  - GPU stacks are imported lazily. The exporter needs only numpy, torch (CPU) and pydantic, which are all core
    dependencies.
  - No test downloads anything.
  - Style is 120 columns with type annotations on every function; `ruff check`, `ruff format --check` and `mypy`
    pass.
  - New behaviour gets a CPU test that fails before the change.
- **Web dependencies and network fetches (A5).**
  - `npm install` runs only inside `viewer/`, with no global install and no `sudo`.
  - Every version is pinned exactly in `viewer/package.json`, with no `^` and no `~`. `viewer/package-lock.json` is
    committed, and every later install is `npm ci`.
  - No version younger than 14 days on the day it is installed. The task report records each package's publish
    date (`npm view <pkg>@<ver> time --json`).
  - Installs use `--ignore-scripts`. If a package needs its install script, the implementer names it and stops for
    a ruling.
  - The `npm audit` output goes in the task report.
  - `npx playwright install chromium` is approved. It downloads into the user cache (about 150 MB), not the repo.
  - Allowed packages, and nothing else without a ruling:
    - runtime: `three`, the bake-off winner (default candidate `@sparkjsdev/spark`) and `ajv` (build-time only,
      ruling 14);
    - dev: `vite`, `typescript`, `vitest`, `@biomejs/biome`, `@playwright/test` and `@types/three`.
  - `viewer/package.json` has `"private": true` and `"license": "UNLICENSED"` (A11).
- **Conventions.**
  - `cameras.json` (OpenCV, `R` world→camera, `t`, `fx fy cx cy w h`) and `wxyz` quaternions stay the repo's
    conventions.
  - The bundle keeps them. Conversion happens only in the viewer's loader and its convention module (spec §5.3,
    §9).
  - The world frame is z-up with the floor at z = 0.
- **Stage artifacts are read-only.**
  - Upstream artifacts are reached only through `find_input`. The exporter never calls `Workspace.stage_dir`, which
    creates folders by default (`paths.py:93–97`).
  - It writes nothing under any input root or `artifacts/`.
- **Commits.**
  - One commit per task, with files staged by name (never `git add -A` or `git add .`).
  - `.claude/`, `skills-lock.json` and `.github/CODEOWNERS` stay untracked.
  - Subjects carry a component prefix: `Viewer:` for the exporter and the viewer, `Docs:` for docs-only commits,
    `CI:` for Task 11.
  - `make check` and `make e2e-cpu` pass before every commit, and `make viewer-check` too from Task 3 on.
  - `make e2e-cpu` is the repository's existing target: its `out/e2e` is that target's regenerated build output,
    not evidence, and rewriting it is allowed; M2 (a fresh folder per run) binds only the viewer's own browser runs
    under `viewer/.e2e/` (review 2, finding 1; as S3 review 2, I9).
- **ADRs (A13).** S5 owns ADR-032…034:
  - ADR-032: the bundle format (Task 1);
  - ADR-033: the splat library (Task 4);
  - ADR-034: not used by this plan. Task 9's report says so, so the controller can note it in the ledger.

  ADRs are append-only. `memory/SESSION_LOG.md` is appended by the controller, not by tasks.
- **Shared files.**
  - In `src/world2/cli.py`, the `Makefile` and `.gitignore`, add only new, self-contained blocks; do not reorder or
    reformat existing ones.
  - S3 also edits `cli.py` and `tests/conftest.py`. **S5 never touches `tests/conftest.py`.** Its fixtures live in
    `tests/viewer/conftest.py`. A probe showed that a nested `conftest.py` without `__init__.py` works next to the
    root one under pytest 9.2.0, as `tests/gpu/` already does.

## Design rulings

Each ruling says what is decided and, where it matters, the cost if it is wrong. **(spec amendment)** marks a
ruling that changes a spec sentence; the task named in the ruling makes the amendment.

1. **Where the code lives.**
   - The Python exporter is `src/world2/viewer/`, with these modules:
     - `bundle.py`: the bundle model and the export;
     - `programs.py`: hash matching, legacy forms and the label overlay (rulings 6 and 9);
     - `guard.py`: the output-path guard (ruling 13);
     - `tracks.py`: the rollout enumerator and rollout → JSON;
     - `conventions.py`: the golden fixture;
     - `corners.py`: the expected box-corner pixels;
     - `schema.py`: the edit JSON schema;
     - `edited.py`: `--edit NAME` (Task 12);
     - `results.py`: bench records and the results page;
     - `workspace.py`: the SimRoom test workspace.
   - The CLI is a `viewer` sub-typer added with `app.add_typer`, following the `kaggle_app` precedent
     (`cli.py:16–17`).
   - The web viewer is `viewer/`, a TypeScript project with its own `package.json` and lockfile (spec §5.4).
   - The Python tests live in `tests/viewer/`, with their own `conftest.py`.
2. **Package manager: npm.**
   - One lockfile, `package-lock.json`, follows the A5 rules.
   - `engines.node` is `>=22.12`, Vite's floor; this Mac has 24.10.
3. **Build and tests: Vite + TypeScript + Vitest, with Biome for lint and format.** `tsc --noEmit` is the type
   check. **TypeScript (A12):** try 7.0.2. After one failed attempt, pin 6.0.3. Task 3's commit body records which,
   and why.
4. **Splat library: chosen by the bake-off (Task 4).**
   - The candidates are:
     - Spark (`@sparkjsdev/spark` 2.4.0), the default;
     - GaussianSplats3D (`@mkkellogg/gaussian-splats-3d` 0.4.7);
     - PlayCanvas (`playcanvas` 2.24.1).
   - The versions are the draft's; the 14-day rule applies at install.
   - The viewer reaches the library only through `viewer/src/render/backend.ts`. Its operations are
     `loadPiece(url, id)`, `setPieceMatrix(id, m4)`, `render(camera)` and `gaussianCount()`.
   - **Headless criterion (I8).** A candidate qualifies only if headless Chromium, with software rendering
     (`--use-angle=swiftshader --enable-unsafe-swiftshader`), draws the SimRoom bundle with the canvas not blank
     (more than 1 % of pixels differ from the clear colour) within **20 s** of navigation `[estimate]`.
   - A candidate that cannot do this is not chosen. If none can, the implementer reports **BLOCKED** and the
     controller rules.
   - The not-blank smoke assertion is never dropped. S5-A7 is not claimed without it.
5. **Bundle layout and `bundle.json` (spec amendment, §5.1 lines 101–117 and 128; ADR-032).**
   - **Formats.** Splat pieces are binary little-endian 3DGS `.ply`, as `GaussianSet.save_ply` writes them. The
     layout is x y z, nx ny nz, f_dc_0..2, f_rest_*, opacity, scale_0..2, rot_0..3, all float32. Everything else
     is JSON.
   - **Size.** One Gaussian takes 68 B at SH 0 and 248 B at SH 3. The room's 600,000 Gaussians therefore take about
     40.8 MB at SH 0, against about 149 MB at SH 3 `[estimate]`. This is why `--sh-degree` defaults to 0.
   - `bundle.json`, schema `world2.viewer-bundle/1`, in pydantic with `extra="forbid"`:

     ```json
     {"schema": "world2.viewer-bundle/1", "scene": "simroom",
      "program": "program.json", "program_sha": "<today's sha() of the bundle program>",
      "labels": null,
      "labels_status": "applied | no_naming_stage | refused: <reason>",
      "splat": {"source_count": 4118, "count": 4118, "max_gaussians": null, "sh_degree": 0, "sh_degree_source": 0},
      "pieces": [{"id": -1, "file": "pieces/background.ply", "count": 0}],
      "objects": [{"id": 7, "name": "box", "cls": "box", "cls_source": "prior", "cls_confidence": null,
                   "mobility": "dynamic", "source_count": 0, "count": 0, "drawn": true,
                   "movable": true, "not_movable_reason": null}],
      "rollouts": [{"name": "r00000", "file": "tracks/r00000.json", "frames": 8, "blocked_steps": 0,
                    "program_sha_recorded": "<64 hex>", "program_sha_form": "current | pre-adr015",
                    "media": null, "origin": "rollouts | edit-drive-after"}],
      "rollouts_note": null,
      "edit_enabled": true, "edit_disabled_reason": null,
      "files": {"<relative path>": "<sha256>"},
      "viewer": null,
      "source": {"proxy_manifest_sha": "...", "rollouts_manifest_sha": "...", "name_objects_manifest_sha": null,
                 "edit": null, "commit": "<git_commit()>"}}
     ```

   - **`labels`** is either `null` or `{"file": "labels.json", "labels_program_sha": "<sha>"}`.
   - **`pieces`** lists what is drawn: the background first, then objects with `count > 0`, in `program.objects`
     order.
   - **`objects`** lists every program object with its source and bundle counts (ruling 7).
   - **`files`** maps every data file (pieces, program, labels, tracks, media) to its `sha256_file`.
   - **`viewer` (I10)** is `null` for `--data-only`. Otherwise it is
     `{"files": {"<path>": "<sha256>"}, "lock_sha256", "build_commit", "build_dirty"}`:
     - `files` covers every copied file of `viewer/dist/`;
     - the last three come from `viewer/dist/build-info.json`, which `npm run build` writes (Task 3);
     - export exits 2 when `build-info.json` is missing.
   - **The bundle hash** has one definition everywhere: **`sha256_file(bundle.json)`**.
     - It covers the data, through `files`.
     - It covers the viewer block, through `viewer.files`, `lock_sha256`, `build_commit` and `build_dirty`. So the
       same data under a different viewer build has a different bundle hash, as intended, because the bench
       measures the executable viewer.
     - `bundle.json` holds no timestamp and no absolute path, so the same inputs and the same build give the same
       hash.
   - `bundle.json` is written last and atomically: the bundle is assembled in a sibling temporary folder, then
     renamed into place (ruling 13). A half-written bundle has no `bundle.json`, and the viewer refuses it.
6. **What the exporter reads (A4, addendum §3).**
   - **Proxy** (`find_input("proxy", scene, ws, require_done=True)`): `scene_program.json` and `splats.pt`. This is
     the bundle program, the geometry identity.
   - **Rollouts** (`find_input("rollouts", scene, ws, require_done=True)`): rollout folders, through the viewer's
     own enumerator (ruling 8).
   - **Name_objects, when found** (`find_input("name_objects", scene, ws, require_done=True)`): read for the label
     overlay only. `labels_compatible(geom, named)` in `programs.py` compares the two programs'
     `model_dump(mode="json")` with these fields removed from every object: `cls`, `name`, `cls_source`,
     `cls_confidence`.
     - These are the fields `run_naming` writes (`proxy/naming.py:332–391`). A named object gets all four. An
       unnamed object gets only `cls_confidence`.
     - `stage_name_objects` (`stages.py:1201–1238`) saves that program and records `program_sha` and
       `source_program_sha`.
     - With `apply_priors` (default `false`, `configs/name_objects.yaml:13`), naming also writes `mass` and
       `friction[0]`. Those are physics fields, not naming-only, so the check fails and no names are applied.
     - If the check passes, `labels.json` holds `{id: {name, cls, cls_source, cls_confidence}}`, and
       `labels_status` is `applied`.
     - If no name_objects output exists, `labels_status` is `no_naming_stage`.
     - If the check fails, the export goes on without names, `labels_status` is `refused: <first differing path>`,
       and the CLI prints it.
   - The workspace is `--workspace` (default `Workspace.default()`), as `world2 stage` takes it (`cli.py:21–22`).
   - *Cost if wrong:* names missing on the room, never wrong geometry.
7. **Pieces, names and what can be moved (I6).**
   - **Each object entry carries:**
     - `id`, `name`, `cls`, `cls_source`, `cls_confidence` (from the overlay when applied, else from the program),
       and `mobility`;
     - `source_count`: its Gaussians in the source splat, before the cap;
     - `count`: its Gaussians in the bundle;
     - `drawn`: whether `count > 0`;
     - `movable` and `not_movable_reason`.
   - **Moves are disabled, with the reason shown, for:**
     - `articulated` objects: S3 refuses the move (S3 v3 ruling 9 and `apply_edits` check 3, **(S3 contract, not
       built)**);
     - objects with `source_count == 0`: S3's `edit_splats` raises `EditError("object <id> has no Gaussians in the
       splat")` (S3 v3 line 317, **(S3 contract, not built)**).
   - **An object emptied only by the cap** (`source_count > 0`, `count == 0`) stays movable. The list marks it
     "not drawn at this detail level", and its box still shows.
   - **The other S3 rejections cannot occur from the viewer**, by construction (S3 v3 Task 1 checks, **(S3 contract,
     not built)**):
     - hash: `base_program_sha` is the bundle's `program_sha`, which is the proxy program's `sha()` that
       `world2 edit` checks;
     - scene: the exporter refuses `program.name != --scene`;
     - unknown ID: only program IDs are offered;
     - ID removed earlier: the viewer writes only moves;
     - both or neither of `to`/`by`: the viewer writes `to` only;
     - `pos` length: always 2;
     - both `yaw_deg` and `quat`: `yaw_deg` only;
     - quaternion norm: no quaternion is written;
     - mesh add: no adds.
   - **An edited-world bundle** (Task 12) sets `edit_enabled: false`, with the reason: "this bundle shows an edited
     world; `world2 edit` applies edit files to the proxy world, so export the proxy world to write a new edit".
8. **Rollout enumeration and the track JSON (`world2.viewer-track/1`) (I2).**
   - **The enumerator.** `rollout_dirs(stage_dir)` lists `stage_dir/rollouts/r*/` in sorted order and keeps a folder
     when it holds `rollout.npz`, `cameras.json` and `meta.json`. Media is optional.
     - `stages._rollout_dirs` is not used: through `_rollout_finished` it requires `rgb.mp4` or `rgb/`
       (`stages.py:571–572, 804–805`), which the fixture lacks.
   - **Track fields:** `t`, `object_ids`, `obj_pose`, `robot_base`, `action`, `blocked`, `cameras` (the
     `Camera.to_dict` list), `events` and `meta`.
     - All are copied from `Rollout.load`, with no resampling.
     - Floats are written as the float64 values of the recorded float32 numbers, so a pose read back equals the
       npz value exactly.
   - **Names and count.** A track is named after its folder (`r00000`). `--rollouts N` takes the first N qualifying
     folders; the default is 3.
   - **Media.** `rgb.mp4` is copied to `media/<name>.mp4` when present. `--no-media` skips it. `depth.npz`,
     `seg.npz` and `proxy.mp4` are never copied.
9. **Track-to-program matching (S5-A3, B-I1, addendum §3; ADR-032).**
   - **The rule.** A track attaches only when it was recorded under the bundle program. "Recorded under" means the
     track's `meta["program_sha"]` is in the bundle program's accepted-hash set.
   - **The function.** In `programs.py`, not in `program.py`:

     ```python
     LEGACY_FORMS: dict[str, LegacyForm] = {
         "pre-adr015": LegacyForm(drop_object_keys=("cls_source", "cls_confidence"),
                                  requires_object_defaults={"cls_source": "prior", "cls_confidence": None}),
     }
     def accepted_program_hashes(program: SceneProgram) -> dict[str, str]   # form -> sha; "current" first
     def match_program(recorded_sha: str, program: SceneProgram) -> str | None  # "current" | form | None
     ```

     - `current` is `program.sha()`.
     - A legacy form is `sha256_json` of `program.model_dump(mode="json")` with the form's keys removed from every
       object.
     - A form applies only when every object holds the required defaults.
     - A later legacy form is one more row.
   - **Refusals.** The exporter raises `BundleError(ValueError)` before anything is written:
     - for a chosen track that matches no form;
     - for a track whose `meta.json` has no `program_sha` ("missing").
     The message names the rollout, the recorded hash, and every accepted hash with its form.
   - **What the bundle records.** Each `rollouts[]` entry records `program_sha_recorded` and `program_sha_form`.
   - **Room.** The tracks match proxy v2 under `pre-adr015`.
   - **Out of scope.** S5 does not change `SceneProgram.sha()`. Its dependence on the schema version is an owner
     item, and it also touches S3.
10. **Pieces in their own frame; precision (S5-A2).**
    - Each piece is `splat.by_object(id).transformed(inv(T_obj))`, with `T_obj = obj.pose.matrix()`. The inverse
      is computed in float64 before the float32 transform.
    - The background is `by_object(-1)`, unchanged.
    - `--sh-degree d` keeps the SH bands up to `d` and refuses a `d` above the source degree. The default is 0.
11. **`--max-gaussians` (spec §5.1 line 128) (M1).**
    - The cap applies across the whole splat. `cap_indices(opacities_logit, n)` ranks the Gaussians by
      `opacities_logit`, descending, with a **stable** sort: on equal logits, **the lower source index wins**. It
      keeps the first `n`.
    - Each piece keeps its survivors in source order.
    - A piece left with zero Gaussians is not drawn. Its object keeps `source_count` and is marked `drawn: false`
      (ruling 7).
12. **Upstream unchanged (S5-A1).**
    - The test hashes every file under each input folder before and after the export.
    - `source` records the `sha256_file` of each upstream `manifest.json`, and `commit` is `git_commit()`.
    - `source.commit` is the exporter's checkout. The viewer's identity is the `viewer` block (ruling 5).
13. **The output guard (C2; ADR-025/026).** `check_out_path(out, reads, ws, force) -> Path` in `guard.py` runs
    before anything is written or removed.
    1. **Resolve.** `out = out.resolve()`.
    2. **Refuse overlap.** Refuse when `out` equals, contains, or lies inside any of these resolved paths:
       - every directory the export reads (each `find_input` result: proxy, rollouts, name_objects and edit);
       - `ws.artifacts`;
       - every existing directory returned by `input_roots(ws)` (`kaggle/artifacts.py:25–36`: `ws.artifacts`, each
         Kaggle mount `d / "artifacts"` and `d`, and the `WORLD2_INPUT_ROOTS` entries split on `os.pathsep`);
       - for every such root other than `ws.artifacts` whose last component is `artifacts`, its parent too (the
         pulled folder, for example `out/s5/room-inputs/proxy-v2/`);
       - `<repo_root()>/data` and `<ws.root>/data`.
    3. **Find the repository.** Find the nearest existing ancestor of `out` and walk up from it to the first
       directory that has a `.git` entry (a file or a folder).
       - None found: the path is outside any repository and is allowed (for example `tmp_path`).
       - Found: run `git -C <that dir> check-ignore -q -- <out>`.
         - Exit 0 (ignored): allowed.
         - Exit 1 (not ignored, which includes tracked paths): refuse.
         - Any other exit, `FileNotFoundError` or a timeout: **refuse (fail closed)**, with the git error in the
           message.
    4. **Existing folder.**
       - Without `--force`, an existing `out` exits 2.
       - With `--force`, it is replaced only when it is empty, or holds a `bundle.json` whose `schema` is
         `world2.viewer-bundle/1`. Anything else is refused, with the reason.
    5. **Write.** The bundle is written to a sibling `.<name>.tmp-<pid>` folder and renamed into place. A replaced
       bundle is renamed aside first and removed after the rename succeeds.
    - Every refusal is `BundleError`, and the CLI exits 2.
    - The default output is `out/viewer/<scene>/`, ignored through `out/`.
14. **Edit schema: one owner, a committed copy, checked by a test (spec amendment, §5.4 lines 204–205).**
    - `world2.viewer.schema.edits_json_schema()` returns
      `EditFile.model_json_schema(by_alias=True, mode="validation")` with `$id: "world2.edits/1"`. `EditFile` is
      **(S3 contract, not built)**, S3 v3 Task 1, `world2.proxy.edit`.
    - `uv run world2 viewer schema --out viewer/src/generated/edits.schema.json` writes it. The file is committed,
      and a CPU test asserts it equals the generated one.
    - `viewer/scripts/gen-validator.mjs` compiles it into a standalone ajv validator, output git-ignored, so the
      page needs no `unsafe-eval`.
    - The Python loader stays the final judge for the model validators that JSON schema cannot express.
15. **Golden conventions fixture (spec amendment, §5.3 lines 165–167).**
    - `uv run world2 viewer conventions --out tests/fixtures/viewer_conventions.json` writes it. A pytest regenerates
      it in memory and compares, with a tolerance of 1e-9.
    - The fixture is asymmetric on purpose:
      - two cameras, with `w != h`, `fx != fy`, `cx != w/2` and `cy != h/2`, one of them rolled;
      - the `simroom_program()` poses plus one tilted pose;
      - distinct, nonzero point coordinates.
    - **Contents:**
      - `program_sha`, `frame` and `cameras`;
      - `points_world`;
      - `objects` (`corners_world` from `box_corners`, `program.py:285`, in its corner order);
      - `points_local`;
      - `pixels`, from `Camera.project`.
    - **Pixel convention:** continuous coordinates from the image's top-left corner, with the centre of pixel (0, 0)
      at (0.5, 0.5).
16. **Make targets (I3, I4, M2).**
    - **`viewer-install`:** `cd viewer && npm ci --ignore-scripts`.
    - **`viewer-check`:** `viewer-install`, then
      `npm run gen && npm run lint && npm run typecheck && npm test && npm run build`.
    - **`viewer-build`:** `viewer-install`, then `npm run gen && npm run build`.
    - **`viewer-e2e`:** `viewer-build`, then each run gets **its own fresh folder**:

      ```make
      viewer-e2e: viewer-build
      	mkdir -p viewer/.e2e
      	D=$$(mktemp -d "$(CURDIR)/viewer/.e2e/run-XXXXXX") && \
      	$(UV) run world2 viewer synth-workspace --out $$D/ws --image-w 320 --image-h 240 && \
      	$(UV) run world2 viewer export --scene simroom --workspace $$D/ws --out $$D/bundle && \
      	cd viewer && W2_E2E_DIR=$$D ./node_modules/.bin/playwright test
      ```

      The folder name is made unique by `mktemp -d` (`run-XXXXXX`); the recipe exports it as `W2_E2E_DIR`, and
      nothing else creates a run folder (`runDir()` in `viewer/e2e/paths.ts`, Task 5, only reads it). The 320 × 240 cameras serve ruling 20's negative
      test; the cameras cost nothing because rollouts are not rendered.
    - **`viewer-e2e-room BUNDLE=<dir>`** (review 2, finding 4): the room A9 check. `viewer-install`, then a fresh
      folder, then `e2e/corners.spec.ts` only:

      ```make
      viewer-e2e-room: viewer-install
      	@test -n "$(BUNDLE)" || { echo "usage: make viewer-e2e-room BUNDLE=<bundle dir>"; exit 2; }
      	mkdir -p viewer/.e2e
      	D=$$(mktemp -d "$(CURDIR)/viewer/.e2e/room-XXXXXX") && \
      	cd viewer && W2_E2E_DIR=$$D W2_BUNDLE=$(BUNDLE) ./node_modules/.bin/playwright test e2e/corners.spec.ts
      ```

      `W2_BUNDLE` is resolved against the repo root by `paths.ts`.
    - **`viewer-e2e-clean`:** removes `viewer/.e2e/`.
    - None of these is a prerequisite of `check`.
17. **No outbound request (S5-R8), and the content security policy.**
    - `index.html` carries `default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:;
      connect-src 'self' blob: data:; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src
      'none'; base-uri 'none'`. ADR-033 fixes the final policy.
    - The smoke test asserts that every request is same-origin, `data:` or `blob:`.
18. **Serving stays on loopback (A8; spec note).**
    - `uv run world2 viewer serve (--scene X | --dir DIR) [--port 8080]` serves with Python's `http.server`, bound
      to `127.0.0.1` only. There is no `--host` option in v1.0.
    - S5-A10 is measured on loopback.
    - Task 5 adds a note to spec §5.5/§6 A10: "served from `127.0.0.1` on the reference device; FR-G4's 'local
      network' is read as this until the owner confirms".
19. **Test hook (`?test=1` only).** `window.__world2` has these members:
    - `state()`: scene, `program_sha`, frame, rollout, camera mode and pending moves;
    - `seek(frame)`: returns after the frame has been applied;
    - `boxCornersPx()`: ruling 20;
    - `setOverlayFault(kind | null)`: test-only. It applies a deliberately wrong overlay transform; `kind` is
      `"yaw-sign"` or `"offset-5cm"` (every overlay translated by +0.05 m along world x).
    - `ready`: a promise resolved on the first rendered frame.
20. **S5-A9 tests what is drawn (I7).**
    - **What the viewer reports.** `boxCornersPx()` runs after `seek(frame)` and `scene.updateMatrixWorld(true)`.
      For every box overlay object it:
      1. reads the **real vertices** of its `LineSegments` geometry (`geometry.attributes.position`, the 8 corners
         in `box_corners` order);
      2. applies the object's `matrixWorld`;
      3. projects them with the active three.js camera in robot-camera mode;
      4. converts the result to the recorded camera's pixel units with the ruling 15 rule.
    - **What it returns:** `{frame, corners: [{id, k, px: [u, v], depth}]}`.
    - **Expected pixels.** `uv run world2 viewer corners --bundle DIR --rollout NAME --frames 5 --out FILE` projects
      each program box's corners, at the recorded object pose, through that frame's recorded camera, with
      `Camera.project`.
      - It picks 5 **distinct** frames: evenly spaced, each one moved forward to the next frame with at least one
        in-image corner in front of the camera.
      - It exits 1 when fewer than 5 such frames exist.
      - For every corner it leaves out, it lists the frame, `id`, `k` and the reason (`behind_camera` or
        `outside_image`).
    - **The check (`corners.spec.ts`).**
      - The 5 frames are distinct.
      - Each frame has a **non-zero** count of compared corners.
      - The maximum error is ≤ 2 px.
      - The excluded corners are attached to the report as JSON.
    - **Negative test.** With `setOverlayFault("offset-5cm")`, the same comparison must exceed 2 px. The test
      asserts it does.
      - **It can fail (review 2, finding 5, choice (a)).** `run_rollout` (`sim/rollout.py:216`) records cameras
        from `camera_fn` and renders nothing, so the camera size costs nothing. The browser run therefore uses a
        workspace with 320 × 240 recorded cameras (`make viewer-e2e` passes `--image-w 320 --image-h 240` to
        `synth-workspace`); the pytest default stays 32 × 24. On 32 × 24 the fault gives at most 0.79 px; on
        320 × 240, `r00000`'s five selected frames give 7.90 px (measured, notes "Patch after review 2").
      - `test_corner_fault_is_detectable` (pytest, Task 6) builds `make_simroom_workspace(..., image_w=320,
        image_h=240)`, selects the five frames of the first rollout with the `viewer corners` selection, and
        asserts, with `Camera.project`, that the largest corner error of the `offset-5cm` fault is ≥ 4 px (twice
        the threshold).
    - **What the SimRoom run shows, and what it does not.** At the fixture's camera size 2 px is coarse, so the
      SimRoom run proves the overlay path and the conventions (axis order, signs, units). The accuracy claim of
      S5-A9 rests on the room run (`make viewer-e2e-room`) at the recorded camera's size.
21. **Replay sampling (S5-A5).** For a time τ, the sampler takes k as the largest index with `t[k] ≤ τ`.
    - **Position:** lerp. **Rotation:** shortest-path slerp. Rotations are normalised.
    - At `a = 0` the stored pose is returned unchanged.
    - Past the end, it clamps to the last frame.
    - `wxyz → xyzw` happens once, in the loader.
22. **Edit preview pose = what S3 applies.**
    - **The move.** `to: {pos: [x, y], yaw_deg}`. S3's `PoseSpec` **(S3 contract, not built)** keeps the height
      for a 2-number `pos`, and `yaw_deg` sets a pure yaw.
    - **The preview** uses the old z and a yaw-only rotation.
    - **Rounding.** `yaw_deg` is rounded to 1e-4° and `pos` to 1e-5 m.
    - **One move per object:** a second move replaces the first.
    - **Name (I5).** `exportName(now: Date, timeZone: string)` returns `viewer-<yyyymmdd>-<hhmm>`, formatted with
      `Intl.DateTimeFormat` in the given time zone.
      - The UI passes `new Date()` and the browser's zone.
      - The golden test passes `2026-11-16T09:05:00Z` and `"UTC"`.
      - The name matches S3's `^[a-z0-9][a-z0-9_-]{0,63}$`.
    - **`scene`** is the bundle's scene.
23. **S5-A6 and A8 cross the language line through committed goldens.**
    - The viewer unit test moves object 7 of SimRoom (`box`, dynamic) to a fixed `(x, y, yaw)`, with the frozen
      clock and zone.
    - It asserts:
      - schema validity;
      - `base_program_sha` equal to the fixture's `program_sha`;
      - equality with `tests/fixtures/viewer_edit_example.json`;
      - a preview pose equal to `tests/fixtures/viewer_edit_preview.json`.
    - `UPDATE_GOLDEN=1` writes the goldens; nothing else changes them.
    - **Pytest:**
      - `EditFile.load` of the golden;
      - `EditFile.load(golden).base_program_sha == simroom_program().sha()` (the base hash, not the edit
        document's own `sha()`);
      - `apply_edits` places the object within 1 mm and 0.1° of the preview golden.
24. **S5-A8 at command level runs in `make viewer-e2e` (Task 8).**
    - **The S3 call.** It runs `uv run world2 edit` **(S3 contract, not built)** with S3 v3 Task 4's SimRoom test
      overrides: `-o renderer=cpu -o image_w=48 -o image_h=36 -o orbit_views=4 -o drive_frames=16 -o fps=8`. These
      are the values of S3 v3 Task 4's stage test (plan-v3 Task 4, "test overrides"; read the merged S3 test, not a line number).
    - **Limits.** A command timeout of 180 s `[estimate]`, and an exit-code assertion of 0.
    - **Isolation.** Each run uses its own fresh folder.
25. **Order instead of skips.** No S5 test uses `importorskip` or `skipif` for S3. Tasks 7, 12, 8 and 10 start only
    after the S3 merge (A3), and import `world2.proxy.edit` unconditionally.
    - **The merged code wins (review 2, finding 7).** If S3's contract changes before the merge (S3 review 3
      renames keys: `residue_ratio` is an object, `locality_psnr_db` is the locality key, the stage index keeps
      per-mode status), the S5 tasks after the merge read the merged S3 code, not this plan's quotation of it.
26. **The SimRoom test workspace (C1).**
    - **The builder.** `world2.viewer.workspace.make_simroom_workspace(root, n_rollouts=2, frames=8,
      spacing=0.25, image_w=32, image_h=24) -> Workspace` writes (`image_w`/`image_h` set the recorded cameras
      only; ruling 20 uses 320 × 240):
      - `artifacts/proxy/simroom/` (`scene_program.json` = `simroom_program()`, `splats.pt` with object IDs, a
        `done` manifest via `write_manifest`);
      - `artifacts/rollouts/simroom/rollouts/r00000`, `r00001` (`Rollout.save` from `run_rollout` on
        `World.from_program`, with `sample_timeline`, a fixed seed, 8 frames at 8 fps, `image_w × image_h`
        cameras (32×24 by default) and no `rgb.mp4`);
      - a `done` rollouts manifest.
    - **The splat** is `make_simroom(SimRoomSpec(spacing=0.25, image_w=32, image_h=24, n_ring=2,
      n_corner=0)).gaussians`. That is 4,118 Gaussians, IDs −1…7, one unique opacity logit.
    - **Measured cost:** 0.31 s for `make_simroom`, 0.08 s for 2 rollouts × 8 frames, 0.02 s for the pieces.
    - **Session fixture** `viewer_ws` in `tests/viewer/conftest.py`:
      - it builds the workspace once, in `tmp_path_factory`;
      - tests that change upstream files copy it first, with `shutil.copytree` into their own `tmp_path`;
      - the test opacities for M1 are applied to a copy of the splat in memory.
    - **The CLI.** The hidden command `world2 viewer synth-workspace --out DIR [--image-w W --image-h H]` exposes
      the same builder.
27. **Bench (S5-A10, A7, I10).**
    - **The run.** `?bench=1` runs a fixed 10 s orbit at 1280 × 720 CSS pixels, with `devicePixelRatio` forced to 1.
    - **The record** (`world2.viewer-bench/1`):
      - `median_fps`, `p1_low_fps` and `first_frame_s`;
      - `gaussians` and `bundle_hash`;
      - `browser` (`userAgent`, plus `userAgentData` brands and version where available);
      - `webgl_renderer` (`UNMASKED_RENDERER_WEBGL`, else `RENDERER`);
      - `window` (`innerWidth`, `innerHeight`) and `device_pixel_ratio`.
    - **Outputs.** The record:
      - is set on `window.__world2Bench`;
      - is shown in `#bench-result`;
      - is offered as a downloaded file, `bench-<bundle_hash[:12]>.json`.
    - **The results page.** It is generated, never typed:
      - `uv run world2 viewer bench-record --bench FILE --bundle DIR --out docs/results/viewer.json` merges the
        bench record with:
        - the machine model (`sysctl -n hw.model` on macOS, else `platform.machine()`) and the OS
          (`platform.platform()`);
        - the bundle sizes: all listed files including media, data only without media, and the viewer files;
        - the bundle hash.
      - It runs on the measuring machine and keeps no absolute path. It replaces the entry with the same bundle
        hash and browser.
      - `uv run world2 viewer results --json docs/results/viewer.json --out docs/results/viewer.md` renders the table.
      - A CPU test asserts that the committed `.md` equals the rendering of the committed `.json`.
    - **The reference device (A7)** is this Mac, provisionally `[estimate]`. S5-A10 stays `pending` until the owner
      confirms the device.
    - **Size (A9).** The 100 MB limit is judged on every file `bundle.json` lists, media included. The data-only
      size and the built viewer's size are reported next to it.
28. **`make check` stays Node-free (S5-A11, I9).**
    - **Evidence is a real run, by the controller** (open point C-2). The command removes every `node`, `npm` and
      `npx` from `PATH` and proves they are absent before running `make check`:

      ```sh
      UVDIR=$(dirname "$(command -v uv)")
      for c in node npm npx; do [ -e "$UVDIR/$c" ] && { echo "$c in $UVDIR"; exit 9; }; done
      env -i HOME="$HOME" PATH="$UVDIR:/usr/bin:/bin" sh -c '
        for c in node npm npx; do command -v "$c" >/dev/null 2>&1 && { echo "$c present"; exit 9; }; done
        echo "node npm npx absent from PATH=$PATH"; time make check'
      ```

      On this Mac, `/usr/bin` and `/bin` hold no `node`, `npm` or `npx`, and `uv`'s folder (`~/.local/bin`) holds
      none either (checked). A `make check` that tries any of them fails with "command not found".
    - **Second guard only.** `tests/viewer/test_viewer_make.py` parses the `Makefile`, follows `check` through its
      prerequisites, and asserts that no recipe names `npm`, `npx`, `node`, `playwright` or `viewer/`.
    - **CI, corrected.** `ci.yml:24–31` runs `make lint`, `make typecheck`, `make test` and `make e2e-cpu` as
      separate steps. It never runs `make check` or `docs-check`, and has no `setup-node`. The missing
      `docs-check` is an owner item, not an S5 change.
29. **A missing built viewer.**
    - Without `--data-only`, the exporter copies `viewer/dist/`. It exits 2 when `viewer/dist/index.html` or
      `viewer/dist/build-info.json` is missing.
    - Python tests use `--data-only`, or a fake `viewer_dist` folder in `tmp_path`.
30. **Edited-world export (A2, B-I1; P0; Task 12).**
    - **The command.** `world2 viewer export --scene S --edit NAME [...]` writes an ordinary bundle of the **after**
      world.
    - **The S3 layout (S3 v3 Task 4, stage body step 4; (S3 contract, not built)).** `d = find_input("edit", scene,
      ws) / NAME`.
      - `find_input` is called without `require_done`, because the stage manifest can be `partial`.
      - The export also requires the stage `metrics.json` index to have `edits[NAME]`, with `complete: true` and
        `source_unchanged: true`. Otherwise it exits 2 and names the failing field.
    - **What it reads from `d`:**
      - `program_after.json`: the bundle program;
      - `splats_after.pt`: the bundle splat;
      - `program_before.json`;
      - `edits.json`;
      - `metrics.json`, its `edit` block: `name`, `edits_sha`, `base_program_sha`, `program_after_sha`.
    - **`source.edit`** is `{name, edits_sha, base_program_sha, program_before_sha, program_after_sha,
      program_after_sha_recorded}`. Here `program_*_sha` is today's `sha()` of the loaded files, and
      `edits_sha` is `EditFile.load(edits.json).sha()`, which must equal the recorded one.
    - **Tracks.**
      - Proxy rollouts are never attached: they were recorded under the before world.
      - The S3 stage writes `drive/after/` (`rollout.npz`, `cameras.json` and, through `Rollout.save`, `meta.json`
        `[verify against S3 Task 4]`). Its `meta.program_sha` is the after world's hash. A complete edit with an edit site exports
        exactly one track, `edit-<NAME>-drive-after`, form `current`, with `origin: "edit-drive-after"`.
      - `orbit/` has no `meta.json` and is never a track.
      - **An edit with an edit site always carries its drive (review 2, finding 6 and addendum 2).** S3 marks an
        edit that has a site but no drive clip `complete: false` (reasons `drive_no_route`, `drive_no_camera`), and
        also the one whose clip misses the site (`drive_missed_site`: the clip is written, the edit is
        `complete: false`) (S3 contract, not built; plan-v3 ruling 16 and Task 4). The export refuses an incomplete
        edit (above). For a complete edit whose metrics do not say `clips_skipped_reason == "no_edit_site"`, the
        state of `drive/after/` gives three refusals, each a `BundleError`, exit 2, with its own message and nothing
        written:

        | State of `drive/after/` | Outcome |
        |---|---|
        | absent | `BundleError`: the edit is marked complete but has no drive clip |
        | present, fails the enumerator's file rule (ruling 8) | `BundleError` naming the missing file |
        | present, `meta.program_sha` missing or matching no accepted form of `program_after` | the ruling 9 refusal |

      - **The one trackless edited bundle: a file with no edit site (plan-v3 ruling 27).** A set-only file (or one
        whose other ops are all on transient IDs) is `complete: true` with `site: null`, `clips: null`,
        `clips_skipped_reason: "no_edit_site"` and no `drive/` directory. The export then writes `rollouts: []` and
        `rollouts_note: "this edit has no edit site, so S3 recorded no drive clip"`. If such metrics come with a
        `drive/after/` directory, the three rows above apply to it. Test:
        `test_edit_bundle_without_site_exports_note` (built by the S3 stage function on a set-only edit file once
        S3 Task 8 is merged; before that, by damaging a copy: metrics rewritten to the no-site form and `drive/`,
        `orbit/` removed — say which in the task report).
      - `rollouts_note` is used only by a bundle that has zero tracks: a plain bundle, or the no-site edit above.
    - **Labels** apply when `labels_compatible(program_before, named)` passes. They attach by ID to objects that exist
      in `program_before`; created objects keep their names from `program_after`.
    - **`edit_enabled` is false** (ruling 7).
    - **P1 (Task 10):** before/after in one bundle, and the clip video.

## Spec-versus-code findings (corrected)

| # | Finding | Evidence | Resolution |
|---|---|---|---|
| F1 | `.ply` carries no object ID; `load_ply` sets every ID to −1 | `gaussians.py` `save_ply`/`load_ply` (probe) | One file per piece; the ID is the piece's |
| F2 | `transformed` works in float32 | `gaussians.py:140–156` | Inverse in float64; the A2 test checks 1e-5 (ruling 10) |
| F3 | **Corrected.** Rollouts record their program's hash *as computed by the code of their day*. The room rollouts record `249f48bb…6704`, which is proxy v2 without `cls_source`/`cls_confidence` (added by `a21608a`, ADR-015). Today's proxy v2 `sha()` is `16d3e45f…7abc`, and name_objects v3 is `bc024853…e702`. | `program.py:220–221`; probe `probe_labels.out` | Accepted-hash set with named legacy forms (ruling 9); proxy is the geometry identity, and name_objects is a checked label overlay (ruling 6) |
| F4 | The proxy stage can name objects in place when enabled; the room's proxy v2 objects are all `cls == "object"` | `stages.py:472–481`; probe | Names come from the name_objects overlay when the check passes (ruling 6) |
| F5 | Rollout folders are `r00000`; data is `rollout.npz` | `stages.py:717`, `rollout.py:80–94` | Track JSON written by the exporter (ruling 8) |
| F6 | **Corrected.** `SceneObject` has `name`, `cls`, `cls_source` (default `"prior"`) and nullable `cls_confidence`. The proxy and the named program differ only in these, which is what makes an overlay possible. | `program.py:81–98`; probe | Each object entry carries all four, from the overlay when applied (rulings 6 and 7) |
| F7 | `Camera.project` uses continuous pixels | `camera.py:73–94` | Pixel convention in the fixture (ruling 15) |
| F8 | No JSON-schema export of `EditFile` in S3 v3 | plan-v3 Task 1 interfaces (lines 589–633) | `world2 viewer schema` (ruling 14) |
| F9 | The edit stage writes `<edit>/<scene>/<name>/program_after.json`, `splats_after.pt`, `drive/{before,after}/` and an index `metrics.json` | plan-v3 Task 4 steps 5–9 and ruling 28 **(S3 contract, not built)** | Task 8 (A8 command level) and Task 12 (`--edit`) |
| F10 | "Schema copied at build time" would make `viewer-check` need Python | spec 204–205 vs S5-R9 | Committed copy plus a sync test (ruling 14) |
| F11 | **Resolved.** The room inputs are pulled into `out/s5/room-inputs/` | addendum §1; probe resolved with `require_done=True` | Context; room commands in Tasks 4, 6, 9 |
| F12 | `make check` = `lint typecheck test docs-check` and must stay Node-free | `Makefile:27` | Separate targets (ruling 16); A11 by a real run (ruling 28) |
| F13 | `.gitignore` lacks `viewer/node_modules/`, `viewer/.e2e/`, the Playwright outputs and `viewer/src/generated/*.js` | `.gitignore` (global `dist/` covers `viewer/dist`) | Task 3 adds them |
| F14 | **Corrected.** CI runs `make lint`, `make typecheck`, `make test` and `make e2e-cpu` as four steps, never `make check` or `docs-check`, and has no `setup-node` (GitHub runners have Node preinstalled) | `.github/workflows/ci.yml:24–31` | A11 by a real Node-free run (ruling 28); missing `docs-check` is an owner item; Task 11 adds a `viewer-check` job only |
| F15 | `pyproject.toml` declares `Apache-2.0`, while ADR-026 says no licence is chosen | `pyproject.toml` | Owner item; `viewer/package.json` is `UNLICENSED` and private (A11) |
| F16 | FR-G4 "local network" vs S5-A10 "local server" | `docs/05-prd.md:321`, spec line 255 | Loopback only; spec note; owner confirms (A8, ruling 18) |
| F17 | PRD v1.0 DoD item 4: exporting the **edited** scene | `docs/05-prd.md:409` | `--edit NAME` is P0, in Task 12 (A2, ruling 30) |
| F18 | `world2 stage` takes `--workspace` | `cli.py:21–22` | Ruling 6 |
| F19 | **Corrected.** The draft's S5 table summed to 13.5 s for P0 and 14.5 s with P1, not 12 s. pytest was 72 s at `4350654`; S3 v3's ceilings add about 44 s. | draft lines 762–773; plan-v3 | P0 target ≤ 10 s for unmarked tests, planned 9.9 s (plus the `slow`-marked edit fixture, about 4 s); shared session fixture; `slow` marker; INT-1 (C1) |
| F20 | `SceneProgram.sha()` hashes `model_dump(mode="json")`, so a new schema field changes the hash of an unchanged file | `program.py:220–221`; addendum §2 | Legacy forms (ruling 9); owner item for `sha()` itself |
| F21 | `_rollout_dirs` filters on `_rollout_finished`, which needs `rgb.mp4` or `rgb/` | `stages.py:571–572, 804–805` | Own enumerator (ruling 8) |
| F22 | Every `mesh2splat` Gaussian has opacity 0.95, so SimRoom has a single opacity logit | `mesh2splat.py:64`; probe | Hand-made opacities with ties for the cap test (ruling 11, M1) |
| F23 | The S3 `orbit/` output has no `meta.json`; `drive/after/` is a `Rollout.save` | plan-v3 Task 4 (clips step); `rollout.py:80` | Enumerator excludes `orbit/`; `drive/after/` meta `[verify against S3 Task 4]`, confirmed at command level in Task 8 |
| F24 | `Workspace.stage_dir` creates its folder by default | `paths.py:93–97` | Exporter uses `find_input` only |
| F25 | `find_input` prefers `done` over all roots, and the workspace's `artifacts/` comes first | `artifacts.py:25–61` | Room commands use a fresh `--workspace` (Context) |

## Tasks

**Order:**
1. Tasks 1 ∥ 2, then 3 → 4 → 5 → 6 → 9.
2. **The controller merges `s3/object-edit`** once S3 Tasks 1–5 are review-clean.
3. Then 7 → 12 → 8 → 10.
4. Task 11 is last.

**What each S3-dependent task needs (all (S3 contract, not built)):**
- Task 7 needs S3 Task 1 (`world2.proxy.edit`: `EditFile`, `apply_edits`, `EditError`).
- Task 12 needs S3 Tasks 2 and 4 (`edit_splats`, and the `edit` stage layout).
- Task 8 needs S3 Task 5 (`world2 edit`) and S5 Task 12.
- Task 10 needs S3 Task 4.

Each task ends with `make check` and `make e2e-cpu` green, and `make viewer-check` green from Task 3 on.

### Task 1: Exporter, bundle schema, matching, guard and SimRoom workspace (S5-A1, A2, A3)

**Spec:** §5.1; S5-R1, R2, R8 (data side). Build slice 1. No Node.

**Files**
- Create `src/world2/viewer/__init__.py`.
- Create `src/world2/viewer/bundle.py`:
  - `BundleError(ValueError)`;
  - the pydantic models `Bundle`, `PieceEntry`, `ObjectEntry`, `RolloutEntry`, `ViewerBlock`, `SourceBlock` and
    `EditSource`, all with `extra="forbid"`;
  - `export_bundle(scene, ws, out, rollouts=3, max_gaussians=None, sh_degree=0, data_only=False, media=True,
    force=False, viewer_dist=None, edit=None) -> Path`. `edit` raises `NotImplementedError` until Task 12;
  - `cap_indices`.
- Create `src/world2/viewer/programs.py` (`LEGACY_FORMS`, `accepted_program_hashes`, `match_program`,
  `labels_compatible`, `NAMING_FIELDS = ("cls", "name", "cls_source", "cls_confidence")`).
- Create `src/world2/viewer/guard.py` (`check_out_path`).
- Create `src/world2/viewer/tracks.py` (`rollout_dirs`, `rollout_to_track`).
- Create `src/world2/viewer/workspace.py` (ruling 26).
- Modify `src/world2/cli.py`: `viewer_app`, `app.add_typer(viewer_app, name="viewer")`, and the commands `export`
  and the hidden `synth-workspace`. This is a new block only.
- Create `tests/viewer/conftest.py` (`viewer_ws`, session scope) and `tests/viewer/test_viewer_bundle.py`.
- Modify `docs/specs/S5-browser-viewer.md`:
  - the §5.1 amendments of rulings 5, 6, 8, 9, 11, 13 and 29;
  - the command line gains `[--workspace DIR] [--sh-degree D] [--data-only] [--no-media] [--force]`;
  - Status "in progress"; bump the date.
- Modify `docs/01-architecture.md`: a new §6.6 "Viewer bundle" (layout, `bundle.json` fields, track schema, the
  bundle-hash definition, the matching rule and the label overlay). Bump the date.
- Modify `memory/DECISIONS.md`: append "ADR-032 — Viewer bundle format `world2.viewer-bundle/1`, track matching by
  accepted hashes with named legacy forms, and the label overlay (proposed)".
- Modify `memory/GLOSSARY.md`: the "Viewer bundle" row, plus new rows "Bundle hash", "Legacy hash form" and
  "Label overlay".

**Tests (written first; ceiling 4.0 s; every test reads `viewer_ws` and copies it before changing anything)**
- `test_export_writes_bundle_and_validates` [A1]:
  - export with `--data-only`;
  - `Bundle.model_validate`;
  - every `files` entry exists with that sha256;
  - `program_sha == simroom_program().sha()`;
  - `viewer is None`;
  - running the export twice gives a byte-identical `bundle.json`.
- `test_export_leaves_upstream_unchanged` [A1]: the sha256 map of the proxy and rollouts folders is equal before
  and after.
- `test_both_fixture_rollouts_exported` [I2]: with `--rollouts 5`, exactly `r00000` and `r00001` are exported, and
  neither has `rgb.mp4`.
- `test_pieces_reassemble_source` [A2]:
  - per object, `load_ply(...).transformed(T_obj).means` matches the source subset within 1e-5;
  - the background is equal;
  - the counts are equal;
  - the quaternions are equal up to sign, within 1e-5.
- `test_cap_indices_exact` [A2 clause, M1]:
  - the logits are `[0.5, 2.0, 1.0, 2.0, -1.0, 1.0, 1.0, 3.0, -1.0, 0.0]` and `n = 5`;
  - the kept indices are exactly `[1, 2, 3, 5, 7]`, in source order: on the 1.0 tie, 2 and 5 are kept and 6 is
    dropped.
- `test_max_gaussians_export_counts` [A2 clause]: SimRoom with hand-set varied logits (with ties) and a cap at 60 %.
  - `splat.count == cap`.
  - Each piece's rows equal the source rows chosen by `cap_indices`, in order.
  - An object whose survivors are all dropped has `drawn: false`, `source_count > 0` and `movable: true`.
- `test_object_counts_and_movability` [I6]: `source_count` equals `(object_ids == id).sum()`. With a program copy
  that sets one object to `articulated` and one ID with no Gaussians:
  - `movable` is false;
  - `not_movable_reason` is `articulated` and `no_gaussians` respectively.
- `test_match_current_hash` [addendum]: a SimRoom rollout matches with form `current`.
- `test_match_pre_adr015_hash` [addendum]: the recorded hash is rewritten to `sha256_json` of the dump with
  `cls_source` and `cls_confidence` dropped from each object. The export attaches the track with
  `program_sha_form == "pre-adr015"`.
- `test_unrelated_hash_refused` [A3]:
  - `program_sha` is `"0"*64`;
  - `BundleError` names the rollout, the recorded hash and both accepted hashes;
  - the output folder is not created.
- `test_missing_program_sha_refused` [A3].
- `test_non_default_cls_source_has_no_legacy_form` [addendum]: one object has `cls_source="clip"`.
  `accepted_program_hashes` returns only `current`, and a `pre-adr015` hash is refused.
- `test_label_overlay_passes` [addendum]: a name_objects copy changes only `cls`, `name`, `cls_source` and
  `cls_confidence`.
  - `labels_status == "applied"`;
  - `labels.labels_program_sha` is the named program's `sha()`;
  - the object entries show the new names;
  - tracks still attach to the proxy program.
- `test_label_overlay_fails` [addendum]: the named copy also changes one object's `mass`.
  - `labels_status` starts with `refused:` and names `mass`;
  - the object names are the proxy's;
  - the export still succeeds.
- `test_track_is_exact_copy`: `obj_pose`, `robot_base`, `blocked` and `t` equal the `Rollout.load` arrays exactly.
- The output-guard tests [C2]. Each case asserts `BundleError` and that nothing is created:
  - `test_out_guard_rejects_upstream`, `…_parent_of_upstream`, `…_child_of_upstream`,
    `…_workspace_artifacts`, `…_data_dir`;
  - `test_out_guard_rejects_input_root` (review 2, finding 2): with `WORLD2_INPUT_ROOTS` set (monkeypatched) to a
    `tmp_path` folder `<pulled>/artifacts`, `--out <pulled>/artifacts/viewer-probe` is refused, and so is
    `--out <pulled>/x` (the root's parent);
  - `test_out_guard_allows_beside_workspace`: `--out <ws.root>/../bundle` is allowed;
  - `test_out_guard_rejects_tracked_path`: `<repo>/docs/_s5_never_created`, refused because `check-ignore` exits 1;
  - `test_out_guard_accepts_ignored_repo_path`: `<repo>/out/_s5_guard_probe`, checked by `check_out_path` only, with
    nothing written;
  - `test_force_refuses_non_bundle_dir`: a folder holding `notes.txt`, with `--force`;
  - `test_force_replaces_bundle_dir`;
  - `test_out_guard_fails_closed_without_git`:
    - a `tmp_path/repo/.git` folder, with `subprocess.run` patched to raise `FileNotFoundError`: refused;
    - the same with a real git that exits 128 on the fake `.git`: refused;
  - `test_out_guard_allows_outside_repo`: `tmp_path`.
- `test_sh_degree_above_source_refused`.
- `test_missing_viewer_dist_fails_without_data_only`, and `test_dist_without_build_info_refused` (ruling 29).
- `test_viewer_block_hashes_dist`: with a fake `dist` holding `index.html`, `assets/a.js` and `build-info.json`:
  - `viewer.files` hashes match;
  - `lock_sha256`, `build_commit` and `build_dirty` are copied;
  - changing `assets/a.js` changes the bundle hash.

**Steps**
1. Write the tests.
2. `programs.py`.
3. `guard.py`.
4. `tracks.py`.
5. `bundle.py`.
6. `workspace.py` and the conftest.
7. The CLI.
8. Docs, ADR-032 and the glossary.
9. `uv run pytest tests/viewer -q --durations=10`.
10. `make check` and `make e2e-cpu`.

**Commands**
```
uv run pytest tests/viewer -q --durations=10
D=$(mktemp -d) && uv run world2 viewer synth-workspace --out $D/ws && uv run world2 viewer export --scene simroom --workspace $D/ws --out $D/bundle --data-only
make check && make e2e-cpu
```

**Commit:** `Viewer: bundle exporter world2.viewer-bundle/1, track matching, output guard and SimRoom workspace`.
The body gives the pytest wall time before and after, ADR-032, and the spec amendments.

### Task 2: Golden conventions fixture (S5-R5; the Python half of S5-A4)

**Spec:** §5.3. Independent of Task 1. If Task 1 has not landed, this task creates the `viewer_app` block.

**Files**
- Create `src/world2/viewer/conventions.py` (`make_conventions_fixture() -> dict`, ruling 15).
- Modify `src/world2/cli.py`: `viewer conventions --out`.
- Create `tests/fixtures/viewer_conventions.json` (generated, committed, SimRoom-only).
- Create `tests/viewer/test_viewer_conventions.py`.
- Modify `docs/specs/S5-browser-viewer.md` §5.3 lines 165–167 (the ruling 15 amendment and the pixel-convention
  sentence).

**Tests (written first; ceiling 0.5 s)**
- `test_fixture_matches_generator`.
- `test_fixture_is_asymmetric`.
- `test_fixture_pixels_follow_camera_project`, including the mirrored check: flipping x moves at least one pixel by
  more than 5 px.
- `test_fixture_corner_order_is_box_corners`.

**Commands:**
- `uv run world2 viewer conventions --out tests/fixtures/viewer_conventions.json`;
- `uv run pytest tests/viewer/test_viewer_conventions.py -q --durations=10`;
- `make check`.

**Commit:** `Viewer: golden conventions fixture for Python and the browser viewer`.

### Task 3: `viewer/` scaffold, loader and convention maths (S5-A4, S5-R9)

**Spec:** §5.3, §5.4 (project), §5.6. Needs Task 2.

**Files**
- Create `viewer/package.json`:
  - `"private": true`, `"license": "UNLICENSED"`, `engines.node >=22.12`, exact pins;
  - scripts:
    - `gen`: `node scripts/gen.mjs`, which **is a no-op that exits 0 in this task** (I3);
    - `lint`: `biome check . && node scripts/check-no-html-sinks.mjs`;
    - `typecheck`: `tsc --noEmit`;
    - `test`: `vitest run`, which collects only `tests/**/*.test.ts`: `viewer/vite.config.ts` has a `test` block
      with `include: ["tests/**/*.test.ts"]` (review 2, finding 3; no separate `vitest.config.ts`);
    - `build`: `vite build && node scripts/build-info.mjs`.
  - Dependencies pinned now (I3): `three` and `@types/three` (the newest `three` release at least 14 days old that
    Spark 2.4.0's peer range accepts; the bake-off may re-pin it), `vite`, `typescript`, `vitest` and
    `@biomejs/biome`.
- Create `viewer/package-lock.json`, from `npm install --ignore-scripts` run **inside `viewer/` only** (A5).
- Create `viewer/scripts/gen.mjs` (no-op), `viewer/scripts/check-no-html-sinks.mjs` and
  `viewer/scripts/build-info.mjs`. The last writes `dist/build-info.json` with:
  - `commit` (`git rev-parse HEAD`);
  - `dirty` (`git status --porcelain -- .` is non-empty);
  - `lock_sha256` (the sha256 of `package-lock.json`).
- Create `viewer/tsconfig.json` (strict, `noUncheckedIndexedAccess`), `viewer/vite.config.ts` (`base: "./"`, and
  the Vitest block `test: { include: ["tests/**/*.test.ts"] }`, through `defineConfig` from `vitest/config`) and
  `viewer/biome.json`.
- Create `viewer/index.html` (the ruling 17 CSP) and `viewer/src/main.ts`.
- Create `viewer/src/bundle/types.ts` and `viewer/src/bundle/load.ts`. `wxyz → xyzw` happens here only.
- Create `viewer/src/math/conventions.ts`.
- Create `viewer/tests/conventions.test.ts` and `viewer/tests/load.test.ts`.
- Modify `Makefile`: a new block with `viewer-install`, `viewer-check`, `viewer-build`, `viewer-e2e` and
  `viewer-e2e-room` (each prints "added in Task 5" and exits 1 until then) and `viewer-e2e-clean`, plus its own
  `.PHONY:` line.
- Modify `.gitignore`: `viewer/node_modules/`, `viewer/.e2e/`, `viewer/test-results/`,
  `viewer/playwright-report/`, `viewer/src/generated/*.js` and `viewer/bakeoff/`.
- Create `tests/viewer/test_viewer_make.py` (ruling 28, second guard).

**Tests (written first)**
- `conventions.test.ts` [A4]: every camera × point, through the three.js pipeline, is within 0.5 px. A transposed
  `R` must fail.
- `load.test.ts`:
  - the quaternion is reordered once;
  - an unknown `schema` is refused;
  - a missing `bundle.json` gives a text error;
  - a bundle with `rollouts: []` and a `rollouts_note` shows the note.
- `test_make_check_needs_no_node` (pytest; ceiling 0.3 s).

**Steps**
1. Tests.
2. The scaffold and the lockfile. Try TypeScript 7.0.2. If `typecheck`, `vitest` or `biome` fails with it, pin
   6.0.3 after that one attempt.
3. The maths and the loader.
4. Make and `.gitignore`.
5. `make viewer-check`, then `make check`.

**Report:** the publish dates, `npm audit`, and which TypeScript and why.

**Commands:** `cd viewer && npm install --ignore-scripts` (once, to create the lockfile), then `make viewer-check`
and `make check`.

**Commit:** `Viewer: TypeScript project, loader, convention maths and make viewer-check`. The body records
TypeScript 7.0.2 or 6.0.3.

### Task 4: Rendering-library bake-off and ADR-033 (spec §5.2)

**Spec:** §5.2; S5-R3, R7 (input). Needs Tasks 1 and 3. Time-boxed to one working day.

**Files**
- A throwaway harness in `viewer/bakeoff/`, which is git-ignored and **not committed**.
- Modify `viewer/package.json` and the lockfile: pin the winner (re-pinning `three` if its peer range needs it) and
  `@playwright/test`. Remove the losers. A5 rules apply, and the report lists the publish dates and the audit.
- Create `viewer/src/render/backend.ts`, `viewer/src/render/<winner>.ts` and `viewer/tests/backend.test.ts`.
- Modify `viewer/index.html`, the CSP, if the winner needs it.
- Modify `memory/DECISIONS.md`: append "ADR-033 — Browser splat library: <winner> (proposed)". Its table has:
  - one row per candidate, for SimRoom and the room, each with an orbit and a move-one-piece-every-frame run;
  - median fps, slowest 1 % and first frame;
  - the blending verdict;
  - **headless software-rendered draw: yes/no and seconds** (I8);
  - the licence, the last release and offline yes/no.

**Steps**
1. Run `npx playwright install chromium` (approved, A5).
2. Per candidate:
   - (a) a 10 s orbit;
   - (b) the orbit while piece 7 moves every frame;
   - (c) **the headless check**: headless Chromium with `--use-angle=swiftshader --enable-unsafe-swiftshader`, the
     SimRoom bundle, a not-blank canvas within 20 s, with the time recorded.
3. The blending verdict.
4. SimRoom numbers on this Mac (headed Chromium).
5. Room numbers (controller step; see below).
6. Choose. Only candidates that pass (c) are eligible. If none passes, stop and report **BLOCKED** with the numbers.

**The room bundle for the bake-off (controller):**
```
export WORLD2_INPUT_ROOTS=<the Context value>
mkdir -p out/s5/room-ws
uv run world2 viewer export --scene mipnerf360_room --workspace out/s5/room-ws --out out/viewer/mipnerf360_room --data-only
```
If the room figures are not ready, ADR-033 is committed with the SimRoom numbers and the status "proposed, room
figures owed".

**Tests (written first):** `backend.test.ts` only. Python budget: 0 s.

**Commands:** `make viewer-check`; `make check`.

**Commit:** `Viewer: splat library chosen by bake-off (ADR-033) and render backend adapter`.

### Task 5: Viewer shell, serve and smoke test (S5-R3, S5-R8, S5-A7 part)

**Spec:** §5.4 "Look", "Safety and access"; §5.6. Needs Task 4.

**Files**
- Create the viewer modules:
  - `viewer/src/scene/world.ts`;
  - `viewer/src/scene/overlays.ts`: one `LineSegments` per box. The geometry holds the 8 local corners in
    `box_corners` order and is parented under the object's pose node.
  - `viewer/src/ui/objects.ts`: rows for every object, "not drawn at this detail level", and the not-movable
    reasons;
  - `viewer/src/ui/header.ts`: the scene, a 12-character hash, the Gaussian count, `labels_status` and
    `rollouts_note`;
  - `viewer/src/camera/{orbit,fly}.ts`;
  - `viewer/src/testhook.ts` (ruling 19).
- Create `viewer/tests/overlays.test.ts`: the box geometry corners, through the pose, equal the fixture's
  `corners_world` within 1e-6, in order; and the label text is built without HTML.
- Create `viewer/tests/paths.test.ts`: `runDir()` throws when `W2_E2E_DIR` is unset, and returns it when set.
- Create the browser-test files:
  - `viewer/e2e/paths.ts` (I4): the one repo-root helper,
    `REPO_ROOT = fileURLToPath(new URL("../..", import.meta.url))`. It exports:
    - `bundleDir()`: `W2_BUNDLE` resolved against `REPO_ROOT`, else `$W2_E2E_DIR/bundle`;
    - `runDir()`: `W2_E2E_DIR`. It throws a clear error when the variable is unset and never creates a folder of
      its own (review 2, finding 4): `make viewer-e2e` and `make viewer-e2e-room` set it (ruling 16).
    The serving and the expected pixels both use `bundleDir()`.
  - `viewer/playwright.config.ts`:
    - `testDir: "e2e"` and `testMatch: "**/*.spec.ts"` (review 2, finding 3);
    - Chromium, headless, with the swiftshader flags;
    - `webServer.command = "uv run world2 viewer serve --dir " + bundleDir() + " --port 4173"`;
    - `webServer.cwd = REPO_ROOT` (explicit);
    - `reuseExistingServer: false`.
  - `viewer/e2e/smoke.spec.ts`.
- Modify `src/world2/viewer/bundle.py` and `cli.py`: `viewer serve`, bound to 127.0.0.1, with no host option.
- Create `tests/viewer/test_viewer_serve.py` (ceiling 0.3 s): the server binds 127.0.0.1, and a missing folder is
  refused.
- Modify the `Makefile` `viewer-e2e` and `viewer-e2e-room` recipes to ruling 16's text.
- Modify `docs/specs/S5-browser-viewer.md`: the loopback note (A8, ruling 18).

**Tests (written first)**
- Smoke [A7 part]:
  - no console error;
  - **the canvas is not blank** (more than 1 % of pixels differ from the clear colour);
  - the object list rows equal the bundle's names in order;
  - every request is same-origin, `data:` or `blob:`;
  - the header shows `simroom`, the 12-character hash and `splat.count`;
  - keyboard focus is visible.
- `paths.test.ts` (Vitest): `runDir()` throws without `W2_E2E_DIR`.
- **One runner per folder (review 2, finding 3):** `cd viewer && npx vitest list` (what `npm test` collects) names
  no file under `e2e/`, and `./node_modules/.bin/playwright test --list` names no file under `tests/`. Both
  listings go in the task report.

**Commands:** `make viewer-check`; `make viewer-e2e`; `make check`.

**Commit:** `Viewer: shell with splat, orbit and fly cameras, overlays, object list, serve and smoke test`.

### Task 6: Replay and the geometry check (S5-R4, S5-A5, S5-A9)

**Spec:** §5.4 "Replay"; S5-A5, A9. Needs Task 5.

**Files**
- Create the replay modules:
  - `viewer/src/replay/track.ts` (ruling 21);
  - `viewer/src/replay/timeline.ts`: blocked frames are marked by shape and colour; the keys are Space, ←/→,
    Home/End, and `[`/`]`;
  - `viewer/src/replay/robot.ts`: `RobotSpec.radius` 0.3 and `camera_height` 0.6;
  - robot-camera mode.
- Modify `viewer/src/testhook.ts`: `seek`, `boxCornersPx` and `setOverlayFault` (rulings 19 and 20).
- Create `viewer/tests/track.test.ts`.
- Create `src/world2/viewer/corners.py`, the CLI `viewer corners`, and `tests/viewer/test_viewer_corners.py`
  (ceiling 1.1 s: 0.7 s, plus 0.4 s for the 320 × 240 workspace). The tests check:
  - frame-0 corners equal a direct `Camera.project(obj.corners())`;
  - the 5 frames are distinct;
  - each frame has at least one in-image corner;
  - excluded corners are listed with their reasons;
  - it exits 1 when fewer than 5 frames qualify (a rollout truncated to 3 frames);
  - `test_corner_fault_is_detectable` (ruling 20): on `make_simroom_workspace(..., image_w=320, image_h=240)`, the
    `offset-5cm` fault moves some compared corner of the five selected frames by ≥ 4 px (measured 7.90 px).
- Create `viewer/e2e/corners.spec.ts` (ruling 20). Its `globalSetup` runs
  `uv run world2 viewer corners --bundle <bundleDir()> --rollout <first> --frames 5 --out <runDir()>/corners.json`
  with `cwd: REPO_ROOT`.
- Modify `viewer/e2e/smoke.spec.ts`: pressing play advances the frame counter [A7 part].

**Tests (written first)**
- `track.test.ts` [A5]:
  - bit-identical poses at every `t[k]`;
  - `|q| = 1 ± 1e-6` between frames;
  - the slerp handles a sign flip;
  - times past the end clamp.
- `corners.spec.ts` [A9]:
  - 5 distinct frames, each with a non-zero compared count;
  - a maximum of ≤ 2 px;
  - the exclusions attached;
  - the negative case `setOverlayFault("offset-5cm")` gives more than 2 px.

**Commands:** `make viewer-check`; `make viewer-e2e`; `make check`.

**Room A9 (controller, after Task 4's room export):**
```
make viewer-e2e-room BUNDLE=out/viewer/mipnerf360_room
```
The target makes a fresh folder under `viewer/.e2e/`, sets `W2_E2E_DIR` and `W2_BUNDLE`, and runs
`e2e/corners.spec.ts` only (ruling 16). `W2_BUNDLE` is resolved against the repo root by `paths.ts`. The room bundle
for this run is exported without `--data-only`, after `make viewer-build`.

**Commit:** `Viewer: rollout replay, robot camera and the box-corner geometry check on drawn overlays`.

### Task 9: Bench mode, runbook, docs and results page (S5-R7, S5-A10 harness, S5-A12)

**Spec:** §5.5, §5.6, §6 A10–A12. Needs Task 6. It comes before the S3 merge, and keeps its number.

**Files**
- Create `viewer/src/bench.ts` (ruling 27): the record, the display and the downloaded file. The smoke test checks
  `?bench=1&bench_s=2`: every key is present, and the download parses.
- Create `src/world2/viewer/results.py` and the CLI commands `viewer bench-record` and `viewer results`.
- Create `tests/viewer/test_viewer_results.py` (ceiling 0.2 s):
  - `bench-record` merges a fake bench JSON with a fake bundle and keeps no absolute path;
  - an entry with the same bundle hash and browser is replaced;
  - `test_results_page_matches_json`: the committed `docs/results/viewer.md` equals the rendering of the committed
    `docs/results/viewer.json`.
- Create `docs/results/viewer.json` (`{"schema": "world2.viewer-results/1", "entries": []}`) and the generated
  `docs/results/viewer.md`: a header block, "not measured", thresholds quoted with `[estimate]`, and the device
  marked provisional (A7).
- Create `docs/runbooks/viewer.md` (header block), covering:
  - Node ≥ 22.12, `npm ci`, and `npx playwright install chromium`;
  - `make viewer-build`;
  - the SimRoom and room exports, with the exact `WORLD2_INPUT_ROOTS` and `--workspace out/s5/room-ws`;
  - `world2 viewer serve` (loopback only);
  - the bench procedure on the reference device, then `bench-record` and `results`;
  - what may not be done with a bundle (ADR-025/026);
  - room A9 (`make viewer-e2e-room BUNDLE=out/viewer/mipnerf360_room`);
  - the A11 Node-free command (ruling 28).
- Modify `docs/01-architecture.md`: a new §10 "Browser viewer". Bump the date.
- Modify `memory/GLOSSARY.md`: "Bench mode", "Test hook", "Piece".
- Modify `CLAUDE.md` Dev commands: the viewer make targets and the `viewer export|serve|results` lines, plus a doc
  map row for the runbook.
- Modify `docs/specs/S5-browser-viewer.md`:
  - §5.5 line 218 (bench output);
  - the A9 sizing rule (all listed files, with data-only and viewer sizes reported);
  - the A10 "loopback, device provisional" note.

**Commands:** `make viewer-check`; `make viewer-e2e`; `make check`; `make docs-check`.

**Report:** ADR-034 is not used (A13).

**Commit:** `Viewer: bench mode, results generator, runbook and architecture section`.

**Owner step (not this task).** The owner:
1. runs the bench on the reference device on the room bundle;
2. runs `bench-record` and `results`;
3. commits `Docs: viewer figures on the reference device` (S5-A10 evidence).

### Task 7: Edit, schema and export (S5-R6, S5-A6, S5-A8 function level). After the S3 merge.

**Dependency:** S3 Task 1 **(S3 contract, not built)**: `src/world2/proxy/edit.py` with `EditFile`, `EditFile.load`,
`apply_edits`, `EditError` and `EDITS_SCHEMA`. It is on the S5 branch through the controller's merge (A3).

**Files**
- Create `src/world2/viewer/schema.py` and the CLI `viewer schema --out` (ruling 14).
- Create `viewer/src/generated/edits.schema.json` (generated, committed).
- Create `viewer/scripts/gen-validator.mjs`, and replace the no-op `gen` script with it (I3). Pin `ajv` (A5).
- Create the edit modules `viewer/src/edit/{state,export,ui,name}.ts`:
  - select an object; drag on the floor; a yaw handle; typed values;
  - a pending list with undo;
  - the notice "Preview only — not simulated. Apply with `world2 edit`.";
  - moves disabled with the reason shown (ruling 7);
  - the Edit panel disabled with `edit_disabled_reason` when `edit_enabled` is false;
  - a `localStorage` draft, wrapped in try/catch;
  - `exportName(now, timeZone)` (I5).
- Create `viewer/tests/edit.test.ts` and `viewer/tests/name.test.ts`.
- Create `tests/fixtures/viewer_edit_example.json` and `tests/fixtures/viewer_edit_preview.json`, written by
  `UPDATE_GOLDEN=1 npx vitest run tests/edit.test.ts` and then committed.
- Create `tests/viewer/test_viewer_edit_schema.py`.
- Modify `viewer/e2e/smoke.spec.ts`: the export downloads a file that validates [A7 part].
- Modify `docs/specs/S5-browser-viewer.md` §5.4 lines 204–205.

**Tests (written first)**
- `edit.test.ts` [A6], with the clock frozen at `2026-11-16T09:05:00Z`, zone `UTC`:
  - move object 7, export, validate;
  - `base_program_sha` equals the fixture's;
  - the output equals the golden, and the preview equals the preview golden;
  - undo works, and a re-move replaces the first;
  - the draft survives a throwing `localStorage`;
  - moves are refused for a synthetic `articulated` object and for one with `source_count: 0`, each with its reason;
  - an object with `drawn: false` and `source_count > 0` can be moved;
  - with `edit_enabled: false`, nothing can be exported.
- `name.test.ts` [I5]: with the live clock, the name matches `^viewer-\d{8}-\d{4}$` and S3's
  `^[a-z0-9][a-z0-9_-]{0,63}$`. A fixed instant in `Asia/Tokyo` and in `UTC` gives the two expected strings.
- Pytest (ceiling 1.5 s):
  - `test_committed_schema_matches_model`;
  - `test_viewer_edit_file_loads` [A6];
  - `test_viewer_edit_applies_where_previewed` [A8 function level].

**Commands:**
- `uv run world2 viewer schema --out viewer/src/generated/edits.schema.json`;
- `make viewer-check`; `make viewer-e2e`; `make check`.

**Commit:** `Viewer: move objects, export world2.edits/1 validated against the generated schema`.

### Task 12 (new; P0): `world2 viewer export --edit NAME` (A2, I1). After S3 Task 4 is merged.

**Dependency:** these S3 pieces, all **(S3 contract, not built)**:
- S3 Task 2: `edit_splats`;
- S3 Task 4: the `edit` stage layout, `artifacts/edit/<scene>/<name>/` with `edits.json`, `program_before.json`,
  `program_after.json`, `splats_after.pt`, `metrics.json` (with the `edit` block) and `drive/after/`, plus the
  stage index `metrics.json` `edits[<name>]`.

**Files**
- Create `src/world2/viewer/edited.py` (ruling 30). Wire `export_bundle(edit=NAME)` and the CLI `--edit NAME`.
- Modify `src/world2/viewer/workspace.py`: `make_simroom_edit(ws, edits_path)`, which makes the edit with S3's own
  code, not by hand (review 2, finding 7). It runs the edit stage function that `world2 edit` runs, `stage_edit`,
  registered as `@stage("edit")` in `src/world2/stages.py` **(S3 contract, not built; plan-v3 Task 4)**:
  `stages.run("edit", "simroom", stages.load_stage_config("edit", "simroom", [f"edits={edits_path.resolve()}",
  "renderer=cpu", "image_w=48", "image_h=36", "orbit_views=4", "drive_frames=16", "fps=8"]), ws,
  TimeBudget.unlimited())` (`run` at `stages.py:1305`, `load_stage_config` at `:1333`; the overrides are S3 Task 4's
  test values, ruling 24). The edit file is the committed golden `tests/fixtures/viewer_edit_example.json`
  (Task 7). It asserts the stage index has `edits[<name>].complete` and `source_unchanged` true.
  - It is built once in `tests/viewer/conftest.py` (`viewer_edit_ws`, session scope, on a `shutil.copytree` of
    `viewer_ws`). If it takes 3 s or more, the tests that use it carry `@pytest.mark.slow` (a fixture cannot be
    marked itself); its measured time goes in the task report either way.
  - The refusal cases (ruling 30) copy that output into their own `tmp_path` and damage the copy.
- Create `tests/viewer/test_viewer_edited.py`.
- Modify `docs/specs/S5-browser-viewer.md` §5.1: the `--edit NAME` line (A2: "`--edit NAME` exports the after
  world of a `world2 edit` output as an ordinary bundle; tracks attach only when recorded under it").
- Modify `docs/01-architecture.md` §6.6: `source.edit`.

**Tests (written first; ceiling 1.5 s, plus the `viewer_edit_ws` fixture, measured on its own)**
- `test_edit_bundle_is_after_world` [I1]:
  - `program_sha == SceneProgram.load(program_after.json).sha()`;
  - piece 7 reassembles to the `splats_after` rows within 1e-5;
  - `source.edit` has the name, `edits_sha`, `base_program_sha` and both program hashes;
  - `edit_enabled` is false, with the reason.
- `test_edit_bundle_attaches_drive_after`: the only track is `edit-<name>-drive-after`, with form `current`.
- `test_proxy_rollout_refused_against_edited_program` [I1]: `attach_tracks([proxy r00000], program_after)` raises
  `BundleError`, and the edited bundle holds no proxy rollout.
- One test per refusal row of ruling 30, each on a damaged copy in its own `tmp_path`; each asserts exit 2, its own
  message and that no `--out` folder is created:
  - `test_edit_without_drive_refused`: `drive/after/` removed → "the edit is marked complete but has no drive clip";
  - `test_edit_drive_missing_file_refused`: `drive/after/cameras.json` removed → the message names `cameras.json`;
  - `test_edit_drive_foreign_hash_refused`: `meta.program_sha` removed, and in a second case replaced by the
    before world's hash → the ruling 9 refusal.
- `test_incomplete_or_unknown_edit_refused`: `complete: false` → exit 2; an unknown `NAME` → exit 2.
- `test_edit_bundle_guard_rejects_edit_dir` [C2]: `--out` inside the edit folder is refused.

**Commands:** `uv run pytest tests/viewer -q --durations=10`; `make viewer-check`; `make check`; `make e2e-cpu`.

**Commit:** `Viewer: export an edited world (--edit NAME) with its own tracks only`.

### Task 8: Command-level round trip in `make viewer-e2e` (S5-A8). After S3 Task 5 and Task 12.

**Dependency:** S3 Task 5 **(S3 contract, not built)**: `uv run world2 edit --scene SCENE (--edits PATH | --scan)
[--workspace DIR] [-o key=value ...] [--timeout S]`, with exit codes 0 (done and complete), 1 (stage error or
incomplete) and 2 (bad input).

**Files**
- Create `viewer/e2e/roundtrip.spec.ts`, which runs in `runDir()`, a fresh folder for each run (M2):
  1. In the browser, move object 7 by drag and a typed yaw, then download `edits.json` into `runDir()`.
  2. Run `uv run world2 edit --scene simroom --edits <runDir>/edits.json --workspace <runDir>/ws -o renderer=cpu
     -o image_w=48 -o image_h=36 -o orbit_views=4 -o drive_frames=16 -o fps=8`. It uses `cwd: REPO_ROOT`, a
     **timeout of 180 s** `[estimate]` (the child is killed on expiry), and asserts **exit code 0**.
  3. Read `<runDir>/ws/artifacts/edit/simroom/<name>/program_after.json`. Compare object 7 with the preview pose
     from `__world2.state().pending`: ≤ 1 mm and ≤ 0.1°.
  4. Run `uv run world2 viewer export --scene simroom --workspace <runDir>/ws --edit <name> --out
     <runDir>/edit-bundle --data-only`, with a timeout of 60 s, and assert exit 0.
  5. In `bundle.json`, assert, with no alternative (review 2, finding 7): `source.edit.name == <name>`, and
     `rollouts` is exactly one track, `edit-<name>-drive-after`, with `program_sha_form == "current"`. Assert also
     that `<runDir>/ws/artifacts/edit/simroom/<name>/drive/after/meta.json` exists in the S3 output.
     This closes the `[verify against S3 Task 4]` on `drive/after/meta.json`.
- The `Makefile` does not change.

**Tests:** the spec above. Python budget: 0 s.

**Commands:** `make viewer-e2e`; `make check`.

**Commit:** `Viewer: browser-to-world2-edit round trip and edited export in viewer-e2e`.

### Task 10 (P1): load an edit file; before/after; video beside the viewer (S5-R10, S5-R11). After S3 Task 4.

**Files**
- `viewer/src/edit/load.ts`:
  - validate with the compiled validator;
  - reject a foreign `base_program_sha`, showing both hashes.
- `viewer/src/replay/video.ts`: `media/<name>.mp4`, locked to the timeline.
- `src/world2/viewer/edited.py` `--edit NAME --with-before`: one bundle with both worlds.
  - The before world takes the proxy program and the proxy rollouts.
  - The after world takes the ruling 30 content, with `drive/before` and `drive/after` attached each to its own
    program by ruling 9.
  - The bundle adds a `worlds: {before, after}` block (an additive field, and an ADR-032 note in the commit body).

**Tests:**
- Vitest: load validation; the video time lock; the toggle.
- Pytest (ceiling 0.5 s): `--with-before` on `viewer_edit_ws`. Each world's tracks match only that world.

**Commit:** `Viewer: preview loaded edit files, before/after, and the rollout video`.

### Task 11 (last; owner review): CI job for the viewer (A6)

**Files:** `.github/workflows/ci.yml`. It gains a separate `viewer` job:
- `actions/setup-node`, pinned to a major, with Node 22;
- `make viewer-check` only.

It has no Playwright, no browser download and no Python provisioning: `viewer-e2e` in CI is deferred (A6), and A7
and A8 have local evidence. It does not touch the `check` job.

**The report flags the commit for the owner's review of `.github/`.**

**Commit:** `CI: viewer-check job`. This is its own commit.

## Spec coverage

| Item | Task | Test / evidence | Status at plan end |
|---|---|---|---|
| S5-R1 | 1 | `test_export_writes_bundle_and_validates` | |
| S5-R2 | 1 | `test_pieces_reassemble_source` | |
| S5-R3 | 5 | `smoke.spec.ts`, `overlays.test.ts` | |
| S5-R4 | 6 | `track.test.ts`, the smoke play check | |
| S5-R5 | 2, 3 | `test_viewer_conventions.py`, `conventions.test.ts` | |
| S5-R6 | 7 | `edit.test.ts`, the smoke export check | |
| S5-R7 | 9 (+ owner) | bench JSON; generated `docs/results/viewer.md` | |
| S5-R8 | 3, 5 | CSP; the smoke same-origin assertion | |
| S5-R9 | 3 | `make viewer-check`; ruling 28 | |
| S5-R10 | 12 (P0 part: edited export), 10 (P1: load, before/after) | `test_viewer_edited.py`; `load.test.ts` | |
| S5-R11 | 10 | `video.test.ts` (P1) | |
| S5-R12 | — | v1.1; hosting needs an ADR that supersedes ADR-026 | out of scope |
| S5-R13 | — | P2 | out of scope |
| S5-A1 | 1 | `test_export_writes_bundle_and_validates`, `test_export_leaves_upstream_unchanged`, the guard tests | |
| S5-A2 | 1 | `test_pieces_reassemble_source`, `test_cap_indices_exact`, `test_max_gaussians_export_counts` | |
| S5-A3 | 1 | `test_unrelated_hash_refused`, `test_missing_program_sha_refused`, the matching tests | |
| S5-A4 | 2, 3 | `conventions.test.ts` (< 0.5 px) | |
| S5-A5 | 6 | `track.test.ts` | |
| S5-A6 | 7 | `edit.test.ts` + `test_viewer_edit_file_loads` | |
| S5-A7 | 5, 6, 7, 9 | `smoke.spec.ts`, not-blank kept (I8) | |
| S5-A8 | 7, 8 | function level: `test_viewer_edit_applies_where_previewed`; command level: `roundtrip.spec.ts` | |
| S5-A9 | 6 (+ controller on the room) | `corners.spec.ts` on drawn vertices, with the negative case (`test_corner_fault_is_detectable`); SimRoom proves the path and conventions, the room run (`make viewer-e2e-room`) the accuracy | room run owed |
| S5-A10 | 9 (+ owner) | bench JSON → `viewer.json` → `viewer.md` | **pending**: owner confirms the device (A7) and measures |
| S5-A11 | 3 (guard), controller | the real Node-free `make check` (ruling 28) | **pending until INT-1** (C1) |
| S5-A12 | 1, 4, 9, 12 | docs/01 §6.6 and §10; runbook; ADR-032; ADR-033; glossary | |

## Python CPU budget in `make check` (C1)

| Where | Ceiling |
|---|---|
| Session fixture `viewer_ws` (once) | 0.5 s |
| Task 1 `test_viewer_bundle.py` | 4.0 s |
| Task 2 `test_viewer_conventions.py` | 0.5 s |
| Task 3 `test_viewer_make.py` | 0.3 s |
| Task 5 `test_viewer_serve.py` | 0.3 s |
| Task 6 `test_viewer_corners.py`, including the 320 × 240 workspace of `test_corner_fault_is_detectable` | 1.1 s |
| Task 9 `test_viewer_results.py` | 0.2 s |
| Task 7 `test_viewer_edit_schema.py` | 1.5 s |
| Task 12 `test_viewer_edited.py`, without the fixture | 1.5 s |
| Session fixture `viewer_edit_ws` (one real S3 edit stage run, once; review 2, finding 7) | 4.0 s `[estimate]` |
| **P0 total** | **13.9 s** `[estimate]` (9.9 s without `viewer_edit_ws`; target ≤ 10 s — **over, reported**) |
| Task 10 (P1) | 0.5 s |
| **P0 + P1** | **14.4 s** `[estimate]` |

- Tasks 4, 8 and 11 add 0 s.
- **Conflict (review 2, finding 7 against C1).** The `viewer_edit_ws` estimate is half of S3 Task 4's 12 s ceiling for
  two stage runs plus six short reason tests at the same overrides; it is not measured. If the fixture takes 3 s or
  more, the tests that use it carry `@pytest.mark.slow`, and the P0 sum of unmarked tests stays at 9.9 s; the
  fixture still runs in `make check` until INT-1 decides on deselecting `slow`. **Ruling (review 2 addendum):** the
  10 s target binds S5's tests that carry no `slow` mark (9.9 s planned); the `viewer_edit_ws` run is accepted as a
  `slow`-marked cost and is counted by INT-1 — a fixture made by S3's own code is worth its seconds. Task 12's
  report gives the measured time. The fixture asserts `complete is True` on the S3 output it builds; if the
  committed golden edit does not complete on SimRoom, the task stops and reports to the controller (the golden is
  S5's file and is corrected there; no assertion is weakened).
- No other S5 test is expected to reach 3 s. Any that does gets `@pytest.mark.slow`, and the task report says so.
- **The draft's sums were 13.5 s (P0) and 14.5 s (P0 + P1), not 12 s.**
- **INT-1 (controller).** On the integration branch (S1 + S3 + S5 + S2), run `time make check` three times and take
  the median. If it is over 120 s:
  - `make check` deselects `slow`;
  - a full target and CI run everything;
  - an ADR records it.
  S5-A11 stays `pending` until then.

## Open points

**Owner items**
1. `SceneProgram.sha()` depends on the schema version (F20). S5 works around it with legacy forms and does not
   change `sha()`. S3, which edits programs, is affected too.
2. CI never runs `docs-check` (F14).
3. The `pyproject.toml` licence field (`Apache-2.0`) versus ADR-026 (F15).
4. Confirm the reference device (A7). Until then, S5-A10 stays `pending`.
5. Confirm the loopback reading of FR-G4 (A8).
6. Review Task 11's `.github/` change.

**Controller items**
1. **C-1 Merge.** Merge `s3/object-edit` into `s5/browser-viewer` after S3 Tasks 1–5 are review-clean, before
   Task 7.
2. **C-2 A11 run.** Run ruling 28's Node-free `make check` and record the output.
3. **C-3 INT-1.** As in the budget section.
4. **C-4 Room runs.** In order:
   1. the room export (Task 4);
   2. the bake-off room numbers;
   3. room A9 (Task 6): `make viewer-e2e-room BUNDLE=out/viewer/mipnerf360_room`;
   4. the room bundle size (all files / data-only / viewer), reported with `bench-record`.
5. **C-5 ADR ledger.** ADR-034 is unused (A13).

**Risks**
1. `drive/after/meta.json` in the S3 stage is `[verify against S3 Task 4]`. If it is absent, `--edit NAME` refuses
   with the ruling 30 file-rule message (an edit with a site has no trackless export), and Task 12's fixture and Task 8 step 5 fail; the
   implementer reports it for a ruling against the merged S3 code.
4. The `viewer_edit_ws` fixture (one real S3 stage run) may push the P0 Python time over the 10 s target (budget
   section); it is measured in Task 12 and reported, not hidden.
2. No candidate may pass the headless criterion. Task 4 then reports BLOCKED.
3. TypeScript 7.0.2 may be incompatible with the tooling. A12 pins 6.0.3.
