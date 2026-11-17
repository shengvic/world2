# S3 object-edit demo — implementation plan, revision 3 (release v1.0)

- **Status:** revision 3, 2026-11-16: `plan-v2.md` with `plan-review-2.md` applied, then patched in place after
  `plan-review-3.md` (with its addendum) and the scoped re-check; accepted for the build. Not built. The review,
  check and notes files named here are in the git-ignored workspace `.superpowers/sdd/2026-11-16-s3-object-edit/`
  of the main checkout.
- **Last updated:** 2026-11-17
- **Related:** `docs/specs/S3-object-edit.md` (binding), `plan-review-2.md` (binding rulings, wins over review 1),
  `plan-review-1.md` (binding where review 2 does not replace it), `plan-v2-check-codex.md`, `plan-v3-notes.md`
  (where each finding is applied, flagged deviations, symbol probe), `docs/05-prd.md` (FR-E1 … FR-E7),
  `docs/01-architecture.md`, `docs/03-eval-plan.md`, `memory/DECISIONS.md` (ADR-021, -022, -023, -027, -028),
  `src/world2/proxy/program.py`, `src/world2/recon/gaussians.py`, `src/world2/render/backend.py`,
  `src/world2/render/compositor.py`, `src/world2/render/mesh2splat.py`, `src/world2/sim/world.py`,
  `src/world2/sim/rollout.py`, `src/world2/jepa/critic.py`, `src/world2/eval/jepa_metrics.py`, `src/world2/stages.py`

**Spec.** `docs/specs/S3-object-edit.md` is binding. Where this plan and the spec differ, the spec wins, except for the
amendments listed in ruling 24. Each amendment is made in the same commit as the code that needs it.

**Base and line numbers.** The base is branch `s3/object-edit` at `4350654` (worktree
`.worktrees/s3-object-edit`). Every existing symbol, path and `file:line` below was confirmed at `4350654` by the
symbol probe recorded in `plan-v3-notes.md`. S1's acceptance and docs-sync work (`c9678c9`, `70f0b10`) is already in
this base, so no task waits for an S1 merge.

**Context.** Today no code changes a scene after it is built. S3 adds:
- an edit file;
- a pure program edit;
- a splat edit;
- an `edit` stage with paired before/after clips and metrics;
- a first measurement of the critic on impossible edits.

Release scope is v1.0: S3-R1 … R8, R10, R11. S3-R9 (planning in the edited world) is a v1.1 P0. Filling exposed areas
is S8-R5 (v2.0).

## Global Constraints

- **Real data.** Real data never goes in git (`data/`, `artifacts/`, `out/`). Edit files hold IDs, poses and a hash,
  never an image, so they are committed under `configs/edits/<scene>/<name>.json`.
- **`out/` [review 2, I9].** `out/e2e` in the S3 worktree is that worktree's own regenerable output of
  `make e2e-cpu`; the make target may rewrite it. Nothing in the main tree's `out/` is read for writing, edited or
  deleted by any S3 task. Every other S3 output (pulls, R3) goes to a new directory.
  - Tests write under `tmp_path`.
  - `make e2e-cpu` writes to `out/e2e` (`Makefile:42–45`) and may reuse reconstruction checkpoints and rollouts found
    there. When a task needs a fresh e2e (Task 3), it runs `uv run world2 e2e-cpu` twice into new directories, a
    baseline `--out out/e2e-s3-t3-base-<date>` before the sort change and `--out out/e2e-s3-t3-<date>` after it, each
    with the matching `uv run world2 acceptance --scene simroom --evidence-map configs/evidence/simroom.e2e.yaml
    --evidence-root <dir> --out <dir>/acceptance --no-docs`, inside the S3 worktree.
    No earlier run directory is deleted.
  - Every Kaggle pull uses a new, run-specific `--dest` under the main tree's `out/s3/`
    (`<main checkout>/out/s3/`; files are added there, never edited or deleted) [review 3, I10].
- **Thresholds.**
  - Gate thresholds change only by ADR.
  - S3 thresholds stay `[estimate]`, and the four `S3.*` gates stay `binding: false`.
  - A threshold that cannot be met is reported to the controller with the measured value. It is never loosened in
    code, tests or docs.
- **Scene program.** `scene_program.json` stays at version 1; only `meta` grows. Any schema change goes with its
  tests and docs in the same commit.
- **GPU stacks and tests.**
  - GPU stacks (gsplat, V-JEPA 2) are imported lazily, and every S3 module has a CPU path.
  - Tests need no GPU and no download.
  - No S3 module imports `pycolmap`, directly or through `world2.capture.colmap` / `sparse_model`.
- **Determinism.** Rollouts are deterministic for a seed and a program hash.
- **Stages.** Stages read upstream only through `world2.kaggle.artifacts.find_input` (via `StageContext.input`) and
  write `artifacts/<stage>/<scene>/manifest.json`.
- **Repo invariants.**
  - `cameras.json` is the only pose format read downstream.
  - Quaternions are wxyz.
  - The world is z-up, with the floor at z = 0.
  - Object IDs are stable integers; `-1` is background.
- **Docs [review 2, 27].** A doc changes in the same commit as the behaviour it describes, and keeps its Status /
  Last updated / Related header. Interface docs (docs/01 contracts, the format ADR, spec amendments) land with the
  task that builds the interface. The register rows and docs/03 §2 describe Task 7's register change, so they land
  in Task 7. Result docs (docs/03 §3–§4 numbers, the results page) wait for R2/R3 and land in Task 7 or Task 9.
- **ADRs.**
  - `memory/DECISIONS.md` is append-only.
  - The last ADR at the base is ADR-028. S3 owns ADR-029…031 by the controller's reservation (S5 has 032–034, S2
    035–037): ADR-029 edit file format (Task 1), ADR-030 critic threshold (closing step), ADR-031 `set` op (Task 8).
- **Commits.**
  - Work is test-first: the failing test is written and run before the code.
  - `make check` (ruff, mypy, pytest) is green before every commit. A full e2e (ruling 13 for Task 3; `make e2e-cpu`
    for Tasks 4, 5, 6 and 7) is also green before the commits of Tasks 3, 4, 5, 6 and 7.
  - Every task report includes `uv run pytest <its new test files> --durations=10` and its risk line. Every new
    test that takes 3 s or more carries `@pytest.mark.slow` (marker declared in `pyproject.toml`; controller INT-1).
  - Lines are at most 120 columns. Every function has type annotations.
  - Commit subjects carry a component prefix (`Proxy:`, `Render:`, `Eval:`, `Stages:`, `CLI:`, `JEPA:`, `Docs:`).
  - Files are staged by name, never with `git add -A`.
  - Nothing is pushed.
  - Implementers dispatch no subagents.
- **GPU budget.**
  - Development uses the free Kaggle T4 only (ADR-027, ADR-028).
  - GPU time is counted in allocated GPU-hours (a T4 session allocates two GPUs).
  - The step ceiling is 2 allocated GPU-h.
  - **Enforced wall limits [review 2, I14].** `world2 kaggle push --timeout <s>` exists (`cli.py:355`) and becomes
    the kernel's `TIMEOUT_S` (`kaggle/templates/run.py.j2:12`). The template passes the stage
    `--timeout-s max(600, TIMEOUT_S − elapsed)` and `--margin-s` (`run.py.j2:92–94`), so bootstrap time counts inside
    the limit. `TimeBudget.from_timeout(timeout_s, margin_s)` caps the margin at 0.9 × timeout.
    `configs/kaggle/edit.yaml` sets `margin_s: 120`.
    - R1 [review 3, I5]: `--timeout 1200` (reserve 0.333 session-h = 0.667 allocated GPU-h; expected use about
      0.2 session-h). Bootstrap allowance about 240 s `[estimate]`: the stage gets 1200 − 240 = 960 s, stops
      starting new work at 840 s (`margin_s` 120 s before its limit) and has 120 s left to finalise.
    - R2: `--timeout 2160` (reserve 0.6 session-h = 1.2 allocated GPU-h; same bootstrap allowance and margin): the
      stage gets 1,920 s and stops starting new work at 1,800 s.
    - The two reserves sum to 0.667 + 1.2 = 1.87 allocated GPU-h, under the 2.0 ceiling. The ledger records the
      measured session seconds of each run.
    - If R1's measured bootstrap exceeds 480 s, R2's `--timeout` is re-derived from the measured bootstrap before
      R2 is pushed (still inside the ceiling).
    - The limit is cooperative: the stage checks `ctx.budget.should_stop()` per scanned object and per critic pair.
      The scan also does not start an object when the time left is less than the longest object time measured so
      far in that run (Task 5). Kaggle's own session limit is the hard stop.
    - The template's 600 s floor (`run.py.j2:92`) is never reached with these values.
    - R2 is pushed only after an extrapolation from R1's measured timings, written in the ledger, fits 0.6
      session-h. No `budget_s` key is added.
- **Modified existing code.** Each task names the existing code it changes:
  - `CpuSplatRenderer.render_torch` sort (Task 3, `backend.py:136`);
  - `e2e_cpu` (Task 4);
  - the `cli.py` shortcut, help and render-all lists (Task 5);
  - `GPU_STAGES` (Task 5);
  - the gate ID regex and two existing test assertions (Task 7);
  - `report.STAGES`, `collect` and `to_markdown` (Task 9);
  - `configs/evidence/mipnerf360_room.yaml` (Task 7).
  Nothing else in shared files is reordered or reformatted.
- **Session log.** The controller appends `memory/SESSION_LOG.md`; tasks do not.
- **Names [review 2, process rule].** Every existing symbol, attribute, signature, path and line this plan names was
  confirmed by the symbol probe at `4350654` (`plan-v3-notes.md`). An implementer who finds a name that does not
  match stops and reports it; it is not guessed. Names marked *new* are created by S3.
- **CPU test budget.** All S3 tests together add at most 44 s to `make check` (the sum of the per-module ceilings
  in ruling 23). Each task reports `--durations=10` for its new tests; a module over its ceiling is reported, not
  hidden by moving time to another module.

## Design rulings

Each ruling is a choice the spec leaves open, or a binding review ruling made concrete. The review ruling is named in
brackets.

1. **Module placement.**

   | Module | Contents |
   |---|---|
   | `src/world2/proxy/edit.py` | file format, `apply_edits`, placement |
   | `src/world2/render/edit.py` | `edit_splats` |
   | `src/world2/render/edit_clips.py` | cameras, routes, clip rendering |
   | `src/world2/eval/edit_metrics.py` | pixel metrics |
   | `src/world2/eval/edit_critic.py` | critic pairs |
   | `src/world2/eval/edit_pick.py` | demo pick from the scan |

   Proxy code does not import render code.

2. **Strict schema [I2].**
   - Every model of the edit file sets `model_config = ConfigDict(extra="forbid")`. This includes the edit file's own
     shape model, `BoxSpec`, which is converted to the program's `BoxShape`.
   - `SceneProgram` models are unchanged.

3. **Edit file location.** Edit files live at `configs/edits/<scene>/<name>.json`, which is the convention.
   - An absolute `edits=` path is used as is.
   - A relative path resolves against `world2.common.paths.repo_root()`. `configs_dir()` is
     `repo_root() / "configs"` (`paths.py:105–115`) and already resolves inside kernels.

4. **The hash check is in `apply_edits`.** A mismatch raises `EditError`, and the message names both hashes.

5. **New IDs never reuse a retired ID [open point 3].**
   - New ID = `max(IDs in the input program, meta.edit.max_id if present, every ID seen earlier in the same file) + 1`.
   - `apply_edits` writes `meta.edit.max_id`.

6. **The full `meta.edit` contract, written by `apply_edits` from Task 1 on [ruling 1, I3; review 2, C3].**

   ```json
   {"name": "demo", "edits_sha": "<64 hex>", "base_program_sha": "<64 hex>", "max_id": 10,
    "ops": [{"index": 0, "kind": "move", "id": 7, "new_id": null},
            {"index": 1, "kind": "duplicate", "id": 7, "new_id": 8},
            {"index": 2, "kind": "add", "id": null, "new_id": 9},
            {"index": 3, "kind": "add", "id": null, "new_id": 10},
            {"index": 4, "kind": "remove", "id": 10, "new_id": null}],
    "created": {"8": {"from": 7, "root": 7}, "9": {"from": null, "root": null}},
    "transient": [10]}
   ```

   - **Lineage is resolved over the whole op list first.** `apply_edits` replays the ops on an in-memory map
     `id → (from, root)`, then derives `created` and `transient` from the final state. `edit_splats` (ruling 14)
     reads only that result; it never replays ops.
   - **`from`** is the ID the op copied. It may itself be an ID created earlier in the same file, even one removed
     later in the file.
   - **`root`** is the ID in the *input* program whose Gaussians the survivor inherits, or `null`. It is the first
     input-program ID reached by following `from`, or `null` when the chain ends at an `add`. Removing the source
     later in the file does not cut lineage: `duplicate(7) → remove(7)` leaves the copy with `root: 7`, because the
     input splat still holds 7's rows.
   - **Composed transform.** For a survivor with a root, the transform is from the root's pose in `before` to the
     survivor's pose in `after` (ruling 14). Intermediate poses do not matter.
   - **`created`** lists survivors only: IDs created by this file and alive in `after`.
   - **`transient`** (sorted list, possibly empty) lists IDs created and removed inside the same file. They are never
     materialised, never reused (ruling 5: `max_id` counts them), and appear in `ops` as their `new_id`.
   - **Required chains** (tests in Task 1 and Task 2):
     - `add → remove`: the new ID is transient; `after` equals `before` except `meta`; no splat rows change.
     - `duplicate(7) → remove(copy)`: the copy is transient; nothing is appended; the splat equals the input.
     - `add → duplicate(added) → remove(added)`: the added ID is transient; the copy survives with `from` = the added
       ID, `root: null`, `appearance: "proxy"`, generated from its own shape in `after`.
   - **Chained files.** When the input program already has `meta.edit`, `root` is resolved against that program's
     IDs (all of them are input IDs for this file). The output `created` and `transient` hold only this file's IDs.
   - Other `meta` keys are kept.

7. **`duplicate` placement.**
   - A duplicate needs exactly one of `to` / `by`.
   - `name` is optional, with default `"<source name>_<new id>"`.
   - A copy gets `source="edit"` and `confidence=1.0`. It keeps the source's shape, `cls`, `mobility`, `mass`,
     `friction` and `color`.

8. **`add` takes a path-free primitive only [open point 4].**
   - The only path-free shape in `program.py` is `BoxShape` (`program.py:55`).
   - An add with `shape.type: "mesh"` raises
     `EditError("op <i> add: mesh shapes need file paths; an edit file carries none (path-free primitives only)")`.
   - Spec §5.3 "(primitive or mesh)" is amended in the Task 1 commit. Mesh adds wait for a path-free asset reference;
     this is reported to the owner with S3.

9. **`by` semantics.**
   - `dpos` has 2 or 3 numbers; with 2, z is unchanged.
   - `dyaw_deg` rotates about world z through the object centre: `quat_new = quat_z(dyaw) ⊗ quat_old`, using
     `se3.quat_from_yaw`.
   - A `to` without an orientation keeps the old orientation.
   - A move of an `articulated` object raises `EditError` naming the ID (finding F10).

10. **Placement (SAT) [Minor; review 2, I20].** No approximations. Each object (and each wall) is an oriented box
    with centre `c`, unit axes `A0, A1, A2` (the columns of `Pose.matrix()[:3, :3]`) and half-extents `h` (from
    `bbox_size()`). Its 8 corners are `c + Σ ±h_i A_i`.
    - **Walls** are boxes (`Wall` fields `p0`, `p1`, `height`, `thickness`):
      - centre `((p0 + p1)/2, height/2)`;
      - axes = unit `p1 − p0`, its in-plane normal, and z;
      - half-extents `(|p1 − p0|/2, thickness/2, height/2)`.
    - **Box–box overlap: full 15-axis SAT on 3-D OBBs.** Candidate axes: the 3 axes of A, the 3 of B, and the 9 cross
      products `Ai × Bj`. Every axis is normalised. A cross axis with norm < 1e-9 is skipped (parallel edges; the
      face axes already cover that case).
    - **Overlap on axis `L`.** `o(L) = rA(L) + rB(L) − |(cB − cA)·L|`, with `rA(L) = Σ h_i |Ai·L|`.
    - **Overlap depth.**
      - If any `o(L) ≤ 0`, the boxes are separated and the depth is 0.0.
      - Otherwise the depth is `min_L o(L)`, the minimum translation distance. So a box fully inside another gives a
        positive depth.
    - **Floor (8 corners).** `z_low = min` corner z over all 8 corners. A box reaching below z = 0 counts through
      `gap_m < −0.02` (below). The floor is support, not an obstacle.
    - **Ceiling (8 corners).** When `room.ceiling_height` is not `None`, `below_ceiling = max corner z ≤
      ceiling_height + 0.005`. When it is `None` (the default, open layout), `below_ceiling = true`.
    - **Inside the floor (8 corners).** All 8 corners' xy lie inside `room.floor_polygon` (even-odd test). This is
      `True` when the room has no polygon.
    - **Supported.** Let `z_low` be the min corner z of the edited box. The object is supported when:
      - `|z_low − 0| ≤ 0.02` m (`supported_by = "floor"`); or
      - `|z_low − top_k| ≤ 0.02` m for another object `k` whose box is *level* (its local z axis within 1e-6 rad of
        world z, so its top face is the plane `z = top_k = c_k.z + h_k.z`), and whose top-face rectangle overlaps the
        edited box's footprint (the xy convex hull of its 8 corners), tested with the 2-D SAT on both polygons' edge
        normals (`supported_by = "object:<k>"`).
      - A tilted object is never a supporter (its top is not a plane at one height).
      - **Tilted edited object [review 3, I6].** The edited object is *level* when its box z axis is within
        `LEVEL_TOL_RAD` of world z. A tilted edited object is supported only by the floor (`|z_low − 0| ≤ 0.02` m);
        over any other object it is unsupported: `supported_by = null` (the report's "supported: false") and
        `support_reason = "tilted_object_needs_floor"`, so `possible` is false and the edit is impossible.
        `support_reason` is `null` whenever `supported_by` is not null. A level edited object keeps the rule above (bottom
        face = footprint, overlap with a level supporter's top face at matching height).
      - These two restrictions are stated in the format ADR and in spec amendment (i), and flagged in the notes.

      `gap_m = z_low − z_support` is measured to the nearest candidate (the floor or the highest level `top_k` below
      `z_low + 0.02`).
    - **`possible`.** `max_overlap_m ≤ 0.005` `[estimate]` and `inside_floor` and `below_ceiling` and
      `supported_by is not None`.
    - **Cost.** Probe: 188 µs per 15-axis test in pure Python. A room scan (about 40 objects × 64 candidates × about
      43 tests) is about 20.7 s of GPU-run wall time, inside R1's budget. CPU tests call it a few hundred times.
    - **Tilted-box test.** A box with half-extents (0.2, 0.3, 0.4) rotated 30° about the axis (1, 1, 0)/√2:
      at the origin it overlaps a level 0.1-half-extent box at the origin with depth > 0 (probe 0.3354) and a level
      box at (3, 0, 0) with depth 0.0. Centred at z = 0.5 its 8 corners span z −0.0232 … 1.0232, so `gap_m` is
      −0.0232 and the placement is reported below the floor (`gap_m < −0.02`), which 4 bottom corners would miss.

11. **Proxy-geometry locality masks [I4].** The spec's intent binds: a Gaussian that sticks out of the proxy box and
    moves with the object must lower the number. So masks come from the program's shapes, not from labels.
    - **Mask render.** For a program `p` and a set of edited IDs `E`:
      1. `g = program_to_gaussians(p, spacing, mode="proxy", textured=False, seed=0)`.
      2. Build `cols`, an `(N, 3)` float32 tensor on the renderer's device: channel 1 = 1.0 for rows with
         `object_ids ∈ E`, channel 0 = 1.0 for every other row, channel 2 = 0. `GaussianSet` has no colour attribute
         the renderer reads (`colors_rgb()` derives colour from `sh0`); `g` and its `sh0` are not touched.
      3. `renderer.render(g, cam, colors=cols)` with the same renderer and camera as the RGB
         (`CpuSplatRenderer.render` uses `colors` in place of `gs.colors_rgb()`, `backend.py:96`).
      4. `mask_p = seg_from_channels(rgb, [-1, 1], alpha)[...] == 1`, with `seg_from_channels` from `backend.py:272`
         and `min_alpha 0.2`. Channel 0 maps to background, channel 1 to "edited".
    - **Final mask.** `mask = dilate(mask_before | mask_after)`, using `cv2.dilate` with a square kernel of radius
      `ceil(0.03 × hypot(w, h))` px. At 64×48 that is 3 px; at 256×192 it is 10 px.
    - **Inputs.** The `spacing` is the splat's `meta["spacing"]` (default 0.05). `E` is every ID an edit touches:
      moved, removed, the duplicate sources and the created IDs.
    - The spec §5.5 mechanism sentence is amended in the Task 3 commit.

12. **Locality PSNR.**
    - Computed on float32 RGB in [0, 1] with `max = 1.0`, over pixels outside the mask, all three channels.
    - Zero MSE is recorded as 100.0. Every value is capped at 100.0, so values above 100 dB are recorded as 100.0.
    - An empty pixel set gives `None`. The view is skipped and listed.
    - `pass = min ≥ 40.0` `[estimate]`. `pass` is `None` when every view is `None`.
    - Pixel metrics read the in-memory float renders, never the mp4.

13. **Stable depth order in the CPU renderer [I4 consequence].**
    - The problem: `CpuSplatRenderer.render_torch` sorts with `torch.argsort(z[idx])` (`backend.py:136`), which is
      not stable. Regular grid samples on walls and floor share camera-z exactly. Any change to the Gaussian set
      therefore reorders the compositing of tied Gaussians across the whole image.
    - Measured: the clean move scored 38.30 dB outside the mask, with differing pixels up to 30 px from it.
    - The fix: `torch.argsort(z[idx], stable=True)` in Task 3 (`backend.py:136`).
    - **Regression fixture [review 2, 26].** Two Gaussians at the same camera depth whose footprints overlap one
      chosen pixel, with different colours (red, blue) and different opacities (0.6, 0.9). The test asserts the
      pixel's colour equals the front-to-back composite in row order, and that it changes when the two rows are
      swapped. This replaces v2's plane test.
    - **Shared CPU output changes [review 2, I8].** The sort feeds synthetic capture, recon targets, segmentation,
      rollouts and JEPA inputs. Probe on the session fixture: 104,311 RGB components and 6 segmentation pixels change,
      max RGB change 0.1523; lift/object recovery stays 7/8. Task 3 runs a fresh full e2e before its commit (Global
      Constraints, `out/`) and reports the e2e acceptance; if any e2e gate changes status, Task 3 stops and reports
      BLOCKED. Committed SimRoom numbers in tests may need regeneration; the tests that depend on CPU renders are
      `tests/conftest.py:35–48`, `tests/test_proxy_pipeline.py:33–41`, `tests/test_stages_and_kaggle.py:18–61` and the
      recon path `src/world2/recon/train.py:100,138`. `tests/test_reliability.py:107` is not sort-dependent (constant
      head). A regenerated number is listed in the task report with old and new values; it is never loosened.
    - gsplat sorts on the GPU. Its tie behaviour is `[verify]`; R1 reports the order diagnostic (ruling 21).

14. **`edit_splats` keeps index order and works on net geometry [I3, I4].**
    - **Input.** `edit_splats(splats, before, after)` reads `after.meta.edit`.
    - **Moved objects.** For every ID present in both programs whose pose changed (any `pos` or `quat` component
      differs by more than 1e-9), the rows `object_ids == id` are rewritten *in place by index*. The transform is
      `T = after.pose.matrix() @ inv(before.pose.matrix())`, and the new `means`/`quats` are those of
      `GaussianSet.transformed(T)` on that subset. The net effect is used: move→move composes to one transform, and a
      move undone later gives `T = I` and bit-identical rows.
    - **Removed objects.** Rows of IDs in `before` but not in `after` are dropped with `subset(keep)`. Relative order is
      kept.
    - **Created objects: survivors only [review 2, C3].** Each key of `meta.edit.created` (survivors, ruling 6), in
      ascending new-ID order (which is creation order), is appended after the kept rows. `transient` IDs are never
      materialised.
      - **`root` not null.** Copy the root's rows from the *input* splat. Transform them from the root's pose in
        `before` to the survivor's pose in `after` (the composed transform). Set `object_ids` to the new ID.
        `appearance: "splat"`.
      - **`root` null.** `program_to_gaussians(<one-object program holding the survivor as it is in after>, spacing,
        mode="proxy", include_room=False, seed=0)`, with IDs set to the new ID. `appearance: "proxy"`.
      - **Colour [review 2, I20].** This is exactly what `"proxy"` mode already does (`colour_for`, nested in
        `program_to_gaussians`, `mesh2splat.py:122`): `category_color(cls)` when `canonical_category(cls)` is in
        `BOX_PALETTE`, else `id_color(new_id)`. `obj.color` is ignored in `"proxy"` mode. A test adds a `crate`
        (not in the palette) and asserts `id_color(new_id)`.
    - **Untouched objects and the background.** Their rows keep their values and relative order: the tensors are
      taken by index, never recomputed.
    - **Errors.** Zero Gaussians for an ID that is moved, removed or used as a root raises
      `EditError("object <id> has no Gaussians in the splat")`.
    - **Per-op report.** It follows `meta.edit.ops`, one entry per op:
      `{index, kind, id, new_id, n_gaussians, appearance, view_dependent, sh_rotated, transient}`. For an op whose
      `new_id` is transient, or a `remove` of a transient ID, `transient: true`, `n_gaussians: 0` and `appearance:
      null`. A `set` op reports `n_gaussians` of its target and `appearance: null` (rows unchanged).
      - `view_dependent = shN.shape[1] > 0`.
      - `sh_rotated` is always `false`. It is recorded only for ops that rotate: a yaw change above 1e-6 rad or any
        tilt.
    - **Purity.** The input `GaussianSet` is not mutated.

15. **Orbit clips.**
    - **Edit site.** The centre is the mean of every before and after centre of the edited IDs.
    - **Radius.** `max(1.2, 1.5 × the largest edited half-diagonal + half the largest before–after distance)` m.
    - **Eye height [review 2, C1].** `top = ` the max corner z of every edited box, before and after. Eye height is
      `min(top + 0.8, room.ceiling_height − 0.2)` m when `room.ceiling_height` is not `None`, and `top + 0.8` m when
      it is `None` (the default; no ceiling cap).
    - **Views.** Equally spaced on the full ring, starting at azimuth 0.
    - **Eye placement.** Each eye goes through `free_eye(camera_grid(before), eye, centre)` and then must pass
      `camera_grid(before).is_free` and `camera_grid(after).is_free`. Its fallback can return an occupied cell. An eye
      that fails is dropped and counted in `clips.orbit_dropped`.
    - **Too few views [review 2, I10].** If fewer than `ceil(orbit_views / 2)` eyes survive, the orbit clips are still
      written from the survivors, and the edit is `complete: false` with reason `orbit_too_few_views`.
    - **Zero survivors [review 3, I11].** With no surviving eye no orbit clip is written (`write_mp4` raises
      "write_mp4: no frames", `common/io.py:125–127`) and no orbit metric is computed. `metrics.json` is still
      written, `complete: false`, with `orbit_too_few_views` in `incomplete_reason` (the status of the
      too-few-views case) and the orbit-based checks null and listed in `gates.not_measured`
      (`locality_psnr_min_db`; `hole_fraction` and `order_check_psnr_db` are null too).
    - **Room.** 24 views `[estimate]`, 256×192, fov 70°.
    - **SimRoom tests.** 8 views, 64×48.

16. **Drive clips [I5; review 2, C1, I10].**
    - **Primary site.** The first op that has a site, in op order: a `move`/`remove` gives its target's old place; an
      `add`/`duplicate` gives the survivor's new place. For `move` the old place is used: the route must cross where
      the object was. Ops on transient IDs and `set` ops have no site. A file with no site is set-only (ruling 27).
    - **Candidate endpoints.** A fixed list of 24: angles `θ_k = k × 22.5°` for k = 0…7, times distances
      `d ∈ (1.5, 2.0, 1.2)` m. The order is distance-major, then angle starting at `k = seed mod 8`.
    - **Endpoints.** `start = site − d·u(θ)` and `goal = site + d·u(θ)`, so the straight line passes through the site.
    - **Acceptance of a candidate.** Checked in this order; the first candidate that passes all three is used:
      1. *Route:* both endpoints are `is_free` in `robot_grid(before)` and `robot_grid(after)`, and `plan_path`
         (`sim/planner.py:134`) returns a route on each world's own `robot_grid`.
      2. *Camera:* a free external camera exists for this route (below).
      3. *Crossing:* the executed check below passes.
    - **Failure outcomes (one test each).**
      - No candidate passes step 1 → no drive clip; `complete: false`, reason `drive_no_route`.
      - Some pass step 1 but none passes step 2 → no drive clip; `complete: false`, reason `drive_no_camera` (new;
        flagged in the notes).
      - Some pass steps 1–2 but none crosses → the clip is written from the last candidate that passed steps 1–2,
        `drive.crosses_edit_site = false`, and the edit is `complete: false`, reason `drive_missed_site`.
    - **Execution, per world.** This reuses the code path of `sim/rollout.py:346` (also `eval/navigation_baseline.py:57`
      and `eval/planning_eval.py:314`), which places the robot at a route start with z = 0.0:
      1. `world = World.from_program(p)` and `world.settle(settle_s)`.
      2. `world.set_robot_pose(np.array([start[0], start[1], 0.0]), yaw0)`, with `yaw0 = atan2` of the first route
         segment. `World.set_robot_pose(pos, yaw)` (`sim/world.py:127`) writes a 3-D position.
      3. `timeline = Timeline().add(0.0, FollowPath(route))` (`Timeline.add(t, action)`).
      4. `run_rollout(world, timeline, cfg, camera_fn, grid=robot_grid(p))` with an all-keyword config
         [review 3, I3]: `cfg = RolloutConfig(fps=fps, duration_s=drive_frames / fps, camera="fixed",
         image_w=image_w, image_h=image_h, fov_x_deg=fov_x_deg, settle_s=settle_s, seed=seed)`. Every other
         `RolloutConfig` field (`sim/rollout.py:24–55`: `astar_frac`, `random_heading`, `turn_frac`, `arc_frac`,
         `stop_frac`, `reverse_prob`, `blocked_frac`, `press_prob`, `press_frames`) stays at its default; they drive
         `sample_timeline` only, which the drive clip does not call. `run_rollout` (`sim/rollout.py:216`) reads
         `cfg.fps`, `cfg.n_frames` and `cfg.camera` (into `meta`); `camera="fixed"` records the shared fixed camera.
    - **Executed check.** The rollout's `robot_base` xy enters the target footprint (xy convex hull of its 8 corners),
      inflated by the robot radius:
      - for move/remove, the old footprint, in the *after* world;
      - for add/duplicate, the new footprint, in the *before* world.

      The result is recorded as `drive.crosses_edit_site`, with `drive.crossing_frames` (the frame indices inside the
      footprint), which the critic window rule uses (ruling 22).
    - **Camera.** One fixed external camera is shared by both worlds:
      - placed at the orbit radius on the side perpendicular to the route, at the orbit eye height, looking at the
        site;
      - `free_eye`, then checked with `is_free` in both `camera_grid`s;
      - on failure, the opposite side, then the other 6 perpendicular offsets at 22.5° steps (8 tries per route).

      `camera_fn` returns that camera for every frame, as the fixed branch of `camera_fn_for` does
      (`rollout.py:189–193`, built with `fixed_camera`, `sim/cameras.py:75`). Before and after `cameras.json` must be
      byte-equal, and the stage asserts it. `drive.camera_free` is recorded.
    - **Room.** 64 frames at 12 fps.
    - **SimRoom.** 16 frames at 8 fps.

17. **Settle.**
    - The stage settles a copy: `World.from_program(program_after).settle(settle_s)`. `program_after.json` keeps the
      requested poses.
    - `settle_penetration_m` is the `SettleReport.max_penetration` when `placement.possible` is true. Otherwise it is
      `null`, because the gate does not apply.
    - Static objects get no MuJoCo body (`world.py` `obj_body`), so placement carries their validity.

18. **Determinism [C4].**
    - The `drive/after/` rollout is run a second time in the same process, on a fresh `World`, and saved to a
      temporary directory.
    - `determinism = (sha256_file(drive/after/rollout.npz) == sha256_file(<second>/rollout.npz))`.
    - NumPy writes ZIP entry dates of 1980-01-01, so identical arrays give identical bytes.
    - There is no `content_sha`.
    - `determinism` is `null` when no after-rollout exists.

19. **Incomplete edits and finalisation [I8; review 2, C4, I10, 21].**
    - **`incomplete_reason`** is a list of strings, in detection order: `missing:<path relative to the edit dir>` for
      each missing §5.4 output, plus any of the codes `drive_no_route`, `drive_no_camera`, `drive_missed_site`,
      `orbit_too_few_views`, `time_budget`, `scan_no_evaluable` (scan only, ruling 20). Empty list when complete.
    - **Finalisation order.**
      1. Write every output except `d/metrics.json`.
      2. Compute completeness over every §5.4 path **except** `metrics.json`, plus the reason codes above.
      3. Write `d/metrics.json` last, with `complete` and `incomplete_reason` inside it, through `save_json`, which is
         already atomic (`common/io.py:29`, temp file then rename).
      4. Confirm `d/metrics.json` exists; only then merge the edit into the stage index (ruling 20). A missing file at
         this point raises (a bug, not a partial edit).
    - **Fresh-directory test.** A clean SimRoom edit in a new `tmp_path` workspace ends `complete: true` with an empty
      `incomplete_reason`.
    - The stage's returned dict carries `complete: false` when the edit is incomplete; `stages.run` then writes status
      `partial` (`stages.py:1317`).
    - `kaggle/stage.py` returns 0 whenever `stages.run` returns (`stage.py:39`, `:44`), including for
      `complete: false`; a raised exception exits non-zero. So the `world2 edit` command reads `complete` and exits 1
      on an incomplete edit.
    - The e2e step asserts every output exists and `complete is true`.

20. **The edit index [C2; review 2, I12].**
    - `stage_edit` loads the existing stage `metrics.json` (if any) and merges this edit's summary into
      `index["edits"][<name>]`.
    - It returns the whole merged index, plus the scalars `n_edits`, `edit_names` (sorted, comma-joined), `last_edit`,
      `complete`, `renderer` and `device`.
    - `stages.run` writes the returned dict as the stage `metrics.json` (`stages.py:1319`). The manifest keeps the
      scalars (`stages.py:1327`).
    - **Scan mode carries the index forward.** A scan writes its results to `scan.json` and returns the previous
      stage `metrics.json` content (its `edits` index unchanged, or `{"edits": {}}` when none) with the scan summary
      under a `scan` key. A scan never erases the index. Test: demo, then scan → `edits["demo"]` is still there.
    - **Top-level `complete` is this invocation's status [review 3, C1].** `stages.run` reads the returned
      top-level `complete` (`stages.py:1317–1319`: `"done" if metrics.get("complete", True) else "partial"`). An
      edit run returns its own edit's `complete`; a scan returns `scan.complete`. Per-mode statuses stay in the
      index (`edits[<name>].complete`, `scan.complete`). A failed scan never returns a top-level `complete: true`
      carried from an earlier demo: it returns `complete: false` and `world2 edit` exits 1, after a demo or fresh;
      the earlier demo entry is kept byte-unchanged under its own key.

21. **Renderer and GPU bootstrap [C1; review 2, C5, I13].**
    - **How the renderer is chosen today.** `StageContext.renderer()` (`stages.py:59–62`) returns
      `get_renderer(str(cfg.get("renderer", "auto")), eps2d=float(cfg.get("renderer_eps2d", 0.3)))`.
      `get_renderer` (`render/backend.py:262`) returns `GsplatRenderer` for `"gsplat"`, or for `"auto"` when
      `gsplat_available()`; `CpuSplatRenderer` for `"cpu"` or for `"auto"` without gsplat. `configs/rollouts.yaml:16`
      holds `renderer: auto`.
    - `configs/edit.yaml` holds `renderer: auto` and `renderer_eps2d: 0.3` by default. The value is never null.
    - `configs/kaggle/edit.yaml` sets `gpu_stack: true` and `margin_s: 120`, and has **no** `renderer` key: the
      kernel template forwards only `OVERRIDES` (`kaggle/templates/run.py.j2:14`, from `render_kernel(...,
      overrides=...)`), so such a key would be dead. No change to `kaggle/cli.py` or `run.py.j2`.
    - R1 and R2 pass `-o renderer=gsplat` explicitly, so a missing GPU stack fails the run instead of falling back to
      the CPU renderer. The Task 5 kernel test calls `render_kernel("edit", "mipnerf360_room",
      overrides=["renderer=gsplat"], ...)` and asserts `"renderer=gsplat"` is in the rendered `OVERRIDES` line.
    - `edit` joins `GPU_STAGES` (`kaggle/cli.py:21–33`).
    - Assets are moved with `assets.to(renderer.device)`, as at `stages.py:689`.
    - **Recorded kind and device.** Renderers carry no kind attribute. A new helper
      `renderer_kind(r) -> str` in `render/edit_clips.py` maps `type(r).__name__`:
      `{"GsplatRenderer": "gsplat", "CpuSplatRenderer": "cpu"}`, else the class name. `device` is
      `r.device.type` (both renderers hold a `torch.device`, `backend.py:82`, `:192`). Every `metrics.json` and the
      index scalars record `renderer` and `device`. R1 and R2 acceptance checks require `renderer == "gsplat"` and
      `device == "cuda"`.
    - **Order diagnostic (replaces v2's tie check).** `order_check_psnr_db`: the PSNR between a render of the input
      splat and a render of the *same* Gaussians with the edited object's rows moved to the end of every tensor
      (`means`, `quats`, `scales_log`, `opacities_logit`, `sh0`, `shN`, `object_ids`), over the orbit cameras. Same
      set, row order only; any difference is the renderer's order dependence among depth ties. Recorded per edit (orbit
      cameras) and in `scan.json` for the top-ranked object (the 8 scan views); a reported diagnostic, not a gate. On the CPU renderer
      after Task 3 it is 100.0, which a test asserts on the table (ID 4), whose rows are not already last. Probe
      (`plan-v3-notes.md`): with today's unstable sort the check gives 41.28 dB min for ID 4 and 40.93 dB for ID 2;
      with the stable sort 100.0 for IDs 2, 4 and 7. ID 7 (the box) is 100.0 even unstable, because its rows are
      already last, so it cannot be the test object.

22. **Critic protocol [I6, I7; review 2, I11].** Covered in full in Task 6.
    - Pairs are scored by `jepa.critic.energy(model, z, actions, context=2)` (`jepa/critic.py:12`) on a slice of
      `window` latent steps, with the same `window` and `context` as `eval/jepa_metrics.critic_metrics`:
      - `window = train_context + train_horizon`;
      - `context = max(1, train_context // 2)` (`stages.py:925–931`);
      - no window averaging.
    - **Which window.** `energy` takes any `(S, N, D)` slice, so the window is chosen per pair: for a ghost pair, the
      `window`-step slice `z[s:s + window]` that contains the latent step of the middle ghost-crossing frame (`s`
      clamped to `[0, n_steps − window]`); for every other class, `s = 0` (the first window, as `critic_metrics`
      does, `jepa_metrics.py:220–223`). Both clips of a pair use the same `s`. A latent step covers `tubelet`
      frames (`tb = tubelet or frames // n_steps`, as in `jepa/data.py:21`).
    - The pair record stores `window_frames = [s × tb, (s + window) × tb)` and `crossing_frames`. A ghost pair is valid
      only when they intersect; a test asserts it.
    - AUROC is `critic.auroc(possible, impossible)` (`jepa/critic.py:36`). Impossible scores higher, so a separated
      case gives 1.0.

23. **CPU test fixtures and ceilings [I12].**
    - **Fixture `edit_room`.** `SimRoomSpec(spacing=0.25, image_w=48, image_h=36, n_ring=4, n_corner=0,
      objects=["table", "bin", "box", "chair", "cabinet"])`, which gives 3,696 Gaussians. It is shared by every S3
      module except the A6 tests.
    - **Fixture `edit_room_fine`.** `SimRoomSpec(spacing=0.15, image_w=64, image_h=48, n_ring=8, n_corner=0,
      same objects)`, which gives 9,624 Gaussians. Used by the two A6 tests only.
    - Both are session-scoped and added to `tests/conftest.py`.
    - IDs are the indices in `SIMROOM_OBJECTS`: chair 2, cabinet 3, table 4, bin 6, box 7.
    - Per-module ceilings (sum 44 s):

      | Module | Ceiling |
      |---|---|
      | `test_edit_program` | 2 s |
      | `test_edit_splats` | 4 s |
      | `test_edit_metrics` | 14 s |
      | `test_edit_stage` | 12 s |
      | `test_edit_cli` | 4 s |
      | `test_edit_critic` | 6 s |
      | Tasks 7–9 tests | 2 s |

24. **Spec amendments, each in the commit that needs it.**

    | Amendment | Change | Commit |
    |---|---|---|
    | (a) | Example path `configs/edits/<scene>/<name>.json` | Task 1 |
    | (b) | New IDs skip retired IDs via `meta.edit.max_id` | Task 1 |
    | (c) | §5.3 `add` takes path-free primitives only | Task 1 |
    | (d) | §5.5 locality masks come from the proxy geometry of the edited objects | Task 3 |
    | (e) | §5.4 command uses the `uv run world2 kaggle push … -o edits=…` form | Task 5 |
    | (f) | Gate IDs `S3.*` need the register to accept an `S<n>.` prefix | Task 7 |
    | (g) | §5.4 "Two fixed clips per edit" (spec line 157) does not apply to a file with no edit site: no clips, `clips_skipped_reason: "no_edit_site"` (ruling 27) | Task 4 (the no-site branch lands there; Task 8 refers to it) |
    | (h) | §5.5 `residue_ratio` is always an object; its `max` is `null` and `measurable` is `false` when no Gaussian lies inside the shrunk box before the edit (ruling 28) | Task 3 |
    | (i) | §5.1 placement: a tilted object is never a supporter, and a tilted edited object is supported only by the floor (`tilted_object_needs_floor`) (ruling 10) | Task 1 |

    Each amendment bumps the spec's Last updated date.

25. **Flat config keys [Minor].** The scene merge is shallow, so every stage key is flat: `orbit_views`,
    `critic_enabled`, and so on. R2 passes `-o critic_enabled=true`.

26. **`compare.mp4`.**
    - Two panels, before | after, each the clip size.
    - Orbit frames, then drive frames, at the clip fps.
    - On orbit frames the after panel shows `hole <hole_fraction:.3f> loc <min dB:.1f>` (`cv2.putText`).

27. **Set-only files [review 2, I18].**
    - `set` changes program fields only. Splat rows are unchanged: `"proxy"` mode ignores `obj.color`
      (`colour_for`, `mesh2splat.py:122`), and the photographic splat is never recoloured.
    - A file whose ops are all `set` (or whose other ops are all on transient IDs) has no edit site. The stage writes
      `program_after.json`, `splats_after.pt` (via `GaussianSet.save_pt`) and `d/metrics.json` with `site: null`,
      `clips: null`, `locality_psnr_db: null`, `clips_skipped_reason: "no_edit_site"`, `complete: true`. The gates
      are `source_unchanged` measured, the other three in `gates.not_measured` (ruling 28). `world2 edit` exits 0.
    - Completeness for a set-only file covers the program, splat and placement outputs only; clip paths are not
      required. Spec amendment (g), Task 4 commit (where the no-site branch lands).

28. **Residue and gates that are not measured [review 2, C2].**
    - `residue_ratio` needs Gaussians strictly inside the object's old box shrunk by 10 %. SimRoom samples box
      surfaces only (`box_surface_samples`, `mesh2splat.py:34–55`), so a plain SimRoom splat has none.
    - Per edited ID: denominator = opacity mass (sigmoid of `opacities_logit`) of input-splat Gaussians inside the
      shrunk old box; numerator = the same in the edited splat. Zero denominator → that ID's ratio is `null`.
      `residue_ratio = {"per_id": {...}, "max": <max of non-null> | null, "measurable": <any non-null>,
      "warn": bool | null, "threshold": 0.10}` [review 3, m13]: one schema everywhere. `residue_ratio` is always this
      object and never null; there is no separate `residue_measurable` or `residue_warn` key.
    - A null residue is never a pass. The spec makes residue "reported; warn above 0.10", not a gate, so the
      four-gate block (`source_unchanged`, `locality_psnr_min_db`, `settle_penetration_m`, `determinism`) stays, and
      the block gains `gates.not_measured`: a sorted list naming every check whose value is null (for example
      `"residue_ratio"`, `"locality_psnr_min_db"` on a set-only file, `"settle_penetration_m"` when placement is not
      possible). `residue_ratio.warn` is `true`, `false` or `null` (not measured). Flagged in the notes.
    - Tests use a seeded helper in `tests/` (not in `src/`), `add_interior_gaussians(splats, program, oid, n, seed)`
      (*new*), which inserts `n` Gaussians carrying `oid` uniformly inside the shrunk box. Both branches are tested:
      measurable (helper used) and not measurable (plain fixture → `max is None`, `measurable is False`,
      `"residue_ratio" in gates.not_measured`).

## Spec-versus-code findings

Lines are at `4350654` (symbol probe).

| # | Spec | Code (file:line) | Ruling |
|---|---|---|---|
| F1 | S3-A2 "an unknown field" fails | `program.py` models set no `extra="forbid"` | Strict edit models, strict `BoxSpec` (ruling 2) |
| F2 | `hole_fraction` from accumulated opacity | `compositor.Frame` has no alpha; `RenderOutput.alpha` (`backend.py:19–27`) | Render alpha through the renderer (Task 3) |
| F3 | Register gets `S3.*` gates | `gates.py:37` `_GATE_ID = re.compile(r"M\d\.[a-z0-9_]+")`; `:252–256` id and milestone check | Task 7 widens the regex; amendment (f) |
| F4 | `rollout.npz` hash equals a second run | `np.savez_compressed`; ZIP entry dates are 1980-01-01, so the bytes are identical | File hash, as the spec says (ruling 18) |
| F5 | The manifest indexes the edits | `stages.run` saves the returned dict as `metrics.json` (`stages.py:1319`) and keeps scalars in the manifest (`:1327`) | Return the merged index (ruling 20) |
| F6 | S3-A2 "writes nothing" | `stages.run` writes a running manifest first (`stages.py:1311`) | Validate in the command before `stages.run` (Task 5) |
| F7 | New IDs `max + 1` vs "never reuse an ID" | No record of retired IDs | `meta.edit.max_id` (ruling 5) |
| F8 | `add` "(primitive or mesh)" vs "no paths" | `MeshShape` holds file paths (`program.py:67`) | Path-free primitives only (ruling 8) |
| F9 | Static object into a wall | Static objects get no body | Placement carries validity; `settle_penetration_m` is null (ruling 17) |
| F10 | Split out only `dynamic` | `dynamic_objects` includes articulated objects | Moving an articulated object is an `EditError` (ruling 9) |
| F11 | `.ply` output | `load_ply` sets `object_ids = -1` | `splats_after.pt` is authoritative; docs/01 says so |
| F12 | A duplicate gets the new ID | `transformed` passes `object_ids` through | `edit_splats` sets the IDs (ruling 14) |
| F13 | `world2 edit` shortcut | Shortcut loop `cli.py:62–78`; help at `:40`; `kaggle render-all` command at `:444`, stage list `:450–465` | Dedicated `edit` command; `edit` added to the shortcut list only as a pointer to it (Task 5) |
| F14 | The critic "unchanged" | `critic_metrics` scores the first `window` steps (`jepa_metrics.py` `critic_metrics`); call at `stages.py:925–931` | Same function and window (ruling 22) |
| F15 | AUROC interval | `critic.py` has `auroc`, no bootstrap | `bootstrap_auroc` (Task 6) |
| F16 | e2e gains a SimRoom edit | `cli.py:113` fixed `order`; `_write_synthetic_acceptance` call at `:141`, def at `:145` | Generated edit file and a step after `eval` (Task 4) |
| F17 | Locality ≥ 40 dB on a clean edit | `backend.py:136` unstable `argsort` over depth ties | Stable sort (ruling 13) |
| F18 | The command fails on an incomplete edit | `kaggle/stage.py:44` returns 0; `stages.py:1317` gives `partial` | Command exits 1 on `complete: false` (ruling 19) |

## Tasks

Every task brief below ends with the same two report items: the output of
`uv run pytest <its new test files> -q --durations=10` (ruling 23 ceilings; the 44 s sum is the budget), and its
**risk line**, which names the one thing most likely to make the task overrun or fail and what the implementer does
then. No task waits for an S1 merge: S1's register, acceptance report and docs-sync are in the base (`c9678c9`,
`70f0b10`).

### Task 1: Edit file, `apply_edits`, placement, the format ADR and the `meta.edit` contract

**Spec:** §5.1, §5.2; S3-R1, R2; build slice 1.
**Acceptance criteria:** S3-A1, S3-A3, S3-A7 (report part), and S3-A2 at function level.

**Files**
- Create `src/world2/proxy/edit.py`.
- Create `tests/test_edit_program.py`.
- Modify `tests/conftest.py`: add the session fixtures `edit_room` and `edit_room_fine` (ruling 23). Each returns
  `(spec, program, splat)` from `make_simroom(spec)` (`SimRoom.program`, `SimRoom.gaussians`). Rendering stays lazy.
  `tests/` has no `__init__.py` and no helper modules, so shared test helpers live in `conftest.py` (the residue
  helper of ruling 28 is added there in Task 3).
- Modify `docs/specs/S3-object-edit.md`: amendments (a), (b), (c), (i); bump Last updated.
- Modify `memory/DECISIONS.md`: append "ADR-029 — Edit file format `world2.edits/1` (proposed)".
- Modify `memory/GLOSSARY.md`: the "Edit file" row becomes "built in `src/world2/proxy/edit.py`".
- Modify `docs/01-architecture.md` [review 3 addendum]: create the "Edits" subsection with the paragraph for this
  task's interfaces (the edit file `world2.edits/1`, `meta.edit` with `created`, `transient`, `max_id`, and
  `apply_edits`); bump Last updated.

**Interfaces**

```python
EDITS_SCHEMA = "world2.edits/1"
OVERLAP_TOL_M = 0.005          # [estimate]
SUPPORT_TOL_M = 0.02
CEILING_TOL_M = 0.005
LEVEL_TOL_RAD = 1e-6

class EditError(ValueError): ...

class BoxSpec(BaseModel):          # extra="forbid"; converted with to_shape() -> BoxShape
    type: Literal["box"]
    size: list[float]               # 3 numbers, each > 0
class PoseSpec(BaseModel):         # extra="forbid"
    pos: list[float]                # 2 or 3 numbers
    yaw_deg: float | None = None
    quat: list[float] | None = None # wxyz, norm in [0.99, 1.01]; at most one of yaw_deg / quat
class DeltaSpec(BaseModel):        # extra="forbid"
    dpos: list[float] = [0.0, 0.0]  # 2 or 3 numbers
    dyaw_deg: float = 0.0
class MoveOp(BaseModel):      op: Literal["move"]; id: int; to: PoseSpec | None = None; by: DeltaSpec | None = None
class RemoveOp(BaseModel):    op: Literal["remove"]; id: int
class DuplicateOp(BaseModel): op: Literal["duplicate"]; id: int; to: PoseSpec | None = None
                              by: DeltaSpec | None = None; name: str | None = None
class AddObject(BaseModel):   name: str; cls: str; shape: BoxSpec; pose: PoseSpec   # pos: 3 numbers
                              mobility: Literal["static", "dynamic"] = "dynamic"; mass: float = 1.0
                              friction: list[float] | None = None
class AddOp(BaseModel):       op: Literal["add"]; object: AddObject
EditOp = Annotated[MoveOp | RemoveOp | DuplicateOp | AddOp, Field(discriminator="op")]

class EditFile(BaseModel):         # extra="forbid", populate_by_name
    schema_: Literal["world2.edits/1"] = Field(alias="schema")
    scene: str
    name: str                       # ^[a-z0-9][a-z0-9_-]{0,63}$ ; names the output directory
    base_program_sha: str           # ^[0-9a-f]{64}$
    ops: list[EditOp]               # min_length 1
    @classmethod
    def load(cls, path: Path) -> EditFile       # ValidationError -> EditError("<file>: <loc>: <msg>")
    def save(self, path: Path) -> None          # by_alias, sort_keys, indent 2, trailing newline
    def sha(self) -> str                        # world2.common.io.sha256_json(model_dump(mode="json", by_alias=True))

@dataclass(frozen=True)
class OBox:  c: np.ndarray; axes: np.ndarray; half: np.ndarray     # (3,), (3,3) columns = local axes, (3,)
    def corners(self) -> np.ndarray                                 # (8, 3)
    def is_level(self) -> bool                                      # local z within LEVEL_TOL_RAD of world z

def apply_edits(program: SceneProgram, edits: EditFile) -> SceneProgram
def lineage(after: SceneProgram) -> dict[str, Any]                 # after.meta["edit"]: created, transient
def placement_report(program: SceneProgram, ids: Sequence[int]) -> dict[str, Any]
def edited_ids(before: SceneProgram, after: SceneProgram) -> dict[str, list[int]]
    # {"moved": [...], "removed": [...], "created": [...], "untouched": [...]} sorted; created = survivors only
def box_of(obj: SceneObject) -> OBox; def wall_box(w: Wall) -> OBox
def overlap_depth(a: OBox, b: OBox) -> float                       # ruling 10, 15-axis SAT
```

`SceneProgram.sha()` (`program.py:220`), `quat_from_yaw` (`common/se3.py:78`) and `sha256_json`
(`common/io.py:88`) are reused.

**`apply_edits` checks, in order**
1. **Hash check.**
   `EditError(f"base_program_sha {edits.base_program_sha} does not match the program {program.sha()}: the edit was
   written against a different world")`.
2. **Scene check.** `edits.scene == program.name`. The proxy stage writes `name=ctx.scene` at `stages.py:431`.
3. **Lineage pass [review 2, C3].** The ops are replayed first on an in-memory map `id → (from, root)` (ruling 6),
   with the same per-op errors as step 4, so `created`, `transient` and every survivor's root are known before any
   object is materialised.
4. **Ops.** Ops run in order on `program.copy_with()`. Each error starts `op <i> <kind>:` and names the ID or the
   field. The errors are:
   - unknown ID;
   - ID removed earlier (including a transient ID);
   - both or neither of `to`/`by`;
   - `pos` length not 2 or 3;
   - both `yaw_deg` and `quat`;
   - quaternion norm outside [0.99, 1.01];
   - mesh add (ruling 8);
   - articulated move (ruling 9).
5. **New IDs** per ruling 5; `max_id` counts transient IDs.
6. **`meta.edit`** per ruling 6, including `transient`.
7. **Version** stays 1.

**`placement_report` output**

```json
{"objects": {"<id>": {"overlaps": [{"with": "object:<id>" | "wall:<i>", "depth_m": 0.0}], "max_overlap_m": 0.0,
                      "inside_floor": true, "below_ceiling": true,
                      "supported_by": "floor" | "object:<id>" | null,
                      "support_reason": null | "tilted_object_needs_floor", "gap_m": 0.0, "possible": true}},
 "possible": true, "tolerances": {"overlap_m": 0.005, "support_m": 0.02, "ceiling_m": 0.005}}
```

Only overlaps with `depth_m > 0` are listed. The function never changes the program. `below_ceiling` reads
`room.ceiling_height` (`program.py:136`, default `None` → `true`).

**Tests (written first; ground-truth `simroom_program()` only, no rendering; ceiling 2 s)**

IDs are the indices of `SIMROOM_OBJECTS` (`capture/synthetic.py`): chair 2, cabinet 3, table 4, bin 6, box 7;
`max_id` of the input is 7.
- `test_move_changes_one_pose_only` (A1): a `move to` of the chair (ID 2) changes only its `pose`. The room, robots
  and every other object dump equal.
- `test_move_by_and_two_number_pos_keep_height`: a 2-number `to.pos` keeps z. `by.dyaw_deg = 90` turns yaw by π/2 to
  within 1e-9.
- `test_remove_deletes_one_object` (A1).
- `test_duplicate_and_add_get_max_plus_one_and_two` (A1): duplicate(7) then add give the new IDs 8 and 9, in op
  order [review 2, 23]. Both have `source == "edit"`. The copy keeps the source's shape, `cls`, `mass`, `mobility`
  and `color`.
- `test_input_program_and_file_hash_unchanged` (A1): the input dump and the source file's `sha256_file` are equal
  before and after.
- `test_new_ids_skip_removed_maximum`: removing ID 7 and then adding gives 8.
- `test_remove_all_then_add_skips_every_retired_id`: removing every object, then adding, gives `max_id + 1`.
- `test_chained_file_reads_meta_max_id`: a second file applied to the output adds `old max_id + 1`.
- `test_meta_edit_contract`: `meta.edit` has exactly `name, edits_sha, base_program_sha, max_id, ops, created,
  transient`. `ops` has one entry per op, with `index, kind, id, new_id`. `version == 1`. `meta["synthetic"]` is
  kept. On the ruling 6 example file (`move 7`, `duplicate 7`, `add`, `add`, `remove 10`): `max_id == 10`,
  `created == {"8": {"from": 7, "root": 7}, "9": {"from": null, "root": null}}`, `transient == [10]`.
- `test_duplicate_of_created_object_records_root`: add(8) → duplicate(8) gives `created["9"] == {"from": 8,
  "root": null}`. duplicate(7) → duplicate(8) gives `created["9"] == {"from": 8, "root": 7}`.
- **Chains [review 2, C3]:**
  - `test_add_then_remove_is_transient`: add(8) → remove(8): `transient == [8]`, `created == {}`, `after` equals
    `before` except `meta`; `max_id == 8`; a following add in a chained file gets 9.
  - `test_duplicate_then_remove_copy_is_transient`: duplicate(7) → remove(8): `transient == [8]`, `created == {}`,
    object 7 unchanged.
  - `test_add_duplicate_remove_source_keeps_copy_with_null_root`: add(8) → duplicate(8) → remove(8):
    `transient == [8]`, `created == {"9": {"from": 8, "root": null}}`, object 9 present in `after` at its own pose.
  - `test_duplicate_then_remove_source_keeps_root`: duplicate(7) → remove(7): `created == {"8": {"from": 7,
    "root": 7}}`, 7 absent from `after`.
  - `test_transient_ids_never_reused`: after add(8) → remove(8) → add, the last add gets 9.
- `test_same_file_twice_is_byte_identical` (A3): two applies saved with `SceneProgram.save` are byte-equal.
- `test_apply_to_own_output_fails_hash_check` (A3): the `EditError` message contains both hashes.
- `test_validation_errors_name_the_problem` (A2, parametrised). Each case raises `EditError`, and the message contains
  the field name or ID. The cases:
  - wrong hash;
  - unknown ID;
  - ID removed earlier;
  - `move` with `to` and `by`;
  - unknown top-level field;
  - unknown op field;
  - unknown field inside `add.object.shape` [I2];
  - wrong `schema`;
  - mesh add;
  - `pos` with 4 numbers;
  - articulated move, on a program with one articulated object.
- `test_editfile_roundtrip_and_sha`: `save` then `load` gives an equal model. `sha()` does not depend on the input
  file's key order.
- `test_sat_containment_gives_positive_depth`: a 0.2 m box centred inside a 1 m box gives depth ≥ 0.2. Two separated
  boxes give 0.0. Parallel boxes (rotated 0° and 90°) give no NaN.
- `test_sat_tilted_box` [review 2, I20] (values from the probe, ruling 10): half-extents (0.2, 0.3, 0.4) rotated 30°
  about (1, 1, 0)/√2. At the origin against a level 0.1-half-extent box at the origin: depth > 0 (probe 0.3354,
  asserted to 1e-3). Against a level box at (3, 0, 0): 0.0. Centred at z = 0.5: corners span z −0.0232 … 1.0232
  (1e-3); `placement_report` gives `gap_m < −0.02` (below the floor) and `possible is False`.
- `test_placement_ceiling`: on a copy of the program with `room.ceiling_height = 2.0`, a box whose top corner is at
  2.1 m gives `below_ceiling is False` and `possible is False`; at 1.9 m, `True`. With `ceiling_height = None`,
  `below_ceiling is True` for the 2.1 m box.
- `test_tilted_object_is_never_a_supporter` [amendment (i)]: a box resting on the top of a table tilted by 10° about
  x gives `supported_by is None`; on the level table it gives `"object:4"`.
- `test_tilted_edited_object_needs_floor` [review 3, I6; amendment (i)]: a level support box with x −0.5 … 0.5 and
  top z 0.45. A box of size `[1, 0.2, 0.2]` tilted 45° about y, centred at `[0.8, 0, 0.874264]` (lowest corner
  z 0.45 at x ≈ 1.0828): `supported_by is None`, `support_reason == "tilted_object_needs_floor"`,
  `possible is False`. The same box level (identity rotation) and centred over the support with its bottom at
  z 0.45: `supported_by == "object:<support id>"`, `support_reason is None`. The tilted box moved down so its
  lowest corner is at z = 0: `supported_by == "floor"`.
- `test_placement_object_in_wall_reports_overlap` (A7): the table (ID 4) centred on the `x = 3.0` wall line gives
  `max_overlap_m > 0.4` and `possible is False`. The returned program's pose equals the requested one.
- `test_placement_floating_unsupported` (A7): the box raised to `z_low = 0.4` gives `supported_by is None`,
  `gap_m` ≈ 0.4 (±1e-6) and `possible is False`.
- `test_placement_on_top_of_object_is_supported`: the box resting on the table top gives
  `supported_by == "object:4"`.
- `test_placement_clean_move_is_possible`: the box moved by (0.6, −0.6) m gives `possible is True` and no overlaps.

**ADR text (in this commit).** The ADR is "Edit file format `world2.edits/1` (proposed)". It records:
- the schema and strict validation;
- the hash binding;
- the ID rule with `meta.edit.max_id`, which counts transient IDs;
- the full `meta.edit` contract (ruling 6), with `created` (survivors) and `transient`;
- path-free primitive `add`;
- placement: 15-axis SAT, 8-corner floor/ceiling/inside checks, a tilted object is never a supporter, a tilted
  edited object is supported only by the floor (`tilted_object_needs_floor`);
- `set` (S3-R10) being added to the same schema version in Task 8;
- amendments (a)–(c) and (i).

**Commands**

```
uv run pytest tests/test_edit_program.py -q --durations=10
make check
```

**Risk line.** The lineage pass and the op pass disagree on a chain (an ID the lineage map treats as alive that the
op pass has removed). Mitigation: the op pass reads its new IDs from the lineage pass, never recomputes them; if a
chain test cannot be satisfied without changing ruling 6, stop and report the chain.

**Commit:** `Proxy: edit file world2.edits/1, apply_edits and placement report`. Same commit: the spec amendments
(a), (b), (c), (i), the ADR, the glossary row and the docs/01 paragraph.

### Task 2: `edit_splats`

**Spec:** §5.3; S3-R3; build slice 2.
**Acceptance criteria:** S3-A4, S3-A5.

**Files**
- Create `src/world2/render/edit.py`.
- Create `tests/test_edit_splats.py`.
- Modify `docs/01-architecture.md` [review 3 addendum]: the "Edits" subsection gains its paragraph for
  `edit_splats` (net geometry, order-preserving, survivors only; `.pt` authoritative, `.ply` without IDs).

**Interface**

```python
def edit_splats(splats: GaussianSet, before: SceneProgram, after: SceneProgram) -> tuple[GaussianSet, dict[str, Any]]
    # report: {"ops": [{"index","kind","id","new_id","n_gaussians","appearance","view_dependent","sh_rotated",
    #                   "transient"}], "n_before": int, "n_after": int, "transient": [ids]}
```

The behaviour is ruling 14. It reads `after.meta["edit"]` (`created`, `transient`) and never replays ops. The spacing
for sampled shapes is `splats.meta.get("spacing", 0.05)`. Rows are taken with `GaussianSet.subset` (`gaussians.py:133`)
and moved with `GaussianSet.transformed` (`:140`); the output is saved by callers with `save_pt` (`:249`). Root-null
survivors use `program_to_gaussians(..., mode="proxy", include_room=False, seed=0)` (`mesh2splat.py:106`).

**Tests (written first; `edit_room` fixture; renders at 48×36; ceiling 4 s)**
- `test_moved_centres_follow_rigid_transform` (A4): the moved box's means equal `R @ m + t` of the originals to
  1e-5, and the counts are equal.
- `test_untouched_and_background_bit_identical` (A4): for each untouched ID and for −1, every tensor (`means`,
  `quats`, `scales_log`, `opacities_logit`, `sh0`, `shN`) is `torch.equal` to the input rows.
- `test_index_order_preserved`: after a move plus a remove, the kept rows' original indices are strictly increasing.
  Created rows come last, in ascending new-ID order.
- `test_move_of_object_without_gaussians_errors` (A4): with the chair's rows dropped, the error names ID 2.
- `test_add_then_duplicate_samples_once`: the add (root null) gives `appearance "proxy"` and more than 0 rows inside
  its box (± spacing). The duplicate of it, with root null, is generated from its own shape at the new pose.
- `test_duplicate_of_duplicate_uses_root_rows`: rows equal the root's rows under the root-before → new-pose transform,
  to 1e-5.
- `test_move_then_move_composes`: the result equals a single move to the final pose, to 1e-5.
- `test_move_then_remove_drops_rows`.
- `test_duplicate_then_remove_source_keeps_copy`: the copy's rows come from the input splat (root 7); the source's
  rows are gone.
- **Chains [review 2, C3]:**
  - `test_add_then_remove_changes_no_rows`: the output is `torch.equal` to the input on every tensor; the report's
    two entries have `transient: true`, `n_gaussians: 0`, `appearance: null`; `report["transient"] == [8]`.
  - `test_duplicate_then_remove_copy_appends_nothing`: `n_after == n_before` and every tensor is `torch.equal` to
    the input.
  - `test_add_duplicate_remove_source_samples_copy_only`: only ID 9 rows are appended (no ID 8 rows), with
    `appearance "proxy"`, and their means lie inside 9's box in `after` (± spacing).
- `test_add_colour_follows_proxy_mode` [review 2, I20]: an add of `cls: "crate"` (not in `BOX_PALETTE`) gives rows
  whose `colors_rgb()` equal `id_color(new_id)` to 1e-5 (`palette.py:75`); an add of `cls: "box"` gives
  `category_color("box")` (`palette.py:67`). `textured=False`.
- `test_move_undone_is_bit_identical`: move by (0.5, 0), then by (−0.5, 0), gives the whole splat `torch.equal` to
  the input.
- `test_input_splat_not_mutated`.
- `test_rotation_records_view_dependent_flag`: a 30° yaw move on a splat with `shN` of degree 1 gives
  `view_dependent: true` and `sh_rotated: false`.
- `test_compose_shows_object_at_new_pose` (A5), parametrised over the table (static) and the box (dynamic):
  1. Run `SceneAssets.from_program(after, splats_after)` (`compositor.py:44`) and `compose` (`compositor.py:130`)
     with modes rgb, depth and seg, from one fixed camera (`fixed_camera`, `sim/cameras.py:75`) that sees both
     places.
  2. **seg.** There are `seg == id` pixels within 3 px of the projected new centre, and none within 3 px of the old
     centre (unless the two overlap in the image; the test asserts they do not).
  3. **depth.** Cast the ray through the projected new centre. Compute `z_hit`, the camera-z of its first hit on the
     after box (ray–OBB slab test). Assert `|depth[v, u] − z_hit| ≤ max(0.05, 1.5 × spacing)` m [I10].
  4. **rgb.** Inside the new seg mask, rgb differs from the before render (mean abs > 0.02).

**Commands**

```
uv run pytest tests/test_edit_splats.py -q --durations=10
make check
```

**Risk line.** `test_compose_shows_object_at_new_pose` at 48×36 may put the old and new centres within 3 px of each
other for the table. Mitigation: pick the camera so the two projected centres are at least 10 px apart and assert
that first; do not loosen the 3 px or depth tolerances.

**Commit:** `Render: edit_splats on net per-object geometry, order-preserving`. Same commit: the docs/01
paragraph for `edit_splats` [review 3 addendum].

### Task 3: Edit measurements, stable tie order and fixed camera paths

**Spec:** §5.4 (clips), §5.5 (`locality_psnr_db`, `hole_fraction`, `residue_ratio`); S3-R5; build slice 3.
**Acceptance criteria:** S3-A6.

**Files**
- Modify `src/world2/render/backend.py:136`: `order = idx[torch.argsort(z[idx], stable=True)]` (ruling 13).
- Create `src/world2/render/edit_clips.py`.
- Create `src/world2/eval/edit_metrics.py`.
- Create `tests/test_edit_metrics.py`.
- Modify `tests/conftest.py`: add `add_interior_gaussians(splats, program, oid, n, seed) -> GaussianSet` as a plain
  function plus a thin fixture that returns it (ruling 28). It appends `n` Gaussians with `object_ids == oid`,
  means uniform inside the object's box shrunk by 10 % (object frame, seeded `np.random.default_rng(seed)`), scale
  and opacity copied from the object's first row. It never touches `src/`.
- Modify any test whose committed SimRoom number changes with the stable sort (ruling 13 names the candidates:
  `tests/conftest.py:35–48`, `tests/test_proxy_pipeline.py:33–41`, `tests/test_stages_and_kaggle.py:18–61`, the recon
  path `src/world2/recon/train.py:100,138`). Each changed number is listed in the task report with old and new
  values; no tolerance is loosened.
- Modify `docs/specs/S3-object-edit.md`: amendment (d), one sentence in §5.5: "Masks are the rendered proxy geometry
  of the edited objects, before and after, joined and dilated, so Gaussians that stick out of the proxy box and move
  with the object lower the number." Amendment (h), one sentence in §5.5 [review 3, m13]: "`residue_ratio` is
  always an object; when no Gaussian lies inside the object's shrunk box before the edit, its `max` is `null`
  and its `measurable` is `false`, and the residue is reported as not measured, never as a pass."
- Modify `docs/01-architecture.md` [review 3, m15]: the "Edits" subsection gains its paragraph for this task's
  interfaces (`render/edit_clips.py`, `eval/edit_metrics.py`: locality, hole fraction, residue, order check, and
  the stable tie order of the CPU renderer).

**Interfaces**

```python
# render/edit_clips.py
@dataclass
class ClipConfig:
    orbit_views: int = 24; image_w: int = 256; image_h: int = 192; fov_x_deg: float = 70.0
    orbit_min_radius_m: float = 1.2; orbit_height_above_m: float = 0.8; ceiling_clearance_m: float = 0.2
    drive_frames: int = 64; fps: int = 12; seed: int = 0
DRIVE_DISTANCES_M = (1.5, 2.0, 1.2); DRIVE_ANGLES = 8; CAMERA_TRIES = 8
@dataclass
class ViewStack: rgb: np.ndarray; seg: np.ndarray; alpha: np.ndarray   # (V,H,W,3) f32, (V,H,W) i32, (V,H,W) f32
def renderer_kind(r: SplatRenderer) -> str        # {"GsplatRenderer": "gsplat", "CpuSplatRenderer": "cpu"} else name
def renderer_device(r: SplatRenderer) -> str      # r.device.type
def edit_site(before: SceneProgram, after: SceneProgram, ids: dict[str, list[int]]) -> tuple[np.ndarray, float, float]
    # centre (3,), radius, eye height (ruling 15: min(top + 0.8, ceiling_height − 0.2), or top + 0.8 when None)
def orbit_cameras(before, after, centre, radius, height, cfg) -> tuple[list[Camera], int]   # cameras, n_dropped
def primary_site(before, after) -> tuple[np.ndarray, int, str] | None   # ruling 16; None = set-only
def drive_candidates(site_xy: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]  # 24 (start, goal)
def drive_camera(before, after, site, start, goal, radius, height, cfg) -> Camera | None     # ruling 16, 8 tries
def crosses(robot_base: np.ndarray, obj: SceneObject, radius: float) -> np.ndarray          # crossing frame indices
def render_views(program, splats, cams, renderer) -> ViewStack
def proxy_masks(program, ids, cams, renderer, spacing) -> np.ndarray   # (V,H,W) bool, ruling 11 (undilated)
def reorder_rows_last(splats: GaussianSet, oid: int) -> GaussianSet    # same rows, oid's rows moved to the end

# eval/edit_metrics.py
LOCALITY_MIN_DB = 40.0     # [estimate], spec §5.5
DILATE_FRAC = 0.03         # [estimate]
PSNR_CAP_DB = 100.0
HOLE_ALPHA = 0.5
RESIDUE_SHRINK = 0.10
RESIDUE_WARN = 0.10        # [estimate]
def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float | None   # capped, ruling 12
def dilate(masks: np.ndarray, frac: float = DILATE_FRAC) -> np.ndarray
def locality_psnr(rgb_before, rgb_after, masks) -> dict
    # {"per_view": [float|None], "min", "median", "worst_view": int|None, "threshold_db": 40.0, "pass": bool|None}
def hole_fraction(mask_before_obj: np.ndarray, alpha_after: np.ndarray) -> float | None
    # share of old-object pixels with alpha_after < 0.5; None when the before mask is empty (add only)
def residue_ratio(splats_before, splats_after, before: SceneProgram, ids: Iterable[int]) -> dict
    # ruling 28: {"per_id": {id: float|None}, "max": float|None, "measurable": bool,
    #             "warn": bool|None, "threshold": 0.10}
def order_check_psnr_db(splats, oid, cams, renderer) -> float
    # min over cams of psnr(render(splats), render(reorder_rows_last(splats, oid))); ruling 21
```

Masks pass colours through `renderer.render(g, cam, colors=cols)` (`backend.py:96`) and classify with
`seg_from_channels` (`backend.py:272`); `GaussianSet` is not given a colour attribute (ruling 11). `camera_grid`
(`sim/rollout.py:120`), `free_eye` (`:128`), `robot_grid` (`:267`), `OccupancyGrid.is_free` (`sim/occupancy.py:37`) and
`fixed_camera` (`sim/cameras.py:75`) are reused.

**Before the sort change: baseline e2e [review 2, I8].** Run, in the S3 worktree, with the unchanged base code:

```
uv run world2 e2e-cpu --out out/e2e-s3-t3-base-<date>
uv run world2 acceptance --scene simroom --evidence-map configs/evidence/simroom.e2e.yaml \
  --evidence-root out/e2e-s3-t3-base-<date> --out out/e2e-s3-t3-base-<date>/acceptance --no-docs
```

**Tests (written first; ceiling 14 s)**
- `test_cpu_render_equal_depth_follows_row_order` [review 2, 26]: two Gaussians at the same camera depth whose
  footprints overlap one chosen pixel, red with opacity 0.6 and blue with opacity 0.9. The pixel equals the
  front-to-back composite in row order (red over blue) to 1e-5, and equals the blue-over-red composite when the rows
  are swapped. Run red against the unstable sort first and report whether it fails there (unstable sort on two
  elements may happen to keep order; the assertion is on the stable code).
- `test_order_check_is_100_on_cpu` [review 2, I13]: on `edit_room`, `order_check_psnr_db(splats, 4, cams, cpu)` over 4
  orbit cameras of the table (ID 4, whose rows are not last) is 100.0. Probe (`plan-v3-notes.md`): with the unstable
  sort the same check gives 41.28 dB min (ID 4) and 40.93 dB (ID 2); with the stable sort 100.0 for IDs 2, 4, 7.
  So the check isolates row order, as ruling 21 needs.
- `test_clean_move_locality_at_least_40db` (A6). Fixture `edit_room_fine`, background 0.9, 8 views:
  - the box (ID 7) moved by (0.6, −0.6) m through `edit_splats`;
  - asserts `locality["min"] >= 40.0`;
  - `hole_fraction` is finite.

  Measured in the probe: 61.52 dB min, 98.53 median.
- `test_dragged_background_fails_locality` (A6). Fixture `edit_room_fine`, same move:
  1. Before `edit_splats`, relabel to ID 7 the background Gaussians with `z < 0.1`, `|dx| < hx + 0.6` and
     `|dy| < hy + 0.6` around the box centre. That is 242 Gaussians, the floor-slab skirt.
  2. Assert `locality["pass"] is False` and that `worst_view` is an int.

  Measured in the probe: 30.49 dB min, 2 of 8 views below 40.
- `test_locality_mask_covers_proxy_not_labels`: on `edit_room`, the proxy mask of the box is non-empty in every view
  where the box's projected centre is in the image. It equals the union of the before and after masks.
- `test_mask_render_uses_colors_argument`: `proxy_masks` leaves the mask program's `sh0` unchanged and calls
  `render(..., colors=...)` (spy on the renderer).
- `test_psnr_cap_and_empty_views`: identical images give 100.0. A full mask gives `None`. All-`None` views give
  `pass is None`.
- **Residue, both branches [review 2, C2]:**
  - `test_residue_not_measurable_on_plain_fixture` (`edit_room`, A6 helper not used): the clean box move gives
    `per_id["7"] is None`, `max is None`, `measurable is False`, `warn is None`.
  - `test_residue_flags_left_behind_gaussians`: `add_interior_gaussians(splats, program, 7, 200, seed=0)`, then half
    of those 200 relabelled −1 before the move: `max > 0.10`, `warn is True`, `measurable is True`.
  - `test_residue_clean_move_with_interior_gaussians`: the helper's 200 Gaussians kept on ID 7: the move gives
    `max < 0.05`, `warn is False`.
- `test_hole_fraction_bounds` (`edit_room`): a remove gives a value in [0, 1]. An add-only edit gives `None`.
- `test_eye_height_uses_ceiling_height` [review 2, C1]: with `room.ceiling_height = None`, eye height is
  `top + 0.8`; with `ceiling_height = 1.5` and `top = 0.9`, it is `1.3`.
- `test_orbit_cameras_fixed_and_free` (`edit_room`): the same inputs give equal cameras. Every eye is `is_free` in
  both `camera_grid`s.
- `test_drive_candidates_cross_site`: the segment of each of the 24 candidates passes within 1e-9 of the site. The
  order is fixed for a seed.
- `test_crosses_detects_footprint_entry`: a synthetic `robot_base` through the box returns the frame indices inside
  the inflated footprint; one 1 m away returns an empty array.
- `test_renderer_kind_and_device`: `renderer_kind(CpuSplatRenderer()) == "cpu"`, `renderer_device(...) == "cpu"`.

**After the tests are green: fresh e2e [review 2, I8].**

```
uv run world2 e2e-cpu --out out/e2e-s3-t3-<date>
uv run world2 acceptance --scene simroom --evidence-map configs/evidence/simroom.e2e.yaml \
  --evidence-root out/e2e-s3-t3-<date> --out out/e2e-s3-t3-<date>/acceptance --no-docs
```

Compare every gate's status in `out/e2e-s3-t3-<date>/acceptance` with the baseline. If any gate changes status,
stop, do not commit, and report **BLOCKED** with both acceptance files and the changed gates. Otherwise report both
statuses and the per-stage `[e2e]` lines of both runs. No earlier run directory is deleted.

**Commands**

```
uv run pytest tests/test_edit_metrics.py -q --durations=10
make check
```

**Risk line.** The stable sort shifts a committed SimRoom number in an existing test or flips an e2e gate.
Mitigation: a changed number is regenerated and reported with old and new values; a flipped gate stops the task as
BLOCKED (above). Second risk: A6 misses 40 dB — stop and report the measured min; `LOCALITY_MIN_DB` does not change.

**Commit:** `Eval: edit locality from proxy-geometry masks, residue, holes; Render: stable tie order and edit cameras`.
Same commit: spec amendments (d) and (h), the docs/01 paragraph for this task's interfaces, and any regenerated
test numbers.

### Task 4: The `edit` stage on SimRoom, and the e2e step

**Spec:** §5.4 (outputs), §5.5; S3-R4, R6; build slice 3.
**Acceptance criteria:** S3-A7 (stage part), S3-A8, S3-A9.

**Files**
- Modify `src/world2/stages.py`: append `@stage("edit") def stage_edit(ctx)` and private helpers after
  `stage_fetch_data` (`@stage("fetch_data")` at `stages.py:1298`), before `run` (`:1305`).
- Create `configs/edit.yaml`.
- Modify `configs/scene/simroom.yaml`: append an `edit:` section at the end of the file.
- Create `src/world2/eval/edit_e2e.py`.
- Modify `src/world2/cli.py` `e2e_cpu` (`cli.py:103`): in the loop's `else:` branch (no `stop_after` break), call the
  new `_run_e2e_edit(ws, scene, out)` before `_write_synthetic_acceptance(ws, scene, out)` (`:141`). A run with
  `stop_after` never reaches it, as today for the acceptance file.
- Create `tests/test_edit_stage.py`.
- Modify `docs/01-architecture.md` [review 3, m15]: the "Edits" subsection gains its paragraph for the `edit` stage
  (outputs, `metrics.json` written last, the index, `.pt` authoritative and `.ply` without IDs).
- Modify `docs/specs/S3-object-edit.md` [review 3, m15]: amendment (g), the no-edit-site branch (ruling 27); Last
  updated.

**`configs/edit.yaml` (flat keys)**

```yaml
edits: null                # path of the edit file; required unless scan: true
renderer: auto             # as configs/rollouts.yaml:16; Kaggle runs pass -o renderer=gsplat (ruling 21)
renderer_eps2d: 0.3        # the renderer's own default; never null
settle_s: 2.0              # spec §5.5
settle_gate_m: 0.02        # spec §5.5
locality_min_db: 40.0      # [estimate]
dilate_frac: 0.03          # [estimate]
residue_warn: 0.10         # [estimate]
orbit_views: 24            # [estimate]
image_w: 256
image_h: 192
fov_x_deg: 70.0
drive_frames: 64
fps: 12
seed: 0
compare: true
scan: false                # Task 5
scan_views: 8
scan_w: 128
scan_h: 96
scan_candidates: 64        # Task 5: 4 rings x 16 angles per object
critic_enabled: false      # Task 6
critic_pairs: 24           # [estimate]
critic_max_tries: 72       # 3 seeds per pair slot
```

**`configs/scene/simroom.yaml`, appended**

```yaml
edit:
  renderer: cpu
  orbit_views: 8
  image_w: 64
  image_h: 48
  drive_frames: 16
  fps: 8
```

**Stage body**
1. **Read the source.** `prox = ctx.input("proxy")`. Read `scene_program.json` (`SceneProgram.load`) and `splats.pt`
   (`GaussianSet.load_pt`), the names the proxy stage writes (`stages.py:505`, `:508`). Record
   `sha_before = {"program": sha256_file(...), "splats": sha256_file(...)}` (`common/io.py:77`).
   **Upstream identity [review 3, I9].** For every upstream the stage reads, `_input_record(ctx, stage)` returns
   `{"commit", "finished", "status", "manifest_sha256"}`: the first three from `read_manifest(d)`
   (`kaggle/artifacts.py:90`) of `d = ctx.input(stage)`, the last `sha256_file(d / "manifest.json")`, or null when the
   manifest is missing. The runner's own manifest `inputs` (`ctx.input`, `stages.py:42–57`) records only `stage`,
   `scene`, `path`, `commit` and `status`, with no `finished` and no hash, so it is kept as it is and the stage adds
   its own `inputs` to the metrics. Task 4 records `proxy`; Task 6's critic branch adds `rollouts`, `jepa_features`
   and `jepa_train` through the same helper.
2. **Apply.** `EditFile.load` (ruling 3), then `apply_edits`. An `EditError` fails the stage.
3. **Edit the splat.** `edit_splats`, then `ids = edited_ids(...)` and `placement_report(after, moved + created)`.
4. **Write the edit files.** Under `d = ctx.out / edits.name`:
   - `edits.json`;
   - `program_before.json`;
   - `program_after.json`;
   - `splats_after.pt` (`save_pt`);
   - `splats_after.ply` (`save_ply`);
   - `scene.xml`, from `compile_mjcf(program_after, robot)` (`compile_mjcf.py:66`), with the same `robot` as the
     proxy stage (`stages.py:510`).
5. **Site.** `primary_site(before, after)`. `None` → no edit site (ruling 27; Task 8 adds `set` ops to it): skip
   steps 6–9 and 11, write `site: null`, `clips: null`, `locality_psnr_db: null`,
   `clips_skipped_reason: "no_edit_site"`. Spec amendment (g) lands in this task's commit [review 3, m15].
6. **Orbit.** `renderer = ctx.renderer()` (`stages.py:59`); assets move with `assets.to(renderer.device)` as at
   `stages.py:689`. For `orbit/{before,after}/`: `render_views`, then write `rgb.mp4` (`write_mp4`,
   `common/io.py:121`), `seg.npz`, `alpha.npz`, `cameras.json` and a static `rollout.npz` (constant poses, zero
   actions). Fewer than `ceil(orbit_views / 2)` surviving eyes → reason `orbit_too_few_views` (ruling 15). Zero
   surviving eyes → no orbit clip and no orbit metric; step 8's orbit measurements are null (ruling 15, I11).
7. **Drive (ruling 16).** Candidates in order; the first that passes route, camera and crossing is used. For
   `drive/{before,after}/`: `rollout.npz`, `cameras.json`, then `render_rollout` (`compositor.py:167`, modes rgb and
   seg). The robot start is `world.set_robot_pose(np.array([start[0], start[1], 0.0]), yaw0)`, the code path of
   `sim/rollout.py:346`. Failure outcomes: reason `drive_no_route`, `drive_no_camera` or `drive_missed_site`.
8. **Metrics.**
   - Proxy masks for before and after over the orbit cameras, then `dilate`.
   - `locality_psnr`.
   - `hole_fraction`, using the undilated before mask of the moved and removed IDs and the after alpha.
   - `residue_ratio` (ruling 28).
   - `order_check_psnr_db` for the first edited ID that exists in the input splat, over the orbit cameras.
9. **Settle (ruling 17).**
10. **Determinism (ruling 18).**
11. **`compare.mp4`** (ruling 26).
12. **Source check.** Re-hash the source. `source_unchanged = sha_before == sha_after`.
13. **Budget.** `ctx.budget.should_stop()` is checked between steps 6–11. On stop, the remaining steps are skipped and
    reason `time_budget` is added.
14. **Finalise (ruling 19) [review 2, C4].**
    1. Every output except `d/metrics.json` is already written.
    2. Completeness over every §5.4 path except `metrics.json`, plus the reason codes. A set-only file needs only the
       program, splat and placement outputs (ruling 27).
    3. `save_json(d / "metrics.json", ...)` (atomic, `common/io.py:29`), with `schema: "world2.edit-metrics/1"` and
       the fields below.
    4. Assert `(d / "metrics.json").is_file()`; only then build the index entry (step 15).

    Per-edit `metrics.json` fields:
    - `source_unchanged`;
    - `locality_psnr_db`;
    - `hole_fraction`;
    - `residue_ratio` (`per_id`, `max`, `measurable`, `warn`, `threshold`);
    - `placement`;
    - `settle` (`max_penetration_m`, `max_displacement_m`, `moved`, `gate_applies`, `pass`), from `SettleReport`
      (`max_penetration`, `moved`);
    - `determinism` (`sha_1`, `sha_2`, `pass`);
    - `order_check_psnr_db`;
    - `ops` (the `edit_splats` report) and `transient`;
    - `site` (`centre`, `radius`, `eye_height`, `primary_op`) or null;
    - `clips` (`orbit_views`, `orbit_dropped`, `drive_frames`, `fps`, `w`, `h`) or null, `clips_skipped_reason`;
    - `drive` (`candidate`, `crosses_edit_site`, `crossing_frames`, `camera_free`, `route_found`) or null;
    - `edit` (`name`, `edits_sha`, `base_program_sha`, `program_after_sha`);
    - `inputs` (`{<stage>: {commit, finished, status, manifest_sha256}}`, step 1) [review 3, I9];
    - `renderer` (`renderer_kind`), `device` (`renderer_device`);
    - `complete`, `incomplete_reason`;
    - `critic: null` (Task 6 fills it);
    - `planning: null` (S3-R9, v1.1);
    - **`gates` [ruling 28]:**

      ```json
      {"source_unchanged": true, "locality_psnr_min_db": 61.5,
       "settle_penetration_m": 0.0003, "determinism": true,
       "not_measured": []}
      ```

      `settle_penetration_m` is null when `placement.possible` is false. `determinism` is null when there is no
      after-rollout. `locality_psnr_min_db` is null when every view is `None` or the file is set-only.
      `not_measured` is the sorted list of every check whose value is null, including `residue_ratio` when
      `measurable` is false.
15. **Return the merged index (ruling 20):**
    `{"schema": "world2.edit-index/1", "edits": {<name>: {"complete", "source_unchanged", "gates", "path"}},
    "n_edits", "edit_names", "last_edit", "complete", "renderer", "device", "inputs"}` (`inputs` as in step 1, from
    this invocation) [review 3, I9], plus a `scan` key carried from the
    previous stage `metrics.json` when present. The top-level `gates` copies the last edit's `gates`, so the
    register reads one place. `stages.run` writes it (`stages.py:1319`) with status `partial` when `complete` is
    false (`:1317`).

**`src/world2/eval/edit_e2e.py`**

`build_e2e_edits(program: SceneProgram, scene: str, name: str = "simroom-e2e") -> EditFile` picks objects by `cls`:
- move the `box` by `(0.6, 0.0)` m;
- remove the `trash_bin`;
- add a 0.3 m `crate` box, dynamic, at the free cell of `robot_grid(program)` nearest `(1.5, −1.0)`, resting on the
  floor (`z = 0.15`).

The hash is `program.sha()`.

**`_run_e2e_edit(ws, scene, out)`**
1. Read `<ws>/artifacts/proxy/<scene>/scene_program.json`.
2. Save the edit file to `<out>/edits/simroom-e2e.json`, inside the e2e run's own directory.
3. Run `stages.run("edit", scene, stages.load_stage_config("edit", scene, [f"edits={abs path}"]), ws,
   TimeBudget.unlimited())` (`load_stage_config` at `stages.py:1333`).
4. Echo `[e2e] edit: locality min <x> dB (<pass|fail>, not asserted), source_unchanged, determinism, settle`.
5. Raise `typer.Exit(1)` when any of these holds:
   - a §5.4 output is missing;
   - `complete` is not true;
   - `source_unchanged` is not true;
   - `determinism` is not true;
   - the settle gate applies and fails.

Locality is printed with its verdict and not asserted; S3-A6 asserts it on the ground-truth fixture [open point 6].

**Tests (written first; ceiling 12 s)**

One module-scoped fixture writes a proxy artifact in a `tmp_path_factory` workspace from `edit_room`
(`scene_program.json`, `splats.pt`, a manifest from `write_manifest` with status `done`, so it has `commit` and
`finished`). It then runs the stage twice, with names `a` and
`b`, once each. The renderer is cpu, at 48×36, with 4 orbit views and 16 drive frames at 8 fps. Edit `a` moves the box
by (0.6, −0.6) m. Edit `b` pushes the table (ID 4, static) onto the `x = 3.0` wall and raises the box to
`z_low = 0.4`.
- `test_fresh_directory_clean_edit_is_complete` [review 2, C4] (edit `a`): every §5.4 path exists,
  `metrics.json` has the schema, every §5.5 key and `gates`, `complete is True` and `incomplete_reason == []`.
- `test_metrics_written_last_and_indexed`: `metrics.json`'s mtime is not older than any other output of the edit,
  and the stage index lists `a` with `path` pointing at that file.
- `test_metrics_record_upstream_inputs` [review 3, I9] (edit `a`): `metrics.json` and the stage index have
  `inputs.proxy` with the fixture manifest's `commit`, `finished` and `status`, and `manifest_sha256` equal to
  `sha256_file` of the fixture's `proxy/<scene>/manifest.json`.
- `test_source_unchanged_true`: the proxy files' hashes equal their pre-run values.
- `test_possible_edit_settles_and_is_deterministic` (A8, edit `a`):
  - `placement.possible`;
  - `settle.pass is True` (≤ 0.02 m);
  - `determinism.pass is True`;
  - `sha_1 == sha_2`;
  - `gates.settle_penetration_m <= 0.02`.
- `test_drive_crosses_site_and_shares_camera` (edit `a`):
  - `drive.crosses_edit_site is True` and `drive.crossing_frames` is non-empty;
  - before and after `cameras.json` are byte-equal;
  - the camera eye is `is_free` in both `camera_grid`s.
- `test_impossible_edits_are_reported_not_moved` (A7, edit `b`):
  - the table's overlap is above 0;
  - the box has `supported_by is None`;
  - the poses in `program_after.json` equal the file's poses exactly.
- `test_static_into_wall_gate_does_not_apply` [I10] (edit `b`): `placement.objects["4"].max_overlap_m > 0`,
  `gates.settle_penetration_m is None`, `"settle_penetration_m" in gates.not_measured` and
  `settle.gate_applies is False`.
- `test_residue_not_measured_is_listed` [ruling 28] (edit `a`): `residue_ratio.measurable is False` and
  `"residue_ratio" in gates.not_measured`.
- `test_manifest_indexes_edits` [C2]: the stage `metrics.json` `edits` has `a` and `b`. The manifest has
  `n_edits == 2` and `edit_names == "a,b"`.
- **One test per incomplete reason [review 2, I10]**, each in its own `tmp_path` with 2 orbit views:
  - `test_missing_output_marks_partial`: monkeypatch `write_mp4` to skip `compare.mp4`: `complete is False`, the
    reason names `missing:compare.mp4`, manifest status `partial`;
  - `test_drive_no_route`: monkeypatch `plan_path` to return `None`: reason `drive_no_route`, no `drive/` clip;
  - `test_drive_no_camera`: monkeypatch `drive_camera` to return `None`: reason `drive_no_camera`;
  - `test_drive_missed_site`: monkeypatch `crosses` to return an empty array: reason `drive_missed_site`, the clip
    is written, `drive.crosses_edit_site is False`;
  - `test_orbit_too_few_views`: monkeypatch `OccupancyGrid.is_free` for eyes so only 1 of 4 survives: reason
    `orbit_too_few_views`;
  - `test_orbit_zero_survivors` [review 3, I11]: monkeypatch `OccupancyGrid.is_free` for eyes so none survives: no
    `orbit/*/rgb.mp4` is written, `d/metrics.json` exists, `complete is False`, reason `orbit_too_few_views`,
    `gates.locality_psnr_min_db is None` and `"locality_psnr_min_db" in gates.not_measured`;
  - `test_time_budget`: a `TimeBudget` whose `should_stop` returns true after step 6: reason `time_budget`.
- `test_stage_imports_no_pycolmap`: a subprocess runs `python -c "import world2.stages, world2.proxy.edit,
  world2.render.edit, world2.eval.edit_metrics, world2.render.edit_clips; import sys; assert 'pycolmap' not in
  sys.modules"` and exits 0.
- `test_build_e2e_edits_picks_by_class`: on the ground-truth program, the ops are move(7), remove(6), add(crate). The
  hash matches. `apply_edits` gives a placement-clean crate.

**Commands**

```
uv run pytest tests/test_edit_stage.py -q --durations=10
make check
make e2e-cpu
```

**Risk line.** The 12 s ceiling: two full stage runs plus six reason tests on the CPU renderer. Mitigation: the
reason tests use 2 orbit views and 8 drive frames, and patch the step that fails so later steps are skipped; a module
over 12 s is reported with its `--durations=10`, not moved elsewhere.

**Commit:** `Stages: edit stage with paired clips, metrics, gates block and the e2e edit step`. Same commit: the
docs/01 paragraph for the `edit` stage and spec amendment (g) [review 3, m15].

### Task 5: The `world2 edit` command, the Kaggle config and the scan mode

**Spec:** §5.4 (command), §8 owner row; S3-R4; build slice 4.
**Acceptance criteria:** S3-A2 (command part), S3-A10 (code side).

**Files**
- Modify `src/world2/cli.py`:
  - append the commands `edit` and `edit-pick`;
  - add `edit` to the help text (`cli.py:40`) and the shortcut loop (`:62–78`) as a pointer to `world2 edit`;
  - add `edit` to the stage list of `kaggle render-all` (command at `:444`, list at `:450–465`), rendered with
    `upstream: [proxy]`.
- Modify `src/world2/kaggle/cli.py:21`: add `"edit"` to `GPU_STAGES`.
- Create `configs/kaggle/edit.yaml`.
- Modify `src/world2/stages.py`: the `scan` branch of `stage_edit` (`_edit_scan`).
- Create `src/world2/eval/edit_pick.py`.
- Create `tests/test_edit_cli.py`.
- Modify `docs/specs/S3-object-edit.md`: amendment (e), the §5.4 command
  `uv run world2 kaggle push --stage edit --scene mipnerf360_room -o edits=configs/edits/mipnerf360_room/<name>.json …`.
  The Makefile forwards no overrides, so no Makefile variable is added.
- Modify `docs/02-kaggle-orchestration.md`: an `edit` stage row (kernel, `upstream: [proxy]`, budget, `-o
  renderer=gsplat`).
- Modify `docs/runbooks/kaggle-run.md`: the R1 and R2 commands below.
- Modify `docs/01-architecture.md` [review 3, m15]: the "Edits" subsection gains its paragraph for `world2 edit`,
  `edit-pick` and the scan mode (`scan.json`, the per-mode statuses of the index).
- Modify `CLAUDE.md` Dev commands: one line, `uv run world2 edit --scene … --edits configs/edits/<scene>/<name>.json`.

**`configs/kaggle/edit.yaml` [review 2, C5, I14]**

```yaml
accelerator: NvidiaTeslaT4
timeout_s: 1200              # R1's value; R1 and R2 pass --timeout 1200 / 2160 explicitly [review 3, I5]
margin_s: 120
dataset_sources: [world2-src, world2-wheels, world2-models]
upstream: [proxy]            # R2 replaces it with --upstream
gpu_stack: true
```

There is no `renderer` key: the template forwards only `OVERRIDES` (`run.py.j2:14`), so R1 and R2 pass
`-o renderer=gsplat` (ruling 21).

**Command**

```
uv run world2 edit --scene SCENE (--edits PATH | --scan) [--workspace DIR] [-o key=value ...] [--timeout S]
uv run world2 edit-pick --scan PATH --program PATH --scene SCENE --out configs/edits/<scene>/demo.json
```

- **Flags.** Exactly one of `--edits` and `--scan` is required; otherwise exit 2.
- **Validation before `stages.run`.** Find the proxy program with `find_input("proxy", scene, ws)`
  (`kaggle/artifacts.py:39`), then `EditFile.load`, then a dry `apply_edits`. Any failure exits 2 and leaves
  `artifacts/edit/` uncreated (F6).
- **Exit codes.**
  - **0:** done and `complete` (a set-only file is complete, ruling 27).
  - **1:** the stage raised, or `complete` is false (ruling 19), or a scan with `scan_no_evaluable`.
  - **2:** bad input (missing or invalid file, `EditError`, flag misuse, no proxy).
- **Output.** It prints the edit directory, `renderer`/`device`, the four `gates` values and `gates.not_measured`.

**Scan mode** (`scan: true`) [review 2, I12]. For every object ID in the program, in ascending order:
1. `ctx.budget.should_stop()`, or time left (`ctx.budget.remaining()`) below the longest object time measured so
   far in this scan [review 3, I5]; on either, the scan ends with reason `time_budget` and the object is not
   started;
2. the object's Gaussian count in the input splat [review 3, I4]: zero → the object is skipped with reason
   `no_gaussians`, listed under `skipped`, and `edit_splats` is not called for it (the raise for removing an object
   with no Gaussians stays for real edits); otherwise a trial `remove` through `apply_edits` and `edit_splats`;
3. `scan_views` orbit views at `scan_w × scan_h`;
4. proxy masks, `locality_psnr`, `residue_ratio`;
5. a bounded placement search for the move target: **64 candidates per object** (`scan_candidates`: 4 rings at
   0.5, 0.75, 1.0, 1.25 m × 16 angles at 22.5°), stopping at the first placement-clean candidate; recorded as
   `move_target` or null.

It writes `artifacts/edit/<scene>/scan.json` with `save_json`:

```json
{"objects": [{"id", "name", "cls", "n_gaussians", "locality_min_db", "residue", "evaluable", "reason",
              "move_target"}],
 "ranked": [ids of evaluable objects], "n_evaluable": 0, "n_pass": 0, "pass_rate": null, "demo_ready": false,
 "missing": [ids absent from the splat], "zero_gaussians": [ids],
 "skipped": [{"id": 3, "reason": "no_gaussians"}], "order_check_psnr_db": 100.0,
 "order_check_id": 7, "candidates_per_object": 64, "complete": true, "incomplete_reason": [],
 "renderer": "cpu", "device": "cpu"}
```

- `candidates_per_object` is the ceiling of the placement search (`scan_candidates`, 64 by default); each object's
  row also records `candidates_searched`, the number tried before the first clean candidate or the ceiling
  [review 3, I12; re-check].
- An object is evaluable when it has at least one Gaussian and at least one non-`None` view. An object with no
  Gaussians is in `skipped` (and `zero_gaussians`) and never evaluable [review 3, I4].
- `ranked` orders evaluable objects by `(locality_min_db desc, residue max asc with null last)`.
- `pass_rate = n_pass / n_evaluable`; `n_evaluable == 0` → `pass_rate: null`, `complete: false`, reason
  `scan_no_evaluable`.
- `demo_ready = n_evaluable >= 2` and the top-ranked object has a `move_target`.
- `order_check_psnr_db` is measured once, for the top-ranked object, over the scan views.
- No per-edit directory is written.
- **The index is carried forward.** The stage reads the previous stage `metrics.json` (if any) and returns it with
  the scan summary (`n_evaluable`, `n_pass`, `pass_rate`, `demo_ready`, `complete`, `renderer`, `device`) under
  `scan`; `edits` is unchanged, or `{}` when none.
- **Status of this invocation [review 3, C1].** The returned top-level `complete` is the scan's own `complete`, not
  the carried demo status: `stages.run` sets status `done` only when the returned `complete` is true
  (`stages.py:1317–1319`). The index keeps one status per mode: `scan.complete`, and each demo edit's own
  `edits[<name>].complete`; the earlier demo entry `edits[<name>]` is carried byte-unchanged. A failed scan, after a
  successful demo or in a fresh directory, returns `complete: false`, the runner writes status `partial`, and
  `world2 edit` exits 1.

**`edit-pick`** imports `world2.proxy.edit` and numpy only, with no torch beyond what `program.py` loads.
- `demo_ready` false, or fewer than 2 evaluable objects → print "fewer than two evaluable objects: R2 is not pushed"
  and exit 1, writing nothing. The controller decides.
- Otherwise the move takes the top-ranked object and its `move_target`; the remove takes the second-ranked object.
- It writes the file against the program's own hash. If fewer than two objects pass 40 dB it prints that count;
  the owner may veto before R2 [open point 7].

**Tests (written first; ceiling 4 s; reuse the Task 4 proxy-fixture builder in a fresh `tmp_path`)**
- `test_bad_edit_file_exits_2_and_writes_nothing` (A2, parametrised). Each case gives exit code 2, output that names
  the problem, and no `artifacts/edit/`. The cases:
  - wrong hash;
  - unknown ID;
  - `move` with `to` and `by`;
  - unknown top-level field;
  - unknown nested shape field [I2].
- `test_both_or_neither_flag_exits_2`.
- `test_missing_proxy_exits_2`.
- `test_incomplete_edit_exits_1` [I8]: with `write_mp4` patched as in Task 4, the exit code is 1.
- `test_good_edit_exits_0_and_prints_gates`: output includes `renderer cpu`.
- `test_kernel_forwards_renderer_override` [review 2, C5]: `render_kernel("edit", "mipnerf360_room",
  overrides=["renderer=gsplat"], out_root=tmp_path)` (`kaggle/cli.py:124`). The rendered `run.py` contains
  `NEEDS_GPU_STACK = True` and an `OVERRIDES` line containing `"renderer=gsplat"`; `kernel-metadata.json` names
  only the proxy kernel as a kernel source and has `enable_gpu: "true"`.
- `test_scan_ranks_evaluable_objects` (`edit_room`, 2 views at 32×24 and `scan_candidates=8` via `-o`):
  - `ranked` holds only evaluable IDs;
  - `missing`, `zero_gaussians` and `skipped` are lists;
  - `pass_rate` is in [0, 1];
  - `candidates_per_object == 8` (the ceiling set by the test) and every object's `candidates_searched` is an
    integer in [0, 8], equal to 8 when its `move_target` is null and it was searched [review 3, I12; re-check];
  - `order_check_psnr_db == 100.0` on the CPU renderer.
- `test_scan_keeps_edit_index` [review 2, I12]: run edit `a`, then a scan: the stage `metrics.json` still has
  `edits["a"]`, and has `scan.pass_rate`.
- `test_scan_no_evaluable` : a splat with every object's rows dropped gives `pass_rate is None`, `complete is False`,
  reason `scan_no_evaluable`, exit 1. Every object is in `skipped` with reason `no_gaussians`, and `edit_splats`
  is never called (spy) [review 3, I4].
- `test_scan_skips_object_without_gaussians` [review 3, I4]: one object's rows dropped: that ID is in `skipped`
  with reason `no_gaussians`, `edit_splats` is not called for it (spy), and the other objects are scanned.
- `test_failed_scan_after_demo_is_not_done` [review 3, C1]: run edit `a` (complete), replace the proxy
  `splats.pt` with one that has every object's rows dropped, then scan: the returned top-level `complete is False`, the manifest status is not `done`,
  `world2 edit --scan` exits 1, and `edits["a"]` in the stage `metrics.json` is byte-equal (canonical JSON) to
  its value before the scan.
- `test_failed_fresh_scan_is_not_done` [review 3, C1]: the same failing scan in a fresh workspace: returned
  `complete is False`, manifest status not `done`, exit 1, `edits == {}`.
- `test_scan_budget_checked_per_object`: a budget that stops after the first object gives reason `time_budget` and
  one scanned object.
- `test_scan_skips_object_longer_than_time_left` [review 3, I5]: a fake budget whose `remaining()` falls below the
  first object's measured time after that object: the second object is not started, reason `time_budget`.
- `test_pick_writes_valid_demo_file`: the picked file loads and its hash matches. It has one `move` and one `remove`,
  and the move target is `placement.possible`.
- `test_pick_exits_1_when_not_demo_ready`: a scan with one evaluable object gives exit 1 and no file.

**Commands**

```
uv run pytest tests/test_edit_cli.py -q --durations=10
make check
make e2e-cpu
```

**Risk line.** The scan test runs a full trial remove and render per SimRoom object (8 objects) inside 4 s.
Mitigation: 2 views at 32×24 and `scan_candidates` overridden to 8 in that test; a module over 4 s is reported.

**Commit:** `CLI: world2 edit and edit-pick, edit Kaggle config, scan mode`. Same commit: amendment (e), the docs/02
row, the docs/01 paragraph [review 3, m15], the runbook commands and the `CLAUDE.md` line.

### Task 6: The critic on paired possible and impossible edits

**Spec:** §5.6; S3-R7 (P0), S3-R8 (P1, ADR after the first result); build slice 5.
**Acceptance criteria:** S3-A11 (code and local recompute; the room run is R2).

**Files**
- Modify `src/world2/jepa/critic.py`: append `bootstrap_auroc(pos, neg, n: int = 1000, seed: int = 0) -> dict`. The
  function is additive; `energy` (`critic.py:12`) and `auroc` (`:36`) are unchanged.
- Modify `src/world2/jepa/data.py`:
  - extract the arithmetic of `LatentWindowDataset.normalize` (`data.py:149`) into a module-level
    `normalize_latents(z: torch.Tensor, norm: dict) -> torch.Tensor`;
  - the method calls it, so its behaviour is unchanged and the existing tests cover it.
- Create `src/world2/eval/edit_critic.py`.
- Modify `src/world2/stages.py`: the `critic_enabled` branch of `stage_edit` calls `edit_critic.run_pairs`, and adds
  `inputs.rollouts`, `inputs.jepa_features` and `inputs.jepa_train` with Task 4's `_input_record` [review 3, I9].
- Modify `src/world2/cli.py`: append the command `edit-critic-recompute`.
- Create `tests/test_edit_critic.py`.
- Modify `docs/01-architecture.md` [review 3, m15]: the "Edits" subsection gains its paragraph for the critic pairs
  (`critic/<index>/pair.json`, its binding fields and the resume rule).

**Interfaces**

```python
IMPOSSIBLE_CLASSES = ("floating", "embedded", "ghost")
@dataclass
class PairSpec: index: int; slot: int; object_id: int; seed: int; cls: str
@dataclass
class PairPrograms:
    possible: SceneProgram                 # object at the new clean place, mobility static
    impossible_sim: SceneProgram           # program simulated for the impossible clip
    impossible_render: SceneProgram        # program rendered for the impossible clip
def pair_objects(program: SceneProgram, scan: dict | None, k: int = 8) -> list[int]
def make_pair(program: SceneProgram, object_id: int, seed: int, cls: str) -> PairPrograms | None
    # None when no clean possible place exists
def pair_valid(pp: PairPrograms, ro_possible: Rollout, ro_impossible: Rollout, settle: SettleReport,
               crossing_frames: np.ndarray, window_frames: tuple[int, int]) -> tuple[bool, str]
def choose_window(n_steps: int, window: int, tb: int, crossing_frames: np.ndarray | None) -> int   # start step s
def score_clip(model, z: np.ndarray, a: np.ndarray, s: int, train_context: int, train_horizon: int, norm: dict) -> float
    # zt = normalize_latents(z[s:s + window]); energy(model, zt, a[s:s + window], max(1, train_context // 2))
    # window = train_context + train_horizon; raises when z has fewer than s + window steps
def bootstrap_auroc(pos, neg, n=1000, seed=0) -> dict   # {"auroc", "lo", "hi", "n_pos", "n_neg"}
def summarise(energies: list[dict]) -> dict
    # {"n_pairs_valid", "valid_per_class": {...}, "tries_per_class": {...}, "a11_met": n_valid >= 20,
    #  "auroc": {"overall": {...}, "floating": {...}, "embedded": {...}, "ghost": {...}},
    #  "threshold": None, "threshold_status": "P1: set by ADR after this measurement"}
def run_pairs(program, splats, renderer, model, ck, encoder, rollout_cfg: dict, out_dir: Path, cfg: dict,
              budget: TimeBudget) -> dict
```

**Pair construction [I6; review 2, C7]**
- **Slots.** 24 slots, 8 per class, round-robin over `IMPOSSIBLE_CLASSES`.
- **Objects.** On room, the top 8 `ranked` objects of `scan.json` when it is present. Otherwise every object with at
  least 500 Gaussians `[estimate]`, cycled.
- **Seeds.** Slot `s` tries the seeds `s, s + 24, s + 48` (`critic_max_tries = 72` in total).
- **Possible.** The object moves to a seeded free place at least 0.5 m from its old place with `placement.possible`,
  and its `mobility` is forced to `static`. The possible clip simulates and renders `possible`.
- **Floating.** `possible` with the object raised by U(0.3, 0.6) m (seeded); simulated and rendered.
- **Embedded.** `possible` with the centre moved onto the inner face line of the nearest wall, so half the box is
  inside the wall; simulated and rendered.
- **Ghost [C7].** `impossible_sim` is a copy of the *unedited* program with the object's `mobility` forced to
  `static` (object at its old pose). `impossible_render` is `possible` (object at its new pose, static). So both
  clips of the pair have the same mobility (static). The route is planned on `robot_grid(impossible_sim)`.
- **SHAs.** Each clip's record stores `sim_program_sha` and `render_program_sha` (`SceneProgram.sha()`). For
  possible, floating and embedded they are equal; for ghost they differ.
- **Route.** Both clips of a pair use the same drive candidate (ruling 16, with the pair's seed).
- **Valid pair.** A pair counts only when all of these hold:
  - the possible clip's placement is clean;
  - `settle` gives penetration ≤ 0.02;
  - for ghost, the executed `robot_base` passes through the *visible* box (`crosses` on the rendered object's pose),
    giving `crossing_frames`, and `crossing_frames` intersect `window_frames` (ruling 22);
  - route seed and mobility match.

  An invalid pair records its reason and tries the next seed. A slot with no valid pair after 3 tries stays empty.
- **A11.** `a11_met = n_pairs_valid >= 20`. If false, it is reported as "S3-A11 not met", with the counts.

**Clips and scoring [I7; review 2, I11]**
- **Rollout config.** fps, image size, duration and the camera list are read from the upstream rollouts manifest
  `config` (`kaggle/artifacts.py:80`). On room, rollouts -v6 gives 12 fps, 256×192, 5.0 s (60 frames) and
  `[follow, first, orbit]` (`configs/rollouts.yaml:2–9`).
- **Camera.** Pair clips use `follow`. The stage asserts `"follow" in cameras` and that fps and size match the
  rollouts config. A mismatch raises.
- **Clip length.** Pair clips are 60 frames, not the spec's "about 64", because they follow the training clips.
- **Encoding.** `features.encode_rollout(encoder, clip_dir, clip_len)` (`jepa/features.py:26`; reads `rgb.mp4` and
  `rollout.npz` `action`). The encoder and `clip_len` come from the `jepa_features` manifest config (`encoder: auto`,
  `clip_len: 16`). Each clip writes `latents.npz` (`z`, `action`).
- **Window [I11].** `tb = tubelet or frames // n_steps` (as `jepa/data.py:21`). `s = choose_window(...)`: for ghost,
  the `window`-step slice containing the latent step of the middle crossing frame, `s` clamped to
  `[0, n_steps − window]`; for the other classes `s = 0`. Both clips of a pair use the same `s`. The record stores
  `window_frames = [s × tb, (s + window) × tb)` and `crossing_frames`.
- **Scoring.** `score_clip` with `train_context` and `train_horizon` from the checkpoint provenance and
  `norm = ck["norm"]`.
- **AUROC.** `auroc(e_possible, e_impossible)`, overall and per class. Impossible is the positive class, so a higher
  energy means less plausible.
- **Bootstrap.** 1000 resamples with seed 0. When the counts are equal, pairs are resampled jointly. The interval is
  the 2.5 and 97.5 percentiles.
- **Layout.** Per pair, `critic/<index:02d>/{possible,impossible}/` holds `rollout.npz`, `cameras.json`, `rgb.mp4` and
  `latents.npz`; `critic/<index:02d>/pair.json` holds `{index, slot, object_id, seed, cls, valid, reason,
  e_possible, e_impossible, s, window_frames, crossing_frames, sim_program_sha, render_program_sha}` (per clip),
  plus the binding fields [review 3, I8]: `pair_id` (`f"{index:02d}-{slot}-{object_id}-{seed}-{cls}"`, from the
  `PairSpec`), `clip_sha256` (`{"possible": {<file>: sha}, "impossible": {<file>: sha}}`, `sha256_file` of each
  clip's `rollout.npz`, `cameras.json` and `rgb.mp4`), `predictor_sha256` (`sha256_file` of the checkpoint file)
  and `encoder_config_sha256` (SHA-256 of the canonical JSON, sorted keys, of the encoder config in use).
  `critic/energies.json` holds one row per try, rebuilt from the `pair.json` files.
- **Checkpoint and resume [review 2, I15].**
  - Each pair ends with `pair.json`, written with `save_json` (atomic) after both `latents.npz` and both energies.
  - A rerun reuses a pair's record only when its `pair.json` loads, has every field above, and all four binding
    values (`pair_id`, `clip_sha256`, `predictor_sha256`, `encoder_config_sha256`) equal the current run's
    [review 3, I8]. Otherwise the pair is recomputed and its record replaced.
  - Latents present without a valid `pair.json` are not reused: `latents.npz` carries no binding hashes, so the
    pair is re-encoded and its files replaced (re-check, I8; the cost is one pair's encoding on a resume).
  - `energies.json` is rewritten atomically after each pair.
  - `budget.should_stop()` is checked before each pair. On stop, the edit is `complete: false` with reason
    `time_budget`.
- **Devices.** Assets are moved with `assets.to(renderer.device)`. The model runs on `ctx.device()`.
- **Result.** The edit's `metrics.json` `critic` field is `summarise(...)`.

**`world2 edit-critic-recompute --dir <pulled critic dir> --predictor <pulled predictor.pt> --out <new dir>`**
- Loads the predictor on CPU.
- Re-scores each saved `latents.npz` with `score_clip` and the pair's stored `s`.
- Asserts each energy equals the remote value to 1e-4; otherwise it exits 1 and lists the mismatches.
- Recomputes `summarise` and writes `<out>/recomputed.json`.
- `--out` must not exist, and it must not be inside `--dir`.
- Imports torch only: no encoder, no pycolmap.

**Tests (written first; `edit_room`, `TinyEncoder(latent_dim=64, size=64, tubelet=2, grid=(4, 4), seed=0)`
(`jepa/encoder.py:33`), an untrained `ActionConditionedPredictor` (`jepa/predictor.py:34`) with seed 0,
`train_context = 2`, `train_horizon = 2`, 3 pairs (one per class), 16-frame clips at 8 fps, 48×36; ceiling 6 s)**
- `test_auroc_direction_pinned`: `auroc(possible=[0.1, 0.2], impossible=[0.8, 0.9]) == 1.0`. `bootstrap_auroc` of the
  same gives `lo == hi == 1.0`. Identical scores give 0.5, with `lo <= 0.5 <= hi`.
- `test_pairs_balanced_and_deterministic`: 24 slots give 8 per class. Two calls give equal `PairSpec`s.
- `test_possible_place_is_clean_and_held`: `placement.possible`, at least 0.5 m away, and `mobility == "static"` in
  every program of the pair.
- `test_floating_and_embedded_geometry`:
  - floating `gap_m` is in [0.3, 0.6];
  - embedded overlap with the nearest wall is half the box depth along the wall normal, ±0.02 m.
- `test_ghost_programs_and_shas` [C7]: `impossible_sim` has the object at the old pose, `impossible_render` at the new
  pose, both `static`; the clip records have `sim_program_sha != render_program_sha` for ghost and equal for the
  other classes.
- `test_ghost_crossing_inside_window` [I11]: for the ghost pair, `crossing_frames` and `window_frames` intersect, and
  both clips have the same `s`.
- `test_invalid_pair_resampled_and_counted`: forcing the first seed's settle penetration to 0.05 (monkeypatched)
  gives `valid: false`, the reason `"settle"`, and a second try.
- `test_score_clip_matches_critic_metrics_window`: with `s = 0`, `score_clip` equals the `energy` call that
  `critic_metrics` (`eval/jepa_metrics.py:176`) makes with `context = max(1, c // 2)` and `window = c + h`.
- `test_rollout_config_mismatch_raises`: a manifest config with fps 10 against clips at 8 raises.
- `test_recompute_matches_and_detects_tamper`:
  - after `run_pairs` on 3 pairs, the recompute exits 0 and writes into a new `--out`;
  - tampering one energy by 1e-2 makes it exit 1;
  - `--out` inside `--dir` exits 2.
- `test_resume_skips_done_pairs`: a second `run_pairs` call with every input unchanged reuses all three records: the
  encoder and `score_clip` (both patched to record calls) are not called [review 3, I8: all equal → reused].
- `test_resume_recomputes_on_changed_predictor` [review 3, I8]: rerun with a predictor file whose weights differ
  (so `predictor_sha256` differs): every pair is scored again and each `pair.json` carries the new
  `predictor_sha256`.
- `test_resume_recomputes_on_changed_clip` [review 3, I8]: one byte of pair 2's possible `rgb.mp4` changed before
  the rerun: pair 2 is recomputed and its record replaced; pairs 1 and 3 are reused.
- `test_crash_between_latents_and_scores` [review 2, I15; review 3, I7]: three pairs; monkeypatch `score_clip` to
  raise on the second pair's first call; the run fails with pair 1 `pair.json` present and pair 2 latents present
  without `pair.json`. The rerun (calls recorded): pair 1's clips are neither encoded nor scored again; pair 2 is
  scored from its saved latents; pair 3 is encoded and scored; every `pair.json` is byte-equal to the one an
  uninterrupted run writes.

**Commands**

```
uv run pytest tests/test_edit_critic.py -q --durations=10
make check
make e2e-cpu
```

**Risk line.** Fewer than 20 valid pairs on the room (A11) because ghost crossings fall outside a window or settle
fails. Mitigation: nothing is loosened; R2 reports "S3-A11 not met" with the per-class counts and tries, and the
controller rules.

**Commit:** `JEPA: edit critic pairs with validity, bootstrap AUROC and local recompute`. Same commit: the docs/01
paragraph for the critic pairs (`pair.json`, its binding and the resume rule) [review 3, m15].

### GPU run R1 (Kaggle T4): room scan — not a task

Runs after Tasks 1–6 are committed. It is the controller's step.

Pulls go to the main tree's `out/` (`<main checkout>/out/s3/…`; `OUT` below), where adding
files is allowed and editing or deleting is not [review 3, I10].

```
OUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/out"   # the main checkout's out/
make kaggle-src
uv run world2 kaggle push --stage edit --scene mipnerf360_room --suffix -s3scan-v1 --pin world2-src=<N> \
  --timeout 1200 -o scan=true -o renderer=gsplat          # the ledger records "Kernel version <V>" from this output
uv run world2 kaggle status --stage edit --scene mipnerf360_room --suffix -s3scan-v1 --poll 60   # completion only
uv run world2 kaggle output --stage edit --scene mipnerf360_room --suffix -s3scan-v1 --dest $OUT/s3/r1-scan-<date>
uv run world2 edit-pick --scan $OUT/s3/r1-scan-<date>/artifacts/edit/mipnerf360_room/scan.json \
  --program $OUT/s5/room-inputs/proxy-v2/artifacts/proxy/mipnerf360_room/scene_program.json \
  --scene mipnerf360_room --out configs/edits/mipnerf360_room/demo.json
```

- **Upstream [review 3, I9].** `upstream: [proxy]`, the kernel `shengruan/world2-proxy-mipnerf360-room`, version 2 on
  the results page (`docs/results/mipnerf360_room.md:58`). `kaggle status` prints status text only, no version, so
  the mounted upstream is identified by content: the edit stage writes `inputs.proxy` (`commit`, `finished`,
  `status`, `manifest_sha256`) into its metrics (Task 4). Proxy version 2 is already pulled at
  `$OUT/s5/room-inputs/proxy-v2/` (its program `sha()` `16d3e45f…7abc` equals `source_program_sha` in
  `docs/results/mipnerf360_room.json`). The controller compares `inputs.proxy.manifest_sha256` with `sha256sum` of
  `$OUT/s5/room-inputs/proxy-v2/artifacts/proxy/mipnerf360_room/manifest.json`. A mismatch is reported before
  `edit-pick` and R1's results are not used. The installed `kaggle` CLI (2.2.4) ignores a `/<version>` suffix on
  `kernels output` (re-check, I9), so an older version cannot be pulled to compare: identity is the manifest hash
  only, and a mismatch is an owner item (re-run the upstream, or fetch that version's output from the Kaggle page).
  No pull reuses a directory.
- **Pre-push check [review 3, I5; re-check].** Before R1 is pushed the ledger records: timeout 1200 s, bootstrap
  ceiling 480 s, so the stage keeps at least 1200 − 480 = 720 s; the R1 scan estimate must fit 720 − 120 s.
- **Wall limit [review 3, I5].** `--timeout 1200`; bootstrap allowance about 240 s `[estimate]`; the stage gets
  960 s, stops starting new work at 840 s and has 120 s to finalise. Reserve 0.333 session-h (0.667 allocated
  GPU-h); expected use about 0.2 session-h. The ledger records the measured session seconds, the bootstrap time and
  the per-object scan time. A bootstrap above 480 s means R2's `--timeout` is re-derived before R2 is pushed.
- **Checks.**
  - `scan.json` `renderer == "gsplat"` and `device == "cuda"`. Anything else fails R1.
  - `scan.json` `complete` is true and the manifest status is `done` (C1); `skipped` is recorded.
  - `order_check_psnr_db` is recorded [review 3, m14]. It measures how much the composite depends on the order rows
    are supplied in among depth ties; below 100.0 means the gsplat composite depends on the supplied row order (it
    does not say the sort is unstable). That is reported, and the room locality is read with it in mind.
  - `n_evaluable`, `n_pass`, `pass_rate` and `demo_ready` are recorded.
  - `edit-pick` exits 1 (not demo-ready) → R2 is not pushed; the controller decides.
- **Owner veto.** The owner may veto the picked IDs before R2.
- **R2 extrapolation (in the ledger, before R2 is pushed) [I14].** From R1: bootstrap time, per-object scan time,
  render time per view at 128×96 scaled to 256×192. Estimate R2 = bootstrap + demo edit (24 orbit views + 2 drive
  clips + determinism) + 24 pairs × (2 clips × render + 2 × 4 encoder calls at 1.35–1.46 s) + settle. R2 is pushed
  only when the estimate is at most 0.6 session-h (2160 s). Otherwise the controller rules first. If R1's measured
  bootstrap exceeded 480 s, R2's `--timeout` is re-derived from it here and the 2.0 allocated GPU-h ceiling
  re-checked against R1's measured seconds [review 3, I5].
- **Commit after R1:** `configs/edits/mipnerf360_room/demo.json`. It contains no image. Subject:
  `Proxy: room demo edit file from the R1 scan`.

### GPU run R2 (Kaggle T4): room edit with the critic (S3-A10, S3-A11 remote part) — not a task

```
make kaggle-src     # world2-src now holds configs/edits/mipnerf360_room/demo{,.ranked}.json
uv run world2 kaggle push --stage edit --scene mipnerf360_room --suffix -s3demo-v1 --pin world2-src=<N+1> \
  --timeout 2160 \
  --upstream proxy,rollouts,jepa_features,jepa_train \
  --upstream-suffix rollouts=-v6,jepa_features=-v6,jepa_train=-clean-20261109 \
  -o edits=configs/edits/mipnerf360_room/demo.json -o critic_enabled=true -o renderer=gsplat \
  -o critic_ranked=configs/edits/mipnerf360_room/demo.ranked.json
  # the ledger records "Kernel version <V>" from this output
uv run world2 kaggle status --stage edit --scene mipnerf360_room --suffix -s3demo-v1 --poll 60   # completion only
uv run world2 kaggle output --stage edit --scene mipnerf360_room --suffix -s3demo-v1 --dest $OUT/s3/r2-demo-<date>
```

`OUT` is the main tree's `out/` as in R1 [review 3, I10]. Before R2 is pulled, the four `S3.*` gates read `pending`.

- **Upstream kernels and versions [review 2, 22; review 3, I9].** From `docs/results/mipnerf360_room.md:58–61` and
  `configs/evidence/mipnerf360_room.yaml:75`:
  - `shengruan/world2-proxy-mipnerf360-room`, version 2;
  - `shengruan/world2-rollouts-mipnerf360-room-v6`, version 2;
  - `shengruan/world2-jepa-features-mipnerf360-room-v6`, version 1;
  - `shengruan/world2-jepa-train-mipnerf360-room-clean-20261109`: its version is not on the results page (the page
    lists `-v8`).

  `kaggle status` prints no version, so identity is established by content. The edit stage's metrics hold
  `inputs.<stage>` (`commit`, `finished`, `status`, `manifest_sha256`) for each of the four upstreams (Task 4). For
  each upstream the controller pulls only the manifest of the expected version into a new directory and compares
  its SHA-256 with `inputs.<stage>.manifest_sha256`:

  ```
  kaggle kernels output shengruan/<kernel> -p $OUT/s3/versions/<kernel>-latest-<date> \
    --file-pattern 'manifest\.json$'
  sha256sum $OUT/s3/versions/<kernel>-latest-<date>/artifacts/<stage>/mipnerf360_room/manifest.json
  ```

  Proxy version 2 needs no pull (`$OUT/s5/room-inputs/proxy-v2/`, as in R1). The installed `kaggle` CLI (2.2.4)
  ignores a `/<version>` suffix on `kernels output` (re-check, I9), so only the latest output of a kernel can be
  pulled and identity is the manifest SHA-256. For the clean predictor: if the latest manifest's hash equals R2's
  `inputs.jepa_train.manifest_sha256`, the hash goes in the ledger and the kernel is passed to the report with the
  Task 9 options; `--add-version` is passed only when the version number is known from a push log, never guessed.
  A mismatch is reported before the results are used (owner item, as in R1).
- **`--upstream` option.** The option is at `src/world2/cli.py:302–309`. `rollouts` is added to the list because the
  critic reads the rollouts manifest `config` (I7).
- **Wall limit [review 3, I5].** `--timeout 2160` (0.6 session-h = 1.2 allocated GPU-h), same bootstrap allowance
  and margin as R1: the stage gets 1,920 s and stops starting new work at 1,800 s. Reserves R1 + R2 = 0.667 + 1.2 =
  1.87 allocated GPU-h, under the 2 GPU-h step ceiling.
- **A10 (from `$OUT/s3/r2-demo-<date>/artifacts/edit/mipnerf360_room/demo/metrics.json`).**
  - Every §5.4 output is present;
  - `complete` is true;
  - `source_unchanged` is true;
  - `locality_psnr_db.pass` is true, or the failure names `worst_view`;
  - `drive.crosses_edit_site` is true;
  - `renderer == "gsplat"` and `device == "cuda"`;
  - `order_check_psnr_db` and `gates.not_measured` are recorded.
- **If the run ends `partial`:** report it with `incomplete_reason`. No second push without a controller ruling.

### Local run R3 (CPU): recompute and record (S3-A11) — not a task

```
OUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/out"   # the main checkout's out/
uv run world2 kaggle output --stage jepa_train --scene mipnerf360_room --suffix -clean-20261109 \
  --dest $OUT/s3/r3-predictor-<date>
sha256sum $OUT/s3/r3-predictor-<date>/artifacts/jepa_train/mipnerf360_room/manifest.json   # must equal R2's inputs.jepa_train.manifest_sha256
uv run world2 edit-critic-recompute \
  --dir $OUT/s3/r2-demo-<date>/artifacts/edit/mipnerf360_room/demo/critic \
  --predictor $OUT/s3/r3-predictor-<date>/artifacts/jepa_train/mipnerf360_room/predictor.pt \
  --out $OUT/s3/r3-recompute-<date>
```

- **GPU:** 0.
- **Predictor identity [review 3, I9].** The unversioned pull gets the latest version. If its manifest hash differs
  from R2's `inputs.jepa_train.manifest_sha256`, the run stops and is reported: the installed CLI cannot pull an
  older version (re-check, I9), so R3 is not computed against a predictor other than R2's.
- **Output.** `recomputed.json` goes to the new sibling directory `$OUT/s3/r3-recompute-<date>/`. Nothing is written
  into the pulled directory.
- **A11.** It is met when:
  - every energy matches to 1e-4;
  - `a11_met` is true (at least 20 valid pairs);
  - AUROC is reported overall and per class, with intervals.

  Otherwise "S3-A11 not met" is reported with the valid counts per class.
- **Recording.** The numbers go to the controller for the session log. They go into docs/03 §4 in Task 7.

### Task 7: Docs and the gate register

**Spec:** §5.5 (register entries), §6 A12; build slice 6.
**Acceptance criteria:** S3-A12; the register part of §5.5.

**No precondition.** S1's register, acceptance report and docs-sync are in the base (`c9678c9`, `70f0b10`). The
docs/03 §2 rows land in this task's single commit with the register change [review 2, I16, 27]; no earlier commit
touches docs/03 §2.

**Files**
- Modify `src/world2/eval/gates.py`:
  - `:37`: `_GATE_ID = re.compile(r"[MS]\d\.[a-z0-9_]+")`;
  - `:253`: the error text becomes `"id must look like 'M1.psnr' or 'S3.locality_psnr'"`;
  - the milestone check (`:254–256`) stays; S3 gates use `milestone: S3`.
- Modify `configs/gates.yaml`: append a `# --- S3 ---` block with four entries, each with `scope: scene`,
  `requires_stage: edit`, `binding: false`, `learned_model: false`, `milestone: S3` and
  `evidence: {source: edit_metrics, key: <key>}`:

  | Gate | Comparator | Threshold | Evidence key |
  |---|---|---|---|
  | `S3.source_unchanged` | `"=="` | `true` | `gates.source_unchanged` |
  | `S3.locality_psnr` | `">="` | `40.0` | `gates.locality_psnr_min_db` (the text marks `[estimate]`) |
  | `S3.settle_penetration` | `"<="` | `0.02` | `gates.settle_penetration_m` |
  | `S3.determinism` | `"=="` | `true` | `gates.determinism` |

  A null value reads as missing, so the gate is `pending`, never `pass` (ruling 28).
- Modify `configs/evidence/mipnerf360_room.yaml` [review 2, I17]:
  - the top-level `stages:` list (lines 22–23) gains `edit`;
  - a new source `edit_metrics: {path: s3/r2-demo-<date>/artifacts/edit/mipnerf360_room/metrics.json, base:
    evidence, kernel: shengruan/world2-edit-mipnerf360-room-s3demo-v1}` (the stage index, whose `gates` copies the
    demo edit's).
- **No change** to `configs/evidence/mipnerf360_garden.yaml`, `configs/evidence/simroom.e2e.yaml` or
  `tests/test_acceptance_report.py:610`: `_scope` (`acceptance_report.py:422`) puts a scene gate out of scope on a
  synthetic map and on a scene whose `stages` lack `edit` ("scene declares no edit stage"). SimRoom is covered by
  tests and the e2e asserts.
- Modify `tests/test_gates.py`:
  - `:653`: the docs/03 ID regex becomes `[MS]\d\.[a-z0-9_]+`;
  - `:670`: the binding assertion becomes "every `M*` gate is binding except `M4.blocked_auroc`; every `S3.*` gate is
    non-binding";
  - the existing checks are kept.
- Modify `docs/03-eval-plan.md`:
  - **§2:** four `S3.*` rows, marked "not binding until an ADR", with the thresholds as in the spec. These keep
    `test_docs03_table_and_committed_register_list_the_same_gates` (`test_gates.py:658`) green both ways.
  - **§3:** definitions of `locality_psnr_db` (proxy-geometry masks, 3 % dilation, cap 100 dB), `hole_fraction`,
    `residue_ratio` (with `measurable` and not-measured), `placement` (15-axis SAT, 8 corners, ceiling),
    `settle`, `determinism` (file SHA-256), `order_check_psnr_db` and the critic pair AUROC. `order_check_psnr_db`
    measures how much the composite depends on the order rows are supplied in among depth ties; a value below
    100 dB says the composite depends on that order, not that the sort is unstable [review 3, m14].
  - **§4:** "Edits (S3)", with the SimRoom test numbers and the R2/R3 room numbers.
  - No existing threshold changes.
- Modify `docs/01-architecture.md` [review 3, m15]: review the "Edits" subsection as a whole. Tasks 1–6 each landed
  the paragraph for the interface they add [review 3 addendum]. Together they must cover,
  without contradiction:
  - the edit file and `meta.edit` (`created`, `transient`, `max_id`);
  - `apply_edits`;
  - `edit_splats` (net geometry, order-preserving, survivors only);
  - the `edit` stage, its outputs, `metrics.json` written last, and the index;
  - `.pt` as authoritative, `.ply` without IDs;
  - the CPU renderer's stable tie order.

  Only fixes found by that review are edited here.
- Modify `memory/GLOSSARY.md`: rows for locality PSNR, hole fraction, residue ratio, placement report, possible /
  impossible edit, ghost edit, transient ID, edit index, order check.
- Modify `docs/specs/S3-object-edit.md`: amendment (f); Status becomes "in progress"; Last updated.
- Modify `CLAUDE.md` "Current phase": one line pointing at this plan.
- Regenerated, not hand-edited: the three scene acceptance reports (room, garden, SimRoom) and their docs/results
  copies, and the README scoreboard (step below) [review 3, I10].

**Tests (written first; ceiling 1 s)**
- `test_register_accepts_s3_ids`: `S3.x` with `milestone: S3` parses. `S3.x` with `milestone: M3` fails. `X3.x` fails.
- `test_s3_locality_below_threshold_is_logged_not_binding` (in `tests/test_acceptance_report.py`): a room evidence
  fixture with `gates.locality_psnr_min_db = 35.0` gives `S3.locality_psnr` as `fail`. It is listed as logged and
  non-binding, and the exit code equals that of the same fixture with 45.0.
- `test_s3_null_settle_is_pending`: `settle_penetration_m: null` gives `pending`, never `pass`.
- `test_s3_gates_not_in_scope_without_edit_stage`: the committed garden and SimRoom e2e maps give the four `S3.*`
  gates as not in scope.
- The existing `test_docs03_table_and_committed_register_list_the_same_gates` passes with the new rows.

**Reports step [I17; review 3, I10].** The evidence root is the main tree's `out/`
(`<main checkout>/out`, read-only here); R2 is pulled into its `s3/r2-demo-<date>`. From the
S3 worktree, all three scene reports are regenerated, because the register change can alter each of them:

```
EVID="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/out"   # the main checkout's out/
uv run world2 acceptance --scene mipnerf360_room --evidence-root $EVID
uv run world2 acceptance --scene mipnerf360_garden --evidence-root $EVID
uv run world2 acceptance --scene simroom --evidence-root $EVID
uv run world2 docs-sync
make docs-check
make check
make e2e-cpu
```

`world2 acceptance` (`cli.py:159`; the default map is `configs/evidence/<scene>.yaml`) writes `--out` (default `out/acceptance`,
in the worktree) and the path-free copy under `docs/results/`; `world2 docs-sync` (`cli.py:251`) regenerates the
scoreboard. Evidence paths stay relative to the root: `_parse_source` (`acceptance_report.py:122`) rejects an
absolute source path, and `tests/test_acceptance_report.py:627` already asserts that no committed evidence-map path
is absolute. The regenerated files go in this commit. Before R2 is pulled the four `S3.*` gates read `pending`,
which is the expected state if Task 7 runs before R2.

**Stop rule [review 3, I10].** Diff every regenerated file. Any change outside the `S3.*` rows and the counts stops
the task: nothing is committed and the diff goes to the controller (the likely cause is S1 evidence that landed after
`4350654`; the controller then merges S1's head first).

**Commit:** `Eval: S3 gates in the register (non-binding), edit docs and glossary`. Same commit: the register,
docs/03 §2–§4, the reviewed docs/01 "Edits" subsection, the glossary, spec amendment (f), the `CLAUDE.md` line and
the regenerated reports.

### Task 8: The `set` operation (S3-R10)

**Spec:** S3-R10 (P1), after the v1.0 step exit.

**Files**
- Modify `src/world2/proxy/edit.py`.
- Modify `src/world2/render/edit.py`.
- Modify `src/world2/stages.py`: confirm the set-only path of `stage_edit` (Task 4 step 5) writes the outputs of
  ruling 27.
- Modify `tests/test_edit_program.py`, `tests/test_edit_splats.py` and `tests/test_edit_stage.py`.
- Modify `docs/01-architecture.md` (edit file ops).
- No spec amendment: amendment (g) (no edit site) landed with Task 4 [review 3, m15].
- Modify `memory/DECISIONS.md`: append "ADR-031 — `set` op in `world2.edits/1` (proposed)". It points at the Task 1
  ADR, which announced it (append-only, so no note is added under that ADR).

**Interface**

```python
class SetOp(BaseModel):  # extra="forbid"
    op: Literal["set"]
    id: int
    name: str | None = None
    cls: str | None = None
    mobility: Literal["static", "dynamic"] | None = None
    mass: float | None = None  # > 0
    color: list[float] | None = None  # 3 numbers in [0, 1]


EditOp = Annotated[MoveOp | RemoveOp | DuplicateOp | AddOp | SetOp, Field(discriminator="op")]
```

- **Fields.** At least one field must be set; otherwise `EditError("op <i> set: nothing to set")`. A set on an
  articulated object's `mobility` is an error.
- **`meta.edit.ops`** gets `{index, kind: "set", id, new_id: null, fields: [names]}`.
- **`edit_splats` [review 2, I18].** A set changes no Gaussian. The op report says `appearance: null` and
  `n_gaussians` of the ID (ruling 14). `color` changes the program field only: `"proxy"` mode ignores `obj.color`
  (`colour_for`, nested in `program_to_gaussians`, `mesh2splat.py:122`) and the photographic splat is never
  recoloured. This is documented in docs/01.
- **Stage (ruling 27).** A set-only file has no edit site: `program_after.json`, `splats_after.pt` (bit-identical
  rows), placement output and `metrics.json` with `site: null`, `clips: null`, `locality_psnr_db: null`,
  `clips_skipped_reason: "no_edit_site"`, `complete: true`; `gates.source_unchanged` measured and the other three in
  `gates.not_measured`. `world2 edit` exits 0.
- **Amendment (g)** (landed in Task 4): §5.4 "Two fixed clips per edit" (spec line 157) does not apply to a file with
  no edit site. A set-only file is the second way to reach that branch.

**Tests (written first; ceiling 0.5 s for program and splat tests; the stage test shares Task 4's 12 s)**
- `test_set_changes_only_named_fields`.
- `test_set_requires_a_field`.
- `test_set_mass_must_be_positive`.
- `test_set_unknown_field_rejected`.
- `test_set_leaves_splat_bit_identical`, including a `color` set.
- `test_set_dynamic_to_static_changes_world_bodies`: `World.from_program(after)` has one body fewer in `obj_body`.
- `test_set_only_file_writes_no_clips` (in `tests/test_edit_stage.py`): the outputs above, `complete is True`,
  `clips_skipped_reason == "no_edit_site"`, no `orbit/` or `drive/` directory, and `world2 edit` exits 0.

**Commands**

```
uv run pytest tests/test_edit_program.py tests/test_edit_splats.py tests/test_edit_stage.py -q --durations=10
make check
```

**Risk line.** `World.from_program` body counting depends on `obj_body` internals. Mitigation: count through the
public `World` API used by existing tests; if none exposes it, assert on the compiled MJCF body names instead and say
so in the report.

**Commit:** `Proxy: set operation for name, class, mobility, mass and colour`. Same commit: the docs/01
line and the ADR (amendment (g) is already in Task 4's commit).

### Task 9: The "Edits" section of the results page (S3-R11)

**Spec:** S3-R11 (P1, FR-D2), after the v1.0 step exit.

**Files**
- Modify `src/world2/eval/report.py`:
  - `STAGES` (`report.py:18`) gains `"edit"`, appended last;
  - `collect` (`:72`) [review 2, I19]: after the stage loop, when `report["stages"]["edit"]` exists, for every
    `name, entry` of its `edits`, load the per-edit `metrics.json` (the index entry's `path`, resolved under the
    artifacts directory; missing → `None` and the name listed under `report["stages"]["edit"]["missing_edits"]`) and
    store it at `report["stages"]["edit"]["edits"][name]["metrics"]`;
  - `to_markdown` (`:440`) gains `edits_section(report) -> list[str]`, inserted immediately before
    `## All metrics per stage` (`:505`). Today's order is Sources (`:474`), Scoreboard (`:482`), Planning (`:486`),
    Refiner (`:496`), All metrics (`:505`) [review 2, 24];
  - new `add_artifacts(base, root, scene, kernels, versions) -> dict` [review 3, C2]: `collect(root, scene)` (`:72`),
    then each stage it finds is added to a copy of `base["stages"]` and `base["sources"]`. A stage already in `base`
    raises `ReportMergeError` naming it. The added source's `path` is `p.relative_to(root)` as a POSIX string (never
    absolute; `collect` stores `str(p)`, `:93`). `kernel_of` (`:60`) returns `None` for a local pull, so the added
    source's `kernel` and `version` come from `kernels` / `versions` only. `generated` and every existing stage and
    source are kept as they are.
- Modify `src/world2/cli.py` `report` (`:214–246`) [review 3, C2]. `collect`'s `versions` argument has no CLI route
  today (only the eval kernel's `-o kernel_versions.<stage>=<N>`), so three options are added:
  - `--add-artifacts <root>`: valid only with `--json`; without it the command exits 2 and writes nothing;
  - `--add-kernel <key>=<user/slug>` and `--add-version <key>=<N>`, repeatable. `<key>` is an added stage
    (`edit`), whose source gets `kernel` / `version`, or `<stage>.<upstream>` (`edit.jepa_train`), which writes
    `sources.<stage>.upstream.<upstream>.{kernel, version}`; this is how the clean predictor's kernel and version
    reach the page (review 3, I9). `--add-version` is optional for any key. A key that names no added stage, or a
    value that does not parse, exits 2 and writes nothing.

  `ReportMergeError` exits 2 before anything is written. The rest of `report` is unchanged: `--out` and
  `out.with_suffix(".json")` are written last, with `--acceptance` as today.
- Modify `tests/test_validation_reporting.py` (the existing module that calls `to_markdown`).
- Modify `docs/results/README.md`: one line naming the section and the `--add-artifacts` route.

**Section content.** It is generated only from `report["stages"]["edit"]` as `collect` builds it. One row per edit:

| name | ops | locality min dB (pass) | hole | residue max | placement possible | settle m | determinism | source unchanged | not measured | critic AUROC overall [lo, hi] |
|---|---|---|---|---|---|---|---|---|---|---|

The heading is `## Edits`. With no `edit` stage it prints nothing, so existing pages are byte-unchanged.

Under the table the section prints one line per entry of `report["sources"]["edit"]["upstream"]` (re-check, C2):
`<upstream>: <kernel or "local">, version <N or "not recorded">, manifest <first 12 hex of manifest_sha256>` — the
hash from the edit stage's `inputs.<upstream>.manifest_sha256`. This is the only read outside
`report["stages"]["edit"]`. Test: a merged report with `edit.jepa_train` set shows the line; one without `upstream`
prints no such line.

**Tests (written first; ceiling 0.5 s)**
- `test_collect_embeds_per_edit_metrics` [I19]: an artifacts tree with an `edit` stage index of two edits and their
  `metrics.json` files; `collect` puts each under `stages.edit.edits.<name>.metrics`.
- `test_edits_section_from_collect`: `to_markdown(collect(...))` has `## Edits` immediately before
  `## All metrics per stage`, with two rows and the formatted values (a null residue prints `n/m`).
- `test_no_edit_stage_leaves_page_unchanged`: `to_markdown` of an existing fixture report is byte-equal to its
  output before the change.
- `test_add_artifacts_adds_edit_and_keeps_existing` [C2]: a base report with nine stages plus an artifacts root with
  an `edit` stage; the written JSON has `edit` added, and each of the nine existing `stages.<s>` and `sources.<s>` is
  byte-equal (canonical JSON) to the base.
- `test_add_artifacts_duplicate_stage_exits_2` [C2]: the root also holds `proxy`; `world2 report` exits 2 and neither
  `--out` nor its `.json` exists afterwards.
- `test_add_artifacts_requires_json` [C2]: `--add-artifacts` without `--json` exits 2 and writes nothing.
- `test_add_artifacts_keeps_acceptance_markers` [C2]: with `--acceptance`, the written page holds the
  `<!-- acceptance:start -->` / `<!-- acceptance:end -->` pair (`ACCEPTANCE = "acceptance"`, `docs_sync.py:34`;
  `_markers`, `:47`; written at `report.py:470`) and
  `docs_sync.extract_block` finds it.
- `test_add_artifacts_writes_no_absolute_path` [C2]: the added source's `path` is relative and no string added by
  the merge (the added `stages.edit` and `sources.edit`, kernels and versions included) is an absolute path or
  contains the temporary root. The base's existing `/kaggle/input/…` source paths are kept as they are, so the check
  covers what the merge adds.
- `test_add_kernel_and_version_land_in_sources` [C2]: `--add-kernel edit=… --add-version edit=1 --add-kernel
  edit.jepa_train=… --add-version edit.jepa_train=<N>` gives those values in `sources.edit`; an unknown key exits 2.
- `tests/test_docs_sync.py` stays green.

**Commands**

```
uv run pytest tests/test_validation_reporting.py tests/test_docs_sync.py -q --durations=10
make docs-check
make check
```

**Risk line.** `## All metrics per stage` prints the whole `edit` index, including the embedded per-edit metrics, and
bloats the room page. Mitigation: the All-metrics section prints the edit stage's scalars only; the per-edit detail
lives in `## Edits`. If that changes any existing page, stop and report.

**Commit:** `Eval: Edits section on the results page and report --add-artifacts`. Same commit: the
`docs/results/README.md` line and the docs/01 paragraph for the option.

**Room page (controller, own commit) [review 3, C2].** The room page is rendered from the committed
`docs/results/mipnerf360_room.json` (nine stages from the eval kernel); no eval-kernel rerun is planned. Modelled on
`make report` (`Makefile:86–88`), from the S3 worktree, with R2 pulled under the main tree's `out/`:

```
OUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/out"   # the main checkout's out/
uv run world2 report --json docs/results/mipnerf360_room.json \
  --add-artifacts $OUT/s3/r2-demo-<date>/artifacts \
  --add-kernel edit=shengruan/world2-edit-mipnerf360-room-s3demo-v1 --add-version edit=<R2 version> \
  --add-kernel edit.jepa_train=shengruan/world2-jepa-train-mipnerf360-room-clean-20261109 \
  --add-version edit.jepa_train=<version found in R2> \
  --scene mipnerf360_room --acceptance docs/results/mipnerf360_room.acceptance.json \
  --out docs/results/mipnerf360_room.md
uv run world2 docs-sync
make docs-check
make check
```

The versions are the ones recorded in the ledger (R2's push output; the manifest-hash match of R2 and R3).

### Closing step (controller): the S3-R8 threshold ADR, proposed

After R3 the controller appends "ADR-030 — S3 critic threshold (proposed)" to `memory/DECISIONS.md`. It records:
- the measured overall AUROC and each class's AUROC with their bootstrap intervals, the valid pair counts and the
  predictor kernel with its version;
- the `[estimate]` 0.70 beside them;
- the fact that accepting a threshold is the owner's decision.

No threshold is set in code. Commit: `Docs: proposed S3 critic threshold ADR with the measured AUROC`.

## Acceptance criteria map

| Criterion | Task | Where it is checked |
|---|---|---|
| S3-A1 | 1 | `test_move_changes_one_pose_only`, `test_remove_deletes_one_object`, `test_duplicate_and_add_get_max_plus_one_and_two`, `test_input_program_and_file_hash_unchanged`, the chain tests |
| S3-A2 | 1 (function), 5 (command) | `test_validation_errors_name_the_problem`, `test_bad_edit_file_exits_2_and_writes_nothing` |
| S3-A3 | 1 | `test_same_file_twice_is_byte_identical`, `test_apply_to_own_output_fails_hash_check` |
| S3-A4 | 2 | `test_moved_centres_follow_rigid_transform`, `test_untouched_and_background_bit_identical`, `test_move_of_object_without_gaussians_errors`, the chain tests |
| S3-A5 | 2 | `test_compose_shows_object_at_new_pose` (static table, dynamic box) |
| S3-A6 | 3 | `test_clean_move_locality_at_least_40db` (probe 61.52 dB), `test_dragged_background_fails_locality` (probe 30.49 dB), the residue branch tests |
| S3-A7 | 1 (report), 4 (not moved) | placement tests (including tilted and ceiling); `test_impossible_edits_are_reported_not_moved` |
| S3-A8 | 4 | `test_possible_edit_settles_and_is_deterministic` |
| S3-A9 | 4 | `make e2e-cpu` edit step (`_run_e2e_edit`) |
| S3-A10 | 5 + R1, R2 | `<main checkout>/out/s3/r2-demo-<date>/artifacts/edit/mipnerf360_room/demo/metrics.json`: outputs, `complete`, `source_unchanged`, locality pass or `worst_view`, gsplat on cuda |
| S3-A11 | 6 + R2, R3 | `<main checkout>/out/s3/r3-recompute-<date>/recomputed.json`: `a11_met`, AUROC overall and per class with intervals |
| S3-A12 | 1 (ADR), 7 | docs/01, docs/03, glossary, the format ADR, `make docs-check` |
