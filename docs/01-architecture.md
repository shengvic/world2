# 01 — Architecture and data contracts

- **Status:** accepted (v1 contracts; change them only with a schema version bump)
- **Last updated:** 2026-12-15 (the edit critic, after the review of the sixth wave: `--out` is judged against the folder that is read by asking the filesystem, an entry named `SET_ASIDE` is the mark even as a link that leads nowhere, and §6.6 corrected on the link that leads to itself and on when an unmarked folder is read); 2026-12-15 (the edit critic, after the review of the fifth wave: `edit-critic-recompute` reads `--dir` as written, the critic refuses to run in a folder that is set aside and leaves an existing `SET_ASIDE` as it is, and §6.6 corrected on what removing the mark does); 2026-12-15 (the edit critic, after the review of the fourth wave: the pairs set aside carry the file `SET_ASIDE` and are refused by it wherever they are kept, a path that names no folder is refused, a filesystem error in the check is raised); 2026-12-15 (§6.4 and the edit critic, after the review of the third wave: a finished video's last box ends at the file's last byte, a fragmented file with the three names passes, the manifest is compared on the effective settings, a critic-off rerun clears the edit folder's contents, `_superseded` is refused by any path that names it); 2026-12-15 (§6.4, §6.5 and the edit critic, after the review of the second wave: the critic's list is written empty first and names a pair before it is made, a `pending` row and `_superseded` as a root are refused by the recompute, a finished video needs `ftyp`, `mdat` and a sized `moov`, the settings a manifest is compared on, which case the spent-parent test covers); 2026-12-15 (§6.5, after the re-review of the fix wave: `accept_failed_rollouts` is checked only beside a `failed` input, what a proxy mismatch leaves, what the manifest comparison covers, a reader's tuple setting); 2026-12-15 (§6.5: the stages that read latents compare encoders by value, as `jepa_features` does on reuse); 2026-12-15 (§6.5: `accept_failed_rollouts` is a boolean and nothing else, frozen blocked-motion evaluation takes no such word, a seed source is judged by generation); 2026-12-15 (§6.5: a sharded `jepa_features` parent whose budget is spent before any child runs still checks the latents with its encoder's class); 2026-12-15 (§6.5: `jepa_plan_eval` and `blocked_motion` stop before any metric when the rollouts input was made from another proxy than theirs, and record `rollouts_proxy_verified`); 2026-12-15 (§6.4 and §6.6: the edit critic holds the rollouts manifest to the folder's generation record and binds a saved pair to its config, `pair_config_sha256`); 2026-12-14 (§6.4 and §6.5, rollout reuse round 5: what the checks are for and are not (one actor's stale reuse across runs, not another process at work in the folder), a NumPy setting runs as the value its key records, a shard child stops when its parent does, a rollouts input of a failed run is refused without `accept_failed_rollouts`, only a build-named folder counts as a leftover, a latent that arrives for a later rollout is checked before it is skipped, the two-step put on a file system without hard links, the limits a fourth review found and that stay; §6.4, rollout reuse round 4: a run given a shard by hand is an ordinary run that makes its share, a run that lacks nothing consults no seed source, a null `coverage_min_frac` is the default in every stage, a NumPy scalar in the key, the `.npz` hash by full dtype and own shape, which refusals leave everything as it was; §6.5: a features parent that recovers every latent keeps its normalization metrics; §6.4 and §6.5, rollout reuse round 4: one listing of the rollouts folder per stage, each rollout's private copy held to what that listing saw (class, digest, file list), a latent with no source record beside a recorded rollouts input must bear the name of a finished rollout, the check is made once at the start of a stage; §6.4, rollout reuse round 4: a rollout is made in a private build folder and gets its name by one rename, only finished states exist, nothing under a rollout's name is deleted or overwritten, leftover builds are counted, symbolic links stop the run; §6.5, rollout reuse round 4: the source record `world2.latent-source/2` inside the latent file, no sidecar, no latent deleted, one strict record reader on reuse and on consumption, the readers that open a latent by name, the hard-link limit; §6.4 and §6.5, rollout reuse round 3: `world2.rollout-state/2` with the rollout's name and file list, `clear` by the writer's files, one seed source per run among the run's names, finished-only counts, the checked private copy each latent is encoded from, `latents_reason`, every source record checked, the planning and blocked-motion encoding comparison, the refiner's finished-only list, limits; §6, round 3: shard summaries move with the record, a kill during the move, the lock held by shard children, `shard_child` set by the launcher only, a `metrics` or status that contradicts the file refused, what copied scalars do not prove, what the edit index compares, more readers left open; earlier that day: what a killed run can leave beside a `running` manifest, the folder lock, a shard child writes no record, the stricter `read_run_record`, the edit index checked before it is carried on; §6.4: the rollout schema list corrected to what `Rollout.save` and `render_rollout` write; the generation record in one number form, the schema id as the generator's version and its tripwire test; the per-rollout state `rollout_state.json`, `world2.rollout-state/1`, read on every reuse path and by the stages that read rollouts; §6.5: the latent write order, the multi-GPU checks, the consumers' latent check `verify_latents` and `latents_verified`, the proposed legacy policy, limits and open work); 2026-12-13 (§6: a finished manifest's `metrics_sha256`, the `_history/<NNNN>` record of the run before a rerun, `read_run_record` and `latest_metrics`; §6.5: the drive breakdown reads one finished record; §6.5, `jepa_plan_eval` asks its time budget before every episode of the headline and of each ablation, ADR-043; §6.4, the rollout generation key `rollouts/generation.json`, `world2.rollout-generation/1`, checked on every reuse path; §6.5, the latent source record `latents/<rollout_id>.source.json`, `world2.latent-source/1`); 2026-12-12 (§6.5, `jepa_plan_eval`'s top-level `replay_inputs`, `world2.replay-inputs/1`: the fps, tubelet and proxy hashes the drive breakdown replays a run with, ADR-048 C3 B); 2026-12-11 (ADR-048: §6.5.2, the register field `control_key` and the rendered control on `S4.real_reloc_position`, C2 B; §6.5, the register field `chain_key` and the declared-chain check on `S4.gpu_hours`, ADR-046; `M4.planning`: a value read under a gate exception is held to the same count, as for `missing_key`); 2026-12-10 (§6.6: the critic's `bootstrap_auroc` is called with `paired=True`; pairing is stated, never inferred from equal length); 2026-12-09 (ADR-045: §6.5, the register field `missing_key` and the gate `S4.gpu_hours`, judged only when the report's `gpu_hours.missing` is empty); 2026-12-07 (ADR-043: §6.5, the planning block's goal counts, `evaluation_status` and null rates, and strict report JSON; §6.5.2, the `reloc_real` progress file `world2.real-reloc-progress/2`, bound to its inputs; the report's `gpu_hours` chain split, the settle-move rows and the re-localisation text from the record); 2026-12-05 (S4 fix wave: §6.1, `run_colmap` clears its earlier result first and keeps every model once, `colmap_info.json` keys `best_model_index` and `sparse_folders`; §6.1, `capture-check` exits 2 on an unknown id or a missing clip; §6.5.2, the time budget, `real-reloc.progress.json`, resume and the partial record; the lens calibration range, `max_views`, the clip order and the carried-over camera height worded as measured); 2026-12-04 (S4; latest: §6, the overlap rule of `settle_mobility` holds whatever the sizes; before it, the same day: §6.3, the floor fit's thin-floor path and `diagnostics.floor_fit`; before it, 2026-12-03: `living_room` leaves `proxy.camera_height_clip` unset; before it, 2026-12-02: `run_colmap`'s mapper options `MAPPER_MAX_MODEL_OVERLAP` and `MAPPER_MAX_NUM_MODELS`, `colmap_info.json` key `mapper`, §6.1; before it, the pre-flight check `orientation` warns on a portrait clip, §6.1; before that, the lens step refuses a fit with unequal focal lengths, `focal_aspect`, §6.1; before that, the pre-flight check `soft_run` and the report key `soft_runs`, §6.1; before that, the stage `reloc_real` and `real-reloc.json`, §6.5.2; proxy metric scale from one clip, `camera_height_clip`, `diagnostics.clip_heights`)
- **Related:** `docs/00-mundo-analysis.md`, `docs/02-kaggle-orchestration.md`, `memory/DECISIONS.md` (ADR-001..015; ADR-023, ADR-024 for gate exceptions; ADR-025, ADR-026; ADR-027, ADR-028 for the own-place capture and the T4; ADR-029 for edits, ADR-030 for the critic threshold, ADR-031 for the `set` op; ADR-032, ADR-033 for the viewer; ADR-035 for the S2 blocked-motion decision), `docs/specs/S1-audited-baseline.md` (gate register and acceptance report), `CLAUDE.md`

## 1. One-paragraph summary

`world2` turns photos of one place into a persistent, editable, simulatable world. The world state
is explicit: a Gaussian splat (appearance + fine geometry) and a **scene program** (objects, poses,
sizes, physical properties, mobility). MuJoCo is the rule engine. Rendering is one Gaussian-splat
rasterization per frame. A frozen V-JEPA 2 encoder plus a small action-conditioned latent
predictor, trained on rollouts the simulator produces for free, gives planning and a plausibility
critic. A diffusion refiner is optional and gated by a T4 feasibility probe.

## 2. Pipeline

```
photos/video ─► capture: frames, pycolmap (CPU SIFT) ─► cameras.json + sparse ─► recon: gsplat MCMC ─► splats.pt/.ply
                                 │                                                        │
                                 ▼                                                        ▼
                proxy: SAM2 masks per view ─► lift to Gaussians (multi-view voting) ─► floor/wall planes, per-object OBB
                       ─► scene_program.json (Mundo-compatible geometry export) ─► GeometricRefiner (mask-IoU)
                                 │
                                 ▼
                sim: SceneProgram → MJCF → MuJoCo World; robots (menagerie Go2/G1 or built-in diff-drive);
                     occupancy grid + A*; action DSL (MoveTo/FollowPath/Drive/Push/Wait/Freeze) ─► rollout.npz
                                 │
                                 ▼
                render: one gsplat call per frame = background + transformed object Gaussians + robot Gaussians
                        ─► rgb.mp4, proxy.mp4 (flat colours), depth.npz, seg.npz   (CPU torch backend for tests)
                                 │
                                 ▼
                jepa: frozen V-JEPA 2 ViT-L (HF transformers) ─► latents ─► action-conditioned predictor
                      ─► CEM planner (goal latent) + prediction-energy critic
                refiner (optional, gated): Wan2.1-T2V-1.3B LoRA conditioned on proxy video, fp16, chunked
```

## 3. Components and packages

| Package | Responsibility | Key entry points |
|---|---|---|
| `world2.common` | paths, configs (pydantic), cameras, SE(3) with wxyz quaternions, atomic IO, `TimeBudget`, logging | `camera.Camera`, `se3.*`, `io.atomic_save`, `budget.TimeBudget` |
| `world2.capture` | frames from photos/video, COLMAP wrapper, COLMAP model ⇄ `cameras.json`, synthetic SimRoom | `colmap.run_colmap`, `sparse_model.*`, `synthetic.make_simroom` |
| `world2.recon` | `GaussianSet` IO/subset/transform/concat, dataset, SfM init, L1+SSIM losses, resumable trainer, NVS eval | `gaussians.GaussianSet`, `train.train_gsplat`, `eval.*` |
| `world2.proxy` | segmentation, mask lifting, planes, OBBs, class priors, `SceneProgram` schema, MJCF compiler, refiners, optional meshes | `program.SceneProgram`, `lift.assign_object_ids`, `compile_mjcf.compile`, `refine.GeometricRefiner` |
| `world2.sim` | MuJoCo world, robots, occupancy grid, A*, action DSL, camera paths, rollout recorder | `world.World.from_program`, `planner.astar`, `rollout.run_rollout` |
| `world2.render` | renderer backends, mesh→Gaussians, palette, one-call compositor, rollout rendering | `backend.SplatRenderer`, `compositor.compose`, `rollout_render.*` |
| `world2.jepa` | encoders, feature extraction, windows dataset, predictor, trainer, CEM planner, critic | `encoder.VideoEncoder`, `predictor.ActionConditionedPredictor`, `planner.cem_plan`, `critic.*` |
| `world2.eval` | metrics per stage, the report, the gate register and the acceptance report (S1) | `report.*`, `gates.load_register` / `evaluate_gate`, `acceptance_report.run_acceptance`, `docs_sync.sync_docs`, `check_record.build_check_record`, `dense_alignment.run_dense_alignment` |
| `world2.kaggle` | kernel bootstrap, stage runner, artifact discovery, push/status/output/promote CLI | `stages.run` (entry point `python -m world2.kaggle.stage`), `artifacts.find_input`, `cli.push` |
| `world2.cli` | typer app `world2 …` | `ingest, colmap, recon, proxy, compile-mjcf, rollouts, render, jepa-features, jepa-train, plan, eval, synth-room, e2e-cpu, acceptance, check-record, docs-sync, report, kaggle, edit, edit-pick, edit-plan, edit-critic-recompute` |

## 4. Backend protocols (CPU-testable by design, ADR-004)

Every GPU-only dependency sits behind a small protocol with a synthetic stand-in, so the whole
pipeline runs in `pytest` on a laptop CPU with no downloads.

| Protocol | Real backend (Kaggle) | Stand-in (tests, `e2e-cpu`) |
|---|---|---|
| `SplatRenderer.render(gaussians, camera, mode)` | `GsplatRenderer` — `gsplat.rasterization(..., render_mode="RGB+ED", packed=True)` | `CpuSplatRenderer` — naive torch splatting, ≤ 2 k Gaussians, ≤ 96 px |
| `Segmenter.masks(image) -> ViewMasks` | `Sam2Segmenter` — SAM 2.1 hiera-small automatic masks | `SyntheticSegmenter` — colour-id masks from SimRoom renders |
| `VideoEncoder.encode(clip[B,T,3,H,W]) -> z[B,T',N_tok,D]` | `HfVjepa2Encoder` — `facebook/vjepa2-vitl-fpc64-256`, fp16 autocast | `TinyEncoder` — random-weight tiny ViT, D = 64 |
| `PoseSource.cameras(scene) -> list[Camera]` | `ColmapPoseSource` (pycolmap) | `GroundTruthPoseSource` (SimRoom `cameras.json`) |

## 5. Coordinate conventions

- Units: metres, seconds, kilograms. World frame is **z-up**; after `proxy.planes` the floor is at
  `z = 0` and gravity is `−z`. `world_T_recon` maps the COLMAP/splat frame into this world frame.
- Cameras: OpenCV axes (x right, y down, z forward). `cameras.json` stores world→camera `R`, `t`;
  `c2w = inv([R|t])`. Pixel coordinates are 0-based with the principal point in pixels.
- Rotations: unit quaternions in **wxyz** order everywhere (gsplat, MuJoCo and our `se3` agree).
- Boxes: `size = [sx, sy, sz]` full extents; `pose.pos` is the box centre; proxy boxes are yaw-only
  rotations in v1 (full rotations are allowed by the schema).
- Images: uint8 RGB `H×W×3` on disk; float `[0,1]` tensors `3×H×W` in code.

## 6. Data contracts

All stage outputs live under `artifacts/<stage>/<scene>/…` (locally under `out/`, on Kaggle under
`/kaggle/working/artifacts`). Every stage writes `manifest.json`:

```json
{"stage": "recon", "scene": "mipnerf360_room", "commit": "<sha>", "config_sha": "<sha256>",
 "inputs": [{"stage": "frames", "scene": "mipnerf360_room", "manifest_sha": "<sha256>"}],
 "status": "done", "metrics": {"psnr": 0.0}, "started": "<iso8601>", "finished": "<iso8601>"}
```
`status` is `partial` when a `TimeBudget` stopped the stage early; the next run resumes.
`metrics` holds scalars only. A stage may also fill `diagnostics` (`StageContext.diagnostics`): lists
and nested values that `metrics` cannot hold, such as the capture stage's registration report. It is
written on success and on failure (a failed manifest's `metrics` is only `{"error": …}`), and the key
is present only when the stage filled it, so other manifests keep their shape.
Since 2026-12-13 a `done` or `partial` manifest also carries `metrics_sha256`, the `common.io.sha256_file` of
the `metrics.json` written just before it, and `metrics` copies that file's top-level scalars
(`manifest_scalars`); a `failed` or `running` manifest has no hash. A `metrics.json` can still stand beside
one: a run killed between saving `metrics.json` and its final manifest leaves its `running` manifest beside
that run's file, and some stages write `metrics.json` themselves while they run (`jepa_train`,
`refiner_train`, `refiner_eval` and `synthetic_dense_alignment` among them). Readers that go through
`read_run_record` refuse that state.
Before a run writes `running`, `Stage.run` moves the folder's earlier `manifest.json` and `metrics.json`,
then the shard summaries `shard<i>_metrics.json`, together into `_history/<NNNN>/` (from `0001`, oldest
first), through `_history/.incoming`. Nothing is overwritten or deleted. A kill during the move can leave the
folder with no manifest and the record in `_history/.incoming`; the next run makes that entry whole before it
starts. The stage's other files stay in place. One run writes a folder at a time: `Stage.run` holds an
exclusive `flock` on it, and a second run stops before it moves or writes anything. The lock belongs to the
open folder, which the run passes to each shard child, so it holds as long as the parent or any shard child
runs. On a filesystem without locks the run logs a warning and runs, children included, and one run at a time
is then the operator's to keep. A shard child is the run `_launch_shards` starts for one GPU of `rollouts` or
`jepa_features`; it alone sets `shard_child: true` in the child's config. A shard child is part of its
parent's run: it writes its part and no record, and takes no lock of its own. A run with `n_shards` > 1 and
no `shard_child` is an ordinary run, recorded and locked. `read_run_record` (`kaggle/artifacts.py`) reads one
finished record. It refuses a manifest that is not a JSON object or not `done` or `partial`, a `metrics` key
that is there and not a JSON object, a missing `metrics.json`, a `metrics_sha256` that is not 64 lowercase
hex digits, a file whose hash differs from `metrics_sha256`, a copied value that differs from the file's, a
status that contradicts the file's `complete` (a run writes `partial` exactly when `complete` is false), and a
manifest with neither the hash nor a copied scalar. A record from before the hash is tied by the scalars its
manifest copied; that does not prove the file's nested records, or the manifest's `config`, belong to the same
run. Not every reader goes through it yet (open, reviews of 2026-12-13): the results page's
`eval.report.collect` and `report --add-artifacts` (`eval.report.add_artifacts`), the capture and GPU-hour
collection in `eval/report.py`, the `eval` stage's report, the blocked-motion replay's run config and seed,
the viewer's edited-world export, and the acceptance evidence map (`configs/evidence/<scene>.yaml`), which
names a stage's `metrics.json` and reads it without the manifest beside it.
`latest_metrics` gives the newest `metrics.json` of a folder or its history, whatever its manifest reads; the
edit stage carries its index on from it only when every edit the index names still holds the `complete`,
`source_unchanged` and `gates` its entry copied, and stops otherwise, naming the index and the edit to run
again. The index records no identity of an edit's run, so an edit run again to the same values passes.

### 6.1 frames / colmap
- `frames/images/000123.jpg`, `frames/meta.json` (`source`, `fps`, `downscale`, `count`; several clips add
  `clips`, below).
- **Capture source by ID (ADR-020).** `source: {kind: video, capture: <id>}` resolves the file through
  the shared registry `sources/captures.json` under the data root named by the `SLI_DATA_ROOT`
  environment variable (`world2.capture.sli_sources`). `capture` and `path` are mutually exclusive; an
  unset or unmounted root, a capture that is not `.mp4` (raw `.insv` 360 footage is not supported), or
  a capture whose size or SHA-256 no longer matches the registry fails before any frame is written.
  When the stage finishes it appends one record to `<root>/products/world2/ingests.jsonl` (run = the
  stage manifest, outputs = the stage directory, params include `n_frames` and `registered`; status
  `failed` when either is zero; `supersedes` the earlier record for the same output directory) and
  adds `capture_id` / `ingest_id` to the manifest metrics. A record that cannot be written is logged
  and reported as `ingest_error` in the metrics; it does not fail the stage. Directory ingest skips
  `._*` AppleDouble sidecars.
- **Capture settings (S4 §6.1).** `world2.capture.settings.capture_settings` reads, once per run,
  `source.{min_sharpness, camera_model, undistort, matcher, target_frames, max_side}` and the top-level
  `min_registered_frac`, `preflight`, `preflight_thresholds`; an unknown value raises `ValueError`
  naming the key. `configs/capture.yaml`'s `source` mapping is replaced whole by a scene file, so the
  `source` keys default in code (20.0, `SIMPLE_RADIAL`, `auto`, `exhaustive`, 120, 1024). `min_sharpness`
  reaches `ingest` (video blur filter) and `camera_model` reaches `run_colmap`.
- **Registration gate (S4 §6.4).** Applies when COLMAP fits the poses: kinds `video` and `photos`
  with `pose_source: colmap` (the default). Supplied poses (`cameras_json`, `colmap_dir`) and the kinds
  `simroom`, `fetched` and `dataset` keep the earlier rule (`registered > 0` marks the registry record
  `ok`). `registered_frac` = registered ÷ ingested, where *ingested* is `ingest`'s frame stems
  (`meta["names"]`, e.g. `00000`) and *registered* is the camera names of the largest COLMAP model
  (also stems); 0 when nothing was ingested. Below `capture.min_registered_frac` (default 0.9;
  exactly 0.9 passes; nothing registered never passes) the stage fails with `CaptureRejected`. A
  run where COLMAP produces no model at all (`ColmapNoModel`) counts as `registered_frac` 0 with
  every frame unregistered. Order: ingest → COLMAP → registration report → on failure, the failed
  registry record and the rejection → (lens step, S4 §6.3) → the success registry record. The
  report goes to the manifest's `diagnostics.registration` (`registered_frac`, `n_ingested`,
  `n_registered`, `n_models`, `model_sizes` largest first, `unregistered` frame names,
  `mean_reproj_error`, `min_registered_frac`, `passed`) on failure and on success; a successful
  manifest also carries `registered_frac`, `n_models` and `mean_reproj_error` in `metrics`. With a
  capture ID the registry record's params gain `registered_frac`, `n_models`, `model_sizes`,
  `unregistered`, `mean_reproj_error`, `min_sharpness` and `camera_model`; a failed record that cannot
  be written is logged and does not mask the rejection. The message gives the fraction (two decimals),
  the threshold, the number and sizes of models, the lost stretches by frame name (`00003–00007`) and,
  in order, the suggestions `matcher: exhaustive`, a higher `target_frames`, the spare take. No
  automatic retry.
- **Mapper options.** `run_colmap` passes `pycolmap.IncrementalPipelineOptions` to
  `incremental_mapping` with `max_model_overlap` = `MAPPER_MAX_MODEL_OVERLAP` (100000; COLMAP's default
  20 stops a model once it shares 20 registered frames with the models before it) and `max_num_models`
  = `MAPPER_MAX_NUM_MODELS` (6 `[estimate]`; COLMAP's default 50); every other mapper option keeps
  COLMAP's default. Both are keyword arguments of `run_colmap`, not scene keys. With the stop lifted a
  model may grow through every frame it links to, so mapping time grows with the number of models COLMAP
  starts; that is why the number is bounded. The registration gate above still counts the largest model.
- **Pre-flight (S4 §6.2).** `world2.capture.preflight.run_preflight(source, kind, settings)` checks a
  `video` file or `photos` folder on CPU (numpy and cv2; no pycolmap) and never raises on a bad file.
  Report `preflight.json`, schema `world2.preflight/1`: `schema`, `source` (file name only), `kind`,
  `status` (`pass | warn | fail`: fail if any check fails, else warn if any warns), `seconds`,
  `checks` (in order format, projection, orientation, frame_count, sharpness, soft_run, exposure, overlap,
  parallax, loop; each `name`, `status` `pass | warn | fail | not_checked`, `value`, `threshold`, `sentence`),
  `soft_runs` and `not_checked` (moving people, mirrors, something moved mid-capture). When format fails
  (does not open, no frame decodes, or a `.insv` suffix) the other nine are `not_checked`. `soft_run`
  (warn only, no fail level): a soft stretch is a maximal run of consecutive sampled frames under
  `min_sharpness`, from the source time of its first frame to that of the next sampled frame (or the
  clip's duration when none follows); the value is the longest, in seconds; it warns above
  `warn_seconds_above` and is `not_checked` for a photo folder or a clip whose frame rate is unknown.
  `soft_runs` lists every stretch over that limit, `{clip, start_s, end_s, seconds}` (file name, times
  from the clip's own start, two decimals), by clip in the order of `paths`, then by start time; `[]` when none or not checked. Thresholds:
  `capture.preflight_thresholds` in `configs/capture.yaml` (the §6.2 table), mirrored by
  `DEFAULT_THRESHOLDS` (a test keeps them equal); a scene's partial mapping is merged over it key by
  key, and an unknown check or key raises `ValueError`. The projection comparison is inclusive
  (`|w/h − 2| ≤ 0.02 × 2`: 2 × 1.02 fails); every other comparison is strict (exactly 150 kept frames
  does not warn). `orientation` (thresholds `{}`, warn only, no fail level) reads the size of the first decoded
  full-resolution frame, after cv2's automatic rotation of a phone clip: value `[w, h]`, `warn` when taller
  than wide (portrait), else `pass` (a square frame passes); `not_checked` with value `None` for a photo folder,
  which may mix orientations. Sampling predicts `ingest`: stride `max(1, n // target_frames)` (several clips: the
  shared stride, below), Laplacian variance on the full-resolution grey frame against `min_sharpness`;
  photos count every readable image. Each sampled frame keeps its source frame index, and the clip its
  frame rate, for the soft-stretch times.
  Internal constants (module constants, not config): at most 240 decoded frames per clip (`grab()` for the
  skipped ones; when the stride gives more, 240 evenly and the kept count scaled); image checks on
  frames shrunk to 640 px on the long side; SIFT ≤ 2000 features, brute-force L2, Lowe ratio 0.75; a
  neighbour pair of kept frames links with ≥ 30 matches; feature shift = median displacement ÷
  width; a linked pair is a pure rotation when homography RANSAC inliers ≥ 0.9 × fundamental-matrix
  RANSAC inliers, both RANSAC thresholds `2.0 × width / 640` px (the plan's 1.0 left a pure turn at a
  median inlier ratio of 0.87 on mp4v frames; at 2.0 the synthetic turn reads 0.98–1.00 and the walk
  0.66–0.82, 10th–90th percentile on the plan's 320 × 240 frames, measured before the tests' fixture shrank
  to 256 × 192 and not measured again); loop = any of the first 3 kept frames links
  to any of the last 3 (`not_checked` under 6 kept frames; overlap and parallax are `not_checked` with no pair or no linked pair;
  a linked pair for which `findFundamentalMat` fits no model is left out of the parallax share, numerator
  and denominator; an error raised by SIFT, matching, RANSAC or the loop check makes the checks it
  feeds `not_checked`, with a sentence naming the error, instead of escaping); a pixel is
  clipped at grey ≤ 5 or ≥ 250 and a frame counts as clipped above `clipped_pixel_share`.
  **Command:** `world2 capture-check --scene <name> [--out out/preflight] [--configs PATH]` loads the
  capture config through `load_stage_config` (configs root default `configs/`), resolves the source
  (`world2.capture.source.resolve_capture_sources`, shared with the stage: `path`, `paths`, or a registered
  `capture` id), writes `<out>/<scene>/preflight.json`, prints the status, one line per check and one
  `soft stretch` line per entry of `soft_runs`, and exits 0 on pass or warn, 1 on fail, 2 when the kind is not `video` or `photos` or for a configuration
  or source error (none or more than one of `path`, `paths` and `capture`, `SLI_DATA_ROOT` unset, an unknown
  key or threshold, an unknown `capture` id, a `path` or one of `paths` that does not exist, clips of different
  frame sizes), each with a one-line message; a file that exists but does not open is a format fail (exit 1); it ignores
  `pose_source`. **Stage hook:** for kinds `video` and `photos` with `pose_source: colmap`, after
  source resolution and before `ingest` (so before COLMAP), the stage writes
  `artifacts/capture/<scene>/preflight.json`, puts the report in `diagnostics.preflight` and
  `preflight_status` in the metrics. `capture.preflight: enforce` (default) stops on a fail with
  `CaptureRejected` naming the failed checks, after appending a `failed` registry record when a
  capture ID was used (params `scene`, `max_side`, `target_frames`, `pose_source`, `min_sharpness`,
  `preflight_status`, `preflight_failed`); `report` records it and continues. Supplied poses
  (`cameras_json`, `colmap_dir`) run no pre-flight and record `diagnostics.preflight =
  {status: not_checked, reason}` and `preflight_status: not_checked`; `simroom`, `fetched` and
  `dataset` record nothing. Synthetic test clips (`world2.capture.synthetic_clip`, fixture values):
  SimRoom boxes ray-cast with seeded two-scale value noise (0.05 m and 0.2 m cells), field of view
  70°, eye height 1.4 m, 256 × 192 frames at 2 fps; walk loop of 160 frames on a 1.5 × 1.1 m ellipse
  looking at (0, 0, 0.8); a Gaussian-blurred copy (sigma 4); a turn on the spot of 80 frames; a
  320 × 160 noise file for the 2:1 case.
- **Several clips of one place (S4 §6.1, §6.2, §6.4).** `source: {kind: video, paths: [<a>.mp4, <b>.mp4]}`
  names the clips in walking order. `world2.capture.source.resolve_capture_sources` takes exactly one of
  `capture`, `path` and `paths` (else `ValueError`); `paths` must be a non-empty list of distinct path
  strings, kind `video` only. A `paths` source of any length, one clip included, takes the several-clip
  path; `path` and `capture` keep the single-clip path and outputs. Stage order: source resolution →
  `frames/distorted/` and `frames/images/` removed → `ingest.check_clip_sizes` (the first decoded frame of
  every clip that opens has one size, else `ValueError` listing each clip's size; a clip that does not
  open is left to pre-flight's format check) → pre-flight → `ingest.ingest_clips` → COLMAP → registration
  report → gate → lens step → success record. `ingest_clips` uses one stride for all clips,
  `ingest.frame_stride(summed frame count, target_frames)` = `max(1, total // target_frames)`, samples
  each clip from its own frame 0 with the single-clip rule (`_sample_video`, shared with `ingest`) and
  numbers the kept frames `00000…` without a gap in clip order, in one `frames/images/`. Its `meta.json`
  has `source` (the list of paths), `fps` (the first clip's), `stride`, `total_frames` (summed),
  `n_frames`, `names` and `clips`, one entry per clip: `path`, `name`, `sha256`, `total_frames`, `fps`,
  `rotation_deg` (cv2 `CAP_PROP_ORIENTATION_META`), `decoded_size` `[w, h]`, `n_frames`, `names`.
  **Pre-flight:** `run_preflight` given a sequence of clips returns the pooled report: the checks of
  `MULTI_CHECKS` (the ten, then `join`), `source` the clip names joined by `, `, and `clips`, one entry
  per clip (`name`, `duration_s`, `frames`, `sampled`, `kept`, `blurred_share`, `loop` status). Each clip
  is decoded with the shared stride. Pooling: format fails when any clip fails (value: the failed clip
  names; the ten others `not_checked`), else warns on the summed duration; projection takes the worst
  clip (value: one per clip); orientation warns when any clip warns, else passes (value: each clip's
  `[w, h]` in clip order; the sentence joins `<file name>: <sentence>` of the clips with that status);
  frame count sums the kept frames; sharpness and exposure weight each clip's share by its sampled
  frames; soft_run is measured inside each clip (a stretch never spans two clips) and takes the longest
  of any clip; overlap and parallax judge the neighbour pairs of all clips together, no
  pair spanning two clips; loop warns when any clip warns, else passes when any clip passes, else is
  `not_checked`. `join` (thresholds `{}`, never `fail`): up to `JOIN_SAMPLES` = 12 kept frames of each
  clip, evenly spaced; two clips are linked when any pair of their samples links by the loop rule
  (≥ 30 matches); it passes when every clip is reached from the first through links, else warns naming
  the clips not reached. Value `{links: [[a, b], …], unjoined: [names]}`; `not_checked` for one clip or on an analysis
  error. **Registration:** `sparse_model.image_reproj_errors` gives each registered image's mean
  reprojection error (observations with a 3D point), keyed by camera name, as
  `SparseModel.image_reproj_error` of the largest model. With `meta["clips"]` the stage passes `clips`
  and `image_reproj_error` to `registration_report`, which adds `per_clip` in clip order (`name`,
  `n_ingested`, `n_registered`, `registered_frac`, `mean_reproj_error` over the clip's registered frames
  with a value, else null); `passed` stays the overall fraction, and `rejection_message` adds one line per
  clip, `<name>: <n> of <m> frames registered`. A single source makes the earlier call, with no `per_clip`.
  COLMAP fits one shared camera for all clips. Metrics gain `n_clips`. `capture-check` prints
  `clip <name>: <duration> s, <kept> frames kept` per clip after the status line.
- **Lens (S4 §6.3; `world2.capture.lens`).** Invariant: `cameras.json` stays pinhole; distortion is
  removed from the pictures, not carried in the camera. The step runs after the registration gate and
  before the success registry record, for kinds `video` and `photos` with `pose_source: colmap`, and
  with `pose_source: colmap_dir` only when the supplied model has a distortion term (then with no gate
  and no pre-flight; its camera names must be the ingested frame stems, else `ValueError` naming both).
  Never for `dataset`, `cameras_json`, `fetched` or `simroom`. Steps: (1) `measure_lens` on COLMAP's
  `camera_model` and parameter list at the ingested frame size (the model's camera size must equal it)
  gives `max_distortion_px` = max |p − K_pinhole·cam_from_img(p)| over the border pixels and an 8 px
  interior grid (0 without pycolmap when no distortion term; fisheye models always count as distorted;
  a model that cannot be inverted over the frame raises `ValueError`), and `focal_aspect` = fy ÷ fx for
  the models with two focal lengths (`PINHOLE`, `OPENCV`, `FULL_OPENCV`, `OPENCV_FISHEYE`; null for the
  others; a focal length that is not finite or not above zero raises `ValueError`); the record goes to
  `diagnostics.lens` before the decision. (2) `decide`: first, a `focal_aspect` further than 0.10
  `[estimate]` from 1 (`lens.FOCAL_ASPECT_LIMIT`) fails in every mode, before any resampling, with
  `CaptureRejected` "the fitted lens has unequal focal lengths (fy/fx = A; …)" (A to two decimals),
  naming the model, the accepted band 0.90 to 1.10 and the way out (`capture.source.camera_model:
  RADIAL`, or loops at more than one camera height); this sentence wins when the figure is over the
  `false` limit too. Otherwise `auto` (default) undistorts above 0.5 px, `true` whenever there is a
  distortion term (a no-op otherwise), `false` fails above 1.0 px with `CaptureRejected` "lens
  distortion of N px would be ignored" (N to one decimal) plus the hint `undistort: auto`. Either
  failure comes after a `failed` registry record when a capture ID was used (registration counts,
  `max_distortion_px`, `undistorted: false` and, when not null, `focal_aspect`). (3) Undistortion: a
  pinhole camera with the same focal lengths, cropped to the valid rectangle (left = ceil of the
  largest x of the mapped left edge, right = floor of the smallest x of the mapped right edge,
  likewise top and bottom, clipped to the frame so a frame never grows); principal point = old −
  crop offset; `cv2.remap` bilinear, black outside;
  originals move to `frames/distorted/` and resampled frames take their names in `frames/images/`;
  `cameras.json` and `colmap/cameras.json` get the new `w h fx fy cx cy` with poses untouched (one
  shared camera only: distinct camera intrinsics raise `ValueError`). `colmap/sparse/` and
  `colmap_info.json` keep the fitted distorted model. `valid_area_frac` = output area ÷ source area;
  `source_used_frac` = the share of the source frame's area the output samples (the output
  rectangle's border, 4 samples per pixel, sent through the lens model, clipped to the source frame,
  shoelace area ÷ source area), which shows a strong barrel's lost outer field even when the crop
  keeps the whole output frame. When `min(valid_area_frac, source_used_frac)` is under 2/3,
  `crop_unsuitable` is set and a warning names both shares lost; it does not fail. For the video and
  photos kinds a re-run removes `frames/distorted/` and `frames/images/` right after source
  resolution, before pre-flight and ingest (neither holds resume state). Record (`diagnostics.lens`):
  `camera_model`, `params`, `focal_aspect`, `undistort`, `max_distortion_px`, `size_before` `[w, h]`,
  `undistorted`, `size_after`, `valid_area_frac`, `source_used_frac`, `crop_unsuitable` (the last four
  `null` when not resampled). Metrics gain `camera_model`, `max_distortion_px`, `undistorted` and, when
  not null, `focal_aspect`, `valid_area_frac`, `source_used_frac` and `crop_unsuitable`; the success
  registry record's params gain `max_distortion_px`, `undistorted` and, when not null,
  `valid_area_frac` and `source_used_frac`. pycolmap is imported only inside `lens._model_maps` (it
  cannot share a process with torch on macOS); tests run the real maths in a torch-free child process.
- `colmap/colmap_info.json`: `registered`, `images`, `points`, `matcher`, `maps`, `model_sizes`,
  `mean_reproj_error` (largest model, px), `camera_model` and `params` (its single camera's model and
  full COLMAP parameter list), `mapper` (`max_model_overlap`, `max_num_models`: the values the run
  used), `best_model_index` (COLMAP's index of the model with the most registered images) and
  `sparse_folders` (`{folder: COLMAP index}` for every folder under `sparse/`). Intrinsics are read per model
  through `pycolmap.Camera`'s focal length
  and principal point, so `RADIAL` and `RADIAL_FISHEYE` read correctly; the distortion terms never
  reach `cameras.json`.
- `colmap/database.db`, `colmap/sparse/<k>/{cameras,images,points3D}.bin`, `colmap/points.ply`.
  `run_colmap` first removes what an earlier run left in its folder (`database.db*`, `sparse/`,
  `cameras.json`, `points.npz`, `colmap_info.json`), then writes every model of this run once: the best in
  `sparse/0`, where readers expect it, COLMAP's model 0 in the best model's folder, every other model at its
  own index. (Before this, a re-run left the previous run's models beside its own; the 2026-12-03 runs of
  `living_room` were tidied by hand, runbook `phone-capture.md` §6.)
- **`cameras.json`** — the only pose format downstream code reads:
```json
[{"name": "000123.jpg", "w": 960, "h": 540, "fx": 700.0, "fy": 700.0, "cx": 480.0, "cy": 270.0,
  "R": [[1,0,0],[0,1,0],[0,0,1]], "t": [0.0, 0.0, 0.0]}]
```

### 6.2 recon
- `recon/splats.pt` — a dict of `GaussianSet` tensors: `means[N,3]`, `quats[N,4]` (wxyz),
  `scales_log[N,3]`, `opacities_logit[N]`, `sh0[N,1,3]`, `shN[N,K,3]`, `object_ids[N]` (int32,
  −1 = background) and `meta {sh_degree, scene_scale, world_T_colmap}`.
- `recon/splats.ply` — standard 3DGS PLY (via `gsplat.exporter.export_splats`), opens in SuperSplat.
- `recon/metrics.json` (`psnr`, `ssim`, `lpips`, `n_gaussians`, `steps`), `recon/val_renders/*.png`.

### 6.3 proxy
- `proxy/masks.npz` (one `H×W` int16 label map per segmented view, `-1` = none; `masks.json` holds
  scores/names), `proxy/object_ids.npy` (per-Gaussian object id), `proxy/renders/<view>_{photo,proxy}.png`,
  `proxy/metrics.json` (`n_objects`, `classes`, `mask_agreement{,_before,_median}`, `per_object_iou`,
  `n_views_used/total`, `timings`, `sim_sanity`).
- Scale knobs (real scenes have hundreds of views and ~10⁶ Gaussians): `max_views` segments and lifts an
  evenly spaced subset of the capture (`configs/proxy.yaml`: 120); lifting is sparse-matrix vectorised (segment
  co-occurrence = `MᵀM`, votes = `M·S`); the refiner sees the `refine_max_views` largest masks per object
  and at most `refine_max_fev` Powell evaluations. The floor is the lowest RANSAC plane (local-neighbour
  hypotheses, heights along the camera-up hint) with ≥ 25 % of the best plane's inliers and every camera
  ≥ 0.3 m above it; the best-supported plane within 0.2 m of it wins. When no RANSAC plane holds 5 % of the
  points (a floor seen thinly, e.g. under furniture, with floaters beneath it), the thin-floor path takes over:
  over a cone of 15° around the camera-up hint (1° rings, 24 azimuths) it scores each height window of width
  IQR/8 (IQR of the point heights along the hint) by its points minus every point beneath it, keeps the best
  window that lies below every camera and refines the plane by at most 4 least-squares rounds inside the
  window. It is fitted on the capture's sparse points (`points.npz`, at least 100) when the capture has them,
  because floaters of the splat sit below the floor; without them it runs on the Gaussian means and the stage
  logs a warning. It assumes the mean camera up is within about 10° of the floor normal. The RANSAC path is
  unchanged. Room estimation ignores Gaussians more than 0.3 m under the floor. SAM 2 gives no labels, so
  real-scene objects are `object_<id>` with size-based priors.
- Metric scale: COLMAP frames are not metric. With `metric_scale: camera_height` the floor-aligned
  cloud is scaled so the median camera height equals `camera_height_m` (1.5 m, hand-held capture);
  `world_T_recon` is then a similarity (`GaussianSet.transformed` / `Camera.transformed` handle it)
  and `metrics.metric_scale` records the factor (0.445 on `mipnerf360_room`). A capture of several clips
  held at different heights (S4 §5) names the clip the prior is measured on with `proxy.camera_height_clip`
  (a clip file name from the capture's `frames/meta.json`, e.g. `IMG_1622.MOV`):
  the median is then taken over that clip's cameras only (`proxy/metric_scale.py`). An unknown name, a
  capture without a clip list or a clip with no registered camera stops the stage. Unset, every camera
  counts, as before (`living_room`: both clips of its capture are at chest height, 1.40 m, the owner's figure stated on
  2026-11-24 for the first recording and carried over, not measured again). Whenever the
  capture lists clips, `diagnostics.clip_heights` in the proxy manifest gives each clip's camera count and
  median, min and max height above the floor in the scaled world frame (the cameras of the `max_views`
  subset).
  `diagnostics.floor_fit` in the proxy manifest records the fit whenever the floor is fitted: `path`
  (`candidate` or `thin_floor`), `fit_points` and `check_points` (`gaussians` or `sparse_points`),
  `n_check_points`, `inliers`, `tilt_deg` (to the camera-up hint), `band` (the window width in capture
  units; null on the RANSAC path), `below_frac` (share of the check points more than 3 % of the median
  camera height under the plane), `camera_height_median` (capture units), `camera_height_spread`
  ((p95 − p5) / median) and `warnings` (`points_below_floor` when `below_frac` exceeds 0.10 `[estimate]`,
  `cameras_below_floor`, `thin_floor_on_gaussians`).
- Room rectangle (`planes.estimate_room_layout`): the largest connected patch of floor Gaussians
  (a hallway floor beyond a doorway is a separate patch) gives the visible floor; each side is pushed
  outward to the strongest vertical plane within 2.5 m (the wall behind the sofa), else by 0.3 m;
  the ceiling is the strongest horizontal plane between 2.2 and 4.5 m, else `default_room_height`
  (2.6 m; hand-held captures rarely see the ceiling).
- Open-ground layout (`proxy.layout: open`, ADR-009, outdoor scenes such as `mipnerf360_garden`):
  `planes.estimate_open_layout` keeps the floor plane (lowest well-supported plane with every camera
  above it) and outlines the **dense** floor cells — the same density-relative patch logic as the room
  layout, so the sparse scatter of floor Gaussians under the trees and towards the horizon does not
  count — as a convex hull (`floor_outline: rect` for a rectangle). `walls` is empty, `ceiling_height`
  is `None` and `Room.layout` records the mode. The schema stays v1: `ceiling_height` was already
  optional and every consumer treats an empty wall list / missing ceiling as "nothing there" (the
  architecture mask excludes only the floor band, `scene.xml` has the floor plane only, `geometry.json`
  the floor surface only, the occupancy grid is the floor polygon ∩ the coverage mask).
- Image size: `recon.max_image_side` (1024) caps the longer side of the training images when
  `downscale` is 1.0 (`ColmapDataset` derives the downscale; garden's 1297 × 840 frames train at
  1024 × 663) and the proxy stage applies the same cap (`proxy.max_image_side`) to the images it
  segments, so SAM 2 masks and the lifting cameras match the cameras the splat was trained with.
- Post-processing (`objects.prune_objects` before refinement, `objects.settle_mobility` after):
  boxes outside the room, tiny boxes (< 0.15 m / < 1 L), wall-like and wall-hugging tall boxes are
  dropped, boxes ≥ 70 % inside a bigger box are absorbed (their masks join it); then every object
  either rests on the floor, rests on another box (bottom snapped to its top) or is fixed in place
  (`static`), and a dynamic box overlapping a neighbour by > 3 cm on every axis is fixed too,
  whatever the two sizes and whether the neighbour is fixed or dynamic (of two dynamic boxes that
  overlap, both are fixed). Counts land in `metrics.json` (`pruned`, `mobility`).
- `masks.npz` in the stage directory (or `-o masks=<path>`) is reused instead of running SAM 2 again,
  so everything after segmentation can be re-run offline on a pulled kernel output.
- **Names (ADR-015, `proxy.naming`).** SAM 2 gives no labels, so boxes leave the lift as `object_<id>`
  (`cls_source: prior`; a labelled synthetic mask gives `segmenter`). `name_objects` — a separate CPU
  stage over a finished proxy output (`scene_program.json` + `splats.pt` + `masks.npz` and the
  capture's images), or the same pass inside the proxy stage with `naming.enabled: true` — projects
  each object's Gaussians into every segmented view, takes the segment most of them land on
  (≥ `min_hit_frac` of the visible projections) as its mask there, crops the `n_views` largest masks
  (padded by `margin`) and scores the crops with HF CLIP ViT-B/32 (`world2-models`) against prompt
  templates over a fixed vocabulary (indoor furniture + garden objects + `other`,
  `proxy.naming.VOCABULARY`). The class with the highest mean probability over the views is written
  as `cls` / `name = <cls>_<id>` with `cls_source: clip` and `cls_confidence` when the probability is
  ≥ `min_confidence` (0.35) and ≥ `min_agreement` (0.5) of the views agree and it is not `other`;
  otherwise the object keeps `object_<id>` (the probability is still recorded). Mass, friction and
  mobility are left as the proxy stage set them (`apply_priors: false`), so the physics of a named
  program is the physics of the unnamed one and only the hash changes. Outputs:
  `name_objects/<scene>/scene_program.json`, `geometry.json` (Mundo `category` / `semantic_label` =
  the new class), `naming.json` (per object: views, boxes, top-3 classes, confidence, agreement,
  votes, decision) and `naming_sheet.png` (one row per object: label + crops; the spot-check sheet);
  `metrics.json` has `n_named`, `classes`, `names`. A CPU stand-in scorer (`scorer: colour`, mean crop
  colour vs a colour per noun) runs the whole path in tests on SimRoom.
- **`proxy/scene_program.json`** (schema v1):
```json
{"version": 1, "units": "m", "up": "z", "world_T_recon": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
 "room": {"layout": "room", "floor_polygon": [[0,0],[5,0],[5,4],[0,4]], "ceiling_height": 2.7,
          "walls": [{"p0": [0,0], "p1": [5,0], "height": 2.7, "thickness": 0.12}]},
 "objects": [{"id": 1, "name": "desk", "cls": "desk",
              "shape": {"type": "box", "size": [1.4, 0.7, 0.75]},
              "pose": {"pos": [2.0, 0.6, 0.375], "quat": [1, 0, 0, 0]},
              "mass": 25.0, "friction": [0.8, 0.005, 0.0001],
              "mobility": "static", "color": [0.94, 0.58, 0.43], "confidence": 0.8, "source": "lift+refine",
              "cls_source": "clip", "cls_confidence": 0.71}],
 "robots": [{"name": "go2", "model": "menagerie:unitree_go2", "pose": {"pos": [1, 1, 0.3], "quat": [1, 0, 0, 0]}}]}
```
  `room.layout ∈ {room, open}`; `ceiling_height` is optional and `walls` may be empty (open ground);
  `shape.type ∈ {box, mesh}` (`mesh` carries `visual` and `collision[]` paths);
  `mobility ∈ {static, dynamic, articulated}` (`articulated` adds `joint {type: slide|hinge, axis, range}`);
  `robots[].model ∈ {menagerie:unitree_go2, menagerie:unitree_g1, builtin:diffdrive}`;
  `cls_source ∈ {prior, segmenter, clip, manual}` and `cls_confidence` (optional) say where `cls`
  came from (ADR-015; both default so older programs load unchanged).
- `proxy/geometry.json` — the same world in Mundo's format (one record per box/surface with
  `name`, `object_id`, `part_id`, `label`, `category`, `semantic_id`, `semantic_label`, `layer`,
  `vertices`, `faces`, `color`, `opacity`; floor extruded 0.12 m; Mundo palette) for comparison.

### 6.4 sim / rollouts
- `sim/scene.xml` — deterministic MJCF compiled from the program (sha recorded in the manifest);
  `sim/occupancy.npz` (`grid` uint8, `origin[2]`, `resolution`, `inflation`).
- Rollout policy (`sim/rollout.py sample_timeline`, 2026-11-06): with probability `astar_frac`
  (0.4) the robot follows an A* path from a **uniform random start heading** (it turns onto the
  path first); otherwise it performs a **random walk** of open-loop `Drive` segments (forward runs at
  speeds in [0.2, 1] incl. occasional reversals, arcs, turns in place up to the maximum rate, stops),
  pre-simulated on the robot's inflated occupancy grid with the executor's own integrator so no step
  enters an occupied cell and the replay is bit-exact per seed. The executor is grid-checked as well
  (a blocked step keeps the position and applies the rotation). The stage logs the action
  distribution (`actions`: turning / stopped / reverse / full-speed fractions, speed histogram,
  policy counts) in `rollouts/metrics.json`. Motivation: the first 300 A*-only rollouts on
  mipnerf360_room had a non-zero angular action in 4 % of steps, so the predictor's heading
  conditioning was untrained and planning failed (docs/03 M4). **Deliberate blocked segments**
  (ADR-013, 2026-11-08): with probability `blocked_frac` (0.45) the rollout is a *press* walk whose
  `press_prob` (0.6) share of segments turns toward an obstacle (`obstacle_heading`), drives at it and keeps
  the forward command for `press_frames` (8–20) frames once the grid refuses the move, so the rollout
  records blocked steps — a forward action with the robot standing still (the renderer reads
  `robot_base`, so the frames show it). The pre-simulation mirrors the executor, the replay stays
  bit-exact, and `blocked_frac` 0 reproduces the v5 mix. The stage logs `blocked_frac` (target 10–20 %
  of frames) and `n_blocked_rollouts` in `actions`. A* rollouts no longer stand blocked: the robot turns in
  place onto the path first, the executor re-plans a `FollowPath` whose step was blocked (`n_replans` in
  `meta.json`), and path shortcuts need half a cell of clearance (`planner.segment_free`).
- `rollouts/<id>/rollout.npz` (`Rollout.save`; each field checked against it and against a SimRoom run on
  2026-12-14): `t[T]`, `obj_pose[T,n_obj,7]` (pos + wxyz), `robot_base[T,7]`, `action[T,A]` (normalised
  `v, ω, …`), `object_ids[n_obj]` (int64), **`blocked[T]`** (bool: frame k's move was refused by the grid, the pose
  stayed and only the rotation applied; absent before 2026-11-08 → read as all false). Beside it `cameras.json`
  (one camera per frame: `R`, `t`, `fx fy cx cy`, `w h`, `name`) and `meta.json` (`events`, `fps`, `camera`,
  `program_sha`, `n_blocked_steps`, `n_replans`, the stage's `index`, and the keys `sample_timeline` returns, such
  as `policy`, `start`, `yaw0` and `segments`, which depend on the policy). Until 2026-12-14 this list also named
  `robot_qpos`, `cam_K`, `cam_T`, `events` in the `.npz`, an `actions.json`, `dt` and `seed` in `meta.json`, and
  `seg` as uint8; the code writes none of those (rollout `i`'s seed is the key's `seed + i`).
- Rendered (`render_rollout`, the configured `modes`): `rgb.mp4`, `proxy.mp4` (flat palette colours; either video
  becomes a folder of PNG frames of the same name when the video writer fails or leaves no finished file, and
  the video file it left is removed, so a rollout holds one of the two, never both), `depth.npz` (fp16 `[T,H,W]`),
  `seg.npz` (int16 `[T,H,W]` object ids; the robot is `-2`), `render_meta.json {fps, w, h, n_frames, modes}`.
- `rollouts/generation.json` (2026-12-13, `world2.rollout-generation/1`, `sim/generation.py`): the generation key,
  every input that decides what rollout `rNNNNN` holds. `proxy`: `program_sha` (`SceneProgram.sha()`) and
  `splats_content_sha256` (the splat tensors and `meta`, not the `splats.pt` bytes, which `torch.save` changes on
  every save). `renderer`: the kind it resolved to (`auto` is recorded as `gsplat` or `cpu`) and its `eps2d`,
  `near`, `packed`. `settings`: `seed`, `cameras`, `modes`, `coverage_mask`, `coverage_min_frac` (only with the
  mask on; absent or null is the default 0.1, read by `occupancy.coverage_cut` in the rollouts, planning and
  blocked-motion stages alike since round 4, where planning and blocked motion stopped on a null before) and every `RolloutConfig` field but `camera` and `seed`, defaults filled in. Rollout `i` is made with
  seed `seed + i` and camera `cameras[i % len(cameras)]`, so `n_rollouts`, `shard`, `n_shards`, `n_gpus`, the time
  budget and `scene_meta` are not in the key (`OPERATIONAL_KEYS`; a test fails on a rollouts key with no
  decision). Since 2026-12-14 the key has one number form: a whole float is written as an integer, so
  `duration_s: 1` and `1.0` are one key with one digest, a NumPy scalar reads as the value it holds (round 4;
  before, building the key stopped on one with a type error), and a key with a non-finite number is refused before
  anything is written. Since round 5 the run also makes its rollouts from that plain value (`generation._plain`):
  before, the process that held the config in memory ran the NumPy number while a shard child, which reads the
  config from JSON, ran the Python one, and `np.float32(0.85)` at 10 fps gave 8 frames here and 9 there under one
  digest. A tuple and a list of equal values still differ in container type between the two (the values, and
  the rollouts, are equal). `generation_sha256` in the stage's metrics is the SHA-256 of the stored record, the digest
  every rollout's state names (next item). When a `done` or `partial` manifest names this digest,
  `StageContext.input` compares it with the canonical digest of `rollouts/generation.json` before passing
  the folder to the stage. A missing, unreadable or different record stops the reader. This catches a pull
  that brought in a new manifest and metrics together but left the previous rollout tree intact.
  Legacy manifests without the digest still use the checks below.
  The schema id is the generator's version: a change to anything that
  changes what a rollout holds and is not in the key (the MuJoCo timestep, the controller constants, the coverage
  smoothing and grid geometry, the robot geometry and camera defaults, the renderer or the video encoding) bumps
  `world2.rollout-generation/N`, and every earlier folder then reads as made from other inputs. The tripwire
  `tests/test_rollout_generation.py::test_simroom_trajectory_tripwire` holds one SimRoom rollout's poses and
  actions to committed values (absolute tolerance 1e-6) and names the bump when it fails.
  The run writes the key into its own folder before its first rollout (a sharded kernel's parent, before
  it launches the children); a folder that holds rollouts and another record, or rollouts and no record (every
  run made before 2026-12-13), is refused. Then every rollout folder there is read against the key by its state
  (next item) before anything is rendered or copied, so a refusal at that check leaves every file as it was
  (a stop found later in the run leaves the rollouts installed before it, below). Seeding
  (`_seed_rollouts`) takes as its only source the first input root, other than the run's own folder, that holds
  a non-blank rollout folder among the run's names `r00000` to `r{n_rollouts-1}`, whether or not this run has
  that rollout already (since 2026-12-14, round 3; before, the first root with a rollout the run lacked, so a
  run that had used up one root moved on to the next). That root must record the same key and hold no rollout of
  another generation, without a state, or whose files differ from its state's list, read whole before the first
  copy. Only its finished rollouts among those names that this run lacks are copied, so `n_seeded` is at most
  `n_rollouts`. A run whose own folder already holds every rollout it is to make, finished, consults no root
  and seeds nothing (round 4; before, such a rerun stopped when the first root recorded another key). A root before the source is looked at only for those names (each absent or blank there), no
  later root is looked at, and no other root is copied from. A shard child (`shard_child: true`, set by the launcher) checks the record (it never writes
  one) and its own rollouts; the parent read the whole folder before it launched them. The parent's reading and
  each child's are separate readings of the folder, and nothing holds them equal (Limits). A child stops when
  its parent does (round 5, `_launch_shards`): its whole budget is the parent's remaining working time, with no
  margin of its own, and a parent whose budget already says stop launches no child. Before, on `main` too, a
  child was given the parent's margin again beside a timeout of at least one second, and the margin's cap
  against that timeout let it start rollouts after the parent's stop, which the single-device path never did.
  A run given `shard` and
  `n_shards` by hand, with no `shard_child`, is an ordinary run (round 4; before, it was read as a child and
  stopped on a fresh folder for want of a record): it writes or checks the record, reads the whole folder,
  seeds and makes only its share `shard`, `shard + n_shards`, …, and reports `leftover_builds`; its `complete`
  and so its status `done` speak of that share, while `requested` stays `n_rollouts`. When a child dies, the
  parent makes the missing rollouts itself from the source it chose and does not seed again. A refusal names
  the rollouts and the differing fields (names, not values); no rollout is deleted or overwritten, and at the
  checks before the first copy or render none is copied. A stop found later in a run (a build that fails its
  check, a name taken meanwhile, a source rollout that changed under the copy) leaves the rollouts installed
  before it in place, each whole and finished.
  The stage's metrics add `generation_sha256` and `n_seeded` (rollouts copied from an input root). On the
  CPU renderer an unchanged config gives byte-identical rollout files before and after the key and the state
  were added (the `.npz` compared by their arrays; measured on SimRoom, 4 rollouts, 2026-12-14); each rollout
  folder adds `rollout_state.json`, and `generation.json` differs only in number form (`duration_s: 3.0` is now
  written `3`). Round 3 changes neither: against the round-2 build, 10 SimRoom rollouts in 4 configurations give
  the same 64 files (all but `rollout_state.json`) and the same 6 key digests (measured, 2026-12-14).
- `rollouts/<id>/rollout_state.json` (`world2.rollout-state/2` since 2026-12-14 round 3, `sim/generation.py`;
  since round 4 only a finished state is ever written): `schema`, `generation_sha256` (the digest of the folder's
  `generation.json`), `name` (the rollout folder's own name), `complete` (`true`) and `files`, every file of the
  rollout but the state, as a relative path with its SHA-256: an `.npz` by its arrays (names, dtypes, shapes,
  values; the zip container, stored or deflated, does not enter it; since round 4 the dtype is its full
  description and the shape the array's own, so a 0-d array and a one-element array differ, as do two record
  dtypes of one width, and an ordinary array hashes as before), any other file by its bytes. A writer,
  rendering and seed copy alike, makes the rollout in a private build folder beside the rollouts
  (`rollouts/.rNNNNN.<16 hex>.tmp`, `generation.build`), checks the build, writes the finished state into it
  (`mark`) and gives it its name with one rename (`install`). The check of a rendered build (`check_build`) asks
  for `rollout.npz`, `cameras.json`, `meta.json`, `render_meta.json` and the outputs of the configured modes, each
  an ordinary non-empty file or frame folder, with one of a video and its frame folder and not both; a seed copy
  is taken only from a finished rollout of this digest and is compared with the source's `files`. `install` reads
  the folder's `generation.json` again and stops when it no longer holds this run's digest; the rename takes a
  free name or an empty folder. When the name is held, a finished rollout of this generation there is kept and
  the build is dropped; anything else there (files with no state, another generation's or another rollout's
  state, a file, a symbolic link) raises and the build is not installed. So no unfinished rollout stands under a
  rollout's name, and no code deletes or overwrites anything under one. A writer removes only its own build. The
  build of a killed writer stays: no reader lists it, no code deletes it, and the stage counts it in its metrics
  (`leftover_builds`; since round 5 only a folder named as a build is named, `.rNNNNN.<16 hex>.tmp`, where before
  any hidden folder ending in `.tmp` counted) and logs it; the operator may delete it when no run is at work in the folder. In a folder
  with `generation.json` each rollout folder reads: gone or empty, not made yet; a finished state of this digest
  and this name whose files equal its list, finished and skipped; anything else (no state, a state that is not a
  finished `world2.rollout-state/2` one, another generation's digest, another rollout's name, files changed,
  missing or extra, a symbolic link in the rollout or in its place) stops the run (the message names the rollout
  and the files, and says to move it away or to pull each run into its own folder). Stages that read rollouts
  as their input (`_rollouts_listing`, `generation.listed_rollouts`, taken once per stage process, so a sharded stage's parent and
  each of its children take their own; `generation.finished_rollouts`
  is its list of folders; since round 3 also the refiner's
  `refiner.data.list_rollouts`) take only finished ones from a recorded folder and name the others (another
  generation, no state) in a warning; a finished rollout of the record whose files differ from its list, or that
  holds a symbolic link, stops the reader, which then reads, writes and deletes nothing. In a folder with no
  `generation.json` (made before 2026-12-13) the old rule stays, and a rollout with `rgb.mp4` or `rgb/` is read;
  such a folder that holds a state stops the reader. A rollouts input whose manifest reads `failed` is refused
  before anything is listed (round 5, `StageContext.input`; every stage that takes rollouts as an input): a
  refused or broken rerun leaves the folder with the rollouts that were there before, which are finished and of
  the record, and are not what that run was asked for (another coverage cut, say), and before round 5 the next
  stage read them and finished `done`. The message names the folder and the two ways on: run the rollouts stage
  until it finishes, or set `accept_failed_rollouts: true` in the reading stage's config, which reads the
  finished rollouts the folder holds, logs a warning and stays in that stage's manifest config. Only the boolean
  is the word (2026-12-15): beside a rollouts input that reads `failed`, any other value, a quoted `"false"`
  or `1` say, stops the stage with a `ValueError` before a rollout is read, so a manifest never records a word
  that reads no beside a failed input that was read (before, any true-ish value was taken as yes). The word is
  looked at only there: beside an input that does not read `failed` it decides nothing and its type is not
  checked. `blocked_motion` in `eval` mode takes no such word,
  because every setting there comes from the frozen profile: its rollouts stage is run until it finishes. A
  rollout a rollouts run seeds from a mounted earlier run is judged by generation, like a local resume, and not
  by that run's status: a `failed` seed source of the same generation gives its finished rollouts. Readers
  may use the finished rollouts of a `running` or `partial` run. The digest check above applies to `partial`
  runs as well as `done` ones. This changes behaviour for a chain that used to go on
  after a crashed rollouts run (proposed, ADR-052 part B; the owner rules). `jepa_features` encodes each rollout from a private copy (`generation.snapshot`, in
  the system's temporary folder) held to what the stage's listing saw: the folder's class (recorded or legacy), the
  record's digest and the files the rollout's state listed for what it reads (§6.5). The rollouts stage's `n_rollouts`, its `actions` statistics and its stop on the time
  budget count finished rollouts only. Migration: a `world2.rollout-state/1` state
  (2026-12-14, before round 3; only test folders hold one, as no rollouts run was made with it) reads as no state.
  An unfinished `world2.rollout-state/2` state (round 3's writer wrote one before the rollout's files; only
  test folders hold one) reads as not a finished state and stops the run; nothing makes it again in place.
  Rollouts written by `a387652` alone (a folder record and no state files; only test folders hold them) read as
  foreign. Why per rollout: the folder record does not vouch for the folders beside it. A pull of another run
  into the same local folder (`docs/runbooks/kaggle-run.md` §3) replaces files one by one and leaves both runs'
  rollouts, and a writer stopped after its RGB file left a rollout that the RGB rule read as finished.
  What the checks are for (round 5, after a fourth review): they stop one actor's stale reuse across runs, that
  is, a rerun, a top-up, a seed copy, a pull into a used folder or a later stage reading rollouts, latents or
  a record made from other inputs. They are not a defence against another process that changes the folder while
  a stage is at work in it: a stage checks, then reads, and between the two nothing is held. Two runs of one
  stage are kept apart by the stage's lock where the file system locks, and a Kaggle input is a read-only
  mount; on a file system that takes no lock nothing keeps them apart, and the items below say what can then
  happen.
  Limits: two writers in one folder at once are not locked out where the filesystem takes no lock. A rollout is
  then still whole and of one generation, because it arrives by one rename, but a writer of generation A that
  read the record just before a run of generation B replaced it can still install a whole rollout of A under B's
  record; B's writer then stops on it ("another generation") and readers skip it with a warning. There a second
  writer's live build is also counted as a leftover. The rename of a folder onto a free or empty name is measured
  on macOS (APFS) only; on Kaggle's working filesystem it is not measured `[verify]`. Leftover builds travel with
  a kernel's output and with a promoted dataset until someone deletes them; an empty folder inside a rollout is not listed, so one added or
  removed is not seen; any file added to a finished rollout, a Finder `.DS_Store` among them, reads as extra and
  stops the run; the state binds the files, not the programs that read them (ffmpeg's H.264 against PNG frames,
  and the MuJoCo, OpenCV, Torch and NumPy versions, are not recorded); `n_rollouts` is a minimum; one seed
  source per run. Readers that open a rollout by name rather than through `finished_rollouts` do not read its
  state: the window dataset's label fallback (`jepa/data.py`), `blocked_motion`'s calibration and named rollouts
  (`eval/blocked_motion.py`; the stage checks that the checkpoint's train and validation rollouts are finished),
  the plan evaluation's critic and held-out reads, `eval/jepa_metrics.py` and the viewer's tracks. The edit
  critic opens no rollout folder: it reads the rollouts manifest's settings and renders its own clips. Since
  2026-12-15 it holds that manifest to the folder's generation record (`rollouts_config_from_manifest`, also
  behind `edit-plan --rollouts-manifest`): a manifest whose config is not the record's settings, which is what
  a refused or interrupted rerun leaves beside the rollouts of the run before, is refused by the name of what
  differs, before the edit writes anything. A dry plan accepts a standalone manifest. When its
  `rollouts/` folder is present, a finished manifest's recorded digest must match the full generation
  key, including the proxy and renderer. The separate config comparison covers the effective rollout
  settings in the generation key above (seed, cameras, modes, the coverage mask,
  `coverage_min_frac` only with the mask on, and every `RolloutConfig` field
  but `camera` and `seed`: frame size, rate and length, field of view, settle time, the action mix with its
  blocked share) and nothing else of the manifest's config: a renderer setting, `renderer_eps2d` say, can differ
  and pass, and so can a `coverage_min_frac` given with the mask off. A config no rollout could be made from (an
  empty camera list, a seed that is no number) is the same refusal, which names the kind of error and never a
  value.
  Found by the fourth review (2026-12-14) and left as they are, none of them reachable by one actor's runs in
  turn except where said: two unlocked runs of the rollouts stage in one folder can each write the manifest, so
  the run that installed the rollouts can lose its manifest to the other's, and a manifest can read `done` over
  a folder whose record the other run replaced. A reader now stops on the digest mismatch. The build check
  (`check_build`) runs when a rollout is made, not when a finished one is resumed, seeded or read, so every
  state this round's writer wrote passed it, and a state written by an earlier round of this change (none was
  shipped, only test folders hold one) is not migrated and is trusted on its inventory alone: the review made a
  round-three rollout with a cut-off video beside its complete frames, and it was resumed, seeded, encoded from
  the short video and read verified; a finished state with an empty `files` list passes for a rollout with no
  files; in the build check a frame folder passes with any entry in it (the review's held only `.DS_Store` and
  failed later, at encoding) and a video passes when it is not empty, so one the encoder cut off passes; a
  symbolic link is refused where the writer meets it in a recorded folder (a rollout folder that is a link, a
  linked file or folder inside a rollout), and not everywhere, as the review measured: a recorded rollout whose
  state file is a link is skipped with a warning, a folder with no record whose frames are links is copied,
  encoded and read verified, a build that holds linked frames is installed and then refused by the next read,
  and an empty linked rollout in an input root counts as absent (no stage makes links); a folder with no record
  that holds an empty `r00000` is refused by the writer as a folder of rollouts with no record, where the same
  empty folder in an input root is passed over; the refiner lists only rollouts with both videos, so a rollout
  stored as PNG frames is left out there; and a features parent that recovers after its children writes the
  normalization twice (same numbers).
- Still-image and video reads and writes, along with atomic file writes, resolve parent steps before
  calling `imageio` or `tempfile`. When a symbolic link precedes `..`, the filesystem follows the link
  before stepping up to the parent. `write_image` resolves the parent directory so the destination file
  can be new. `read_image` resolves the existing path.
- `write_mp4` stages each call's video or frames in a private temporary directory beside the destination.
  It publishes only a nonempty video. For `.mp4`, `.m4v` and `.mov` it also requires whole top-level boxes with
  `ftyp`, `mdat` and `moov` among them, the last box ending at the file's last byte (ffmpeg writes the `moov`
  index last; a box of size 0, one that was never closed, is not whole, and bytes after the last whole box, the
  start of a header that was cut, are refused). Otherwise it writes the entire PNG sequence before replacing
  the folder of the same stem, then removes the previous video so readers see the frames. The fallback accepts
  an empty folder or one holding only regular numbered PNG files (at least five digits). A link or an unrelated
  entry stops the swap. Files under old staging names such as `.rgb.part.mp4`, `.rgb.part` or `.rgb.old`
  are left untouched.
  During a swap the previous folder goes into a fresh `.world2-frames-*` directory with an `owner.json`
  naming its destination, device and inode. Both recovery and marker cleanup check the identity of
  the saved directory. When names differ only by case or Unicode normalization, the writer tests the
  spellings in a private sibling directory. This works even while the target is missing. On a volume
  that distinguishes `RGB` and `rgb`, each keeps its own backups. The backup stays available until
  the previous video is gone.
  If removing the video fails, the writer withdraws the new frames and restores the previous folder if
  there was one. Success retires the marker before cleanup. Before moving an existing sequence aside,
  the writer also retires any matching markers left by an earlier interrupted cleanup. If rollback fails
  or the process stops between moves, the next PNG fallback restores a single matching backup to a
  missing destination. With several matches it leaves them all in place for manual recovery.
  The rollouts stage calls it inside a build folder, where nothing is there before. Other callers (the
  refiner's evaluation) write into their own output folder, where a second run replaces the first run's clip.
  Not covered: the check reads box headers, not frames, and imageio-ffmpeg does not report the encoder's exit
  status, so a video with its index and damaged frames passes. A fragmented file that has the three names
  passes the check as well (`ftyp`, `moov`, then `moof` and `mdat` pairs: its `moov` is written first and says
  nothing of the fragments after it), so the check does not show that such a file is complete. A file whose
  last box has the size 0 the format allows is taken as unfinished and goes to PNG. The encoder here writes
  neither form (measured 2026-12-15 on the ffmpeg that imageio-ffmpeg bundles on macOS: `ftyp`, `free` or
  `wide`, `mdat`, `moov`; Kaggle's ffmpeg `[verify]`).

### 6.5 jepa / eval
- `latents/<rollout_id>.npz {z[T',N_tok,D] fp16, action[T',A], pose[T',3], blocked[T']}`,
  `latents/norm.json`. `pose` is the world-frame robot `(x, y, yaw)` at the first frame of each tubelet
  (since 2026-11-06; the window dataset derives it from `rollouts/<id>/rollout.npz` when a features
  artifact lacks it). `blocked` (since 2026-11-08, ADR-013) is the share of the tubelet's frames whose
  move the executor refused — the label of the blocked-step head (BCE; binarised at 0.5 for metrics);
  derived from `rollout.npz` likewise when absent, all zero (`has_blocked` false, head untrained) when
  neither carries it.
- The latent's source record (round 4, 2026-12-14, `world2.latent-source/2`): the array `source_record` inside
  `latents/<rollout_id>.npz`, a JSON string (a 0-d unicode array, loaded with `allow_pickle=False`) of
  `schema`, `rollout_files` (the arrays of `rollout.npz` and the bytes of `rgb.mp4`, or of the `rgb/` frames,
  each a sha256 digest), `clip_len` and `encoder` (`kind` and `kwargs` as configured, `class` as built: `auto`
  can resolve to V-JEPA 2 or fall back to `TinyEncoder`). The latent and its record are one file, written by one
  atomic save, so neither exists without the other. The sidecar `latents/<rollout_id>.source.json`
  (`world2.latent-source/1`, 2026-12-13 to round 3) is neither written nor read: a latent with no record inside
  is legacy, whatever lies beside it. Every reader of a latent (the window dataset, `write_norm`, the cached
  blocked-motion calibration, the stage's `latent_dim`) opens its arrays by name, so the record changes none of
  the numbers they read (a test reads a latent with and without it). Each rollout is encoded from a private copy of the files it is read from
  (round 3; `generation.snapshot`, in the system's temporary folder, removed after the encode). Since round 4 the
  copy is held to the stage's one listing of the folder (`generation.Listing`: the folder's class, the record's
  digest, each finished rollout's file list). Before anything is copied the rollout must still be what the
  listing saw: an ordinary folder; in a recorded folder the record still there with the listed digest and the
  rollout's state still finished, of its own name, of that digest and with the listed files; in a legacy
  folder still no record and no state. After the copy its files must equal the listed ones. A recorded rollout
  that loses its state or its folder's record after the listing therefore stops the stage and is not read as
  legacy (before round 4 it was). The stage stops naming the rollout and the reason, no latent of it is
  written, and nothing is deleted; latents of rollouts encoded earlier in the run stay. The record is hashed from that copy and the latent encoded from it, so both
  describe one version of the files whatever happens to the rollout's folder meanwhile. No latent is ever
  deleted. With `skip_existing` (the stage's setting) a latent is put in place only where none is: one that
  arrived while its rollout was encoded is kept, the new one dropped, and the stage stops unless the record of
  the one that arrived equals its own. A latent that arrives for a rollout the run has not reached yet is
  checked against the record when the run gets to it, and is skipped only when it matches (round 5; before, it
  was skipped unread, because the folder was checked once at the start). A latent that arrives for a rollout
  the run is already past is not seen by this run; the next stage's check reads it. An overwrite (`skip_existing=False`) is one atomic replace after the
  encode, so an encode or save that fails leaves the old latent whole. When the children of a multi-GPU kernel leave
  rollouts, the parent encodes them on the encoder's device (`cpu` for the `TinyEncoder` stand-in). The stage
  stops before it writes anything when its rollouts input holds no finished rollout. The stage reuses a latent only when its record
  equals the one it would write (`jepa.features.check_latents`), and checks the whole folder before it encodes
  anything: a latent with another record, with no record inside (every features run made before 2026-12-14), of a
  rollout outside the input (training reads every `*.npz` there), or latents from two encoder classes stop the
  run with the rollouts and fields named; no latent is deleted or overwritten. On a multi-GPU kernel the parent,
  which builds no encoder, checks the folder without the class before it launches the children and again after
  them; each child checks every latent of the folder with its own encoder's class before it encodes any; when a
  child exits non-zero or rollouts are left, the parent encodes the rest itself on the single-process path, whose
  check includes the class, and a refusal there fails the stage. A parent whose budget is spent before it
  launches a child takes that path too (2026-12-15): it builds the encoder, checks the folder with the class and
  encodes nothing, as on one device. Before, such a run ended `partial`, or `done` when every rollout already
  had a latent, over latents no process had compared with this encoder's class, where the one-device run
  refused them (read from the code before the change; the test covers the `done` case). A rollouts artifact
  with no `generation.json` is still read as an input.
  Consumers (2026-12-14): `jepa_train`, `jepa_plan_eval` and `blocked_motion`, which read the latents of their
  `jepa_features` input beside a `rollouts` input, check them first (`jepa.features.verify_latents`): each
  latent's record must equal the one its rollout in that input gives, with `clip_len` and the encoder (one class)
  taken from the records, and no latent may belong to a rollout outside the input. A mismatch stops the stage
  before it reads a latent. The check is made once, at the start of the stage, on the files then there, and the
  inputs are not revalidated: the stage opens the latents and rollouts again as it works, with no lock and no
  second check, so one changed after the check is read as it then is. Every record is checked whole, not the first only, by one reader
  (`jepa.features.read_record`) on reuse in `jepa_features` and here, with the same message on both: exactly the
  four fields, the schema, `clip_len` an integer above zero (not a bool, not a float), an encoder of exactly
  `kind`, `kwargs` and `class`, and `rollout_files` naming `rollout.npz` and `rgb.mp4` (or `rgb`), each with a
  sha256 digest (round 4; round 3 took any non-empty mapping); records that name more than one `clip_len` or
  more than one encoder (compared whole) stop the stage. Encoders are compared here as `jepa_features` compares
  them on reuse, by value: `seed: 7` and `seed: 7.0` are one encoder, a boolean is never a number, and the readers'
  own encoder (the planning and blocked-motion comparison) follows the same rule (2026-12-15; until then the
  readers compared the written text, and refused a folder that `jepa_features` had topped up as one). A reader's
  own setting is read as a record would hold it, so a tuple `(4, 4)` given in code is the list `[4, 4]` the
  record keeps (2026-12-15, after the re-review; before, the two read as different and the stage wrote
  `latents_verified: false`). Each stage's metrics carry `latents_verified` and `latents_reason`. `latents_verified`
  is true only when every latent was checked against the rollouts input; otherwise it is false and `latents_reason`
  says why: no latent in the features input, no record on any latent, or no `rollouts` input. Legacy policy (proposed;
  the owner
  rules): features with no record in any latent (made before 2026-12-14) are read unverified, with a warning and
  `latents_verified: false`; beside a recorded rollouts input each such latent must still bear the name of a
  finished rollout of that input, else the stage stops before it reads one (round 4), because a latent without
  `pose` or `blocked` takes those labels from the rollout of its name (`jepa/data.py`), and an unfinished or
  other-generation rollout would supply them; beside a legacy rollouts input the old rule stays; a folder that mixes latents with and without records is refused; a stage run with
  no `rollouts` input (`jepa_train` and `jepa_plan_eval` take it as optional) reads the latents unverified
  (`false`). `jepa_plan_eval` and `blocked_motion` also encode clips of their own beside the latents: when their
  `clip_len` (`clip_len`, default 16) or encoder (`kind`, `kwargs`, `class`) differs from the records', the stage
  goes on, `latents_verified` reads false and `latents_reason` names the difference. The SimRoom configs make
  features with `clip_len` 8 and leave the plan evaluation's at the default 16, so a SimRoom plan evaluation
  that keeps the default reads false with that reason (recorded, not changed here). `blocked_motion` stops
  before any episode when the checkpoint's train and validation rollouts are not all finished rollouts of its
  input. `find_input` is unchanged: when no `done` features artifact exists it still returns a `failed` or
  `partial` one, and this check is what guards it. The edit critic also requires a finished features
  manifest because it takes its encoder configuration directly from that manifest (§6.6).
  The proxy the rollouts were made from (2026-12-15): `jepa_plan_eval` and `blocked_motion` evaluate in their
  own `proxy` input, while the rollouts, the latents and the checkpoint come from other inputs, and nothing
  else ties the two together. Before any metric each stage compares its proxy (the scene program's hash and
  the splat content digest) with the `proxy` part of the rollouts input's generation record
  (`sim.generation.made_from_proxy`). A record that names another proxy stops the stage with the fields
  named. The inputs are untouched and no metric is written; the stage's own folder ends as after any failed
  run, with a manifest that reads `failed` and the record of its run before under `_history`. The metrics
  carry `rollouts_proxy_verified` and `rollouts_proxy_reason`: true when the record names this proxy, false
  with a reason when the rollouts folder has no record (made before 2026-12-14) or, in `jepa_plan_eval` only,
  the stage has no `rollouts` input (`blocked_motion` needs one and stops without it). The renderer and the
  rollout settings are not compared, because a reader does not make the rollouts again. The checkpoint is tied to the
  proxy only through the rollouts it was trained on (it is not bound to its features, below), and the edit critic and
  the drive breakdown make no such check of their own.
  Limits: the record names the encoder's configuration and class, not its weight bytes, so other weights under
  the same model id and class pass; the record holds no digest of the latent's other arrays (the two are
  one file, but a file rewritten by hand with its record carried over passes), and
  `norm.json` is bound to nothing; a checkpoint is not bound to the features it was trained on in plan
  evaluation and blocked-motion tuning; two features children that resolve `auto` to different classes can each
  write latents before one of them refuses (the stage then fails on the parent's check, and no latent that was
  there before is changed); a latent is put in place with a hard link, which fails when a file is there, and
  where the file system takes no hard link, in two steps (round 5, `common.io.save_npz_new`): the name is taken
  with an empty file made exclusively, which fails when a file is there, and the latent is renamed over it, so
  two such writers never both write one name (before, a rename after a check, which replaced a latent that
  arrived between the two). Two limits of that path: a process killed between the steps leaves an empty file
  under the latent's name, which stops the next reader as not a latent until it is moved away, and a writer
  that does not go through this function and writes the name between the steps is replaced (whether Kaggle's
  working folder takes hard links is not checked [verify]). Open work, caches
  outside the JEPA chain that these checks do not reach: the
  refiner's latent cache (`refiner/train.py`, `refiner/eval.py`; since round 3 `refiner/data.py` lists finished
  rollouts only, through `finished_rollouts`, but its cache entries are not bound to them), the edit critic's
  pairs (`eval/edit_critic.py`), the viewer's workspace and tracks (`viewer/workspace.py`; `viewer/tracks.py`
  reads every rollout folder that has `rollout.npz`, `cameras.json` and `meta.json`, finished or not, and
  matches it by `program_sha` only), and the edit stage's `scan.json` (`stages.py`).
- `jepa/predictor.pt {state_dict, cfg, step, norm, train_cfg, pose_trained, blocked_trained}`,
  `jepa/metrics.json` (horizon curve + pose-head held-out error + blocked-head AUROC / precision /
  recall), `jepa/plan_eval.json`.
  Each planning block of the plan evaluation (`planning`, and one `planning_<name>` per ablation) counts its goals
  (2026-12-07, ADR-043): `n_requested_goals` = `n_sampled_goals` + `n_sampling_skipped_goals` (no start and goal
  with an A* path), `n_sampled_goals` = `n_completed_goals` + `n_budget_unexecuted_goals` (the time budget ended
  the loop first). `n_goals` is the completed count, the denominator of every rate; `n_skipped_goals` (older
  key) is kept and holds both kinds of skip. `evaluation_status` is `not_measurable` (no goal completed),
  `incomplete` (sampled goals left unexecuted) or `complete`; `measurable` is false only for the first, which
  also carries `not_measurable_reason` and writes every rate and mean as `null`, never 0.0 or NaN. The stage
  copies the headline block's status to `planning_status` (and `planning_not_measurable_reason`), and sets
  `complete: false` (manifest `partial`) when the budget left a sampled goal unexecuted in any block or skipped
  an ablation (`skipped_<name>`). The stage asks its budget before every episode of the headline and of each
  ablation (2026-12-13; before, only before each ablation): once it says stop no goal starts, the episode under
  way runs to its end with its executed A* baseline, and the goals left count as `n_budget_unexecuted_goals`, so a
  budget spent before the first episode leaves the headline `not_measurable` and the manifest `partial`.
  A run whose goals were all skipped at sampling ran to its end and is `done`;
  what it measured is in `planning_status`, which the results page prints beside the stage's status and the gate
  `M4.planning` reads through its count (`planning.n_goals` ≥ 20, else `pending` with the reason; a value read
  under a gate exception is held to the same count, on the exception's own evidence file).
  The stage's top-level `replay_inputs` (2026-12-12, ADR-048 C3 B; `jepa_plan_eval` only) is what the drive
  breakdown (`world2.eval.drive_breakdown`, `docs/03` §4.8) replays a run with: `{"schema":
  "world2.replay-inputs/1", "fps", "tubelet", "proxy": {"scene_program_sha256", "splats_sha256"}}`. `fps` is
  `planning_success`'s default, since `plan_protocol` passes none, `tubelet` the encoder's, and the hashes are
  `common.io.sha256_file` of the proxy's `scene_program.json` and `splats.pt` the run read; no ablation changes
  them. A run from before the key has none, and the breakdown then says what it assumed. The breakdown reads the
  run's `metrics.json` and `config` from one finished record (`read_run_record`, §6).
- `eval/report.json`, `eval/report.md` (with `capture`, `gpu_hours` and `private` since S4: "Capture, GPU-hours
  and private scenes" below; `real_reloc` when the `reloc_real` stage's file is found, §6.5.2).
  The report JSON is strict (2026-12-07): `write_report`, `world2 report` and `world2 acceptance` (both of its
  files) write with `allow_nan=False` after `common.io.finite_report`, which turns every NaN or infinite number
  into `null` and lists the JSON paths it replaced (keys and list indices joined by `.`, sorted) under the
  top-level `nonfinite_nulls`, added only when that list is not empty. `load_json` still reads an older file that
  holds bare `NaN`, and the page prints the not-available mark `—` for a non-finite number, never `nan`.
- **Gate register and acceptance report (S1, 2026-11-16).** `configs/gates.yaml` names every gate of
  `docs/03` §2 (ID, threshold, comparator, evidence source and key, binding or logged).
  `configs/evidence/<scene>.yaml` (the *evidence map*) names, per source, the file, its base
  (`repo` or the evidence root) and the kernel that produced it; a source may carry a `split`
  (`window` reads as `legacy`). `configs/gate_exceptions.yaml` holds the accepted exceptions (an
  accepted ADR and a protocol name: `shared-prefix`, `dense-profile`), `configs/attestations.yaml`
  the owner attestations (empty today). `world2 acceptance --scene <scene>` writes
  `out/acceptance/<scene>.{json,md}` (schema `world2.acceptance/1`: per gate status `pass` / `fail` /
  `pending` / `exception`, value, evidence path and SHA-256, the default value beside an exception;
  `counts`, `not_in_scope`) and a docs copy without evidence paths,
  `docs/results/<scene>.acceptance.json`. Exit codes 0 pass, 1 fail, 2 pending, 3 configuration
  error (writes nothing). `world2 docs-sync` renders the README scoreboard and the results-page gate
  blocks from the docs copies; `world2 check-record` writes `out/validation/check-record.json`
  (evidence of `M0.check_green`).
  The four S3 gates (`S3.source_unchanged`, `S3.locality_psnr`, `S3.settle_penetration`, `S3.determinism`;
  S3 (r)) are logged (`binding: false`) and read the edit-stage index at `edits.demo.gates` (source
  `edit_metrics`; the gates of the edit named `demo`, not the top-level `gates` copy of the last edit run);
  their `requires_stage: edit` puts them out of scope on a scene whose evidence map lists no `edit` stage, and an
  index without a `demo` edit or a `null` value reads as `pending`, never `pass`.

### 6.6 edits (S3, ADR-029)
- Edit file `configs/edits/<scene>/<name>.json`, schema `world2.edits/1`:
  `{schema, name, scene, base_program_sha, ops[]}`. `ops` are applied in order: `move` (`to` absolute pose
  or `by` `{dpos, dyaw_deg}`, exactly one), `remove`, `duplicate` (`to` or `by`, optional `name`), `add`
  (path-free primitive `box` only) and `set` (S3-R10, ADR-031: `id` plus at least one of `name`, `cls`,
  `mobility` static or dynamic, `mass` > 0, `color` 3 numbers in [0, 1]). A `set` changes program fields
  only and touches no Gaussian: `color` never recolours the splat (`proxy` mode ignores `obj.color`, and the
  photographic splat is never recoloured), and a `cls` set is recorded as `cls_source: "manual"`. A file of
  `set` ops alone has no edit site, so it writes no clip (S3 §5.4 (g)). Strict validation: unknown keys, a
  wrong `base_program_sha`, an unknown or removed ID, a move of an articulated object, a `set` of an
  articulated object's `mobility`, an empty `set` and a mesh `add` are errors that name the op index.
- `world2.proxy.edit.apply_edits(program, edits)` returns a new `SceneProgram` (version 1; only `meta` grows).
  New IDs are `max(input IDs, meta.edit.max_id, IDs assigned earlier in the file) + 1`, so a removed ID is
  never reused. Created objects carry `source: "edit"`.
- `meta.edit {name, edits_sha, base_program_sha, max_id, ops[{index, kind, id, new_id}] (a `set` op adds
  `fields`, the names it set),
  created{"<id>": {from, root}}, transient[]}`: `created` lists surviving new objects with their source and
  root input ID; `transient` lists IDs created and removed in the same file.
- `placement_report(program, ids)` per object: overlaps (15-axis box SAT, objects and walls), inside the
  floor polygon (the four footprint corners only, so the answer assumes a convex floor: on a concave floor a
  box whose corners are all inside can still cross a notch), below the ceiling, support (floor or a level
  object's top within 0.02 m; a tilted object is never a supporter, and a tilted edited object needs the floor)
  and `possible`.
- `world2.render.edit.edit_splats(splats, before, after) -> (splats_after, report)` works on net per-object
  geometry: it reads `after.meta.edit` (`created`, `transient`) and never replays ops. Rows keep their input
  order. A moved object's rows are rewritten in place by index under `T = after.pose · before.pose⁻¹` (a move
  undone later leaves them bit-identical); a removed object's rows are dropped; created survivors only are
  appended in ascending new-ID order (transient IDs are never materialised): with a `root`, the root's input
  rows under root-before → survivor-after (`appearance: "splat"`); without one, sampled from the box in
  `"proxy"` mode at the splat's `meta.spacing` (`appearance: "proxy"`). Untouched and background rows are taken
  by index and stay bit-identical; SH coefficients are not rotated (`sh_rotated: false`). Zero Gaussians for a
  moved, removed or root ID is an `EditError`. The report has one entry per op (`n_gaussians`, `appearance`,
  `view_dependent`, `sh_rotated`, `transient`) plus `n_before`, `n_after`, `transient`. Callers save the result
  with `save_pt`, which is authoritative (it keeps `object_ids`); a `.ply` export carries no object IDs.
- `world2.render.edit_clips` fixes the cameras of edit clips and renders view stacks. `edit_site` gives the
  centre, orbit radius (`max(1.2, 1.5 × largest half-diagonal + half the largest move)` m) and eye height
  (`top + 0.8` m, capped at `ceiling_height − 0.2`); `orbit_cameras` rings it from azimuth 0 on the eye-height
  grids `edit_camera_grids` (S3 (m): a box counts when its z range meets eye height ± `CAMERA_CLEARANCE`, site
  objects always count) and drops an eye with no free cell on its walk toward the centre or not free in both
  grids; `orbit_diagnostics` adds kept, minimum, the nearest kept eye and occluded views to `clips`;
  `drive_sites`/`primary_site` (the sites in op order),
  `site_waypoint` (the absent world's free cell in the target region nearest the site), `drive_candidates` (24
  nominal routes through the site) with `snap_endpoint`/`drive_endpoints` (endpoints snapped to cells free in
  both robot grids, within half the distance; ruling 16a), `drive_camera` (one fixed camera beside the route,
  8 tries) and `crosses` (frames inside the inflated footprint) serve the drive clip. `proxy_masks` renders the
  proxy geometry of the edited IDs (moved, removed, created and duplicate roots) through `render(..., colors=...)`
  and classifies it with `seg_from_channels`, so masks come from shapes, not labels. `renderer_kind`/`renderer_device`
  name the renderer.
- `world2.eval.edit_metrics`: `locality_psnr` is the PSNR outside the dilated (3 % of the diagonal) before ∪
  after proxy mask, per view, capped at 100 dB, `None` for a view with no pixel left; it passes at min ≥ 40 dB
  `[estimate]`. `hole_fraction` is the share of the before mask whose after alpha is below 0.5 (`None` for an
  add only). `residue_ratio` is the opacity mass strictly inside each old box shrunk by 10 %, after ÷ before,
  `{per_id, max, measurable, warn, threshold}`, with `null` ratios when nothing was inside. `order_check_psnr_db`
  compares a render with one where an object's rows are moved last: the renderer's order dependence among depth
  ties, a diagnostic. `CpuSplatRenderer` sorts by camera depth with a stable sort, so tied Gaussians composite in
  row order and an edit cannot reorder untouched ones.
- The `edit` stage (`configs/edit.yaml`, `edits=<path>`) reads the proxy program and `splats.pt` through
  `find_input`, hashes both before and after the run (`source_unchanged`) and writes, under
  `artifacts/edit/<scene>/<edits.name>/`: `edits.json`, `program_before.json`, `program_after.json`,
  `splats_after.pt` (authoritative, keeps `object_ids`), `splats_after.ply` (no object IDs), `scene.xml`,
  `orbit/{before,after}/` (`rgb.mp4`, `seg.npz`, `alpha.npz`, `cameras.json`, a static `rollout.npz`),
  `drive/{before,after}/` (`rgb.mp4`, `seg.npz`, `cameras.json`, `rollout.npz`, one shared fixed camera),
  `compare.mp4` (before | after) and `metrics.json` (`world2.edit-metrics/1`), which is written last, so its
  presence means every other output was already on disk (with the critic on it is also written once before the
  critic, `critic: null` and `critic_pending` in `incomplete_reason`, then again after it). The orbit centre
  comes from the moved, removed and
  created IDs, never from duplicate sources. The drive camera stands at the orbit radius beside the route,
  tried at ±90°, ±112.5°, ±67.5° and ±135° from the route direction, and its eye (as `cameras.json` gives it
  back) must be free in both camera grids at its eye height (site objects always counted); this re-check of the
  saved eye is what makes a stored camera
  usable. For each site (ruling 16a) the absent world (`after` for a move or remove, `before` for an add or
  duplicate) drives `start → waypoint → goal` and the other world replans `start → goal`. The drive is the first
  (site, candidate) pair, sites in op order, that passes routes, camera and the executed crossing (ruling 16b);
  `drive` records the chosen pair's `site_id`, `site_kind`, `waypoint`, endpoints and both routes, and
  `sites_skipped` lists each site passed over as `{id, kind, reason}` with the furthest step it reached
  (`unreachable`, `no_route`, `no_camera`, `missed`). With no pair the stage reason is the furthest step of any
  site. A file without an edit site (`primary_site` is `None`) writes no clip and needs only the program, splat
  and placement outputs (`clips_skipped_reason: "no_edit_site"`). Missing outputs and run-time reasons
  (`orbit_too_few_views`, `drive_site_unreachable`, `drive_no_route`, `drive_no_camera`, `drive_missed_site`,
  `time_budget`) make the edit `complete: false`; its `gates` block holds
  `source_unchanged`, `locality_psnr_min_db`, `settle_penetration_m`, `determinism` and the sorted
  `not_measured`. The stage `metrics.json` is an index (`world2.edit-index/1`) merged across runs: one entry
  per edit name (`complete`, `source_unchanged`, `gates`, `path`), `n_edits`, `edit_names`, `last_edit`, the
  upstream `inputs` and the last edit's `gates`, with `gates_of` naming the edit they copy. `last_run`
  (`edit:<name>` or `scan`) names the run that the top-level `complete`, `renderer`, `device` and `inputs`
  describe; a scan leaves `gates` and `gates_of` as they were. The register reads `edits.demo.gates`, never
  the top-level copy.
- `world2 edit --scene S (--edits PATH | --scan)` runs the stage locally (Kaggle: `configs/kaggle/edit.yaml`,
  `upstream: [proxy]`, `-o renderer=gsplat` passed explicitly; with the critic on the push names
  `--upstream proxy,rollouts,jepa_features,jepa_train`, as the room `-s3demo-v2` kernel does). Before `stages.run`
  it finds the proxy program with `find_input`, loads the edit file and applies it dry; a flag misuse, a missing
  proxy or a bad file exits 2 and leaves `artifacts/edit/` uncreated. A raise or `complete: false` exits 1;
  otherwise 0. It prints the edit directory, `renderer`/`device`, the four gate values and `not_measured`.
  **Scan mode** (`scan=true`) visits
  every object ID in ascending order: it stops with `time_budget` when the budget says stop or the time left is
  below the longest object time so far; an object with no Gaussians is skipped (`no_gaussians`, never passed to
  `edit_splats`); every other object gets a trial `remove`, `scan_views` orbit views at `scan_w × scan_h`,
  `locality_psnr` and `residue_ratio`, and a placement search for a move target over at most `scan_candidates`
  (64: rings 0.5, 0.75, 1.0, 1.25 m × 16 angles) that stops at the first placement-clean candidate. An object is
  evaluable with at least one Gaussian and one non-`None` view (`no_views` otherwise). It writes
  `artifacts/edit/<scene>/scan.json` (rows with `locality_min_db`, `residue`, `evaluable`, `reason`,
  `move_target`, `candidates_searched`; `ranked` by locality desc then residue asc with null last; `n_evaluable`,
  `n_pass` at 40 dB, `pass_rate` (`null` and `scan_no_evaluable` when nothing is evaluable), `demo_ready` (two
  evaluable objects and a move target for the top one), `missing`/`zero_gaussians`, `skipped`,
  `order_check_psnr_db` for the top object, `complete`, `renderer`, `device`) and no per-edit directory. The
  index keeps one status per mode: the scan summary goes under `scan`, `edits` is carried byte-unchanged (`{}`
  when fresh), and the returned top-level `complete` is the scan's own, so a failed scan is `partial` even after
  a complete demo. `world2 edit-pick --scan … --program … --scene … --out configs/edits/<scene>/demo.json`
  (`world2.eval.edit_pick`) writes the demo file against the program's own hash: it walks pairs of ranked
  objects (move rank `i` to its `move_target`, remove rank `j`, `i ≠ j`) in `(i + j, i)` order and takes the
  first whose whole file passes the dry plan, cheap checks first, at most `MAX_DRY_PLANS` full plans (S3 (o)); it
  prints each rejected pair, exits 1 and writes nothing when the scan is not demo-ready or no pair passes, and
  prints the pass count when fewer than two objects pass 40 dB (the owner may veto).
- Edit planning (S3 (m)–(p), `world2.eval.edit_plan`) is one path without a renderer: apply, settle, orbit
  cameras, the drive plan and, for the critic, the pair programs and their drive plans. `stage_edit`,
  `_edit_critic`, `eval/edit_e2e.py`, `edit-pick` and `edit-plan` all call it. For the builtin robot the drive
  planning grid (`drive_grids`) leaves out boxes whose bottom is above `builtin_body_top` + `BODY_CLEARANCE_M`,
  the rollout gets the planner's grid and MuJoCo still simulates every box; another robot model keeps
  `robot_grid`. Critic follow clips plan on that body grid OR the camera grid at `FOLLOW_UP_M`, which the follow
  camera reads. The grid functions' defaults (used by the rollout stage) are unchanged.
  `world2 edit-plan --program … --edits … --scene … --out J [--critic --ranked R] [-o k=v …]` writes
  `world2.edit-plan/1` (hashes, `orbit`, `drive`, with `--critic` objects, `not_placeable`, per-class tries,
  valid and reasons, `n_valid`, `min_valid` and the render-only checks `not_included`); exit 0 pass, 1 a part
  fails, 2 bad input.
- Critic pairs (S3 §5.6, `world2.eval.edit_critic`; `critic_enabled: true`, off by default) run in the edit
  stage on the unedited program and write `<edits.name>/critic/<index:02d>/`: `possible/` and `impossible/`
  (each `rollout.npz`, `cameras.json`, `rgb.mp4`, `latents.npz`) and `pair.json`, written last (`pair_id`,
  `index`, `slot`, `object_id`, `seed`, `cls`, `valid`, `reason`, `e_possible`, `e_impossible`, `s`,
  `window_frames`, `crossing_frames`, per-side `sim_program_sha`, `render_program_sha` and `clip_sha256`, plus
  `predictor_sha256` and `encoder_config_sha256`, and since 2026-12-15 `pair_config_sha256`: the pair clips'
  rollout config, the settle time and gate, the clip length and the unedited program's hash).
  `critic/energies.json` holds one row per try. The stage refuses to replace an edit folder that is a
  symbolic link. With the critic enabled it also refuses links at `critic/`, `critic/_superseded/` and
  the numbered archive directories before clearing any edit output. Direct critic runs perform the
  same checks before resetting the listing. Each move checks both archive directories again before
  writing a marker. When a critic-enabled edit replaces an earlier edit, it
  writes an empty list and clears the previous `objects.json`. If the budget runs out before the critic
  starts or the edit has no site, the list stays empty. Cleanup keeps the actual critic directory
  by filesystem identity, so the pair folders and archives survive a change in capitalization on
  case-insensitive volumes. Separate directories and symlinks to the cache are cleared as usual.
  The critic itself starts with the same reset and names a pair in the list (a row with `pending: true`) before
  it makes or reuses the pair, so a run killed between a pair's record and its row leaves the pair named
  (2026-12-15). A rerun reuses a record only when its `index`, `pair_id`, the predictor and encoder-config
  SHAs, `pair_config_sha256` and every clip file's SHA on disk match. For a valid pair, both sides must
  also have a finite energy and a readable `latents.npz` for CPU recomputation. The `z` and `action`
  arrays must have the predictor's token count and feature dimensions, equal step counts and enough
  steps for the selected window. Every value must be finite in float32, including steps outside
  that window. The critic checks the saved arrays on resume without scoring a healthy pair again.
  A record without `pair_config_sha256` matches no run. The hash omits the splat content and renderer.
  A mismatch, unusable scoring input or unfinished try causes the critic to rebuild only that pair.
  Before rebuilding a finished pair (a folder with a `pair.json`), the critic moves it whole to
  `critic/_superseded/<n>/<index>` using the first free number `n`. This preserves the earlier record
  if the replacement fails. The stage and recomputation ignore the archived pairs. The archive grows
  with each changed rerun and travels with the output until the owner clears it. A rerun with the
  critic off clears all contents of the edit folder, including `critic/` and its archive. An unfinished
  try (no `pair.json`) is removed. The edit's `metrics.json` `critic` holds counts per class, `a11_met` (at
  least 20 *distinct* valid pairs)
  and `bootstrap_auroc` (`world2.jepa.critic`, impossible positive) overall and per class, with `threshold: null`.
  The interval is paired (`paired=True`): a resample draws pairs, and a pair's two energies go together; unpaired
  lists, equal in length or not, are resampled each on its own, and `paired=True` refuses lists of unequal length.
  `n_pairs_valid`, `valid_per_class` and `auroc` cover every valid pair; `n_pairs_distinct`, `distinct_per_class`
  and `auroc_distinct` cover the distinct ones (two valid rows with equal `clip_sha256` are one pair; the first in
  row order is kept; a row without `clip_sha256` is distinct). The recompute reads the pairs that the run's
  `energies.json` names, in its row order (ascending `index`), so the seeded bootstrap interval reproduces the
  run's and a pair folder left by an earlier run with other settings is not counted. A listed pair whose
  `pair.json` is missing, or differs from its row in `index`, `pair_id`, `pair_config_sha256`, `predictor_sha256`,
  `encoder_config_sha256` or `clip_sha256`, is a mismatch and is not scored. Repeated indices and repeated
  pair IDs are mismatches too. The reader skips the repeated row so it cannot change AUROC. A row that reads `pending`
  is a mismatch too: the run stopped while it made that pair, and running the critic again finishes it.
  `_superseded`, or a numbered folder in it, given as the folder to read is refused (exit 2): it holds pairs
  set aside, not a run. It is known by two signs, and either is enough. The first is the file `SET_ASIDE`, which
  the critic writes in `_superseded` and in the numbered folder before it moves a pair in; the file goes with
  the folder, so one that was moved, copied or reached through a link under another name is refused too, and any entry
  of that name is the mark, a link that leads nowhere included. The second sign is the actual location.
  The reader compares directories by filesystem identity. It resolves a final link, `.` or `..` strictly and
  lets the filesystem follow any intermediate links and parent steps as written.
  The second sign alone does not follow a folder that was moved or
  renamed; a link to a folder still in its place is resolved and refused. So a folder whose `SET_ASIDE` was removed by
  hand is still refused while it is in its place, also under another number in the same `_superseded`, and is read
  only once neither sign is left (moved out of `_superseded`, or given a name there that is no number); one pair
  folder copied out of the set is read. A path that names no folder is refused (exit 2), not read as a run of no pair,
  and the command reads `--dir` as it is written: a spelling with a missing name before a `..` is refused, not
  resolved onto the folder beside it. `--out` is refused (exit 2) when it exists or would be made inside the folder
  that is read, and that is asked of the filesystem, not of the spelling: the nearest folder of `--out` that is there,
  and each folder above it, is compared with `--dir` as the reader opens it, so another capitalisation of the folder
  or a link into it is known. A path that has to pass through a link that leads to itself, a check that cannot be
  made, and an `--out` that cannot be written end with exit 2. A filesystem error in these checks, other than "not
  there", is raised (exit 2) and never read as "not set aside". A folder of another name under a `_superseded` (a
  copied run) is read. The critic itself refuses to run in a folder that is set aside by either sign, before it writes
  anything (a copy of a numbered folder used as a new `critic/` would give a run the recompute refuses), and it leaves
  a `SET_ASIDE` that is already there as it is. The writer reserves `_superseded` and its numbered children
  before creating a new output folder, including case variants. It refuses an absent component before
  `..` that would change which folder it checks. An empty folder reads as a run of no pair. A folder with no
  `energies.json` is scanned in ascending `index` order, using the numeric folder name when a record lacks
  an index. The same duplicate checks apply. For an index shared by several records, the reader prefers
  the folder named for that index.
  `world2 edit-critic-recompute --dir … --predictor … --out NEW` re-scores the saved latents on CPU, exits 1 on
  any such mismatch or any energy off by more than 1e-4 (and writes nothing), and otherwise writes
  `NEW/recomputed.json`. An unusable latent file or a non-finite energy in a valid listing row, pair
  record or local prediction stops the command with exit 2 before it creates `NEW`. A new run checks
  each prediction before writing `pair.json`. If scoring fails, the try stays pending.
  A rerun of the stage with the critic on keeps `<edits.name>/critic/` (every other entry of the edit folder is
  removed) and checks the three upstreams and `critic_ranked` before replacing the edit. It requires a `done`
  or `partial` features manifest. Each recorded latent must agree with the manifest's encoder kind, arguments
  and clip length. The classes must agree across records and with the manifest's encoder class when available.
  The stage accepts legacy features without records, but refuses a mix of legacy and recorded latents.
  It checks the class it actually loads before making or reusing any pair. The pair objects come from
  `critic_ranked` (config key, default `null`, repo-relative): the sidecar `<edit stem>.ranked.json` that
  `world2 edit-pick` writes beside the edit file (`schema: world2.edit-ranked/1`, `scene`, `scan_sha256`,
  `program_sha`, the full `ranked` list; rejected on another schema or program); else the stage folder's
  `scan.json`; else every object with `critic_min_gaussians` Gaussians. `critic` records `objects_source`
  (`ranked_file`, `scan` or `fallback`), `objects` and, for `ranked_file`, `scan_sha256`. Only placeable IDs
  are kept (the first 8 in ranked order; S3 (p)), the others listed in `not_placeable`; `critic_objects_ids`
  (default `null`) names them explicitly (`objects_source: "config"`). Try `k` of slot `s` takes object
  `(s + k) mod len(objects)`.
- **On the results page (S3-R11).** `world2.eval.report.STAGES` ends with `edit`; `collect` embeds each edit's own
  `metrics.json` at `stages.edit.edits.<name>.metrics` (a missing file gives `null` and the name in
  `stages.edit.missing_edits`), and `to_markdown` prints `## Edits` just before `## All metrics per stage`: one row
  per edit (ops, locality minimum with the file's own pass/fail, hole fraction, residue maximum, placement,
  settle penetration, determinism, source unchanged, the gates not measured, critic AUROC overall), `n/m` for a
  null value, a line per edit whose critic has `n_pairs_distinct`, and a line per upstream named in
  `sources.edit.upstream` with the first 12 hex of its `inputs.<upstream>.manifest_sha256`. All metrics prints only
  the edit index's own scalars. A report without an `edit` stage renders as before. The eval kernel does not mount
  the edit kernel, so `world2 report --json <report.json> --add-artifacts <root> --scene … --out …
  [--add-kernel <key>=<user/slug>] [--add-version <key>=<N>]` adds the stages found under `<root>`
  (`<stage>/<scene>/metrics.json`) to the report: `<key>` is an added stage or `<stage>.<upstream>` (written to
  `sources.<stage>.upstream.<upstream>`). The added source has the keys `collect` gives one, with `path` relative to
  `<root>` and `status`, `commit` and `finished` from the stage's manifest (`null` when absent). An added stage is
  marked in the JSON (`sources.<stage>.added_by: "report --add-artifacts"`) and on the page (named as added in the
  status line, `<stage> (added)` in Sources). A root with no stage, a stage already in the report, a key naming no
  added stage, a value that does not parse, or `--add-artifacts` without `--json` exits 2 before anything is
  written. The room evidence map declares `edit`, so `M6.report_regenerated` reads the
  page's `sources.edit` once the page is rebuilt this way.
- **Capture, GPU-hours and private scenes (S4 §6.5, 2026-11-26).** `collect` adds three keys. `capture`
  (`collect_capture`, only when a `capture` manifest is found): `source` ("own clip", "own clips (N)", "own photos",
  "registered clip <ID>"; never a file path), `kind`, `device` (the scene file's free text, or `null`), `n_clips`,
  `camera_model`, `max_distortion_px`, `undistorted`, `valid_area_frac`, `registered_frac`, read from the manifest's
  `config.source` and `metrics`. `gpu_hours` (`gpu_hours`, always): `per_stage` (hours per stage, 4 places),
  `total` (the sum of the unrounded hours, 4 places), `not_found` and `rule`; the stages are those whose
  `configs/kaggle/<stage>.yaml` names an accelerator, less `smoke`, `fetch_data`, `fetch_models` and
  `synthetic_dense_alignment`, and the hours are the manifest's `metrics.seconds` / 3600 (stage time inside the
  kernel from its last session, not Kaggle's billed quota); a stage whose manifest or `metrics.seconds` is not found
  is listed in `not_found`, not counted. `not_found` is split by the scene's declared chain (2026-12-07): `chain` is
  the `stages:` list of `configs/evidence/<scene>.yaml` and `chain_source` that path; `outside_chain` holds the
  stages of `not_found` the chain does not declare and `missing` those it declares (a manifest not found, so the
  total is a lower bound). Without an evidence map for the scene, `chain`, `chain_source`, `outside_chain` and
  `missing` are `null` and the page prints the single not-found list as before. The gate `S4.gpu_hours` reads `total` and is judged only on a complete sum (2026-12-09, ADR-045): its register entry names the list with `missing_key: gpu_hours.missing`; an empty list is judged against the threshold, a list that names a stage is `pending` ("incomplete sum: no manifest with metrics.seconds for …"), and a `null` list is `pending` ("no declared chain"). For a report without the key (made before the split) the acceptance step makes the split itself from `not_found` and the map's `stages`. A value read under a gate exception is held to the same condition, on the exception's own evidence file. Since ADR-048 (2026-12-11, building ADR-046) the entry also names the chain the list was made against, `chain_key: gpu_hours.chain` (a register field allowed only beside `missing_key`, without a wildcard): when the report holds a list there, the acceptance step compares it with the `stages` of the evidence map it judges with, as sets, and a stage in only one of the two is `pending` ("declared chain changed since the report: in the map only: …; in the report only: … (gpu_hours.chain, from <chain_source>)"), before the list's own reason; a null or an absent chain compares nothing. The gate's block in the acceptance report then carries `missing` (`key`, `value`, `read_from`, and `chain` with `key` and `value` when a chain was read); a gate without `missing_key` has no such block. `private: true` only when the scene file's top-level `private` is true
  (`stage_eval` reads `scene_meta.private`; `world2 report` reads `configs/scene/<scene>.yaml`). `to_markdown` prints
  `## Capture` (source, device "as stated in the scene file", lens, registered share) and `## GPU-hours` (a row per
  counted stage, the total, the stages not found (with a chain: "Not part of this scene's chain (not counted)" and
  "Declared for this scene, manifest not found (not counted, the total is a lower bound)") and one sentence of
  limits; absent when no stage is counted) after
  Sources. With `private` (the argument or `report["private"]`) the page has no `![`, no image or video file name
  (metric rows naming one are left out) and no link to the page of images, and says so in one sentence; every
  number and table stays. A report with none of the three keys, or with no stage counted, renders as before.

### 6.5.1 blocked_motion (S2)
The stage `blocked_motion` (`world2.stages.stage_blocked_motion`, config `configs/blocked_motion.yaml`, kernel
config `configs/kaggle/blocked_motion.yaml`, T4) runs the closed-loop planning eval of `jepa_plan_eval` in several
**arms** on one shared episode list and adds a counterfactual probe of the blocked-step head. It reads `proxy`,
`rollouts`, `jepa_features` and `jepa_train` through `find_input`.
- **Arms** (`eval.blocked_motion.ARMS`): `head` (`cem.blocked_weight` 2.0, `blocked_correction: head`, today's
  default), `nohead` (0, `none`), `posterior` (0, `posterior`: fix B) and `costonly` (2.0, `none`). The stage draws
  the episodes once and every arm runs that list (`check_pairing`).
- **Counterfactual probe** (`probe` block of the stage config): at every planner step the head scores a panel of
  14 normalised actions `[v, w]` (forward, turn in place, reverse at the back-off speed) from the current context,
  and the executor's occupancy grid labels each one with the share of its frames that would be blocked. Classes by
  `v`: forward, turn, reverse.
- **Modes.** `mode: tune` runs fix D (`backoff_coverage`: is the back-off speed inside the training range of
  reverse frames) and fix B (`calibrate_posterior`: the posterior margin with the best F1 on the validation
  rollouts), then the requested arms on the seed-`seed` tuning episodes. `mode: eval` reads every setting from the
  frozen profile `configs/validation/blocked-motion-eval.yaml` (schema `world2.blocked_profile/1`); it refuses an
  unfrozen profile, another scene and any launch override but `mode` and `budget_s`, checks the inputs' identity
  (`verify_identity`), redraws the tuning episodes and checks their hash, and draws evaluation episodes that repeat
  no tuning `(start, goal)` (`check_disjoint`). Fix B and fix D are not re-run in eval mode.
- **Artifacts** under `artifacts/blocked_motion/<scene>/`, each written atomically: `trace.npz` (per arm and goal:
  success, drift, executed-A* success, `n_est_blocked`, seconds, and per step the probe's head probabilities
  `probe_p` and blocked fractions `probe_blocked_frac`), `grid.npz` (the planning occupancy grid: `occupied`,
  `origin`, `resolution`), `tuning_episodes.json`, `evaluation_episodes.json` (eval mode), `eval_result.json`
  (schema `world2.blocked-eval-result/1`: arm table, probe by class with support and bootstrap intervals, fix B /
  fix D, `config_sha256`, timing) and `artifact_hashes.json` (sha256 of the others), plus `metrics.json` and
  `manifest.json`. An arm cut short by the budget is `complete: false` and the manifest `partial`. In eval mode the
  manifest also has a `profile` block (path, sha256, seed, `n_goals`, arms, retire candidate, posterior margin,
  back-off speed, resolved config) beside the launched `config`; `write_manifest(extra=…)` adds such blocks from
  `StageContext.manifest_extra` and never replaces a standard key.
- **Local commands** (`python -m world2.eval.blocked_motion …`, CPU, no network):
  - `replay-check`: redraws the episodes of a recorded `jepa_plan_eval` run and checks them against its trace
    (`--seed` defaults to the run's manifest seed).
  - `freeze`: fills the frozen evaluation profile from a hash-checked tuning pull.
  - `print-push-args --src-version <n>`: prints the `world2 kaggle push` arguments of the eval launch.
  - `decide --pull <eval pull> --dest <dir>`: checks the pull against `artifact_hashes.json`, recomputes the arm
    table and the probe from `trace.npz`, applies the S2 §6.6 rule and writes `blocked-decision.json` (schema
    `world2.blocked-decision/1`; `exit` keep / retire / open with `closed` true / false / null, the key that
    `M4.blocked_motion` reads); exits 2 when `--dest` exists.
  - `print-retire-patch`: prints the `jepa_plan_eval` keys that install the frozen retire candidate.
  - `ledger push | settle | show`: charges each launch against the 4.0 h session-wall ceiling (`out/s2/ledger/`)
    and refuses a push that would exceed it.
  - The CLI, the arms, the profile and `freeze` live in `eval.blocked_motion`; the decision (`decide`,
    `paired_differences`, `decide_pull`, `DECISION_LIMITS`) in `eval.blocked_decision` and the ledger
    (`ledger_push`, `ledger_settle`, `ledger_table`) in `eval.blocked_ledger`, both still importable from
    `eval.blocked_motion`.
- Pulls and decisions live under `out/s2/<kernel-slug>-v<N>[-decision]/` (never committed). The room result is in
  `docs/03` §4.5.1 (ADR-035).

### 6.5.2 reloc_real (S4 §6.7)
The stage `reloc_real` (`world2.stages.stage_reloc_real`, config `configs/reloc_real.yaml`, kernel config
`configs/kaggle/reloc_real.yaml`, T4 with the gsplat stack, upstream `proxy`; the capture comes as the scene's
capture dataset) asks whether a search against the splat finds where a real photo it was not trained on was taken.
It reads `capture` and `proxy` through `find_input` and writes no image.
- **Frames.** Recon's held-out frames: the `val` split of `ColmapDataset` (every eighth), read with recon's
  `downscale` and `max_image_side`; at most `max_frames` (40), evenly spaced. Since 2026-12-07 (ADR-043) the two
  settings come from the producing run when its manifest is found (`relocalize_real.effective_recon_settings`): the
  `recon` manifest's `config`, read through `ctx.input("recon", required=False)`. When no recon manifest is found, or
  it states no settings, the stage falls back to `load_stage_config("recon", scene)` and logs a warning; the record's
  `recon_settings.source` says which was used (`recon manifest`, `repository config (producing artifact not found)`
  or `repository config (recon manifest states no settings)`). The kernel config's upstream is still `proxy` only,
  so a Kaggle run falls back unless recon is mounted (`--upstream proxy,recon`). Each frame's COLMAP camera is moved to the world frame by the proxy program's
  `world_T_recon` (the reference; not ground truth). The map is the proxy's `splats.pt` (the whole splat in the world
  frame) and the stage's renderer (`renderer: auto`).
- **Search** (`eval.relocalize_real`, which imports only numpy, the stdlib, `Camera` and `eval.relocalize`).
  `planar_pose(cam)` is `(x, y, yaw)` of the centre and the optical axis; `pose_from_planar(p, ref)` turns `ref`
  about world z and moves it in the plane, keeping height, pitch, roll and intrinsics. `run_real_reloc(frames,
  render, cfg)` runs `relocalize` unchanged from a start `start_offsets` draws (seeded; 0.10–0.25 m along a uniform
  direction, 5–12° with a random sign), then, with `fine: true`, a second `relocalize` from its result at
  `xy_m` 0.1, `yaw_deg` 5.0. Three arms on the same frames and offsets: `real` (the photo), `control_rendered` (the
  render at the reference in place of the photo) and `control_no_offset` (the photo, started at the reference).
  `gain_offset: true` maps every observed image, in every arm, to the reference render by one gain and offset per
  channel first.
- **Output** `artifacts/reloc_real/<scene>/real-reloc.json`, schema `world2.real-reloc/1`: `schema`, `status`
  (`ok` or `too_few_frames`), `n_frames`, `frames`, `config` (the run's settings, `reloc` and `reloc_fine`),
  `seconds`, `arms` (per arm `median_position_m`, `worst_position_m`, `median_rotation_deg`, `worst_rotation_deg`,
  `per_frame` rows; `control_no_offset` adds `within_one_step_share`, the share within 0.1 m and 5°), and the
  `real` arm's `median_position_m` and `median_rotation_deg` at the top; the stage adds `scene`, `renderer`,
  `n_held_out`, `max_frames`, `frame_indices` (the held-out frames taken), `renderer_settings` (`eps2d`, `near`,
  `packed`), `recon_settings` (`downscale`, `max_image_side`, `source`), `input_fingerprint` (below) and, when the
  capture's `frames/meta.json` names clips, `clips` (frame → clip name); since 2026-12-07 also `one_step`
  (`position_m`, `rotation_deg`: the step `within_one_step_share` counts within, `ONE_STEP_M` and `ONE_STEP_DEG`)
  and `arm_order` (the arms in the order the code ran them, as the saved record sorts `arms` by name). Neither is
  part of the resume key.
  Fewer frames than `min_frames` (10): no arm runs, `arms` is empty, both medians are `null`, and the stage still
  ends `done`. Manifest metrics: `median_position_m`, `median_rotation_deg`, `n_frames`, `n_done`, `seconds` (the
  medians are left out when `null`); `diagnostics.controls` holds the two control arms without their rows.
- **Budget and resume.** The frames run one after another; before each frame still to run the search asks the
  stage's time budget (`ctx.budget.should_stop()`), and once it answers yes no further frame starts. After each
  frame the stage writes `real-reloc.progress.json` atomically next to the record: a key and the rows of every
  frame done so far. The key (schema `world2.real-reloc-progress/2`, 2026-12-07, ADR-043) binds the rows to what
  they were computed from: `scene`; `renderer` (`kind`, `eps2d`, `near`, `packed`); `config` (the record's
  `config`); `settings` (`recon` with `downscale`, `max_image_side` and `source`, `max_frames`, `n_held_out`,
  `frame_indices`); `frames` (names); and `inputs`, the content fingerprint: `splats_sha256` and
  `scene_program_sha256` (the bytes of the proxy's `splats.pt` and `scene_program.json`, which holds
  `world_T_recon`) and, per frame, `name`, `image_sha256`, `image_dtype`, `image_shape` and `camera_sha256` (the
  image as loaded and its world-frame camera). A later run takes the frames done from that file when it is found in
  the stage's own folder or under an input root (as `_seed_rollouts` reads one) and its key is equal
  (`relocalize_real.load_checkpoint`). Any other file is not used and not deleted: a file without a key, a file of
  the first schema (`world2.real-reloc-progress/1`, whose key did not cover the inputs), an unknown schema, a key
  that differs in any field, or a frames block that does not fit the run. The reason names the fields that differ,
  never their values; it is logged (`reloc_real: <path> not used: <reason>`) and kept in the manifest's
  `diagnostics.resume` (`from`, `n_cached`, `rejected`: path and reason). The run then starts from frame 0 and the
  first finished frame overwrites a stale file in the stage's own folder. The start offsets are drawn for all frames
  at once, so with equal inputs a resumed run gives the record an uninterrupted run gives (`seconds` aside). The
  source of the recon settings is part of the key, so a run that finds the recon manifest does not resume from a
  checkpoint made under the fallback. A record that does not cover
  every frame has `status: partial`, `n_done` frames done, `arms` empty and both medians `null` (so the S4 gates read
  pending), and keeps the arm summaries over the frames done under `partial_arms`; the manifest is then `partial`.
  A complete record has `n_done == n_frames`.
- **Readers.** `report.collect` adds `real_reloc` (status, `n_frames`, the four values per arm,
  `within_one_step_share`, and since 2026-12-07 the record's `config` and `one_step`, `null` when the record lacks
  them, and `arm_order`: the record's `arm_order`, then any other arm it holds; for a record without one, `real`,
  `control_rendered`, `control_no_offset`, then the others as the file lists them; every arm is kept, an unknown one
  under its recorded name) when the file is found, and the page a "Real-photo re-localisation" section built from
  the record: the start offsets, the search steps and the seed from `config`, one row and one label per arm in that
  order (with `gain_offset: true` each label says the observed image was fitted to the reference render), and the
  step of the no-offset share from `one_step`; what a record does not hold reads "not recorded"; the
  logged gates `S4.real_reloc_position` and `S4.real_reloc_rotation` read the top-level medians (evidence source
  `real_reloc`). Since ADR-048 (2026-12-11, the owner's ruling C2 B) the position gate's register entry also names
  a control in the same file, `control_key: arms.control_rendered.median_position_m` (a register field for numeric
  comparators, without a wildcard): the value is judged only when the control meets the gate's comparator and
  limit (with `threshold_key`, the limit read from the file); a control that misses is `pending` ("control misses
  the limit: arms.control_rendered.median_position_m is 0.2316, not <= 0.1"), and one that is absent, `null` or not
  a finite number is `pending` with the read's reason. A short count, an unread file, no value or no threshold keep
  their own reason; the control's goes before the declared-chain and the `missing_key` reasons (ADR-048 decision
  7). A value read under a gate exception is held to the control of the exception's own file, with the exception's
  comparator and limit. The gate's block then carries `control` (`key`, `value`: the number read, else `null`); a
  gate without `control_key` has no such block and is judged as before. The rotation gate has no control.
  `gpu_hours` counts the stage from its manifest's `metrics.seconds`.

### 6.7 Viewer bundle (S5, ADR-032)
(ADR-032 names this section §6.6; it was renumbered when S3's §6.6 arrived by merge.)

`world2 viewer export` reads proxy, rollouts and (optionally) name_objects through `find_input` and
writes one folder, never in git (`docs/specs/S5-browser-viewer.md` §5.1):
- Layout: `bundle.json`, `program.json` (byte copy of the proxy `scene_program.json`), `labels.json`
  (only when the label overlay applies), `pieces/background.ply` (every Gaussian not owned by a
  program object, world frame), `pieces/obj_<id>.ply` (the object's Gaussians after the cap, in its own
  frame: `by_object(id).transformed(T⁻¹)`), `tracks/<name>.json`, `media/<name>.mp4` (optional),
  `before/…` (only with `--edit NAME --with-before`: the before world's `program.json`, `labels.json`,
  `pieces/`, `tracks/`, `media/`), and the built viewer (`index.html`, `assets/`, `build-info.json`) unless
  `--data-only`.
- `bundle.json` (`world2.viewer-bundle/1`): `schema`, `scene`, `program`, `program_sha`, `labels`
  (`{file, labels_program_sha}` or null), `labels_status` (`applied` | `no_naming_stage` |
  `refused: <path>`), `splat {source_count, count, max_gaussians, sh_degree, sh_degree_source}`,
  `pieces [{id, file, count}]` (background first), `objects [{id, name, cls, cls_source,
  cls_confidence, mobility, source_count, count, drawn, movable, not_movable_reason}]`, `rollouts
  [{name, file, frames, blocked_steps, program_sha_recorded, program_sha_form, media, origin}]`,
  `rollouts_note`, `edit_enabled`, `edit_disabled_reason`, `files {relpath: sha256}` (data files),
  `viewer` (null, or `{files, lock_sha256, build_commit, build_dirty}`), `source {proxy_manifest_sha,
  rollouts_manifest_sha, name_objects_manifest_sha, edit, commit}`, `worlds` (null, or `{before, after}`;
  see the two-world bundle below). No timestamp, no absolute path. `origin` is `rollouts`, `edit-drive-before`
  or `edit-drive-after`; `media` is the clip's path in the bundle (`media/<name>.mp4`) or null.
- **Bundle hash** = `sha256(bundle.json)`; `bundle.json` is written last and the folder is renamed
  into place from a sibling `.<name>.tmp-<pid>`.
- Track (`world2.viewer-track/1`): `t`, `object_ids`, `obj_pose`, `robot_base`, `action`, `blocked`,
  `cameras` (`Camera.to_dict` per frame), `events`, `meta`; floats are the float64 values of the
  recorded float32 numbers, nothing resampled.
- Matching: a rollout attaches when `meta.program_sha` equals an accepted hash of the proxy program,
  `current` or a named legacy form whose object defaults hold (today `pre-adr015`: without
  `cls_source` / `cls_confidence`, when every object holds `prior` / null). Otherwise the export is
  refused before any write.
- Label overlay: the name_objects program supplies `name`, `cls`, `cls_source`, `cls_confidence`
  only when it equals the proxy program without those object fields; tracks still match the proxy.
- `source.rollouts_manifest_sha` is a string for a plain bundle and null for an edited bundle, which
  reads no rollouts stage, except a `--with-before` bundle whose before world attaches proxy rollouts (then it
  names the rollouts manifest that world read). `source.edit` is null for a plain bundle.
- **Edited world** (`world2 viewer export --edit NAME`, `src/world2/viewer/edited.py`): reads
  `artifacts/edit/<scene>/<NAME>/` (§6.6) through `find_input("edit", …)` without `require_done` (the
  stage manifest is `partial` when any edit is). The stage index `metrics.json` must hold
  `edits[NAME]` with `complete` and `source_unchanged` true, and `NAME` must match `EditFile`'s name
  rule. Same layout as above, with `program.json` = byte copy of `program_after.json` and the pieces
  cut from `splats_after.pt` (`--max-gaussians`, `--sh-degree` apply to it). `source.edit` =
  `{name, edits_sha, base_program_sha, program_before_sha, program_after_sha,
  program_after_sha_recorded}`: `edits_sha` is `EditFile.load(edits.json).sha()` and must equal the
  recorded one, the two `program_*_sha` are today's `sha()` of the files, and the last is the edit
  metrics' `edit.program_after_sha`. `source.proxy_manifest_sha` is the edit metrics'
  `inputs.proxy.manifest_sha256`. `edit_enabled` is false.
- Edited-world tracks: proxy rollouts never attach (they were recorded under the before world). The
  only track is `drive/after/` as `edit-<NAME>-drive-after` (origin `edit-drive-after`), matched to
  `program_after` by the rule above. Its `media` is the clip's `rgb.mp4`, copied to `media/<track>.mp4`
  (null with `--no-media` or when the file is absent). A complete edit whose `drive/after/` is absent, lacks
  a rollout file, or records a hash that `program_after` does not accept is refused; an edit with
  `clips_skipped_reason: "no_edit_site"` and no `drive/after/` exports no track, with
  `rollouts_note` "this edit has no edit site, so S3 recorded no drive clip". `orbit/` is never a
  track. Labels apply when the name_objects program matches `program_before`; they attach by ID, and
  objects the edit created keep their `program_after` names.
- **Two-world bundle** (`--edit NAME --with-before`; `--with-before` without `--edit` exits 2): the top level
  is the after world and `worlds.after` equals its world fields (`program`, `program_sha`, `labels`,
  `labels_status`, `splat`, `pieces`, `objects`, `rollouts`, `rollouts_note`); `worlds.before` is the same block
  for the before world, written under `before/`: the proxy program and splat, refused (`BundleError`) unless
  the proxy program's `sha()` equals that of `program_before.json`. Its tracks are `drive/before/` first
  (`edit-<NAME>-drive-before`, origin `edit-drive-before`, media as above) and then the first `--rollouts N`
  proxy rollouts; each world's tracks match only that world's program. A before piece byte-equal to the after
  piece of the same file name is not copied: its entry names the top-level file. `edit_enabled` is false. A
  bundle without `worlds` (`null`) loads as before. `"before"` is a reserved data name.
- **Viewer side.** The page opens the after world; a bundle with `worlds` shows a Before / After toggle that
  swaps worlds in place and keeps the camera. The swap goes through `RenderBackend.removePiece(id)` (ADR-033's
  backend protocol gains it: the piece leaves the scene and the count, is disposed, and its id is free again);
  pieces whose id and file are the same in both worlds stay loaded (`viewer/src/scene/swap.ts`, `planSwap`).
  A drive clip gives way to the other world's drive clip at the same frame (clamped); any other track to the new
  world's first track at frame 0. A track's `media` is shown beside the replay, frame-stepped from a Blob object
  URL of type `video/mp4` (the page CSP allows `media-src blob:` only; the video is never played).

## 7. One-call compositor (ADR-002)

Per frame the compositor concatenates three Gaussian sets and rasterizes once:
1. **background** — the splat with `object_ids == -1`, static;
2. **objects** — each object's Gaussians rigidly transformed by the simulator pose for that frame
   (`GaussianSet.transformed`: rotate means/quats about the object centre, translate);
3. **robot** — each robot link's mesh sampled into Gaussians once (`trimesh.sample.sample_surface_even`,
   isotropic scale ≈ sample spacing, flat link colour), then transformed by the link pose.

Outputs from the same call and camera: `rgb` (SH colours), `depth` (`render_mode="RGB+ED"`),
`proxy` (same geometry but every Gaussian coloured by its object's palette colour; box proxies
are sampled box surfaces, so proxy frames look like Mundo's flat-colour frames), `seg` (one-hot
colours per object id → `argmax`). The CPU backend implements the same signature for tests.

## 8. JEPA predictor and planner (ADR-003)

- **Encoder** frozen; clips of 16 frames at 256 px → tokens; spatially pooled to a 4×4 grid
  (`N_tok = 16`, `D` = encoder width) and stored as fp16 latents.
- **Predictor** `ActionConditionedPredictor(d_model=512, n_layers=6, n_tok=16, action_dim=A)`:
  block-causal transformer over (latent tokens, action embedding) per step; predicts the next
  latent tokens. Loss: teacher-forced one-step L1 plus multi-step rollout L1 (horizon 4–8) with the
  predictor fed its own outputs. Trained fp32 on T4; inputs normalised by `norm.json`.
  **Pose head** (ADR-008): an MLP on the step embedding (mean over the step's tokens) regresses the
  robot pose of step s+1 relative to the sequence's first step, `(dx, dy, sin Δyaw, cos Δyaw)` in that
  step's robot frame; labelled from the rollouts' `robot_base`, trained jointly (`pose_weight`, L1,
  teacher-forced and on the predictor's own rollout) and evaluated as metres / degrees at the horizon
  on held-out windows (`pose_curve`; `rollout_with_pose` returns the poses of the predicted steps).
  Held-out windows come from **held-out rollouts** (`TrainConfig.split: rollout`, ADR-014; `window` was the
  protocol before 2026-11-08 and is what the plan-eval metrics assume for checkpoints without the key). The
  critic scores each clip's training window (`critic_window: train`), not the whole 29-step clip.
  **Blocked-step head** (ADR-013): a second MLP on the same step embedding gives one logit per step,
  "the action of step s is blocked" (the robot stands still under it), trained with BCE
  (`blocked_weight`, teacher-forced and in rollout mode) on the rollouts' `blocked` flags; the pose
  head's labels carry zero translation on those steps. `forward_heads` / `rollout_heads` return
  (latents, pose, blocked logit). Held-out AUROC / precision / recall at 0.5 (`blocked_curve`,
  `eval.jepa_metrics.blocked_metrics`, gate AUROC ≥ 0.8 in docs/03). S2 measured the head as a closed-loop
  detector on the room (80 evaluation goals, counterfactual probe, §6.5.1): pooled precision 0.0851 and recall
  0.2741 at 0.5, reverse recall 0.0, against an offline AUROC of 0.9614. The S2 decision is the exit `open`: the
  head is neither kept nor retired (`docs/03` §4.5.1, ADR-035, proposed).
- **Planner** `cem_plan(predictor, z_ctx, z_goal, cfg, goal_pose=…)`: cross-entropy method over
  action sequences minimising `latent_weight · ‖ẑ_H − z_goal‖ + pose_weight · ‖p̂_H − p_goal‖ (+ ¼ of
  the mean path distance) + heading_weight · (1 − cos Δyaw_H)`; receding horizon in the loop. The
  goal pose is known from the goal view's camera pose and expressed relative to the first context
  step (whose pose the eval tracks); with the metric weights at 0 the objective is the pure latent
  one. The closed-loop eval (`eval/planning_eval.py`) observes every executed frame, feeds the
  predictor its training context (`context` latent steps) together with the actions that produced
  it, encodes the goal latent from a short first-person clip **approaching** the goal pose at full
  speed (`goal_clip`, default on; a repeated static goal view is the fallback) so it lives where
  training clips do, and reports the pose head's held-out error before planning (gate
  `pose_gate_m`, docs/03).
  **Obstacle-aware metric planning** (ADR-010): the metric and heading terms aim at an
  *intermediate goal pose* — the point `lookahead_m` (0.9 m) ahead along the A* path from the
  robot's estimated pose to the goal on the robot's inflated occupancy grid
  (`sim.occupancy.occupancy_from_program`, i.e. the scene program; `sim.planner.plan_path`;
  `eval.planning_eval.carrot`), re-planned after a step with a blocked move or when the estimate has
  left the path (`waypoints`, default on); the latent goal stays the final goal view and the final
  goal pose takes over once it is within the lookahead. `cem_plan(…, collision=…)` adds
  `collision_weight ·` the fraction of the sequence's predicted poses that fall into occupied cells
  (`grid_collision`, on the grid inflated by a further `collision_margin_m` = 0.1 m, which the carrot
  path also uses when it still connects start and goal), because the pose head, trained on rollouts
  whose blocked steps were pre-simulated away, predicts progress through obstacles. With
  `pose_anchor: current` the goal pose, the collision term, the returned poses and the dead-reckoning
  step are expressed in the frame of the *last* context step — the head's horizon poses rebased by
  its own estimate of the context motion (`context_pose`, `rebase_pose`) — because after blocked
  steps the head imagines context motion that never happened, which with the native first-context-
  step frame placed every predicted pose past the obstacle (v7 kernel v1). **Localisation** (`localization`):
  `deadreckon` (headline) — the planner's pose is the known start pose integrated with the pose
  head's one-step prediction of every executed step (`compose_pose`); it never reads the simulator's
  pose during the episode, the eval scores success on the true pose and reports the drift
  (`drift_m`, `drift_deg`, per step `drift_trace`); `gt` — the simulator's pose (the ablation,
  `localization_ablations`, written as `planning_gt` next to `planning`). Per goal the eval also
  records `goal_pose_trace`, `n_replans`, `n_waypoint_steps`, `path_corners` and
  `collision_trace`. **Blocked-step head in the loop** (ADR-013): the dead-reckoning step integrates
  a step as rotation only when the head's probability that the executed action is blocked exceeds
  `cem.blocked_threshold` (0.5) and the top-level `blocked_correction` is `head` (the default; `none`
  turns this correction off, `posterior` is S2 fix B: a step counts as rotation only when the observed next latent is
  closer to the rotation-only prediction than to the commanded one by `posterior_margin`, S2 §6.4 B) — the pose
  head of the v6/v7 predictors predicted ≈ 0.07 m of progress per blocked frame, so the estimate ran ahead of the
  robot; `cem.blocked_weight` (2.0) adds the mean predicted blocked probability along a CEM sample to its cost
  (`Plan.blocked`, `parts["blocked"]`). The S2 decision (exit `open`, ADR-035) left these defaults unchanged:
  `blocked_correction: head` and `cem.blocked_weight: 2.0`; with and without the head the room reached 79 and 78
  of 80 evaluation goals against 73 for executed A* (`docs/03` §4.5.1).
  Per goal: `blocked_pred_trace` / `blocked_true_trace` (the head vs the executor per executed step),
  `n_est_blocked`, `blocked_head_acc`, `est_final` / `pose_final`; over all steps `blocked_head`
  (AUROC, precision, recall). `yaw_source` (`head` | `command`) says whether the dead-reckoned heading comes from the
  pose head or from the commanded rotation of the executed frames (applied in full by the executor, blocked or
  not); since ADR-014 `command` is the headline protocol (`head` = the v7 / v8 rows). **Back-off** (ADR-014,
  `backoff_after` / `backoff_steps` / `backoff_speed`): after N consecutive planner steps with a blocked move the eval
  reverses straight for a few steps (`planner.evaluate_sequence` gives the predictor's poses for the imposed
  sequence) and re-plans the carrot path; `n_backoffs` per goal. The eval observes at the rollouts' frame size
  (`image: [256, 192]`). **Re-localisation against the explicit world** (ADR-014 amendment, `reloc_every` = 5,
  `reloc: {xy_m, yaw_deg, steps, refine, downsample}`; `eval.relocalize`): after every `reloc_every`-th planner
  step the dead-reckoned estimate of the observed frame is corrected by rendering the scene (same assets and
  renderer as the observation) at a coarse-to-fine grid of candidate poses — 3 × 3 × 3 at ±0.3 m / ±15°, then at a
  third of the step around the best, ≈ 54 renders — and moving to the candidate whose frame matches the observed
  one best (mean absolute difference after 2 × 2 pooling). Per goal `reloc_trace` (drift before / after, shift,
  renders), `n_reloc`, `drift_before_reloc_m` / `drift_after_reloc_m`; over all goals `total_relocs`,
  `mean_reloc_shift_m`, `mean_drift_before_reloc_m` / `mean_drift_after_reloc_m`. The protocol is one dict
  (`localization`, `yaw_source`, `reloc_every`, `backoff_after`, `image`) and `protocol_ablations` (name →
  overrides, written as `planning_<name>`; `localization_ablations: [gt]` is the same thing for the true-pose
  run) each change one entry against the headline — `noreloc`, `head`, `gt` in the default config. The plan-eval
  stage also reports `held_out.window` and `held_out.rollout` (`eval.jepa_metrics.heldout_metrics`: horizon curve,
  pose head, blocked head under each split protocol, with `seen_in_training` saying whether the checkpoint's own
  split let it train on windows of the held-out rollouts — true for every by-window checkpoint, v8 included).
- **Critic** `energy(video)`: mean one-step prediction error of a clip under the predictor; used to
  rank candidate renders and to flag refiner hallucinations (AUROC gate in `docs/03-eval-plan.md`).

## 9. Refiner gate (optional tier)

The refiner (Wan2.1-T2V-1.3B or LTX-Video 2B with a LoRA and proxy-video conditioning) is only
trained if the probe kernel reports **< 14 GB peak memory and < 8 s/step at 16×256×256 fp16**, and
only kept if LPIPS(refined, splat target) < LPIPS(proxy, target) on held-out paths. Otherwise it
stays a roadmap item and the splat compositor is the renderer.

Probe recipe (`world2.refiner`, ADR-011): `fetch_models` stores the Wan 2.1 diffusers snapshot
(transformer in fp16, VAE, scheduler, tokenizer) and **`prompt_embeds.pt`** — the fixed prompt encoded
once on CPU with the umT5-XXL encoder, which no GPU kernel ever loads. `WanBackend` loads transformer +
VAE only; `TinyBackend` is the CPU stand-in with the same interface. Conditioning = the VAE latents of
the proxy video and one context view (broadcast over time) concatenated to the noisy latents, fed
through the DiT's `patch_embedding` widened to 3 × 16 input channels with zero-initialised new weights
(`conditioning.expand_patch_embedding`). `lora.inject_lora` wraps the attention projections (fp32
master weights, fp16 autocast + GradScaler, gradient checkpointing). `flow.py` is the shifted
rectified-flow schedule for both the training loss (velocity `ε − x₀`) and Euler sampling. The probe
(`probe.run_probe`) trains on real `(proxy.mp4, rgb.mp4)` clips of the rollouts stage at 17 × 256 × 256
(the VAE's `4k + 1` length nearest the 16-frame gate), records peak memory / s per step / loss trend /
inference time and a proxy | refined | target grid, and tries one fallback (9 frames) after an OOM.

Training and quality gate (`refiner_train`, `refiner_eval`; recipe v2 since 2026-11-08, Part F):
`data.extract_pairs` cuts `clips_per_rollout` clips of `frames` frames per rollout at the rollouts' native
size (256 × 192 → 5 × 24 × 32 latents = 960 tokens); the **context view** is the clip's own first rgb
frame (`context_view: first_frame` — the refiner continues a known view along the proxy, as an
image-to-video model does; v1 used `outside_clip`, a real frame outside the clip, and the eval reads the
rule from the adapter file). `split_rollouts` holds out every `val_split_every`-th rollout for both
stages (30 of 300 on room; the trainer lists them in `data.val_rollouts`). `LatentCache` VAE-encodes every
pair once into `latents/{train,val}/*.npz` (fp16) under a **signature** (`meta.json`: frames, size,
context mode, clips per rollout, split rule, model, the rollouts' manifest commit + start time); a
resumed run seeds its cache and its `ckpt_latest.pt` only from an earlier run with the same signature,
so latents of another recipe or rollouts version are never mixed in. `train.py`: `accum` micro-batches of
`batch` cached latents per AdamW step, the probe's recipe (fp16 autocast, fp32 adapter masters,
GradScaler, clipping), **cosine learning rate** with linear warm-up (`lr_at`: `warmup_steps`,
`lr_min_frac`), **conditioning dropout** `cond_dropout` (0.1: the whole condition is zeroed for that
sample, so the same adapter is also the unconditional model and classifier-free guidance *over the
conditioning* is defined — guidance over the text prompt would be meaningless, the prompt is a
constant), a validation velocity loss at fixed noise levels, atomic `ckpt_latest.pt` (adapter +
optimizer + scaler + step + signature) and `lora.pt`. **Adapter format** (own wrapper, not peft):
`adapter` = the transformer's `state_dict` entries of every trainable tensor — `blocks.N.attnK.to_X.lora_A`
/ `lora_B` (fp32; peft's `W x + (alpha / r) B A x` maths) and the widened `patch_embedding.weight` /
`bias` — plus `rank`, `alpha`, `lora_targets`, `frames`, `width`, `height`, `model`, `context_view`,
`cond_dropout`, `signature`; `prepare_model` then `load_adapter` rebuilds it (`model.py`). **Sampling**
(`model.sample_latents`): `sampler: unipc` = diffusers' `UniPCMultistepScheduler` with flow sigmas and
the pipeline's shift (what the Wan model card recommends; Euler without diffusers) or `euler` (the probe's
integrator); `cfg_scale` s > 1 evaluates the conditioned and the zero-conditioned DiT in one batch and
integrates `v = v_u + s (v_c − v_u)`. `eval.py` samples the held-out clips with the headline sampler and
every `ablations` entry (`<metric>_refined_<name>` columns), reports LPIPS (AlexNet; weights from
`$TORCH_HOME/hub/checkpoints`, cached in `world2-models` by `fetch_models`), PSNR and SSIM of
refined → target next to proxy → target and the VAE round trip of the target (the latent ceiling),
the sampling and decode seconds per clip (`infer_s_per_clip`), and writes a 3-row grid
(proxy | refined | target × `grid_frames`) plus mp4s for every `grid_every`-th clip; the M5 quality gate
is `lpips_refined < lpips_proxy` (docs/03 §4.6). **Budget fit** (2026-11-09, after `refiner_train -v2`
stopped at 2 781 of 3 000 steps): with `fit_steps_to_budget` the trainer times its first `probe_steps`
steps and, when fewer than `steps` fit the remaining budget at that pace (validations and checkpoints
included, `budget_reserve_s` kept back), shortens the cosine schedule to that count, so a kernel ends
`complete` with a decayed learning rate; `steps_requested`, `steps_fit`, `s_per_step_probe`,
`first_step_s` and `env` (torch build, CUDA, GPU name) land in the metrics so a slow node is visible.
**Promoted latent cache**: `make kaggle-promote-latents SCENE=… SUFFIX=…` versions a train kernel's
`latents/{train,val}` (≈ 110 MB on room) as `world2-refiner-latents-<scene>`; a train kernel pushed with
`--dataset world2-refiner-latents-<scene>` seeds its cache from the mount (`train/meta.json` +
`val/meta.json` at the dataset root; the signature must match, so a cache of another rollouts version or
context rule is skipped with a warning) and spends the whole budget on training instead of the ≈ 27 min
fp32 VAE encode.

## 10. Browser viewer

A static page, built once (`make viewer-build`), that opens a *bundle* exported from a finished scene and
shows it in WebGL: the Gaussian splat, the scene program's objects, and the rollouts' robot tracks.

- **Bundle** (`world2 viewer export`): `bundle.json` lists every file with its sha256 hash; data files
  (splat, `program.json`, tracks, optional `media/`) sit beside the built viewer files. The viewer reads
  only the bundle; it never reads `artifacts/` or `cameras.json` directly. A bundle is an image of the
  place: it is not hosted, committed or shared (ADR-025, ADR-026).
- **Serve** (`world2 viewer serve`): a loopback-only static server on `127.0.0.1`.
- **Viewer** (`viewer/`): TypeScript, one canvas; replay of rollouts, preview-only edits with undo
  (a notice says they are not simulated), and the test hook `window.__world2`, which exists only with
  `?test=1`.
- **Edit and export** (`viewer/src/edit/`): `state.ts` keeps the pending moves (last move per object, undo,
  a draft in local storage keyed by scene and program hash), `ui.ts` binds the panel and the drag and turn
  gestures, `export.ts` writes `world2.edits/1` (§6.6) in the exact form `EditFile.save` writes and validates
  it first with the ajv validator compiled from `viewer/src/generated/edits.schema.json`. That schema is
  generated from the Python `EditFile` model (`world2 viewer schema`), committed, and kept equal by a CPU test.
- **Corners check** (`world2 viewer corners`): the CPU projects the program's object corners, at the
  rollout's recorded poses, into a few of its recorded cameras and writes the expected pixels; the browser
  test (`viewer/e2e/corners.spec.ts`) then compares the corners the viewer draws with them, within 2 px
  (`make viewer-e2e` on SimRoom, `make viewer-e2e-room` on a real bundle). The guarantee comes from that
  browser comparison, not from a CPU test.
- **Bench mode** (`?bench=1`): a 10 s orbit at 1280 x 720 CSS px, pixel ratio 1; the record
  `world2.viewer-bench/1` goes to `window.__world2Bench`, `#bench-result` and a download.
  `world2 viewer bench-record` merges it into `docs/results/viewer.json`; `world2 viewer results`
  renders `docs/results/viewer.md`. Procedure: `docs/runbooks/viewer.md`.
- **Tests**: Python tests (`tests/viewer`) need no Node, and `make check` stays Node-free. Node tests,
  lint, types and the Playwright smoke run under `make viewer-check` and `make viewer-e2e`.
