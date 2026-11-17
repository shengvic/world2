# 01 — Architecture and data contracts

- **Status:** accepted (v1 contracts; change them only with a schema version bump)
- **Last updated:** 2026-11-17
- **Related:** `docs/00-mundo-analysis.md`, `docs/02-kaggle-orchestration.md`, `memory/DECISIONS.md` (ADR-001..015, ADR-025, ADR-026, ADR-032, ADR-033), `CLAUDE.md`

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
| `world2.eval` | metrics per stage and the report | `report.*` |
| `world2.kaggle` | kernel bootstrap, stage runner, artifact discovery, push/status/output/promote CLI | `stages.run` (entry point `python -m world2.kaggle.stage`), `artifacts.find_input`, `cli.push` |
| `world2.cli` | typer app `world2 …` | `ingest, colmap, recon, proxy, compile-mjcf, rollouts, render, jepa-features, jepa-train, plan, eval, synth-room, e2e-cpu, kaggle` |

## 4. Backend protocols (CPU-testable by design, ADR-004)

Every GPU-only dependency sits behind a small protocol with a synthetic stand-in, so the whole
pipeline runs in `pytest` on a laptop CPU in under two minutes with no downloads.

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

### 6.1 frames / colmap
- `frames/images/000123.jpg`, `frames/meta.json` (`source`, `fps`, `downscale`, `count`).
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
- `colmap/database.db`, `colmap/sparse/0/{cameras,images,points3D}.bin`, `colmap/points.ply`.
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
  evenly spaced subset of the capture (default 80); lifting is sparse-matrix vectorised (segment
  co-occurrence = `MᵀM`, votes = `M·S`); the refiner sees the `refine_max_views` largest masks per object
  and at most `refine_max_fev` Powell evaluations. The floor is the lowest RANSAC plane (local-neighbour
  hypotheses, heights along the camera-up hint) with ≥ 25 % of the best plane's inliers and every camera
  ≥ 0.3 m above it; the best-supported plane within 0.2 m of it wins. Room estimation ignores Gaussians
  more than 0.3 m under the floor. SAM 2 gives no labels, so real-scene objects are `object_<id>` with
  size-based priors.
- Metric scale: COLMAP frames are not metric. With `metric_scale: camera_height` the floor-aligned
  cloud is scaled so the median camera height equals `camera_height_m` (1.5 m, hand-held capture);
  `world_T_recon` is then a similarity (`GaussianSet.transformed` / `Camera.transformed` handle it)
  and `metrics.metric_scale` records the factor (0.445 on `mipnerf360_room`).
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
  (`static`), and a dynamic box overlapping a neighbour by > 3 cm on every axis is fixed too. Counts
  land in `metrics.json` (`pruned`, `mobility`).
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
- `rollouts/<id>/rollout.npz`: `t[T]`, `obj_pose[T,n_obj,7]` (pos + wxyz), `robot_base[T,7]`,
  `robot_qpos[T,nq]`, `action[T,A]` (normalised `v, ω, …`), **`blocked[T]`** (bool: frame k's move
  was refused by the grid, the pose stayed and only the rotation applied; absent before 2026-11-08 →
  read as all false), `cam_K[T,3,3]`, `cam_T[T,4,4]` (world→cam), `events` (json string);
  `actions.json`; `meta.json {dt, fps, seed, program_sha, n_blocked_steps}`.
- Rendered: `rgb.mp4`, `proxy.mp4` (flat palette colours), `depth.npz` (fp16 `[T,H,W]`),
  `seg.npz` (uint8 `[T,H,W]` object ids), `cameras.json` (per frame).

### 6.5 jepa / eval
- `latents/<rollout_id>.npz {z[T',N_tok,D] fp16, action[T',A], pose[T',3], blocked[T']}`,
  `latents/norm.json`. `pose` is the world-frame robot `(x, y, yaw)` at the first frame of each tubelet
  (since 2026-11-06; the window dataset derives it from `rollouts/<id>/rollout.npz` when a features
  artifact lacks it). `blocked` (since 2026-11-08, ADR-013) is the share of the tubelet's frames whose
  move the executor refused — the label of the blocked-step head (BCE; binarised at 0.5 for metrics);
  derived from `rollout.npz` likewise when absent, all zero (`has_blocked` false, head untrained) when
  neither carries it.
- `jepa/predictor.pt {state_dict, cfg, step, norm, train_cfg, pose_trained, blocked_trained}`,
  `jepa/metrics.json` (horizon curve + pose-head held-out error + blocked-head AUROC / precision /
  recall), `jepa/plan_eval.json`.
- `eval/report.json`, `eval/report.md`.

### 6.6 edits (S3, ADR-029)
- Edit file `configs/edits/<scene>/<name>.json`, schema `world2.edits/1`:
  `{schema, name, scene, base_program_sha, ops[]}`. `ops` are applied in order: `move` (`to` absolute pose
  or `by` `{dpos, dyaw_deg}`, exactly one), `remove`, `duplicate` (`to` or `by`, optional `name`) and `add`
  (path-free primitive `box` only). Strict validation: unknown keys, a wrong `base_program_sha`, an unknown or
  removed ID, a move of an articulated object and a mesh `add` are errors that name the op index.
- `world2.proxy.edit.apply_edits(program, edits)` returns a new `SceneProgram` (version 1; only `meta` grows).
  New IDs are `max(input IDs, meta.edit.max_id, IDs assigned earlier in the file) + 1`, so a removed ID is
  never reused. Created objects carry `source: "edit"`.
- `meta.edit {name, edits_sha, base_program_sha, max_id, ops[{index, kind, id, new_id}],
  created{"<id>": {from, root}}, transient[]}`: `created` lists surviving new objects with their source and
  root input ID; `transient` lists IDs created and removed in the same file.
- `placement_report(program, ids)` per object: overlaps (15-axis box SAT, objects and walls), inside the
  floor polygon, below the ceiling, support (floor or a level object's top within 0.02 m; a tilted object
  is never a supporter, and a tilted edited object needs the floor) and `possible`.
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
  (`top + 0.8` m, capped at `ceiling_height − 0.2`); `orbit_cameras` rings it from azimuth 0 and drops eyes
  that are not free in both `camera_grid`s; `drive_sites`/`primary_site` (the sites in op order),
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
  presence means every other output was already on disk. The orbit centre comes from the moved, removed and
  created IDs, never from duplicate sources. The drive camera stands at the orbit radius beside the route,
  tried at ±90°, ±112.5°, ±67.5° and ±135° from the route direction, and its eye (as `cameras.json` gives it
  back) must be free in both `camera_grid`s; this re-check of the saved eye is what makes a stored camera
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
  upstream `inputs` and the last edit's `gates`.
- `world2 edit --scene S (--edits PATH | --scan)` runs the stage locally (Kaggle: `configs/kaggle/edit.yaml`,
  `upstream: [proxy]`, `-o renderer=gsplat` passed explicitly). Before `stages.run` it finds the proxy program
  with `find_input`, loads the edit file and applies it dry; a flag misuse, a missing proxy or a bad file exits 2
  and leaves `artifacts/edit/` uncreated. A raise or `complete: false` exits 1; otherwise 0. It prints the edit
  directory, `renderer`/`device`, the four gate values and `not_measured`. **Scan mode** (`scan=true`) visits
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
  (`world2.eval.edit_pick`) writes the demo file against the program's own hash: move the top-ranked object to
  its `move_target`, remove the second; it exits 1 and writes nothing when the scan is not demo-ready, and prints
  the pass count when fewer than two objects pass 40 dB (the owner may veto).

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
  `eval.jepa_metrics.blocked_metrics`, gate AUROC ≥ 0.8 in docs/03).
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
  `cem.blocked_threshold` (0.5) — the pose head of the v6/v7 predictors predicted ≈ 0.07 m of progress
  per blocked frame, so the estimate ran ahead of the robot; `cem.blocked_weight` (2.0) adds the mean
  predicted blocked probability along a CEM sample to its cost (`Plan.blocked`, `parts["blocked"]`).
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
