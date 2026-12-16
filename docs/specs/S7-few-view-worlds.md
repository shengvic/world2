# S7 — Few-view worlds (roadmap step 7)

- **Status:** proposed 2026-11-14 (ADR-022); release v2.0; not started. Thresholds tagged `[estimate]` await the owner
- **Last updated:** 2026-12-16 (boundary with dense phone capture and reference lengths)
- **Related:** `docs/05-prd.md` (FR-I1 … FR-I10, NFR-1, NFR-8, NFR-9), `docs/04-roadmap-and-risks.md` (§4), `docs/specs/S1-audited-baseline.md` (gate register), `docs/specs/S4-phone-capture.md` (scale check), `docs/specs/S8-single-image-worlds.md` (completion), `memory/DECISIONS.md` (ADR-006, ADR-011, ADR-022)

## 1. Intent

Today a world needs a dense capture: one or two hundred frames from a slow walk. Many places can
only be photographed a few times. **A handful of photos goes in; a world comes out that is usable
where the photos looked and blocked where they did not.** This step measures and labels what was
not seen. It does not invent it; that is S8.

A [targeted phone check](S6b-phone-at-scale.md) starts with an approved site and tests an
observation against that revision. S7 instead studies how to build a new world from sparse
inputs. Its estimates cannot close a missing measurement on an installed site.

## 2. Where things stand

| Piece | What exists | Gap |
|---|---|---|
| Poses without COLMAP | `capture/vggt.py`: `run_vggt(images_dir, out_dir) -> SparseModel` raises `NotImplementedError` (ADR-006) | No backend, no protocol, no CPU stand-in |
| `pose_source` | `cameras_json`, `colmap_dir`, `colmap` | No `feedforward` |
| Splat start | `init_from_points`, `init_random` | Dense point maps from a geometry model are not used |
| Splat training | Photometric + SSIM loss; `opacity_reg`, `scale_reg`; 7,000 steps, 600k Gaussians | No depth prior and no few-view profile. The dense recipe is expected to overfit a handful of views `[verify]` |
| Coverage | `sim/occupancy.py`: `coverage_grid(...)` finds floor cells the capture did not cover, from Gaussian density | `OccupancyGrid` holds only `occupied`. There is no unknown state and planning never reads coverage |
| Evaluation | Every eighth view of a dense capture is held out | No withheld-view protocol and no comparison with a dense reference |
| Probe pattern | `refiner/probe.py` gives go or no-go (`peak_gb < 14`, `s_per_step < 8`); `refiner/backends.py` has a protocol and a tiny stand-in (ADR-011) | To be reused for a geometry backend |
| Later stages | Proxy, simulation, rendering and the JEPA chain run per scene | Unchanged. Rollouts must stay on known floor |

## 3. Goals, non-goals, anti-goals

**Goals**

- Poses and geometry from 2–12 photos `[estimate]` without COLMAP.
- A splat that holds up on views it was not trained on.
- A coverage map: what each part of the world was seen by.
- Unknown floor is blocked for routes, goals and rollouts.
- Quality measured on a ladder of view counts, against the dense world of the same place.
- The geometry model is chosen by a probe on a T4, with its licence on record.

**Non-goals**

- Generating what no photo saw. S7 labels holes; S8 fills them.
- A world from one photo (S8).
- Matching the quality of a dense capture.
- Training or fine-tuning a geometry model.
- A few 360 photos as input.

**Anti-goals**

- Do not quote a few-view number without its view count.
- Do not tune thresholds or settings on the view selection that is then reported.
- Do not let a route, a goal or a rollout cross floor that no photo saw.
- Do not present a few-view world as equal to a dense one.

## 4. Requirements

All rows belong to release v2.0 (PRD §7).

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S7-R1 | A `GeometryBackend` protocol (photos → cameras, depth, confidence) with a CPU stand-in on SimRoom. GPU backends are imported lazily. | P0 | FR-I1, FR-I8 |
| S7-R2 | A T4 probe for each candidate backend: peak memory, time, largest number of views. Go or no-go by ADR, with the licence. | P0 | FR-I8, NFR-9 |
| S7-R3 | `pose_source: feedforward` in the capture stage: frames, `cameras.json`, starting points, per-view depth and confidence. | P0 | FR-I1 |
| S7-R4 | A seeded, recorded rule that picks a few views from a dense scene and leaves the rest as test views. | P0 | FR-I6 |
| S7-R5 | A few-view reconstruction profile: start from the point maps, add a depth prior, shorten the schedule. It beats the dense recipe on the same views. | P0 | FR-I2 |
| S7-R6 | Coverage: view counts per Gaussian and per floor cell; an observed fraction in the manifest and the report. | P0 | FR-I3 |
| S7-R7 | An unknown state in the occupancy grid. Unknown cells are blocked for A*, goal sampling, rollouts and the planner. | P0 | FR-I4 |
| S7-R8 | Metric scale from the camera height or one declared length. Without either, the world is labelled unscaled and the scale gate is `pending`. | P0 | FR-I7 |
| S7-R9 | A few-view report: pose error, held-out image metrics, depth error, object recall, free-space agreement. Every number carries its view count. | P0 | FR-I1, FR-I2, FR-I5, FR-I9 |
| S7-R10 | The ladder: reconstruction at 3, 6, 12 and 24 views `[estimate]`; the full chain at one rung per scene. | P0 | FR-I6 |
| S7-R11 | The structural scene gates hold on the few-view world. | P0 | FR-I5 |
| S7-R12 | Targets for the ladder metrics are proposed after the first measurement and settled by ADR at the step exit. | P0 | FR-I9 |
| S7-R13 | A fallback when the backend is no-go or fails on a set of photos: COLMAP on the few views, with a depth prior. | P1 | FR-I8 |
| S7-R14 | The same run on photos the team took. | P1 | FR-I10 |
| S7-R15 | Refining the poses while the splat trains. | P2 | — |

## 5. Photo guide

For someone with a phone and little time in the place.

**Take**

- 6 to 12 photos `[estimate]` with the main (1×) lens, held level, landscape.
- Stand in different spots: corners and doorways work well. Two photos from the same spot add
  little.
- Each photo should share about half of what it shows with another one.
- Get the floor in every photo. The floor sets the world's ground and its scale.
- Keep the lights and the furniture as they are between photos.

**Write down**

- The height of the phone above the floor, or one length measured with a tape.

| Mistake | Result |
|---|---|
| All photos from one spot | No depth from parallax; the geometry rests on the model's guess |
| No floor in view | No ground plane; the capture stage fails and says so |
| Ultra-wide lens | Bent geometry; the pinhole assumption breaks |
| No height or length written down | The world is labelled unscaled |

## 6. Design

### 6.1 Scene file

```yaml
# configs/scene/<name>.yaml
capture:
  source:
    kind: photos
    path: data/captures/<folder>         # 2–12 photos
    pose_source: feedforward             # new
    backend: auto                        # new: auto | <name approved by the probe> | tiny (CPU stand-in)
    max_side: 1024
    select:                              # new: only to withhold views from a dense scene
      from_scene: mipnerf360_room
      count: 6
      rule: farthest_point
      seed: 1                            # 0 = development, 1 = reported
recon:
  profile: few_view                      # new
  max_steps: 3000
  cap_max: 200000
  depth_weight: 0.1                      # new
proxy: {segmenter: sam2, align: floor, metric_scale: camera_height, camera_height_m: 1.40}
sim:
  occupancy: {unknown: blocked, min_views: 2}   # new
rollouts: {n_rollouts: 100}
```

Every number is an `[estimate]`. A scene file without these keys behaves as today.

### 6.2 Geometry backend and probe

```python
class GeometryBackend(Protocol):
    name: str
    licence: str

    def infer(self, images: list[Path]) -> GeometryResult: ...


# GeometryResult
#   cameras   R (world→cam), t, fx fy cx cy, w h      OpenCV axes, one per photo
#   depth     [N, h, w] metres or relative units
#   conf      [N, h, w] in 0..1
#   scale     "metric" | "relative"
```

- The stand-in (`tiny`) returns SimRoom's true cameras and depth with seeded noise, so every later
  slice is testable on a CPU.
- Candidates are feed-forward geometry models such as VGGT and Depth Anything 3. Their memory on a
  T4, their licences and whether their output is metric are all `[verify]`. None is chosen here.
- The probe follows the refiner's: `uv run world2 geometry-probe --backend <name>` writes
  `probe.json` with peak memory, seconds per scene at 3, 6, 12 and 24 views, and the largest count
  that fits. Go means under 14 GB and under 5 minutes per scene `[estimate]`. The result and the
  licence go into an ADR before the backend is wired in.
- The licence check comes first. A model whose licence does not fit the release (PRD §11 Q14) is
  not probed.

### 6.3 Poses and the world frame

- The backend's cameras come in its own frame and, unless it is metric, its own scale. The existing
  alignment (`align: floor`) turns that into z-up with the floor at z = 0.
- With few photos the floor may be missing. If no floor plane is found, the capture stage fails
  with that reason. It does not guess.
- Intrinsics come from the backend. All views are pinhole. Photo metadata that names an ultra-wide
  lens gives a warning.
- The manifest records the backend, its version and licence, the number of photos, and the
  confidence statistics.

### 6.4 A splat from few views

- **Start.** Gaussians start on the backend's point maps, filtered by confidence and thinned to the
  cap. This replaces the sparse COLMAP points.
- **Depth prior.** The rendered depth of each training view is pulled toward the backend's depth,
  weighted by confidence. The splat starts in the backend's frame, so the two depths are directly
  comparable.
- **Profile.** Fewer Gaussians, fewer steps, lower colour degree at first. The exact recipe is the
  builder's.
- **The test.** On the same few views, the profile must give better held-out metrics than the dense
  recipe. If it does not, it is not a profile.

### 6.5 Coverage

- **Per Gaussian.** The number of input views in which the Gaussian lies inside the frame and is
  not hidden, by a depth test against the rendered depth.
- **Per floor cell.** The number of input views that see the floor at that cell, by the same test.
- A Gaussian or a cell is **observed** when its count reaches `min_views`.
- Outputs: `coverage.npz` (both counts), the observed floor area in m², and, where a dense world of
  the same place exists, the fraction of that world's free floor that is observed.
- A dense capture gives counts too. Its cells are all observed, so nothing changes for it.

### 6.6 Unknown floor is not free

- `OccupancyGrid` gains an `unknown` array. For a dense scene it is absent, and grids and routes are
  byte-identical to today's.
- A* treats unknown cells as blocked. Goals and start poses are sampled from known free cells only.
- Rollouts stay on known floor. The sampler rejects moves that would leave it. As a backstop, the
  compiled MJCF may carry collision-only walls along the edge of the unknown region. Which of the
  two carries the rule is the builder's call; the test is what binds.
- The test: no route, no goal and no rollout pose lies in an unknown cell.
- The report shows the grid with its three states: free, occupied, unknown.

### 6.7 Evaluation by withholding

There is no few-view ground truth, but there are two dense worlds with audited numbers. Take a few
of their views away and compare against what the full set built.

- **Scenes.** Room and garden.
- **Selection.** `farthest_point` over camera positions and directions, seeded and recorded. Seed 0
  is for development. Seed 1 is reported. Nothing is tuned on seed 1.
- **Test views.** All views not selected, with their dense COLMAP poses. The few-view world is
  mapped onto the dense frame by a similarity fit on the selected cameras. Image metrics are given
  twice: with that fit alone, and after a short, fixed photometric refinement of each test pose.
  The second is labelled as refined.

| Metric | How | Status |
|---|---|---|
| Pose error | Rotation in degrees; position as a share of the scene's size; against dense COLMAP after the similarity fit | reported |
| Held-out PSNR, SSIM, LPIPS | On test views: all pixels, and pixels in the observed region | reported |
| Beats the dense recipe | Profile against dense recipe on the same views | must hold |
| Depth error | Few-view splat depth against dense splat depth, observed region | reported |
| Object recall and precision | Objects of the dense scene program matched at 3D IoU ≥ 0.25 `[estimate]` | reported |
| Free-space IoU | Known free cells against the dense world's free cells | reported |
| False-free rate | Cells free here and occupied in the dense world | reported; the one that matters for safety |
| Unknown crossings | Routes, goals or rollout poses in unknown cells | must be 0 |
| Structural gates | MJCF loads and settles; deterministic rollouts; penetration limit; proxy-vs-mask IoU ≥ 0.5 on the input views | existing gates |
| Chain metrics at one rung | Predictor gain, planning success inside the known region | reported |

Targets for the reported rows are proposed from the first ladder and settled by ADR (S7-R12).

### 6.8 Metric scale

- With `camera_height_m`, the floor alignment sets the scale as for a dense capture.
- With a declared length instead, two marked points set it. A length used to set scale
  cannot also verify it. S4 §6.6 requires an independent reference.
- With neither, the world is labelled `unscaled` in the manifest, the report and the results page,
  and `S7.scale_error` is `pending`.
- Against the dense reference the scale should agree within 10 % `[estimate]`.

### 6.9 The run and its gates

- Reconstruction only, at four rungs on two scenes: about 2 GPU-hours `[estimate]`.
- The full chain at one rung of at most 8 views per scene: about 5 GPU-hours `[estimate]`.
- Probes: under 1 GPU-hour. Total ≤ 8 GPU-hours `[estimate]`.
- New entries in the gate register, all `binding: false` until the ADR at the step exit:
  `S7.probe_peak_gb`, `S7.pose_rot_deg`, `S7.pose_pos_frac`, `S7.heldout_psnr`,
  `S7.beats_dense_recipe`, `S7.observed_frac`, `S7.unknown_crossings`, `S7.free_iou`,
  `S7.false_free`, `S7.object_recall`, `S7.scale_error`, `S7.gpu_hours`.
- Results pages label the world "few-view (N views)" next to every number.

## 7. Acceptance criteria

- [ ] **S7-A1** CPU: the `tiny` backend returns cameras, depth and confidence in the contract;
  `pose_source: feedforward` writes a valid `cameras.json` and starting points for SimRoom.
- [ ] **S7-A2** CPU: view selection is the same for the same seed and differs between seeds 0
  and 1; the selected and the test views are in the manifest.
- [ ] **S7-A3** CPU: on SimRoom with 6 views `[estimate]`, the few-view profile gives a higher
  held-out PSNR than the dense recipe on the same views.
- [ ] **S7-A4** CPU: coverage counts are right on a constructed case: a floor cell behind a wall
  has count 0; the observed fraction matches the value worked out by hand.
- [ ] **S7-A5** CPU: with unknown cells present, A* returns no route through them and no goal or
  start pose is sampled in them; with none, grids and routes are byte-identical to today's.
- [ ] **S7-A6** CPU: with a camera height the world is scaled; without one it is labelled
  `unscaled` and the scale gate reads `pending`.
- [ ] **S7-A7** CPU: the few-view report validates, and a number printed without its view count
  fails a test.
- [ ] **S7-A8** CPU: existing scenes are untouched; `make check` and `make e2e-cpu` pass.
- [ ] **S7-A9** Probe: each candidate backend was probed on a T4; `probe.json` was inspected; an
  ADR records go or no-go and the licence.
- [ ] **S7-A10** Real run: the ladder on room and garden with the reported seed; the metric table
  of §6.7 is generated from inspected outputs.
- [ ] **S7-A11** Real run: the full chain at one rung of at most 8 views `[estimate]` per scene;
  the structural gates pass; unknown crossings are 0; chain metrics are reported.
- [ ] **S7-A12** Targets are proposed from S7-A10 and S7-A11 and settled by ADR; results pages are
  generated and labelled.

## 8. Build order

1. Backend protocol, the `tiny` stand-in, `pose_source: feedforward`, view selection
   (S7-A1, S7-A2).
2. Coverage counts, the unknown state, blocked planning (S7-A4, S7-A5). This slice does not need
   the backend.
3. The few-view reconstruction profile on SimRoom (S7-A3).
4. Scale handling, the few-view report, gate-register entries (S7-A6 … S7-A8).
5. Probes on a T4 and the ADR (S7-A9).
6. The ladder on room and garden (S7-A10).
7. The full chain at one rung, targets, results pages, ADR (S7-A11, S7-A12). P1 items after the
   exit.

Slices 1–4 need no GPU and no owner decision. From slice 5 on, the work needs Kaggle and the
licence stance (PRD §11 Q14).

## 9. Risks and open questions

| Risk or question | Response |
|---|---|
| No candidate model fits a T4 `[verify]` | The probe says so before anything is built on it. Fallback: COLMAP on the few views with a depth prior (S7-R13). |
| A model's licence forbids the intended release `[verify]` | Licence check before the probe; recorded per model (NFR-9); PRD §11 Q14. |
| The splat overfits: sharp on input views, broken elsewhere | That is what the profile is for. Held-out metrics, not training metrics, are reported. |
| Too little overlap between the photos | The backend's confidence and the observed fraction show it. The capture stage fails when no floor is found. |
| The proxy has too few views to vote on objects (today: at least 3) | Object recall and precision are reported per rung; the full chain runs at one rung only. |
| With three views the similarity fit to the dense frame is weak | Both the plain and the refined image metrics are reported, each labelled. |
| Blocking unknown floor leaves almost nowhere to drive | Reported as observed floor area. It is the honest answer; S8 is the step that widens it. |
| An invisible wall stops the robot for no visible reason, and the predictor learns from that | The sampler keeps rollouts on known floor; the wall is only a backstop. |
| Settings tuned on the views that are reported | Two seeds: 0 to develop, 1 to report. |
| **Owner:** how few photos must give a usable world, and what counts as usable? | PRD §11 Q12. Default: ≤ 8 photos; thresholds by ADR after the first ladder. |
| **Owner:** are research-only model licences acceptable? | PRD §11 Q14. Default: yes while the release is not public; recorded per model. No release is public today (ADR-026, 2026-11-14), so the default holds unless the owner says otherwise. |

## 10. Calls made by the designer, and what is left to the builder

**Calls made**

- S7 labels what was not seen and blocks it. Filling it is S8.
- The geometry model sits behind a protocol with a CPU stand-in, and is chosen by a probe and an
  ADR, as the refiner was.
- Evaluation is by withholding views from the two dense scenes, with one seed to develop on and
  another to report.
- Unknown is a third state of the occupancy grid. Dense scenes are byte-identical.
- The false-free rate is reported beside free-space IoU, because a cell wrongly called free is the
  costly error.
- No threshold is fixed before the first ladder is measured.
- `scene_program.json` stays at v1 in this step. Provenance, and the schema change it needs, belong
  to S8.

**Left to the builder**

- Which backend, after the probe.
- The few-view recipe: number of Gaussians, steps, loss weights, colour degree.
- The exact depth and visibility tests behind the coverage counts.
- Whether the rollout sampler alone, or also a collision-only wall, keeps rollouts on known floor.
- The rung at which the full chain runs.
