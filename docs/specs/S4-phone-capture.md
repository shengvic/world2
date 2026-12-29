# S4 — Flat phone capture control (roadmap step 4)

- **Status:** proposed 2026-11-13 (ADR-021); v1.0 engineering control under ADR-052. The 360° installation is S6. Cross-site scale and the second place remain in v1.1 with S6b. Capture source, privacy and compute were decided by the owner on 2026-11-14 (ADR-025). On 2026-11-16 the owner took on the recording and moved the paid GPU out of the development plan (ADR-027, ADR-028). Built and reviewed 2026-12-04 on the branch `s4/phone-capture`; on `main` since PR #5 (`91d6b75`, merged by the owner on 2026-12-10, which accepts no spec); not accepted, and every S4 gate stays logged: the owner's fourth recording (two landscape clips, 2026-12-03) ran capture to eval as `living_room`, and its acceptance report reads `fail` (16 pass, 1 fail, 6 pending, 1 exception, 9 not in scope). The binding `M4.planning` reads 0.0 from zero episodes (the evaluation skipped 20 of 20 requested goals; no episode ran), and the logged `S4.real_reloc_position` fails at 0.2242 m, with the rendered control missing it too (§7). ADR-039 was split on 2026-12-07: ADR-041 (accepted) records the S4 thresholds as measured and accepts neither S4 nor a threshold, ADR-044 (it supersedes ADR-042 of the same day) holds the contract changes, and the owner accepted its B1 to B4 on 2026-12-09 (ADR-045: the capture and report rulings, the GPU accounting definition, the thin-floor path with its stop, the overlap rule for every scene), while its part C (the four measured thresholds, the form of `S4.real_reloc_position`, drivable floor, a displacement criterion for `M2.mjcf_settles`) was written up as ADR-047 (proposed 2026-12-11) and ruled by the owner on 2026-12-11 (ADR-048, accepted: C1a to C1d A, C2 B, C3 E, C4 B; every S4 gate stays logged); since ADR-045 `S4.gpu_hours` is judged only on a complete sum (§6.5); ADR-043 (accepted) makes a zero-episode `M4.planning` `pending` (not measurable) for reports made from then on, and the stored report keeps its `fail`. Acceptance of S4 is the owner's. Thresholds tagged `[estimate]` await the owner
- **Last updated:** 2026-12-29 (review state only), 2026-12-18 (floor, naming, sampling, localization, r1218 and t1218), 2026-12-17 (phone repairs and full run r1217), 2026-12-16 (role of the flat control and shared scale method), 2026-12-11 (S4-A8: the logged gate `M2.settle_displacement` on the largest settle displacement, ADR-048 C4 B; §6.5 and §6.7: `S4.real_reloc_position` is judged only when its rendered control meets the limit, ADR-048 C2 B; §6.5 and S4-A10: `S4.gpu_hours` is pending when the report's declared chain differs from the evidence map's, ADR-046 built by ADR-048; Status: the owner's rulings on ADR-044 part C, ADR-048; before them, ADR-047 wrote part C up for the owner's ruling); 2026-12-10 (Status: on `main` via PR #5); 2026-12-09 (Status: ADR-044 B1 to B4 accepted by ADR-045, part C open; §6.5 and S4-A10: `S4.gpu_hours` is judged only on a complete sum); 2026-12-07 (Status; §6.7: the resume key bound to its inputs; §7: S4-A8, A9, A12; §9: the rows ADR-043 closes; ADR-039 split into ADR-041, accepted record, and ADR-042, proposed; ADR-042 superseded by ADR-044, proposed); 2026-12-05 (§9: the promotion's exclusions and refusals as the fix wave left them; one row for each item the fix wave left for later, with its trigger); 2026-12-04 (Status; §7: each criterion's state; §6.7 and §10: the `[verify]` marks this run settled); 2026-12-02 (§6.4: the mapper runs with the stop at 20 shared frames lifted and at most 6 models); 2026-12-01 (§6.2: the Orientation check warns on a portrait clip; §9: the bare-wall risk row names it); 2026-11-27 (§6.3 step 5: the lens step refuses a fit with unequal focal lengths, `focal_aspect`; §9: its risk row)
- **Related:** `docs/05-prd.md` (FR-A1, FR-F1 … FR-F5, NFR-1, NFR-4, NFR-10), `docs/01-architecture.md` (capture), `docs/runbooks/kaggle-run.md`, `memory/DECISIONS.md` (ADR-020, ADR-025, ADR-027, ADR-028), `docs/specs/S1-audited-baseline.md` (acceptance report), [S6](S6-360-footage.md) (360° installation, v1.0), [S6b](S6b-phone-at-scale.md) (phone expansion, v1.1), `src/world2/stages.py`, `src/world2/capture/`, `src/world2/eval/relocalize.py`

## 1. Intent

S4 answers a narrow question. Can the team turn a dense flat recording of a real room into
a reproducible, evaluated simulation without benchmark poses? The trial checks input quality,
lens handling, registration and held-out real photos. It remains a v1.0 requirement alongside
the [first managed 360° installation](S6-360-footage.md). A customer does not need to supply
both camera types.

The original phone-first source decision in ADR-025 and ADR-027 governs this engineering
trial. [S6b](S6b-phone-at-scale.md) uses its checks for phone-only setup and adds guided
contributions against a known revision. The original S4 run alone cannot establish those
outcomes.

## 2. Where things stand

The [phone guide and trials](../runbooks/phone-capture.md) document the working flat path.
The 2026-12-04 `living_room` run registered 565/610 frames. The [separate December comparison](../runbooks/living-room-verification.md)
registered 552/610 and reached 14/20 goals on C3 B. Restart quality and proxy mask agreement
missed their limits. Neither run closes S4. The original results and criterion states in §7
remain tied to their own inputs.

The [17 December checks](../results/living_room.repair.md) reused the second solve and masks.
The repaired T4 restart gaps were zero. The median fitted and exported IoUs were both 0.55904
on the f1214 splat and both 0.53420 on the rebuilt splat. These tests ended at proxy.
A new PLY requires a matching review. Any full run must keep its own downstream evidence.

The [full r1217 run](../results/living_room.r1217.md) used both fixes and a fresh solve
(549/610). All restart gaps were zero. Both median IoUs were 0.49959545 and naming
returned 0/19. The floor fit raised a warning. C3 B (`coverage_min_frac = 0.005`,
ADR-054 D2) gave 20/20 on one connected region. The separate sparse-floor replay
stopped at goal sampling. S4 remains open and the r1217 PLY review is pending.

The [18 December floor check](../results/living_room.floor.md) reused the r1217 capture,
reconstruction and masks. The corrected Kaggle CPU proxy scored 0.55996 at fit and
export. CLIP named 13 of 82 boxes. The sampler filled 18/20 requests on both corrected
proxies. That replay ended before driving. Keep the r1217 results and its pending PLY review separate.

**Goal sampling (ADR-058).** The living room enables `jepa_plan_eval.fill_missing_goals`.
Preserve the seed-0 panel's distinct start–goal pairs and initial headings. Fill skipped
requests and repeats from unused eligible pairs before any drive. Keep the same C3 B cut
for rollouts and planning (0.005, ADR-054 D2). Run the headline and all ablations on the
same [verified panel](../runbooks/living-room-verification.md#check-the-goal-panel-on-a-new-proxy).
If the grid has fewer than 20 valid ordered pairs, report the shortage. ADR-043 still
requires 20 completed goals and at least ten successes to pass.

The [full r1218 run](../results/living_room.r1218.md) registered 565/610 frames.
Both corrected r1217 draws now supply 20 distinct pairs. On the fresh proxy the
initial seed-0 draw already filled 20. All four arms completed 20 drives. The headline
reached 17. Restart gaps were zero, both IoUs were 0.57560 and CLIP named 14/80.
The rendered control missed 0.10 m, leaving real-photo position pending under ADR-048.
The new PLY review stays pending and S4 remains open.

The [subsequent component check](../results/living_room.localization.md) used
the same map and new depth-assisted search for real photos (ADR-059). Position
and yaw passed separately on the paired 40 views and the remaining 31.
Replaying navigation with simulator poses still missed goals 3, 4 and 18.

The [t1218 comparison](../results/living_room.t1218.md) tested the same
r1218 predictor and routes with route guidance. It recovered all three
goals and kept the other 17 successes. On a fresh T4 run all four arms
reached 20/20 with zero blocked frames under C3 B. The new PLY review
remains pending. The shared silhouette was approved on 2026-12-29. A separate repeat with the
predictor in evaluation mode and depth version 2 again reached 20/20 in
all four arms. The full run and the repeat have distinct measurements.

**Starting point before S4 implementation, November 2026**

| Piece | What exists | Gap |
|---|---|---|
| Video and photo input | `ingest` samples frames from a video file (`.mp4`, `.mov`, `.avi`, `.mkv`) or a folder, drops blurred frames (Laplacian variance below 20) | never run on a team capture; `min_sharpness` cannot be set from the scene file |
| Camera poses | `run_colmap` (pycolmap), matcher `exhaustive` or `sequential` selectable as `capture.source.matcher` | untested on hand-held video |
| Lens | COLMAP fits `SIMPLE_RADIAL`; `read_pycolmap_reconstruction` keeps focal length and centre and **drops the distortion term**; nothing undistorts the frames | a wide lens is treated as a pinhole. Verified in `capture/sparse_model.py` and `capture/colmap.py` |
| Registration check | stage records `n_frames` and `registered`; the run counts as `ok` when `registered > 0` | no threshold, no diagnosis |
| Capture registry | captures resolved by ID from the shared drive, hashed before ingest, ingest recorded (ADR-020) | `scan` reads four fixed Insta360 folders and only `.mp4` and `.insv`; a capture named by ID must be an `.mp4`. A phone clip is not picked up (checked in `capture/sli_sources.py` and `stages.py`, 2026-11-16). Until that is built, a phone clip is named by `path` (§5) |
| Registered captures | 22 files, all Insta360: 10 raw `.insv` (refused), 12 `.mp4` | at least one `.mp4` is 7680 × 3840 equirectangular (S6 only); the flat 3840 × 2176 clips are wide-angle. No ordinary phone clip exists. Decided (ADR-025): a fresh phone clip is the source; a registered flat clip is the second option |
| Scale | `proxy.metric_scale: camera_height` assumes the camera sits 1.5 m above the floor | assumption never checked against a tape measure |
| Re-localisation | `relocalize` pulls a planar pose (x, y, yaw) toward the best photometric match; used on rendered frames only | never run against a real photo |

## 3. Goals, non-goals, anti-goals

**Goals**

- A capture guide short enough to follow with a phone in the hand (§5).
- A CPU check that rejects a bad capture in under two minutes, before any GPU time is spent.
- Lens distortion handled, so that `cameras.json` stays pinhole and stays true.
- A registration gate that fails loudly and says which frames were lost.
- One team capture through the whole chain, judged by the same gates as the benchmark scenes.
- A first measurement of how well the world matches real photos it was not trained on.

**Non-goals**

- 360° footage on the flat path. S6 specifies the v1.0 stitched input. Direct raw `.insv`
  import is v1.1 P1.
- Rooms with moving people, large mirrors or glass walls.
- Outdoor or multi-room captures. Garden covers the open layout; this step is one room.
- A phone app, live preview or contributor workflow. Guided tasks are specified in S6b.
- Six-degree re-localisation of a hand-held photo. The check is planar, as the robot's is.

**Anti-goals**

- Tuning defaults until this one capture passes. A setting changed for the capture goes in its
  scene file and in the report; shared defaults change only with evidence from all scenes.
- Quietly continuing after a weak registration. A world built on 60 % of the frames looks fine in
  renders and is wrong in ways nothing downstream detects.
- Any frame, splat, render or thumbnail of the place in git, or in a public dataset (ADR-025).
- Filming a room with something sensitive in view because the free GPU is convenient. On the free
  path the footage sits on a hosted service; the answer to a sensitive room is another room. A
  place that cannot pass this test waits for production under a paid contract (ADR-027, §6.8).

## 4. Requirements

All rows belong to release v1.0 unless the Pri cell names another release (PRD §7).

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S4-R1 | A capture guide (§5), later kept as `docs/runbooks/phone-capture.md`. | P0 | FR-F1 |
| S4-R2 | A pre-flight command: pass, warn or fail with reasons, CPU only, under 2 minutes `[estimate]`. | P0 | FR-F2 |
| S4-R3 | Lens handling: selectable camera model, undistorted frames, pinhole-only `cameras.json`; distortion is never silently ignored. | P0 | FR-A1 |
| S4-R4 | Registration gate at ≥ 90 % `[estimate]` in one model, with diagnostics in the manifest and the registry record. | P0 | FR-A1 |
| S4-R5 | Every capture setting readable from the scene file; a new place needs a new scene file and nothing else. | P0 | FR-F1 |
| S4-R6 | One team capture through capture → report; scene gates judged by the acceptance report (S1). | P0 | FR-F1 |
| S4-R7 | Real-photo re-localisation measured on held-out frames, with a rendered-frame control. | P0 | FR-F3 |
| S4-R8 | GPU-hours per stage recorded and summed; target ≤ 6 `[estimate]`, refiner excluded. | P0 | NFR-1 |
| S4-R9 | Privacy (ADR-025): private dataset only; no image of the place in git (no frame, splat, render or thumbnail; the results page carries numbers only); the room is chosen with nothing sensitive in view; the clip is looked through before upload. The owner's go-ahead for a private upload was given on 2026-11-14. | P0 | NFR-4 |
| S4-R10 | Verify each own-place scene against a taped length within 10 % `[estimate]`. S6 uses this method on the installation in v1.0. | P0 (v1.1) | FR-F4 |
| S4-R11 | One object edit (S3) on the captured scene. | P1 | FR-E2 |
| S4-R12 | Set up a second physical place by phone alone under S6b. A new camera or visit at the first place cannot qualify. | P0 (v1.1) | FR-F5 |
| S4-R13 | S6 owns capture from stitched panoramas and the private installation record. Raw import remains v1.1 P1. | v1.0 (S6) | FR-H1–H7, FR-H9 |
| S4-R14 | Paid compute option: the same stages on a paid GPU rented on RunPod (§6.8). Not development work: no release and no build slice. Taken up only when the specs or performance of the T4 cannot satisfy a GPU need of the product, recorded by ADR, or in a commercial project under its paid contract (ADR-027, ADR-028). | P2 (no release) | NFR-10 |
| S4-R15 | For the S4 trial follow ADR-025. Use the owner’s fresh phone recording first and a registered flat Insta360 export only under §6.5. Record source and lens. | P0 | FR-F1 |

## 5. Capture guide

Written for the person holding the phone. It needs no code and can be followed today. The owner
records the step-4 clip (ADR-027). The numbers here are first proposals: no phone clip has been
through the pipeline yet.

**Set up the phone**

- Use the main (1×) lens. Not ultra-wide, not a 360 camera, no portrait or cinematic mode.
  (A 360 camera has its own guide in S6 §5.)
- Hold the phone in landscape. Record 4K or 1080p at 30 frames a second. 1080p is enough: frames
  are shrunk to 1,280 px on the long side before use (the scene file's `max_side`; the code
  default stays 1,024).
- One lens for the whole clip. Do not zoom, and do not let the phone switch lenses: the pipeline
  fits a single camera to every frame.
- Save in the phone's most compatible format: H.264, standard dynamic range, `.mp4` or `.mov`
  `[verify]`.
- Lock exposure and focus if the phone allows it. Turn HDR video off `[estimate]`.
- Leave ordinary stabilisation on; avoid any mode that crops heavily `[verify]`.

**Set up the room**

- One room, roughly 10–40 m² `[estimate]`. Lights on and steady. Close curtains if windows blow out.
- Choose a room with nothing sensitive in view. The clip is uploaded to a hosted service, so take
  out or turn away anything you would not put there: documents and post, name plates and
  addresses, photos of people, whiteboards, and anything outside a window that identifies the
  place. If that cannot be done, use another room.
- No people or pets. Screens off. Cover or avoid large mirrors.
- Leave everything where you want it: the world keeps the room as filmed.
- Stand objects you may want to move later a hand's width clear of walls and of each other.
- Move nothing once recording starts.

**Walk**

- Go slowly: a shuffle, about a third of a metre a second.
- Travel sideways around the room. Do not stand and pan: a camera that only turns gives no depth.
- Three loops facing inward, then one facing the walls:
  1. chest height, about 1.4 m, level;
  2. head height, about 1.8 m, tilted down;
  3. low, about 0.7 m, tilted slightly up;
  4. chest height again, facing outward along the walls.
- Finish each loop where it started and overlap by a few steps.
- Make the four loops about the same length, and hold the phone at one steady height on loops 1
  and 4. The size of the world is set from the median height of the camera over the whole clip
  (`stages.py`), so the two chest-height loops must make up half of it.
- Keep some floor in the picture most of the time. The floor fixes which way is up and how big
  things are.
- Stay half a metre or more from anything. See every surface from at least three places.
- Two to four minutes in all, as one clip. If you must stop, start the next clip looking at
  something the last one already showed. A longer clip adds no detail: the scene file fixes how
  many frames are taken (240 in §6.1), so more minutes spread the same frames thinner.
- Record a second take. It is the spare.

**Write down**

- The height of the lens above the floor on the chest-height loops (1 and 4), in centimetres. It
  becomes `proxy.camera_height_m` in the scene file.
- One length measured with a tape, half a metre or longer (a door width, a table edge), and what it is.
- Phone model, lens, resolution and frame rate.

**Hand over**

- Watch the clip once from start to end before handing it over. If anything sensitive is in view,
  record again; do not upload it.
- Copy the original file, not a version sent through a messaging app. Keep the spare take too.
- Put it under `data/captures/` in the repository. That folder is ignored by git. The scene file
  names it with `capture.source.path`. Keep clips nowhere else in the repository. As a second
  guard, `.gitignore` lists `*.mp4`, `*.MP4`, `*.mov`, `*.MOV`, `*.avi`, `*.mkv` and `*.insv`.
- The shared capture registry does not take a phone clip yet (§2). When it does, the clip is
  registered there and named by ID. Nothing already on the drive is moved, renamed or deleted
  (ADR-020).

**What goes wrong, and what it looks like**

| Mistake | Result |
|---|---|
| Walking fast, or low light | blurred frames are dropped; gaps; cameras fail to register |
| Panning on the spot | cameras register but geometry is flat or folded |
| Bare walls filling the frame | registration breaks at that stretch |
| Loops not closed | the room drifts; walls doubled |
| Little floor in view | tilted or wrongly sized world |
| Something moved mid-capture | ghosts in the splat |
| Ultra-wide or 360 lens | refused, or bent geometry |

## 6. Design

### 6.1 Scene file

A new place is one file. Keys marked *new* do not exist today.

```yaml
# configs/scene/<name>.yaml
private: true                            # new: numbers-only results page, no image of the place (§6.5)
capture:
  source:
    kind: video
    capture: <registered capture ID>     # or  path: data/captures/<file>.mp4
                                         # or  paths: [data/captures/<a>.mp4, data/captures/<b>.mp4]
    device: iPhone 15, main camera       # new, optional: free text; the report prints it as stated
    target_frames: 240
    max_side: 1280                       # the guide's size; the code default stays 1024
    min_sharpness: 20.0                  # new: passed to ingest
    matcher: sequential
    camera_model: OPENCV                 # new: default stays SIMPLE_RADIAL
    undistort: auto                      # new: auto | true | false; default auto
  min_registered_frac: 0.9               # new
  preflight: enforce                     # new: enforce | report
recon: {max_steps: 7000, cap_max: 600000}
proxy: {segmenter: sam2, align: floor, metric_scale: camera_height, camera_height_m: 1.40}
                                         # with paths: add camera_height_clip: <clip file name> (new)
rollouts: {n_rollouts: 300}
eval:
  scale_check:                           # proposed for flat scenes in v1.1 (§6.6)
    name: door width
    metres: 0.82
    a: [{frame: "000120.jpg", xy: [412, 300]}, {frame: "000180.jpg", xy: [655, 310]}]
    b: [{frame: "000120.jpg", xy: [690, 305]}, {frame: "000180.jpg", xy: [930, 322]}]
```

`camera_height_m` is the height written down during the capture, not the default.

`private` (top level, default `false`) makes the results page numbers only (§6.5). `device` names the
phone and lens in the owner's words; the report prints it "as stated in the scene file" and checks
nothing against it.

Several clips of one place, for example loops at different heights, are named by `paths` (kind
`video` only), in the order they were walked. Exactly one of `capture`, `path` and `paths` is
given. Limit `paths` to compatible clips from the same device, lens and session. Matching
pixel dimensions alone cannot establish this. Under S6b, calibrate independent sessions
separately and check their transforms against the approved site.

With `paths`:

- `target_frames` is the total over all clips. One stride, `max(1, total frames ÷ target_frames)`,
  is shared by every clip, so each clip gives frames in proportion to its length.
- The kept frames go to one `frames/images/` folder, numbered without a gap in clip order.
  `frames/meta.json` lists each clip: path, name, sha256, frame count, frame rate, rotation,
  decoded size and the names of its kept frames.
- Clips that decode to different frame sizes are a source error (`capture-check` exits 2).
- COLMAP still fits one shared camera. A clip filmed with the phone turned the other way round
  shows in its own reprojection error (§6.4).
- A `paths` of one clip is allowed and gets the several-clip pre-flight report (§6.2); one clip is
  normally named by `path`.
- Clips held at different heights need one more key (amended 2026-11-26).
  `proxy.camera_height_clip` (new, optional) names the clip, by file name as `frames/meta.json`
  lists it (`IMG_1622.MOV`), whose height `camera_height_m` is. The metric scale then divides
  `camera_height_m` by the median height above the floor of that clip's cameras only. Unset, it
  divides by the median over every camera, as before. A name that is not a clip of the capture, a
  capture without clips, or a clip with no registered camera stops the proxy stage with an error
  (an unknown name lists the capture's clips).
- Whenever `frames/meta.json` lists clips, the proxy manifest records each clip's camera heights
  after scaling under `diagnostics.clip_heights`: name, number of cameras, and median, lowest and
  highest height in metres (4 places). These check the heights the owner noted for each loop
  (S4-A7 evidence).

### 6.2 Pre-flight

```
uv run world2 capture-check --scene <name> [--out out/preflight]
```

- CPU only. Decodes at most 240 frames per clip, shrunk to 640 px on the long side, so the
  two-minute limit holds for a four-minute 4K clip `[estimate]`. A check of several clips may take
  that long for each clip.
- Writes `out/preflight/<scene>/preflight.json` (schema `world2.preflight/1`): overall status and,
  per check, the value, the threshold and one plain sentence; `soft_runs` lists every soft stretch
  over the warn level (clip, start, end and length in seconds).
- Exit code 0 for pass or warn, 1 for fail, 2 for a configuration or source error.
- The [S6 projection check](S6-360-footage.md#62-projection) runs on every video before
  any flat resize, even with supplied poses or `preflight: report`. With a verified flat
  input, supplied poses skip quality checks. Otherwise `enforce` stops on a failed check
  before COLMAP and `report` records the quality failure and proceeds.

| Check | Measure | Warn | Fail `[estimate]` |
|---|---|---|---|
| Format | opens; duration, frame rate, size | under 60 s | does not open; `.insv` |
| Projection | dimensions, tags, declaration and export record | confirmed sphere needs S6 | unresolved or conflicting evidence, including undocumented 2:1 video within 2 % |
| Orientation | frame width and height as decoded (after the phone's rotation) | taller than wide (portrait): a portrait frame sees less to each side | no fail level |
| Frame count | frames kept after sampling and the blur filter | under 150 | under 80 |
| Sharpness | share of sampled frames below `min_sharpness` | over 20 % | over 40 % |
| Soft stretch | the longest run of consecutive sampled frames below `min_sharpness`, in seconds, per clip | over 2 s `[estimate]` | no fail level |
| Exposure | share of frames with over 10 % of pixels clipped | over 20 % | — |
| Overlap | median feature shift between neighbouring kept frames, as a share of image width | over 25 % | over 10 % of neighbour pairs have too few matches to link |
| Parallax | share of neighbour pairs explained by a pure rotation | over 50 % | over 80 %: "the camera turns but does not travel" |
| Loop | whether the last frames match the first | no match | — |
| Join (several clips only) | whether each clip shares matched views with the first clip, directly or through another clip | a clip with none: COLMAP may build a separate model for it | — |

For several clips (`paths`, §6.1) the report keeps one entry per check, adds the Join check and
lists each clip (name, duration, frame count, frames sampled, frames kept, blurred share, loop
status). Frames are sampled with the stride ingest shares across the clips. The rows are pooled
as follows, with the thresholds of the table:

- Format: every clip is checked. One clip that fails fails the row, the sentence naming it, and
  every other check is not checked. Otherwise the warning applies to the summed duration.
- Projection: every clip; the worst status, the sentence naming the clip.
- Orientation: every clip; warn when any clip is portrait, the sentence naming each portrait clip.
- Frame count: the sum of the frames kept in each clip.
- Sharpness, Exposure: each clip's share, weighted by the frames sampled from it.
- Soft stretch: measured inside each clip; the longest of any clip.
- Overlap, Parallax: neighbour pairs are taken inside each clip only, never across two clips; the
  pairs of all clips are judged together.
- Loop: tested in each clip. Warn when any clip warns, the sentence naming it; else pass when
  any clip passes.
- Join: up to 12 kept frames of each clip, evenly spaced, are matched against those of every
  other clip with the loop test's link rule. It never fails. It is not checked for a `paths` of
  one clip, and does not appear for `path` or `capture`.

The Orientation check is not run on a photo folder, which may mix orientations; the report marks
it not checked. The video decision is independent of the flat quality thresholds.
An ambiguous 2:1 video stops with export instructions. A documented 2:1 flat export
also requires `source.projection: pinhole`. S4 never processes a known sphere.

- Thresholds live in `configs/capture.yaml` under `preflight_thresholds:` (`preflight:` holds the
  mode); a scene file may override them key by key.
- Not detected: moving people, mirrors, something moved mid-capture. The guide covers these; the
  report says they were not checked.

### 6.3 Lens

The invariant stays: `cameras.json` is pinhole and is the only pose format downstream code reads.
The distortion is removed from the pictures, not carried in the camera.

1. COLMAP fits the model named by `camera_model`. The default stays `SIMPLE_RADIAL`, so existing
   scenes are unchanged. Phone and wide-lens scenes use `OPENCV` (two radial and two tangential
   terms). A fisheye model is a per-scene choice `[verify]`.
2. The stage computes `max_distortion_px`: the largest distance any pixel moves between the fitted
   model and a pinhole with the same focal length, at working resolution.
3. With `undistort: auto`, frames are undistorted when `max_distortion_px` exceeds 0.5 `[estimate]`.
   The undistorted frames replace the ingested ones for every later stage; `cameras.json` gets the
   new pinhole intrinsics and size; the crop keeps valid pixels only.
4. With `undistort: false` and `max_distortion_px` above 1.0 `[estimate]`, the stage fails:
   "lens distortion of N px would be ignored". This closes the silent path found in §2.
5. A fit whose two focal lengths differ by more than 10 % `[estimate]` (`focal_aspect` = fy ÷ fx
   outside 0.90 to 1.10) fails the stage in every `undistort` mode, before any resampling: "the
   fitted lens has unequal focal lengths". On square pixels such a fit is not physical; the usual
   cause is a level walk that only turns, which leaves one `OPENCV` focal length free (the
   rehearsal fitted fy/fx = 4.41, `docs/runbooks/phone-capture.md` section 9). The way out is
   `camera_model: RADIAL` (one focal length) or loops at more than one camera height. When both
   this and step 4 hold, this sentence is the one given.
6. The manifest records `camera_model`, the fitted parameters, `focal_aspect` (null for a model
   with one focal length), `max_distortion_px`, `undistorted`, the size before and after,
   `valid_area_frac` (output area ÷ source area) and `source_used_frac` (the share of the source
   frame the undistorted output samples).

Scenes whose poses are fetched or supplied (`pose_source: cameras_json | colmap_dir`, kind
`fetched`) skip steps 2–5 unless their camera file carries distortion terms. Of these only a
supplied COLMAP model (`colmap_dir`) can carry them; its camera names must then be the ingested
frame names. The `dataset` kind runs no lens step. Steps, limits and fields as built:
`docs/01-architecture.md` §6.1 (Lens).

### 6.4 Registration gate

- `registered_frac` = frames registered in the largest COLMAP model ÷ frames ingested.
- The gate applies when COLMAP fits the poses (kinds `video` and `photos` with `pose_source:
  colmap`); below `min_registered_frac` the stage ends `failed`. Supplied poses keep the earlier rule
  (`registered > 0`), as do the other kinds.
- On failure and on success the manifest carries: `registered_frac`, the number of models COLMAP
  produced, the size of each, the names of unregistered frames, and the mean reprojection error.
- The registry record gets the same counts. A failed run tells the operator which stretch of the
  walk was lost, by frame name.
- For several clips (`paths`, §6.1) the report also lists, per clip: frames ingested, frames
  registered, the registered fraction and the mean reprojection error of its registered frames.
  The failure message adds one line per clip, `<name>: <n> of <m> frames registered`. The gate
  stays the overall fraction above. All clips share one fitted camera, so a clip whose lens
  centre lies elsewhere (the phone turned the other way round) shows as a higher error for that
  clip.
- The mapper runs with COLMAP's stop at shared frames lifted (`max_model_overlap` 100000;
  COLMAP's default stops a model once it shares 20 registered frames with the models
  before it) and with at most 6 models (`max_num_models` `[estimate]`; the default is 50), so a
  later model can grow through every frame it links to. These are mapper settings, not
  thresholds: the fraction is still counted on the largest model, and a capture that maps into
  one model reads as before.
- No automatic retry. The message suggests, in order: `matcher: exhaustive`, a higher
  `target_frames`, the spare take.

### 6.5 The run

- `living_room` enables `recon.ordered_gradients`, `proxy.verify_floor_candidate` and `proxy.mask_guided_support`
  ([architecture §§6.2–6.3](../01-architecture.md#63-proxy)). A change of reconstruction mode
  requires a fresh checkpoint. Record both fitted and exported scores. The gate uses the fit.
  Recheck mobility and navigation on the resulting boxes. C3 B remains an opt-in exception.
- Before scale, compare a RANSAC plane that leaves too many sparse tracks below it with a
  lower, independently supported plane (ADR-057). Preserve the comparison in
  `diagnostics.floor_fit.candidate_check`. A changed alignment requires new proxy and downstream
  evidence. Check naming on those IDs. Use the [sampling audit](../../experiments/goal_sampling.py)
  to distinguish exhausted requests from failed drives. The planner still needs 20 completed
  goals for `M4.planning` under ADR-043 and ADR-054 D2.
- With `jepa_plan_eval.fill_missing_goals` enabled, compare the recorded `goal_sampling`
  and the full-precision endpoints and initial headings in every arm against the
  [replayed panel](../runbooks/living-room-verification.md#check-the-goal-panel-on-a-new-proxy).
  Keep the sampled count separate from completed drives and goals reached.
- With `jepa_plan_eval.route_guidance` enabled (ADR-060), all arms constrain CEM's first
  command using the map, known start, issued commands and remaining drive budget.
  The model chooses among feasible commands. Record how often it has a choice and
  how often the winner differs from the direct command. Keep the executed A* result
  separate. [Replay the controls](../runbooks/living-room-verification.md#check-route-guidance)
  to distinguish geometric feasibility from any measured benefit of learned ranking.
- Record the planning overrides in `jepa_plan_eval` metrics under `planner_settings`.
  The generated report names route guidance, goal replacement and the coverage setting.
  Name C3 B (ADR-054 D2) only for `living_room` with the coverage mask enabled at 0.005.
  Recover missing settings from the evaluated run's manifest. A conflict between the
  metrics and that manifest stops the report. Current scene YAML cannot establish the
  protocol of an earlier run.
- For a paired test, keep the predictor in the same mode on both sides (ADR-062).
  The held-out metrics must restore its incoming mode. Compare the model's actual
  choices separately from the physical replay of recorded commands. Report the
  first disagreement if the two runs differ.
- The S4 chain includes capture, recon, proxy, name_objects, rollouts, jepa_features,
  jepa_train, jepa_plan_eval, reloc_real and eval. The separate throughput workload
  stays outside the chain. No refiner runs.
- Judged by `uv run world2 acceptance --scene <name>` (S1): every gate with scope `scene` applies.
  Gates that need ground truth stay with SimRoom.
- New entries in the gate register for this step, `binding: false` until an ADR confirms them:
  `S4.registered_frac`, `S4.real_reloc_position`, `S4.real_reloc_rotation`, `S4.scale_error`,
  `S4.gpu_hours`. Since ADR-048 (2026-12-11, the owner's ruling C2 B) `S4.real_reloc_position` is
  judged only when the rendered control of §6.7 meets the same limit; otherwise it is `pending`
  (§6.7). The threshold and the logged status are unchanged.
- GPU-hours are summed by the report (`gpu_hours` in `eval/report.json`, a "GPU-hours" section on
  the page): `total` is the sum of `metrics.seconds` ÷ 3600 from the manifest of each of this
  scene's stages whose `configs/kaggle/<stage>.yaml` names an accelerator (`smoke`, `fetch_data`,
  `fetch_models` and `synthetic_dense_alignment` are not part of a scene's chain; `reloc_real`
  counts once its kernel configuration exists). Each stage's value is rounded to four places; the
  total sums the unrounded values. A stage with an accelerator whose manifest (with
  `metrics.seconds`) is not found is listed under `gpu_hours.not_found`, not counted. The gate
  `S4.gpu_hours` is judged only on a complete sum (ADR-045, 2026-12-09): when a stage the scene's
  evidence map declares is among the not-found ones (`gpu_hours.missing`), the total is a lower
  bound and the gate is `pending`, never pass or fail; a report without a declared chain is
  `pending` too. The threshold and the sum are unchanged. Since ADR-048 (2026-12-11, building
  ADR-046) a report that holds the chain it split by (`gpu_hours.chain`) is also `pending` when
  that chain and the evidence map's `stages` differ as sets ("declared chain changed since the
  report"): its list was made against another chain. A report without the chain is judged as
  before. Limits,
  stated on the page: it is stage time inside the kernel from the stage's last session (a resumed
  stage is under-counted), without kernel start-up or a kernel that was run again, counted as
  session time on one T4, not Kaggle's quota unit; the quota read before and after the chain is
  written in the session log beside it. One clean room chain took about 2.5 hours on a T4; the
  target for a new place is 6.
- The page has a "Capture" section when a capture manifest is found: the source ("own clip",
  "own clips (N)", "own photos" or "registered clip <ID>"; never a file path), the device as
  stated in the scene file, the lens (`camera_model`, the largest distortion in pixels, whether
  the frames were undistorted) and the share of ingested frames registered.
- **Source (ADR-025).** The scene is a fresh phone clip recorded to the guide in §5. The second
  option is a registered Insta360 clip in flat (single-lens) form. It is used in two cases: no
  fresh clip is available once slices 1–4 are built; or the fresh clip and its spare take both
  fail pre-flight or registration. A flat Insta360 clip is wide-angle, so it depends on the lens
  work in §6.3, and the one-third crop rule in §9 applies to it. 360 exports wait for S6. The
  report names the source and its lens.
- **Privacy on the free path (ADR-025).** The capture travels to Kaggle as a private dataset; the
  owner's go-ahead was given on 2026-11-14 (PRD §11 Q5). The room has nothing sensitive in view.
  A registered clip, if used, is looked through by the owner before upload. No image of the place
  enters git: no frame, splat, render or thumbnail. `docs/results/<scene>.md` carries numbers
  only. The field is the top-level `private: true` of the scene file (§6.1): the eval stage and
  `world2 report` read it, and the page then carries no image reference (no `![`, no image or
  video file name, no link to the page of images) and says so in one sentence; every number and
  table stays. A test fails when git tracks an image, clip or splat under a private scene's name.

### 6.6 Scale check

Use this method for the **v1.0 360° installation** (S6-R11, FR-H9), then across **all
own-place scenes in v1.1** (S4-R10, FR-F4). The historical S4 flat trial keeps its original
scope and logged `S4.scale_error`. This proposal changes no stored result.

1. Measure the camera height for the relevant clip and use it to set the reconstruction’s
   metric scale. Record a separate taped length, its endpoints and units. Keep that length
   out of calibration, alignment and scale fitting.
2. Mark both endpoints in at least two registered views taken from **different camera
   centres** with sufficient translation. For S6 check the source groups and separation.
   Two directions from one panorama or a turn in place cannot establish depth.
3. Triangulate the endpoints from `cameras.json`, apply `world_T_recon` and report the estimated
   and taped lengths in metres. Compute `scale_error = abs(estimated_m - taped_m) / taped_m`.
   The proposed target is ≤ 10 % `[estimate]`.
4. Leave missing or nonpositive references, invalid triangulation or missing scale evidence
   pending. Retain a measured miss and inspect the height and floor fit. Do not fit to
   the validation length. Passing a length check alone does not verify physical clearance.

### 6.7 Real-photo re-localisation

The question: given a real photo the splat was not trained on, does a search against the splat
find where it was taken?

- **Frames.** The frames reconstruction already holds out (every eighth). At least 10, spread over
  the walk.
- **Reference.** Each frame's COLMAP pose in the world frame. It is a reference, not ground truth.
- **Start.** The reference pose, pushed in the plane by a seeded random offset of 0.10–0.25 m and
  5–12°. Height, pitch and roll stay as in the reference.
- **Search.** The original grid remains the default for other scenes. On `living_room`,
  `reloc_real.search: sift_depth` (ADR-059) matches the observation against a render at
  the starting camera. It uses mutual SIFT matches, rendered depth and a robust fit of
  x, y and yaw. At least six matches must reproject within five pixels. Each accepted
  update must improve the mean absolute RGB error on a fresh render by more than
  0.1%. All fits stay within ±0.30 m per axis and ±15° of the initial estimate.
  If no proposal passes, score the start. Keep `gain_offset` off. Navigation uses
  its own search.
- **Retry rule (ADR-061).** Given at least one match, a failed first fit can use
  four map views 15 cm from the start along the two axes. Version 2 also checks
  an improving first fit with nonzero error if fewer than half the matches agree,
  or if its planar shift is under 3 cm or at least 30 cm. The original fit competes
  with all four alternatives on the same RGB error. Include the version and
  settings in the resume key.
- **Separate validation.** Freeze the solver before running the remaining validation
  views with `exclude_evenly_spaced=40`. Keep the two panels and all three arms
  separate. Count every row, including rejected corrections. The original solver
  used rendered trials on r1218, leaving 31 of its 71 validation views for a
  separate check. The retry change used failures on the 40-view t1218 panel.
  Evaluate it on the other 29 t1218 views and retain those measurements as taken.
  The two runs share source footage.
- **Error.** Planar distance and yaw difference between the result and the reference; median and
  worst over frames. Target: median ≤ 10 cm and ≤ 5° `[estimate]`.
- **Controls, reported beside the result.**
  1. The same protocol with a rendered frame in place of the real one. This is the method's own
     limit: with the default grid the search resolves 0.1 m and 5°, so the target sits close to it.
     The builder may add a finer pass for this evaluation; the configuration used is recorded.
     Built: after the default search (±0.3 m and ±15°, then its refine pass, which resolves 0.1 m
     and 5°), a second `relocalize` call starts from its result with `xy_m` 0.1 and `yaw_deg` 5.0,
     which resolves about 0.033 m and 1.7° (`fine: true`, the default of `configs/reloc_real.yaml`).
     For the grid every arm runs both passes and records them in `config.reloc` and `config.reloc_fine`. On the CPU
     stand-in (three SimRoom views, 64 × 48) this control reads a median of 0.015 m and 0.47°,
     worst 0.077 m and 0.75°.
     With depth localization every arm uses the same `config.sift_depth` settings.
  2. From a correct start the result must stay within 0.10 m and 5° of the reference.
- **Original grid finding.** The score compares pixels. A real photo and a render differ in exposure and
  white balance; a per-frame gain and offset fit may be needed. If it is added, it is
  added for both the real frames and the control. Settled on `living_room` (2026-12-04): the fit is
  built (`gain_offset`, off by default) and was not run. The rendered control, which has no exposure
  or white-balance difference, misses the position limit by about as much as the real photos (0.2316
  against 0.2242 m median), so the miss cannot be put on the photo's colour alone: the search from an
  offset start fails on its own render. This does not show that capture quality has no effect, since
  the splat behind the control comes from the same capture (reading corrected 2026-12-07, ADR-041).
  No re-run with the fit was made (ADR-041).
- Output: `artifacts/reloc_real/<scene>/real-reloc.json` (schema `world2.real-reloc/1`), written by
  the stage `reloc_real` (T4, after `proxy`) and read by the report and the acceptance report.
  The three arms (`real`, `control_rendered`, `control_no_offset`) each give median and worst
  position and yaw; the top-level medians are the `real` arm's. Fewer held-out frames than
  `min_frames` (10) give `status: too_few_frames`, no arm and null medians; the stage still ends
  `done`. Only the grid supports the optional colour fit. When enabled it applies to all arms.
- The position gate reads the control (ADR-048, 2026-12-11, the owner's ruling C2 B). The rendered
  control is the method's own limit, so a real median is read as a measurement of the capture only
  when the control meets the limit: `S4.real_reloc_position` names
  `control_key: arms.control_rendered.median_position_m` and is `pending` ("control misses the
  limit") when that median is over 0.10 m, and `pending` with the reason when it is absent, null or
  not a number. When the control meets the limit, the real median is judged against 0.10 m as
  before. `S4.real_reloc_rotation` carries no control: on `living_room` the rendered control met
  the rotation limit, and the rule was asked for the position gate only.
- Resume (2026-12-07, ADR-043): a stopped run is resumed only from a checkpoint
  (`real-reloc.progress.json`, key schema `world2.real-reloc-progress/2`) made from the same inputs:
  the same held-out images and world-frame cameras, the same proxy `splats.pt` and
  `scene_program.json`, the same renderer settings and the same recon settings (`downscale`,
  `max_image_side`, read from the recon manifest when it is found, otherwise from the repository
  config with a warning). A checkpoint of the first schema, or one whose key differs, is logged
  and left unused; the run starts again from frame 0. The record states `frame_indices`,
  `renderer_settings`, `recon_settings` and `input_fingerprint` (`docs/01-architecture.md` §6.5.2).
  The run of record on `living_room` (kernel v1) had no earlier output to resume from, so its
  rows do not depend on this fix.

### 6.8 Paid compute option (P2; no release; ADR-027)

Not development work. On 2026-11-16 the owner decided that development runs on the free Kaggle T4
and that nothing is built or spent for a paid GPU in the development plan (ADR-027). This section
is kept as a design note, so that the design does not block the option (PRD NFR-10). It belongs
to no release and no build slice, and it is outside every definition of done. Until 2026-11-16
it was called the private compute option and was placed in v1.1 (ADR-025; superseded in that
part).

- **When it may be taken up.** In two cases only. Both are defined by the owner (ADR-028).
  1. *The T4 cannot satisfy a GPU need of the product.* Its specs (for example its 16 GB of
     memory) or its performance (how long the work takes on it) fall short of something the
     product must do, written as a requirement in the PRD or a spec. The shortfall is shown on
     the T4 by a failed run or a measurement. An ADR names the need, the evidence and a cost
     cap, and the owner approves the spend. A shorter wait for the developer is not such a
     need.
  2. *Production: a commercial project that applies the product.* Its paid contract exists and
     carries the cost. A licence check on every model and dataset the project uses comes
     first `[verify]`.
- **Privacy.** On the free path the footage sits on a hosted service the team does not control.
  That is acceptable for a room with nothing sensitive in view, and for nothing else. During
  development the answer to a sensitive room is another room. A home, an office with papers
  out, or a client's site waits for case 2: a machine rented for the run and emptied after it.
- **What stays the same.** The stage commands, the stage order, the manifests, `find_input`, the
  artifact layout, time budgets and resume. A scene run on either path produces the same files
  and is judged by the same acceptance report.
- **What would be new.** A second runner beside `src/world2/kaggle`. It starts a rented GPU
  machine from a pinned image, puts the code on it from a git checkout, attaches storage that
  holds the capture and the artifacts, runs the stages, brings back manifests and reports, then
  stops the machine and removes the storage. Module name and layout are the builder's call.
- **Rules, whenever it is used.**
  - The free T4 stays the default and the reference. No gate, budget or published number depends
    on this path (NFR-1, NFR-10). A report produced on it says so, with the GPU type.
  - Hours on a faster GPU are not T4 hours. The ≤ 6 GPU-hour target (S4-R8) is judged on the T4;
    the paid path reports its own hours and its cost.
  - The API key lives in the operator's environment only: in no file under git, no kernel, no
    manifest and no log (NFR-4).
  - The capture and everything derived from it stay on storage in the owner's account and are
    removed when the run ends. The removal is noted in the session log. On this path nothing of
    the place goes to Kaggle. Results that leave the machine are numbers, manifests and hashes.
  - No image of the place enters git on this path either.
- **Notes for the day it is taken up.** These are not decisions. The ADR of case 1 or the
  contract of case 2 sets them.
  - Cost: about US$10 per scene `[estimate]`, refiner excluded. A clean room chain took about 2.5
    hours on a T4.
  - GPU: one card with at least the T4's 16 GB, so that scene settings carry over unchanged
    `[estimate]`.
  - Hosting tier, storage encryption, deletion guarantees and region are facts about RunPod to
    check against its current documentation before anything is built `[verify]`. The tier run
    in vetted data centres is the likely choice, not machines offered by individual hosts
    `[verify]`.
- **Done when (only if it is taken up).** One own-place scene runs capture → eval on the paid
  path with no stage code changed; its acceptance report passes the same scene gates as on the
  free path; the cost is recorded and under the cap; the storage is removed and the key appears
  in no tracked file.

## 7. Acceptance criteria

The checks below describe the original S4 trial. S4-A1 exercises the flat pre-flight.
[S6](S6-360-footage.md) tests spherical dispatch, grouped hold-out and installation scale.
[S6b-A3](S6b-phone-at-scale.md#7-acceptance-criteria) checks S4-R10 and S4-R12 in v1.1.

- [ ] **S4-A1** CPU: on a SimRoom clip the pre-flight passes; on a blurred copy it fails naming
      sharpness; on a 2:1 file it fails naming 360 footage; on a clip that only turns it warns or
      fails naming parallax. Each run takes under 2 minutes and writes `preflight.json`.
      State (2026-12-04): met on the CPU (`tests/test_preflight.py`). On the owner's four recordings
      pre-flight took 39.6 s to 209.3 s (at most 52 s a clip; `seconds` in the pulled pre-flight files
      under `out/capture/living_room/`).
- [ ] **S4-A2** CPU: SimRoom frames bent with a known radial term, then undistorted with that
      term, match the straight renders at ≥ 35 dB `[estimate]` inside the valid area; the written
      `cameras.json` holds pinhole fields only.
      State: met on the CPU (`tests/test_lens.py`).
- [ ] **S4-A3** CPU: given distortion above the limit and `undistort: false`, the stage fails and
      the message carries the pixel figure.
      State: met on the CPU (`tests/test_lens.py`).
- [ ] **S4-A4** CPU: given a sparse model with 80 % of frames registered, the stage ends `failed`
      and the manifest and registry record carry the fraction, the model sizes and the lost frame
      names; at 95 % it passes.
      State: met on the CPU (`tests/test_capture_registration.py`).
- [ ] **S4-A5** CPU: `min_sharpness`, `camera_model`, `undistort`, `min_registered_frac` and
      `preflight` set in a scene file reach the code that uses them.
      State: met on the CPU (`tests/test_lens.py`).
- [ ] **S4-A6** Existing scenes: `make check` and `make e2e-cpu` pass with no scene file changed.
      State: met; `make check` and `make e2e-cpu` pass on the branch head (2026-12-04).
- [ ] **S4-A7** Team capture: pre-flight ends pass, or warn with each warning accepted in the
      session log; `registered_frac` ≥ 0.9 `[estimate]`.
      State: met on the capture of record (fourth recording, two clips): pre-flight warn on `soft_run`
      (longest soft stretch 5.7 s), accepted in the session log of 2026-12-04 with the reason;
      `registered_frac` 0.9262 (565 of 610). The capture has one camera height (chest), not the guide's
      three; the runbook says why.
- [ ] **S4-A8** Team capture: the chain capture → eval completes with one new scene file and no
      scene-specific code; the acceptance report exists; each scene gate passes or is listed as
      failed with its evidence.
      State: the chain ran capture to eval on `living_room` with one new scene file and no
      scene-specific code; the acceptance report `docs/results/living_room.acceptance.json` exists and
      reads `fail`. The binding gate that fails is `M4.planning`: 0.0 from zero episodes (20 of 20
      requested goals skipped, every arm; `jepa_plan_eval` `success_rate`). Since 2026-12-07 (ADR-043)
      that reading is `pending`, not measurable, in a report made again; the stored report is kept. `M2.mjcf_settles` passes
      while object 51 moves 1.489 m and object 25 moves 0.114 m during the settle (`sim_sanity.moved`).
      Since ADR-048 (C4 B) the logged gate `M2.settle_displacement` reads the largest of these distances
      against 0.05 m `[estimate]`: a report made again from the same evidence reads it `fail` at 1.4886 m;
      the stored report has no row for it. Being logged, it changes no report's status. The M4 gates that
      pass were measured on rollouts confined to small pieces of floor (`docs/03` §4.8).
- [ ] **S4-A9** Team capture: re-localisation on ≥ 10 held-out real frames is reported with both
      controls; median ≤ 10 cm and ≤ 5° `[estimate]`, or the miss is recorded as a finding.
      State: measured on 40 held-out real frames with both controls (`real-reloc.json`): real 0.2242 m
      and 3.299° median; the logged position gate fails, rotation passes. The rendered control reads
      0.2316 m and 3.246° (it misses the position limit too); the no-offset control stays at the
      reference (median 0 m). Recorded as a finding (ADR-041).
      In the [r1218 follow-up](../results/living_room.localization.md) both logged checks
      passed on private T4. The new solver measured 1.64 mm and 0.017° on the original
      40 views, then 1.50 mm and 0.010° on the other 31. Both controls stayed within
      10 cm and 5° on every view. The full-run reports retain their original readings.
- [ ] **S4-A10** Summed GPU-hours ≤ 6 `[estimate]`, from manifests.
      State: 2.254 GPU-hours (`report.json` `gpu_hours.total`), under 6. The two failed proxy sessions
      (0.2872 h together) are stated beside it, not inside it (`docs/03` §4.8). The sum is complete
      for the declared chain: the five stages the stored report lists as not found are outside it
      (ADR-045). The stored report has no `gpu_hours.chain`, so the declared-chain check of ADR-046
      (built by ADR-048) compares nothing and the reading is unchanged.
- [ ] **S4-A11** No file from the capture is tracked by git, and no image of the place either
      (frame, splat, render or thumbnail); the results page carries numbers only; the Kaggle
      dataset is private; the session log records who looked through the clip before upload and
      that nothing sensitive was in view (ADR-025).
      State: met. `git ls-files` holds no capture file and no image of the place; the page carries
      numbers only; the capture dataset and every kernel are private (checked 2026-12-04); the owner's
      statement of 2026-12-03 covers the capture of record (session log, 2026-12-04).
- [ ] **S4-A12** `docs/results/<scene>.md` is generated; `docs/01` describes lens handling and the
      registration gate; the guide is a runbook; an ADR records the thresholds as measured.
      State: met by this branch: `docs/results/living_room.md` is generated; `docs/01` §6 describes lens
      handling and the registration gate; the guide is `docs/runbooks/phone-capture.md`; ADR-041
      (accepted 2026-12-07, a measurement record; it accepts neither S4 nor a threshold) records the
      thresholds as measured.
- [ ] **S4-A13** The report names the capture source (fresh phone clip, or registered flat clip)
      and its lens. If the second option was used, the session log says which of the two cases
      in §6.5 applied.
      State: met; the page's Capture section names the source (own clips, two), the device as the scene
      file states it, and the lens (`OPENCV`, largest distortion 9.9 px, undistorted). The second option
      was not used.

## 8. Build order

1. Scene-file plumbing and the registration gate, with tests (S4-A4, A5, A6). No GPU.
2. Pre-flight and tests (S4-A1).
3. Lens handling and tests (S4-A2, A3).
4. **Rehearsal** on a registered flat clip, CPU only: pre-flight, COLMAP, registration,
   distortion figures. It shows whether the lens path works on real wide-angle footage, and costs
   no GPU time and no new capture.
5. The team capture: a fresh phone clip recorded by the owner to the guide, in a room with
   nothing sensitive in view; looked through, then placed under `data/captures/` and named by
   `path` (or registered on the drive, once the registry takes phone clips; §2). If no fresh clip is available at this point, or
   it and its spare both fail, the rehearsal clip of slice 4 becomes the scene (§6.5), provided
   it passed the rehearsal and the owner has looked through it.
6. The chain on Kaggle; acceptance report; re-localisation (S4-A7 … A11, A13).
7. Docs, ADR (S4-A12). P1 items after the exit.
8. Share §6.6 with S6 for the v1.0 installation. Use S6b in v1.1 to verify scale across
   places (S4-R10) and phone-only setup at a second place (S4-R12), subject to the field hold.
   The paid compute option (S4-R14, §6.8) has no slice: it is not development work (ADR-027).

The owner recorded the trial in December. The original private upload decision remains
limited by ADR-025. Further field work is subject to the [current verification plan](../runbooks/living-room-verification.md).

## 9. Risks and open questions

| Risk or question | Response |
|---|---|
| Early phone attempts failed registration | The fourth recording passed this check. Keep all attempts in the pilot ledger and return a specific corrective action under S6b. |
| Undistorting a wide lens crops away much of the view | Report the size before and after. If more than a third is lost (measured as the smaller of the output-area share and the share of the source frame used), treat the clip as unsuitable and say so. |
| COLMAP loses a stretch of bare wall or a dark corner | The pre-flight overlap, soft-stretch and orientation checks, the guide, the spare take, `matcher: exhaustive`. |
| A level walk that only turns leaves one `OPENCV` focal length free; the fit registers every frame and is not physical | The lens step refuses a fit whose fy ÷ fx lies outside 0.90 to 1.10 (§6.3 step 5). The way out is `camera_model: RADIAL` (one focal length), or loops at more than one camera height. |
| Proxy defaults were tuned on two scenes; a cluttered real room may fail the object gates | Report the failures. Per-scene settings go in the scene file. No shared default changes on one scene's evidence. |
| Real photos differ from renders in exposure, so the photometric search misleads | The rendered-frame control separates method limit from real-photo gap; gain and offset fit if needed. |
| Rolling shutter and motion blur on a phone | Slow walking (guide); blur filter; not modelled. |
| Kaggle was unreachable from the development machine on 12–13 November | Blocks slice 6 only. Slices 1–5 proceed. |
| Total GPU time over 6 hours | Per-stage hours are in the report; the first cut is `n_rollouts`. |
| **Owner:** who records, and which room? | **Answered 2026-11-16 (ADR-027):** the owner records and chooses the room. The room must have nothing sensitive in view (ADR-025). |
| A phone clip cannot enter the capture registry | `scan` reads four fixed Insta360 folders and `.mp4` / `.insv` only (§2). Until the registry takes a folder for phone clips, the clip sits under `data/captures/` and the scene file names it by `path`. Registry support is the builder's call in slice 1. |
| No route yet takes an own clip into a Kaggle capture kernel | `configs/kaggle/capture.yaml` lists `world2-src` only, and the benchmark scenes arrive through `fetch_data`. Two routes for the builder in slice 6: run the capture stage on the development machine (it is CPU work) and promote its output to a private dataset; or attach a private dataset that holds the clip. The first sends frames and poses to Kaggle, not the original clip. **Taken (2026-11-26): the first route.** `world2 kaggle promote --from-dir <capture folder>` versions the folder as the private dataset `world2-capture-living-room`, without `colmap/database.db*` and `frames/distorted/`, and refuses when a staged text file holds an absolute local path (`docs/02-kaggle-orchestration.md`); `--subdir` and `--suffix` are refused with `--from-dir` (fix wave of 2026-12-05). |
| A clip saved outside `data/` is committed by mistake | Clips stay under `data/`, which is ignored whole. Since 2026-11-16 `.gitignore` also lists `*.mov`, `*.MOV` and `*.insv` beside `*.mp4`, on the owner's word, and the other spellings that `ingest` reads (`*.MP4`, `*.avi`, `*.mkv`). |
| A place with something sensitive in view cannot be captured during development | Accepted (ADR-027). It waits for production under a paid contract. |
| **Owner:** may the capture be uploaded to a private Kaggle dataset? | **Answered 2026-11-14 (ADR-025):** yes. |
| **Owner:** may rendered images of the place appear in `docs/results/` and the README? | **Answered 2026-11-14 (ADR-025):** no. No image of the place in git; numbers only. |
| A registered clip chosen as the second option shows something sensitive | The owner looks through it before any upload. If it does, it is not used; the step waits for a fresh clip. |
| The room turns out to hold something sensitive after upload | Delete the Kaggle dataset and the kernels' outputs, note it in the session log, record again elsewhere. Nothing is in git, so nothing there needs removing. |
| A paid GPU becomes the path every scene takes, or a cost of development | ADR-027, §6.8: it is not in the development plan. Each use needs a shortfall of the T4 against a GPU need of the product, recorded by ADR with a cost cap, or a commercial project's paid contract (ADR-028). The free T4 is the default and the reference; reports from the paid path are labelled; no gate depends on it. |
| **Owner:** cost cap, GPU and hosting tier for the paid compute option. | **Answered 2026-11-16 (ADR-027):** not set now. The ADR that starts a fallback, or the production contract, sets them. Notes in §6.8. |
| Where does 360° input belong? | ADR-052 gives the first installation to S6 in v1.0. Use stitched 360° MP4. PRD Q11 covers the choice of export. |
| Left out of the S4 fix wave (2026-12-05), before another scene runs the chain: what a plan evaluation with zero episodes reports, the free floor of the robot grid, and `random_navigation_timeline` recording `astar` when no path was found | The plan evaluation now logs how many goals it skipped and when no episode remains (log only). The status of a zero-episode evaluation and the gate's reading were the owner's question (ADR-039) and were decided on 2026-12-07 (ADR-043): the evaluation reports `not_measurable` with null rates and counts requested, sampled, completed, sampling-skipped and budget-unexecuted goals; `M4.planning` is judged only on 20 completed goals and reads `pending` with a reason below that; a run cut by the budget is `partial`. the free floor in a stage's output and the `astar` record are fixed before the next scene's chain. |
| Left out of the S4 fix wave, before a private scene runs `edit` or the refiner: the media filter of a private results page covers only the "All metrics" table | Widen the filter to every section that can name a media file before such a run. |
| Left out of the S4 fix wave, before `reloc_real` runs on a scene whose recon was pushed with overrides: the stage reads recon's file config, not the run's | Read the run's settings (its manifest) before such a run. |
| Left out of the S4 fix wave, before the next eval run of any scene: 20 bare `NaN` in the committed report JSON; the "not found" list names stages outside the scene's chain; the page's start-offset sentence is a constant and its arm names are copied | Fix the report writer and the page before that run, which regenerates them. |
| Left out of the S4 fix wave, once: `run_colmap` with real pycolmap is tested only through stand-ins | Run it once on a small synthetic clip, in a Kaggle session or a marked slow test. |
| Parked at the re-review of the S4 fix wave (2026-12-05), before `reloc_real` is re-run in a workspace, or with an earlier `reloc_real` output mounted, after the proxy, recon or capture changed: the resume key of `real-reloc.progress.json` names the scene, renderer, frame names and settings but not the map, and the file stays after a complete run, so the old rows would be written as a new record | Delete the progress file before such a re-run, or add the upstream identity to the key (or remove the file when a run completes). **Fixed 2026-12-07 (ADR-043):** the key now holds a content fingerprint of the images, cameras, splat and scene program and the effective renderer and recon settings; a checkpoint with another key, or of the first schema, is rejected with a logged reason and not deleted (§6.7). |

## 10. Calls made by the designer, and what is left to the builder

**Calls made**

- Distortion is removed from the frames; cameras stay pinhole. No renderer or contract changes.
- The registration fraction counts the largest model only.
- A failed pre-flight stops the stage by default; `report` mode exists for rehearsals.
- Re-localisation is tested in the plane, with the function the planner already uses.
- A rehearsal on existing footage comes before the fresh capture.
- The rule for when the second option replaces the fresh clip (§6.5). The owner set the order of
  the two options (ADR-025); the two cases are the designer's reading of "second option".
- The paid compute option is outside the development plan, and the two cases in which it may
  be taken up are the owner's definitions (ADR-027, ADR-028). The designer's additions: the
  shortfall is shown on the T4 and recorded by ADR with a cost cap, and a shorter wait for the
  developer is not a need of the product. If it is ever built, it is a second runner that
  reuses the stage commands (§6.8).
- New thresholds enter the gate register as non-binding until measured once and confirmed by ADR.

**Left to the builder**

- The undistortion call (pycolmap's own, or OpenCV with the fitted terms). Built: the maps come from
  `pycolmap.Camera` with the fitted model, and `cv2.remap` samples the frames (`capture/lens.py`).
- The feature matcher used by the overlap and parallax checks.
- How well depth localization transfers to a second place. The original colour fit stays off.
- The exact wording of each pre-flight sentence.
