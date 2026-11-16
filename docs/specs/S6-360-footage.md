# S6 — 360 footage input (roadmap step 6)

- **Status:** proposed 2026-11-14 (ADR-022); release v1.1; not started. The privacy rules for own-place captures were decided on 2026-11-14 (ADR-025). Thresholds tagged `[estimate]` await the owner
- **Last updated:** 2026-11-16
- **Related:** `docs/05-prd.md` (FR-H1 … FR-H8, FR-F4, FR-F5, NFR-1, NFR-4, NFR-5), `docs/specs/S4-phone-capture.md` (capture path, pre-flight, registration gate, scale check), `docs/specs/S1-audited-baseline.md` (gate register), `docs/01-architecture.md` (capture), `memory/DECISIONS.md` (ADR-020, ADR-022, ADR-025, ADR-027)

## 1. Intent

About half of the captures the team already has are 360 footage, and the pipeline refuses them.
This step lets a 360 video become a world through the same stages and the same gates as a phone
video. **A stitched 360 video goes in; pinhole frames and `cameras.json` come out; no stage after
capture knows the difference.**

## 2. Where things stand

| Piece | What exists | Gap |
|---|---|---|
| Registry | 22 captures: 10 raw `.insv` and 12 `.mp4`; at least one `.mp4` is a 7680 × 3840 equirectangular export (ADR-020) | None of the 360 captures can be used |
| `.insv` | Refused in `stage_capture`: "needs exporting first" | Stays refused in P0. Direct reading is P1 |
| Equirectangular `.mp4` | Accepted by its extension and read as a flat video | Wrong geometry, silently. The S4 pre-flight will refuse 2:1 footage |
| View cutting | — | No step turns a panorama into pinhole views |
| Poses | `run_colmap(..., single_camera=True, camera_model="SIMPLE_RADIAL")`; intrinsics are estimated | No fixed intrinsics; no grouping of views that share a centre. pycolmap 4.2.1 exposes `Rig`, `RigConfig` and `apply_rig_config` (names seen; behaviour `[verify]`) |
| Hold-out | Every `val_every`-th image, by image index | Views of one panorama would land on both sides of the split |
| Masks | — | COLMAP, reconstruction and metrics take no mask. The operator is in every panorama |
| Pre-flight, registration gate, scale check | Specified in S4, not built | They must understand panoramas |

## 3. Goals, non-goals, anti-goals

**Goals**

- A stitched 360 video becomes pinhole frames and `cameras.json` in the existing format.
- The views cut from one panorama are posed together.
- The hold-out never shares a panorama with training.
- The operator and the stick stay out of the world.
- One registered 360 capture passes the M1–M4 real-scene gates with only a new scene YAML.

**Non-goals**

- A spherical or fisheye camera model in the renderer. Every stage after capture keeps the pinhole
  `cameras.json` (NFR-5).
- Stitching. The camera maker's export does it. Reading raw `.insv` (two fisheye images) is P1.
- Removing people who walk through the scene. Only the operator is handled.
- 360 video as an output of the product.

**Anti-goals**

- Do not report a number from a split in which a held-out view shares a panorama with a training
  view.
- Do not let an equirectangular file pass as a flat video. Not even behind a warning.
- Do not change what a flat capture produces. Existing scenes must give the same outputs.
- Do not move, rename or re-encode files on the shared capture drive (ADR-020).

## 4. Requirements

All rows belong to release v1.1 (PRD §7).

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S6-R1 | Detect the projection of a video (`auto`), or take it from the scene file. | P0 | FR-H1 |
| S6-R2 | Cut each sampled panorama into pinhole views with exact, shared intrinsics and zero distortion. | P0 | FR-H2 |
| S6-R3 | Write `views.json` (`world2.views/1`): which panorama each frame came from, its direction and its masked fraction. `cameras.json` does not change. | P0 | FR-H1, FR-H4 |
| S6-R4 | Pose the views of one panorama together: a rig constraint where it works, a measured fallback where it does not. | P0 | FR-H3 |
| S6-R5 | Split train and held-out views by panorama. A test fails on leakage. | P0 | FR-H4 |
| S6-R6 | Mask the operator and the stick. COLMAP, reconstruction and image metrics ignore masked pixels. Views that are mostly masked are dropped. | P0 | FR-H5 |
| S6-R7 | The pre-flight check routes 2:1 footage to the 360 path and checks the pixel resolution of a cut view. | P0 | FR-H7 |
| S6-R8 | The registration gate counts panorama frames. | P0 | FR-H6 |
| S6-R9 | A rehearsal on a registered equirectangular clip, capture stage only, before any new recording. | P0 | FR-H6 |
| S6-R10 | One 360 scene runs from capture to report and passes the M1–M4 real-scene gates. | P0 | FR-H6, FR-F5 |
| S6-R11 | The scale check of S4 §6.6 passes on that scene. | P0 | FR-F4 |
| S6-R12 | A 360 capture guide (§5). | P0 | FR-H6 |
| S6-R13 | Read raw `.insv` directly: two fisheye images to pinhole views, no stitched export `[verify]`. | P1 | FR-H8 |
| S6-R14 | Mask the operator with a person segmenter where the geometric mask is not enough. | P1 | FR-H5 |
| S6-R15 | A single 360 photo as input. | v2.0 (S8) | FR-J9 |

## 5. 360 capture guide

For someone holding a 360 camera on a stick. Use it for new recordings. Captures already in the
registry were not made to this guide; the rehearsal (§6.9) shows which of them work.

**Set up**

- Mount the camera on a stick and hold the stick straight up, so the camera sits above your head.
  You then fall inside the cone below the camera that the pipeline masks out.
- Measure the height of the camera above the floor and keep it constant. It sets the scale.
- Record at the highest resolution the camera offers. Turn the lights on and keep them steady.

**Walk**

- Walk slowly, about one step per second. Do one loop of the room, then a second loop offset by
  half a metre.
- Stay at least 1 m from walls and furniture `[estimate]`. Things close to the camera fall on the
  stitch seam and come out doubled.
- Do not twist the stick. End where you began.
- 60 to 120 seconds is enough.

**Write down**

- The camera height.
- One length you measured with a tape, for example a door width, and where it is.
- The export settings, including the stabilisation mode.

**Hand over**

- Export a stitched 360 video: an equirectangular `.mp4`, twice as wide as it is high, at full
  resolution.
- Register it in the shared capture registry, or put it under `data/captures/`. Nothing on the
  shared drive is moved or changed.

| Mistake | Result |
|---|---|
| Camera at chest height in front of you | You fill a quarter of every panorama; needs the yaw mask, loses views |
| Walking close to furniture | Doubled edges at the stitch seam; poor registration there |
| Handing over the raw `.insv` | Refused until S6-R13 lands; export it first |
| Low-resolution export | Each cut view is too coarse; the pre-flight fails it |
| Camera height not written down | No metric scale; the scale gate stays `pending` |

## 6. Design

### 6.1 Scene file

```yaml
# configs/scene/<name>.yaml
capture:
  source:
    kind: video
    capture: <registered capture ID>     # or  path: data/captures/<file>.mp4
    projection: auto                     # new: auto | equirectangular | pinhole
    target_frames: 120                   # panorama frames, not views
    min_sharpness: 20.0
    matcher: sequential
    camera_model: PINHOLE                # cut views are ideal pinholes
    undistort: false                     # nothing to undistort
    views:                               # new: how each panorama is cut
      size: 960                          # square views, in pixels
      fov_deg: 90
      rings:
        - {pitch_deg: 0, count: 8}       # level ring
        - {pitch_deg: -45, count: 4}     # tilted down, for the floor
    mask:                                # new: what is kept out
      nadir_deg: 35                      # half-angle of the cone below the camera
      operator_yaw_deg: null             # or [centre, width] when the camera is held in front
      skip_view_above: 0.5               # drop a view when more than half of it is masked
    rig: auto                            # new: auto | rig | independent
  min_registered_frac: 0.9               # counted in panorama frames
  preflight: enforce
recon: {max_steps: 7000, cap_max: 600000}
proxy: {segmenter: sam2, align: floor, metric_scale: camera_height, camera_height_m: 1.90}
rollouts: {n_rollouts: 300}
eval:
  scale_check: {...}                     # S4 §6.6; P0 in v1.1
```

Every number in `views` and `mask` is an `[estimate]`. A scene file with no `projection` key means
`pinhole`, so existing scenes do not change.

### 6.2 Projection

- `auto`: a frame whose width ÷ height is 2 within 2 % is equirectangular. A spherical metadata tag
  in the container, where present, confirms it `[verify]`.
- `equirectangular` or `pinhole` in the scene file overrides the detection. `pinhole` on a 2:1 file
  is honoured and logged as a warning: some flat footage really is 2:1.
- `.insv` is refused as today, with a message that names the export step, until S6-R13 lands.
- The projection and how it was decided go into the capture manifest.

### 6.3 Cutting views

A panorama stores one colour per direction. A pinhole view of size `w × h` with field of view `fov`
has focal length `f = (w / 2) / tan(fov / 2)` and its centre at `(w / 2, h / 2)`. For each pixel of
the view:

1. form the ray `K⁻¹ · (u, v, 1)` in the view's axes (OpenCV: x right, y down, z forward);
2. rotate it into the panorama's axes with the view's yaw and pitch;
3. take longitude `atan2(x, z)` and latitude `asin(y / |ray|)`;
4. sample the panorama at `((lon / 2π + 0.5) · W, (lat / π + 0.5) · H)`.

Points that follow from this:

- All views share one set of intrinsics, known exactly. Nothing is estimated, and the lens handling
  of S4 §6.3 reads zero distortion.
- A 7680-pixel-wide panorama gives about 1,920 pixels across a 90° view. Views are sampled with an
  area filter when the target size is smaller, so they are not aliased.
- The default layout is 12 views per panorama: a level ring of 8 and a tilted ring of 4. Views that
  the mask mostly covers are dropped (§6.5). A ring that looks up is optional.
- Frames are named `p<panorama>_v<view>.jpg`. `views.json` records the rest:

```json
{
  "schema": "world2.views/1",
  "projection": "equirectangular",
  "source": {"width": 7680, "height": 3840},
  "layout": {"size": 960, "fov_deg": 90, "rings": [{"pitch_deg": 0, "count": 8}, {"pitch_deg": -45, "count": 4}]},
  "frames": {
    "p000120_v00.jpg": {"panorama": "p000120", "view": 0, "yaw_deg": 0, "pitch_deg": 0, "masked_frac": 0.03}
  },
  "skipped": {"p000120_v10.jpg": "masked_frac 0.62"}
}
```

`cameras.json` keeps its format and stays the only pose file later stages read.

### 6.4 Poses

The views of one panorama share one centre and have known rotations between them. Two ways to use
that:

- **Rig (preferred).** COLMAP treats the views of a panorama as one rig frame: one pose per
  panorama, relative rotations fixed, zero offset between views. `rig: rig` asks for it;
  `rig: auto` tries it and falls back. Whether pycolmap 4.2.1 supports this for cut views is
  `[verify]`; the rehearsal settles it.
- **Independent (fallback).** Every view is an ordinary image with fixed, shared intrinsics. After
  mapping, the spread of the view centres inside each panorama is measured. It should be near zero;
  FR-H3 targets a median ≤ 2 cm `[estimate]`. The manifest records the spread.

Either way:

- Intrinsics are fixed, not refined. `run_colmap` needs an option for that.
- Matching pairs are: the same direction in neighbouring panoramas, neighbouring directions inside
  one panorama, and loop closure. A plain sequential matcher does not give these pairs unless the
  frame order is chosen with care; an explicit pair list is the clean answer `[verify]`.
- Masked pixels give no features (§6.5).
- The capture manifest records the registered fraction in panorama frames and in views, the centre
  spread, and the reprojection error binned by view yaw. The last one shows the stitch seams.

### 6.5 Keeping the operator out

- **Nadir cone.** Everything within `nadir_deg` of straight down is masked: stick, hand, head and
  shoulders when the stick is held up. This works whenever the export keeps "down" down.
- **Operator sector.** With the camera held in front, a yaw sector `[centre, width]` is masked. It
  is only valid if the export does not re-orient the panorama from frame to frame. Some
  stabilisation modes do `[verify]`; the guide asks for the mode to be written down.
- **Skipped views.** A view masked beyond `skip_view_above` is not written.
- **Where masks apply.** One mask image per frame, beside the frames. COLMAP extracts no features
  there. The reconstruction loss ignores those pixels: this is new, since the trainer takes no mask
  today. Segmentation ignores them. Image metrics on held-out views are computed on unmasked pixels
  only, and the report says so.
- The masked fraction of the whole capture is in the manifest and the report.

### 6.6 Hold-out by panorama

- The unit is the panorama. Held-out panoramas are every `val_every`-th panorama; all of their views
  are held out together.
- The trainer and the evaluation read the grouping from `views.json`. With no `views.json`, the
  split is by image index as today, so flat scenes do not change.
- The split identity (which panoramas) goes into the recon manifest.
- A CPU test builds a split and fails if any panorama has views on both sides.

### 6.7 Pre-flight for 360 footage

This extends `world2 capture-check` from S4 §6.2. On equirectangular input:

| Check | Measure | Warn | Fail `[estimate]` |
|---|---|---|---|
| Projection | width ÷ height, metadata | forced `pinhole` on a 2:1 file | `.insv` |
| View resolution | panorama width × `fov_deg` ÷ 360 | under 960 px | under 640 px |
| Sharpness, exposure | as S4, on the level ring | as S4 | as S4 |
| Overlap, parallax, loop | as S4, on the forward view | as S4 | as S4 |
| Masked fraction | share of pixels masked | over 30 % | over 50 % |

The S4 row "2:1 → not supported" becomes "2:1 → 360 path". Thresholds live in
`configs/capture.yaml` under `preflight:`.

### 6.8 The run and its gates

- Stages are the same as S4 §6.5: capture → recon → proxy → name_objects → rollouts →
  jepa_features → jepa_train → jepa_plan_eval → eval. No refiner.
- Judged by `uv run world2 acceptance --scene <name>`. The M1–M4 gates apply as written. On a 360
  scene the image metrics use unmasked pixels of held-out panoramas; the ADR at the step exit
  records this as the protocol for this kind of input.
- New entries in the gate register, all `binding: false` until that ADR: `S6.view_roundtrip_psnr`,
  `S6.registered_frac`, `S6.centre_spread`, `S6.holdout_leak`, `S6.view_px`, `S6.masked_frac`,
  `S6.gpu_hours`.
- Metric scale comes from `camera_height_m`, the height of the camera on the stick. The scale check
  is S4 §6.6, with the two ends of the taped length marked in two cut views.
- About 100 panoramas give about 1,000 views `[estimate]`, several times a phone scene. COLMAP time
  and the number of reconstruction steps are measured in the rehearsal, and the frame budget is set
  from that. Target: ≤ 6 GPU-hours from capture to report `[estimate]`.
- The capture goes to Kaggle as a private dataset. The owner allowed private uploads on
  2026-11-14, under the rules of ADR-025, which apply here as in S4 §6.5: nothing sensitive in
  view, the clip looked through by the owner before upload, and no image of the place in git. A
  360 camera sees the whole room and the person holding it, so the look-through covers every
  direction, not only the forward view. A place that fails this test is not captured during
  development; it waits for production under a paid contract (ADR-027, S4 §6.8).

### 6.9 Rehearsal

Before anyone records anything new, run the capture stage alone on one equirectangular clip that
is already registered. It answers, at the cost of one short kernel:

- does the rig constraint work, and what is the centre spread without it;
- what fraction of panoramas registers;
- how large the reprojection error is at the stitch seams;
- how long COLMAP takes for the chosen frame budget;
- whether the export's stabilisation mode breaks the yaw mask.

The result decides the view layout, the frame budget and whether a new recording to the guide is
needed.

### 6.10 Raw `.insv` (P1)

An `.insv` file holds two fisheye videos `[verify]`. Reading it directly would skip the stitch and
its seams: each fisheye image becomes pinhole views through a fisheye camera model, and the two
lenses form a rig with a known baseline. The layout of the file, the lens calibration and the
quality against the stitched path are all `[verify]`. It is built only after the stitched path has
passed.

## 7. Acceptance criteria

- [ ] **S6-A1** CPU: a synthetic 2:1 video is detected as equirectangular and a 16:9 one as
  pinhole; a forced `pinhole` on a 2:1 file is honoured with a warning; `.insv` is refused with a
  message that names the export step.
- [ ] **S6-A2** CPU: on a synthetic panorama of SimRoom, every cut view matches the directly
  rendered view at ≥ 35 dB PSNR `[estimate]`, and its intrinsics equal the analytic values.
- [ ] **S6-A3** CPU: `views.json` validates against `world2.views/1`; frame names and contents are
  the same on two runs.
- [ ] **S6-A4** CPU: given per-view poses of synthetic panoramas with known noise, the centre
  spread is computed correctly; with the rig constraint the views of a panorama share one centre.
- [ ] **S6-A5** CPU: a split built from `views.json` has no panorama on both sides; a planted leak
  fails the test.
- [ ] **S6-A6** CPU: masks follow the configured cone and sector; a view masked beyond the limit is
  skipped; garbage written into masked pixels does not change the reconstruction loss or the image
  metrics.
- [ ] **S6-A7** CPU: `capture-check` on a synthetic panorama video passes and names the projection;
  on a low-resolution one it fails naming the view resolution.
- [ ] **S6-A8** CPU: flat scenes are untouched: SimRoom and the existing scene files produce the
  same capture outputs, and `make check` and `make e2e-cpu` pass.
- [ ] **S6-A9** Rehearsal: the capture stage ran on a registered equirectangular clip; registered
  fraction, centre spread, seam error and COLMAP time are in an inspected manifest.
- [ ] **S6-A10** Real run: one 360 scene goes from capture to report with only a new scene YAML;
  ≥ 90 % of panorama frames are registered `[estimate]`; the M1–M4 real-scene gates pass; the run
  costs ≤ 6 GPU-hours `[estimate]`.
- [ ] **S6-A11** Real run: the scale check is within 10 % `[estimate]`.
- [ ] **S6-A12** The results page is generated, labelled as a 360 capture, and states that image
  metrics use unmasked pixels; the ADR at the step exit confirms or changes the `[estimate]`
  thresholds and records that protocol.

## 8. Build order

1. Projection detection, the view cutter, `views.json` and the synthetic panorama fixture
   (S6-A1 … S6-A3).
2. Hold-out by panorama, and mask support in the trainer and the image metrics (S6-A5, S6-A6).
3. Poses: fixed intrinsics, the pair list, rig or fallback, centre spread (S6-A4).
4. Pre-flight for 360 footage, gate-register entries, the guide (S6-A7, S6-A8).
5. Rehearsal on a registered clip (S6-A9).
6. The 360 scene, end to end (S6-A10).
7. Scale check, results page, ADR (S6-A11, S6-A12). P1 items after the exit.

Slices 1–3 need nothing from step 4 and no GPU. Slice 4 extends the S4 pre-flight and waits for
it. Slices 5–7 need Kaggle and the owner's choice of capture (PRD §11 Q11).

## 9. Risks and open questions

| Risk or question | Response |
|---|---|
| Stitch seams and parallax near the camera break matching | The guide keeps things ≥ 1 m away. Reprojection error is reported by yaw. The rehearsal measures it before any new recording. |
| The rig constraint does not work for cut views in pycolmap `[verify]` | The independent fallback is specified and measured (S6-R4). |
| Stabilisation re-orients each panorama, so the yaw mask points the wrong way `[verify]` | Prefer the stick-up pose, which needs only the nadir cone. Record the export mode. |
| About 1,000 views make COLMAP and reconstruction slow | Pair list instead of exhaustive matching; frame budget set from the rehearsal; `TimeBudget` and resume as for every stage. |
| The registered captures were not recorded to the guide | The rehearsal says which ones work. A new recording is the fallback. |
| Image metrics on unmasked pixels are a protocol detail the M1 gate text does not mention | Stated on the results page and recorded by the ADR at the step exit. |
| A geometric mask misses the operator's arms or shadow | Reported as masked fraction and visible in the held-out renders; a person segmenter is P1 (S6-R14). |
| **Owner:** which registered capture is the v1.1 scene, and does it have a known length for the scale check? | PRD §11 Q11. Default: a registered equirectangular `.mp4`; the stick height sets the scale; the scale check needs one taped length from that place. |
| **Owner:** export `.insv` files, or make direct reading P0? | PRD §11 Q11. Default: export. |

## 10. Calls made by the designer, and what is left to the builder

**Calls made**

- Panoramas are cut into pinhole views. The renderer does not learn a spherical camera. This keeps
  `cameras.json` and every stage after capture as they are.
- Stitched equirectangular `.mp4` is the P0 input; raw `.insv` is P1.
- Grouping lives in a new sidecar, `views.json`. `cameras.json` is not extended.
- The hold-out unit is the panorama.
- The operator is removed by geometry first; a segmenter comes later if needed.
- A rehearsal on an existing clip comes before any new recording.
- New gate IDs are logged, not binding, until the ADR at the step exit.

**Left to the builder**

- The view layout: number of views, field of view, whether to add a ring that looks up.
- Rig or independent poses, decided by the rehearsal.
- The exact pair list and the loop-closure method.
- The sampling filter of the cutter.
- Mask angles, and the limit for skipping a view.
- The number of reconstruction steps for about 1,000 views.
