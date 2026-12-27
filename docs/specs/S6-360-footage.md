# S6 — Managed 360° installation (roadmap step 6)

- **Status:** proposed v1.0 installation under [ADR-052](../../memory/DECISIONS.md#adr-052--360-first-for-installation-phones-for-scale-2026-12-16), with the changes of [ADR-053](../../memory/DECISIONS.md#adr-053--installation-and-pilot-exits-2026-12-16). The owner accepted the release scope on 2026-12-16 ([ADR-054](../../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)), not this spec. Projection routing and extraction have synthetic CPU evidence. [Source-level hold-out and pixel masking](../results/s6-sprint2.md) also passed on T4 with supplied poses. [Sprint 3](../results/s6-sprint3.md) recovered shared poses and scale on a synthetic walk. Field installation remains open. Thresholds tagged `[estimate]` await confirmation.
- **Last updated:** 2026-12-24 (export-only staging, marker check and failure reporting), 2026-12-23 (local export-only experiment), 2026-12-21 (synthetic report and handoff), 2026-12-20 (private synthetic rehearsal, motion checks, independent scale, fixed poses, source-level split and valid pixels), 2026-12-19 (projection routing and calibrated views), 2026-12-17 (door-width sensitivity), 2026-12-16 (internal zone accepted by ADR-054, opening accuracy, compute and handoff)
- **Related:** [PRD](../05-prd.md) FR-H1–H9, NFR-1/3/4/5 · [S4](S4-phone-capture.md) flat control and scale method · [S5](S5-browser-viewer.md) replay · [S6b](S6b-phone-at-scale.md) phone expansion · [Evaluation plan](../03-eval-plan.md) · ADR-020, ADR-025, ADR-027

## 1. Intent

v1.0 installs **one measured zone** for internal use. The project owner is the site owner.
A trained operator delivers a private simulation, replay and coverage gaps. The living room
is the zone (ADR-054). The [complex-zone claim](../05-prd.md#proposed-zone-definitions)
remains untested. Staff can later check specific areas with phones.

Use a registered stitched equirectangular MP4 for acceptance. Convert it into pinhole views,
retain their shared source and honour that grouping in reconstruction and evaluation.
A flat Insta360 clip, a single panorama or a Mip-NeRF 360 benchmark cannot demonstrate this
workflow. S4 remains a separate flat control. It can use the same physical place.

## 2. Where things stand

| Piece | What exists | Gap |
|---|---|---|
| Registry | 22 captures: 10 raw `.insv` and 12 `.mp4`; at least one `.mp4` is a 7680 × 3840 equirectangular export (ADR-020) | An eligible export and permission for rehearsal remain open |
| `.insv` | The reader asks for a stitched MP4 | Stays refused in P0. Direct reading is P1 |
| Equirectangular `.mp4` | All video entry points check projection before flat ingest (ADR-064) | Verify the stitched field export |
| View cutting | `world2 cut-views` produces calibrated crops and a verified `world2.views/1` index | Exercise the physical export under Q11 |
| Poses | Fixed PINHOLE rig and independent fallback solved a synthetic walk (ADR-068) | Field comparison and measured fallback spread remain open |
| Hold-out | Reconstruction and evaluation group registered crops by original source and check their split digest (ADR-066) | Supplied synthetic poses only. The real walk needs shared poses and a verified scale |
| Masks | COLMAP, reconstruction, object fitting, naming and evaluation use the verified per-view masks (ADR-067) | Confirm the actual export orientation and inspect the handoff for visible people or equipment |
| Pre-flight, registration gate, scale check | Synthetic walk and turn tested with held-out lengths and per-opening uncertainty (ADR-069) | Field measurements and private handoff remain open. |

## 3. Goals, non-goals, anti-goals

**Goals**

- A stitched 360 video becomes pinhole frames and `cameras.json` in the existing format.
- The views cut from one panorama are posed together.
- The hold-out never shares a panorama with training.
- The operator and the stick stay out of the world.
- One registered 360 capture passes the M1–M4 real-scene gates with only a new scene YAML.
- A reviewer can trace the private site revision to the walk, scale evidence, gaps and replay.

**Non-goals**

- A spherical or fisheye camera model in the renderer. Every stage after capture keeps the pinhole
  `cameras.json` (NFR-5).
- Stitching. The camera maker's export does it. Reading raw `.insv` (two fisheye images) is P1.
- Removing bystanders. Stop if people or sensitive areas are visible. Check all directions.
- Joining independent phone sessions, public sharing or live updates. S6b owns reviewed
  phone checks in v1.1.
- 360 video as an output of the product.

**Anti-goals**

- Do not report a number from a split in which a held-out view shares a panorama with a training
  view.
- Do not let an equirectangular file pass as a flat video. Not even behind a warning.
- Do not change what a flat capture produces. Existing scenes must give the same outputs.
- Do not move, rename or re-encode files on the shared capture drive (ADR-020).

## 4. Requirements

The P0 rows belong to v1.0. R13 and R14 are v1.1 P1. R15 is a v2.0 research option.

| ID | Requirement | Pri | PRD | Acceptance (§7) |
|---|---|---|---|---|
| S6-R1 | Detect the projection of a video (`auto`), or take it from the scene file. | P0 | FR-H1 | S6-A1, S6-A8 |
| S6-R2 | Cut each sampled panorama into pinhole views with exact, shared intrinsics and zero distortion. | P0 | FR-H2 | S6-A2 |
| S6-R3 | Write `views.json` (`world2.views/1`): which panorama each frame came from, its direction and its masked fraction. `cameras.json` does not change. | P0 | FR-H1, FR-H4 | S6-A3, S6-A5 |
| S6-R4 | Pose the views of one panorama together: a rig constraint where it works, a measured fallback where it does not. | P0 | FR-H3 | S6-A4, S6-A9, S6-A10 |
| S6-R5 | Split train and held-out views by panorama. A test fails on leakage. | P0 | FR-H4 | S6-A5, S6-A13 |
| S6-R6 | Mask the operator and the stick. COLMAP, reconstruction and image metrics ignore masked pixels. Views that are mostly masked are dropped. | P0 | FR-H5 | S6-A6, S6-A13, S6-A14 |
| S6-R7 | Use projection evidence and pre-flight to distinguish stitched 360° from flat video. Check resolution and translation. | P0 | FR-H7 | S6-A1, S6-A7, S6-A13 |
| S6-R8 | Count sampled source panoramas once each. Record accepted, skipped and unregistered frames. | P0 | FR-H6 | S6-A10, S6-A13 |
| S6-R9 | A rehearsal on a registered equirectangular clip, capture stage only, before any new recording. | P0 | FR-H6 | S6-A9 |
| S6-R10 | Run one registered 360° scene from capture to report and pass M1–M4 on its own evidence. | P0 | FR-H6 | S6-A10, S6-A12 |
| S6-R11 | Verify scale under S4 §6.6 from translated centres. Check opening widths independently for simulated clearance (§6.8). | P0 | FR-H9 | S6-A11 |
| S6-R12 | An operator can follow the 360° guide (§5) and identify gaps before handoff. | P0 | FR-H6 | S6-A14 |
| S6-R13 | Read raw `.insv` directly: two fisheye images to pinhole views, no stitched export `[verify]`. | P1 | FR-H8 | v1.1 option |
| S6-R14 | Mask the operator with a person segmenter where the geometric mask is not enough. | P1 | FR-H5 | v1.1 option |
| S6-R15 | A single 360 photo as input. | v2.0 (S8) | FR-J9 | S8 option |
| S6-R16 | Hand over a private revision linking capture, scale, openings, gaps, program, replay, operator time, retakes and cost. | P0 | FR-H9 | S6-A14 |

## 5. 360 capture guide

Use this guide for an authorized installation after rehearsal (§6.9). Confirm who may record
and review the zone, when the material will be deleted and which areas are excluded. Walk
the route without recording first. Avoid bystanders, screens and other sensitive details
in every direction, including reflections. Narrow the zone or stop if privacy is uncertain.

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
- Walk through overlapping viewpoints with visible sideways displacement. Turning in place
  provides no triangulation baseline. Pass the ends of the taped reference from at least two
  positions and revisit fixed landmarks at the start and end of the route.
- Keep the stick upright. Aim for 60–120 seconds `[estimate]` and inspect coverage. Record
  blind spots, inaccessible areas and moving objects for review.

**Write down**

- The camera height.
- A taped reference length and its endpoints. Also record the narrowest clear width and
  uncertainty for each opening used in a simulated clearance decision.
- The export settings, including the stabilisation mode.
- The opaque site and zone IDs, capture time, camera and lens, intended coverage, fixed
  reference features, permission scope and gaps. Keep the reference measurement separate
  from geometry fitting.

**Hand over**

- Export a stitched 360 video: an equirectangular `.mp4`, twice as wide as it is high, at full
  resolution.
- Review the full sphere privately before upload. Preserve the original. Use a local
  `data/captures/` path for development or resolve a registered export by ID for the run.
  Trace a new export to its source hash and settings. Leave shared-drive originals intact.

| Mistake | Result |
|---|---|
| Stationary sweep or one still | Missing translation. Walk across the zone and include the measured reference again. |
| Camera at chest height in front of you | You fill a quarter of every panorama; needs the yaw mask, loses views |
| Walking close to furniture | Doubled edges at the stitch seam; poor registration there |
| Handing over the raw `.insv` | Refused until S6-R13 lands; export it first |
| Low-resolution export | Each cut view is too coarse; the pre-flight fails it |
| Camera height not written down | No metric scale; the scale gate stays `pending` |

## 6. Design

### 6.1 Scene file

The capture stage supports one confirmed, documented stitched export. The spherical solver
uses fixed intrinsics and explicit pairs even when a flat matcher is configured. Use
the measured height and a separate, independent taped length for the actual scene.

```yaml
# configs/scene/<name>.yaml
private: true
synthetic: false                         # authorized field inputs only
cpu_stages: false                        # field chain with the planned accelerator stages
capture:
  source:
    kind: video
    capture: <registered capture ID>     # or  path: data/captures/<file>.mp4
    projection: auto                     # auto | equirectangular | pinhole
    provenance:                          # private record of the particular export
      projection: equirectangular
      note: <documented export settings>
      original_sha256: <digest of the source recording>
      export_sha256: <digest of this MP4>
    target_frames: 120                   # sample source panoramas before cutting views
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
      yaw_stable: null                   # set true only after checking the export, required for a sector
      skip_view_above: 0.5               # drop a view when more than half of it is masked
    rig: auto                            # auto | rig | independent
  min_registered_frac: 0.9               # counted in panorama frames
  preflight: enforce
recon: {max_steps: 7000, cap_max: 600000}
proxy: {segmenter: sam2, align: floor, metric_scale: camera_height, camera_height_m: 1.90}
rollouts: {n_rollouts: 300}
eval:
  scale_check:                           # S4 §6.6 method, P0 for this installation
    name: door width
    metres: 0.82                         # example only
    a: [{frame: p000012_v00.jpg, xy: [260, 360]}, {frame: p000026_v01.jpg, xy: [330, 360]}]
    b: [{frame: p000012_v00.jpg, xy: [540, 362]}, {frame: p000026_v01.jpg, xy: [610, 360]}]
```

The view and mask settings are `[estimate]`. The length and pixel marks above illustrate
the format. Never copy them into evidence. Existing flat scenes retain their current outputs.

### 6.2 Projection

`world2 capture-check` and the capture stage decide from the decoded dimensions, the
container tags or spherical side data exposed by FFmpeg, and the private scene record.
This includes `GSpherical:ProjectionType`. The standalone flat writer also checks
projection. A width within 2 % of twice the height, including both endpoints, marks a
candidate. When the decoder rotates by a quarter turn, check both the encoded and
displayed dimensions. Only a correctly oriented panorama can go to the cutter. The
rule applies before flat quality thresholds, regardless of report mode or supplied
poses. After a failed replacement, the failed capture manifest blocks reconstruction
and reporting in that workspace, even if files from the earlier capture remain.

| Input | Required evidence | Result |
|---|---|---|
| Ordinary flat video | No conflicting signal | Existing flat path |
| 2:1 flat export | Explicit `pinhole` and matching flat provenance | Existing flat path |
| Stitched 2:1 MP4 | Equirectangular metadata or matching export record, with `auto` or `equirectangular` | S6 only |
| Ambiguous, unsupported or conflicting | Includes changed export bytes, a forced-flat sphere and raw `.insv` | Stop before writing frames and explain how to export |

A declaration alone cannot establish the projection of a 2:1 file. The standard export record
requires a description and two lowercase SHA-256 digests. The reader rehashes the MP4.
The original digest comes from the operator's record. Checking the original recording
is a separate provenance step. A replaced export invalidates downstream evidence.

For a confirmed sphere `capture-check` runs §6.7 without writing crops. The ordinary capture
stage requires the corresponding export record. It rejects supplied poses, solves the images
in a fresh directory and publishes the new set only after checking translated support.
The capture manifest separates sampled panoramas, retained views and solved cameras.
It records the chosen rig mode, fallback reason, COLMAP seconds and output digests.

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
- Frames are named `p<panorama>_v<view>.jpg`. The view number starts at zero in the first
  ring and continues through later rings. Each ring begins at zero yaw and turns right.
  Positive pitch looks up. Rays pass through pixel centres. Longitude wraps across the
  seam. Vertical coordinates stop at the first and last row centres.

**Private extraction.** Configure one stitched MP4 and its export record (§6.1). Metadata
can identify a sphere for pre-flight. `cut-views` also needs the original digest and settings.
The separate local experiment in §6.9 uses a different index schema.
Use a single `source.path` or `source.capture`. A clip list, even with one member,
or an unknown registry entry is a configuration error. The command reads the MP4 on
this machine and requires a new or empty destination.

```sh
uv run world2 cut-views --scene synthetic --configs out/private/configs --out out/private/crops
uv run world2 cut-views --scene synthetic --configs out/private/configs --out out/private/crops --verify
```

The example assumes a private `out/private/configs/scene/synthetic.yaml`. The CPU tests
build their own example without a private recording. Run
`uv run pytest -s tests/test_s6_projection.py tests/test_s6_views.py` to reproduce them.

The exporter writes `frames/images/*.jpg` at JPEG quality 95, `frames/masks/*.png`
(255 valid, 0 excluded) and `views.json`. It keeps the images and masks separate.
A mask is an instruction for downstream software. It **does not redact the image**.
Keep all three outputs private. The exporter publishes the directory only after it
accounts for every sampled direction and rechecks the source digest. A completely
filtered export has an index with no images. The CLI returns 1 for that result, 2 for
invalid input or failed verification and 0 for a usable export.

| `world2.views/1` field | Meaning |
|---|---|
| `schema`, `projection` | `world2.views/1` and `equirectangular` |
| `source` | Width, height, declared frame count, OpenCV version and backend, original and export SHA-256, export note, target frame count and minimum sharpness |
| `layout`, `mask`, `intrinsics` | Resolved settings and one shared pinhole calibration with zero distortion |
| `panoramas` | Sampled order frozen before filtering. Each row holds the original decoder index and `retained`, `blurred` or `masked` |
| `frames` | Filename → sample label, view number, yaw, pitch, masked fraction and SHA-256 of both JPEG and PNG |
| `skipped` | Filename → reason and masked fraction, null for a panorama rejected before cutting |

For `n` decoder frames choose `k = min(n, target_frames)`. Freeze the zero-based
indices `floor(i × n / k)` for `0 ≤ i < k` before any quality decision. For example,
seven frames with a target of four give `[0, 1, 3, 5]`. This cap applies only to S6.

With 484 frames and a target of 121, the stride is four. The sample
`p000120` resolves to decoder frame 480. Both `p000120_v00.jpg` and `p000120_v01.jpg`
use `(export_sha256, 480)` as their parent. Removing earlier directions never renumbers
the samples. Supplied poses can exercise §6.6. The real walk still needs the shared-pose solve.

`read_views` checks complete and disjoint inventories, layout, identity, image and mask
bytes, pixel dimensions and mask fractions. Supplying `export` also checks the MP4
digest. The CLI's `--verify` replays extraction in memory and compares every recorded
row. Even swapping crops together with their recorded hashes fails. Repeatability is
measured with the same decoder and encoder build. `cameras.json` remains the only pose
file. This command writes no poses and cannot start reconstruction.

**Synthetic measurement, 19 December.** All 12 uncompressed 960 × 960 crops of a
4096 × 2048 SimRoom sphere matched independently cast pinhole rays at **45.12–47.67 dB**
on Python 3.11 and 3.13. The test includes the seam and floor and scores every pixel
before masking. The focal lengths and both centre coordinates were 480 px. A separate
one-frame MP4V and JPEG run on the development Mac measured 36.43–37.22 dB after both
codecs. All 25 outputs matched byte for byte across two runs. These are synthetic checks.
The proposed target remains an estimate and the real walk still needs a rehearsal.

**Independent CPU check.** A private Kaggle worker at `03414bbc591b` passed all
94 tests in the two Sprint 1 modules on Linux (Python 3.13.18, 4 CPUs, no GPU).
The 12 direct comparisons ranged from 45.12 to 47.67 dB. The worker ran from a
verified 49-file package of code, configuration and synthetic fixtures. The check
compared every selected test ID with the passing IDs and verified the output log.
It used no field footage. It covers extraction only.

### 6.4 Poses

[The CPU test](../../tests/test_s6_rig.py) recovered all eight positions of a textured
synthetic walk with pycolmap 4.2.1. The 72 views had no supplied poses. It also exercised
independent recovery and rejected a stationary pan. The [rig](../../src/world2/capture/rig.py)
uses one COLMAP frame per retained panorama and one sensor per direction. A sensor has a
known rotation and zero offset. Check centres and relative rotations again after mapping.

- `rig: rig` requires the shared pose. `auto` tries it first and can restart from the matched
  database with independent poses if rig setup is unavailable or yields no supported model.
  Record the reason. `independent` starts with one ordinary image per retained cut.
- For either path the calibration is fixed through absolute pose estimation and bundle
  adjustment. The flat matcher setting has no effect here. Match neighbouring directions
  around each ring and between adjacent rings, then the same direction in the next three
  retained samples with end-to-start wrap for loop candidates. Use the §6.5 masks.
- [Registration](../../src/world2/capture/registration.py) counts distinct original decoder
  indices from this export. Require at least eight shared sparse tracks on a pair of views
  from different sources, observed in front of each camera, with at most 4 px residual
  per observation and triangulation angle between 1.5° and 178.5° `[estimate]` (ADR-068).
  Use the largest connected group of such sources in one model. Never combine models.
  A pose inferred only from other sensors in a frame adds no support.
- Keep every sampled source in the denominator including blurred, masked and unsolved
  samples. 108 of 120 reaches 90% `[estimate]`. 107 misses it, even with more crops.
  Keep retained, posed and supported directions separate. Report each view’s mean
  reprojection residual and the unweighted mean of observed views by yaw. Missing
  observations are unknown. Coverage still needs separate inspection.
- Bind the solved `views.json`, `cameras.json` and `points.npz` to the capture manifest
  by SHA-256. Check all three before consuming solved spherical geometry. A different
  sparse floor invalidates the solution even when the camera names agree. Keep failures
  and diagnostic records local when reading a registered sphere (ADR-071).
- Spread is the maximum distance between any two solved camera centres in a source.
  Record how many sources have at least two poses. Report the median of these diameters
  in reconstruction units, and in metres only with measured scale. The fallback diagnostic
  needs at least two supported multi-view groups and measured scale. The proposed limit
  is 2 cm `[estimate]`. Field coverage and sufficiency remain subject to rehearsal.

### 6.5 Keeping the operator out

- **Nadir cone.** Everything within `nadir_deg` of straight down is masked: stick, hand, head and
  shoulders when the stick is held up. This works whenever the export keeps "down" down.
- **Operator sector.** With the camera held in front, supply a yaw sector `[centre, width]`
  only after confirming the same orientation throughout the export. Set `yaw_stable: true`
  to record that observation. A sector without this confirmation is rejected. A stabiliser
  that changes yaw requires a different export or a retake with the camera overhead.
- **Skipped views.** Discard a fully masked view or one strictly above `skip_view_above`.
  Retain a partially masked view at the limit. A pixel is excluded if any sampled ray
  falls within the geometric exclusion. Apply downstream filtering before using the
  images in feature, loss or metric computations (§6.6).
- **Where masks apply.** COLMAP uses a cleaned copy and a per-image feature mask.
  Segmentation sees cleaned pixels. Unobserved areas cast no foreground or background
  votes and contribute no area to box IoU. Object fitting and naming use training views.
  Scale native synthetic labels to the calibrated image size with nearest-neighbour
  sampling, then discard any label outside the resized support. Every held-out
  localization arm uses the observation's support.
- Record the masked fraction, skipped views and affected directions. Missing masks, no
  usable held-out pixels or a visible operator in the handoff block acceptance. Inspect
  outputs and retake when geometric masking fails. A learned mask is optional.

**Scoring protocol (ADR-067).** The protocol begins at the verified decoded crop and
its PNG mask. Clear exclusions before resizing. Keep a destination pixel only if every
contributing source pixel is valid. L1, PSNR and localization scores average over valid
samples. An SSIM centre requires all in-image pixels in its 11 × 11 window to be valid.
The existing padding stays at the image boundary. Report `n_valid_pixels` and
`n_ssim_pixels` for each scored view and their totals. Average view scores equally.
Stop if required support is empty. Masked LPIPS is unavailable.

Run `uv run pytest tests/test_s6_masks.py tests/test_s6_split.py tests/test_s6_views.py`.
The controls cover a fully discarded panorama, stale or missing masks, changing
only excluded samples, gradients, feature locations, fitting, naming and localization.
They do not show whether a real operator fits inside the geometric exclusion.
The [12-step T4 check](../results/s6-sprint2.md) covered 180 held-out views with 259,440
valid pixels and 240,240 SSIM centres. Excluded changes produced identical model
tensors, gradients and scores. A change to valid samples changed 9,379 tensor values.

### 6.6 Hold-out by panorama

- The unit is the panorama. Held-out panoramas are every `val_every`-th panorama; all of their views
  are held out together.
- For spherical input, the trainer and evaluation require complete grouping and masks.
  Reject missing, duplicated or ambiguous mappings. Keep flat image-index splitting only
  for verified flat scenes.
- Key each group by export hash and original frame index. Repeated copies of an index
  cannot enter different splits. Record retained and dropped views and the exact split
  identity in the manifest. Score only held-out, unmasked pixels and show pixel counts.
- A CPU test rejects any overlap between the training and held-out source groups.

**Synthetic verification (ADR-066).** Run `uv run pytest tests/test_s6_split.py`.
For 120 sampled panoramas with 12 views each and a stride of eight, splitting by
image put all 120 source keys on both sides. Grouping by panorama yielded 105 training
and 15 validation sources (1,260 and 180 views), with no shared key. The test also
plants a shared source and checks that validation stops.

The private recon manifest stores `view_split` with the stride, ordered registered names,
sample and drop counts, and a digest covering the complete capture index and both
assignments. A second digest binds the camera poses, resize scale and mask protocol.
Keep the poses with the indexed capture. Check both digests on checkpoints, previously
fitted weights and evaluation inputs. The proxy carries the assignment so localization
can recover the same stride and scale when only the proxy and capture are mounted.
Reject a mismatched capture, manifest or model before scoring. Changing the sample set,
masks or assignments requires a fresh fit. A change in JSON row order alone leaves both
assignments unchanged.

### 6.7 Pre-flight for 360 footage

This extends `world2 capture-check` from S4 §6.2. On equirectangular input:

| Check | Measure | Warn | Fail `[estimate]` |
|---|---|---|---|
| Projection | shape, metadata, declaration and provenance | — | raw `.insv`, unresolved projection or contradictory evidence |
| View resolution | panorama width × `fov_deg` ÷ 360 | under 960 px | under 640 px |
| Sharpness, exposure | as S4, on the level ring | as S4 | as S4 |
| Overlap, parallax, loop | matched fixed features across positions and directions | weak overlap or loop | stationary pan or insufficient translation |
| Masked fraction | share of pixels masked | over 30 % | over 50 % |

Use `preflight` and `preflight_thresholds` in `configs/capture.yaml`. The denominator
for masking includes discarded directions. Sharpness and exposure use valid pixels in
the level ring. Masked pixels do not contribute features. Apply the same full-resolution
blur test as extraction first. Report sampled, retained and blurred panoramas in
`retained_panoramas`. A dropped panorama breaks both adjacent links. Stop before mapping
if fewer than two positions remain or if the retained fraction is already below
`min_registered_frac`. These failures and failed motion, mask or resolution checks still
block capture in report mode.

For each neighbouring pair [fit one rotation](../../src/world2/capture/spherical_motion.py)
to the calibrated bearings of matched features. Require 30 geometrically verified
correspondences from at least two directions. Start with like or adjacent directions.
Repeated surfaces can give convincing matches on different walls. Also test the cyclic
shift of the whole level ring with the most verified matches. Use the lower median
angular residual of the valid fits. At least 1.5° suggests translation (ADR-071). Count unmatched pairs as lacking motion evidence. Warn when
more than 10% lack links or more than 50% lack translation. Fail when more than
80% lack translation or none show it. Warn if the last position cannot see the
first. These cutoffs are `[estimate]` (ADR-069). The mapper must still verify the
actual source count from 3D tracks.

### 6.8 The run and its gates

The [installation report](../runbooks/kaggle-run.md#s6-installation-report)
is implemented for synthetic fixtures (ADR-072). The private eval stage checks
the inputs against the exact upstream manifests, reconstructs the held-out
assignment and verifies score support against the masks. It writes two aggregate
files alongside the private evidence. Their diagnostic status is pending, miss
or ready for review. All field criteria stay open until independently reviewed.
An ordinary flat evaluation leaves no installation files.

Record the same explicit `private`, `synthetic` and `cpu_stages` flags in the
scene metadata on all nine manifests. Both fixtures are private and synthetic.
Use `cpu_stages: true` for the CPU rehearsal and `false` for the fixture with
invented durations. Missing or inconsistent origin flags leave timing unverified
and hours blank. Accelerator allocation still needs independent confirmation.
Mark each spherical metrics file with its projection so an isolated download
stays on the private reporting path.

Show requested, sampled and completed planning goals with the rate over
completed episodes. Keep M4.planning separate (ADR-043). The private raw
metrics may have undefined auxiliary values when a rehearsal is short.
Record those as null with the affected paths in each spherical manifest.
Check the scalar values and those paths against the original metrics. Publish
only the count of undefined scalars on the aggregate page. The synthetic
CPU rehearsal records stage times without claiming accelerator hours.

- Stages are the same as S4 §6.5: capture → recon → proxy → name_objects → rollouts →
  jepa_features → jepa_train → jepa_plan_eval → eval. No refiner.
- Use `uv run world2 acceptance --scene <name>` for the existing M1–M4 gates. Record the
  proposed panorama split and unmasked-pixel protocol by ADR before judging the real
  scene. Preserve flat results and evaluate the installation independently.
- Proposed diagnostics for the implementation include `S6.view_roundtrip_psnr`,
  `S6.registered_frac`, `S6.centre_spread`, `S6.holdout_leak`, `S6.view_px`, `S6.masked_frac`
  and `S6.gpu_hours`. These names reserve no entries in the current register. New entries
  would initially be logged only. The installation checklist remains a product requirement.
- Use measured camera height to set the scale. Keep the taped length out of alignment,
  calibration and scale fitting. Mark both endpoints in views from at least two different
  panorama centres with sufficient translation. Two cuts of the same frame provide no
  baseline. Use [S4 §6.6](S4-phone-capture.md) to test the held-out length. Missing
  reference, units or valid triangulation leaves the check pending. A valid measurement
  exceeding 10 % error `[estimate]` misses the target. Report the original result.
- The [private check](../../src/world2/eval/scale_check.py) reads `eval.scale_check`.
  Supply `metres` and marks on the original cut views. Bind each mark to the original
  source and mask. Require positive depth, reprojection within 2 px, a baseline over
  2 cm and rays at least 1.5° from parallel or antiparallel `[estimate]`. Keep marks
  and groups in the private `scale_check.json`. Reject a different capture or program.
  For a spherical capture, supply the measured `proxy.camera_height_m` in the scene or
  by an explicit override. The flat default cannot establish scale, even for a mounted
  capture without a scene file. Refit any proxy missing measurement provenance before
  judging scale. A flat S4 evaluation cannot inherit a previous spherical result.
- Check the narrowest usable width of each opening used for simulated clearance against
  independent tape. The length test alone allows 0.82 m × 10 % = 8.2 cm on the example door.
  Record absolute width error per opening. The proposed **≤ 2 cm `[estimate]`** limit has
  no derivation yet and stays an estimate until rehearsal (ADR-054, FR-H9, Q11).
- List each simulated opening separately under `eval.opening_checks`. Supply `name`,
  `estimated_m`, `taped_m`, `uncertainty_m`, effective `required_m`, `edges_visible`,
  `pose_verified`, `grid_verified` and `route_found`. These fields record independently
  checked simulation evidence. The lower bound is `min(estimated_m, taped_m) - uncertainty_m`.
  Equality with the required width is unresolved. Missing checks stay pending.
- The [chassis](../../src/world2/proxy/compile_mjcf.py) is 0.40 m wide. The nominal
  [footprint](../../src/world2/proxy/program.py) plus [planner margin](../../src/world2/eval/planning_eval.py)
  spans 2 × (0.30 + 0.05) = 0.70 m. The [grid](../../src/world2/sim/occupancy.py) rounds
  wall edges to cells and inflates obstacles in whole cells. The effective minimum depends
  on grid alignment.
- In one synthetic 6 × 4 m room with a centred gap in a 0.1 m thick wall, we tested
  20 grid offsets in both orientations. A* found no route at any tested width from
  0.70 to 0.90 m. It treated the 0.82 m door as blocked even with its exact width.
  The first route appeared at 0.91 m. At 0.95 m, 20 of 40 trials passed. The narrowest
  width that passed all 40 was 1.00 m. These results apply only to this synthetic wall.
  The [18,360-case study](../results/door-width.md) also varied inflation and resolution.
  At 5 cm resolution with the same 5 cm margin, all 40 placements of the 0.82 m door
  had a route. A planner refusal alone cannot rule out physical passage.
- Width error matters most near the effective minimum. Check visibility, pose, grid
  alignment and the actual route. Withhold clearance if evidence is missing, error exceeds
  the proposed limit or uncertainty could change the decision. Never certify physical
  passage. Any change to grid resolution or inflation is a separate code decision.
- The proposed layout allows 120 × 12 = 1,440 views `[estimate]` before masking. The
  [f1214 phone chain](../runbooks/living-room-verification.md#9-work-completed-and-time-used)
  used 610 input frames and 3.0707 h across seven GPU stages, including `reloc_real`.
  S6 omits that stage. Keep ≤ 6 GPU-hours `[estimate]` provisional until rehearsal.
  Use the S4 sum for the declared chain, excluding the refiner. Measure the full run.
  Raising the target requires an ADR.
- Any transfer needs explicit permission, private storage and owner inspection of every
  direction (ADR-025/027). No image enters Git. Exclude sensitive places from development.
  Commercial installation first needs a paid contract and licence checks on every model
  and dataset (ADR-027/028).

### 6.9 Rehearsal

[The private CPU procedure](../runbooks/kaggle-run.md#s6-capture-rehearsal)
checks a dedicated one-file directory against the reviewed export digest. It
preserves the original and export digests privately and omits the mounted path,
registry ID and operator's note. A synthetic job generates its own input on the
worker. [The synthetic check](../results/s6-sprint3.md) recovered 8/8 source poses and
96/96 cut views. S6-A9 requires an authorized registered clip and stays open.

**Local export-only experiment (ADR-074).** With permission for one MP4 and a
previously verified export SHA-256, use
[`world2 rehearse-export-only`](../runbooks/kaggle-run.md#local-export-only-experiment)
to test geometry when the original recording is unavailable. The MP4 must carry
equirectangular metadata. The worker samples up to 30 panoramas by default, enforces
§6.7 and requires translated support in one model for at least 90% of all sampled
positions. It runs through CPU registration only. Rejected solves keep diagnostics
and discard temporary cuts and models.

The worker stages its neutral copy, the cuts and the masked feature inputs inside the
private workspace, not in shared temporary storage. A start that records no manifest
leaves no workspace folder. An unexpected failure reports only its error type, on the
console and in the manifest. Native decoder and solver messages reach the console
unfiltered, so console output stays private with the workspace.

The manifest records `config.experiment.mode = export_only`, `acceptance_eligible = false`
and an explicit null original SHA-256. The `world2.experimental-views/1` index keeps
the export digest and stores `source.original_sha256` as null. The ordinary
`world2.views/1` index still requires both hashes. Pipeline inputs, train/validation
splits and local dataset promotion exclude experimental captures. Input discovery and
promotion read the marker from the configuration and from the metrics separately.
There, a part of the wrong type carries no marker and never hides the marker in the
other part. Reading a capture's views refuses the configuration marker, and the
experimental index opens only with the reviewed export digest. Even a successful
solve leaves S6-A9, Q11 and all measurement requirements open.

After CPU fixtures pass, rehearse capture only on an authorized registered equirectangular
export before requesting a new recording. Without one, keep rehearsal pending. The
[second-room and viewer hold](../runbooks/living-room-verification.md#10-acceptance-and-next-decisions)
leaves the living room as the internal zone (ADR-054). Another place waits for an independent
comparison of original v3 object 20 (date: owner to set) that distinguishes methods and a
decision to lift the hold. A fresh walk here still needs authorization, camera height and
an independent length (Q11). No recording, transfer, compute or spend is granted here.

On [f1214](../runbooks/living-room-verification.md#8-learning-planning-and-re-localisation-on-the-candidate),
free floor after inflation was 0.15 m² at the stage default 0.1 and 14.16 m² at C3 B
(0.005). A v1.0 living-room result relying on C3 B is credited under the ADR-054 exception
and must name it, per [PRD §8](../05-prd.md#8-definition-of-done). These measurements describe the phone
reconstruction. The 360° installation needs independent evidence.

Record the rig result and fallback spread, the registered panorama fraction, seam
reprojection errors and COLMAP time. Inspect whether stabilisation defeats the yaw mask.
If scale is unavailable, report spread in reconstruction units and defer the metric test.

Choose the layout and frame budget from the rehearsal. Check the available height, tape
evidence and reviewed coverage separately. An authorized recording with that evidence may
serve for the full run. If evidence is missing, retain the rehearsal as engineering evidence
only. Do not estimate a missing tape length from the reconstructed world.

After rehearsal and before the full run, a separately authorized small same-area comparison
may check whether 360° improves opening coverage or accuracy for the effort. Review the
choice if it does not. The full paired comparison remains in v1.1 under S6b.

### 6.10 Raw `.insv` (P1)

An `.insv` file holds two fisheye videos `[verify]`. Reading it directly would skip the stitch and
its seams: each fisheye image becomes pinhole views through a fisheye camera model, and the two
lenses form a rig with a known baseline. The layout of the file, the lens calibration and the
quality against the stitched path are all `[verify]`. It is built only after the stitched path has
passed.

### 6.11 Private installation record

One revision represents one physical site and zone. A reviewer inspects a private record
beside the existing artifacts. A static S5 export and a short list of gaps suffice. No
viewer variant, server, account system or change to `scene_program.json` v1 is required.

| Part | What the reviewer must be able to verify |
|---|---|
| Identity and rights | Opaque site and zone IDs, immutable revision ID, parent (empty for installation), capture time and method, operator role, permission scope, allowed reviewers and retention decision. |
| Source and geometry | Source and export hashes, camera and lens, scene config, calibration, coordinate frame, grouped views and masks, registration counts, actual camera height, independent scale result and opening errors with units and uncertainty. |
| Extent | A coverage map of the intended zone distinguishing observed, masked, inaccessible and unknown areas. Mark uncertain objects, openings and fixed landmarks for a future check. For each gap give a reason and next action. The reviewer may narrow the approved extent. |
| Effort and cost | Operator time by stage, retakes and reasons, return visits and total installation cost with currency and calculation basis. Include failed attempts. |
| Deliverable | Hashes of the program, source manifests, checked report and matching private S5 bundle, replay identity, explicit simulation-only use and dated reviewer decision. |

For the first handoff, annotate a private plan or grid in the site's metric frame. Mark
each requested opening and record the evidence for its status. Indicate missing sectors
explicitly. If the reviewer narrows the extent, retain the original requested boundary and
report the omitted area. This prevents a coverage improvement by changing the denominator.

Check the bundle against the program SHA-256 before handoff. Unreviewed or failed candidates
cannot become the active baseline. A replay of a different revision, an unverified scale or
an unknown region presented as observed blocks approval. Preserve the approved revision and
refer to its ID and hash from [S6b](S6b-phone-at-scale.md). A future phone-only installation
uses the same record with its own calibration and source evidence. Keep this material private.
Only aggregate, numbers-only findings belong in the repository.

**Synthetic handoff (ADR-073).** The [revision validator](../../src/world2/installation.py)
reads a private folder. The operator freezes the requested metric grid, observations
and gap notes in `survey.json` before eval. In `eval.installation`, set
`site_id`, `zone_id`, `revision_id`, `survey_sha256` and `viewer_inventory_sha256`.
Compute the viewer inventory on a trusted stock build before export. The
permission and capture must declare the same `operator_role`, either `fixture`
for synthetic tests or `trained_operator` for an authorized field capture.

Each grid cell occupies
`cell_m` squared metres. Integer indices start at `origin_xy_m` in the program's
z-up frame. A requested cell must appear once, even outside the approved area.
Only observed cells with identified posed views from supported sources can enter
that area. Keep the reason and next action for every omission, including an
observed cell removed by the reviewer. The check reconciles area and identities.
The operator and reviewer remain responsible for the visual observations.

The [fixture](../../tests/s6_handoff.py) shows the private record format. Pin
the nine source manifests, program file, measurement record, aggregate page and
JSON, and S5 bundle. Check every data and viewer file, program and naming hashes,
object IDs and the replay tracks rebuilt from the recorded rollouts. Check the
rollout index and compare its source files, including any exported video,
with the digests recorded by the simulation stage. Verify the
source splat digest from the proxy manifest. Reproduce S5's opacity cap, colour
bands and object-local transforms in memory and compare every piece's bytes
and display metadata. Keep the stock viewer scripts and styles separate from
the replay data. Reconcile the eval stage list, length result and count of
unresolved openings with the retained evidence. An opening may remain
unresolved with clearance withheld. A simulated route requires independent
width and route checks inside the approved area. Include every
retake in the time and cost totals. Express money as integer minor units with the
currency and basis stated.

The review binds the candidate digest, reviewer, date and simulation-only decision.
This detects changed evidence. It cannot authenticate the person who supplied it.
The [read-only command](../runbooks/kaggle-run.md#s6-private-handoff) rechecks
rights, retention, observations and artifact identities. It never promotes a
revision. The first installation has no parent. A future update and rollback
remain separate operations under S6b.

## 7. Acceptance criteria

- [x] **S6-A1** CPU fixtures route a confirmed stitched sphere and an ordinary flat clip
  correctly. Refuse conflicting declarations, ambiguous 2:1 input and attempts to force a
  known panorama through the flat path. Require documented provenance for a flat 2:1 export.
  Raw `.insv` returns instructions for exporting a stitched MP4.
- [x] **S6-A2** On a synthetic panorama of SimRoom, every cut view matches the directly
  rendered view at ≥ 35 dB PSNR `[estimate]`, and its intrinsics equal the analytic values.
- [x] **S6-A3** On CPU, `views.json` validates against `world2.views/1`. Frame names and contents are
  the same on two runs.
- [x] **S6-A4** CPU: given per-view poses of synthetic panoramas with known noise, the centre
  spread is computed correctly; with the rig constraint the views of a panorama share one centre.
- [x] **S6-A5** CPU: a split built from `views.json` has no panorama on both sides; a planted leak
  fails the test.
- [x] **S6-A6** CPU: masks follow the configured cone and sector; a view masked beyond the limit is
  skipped; garbage written into masked pixels does not change the reconstruction loss or the image
  metrics.
- [x] **S6-A7** CPU: `capture-check` on a synthetic panorama video passes and names the projection;
  on a low-resolution one it fails naming the view resolution.
- [x] **S6-A8** CPU: flat scenes are untouched: SimRoom and the existing scene files produce the
  same capture outputs, and `make check` and `make e2e-cpu` pass.
- [ ] **S6-A9** Rehearsal: the capture stage ran on a registered equirectangular clip; registered
  fraction, centre spread, seam error and COLMAP time are in an inspected manifest.
- [ ] **S6-A10** A registered stitched walk runs through report with only a new scene YAML.
  At least 90 % of the sampled panoramas register in one model `[estimate]`. Check the rig
  constraint or verify the fallback median centre spread ≤ 2 cm `[estimate]` with measured
  scale and sufficient multi-view groups. M1–M4 pass. Use the provisional ≤ 6 GPU-hours
  `[estimate]` target for the declared chain (§6.8). Review it at rehearsal. An increase needs an ADR.
- [ ] **S6-A11** The real run verifies a held-out taped length within 10 % `[estimate]`.
  Synthetic controls reject same-centre rays and missing scale evidence. An intentionally
  wrong, independently measured reference produces a visible miss. Separately check
  each opening used for clearance against §6.8. Test a length that passes while the
  width error exceeds 2 cm `[estimate]` and require an unresolved opening.
- [ ] **S6-A12** The results page is generated, labelled as a 360 capture, and states that image
  metrics use unmasked pixels; the ADR at the step exit confirms or changes the `[estimate]`
  thresholds and references the protocol fixed before the run. A revised threshold requires
  fresh evaluation before it can support a pass.
- [x] **S6-A13** CPU fixtures count 108 solved source groups of 120 as 90 %, regardless of
  crop count. With 107 solved groups the target is missed. Test repeated crops, a fully
  masked sample, missing grouping, a missing mask, empty scoring support and a stationary pan.
- [ ] **S6-A14** An operator follows §5 and produces the handoff. A reviewer can open the
  private replay and locate the observed area, gaps, reference length, opening checks,
  operator time, retakes, cost and matching revision.
  A wrong program hash, missing permission, visible operator or unsupported clearance claim
  prevents handoff. A private-scene report check finds no images, raw paths or private
  identifiers in tracked outputs.

## 8. Build order

1. Projection detection, the view cutter, `views.json` and the synthetic panorama fixture
   (S6-A1 … S6-A3).
2. Hold-out by panorama, and mask support in the trainer and the image metrics (S6-A5, S6-A6).
3. Poses: fixed intrinsics, the pair list, rig or fallback, centre spread (S6-A4).
4. Extend the existing S4 checks and exercise grouping, masks, counting and scale on CPU
   (S6-A7, S6-A8, synthetic parts of S6-A11 and S6-A13).
5. Rehearse on a permitted registered clip (S6-A9). Record protocol and inputs.
6. Run the registered installation through report and verify scale (S6-A10, S6-A11).
7. Inspect the private handoff, generate the numbers-only results page and document the
   outcome by ADR (S6-A12, S6-A14). Leave optional R13/R14 for v1.1.

Slices 1–4 and the report and handoff fixtures can use synthetic inputs while S4 acceptance is open. Real work needs the owner's
selection under PRD Q11 and any required permissions. Installation and flat control each
need their own evidence to close v1.0.

## 9. Risks and open questions

| Risk or question | Response |
|---|---|
| Stitch seams and parallax near the camera break matching | The guide keeps things ≥ 1 m away. Reprojection error is reported by yaw. The rehearsal measures it before any new recording. |
| The physical walk may violate the rig model | Check yaw errors and coverage. Independent recovery requires verified scale and spread (S6-R4). |
| Stabilisation re-orients each panorama, so the yaw mask points the wrong way `[verify]` | Prefer the stick-up pose, which needs only the nadir cone. Record the export mode. |
| Up to 1,440 views `[estimate]` could slow COLMAP and reconstruction | Limit matching pairs, choose a frame budget at rehearsal and use `TimeBudget` with resume. |
| The registered captures were not recorded to the guide | The rehearsal can validate ingest without closing the installation. Missing measurements require separately authorized evidence. |
| Image metrics on unmasked pixels are a protocol detail the M1 gate text does not mention | Freeze the scoring protocol before the real run. Show held-out support on the results page. |
| A geometric mask misses the operator's arms or shadow | Reported as masked fraction and visible in the held-out renders. Fix or retake before handoff. A person segmenter is P1 (S6-R14). |
| Which registered 360° export qualifies for v1.0 installation? | PRD Q11 covers the candidate export, measured camera height and independent taped length. |
| Raw `.insv` is the only available source | Export it to stitched MP4. Direct decoding stays v1.1 P1. |

## 10. Calls made by the designer, and what is left to the builder

**Calls made**

- Panoramas are cut into pinhole views. The renderer does not learn a spherical camera. This keeps
  `cameras.json` stable. Reconstruction and evaluation must honour the group and mask sidecars.
- Stitched equirectangular `.mp4` is the P0 input; raw `.insv` is P1.
- Grouping lives in a new sidecar, `views.json`. `cameras.json` is not extended.
- The hold-out unit is the panorama.
- The operator is removed by geometry first; a segmenter comes later if needed.
- A rehearsal on an existing clip comes before any new recording.
- Proposed diagnostics need implementation and an ADR before any gate can become binding.

**Left to the builder**

- The view layout: number of views, field of view, whether to add a ring that looks up.
- Rig or independent poses, decided by the rehearsal.
- Verify the §6.4 pair graph and loop candidates on the selected export.
- The sampling filter of the cutter.
- Mask angles, and the limit for skipping a view.
- The number of reconstruction steps for the rehearsed view budget.
