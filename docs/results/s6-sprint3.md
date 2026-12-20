# S6 Sprint 3 · Shared camera poses, motion and scale

20 December 2026 · [Private Kaggle CPU job, version 1](https://www.kaggle.com/code/shengruan/world2-s6-s3-check-1220) · [Measurements and hashes](s6-sprint3.json)

**The solver recovered all eight synthetic camera positions and all 96 views from video alone.**
A turn in place failed the motion check. Using a known camera height of 1.40 m, the
solver measured a separate one-metre reference as **0.99745 m**.
The relative error was **0.25%**. The reference played
no part in setting scale.

This verifies the synthetic work in [Sprint 3](../superpowers/plans/2026-12-16-s6-installation.md#sprint-3).
[S6-A9](../specs/S6-360-footage.md#7-acceptance-criteria) needs an authorized
registered export. Field scale, opening accuracy and installation remain open.
The job stopped after capture. Scale and pose checks read its outputs.

## What counted as a position

The [fixture](../../tests/s6_walk.py) renders a 5 × 4 × 3 m textured room at eight
positions on an ellipse. Each 3840 × 1920 panorama produced eight level views
and four pitched down 45°. Each view was 960 × 960 with a 90° field of view.
The job supplied neither world poses nor a distance between positions to the mapper.

| Measurement | Result |
|---|---:|
| Source pairs with translated support in preflight | 7 of 7 |
| Median residual after fitting one rotation, range over pairs | 5.69°–8.88° |
| Candidate image pairs | 448 |
| Retained views with poses | 96 of 96 |
| Views with their own translated tracks | 96 of 96 |
| Source panoramas supported in one model | 8 of 8 |
| Sparse 3D points | 91,611 |
| Maximum centre error after one similarity alignment | 0.105 mm |
| Maximum orientation error after that alignment | 0.0027° |
| Median diameter of a group of 12 centres | 2.56e-15 reconstruction units |
| Median diameter after applying measured height | 5.16e-16 m |
| Maximum diameter after applying measured height | 6.17e-16 m |

COLMAP used one rig with fixed pinholes and zero sensor offsets. The tiny within-group
diameters measure numerical precision of the constraint. To check actual accuracy, the
worker aligned the recovered centres to the known path using a single global rotation,
translation and scale. It then compared orientations independently. A second calculation
on the downloaded camera matrices reproduced both maxima. This alignment is for
evaluation only. The local fit constrains the rotation determinant to +1 because
a planar walk also admits a reflection. The scale check uses the reconstructed floor.

[A separate fallback test](../../tests/test_s6_rig.py) disabled the rig interface
and fitted independent cameras. At 256 px with nine views per source it recovered
72 views on 8 positions. An independent local run gave
5.98 mm median centre diameter after height calibration. This
comparison has different sampling and cannot establish fallback accuracy in the field.

[ADR-068](../../memory/DECISIONS.md#adr-068--register-translated-source-panoramas-in-one-model-2026-12-20)
counts original frames in the largest connected set with translated tracks. A blurred,
masked or lost source stays in the denominator. On the 120-source control, 108 passed
the proposed 90% threshold and 107 missed even with extra sibling views. Independent
counts agreed on 100 seeded cases with 20,053 posed images.

## Motion, seam and masks

The moving walk passed. A stationary camera turning through the same textured room
failed, including with report-only preflight. Of 24 further rotation-only
pairs with and without a yaw exclusion, 22 linked. Their largest residual was
0.0773°. None reached the proposed 1.5° motion threshold.
On 24 further pairs combining yaw, pitch and roll, the largest stationary residual
was 0.0832°. Repeating those rotations with one step of the walk
gave at least 4.10° on all 24 pairs. This check used seed 31120, eight
224 px level views, 12 trials with a 55° operator exclusion and 12 without.
A 639 px effective view failed, 640 px warned and 960 px passed.

COLMAP reported **0.3380 px** mean reprojection error for the model.
The yaw table uses different weighting. Each row averages the
per-view means at that yaw. Rows with 16 views include the downward ring.
The synthetic panorama wraps at 180°. A real stitching seam may behave differently.

| Yaw | Views | Mean error (px) |
|---|---:|---:|
| 0° | 16 | 0.3733 |
| 45° | 8 | 0.4076 |
| 90° | 16 | 0.3773 |
| 135° | 8 | 0.4098 |
| 180° (seam) | 16 | 0.3660 |
| 225° | 8 | 0.4095 |
| 270° | 16 | 0.3757 |
| 315° | 8 | 0.4184 |

The 35° nadir exclusion masked 9.39% of requested pixels.
Every direction retained the same mask digest at all eight positions. A separate
local 96° field-of-view test removed 16 directions including the nominal first
sensor. The solver posed all 80 retained views. These fixtures cannot show whether
a real stabilized export keeps an operator inside a yaw sector.

## Independent scale and openings

The recovered median camera height was 6.95084 reconstruction units.
Dividing 1.40 m by that value gave 0.2014144 m per unit.
Two cameras observed each endpoint on the far wall. The observations were
withheld until evaluation. An independent OpenCV triangulation of the downloaded
poses gave 0.997454 m.

| Reference | Estimate | Relative error | Verdict |
|---|---:|---:|---|
| 1.00 m | 0.997454 m | 0.25% | Pass |
| 2.00 m, deliberately wrong | 0.997454 m | 50.13% | Miss |
| No camera height | — | — | Pending |

How much does marking accuracy matter? A local check perturbed each of the four
pixel locations independently in both axes, uniformly by up to the amount shown.
It kept the downloaded cameras and measured height fixed. Each row used 300 draws
with seed 4471 across the four rows. The last column excludes pending estimates.

| Maximum shift per axis | Measurements | Pending | 95th percentile absolute error |
|---|---:|---:|---:|
| 0.5 px | 300 | 0 | 4.80 mm |
| 1 px | 300 | 0 | 7.10 mm |
| 2 px | 300 | 0 | 12.11 mm |
| 4 px | 169 | 131 | 21.65 mm |

With 4 px perturbations, 16 returned estimates missed by over 20 mm.
These are errors on a synthetic wall segment. They illustrate why a global length
check cannot establish the accuracy of a particular opening.

The proposed scale limit is 10%. Missing units, masked marks or two views from one
station stay pending. A further 500 synthetic checks in 250 coordinate frames
agreed with the known lengths. A passing scale check alone leaves a simulated
opening unresolved when a jamb is hidden, width error exceeds 2 cm, a pose or route
is unverified, or the uncertainty margin could change the outcome.
[ADR-069](../../memory/DECISIONS.md#adr-069--check-motion-and-withhold-the-taped-reference-2026-12-20)
describes these diagnostics. They cannot certify physical passage.

## Compute and next decision

Keep the fixed rig as the first choice. Retain the proposed two rings for rehearsal.
The worker kept all 96 cuts from the eight-position walk. At the same retention,
120 positions would give 1,440 views. Sparse mapping and training costs at that size
remain unmeasured.

The [phone trial](living_room.campaign.json) used 610 frames and 3.0707 stage-hours.
The seven archived durations matched their receipts. Removing `reloc_real` leaves
2.7196 h for the six GPU stages in the proposed S6 chain. The following estimates
show how sensitive the projection is to the assumption about work per view.

| Proposed source budget | Retained views at 12 per source | Only reconstruction and proxy scale with view count | All six stages scale with view count |
|---|---:|---:|---:|
| 96 | 1,152 | 3.01 h | 5.14 h |
| 120 | 1,440 | 3.17 h | 6.42 h |

The first scenario holds rollout, feature, training and planning work constant.
The second multiplies all six durations by the ratio of retained views to 610.
Neither accounts for changes in scene complexity or per-view resolution. Leave
the six-hour target provisional. Compare 96 and 120 source samples during an
authorized field rehearsal before fixing the budget. Require enough overlap,
translated support and coverage of the measured openings. An increase in the
target needs an ADR.

## Verification and reproduction

The [private procedure](../runbooks/kaggle-run.md#s6-capture-rehearsal) used source
`90fcaadb3b476be20d793d9a654d5a5df15413ff` and dataset version 1. All 47 packaged
files matched the commit. The downloaded script and input archive matched their
local hashes. All 27 selected tests passed without skips. The local verifier
rejected 30 changed receipts. The capture manifest and raw worker outputs stay private.

| CPU measurement | Result |
|---|---:|
| Test batch | 224.24 s |
| Capture stage, including preflight and mapping | 444.46 s |
| COLMAP within capture | 400.44 s |
| Worker script including setup and verification | 715.48 s |
| Peak child resident memory | 1.46 GiB |
| GPU allocation and downstream submissions | 0 |

Local `make check` passed 1,900 tests with 6 GPU cases excluded.
`make check-fast` passed 1,650 in 84.75 s. Five existing flat
configurations with synthetic inputs matched the Sprint 2 baseline across 36 frames,
camera names and calibration, metadata and normalized preflight. The CPU end-to-end
run reproduced all 64 SimRoom frames and 209 object-frame comparisons. This leaves
both owner reviews pending.

Run the selected suite with `uv run pytest tests/test_s6_rig.py tests/test_s6_geometry.py tests/test_s6_rehearsal.py`.
For the full-size capture, run this on the measured revision in a fresh Python process.
The fixture's small test layout is deliberately omitted so the rehearsal uses 960 px.

```sh
PYTHONPATH=tests uv run python - <<'PY'
import tempfile
from pathlib import Path
import numpy as np
from s6_walk import walk_config
from world2.common.camera import load_cameras
from world2.common.paths import Workspace
from world2.eval.scale_check import height_alignment, check_capture_length
from world2.stages import rehearse_capture

with tempfile.TemporaryDirectory() as scratch:
    mount = Path(scratch) / "mount"
    mount.mkdir()
    src = walk_config(mount / "walk.mp4", width=3840)["source"]
    ws = Workspace(Path(scratch) / "work")
    print(rehearse_capture(mount, src["provenance"], ws))
    root = ws.stage_dir("capture", "rehearsal")
    cameras = load_cameras(root / "cameras.json")
    transform, scale = height_alignment(cameras, np.load(root / "points.npz")["xyz"], 1.4)

    def marks(x):
        return [dict(frame=f"p{i:06d}_v00.jpg", xy=[480 + 240 * (x - eye), 528])
                for i, eye in [(0, -0.85), (4, 0.85)]]

    for length in (1.0, 2.0):
        record = dict(name="bar", metres=length, a=marks(-0.5), b=marks(0.5))
        print(check_capture_length(root, record, transform, scale))
PY
```
