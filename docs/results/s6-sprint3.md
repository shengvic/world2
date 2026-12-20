# S6 Sprint 3 · Shared camera poses, motion and scale

20 December 2026 · [Private Kaggle CPU job, version 2](https://www.kaggle.com/code/shengruan/world2-s6-s3-check-1220) · [Measurements and hashes](s6-sprint3.json)

**The solver recovered all eight synthetic camera positions and all 96 views from video alone.**
A turn in place failed the motion check. Using a known camera height of 1.40 m, the
solver measured a separate one-metre reference as **1.000064 m**.
The relative error was **0.0064%**. The reference played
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
| Sparse 3D points | 91,631 |
| Maximum centre error after one similarity alignment | 0.104 mm |
| Maximum orientation error after that alignment | 0.0027° |
| Median diameter of a group of 12 centres | 2.83e-15 reconstruction units |
| Median diameter after applying measured height | 5.71e-16 m |
| Maximum diameter after applying measured height | 7.21e-16 m |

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
0.0623°. None reached the proposed 1.5° motion threshold.
On 24 further pairs combining yaw, pitch and roll, the largest stationary residual
was 0.0662°. Repeating those rotations with one step of the walk
gave at least 4.10° on all 24 pairs. This check used seed 31120, eight
224 px level views, 12 trials with a 55° operator exclusion and 12 without.
A 639 px effective view failed, 640 px warned and 960 px passed.

### When every wall has the same pattern

In review, a 90° turn in place fooled the local matching rule. With two
panoramas the independent solver accepted both, despite no physical baseline.
The [revised check](../../memory/DECISIONS.md#adr-071--check-rotation-retained-panoramas-and-the-source-of-metric-scale-2026-12-20)
also fits one rotation across the whole ring. It stopped the same turn before
mapping. Its residual fell from 5.535° to 0.019°.

For a longer control, we replayed the same three synthetic videos on
`c0c28fd79b4b` and `23def16f3b14` locally.
Each had six 2,560 × 1,280 panoramas and 224 px views. The table counts
neighbouring pairs that preflight credited as translation.

| Clip | Before | After | Revised median residuals |
|---|---:|---:|---:|
| 60° turns in place | 5/5 | 0/5 | 0.065°–0.069° |
| 90° turns in place | 5/5 | 0/5 | 0.005°–0.019° |
| Walking | 5/5 | 5/5 | 7.962°–11.329° |

Repeating the three controls locally with 3,840 × 1,920 panoramas and the
proposed twelve 960 px views also rejected all ten stationary pairs and
retained all five steps. The largest turn residual was
0.020° and the smallest step residual was 7.762°.

A further sweep varied yaw over 24 angles, with six or eight horizontal
directions and a 55° exclusion enabled or disabled. False translations fell
from 64/96 to 0/96. All 96 moving controls retained translation.
On another 96 pairs with combined yaw, pitch and roll, the largest
turn residual was 0.088° and the smallest moving residual was
3.024°. These tests cover the seeded textures and masks only.

Preflight also rejected a blurred walk that extraction would discard. One
dropped sample out of five broke its two neighbouring links. Its best possible
registration fraction was 80%, below the proposed 90%.

### Reprojection by direction

COLMAP reported **0.3380 px** mean reprojection error for the model.
The yaw table uses different weighting. Each row averages the
per-view means at that yaw. Rows with 16 views include the downward ring.
The synthetic panorama wraps at 180°. A real stitching seam may behave differently.

| Yaw | Views | Mean error (px) |
|---|---:|---:|
| 0° | 16 | 0.3744 |
| 45° | 8 | 0.4081 |
| 90° | 16 | 0.3773 |
| 135° | 8 | 0.4098 |
| 180° (seam) | 16 | 0.3659 |
| 225° | 8 | 0.4093 |
| 270° | 16 | 0.3757 |
| 315° | 8 | 0.4190 |

The 35° nadir exclusion masked 9.39% of requested pixels.
Every direction retained the same mask digest at all eight positions. A separate
local 96° field-of-view test removed 16 directions including the nominal first
sensor. The solver posed all 80 retained views. These fixtures cannot show whether
a real stabilized export keeps an operator inside a yaw sector.

## Independent scale and openings

On the local synthetic proxy fixture, a mounted capture without a scene file
stayed pending with the flat 1.5 m prior. An explicit measurement of 1.5 m
made the check eligible. A changed sparse cloud stopped reconstruction, proxy
fitting and evaluation. These checks ran locally, outside the worker.

The recovered median camera height was 6.93267 reconstruction units.
Dividing 1.40 m by that value gave 0.2019425 m per unit.
Two cameras observed each endpoint on the far wall. The observations were
withheld until evaluation. An independent OpenCV triangulation of the downloaded
poses differed from the worker estimate by less than 0.001 mm.

| Reference | Estimate | Relative error | Verdict |
|---|---:|---:|---|
| 1.00 m | 1.000064 m | 0.0064% | Pass |
| 2.00 m, deliberately wrong | 1.000064 m | 49.9968% | Miss |
| No camera height | — | — | Pending |

### Variation between solves

The first Kaggle run gave 0.997454 m on this reference.
Both runs had identical view-index hashes (including image and mask digests)
and the same package versions. Their sparse solves differed. The point counts
were 91,611 and 91,631, and the fitted camera heights were
6.95084 and 6.93267 reconstruction units. The estimates differ by
**2.61 mm**. Two solves on one fixture cannot establish that the
new preflight checks improved scale accuracy.

### Changing the observation pair

The primary check uses positions 1 and 5. We also projected the same endpoints
into the zero-yaw view at every position using the exact synthetic path.
For each pair, we triangulated from those known pixels using only the recovered
poses and the original height calibration. All positions are numbered from 1
here. The [record](s6-sprint3.json) uses decoder indices starting at 0.

- 26 of 28 pairs passed. Their estimates varied from 0.99952 m to 1.00061 m.
- Positions 1–2 and 4–5 stayed pending. Although the cameras were about
  0.46 m apart, one endpoint had only 1.16° between rays in both cases.
  The proposed minimum is 1.5°. Seeing the same endpoint from a wider angle helps.

All 28 pairs use one reconstruction and one reference. This local check tests how
the choice of camera positions affects the estimate.

### Changing the marks

A separate local check perturbed each of the four
pixel locations independently in both axes, uniformly by up to the amount shown.
It kept the downloaded cameras and measured height fixed. Each row used 300 draws
with seed 4471 across the four rows. The last column excludes pending estimates.

| Maximum shift per axis | Measurements | Pending | 95th percentile absolute error |
|---|---:|---:|---:|
| 0.5 px | 300 | 0 | 2.63 mm |
| 1 px | 300 | 0 | 4.98 mm |
| 2 px | 300 | 0 | 11.09 mm |
| 4 px | 169 | 131 | 21.76 mm |

With 4 px perturbations, 11 returned estimates missed by over 20 mm.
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

Version 1 passed 27/27 tests on `90fcaadb3b47` before review.
Version 2 repeated the rehearsal with the revised rotation and blur checks,
solved-file verification and additional tests. Both jobs ended after capture.
Together the two scripts took 24.96 minutes of private CPU worker time.

The [private procedure](../runbooks/kaggle-run.md#s6-capture-rehearsal) used source
`23def16f3b1489570ec51d63f4201153b1a37de1` and dataset version 2. All 47 packaged
files matched the commit. The downloaded script and input archive matched their
local hashes. All 34 selected tests passed without skips. The local verifier
rejected 35 changed receipts. The capture manifest and raw worker outputs stay private.

| CPU measurement | Result |
|---|---:|
| Test batch | 264.96 s |
| Capture stage, including preflight and mapping | 470.87 s |
| COLMAP within capture | 423.27 s |
| Worker script including setup and verification | 782.10 s |
| Peak child resident memory | 1.55 GiB |
| GPU allocation and downstream submissions | 0 |

Local `make check` passed 1,915 tests with 6 GPU cases excluded.
`make check-fast` passed 1,658 in 79.08 s. Five existing flat
configurations with synthetic inputs matched the Sprint 2 baseline across 36 frames,
camera names and calibration, metadata and normalized preflight. The CPU end-to-end
run reproduced all 64 SimRoom frames and 209 object-frame comparisons. This leaves
both owner reviews pending.

Run the selected suite with `uv run pytest tests/test_s6_rig.py tests/test_s6_geometry.py tests/test_s6_rehearsal.py`.

We also ran the following full-size example locally in a fresh Python 3.13.7
process on `23def16f3b14`. This separate solve recovered 96 views
at 8 positions. It gave 0.3397 px mean reprojection error and
0.99990 m for the same one-metre reference. The same two pairs stayed
pending. The incorrect 2 m reference missed. Removing height left scale pending.

The fixture's small test layout is deliberately omitted so the rehearsal uses 960 px.
The example reprojects the true endpoints onto each level camera to generate the
marks. It uses the solved cameras for triangulation. Solver results can vary slightly
between machines.

```sh
PYTHONPATH=tests uv run python - <<'PY'
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
from s6_walk import pose, walk_config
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

    def marks(x, pair):
        rows = []
        for i in pair:
            eye, yaw = pose(i, 8)
            dx, dy, dz = np.array([x, 2.0, 1.2]) - eye
            a = np.deg2rad(yaw)
            right = dx * np.cos(a) - dy * np.sin(a)
            forward = dx * np.sin(a) + dy * np.cos(a)
            xy = [float(480 * (1 + right / forward)), float(480 * (1 - dz / forward))]
            rows.append(dict(frame=f"p{i:06d}_v00.jpg", xy=xy))
        return rows

    def measure(pair, reference, height):
        observation = dict(name="bar", metres=reference, a=marks(-0.5, pair), b=marks(0.5, pair))
        result = check_capture_length(root, observation, transform, height)
        print(pair, reference, result.status, result.estimated_m, result.reason)

    for pair in combinations(range(8), 2):
        measure(pair, 1.0, scale)
    measure((0, 4), 2.0, scale)
    measure((0, 4), 1.0, None)
PY
```
