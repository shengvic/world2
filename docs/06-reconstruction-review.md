# Can World2 turn phone video into a usable 3D world?

- **Status** — Engineering analysis of `main` at `1f834eb`. Local experiments are exploratory. No change to defaults, release criteria or recorded results.
- **Last updated** — 2026-12-14
- **Related** — [Architecture](01-architecture.md), [evaluation §4.8](03-eval-plan.md), [phone capture](specs/S4-phone-capture.md), [decisions](../memory/DECISIONS.md) ADR-006, 019, 024, 041, 043 and 048.

**Keep COLMAP and 3D Gaussian Splatting for dense captures.** World2 can already make a plausible walkthrough near the recorded path. Accurate measurements, convincing edits and dependable navigation each need their own evidence. The most valuable immediate fix is to preserve color when aligning the world. The most important product investment is to validate the geometry that objects and paths depend on.

Three results from the CPU replay drive this recommendation.

- Correcting the color basis raised mean PSNR after alignment from **23.18 to 26.25 dB** on 71 phone views, without retraining.
- The usual 2D box fit improved mask overlap while more than doubling the share of high-opacity centers over 10 cm outside their assigned box.
- A contact check caught **all four** large object movements across two rooms. A proposed fix stabilized the phone scene but badly displaced one object relative to its masks.

| Product claim | Assessment today | What would increase confidence |
|---|---|---|
| Explore a room recorded on a phone | Feasible on a successful capture. Image scores are lower on the second clip. Three earlier recordings registered only 48–65% of frames. | Test both clips, a continuous unseen section and a new camera height. |
| Move or remove selected objects | Feasible for reviewed objects. Wrong point assignments move background with an object. Unseen surfaces leave holes. | Validate object ownership and the region revealed by each edit. |
| Read dimensions or navigate in the real layout | Unverified. Scale uses a camera-height prior, support can be unstable, and some apparent free space has weak observations. | Independent dimensions, clearances and surveyed free/blocked locations in two places. |
| Recover the full room from a few photos or one photo | Research scope. Multiple views constrain shared surfaces. A single view allows many different hidden layouts. | Treat inferred surfaces as uncertain. Keep generated regions separate from observed evidence. |

## 1. Where the 3D information comes from

1. **Geometry from motion.** A pixel constrains a point to a ray. Matching the same feature from displaced cameras lets COLMAP triangulate it. Bundle adjustment refines cameras and points by minimizing reprojection error. Rotation in place gives little depth information. In rectified stereo, depth is approximately focal length × baseline ÷ disparity. At a fixed pixel error, distant surfaces and short baselines have larger depth uncertainty. See the [COLMAP workflow](https://colmap.github.io/tutorial.html) and [capture code](../src/world2/capture/colmap.py).
2. **Appearance from repeated rendering.** World2 seeds ellipsoids at sparse points. Each carries a center, orientation, three scales, opacity and directional color. The renderer projects them into image ellipses and blends front to back. A splat contributes its opacity times the light transmitted by the splats in front. The [trainer](../src/world2/recon/train.py) combines 80% L1 and 20% (1 − SSIM), with opacity and size penalties, MCMC density control and spherical harmonics up to degree 3. Multiple depth arrangements can explain similar pixels. A Gaussian center therefore has no guarantee of sitting on a physical surface. See [Kerbl et al., 3DGS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).
3. **World coordinates from assumptions.** Uniformly scaling the points and camera translations preserves perspective. The [proxy stage](../src/world2/stages.py) fits a floor, rotates it to z-up and scales the selected cameras' median height to [1.40 m](../configs/scene/living_room.yaml). The phone run used sparse points for its thin-floor fit. A 10 cm error in the assumed 1.40 m changes lengths by about 7% at fixed floor fit. A low reprojection error cannot detect this.
4. **Objects and physics from a second model.** SAM 2 masks in up to 120 views vote for object IDs through [visibility and overlap](../src/world2/proxy/lift.py). World2 fits oriented boxes and [refines their silhouettes](../src/world2/proxy/refine.py). [Physical priors](../src/world2/proxy/priors.py) supply mass, friction and mobility. MuJoCo simulates that approximation. JEPA learns from those rollouts, so good predictions can reproduce the same geometric errors.

## 2. How far the existing evidence goes

| Recorded scene | Mean PSNR / SSIM | Median object mask IoU | Largest center movement during 2 s of settling |
|---|---:|---:|---:|
| [Mip-NeRF 360 room](results/mipnerf360_room.md) | 31.87 dB / 0.9375 | 0.528 | 38.4 cm |
| [Mip-NeRF 360 garden](results/mipnerf360_garden.md) | 25.08 dB / 0.8020 | 0.582 | <0.01 cm |
| [Phone living room](results/living_room.md) | 27.63 dB / 0.9298 | 0.511 | 148.9 cm |

All three image scores cover eight views each. The benchmarks ship camera poses. The phone is the end-to-end capture test. It registered 565 of 610 frames with 0.638 px mean reprojection error and 61,405 sparse points. The 7,000-step, 600,000-splat fit took about 12 minutes on a T4. Reconstruction and proxy consumed about 0.34 of the 2.25 reported GPU stage-hours, against 1.19 for JEPA training. These are last-session stage times, excluding failed runs and startup. [ADR-041](../memory/DECISIONS.md) records the capture history and accounting.

The [split](../src/world2/recon/dataset.py) reserves every eighth camera after pose recovery. The [evaluator](../src/world2/recon/eval.py) scores the first eight of them under the [current cap](../configs/recon.yaml). All eight phone views came from clip one. Across all 71 validation views the median distance to the nearest training camera was 6.9 cm in the scaled reconstruction. This tests nearby interpolation. COLMAP also used the validation images to estimate poses and sparse structure.

## 3. What the local replay uncovered

### A. The coordinate change loses directional color

[GaussianSet.transformed](../src/world2/recon/gaussians.py) rotates centers and orientations but copies the spherical harmonic coefficients. [The GPU backend](../src/world2/render/backend.py) passes those coefficients to [gsplat](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/rendering.py#L458-L495), which evaluates color along the camera-to-center direction in the current frame. The phone's alignment rotates the coordinate basis by 125.8°. A corresponding change to the camera should leave the image invariant.

I replayed all validation cameras at the reconstruction resolution with an independent CPU splat rasterizer. Only the color evaluation changed between columns. For world rotation R and world direction d, the corrected column evaluates the original coefficients at Rᵀd.

| Paired views | Aligned geometry, unchanged color basis | Corrected direction | Constant color only |
|---|---:|---:|---:|
| First 8 | 24.95 dB | 27.63 dB | 24.93 dB |
| Clip 1, 41 | 24.19 dB | 27.23 dB | 24.77 dB |
| Clip 2, 30 | 21.81 dB | 24.92 dB | 22.64 dB |
| All 71 | **23.18 dB** | **26.25 dB** | **23.87 dB** |

The correction improved 68 of 71 views. It recovered quality already present before alignment. The published reconstruction score is measured upstream of this transform. The corrected CPU values matched each of the eight stored pre-alignment GPU scores within 0.003 dB. Seventeen corrected views still fell below 24 dB. The worst was 12.80 dB. These are local diagnostics, without a new CUDA run.

**Fix first.** Rotate the degree 1–3 coefficients once when baking the global alignment, preserving degree 0. Alternatively transform the direction at evaluation, exactly once. Test image invariance under jointly transformed cameras and splats, including an inverse round trip, on the full-SH path. Check downstream exports and version the transformed asset so previous assets cannot be corrected twice. Leave the artistic choice for rotating a single edited object separate from this coordinate conversion.

### B. A useful surface signal is hidden by averaging

At an occluding edge, expected depth can lie between the foreground and background. I compared normalized opacity-weighted camera-z depth with the first depth where accumulated opacity reaches 0.5. I projected tracked COLMAP points into the 71 held-out views and sampled the same pixel for both estimators.

| Internal check | Expected depth | 50% opacity crossing |
|---|---:|---:|
| Median absolute difference across 60,898 observations | 11.3 cm | **3.0 cm** |
| 90th percentile | 73.0 cm | **21.5 cm** |
| Within 10 cm | 46.7% | **78.9%** |
| Median after giving each of 26,944 tracks equal weight | 10.5 cm | **3.3 cm** |

The crossing had lower median error in 69 of 71 views. Filters were track length ≥3, maximum ray angle ≥3°, COLMAP point error ≤1 px and accumulated opacity ≥0.95. Both clips showed the same direction of change. These are mostly textured points that helped initialize the reconstruction. They share its pose and scale errors. **The 3.0 cm result measures self-consistency, with no independent accuracy claim.**

A countercheck on [SimRoom's exact ray-box depths](../configs/validation/synthetic-dense.yaml) gave 8 of 20 views below 2 cm for expected depth and 6 for the crossing at default smoothing. At dense-profile smoothing both gave 20 of 20. Keep the existing depth contract. Test crossing depth alongside opacity, depth spread and cross-view agreement for visibility and floor evidence. [Mask lifting](../src/world2/stages.py) currently passes no rendered depth and falls back to a filtered center z-buffer with 20 cm tolerance. A change to the renderer alone would leave that path untouched.

### C. Fitting a silhouette can separate the collision box from the visible object

The [box optimizer](../src/world2/proxy/refine.py) independently changes xy, yaw and size to match up to 16 large masks. Its score ignores occlusion by neighboring objects. The attached splats stay where they were. The pipeline scores the masks **before** adjusting boxes for physical support. A good silhouette from a narrow range of angles can hide a displacement along the viewing direction.

I replayed lifting and refinement with the same 120 phone masks, 69 objects, 600,000 splats and optimization budget. I measured the shortest Euclidean distance from each assigned center to its own oriented box, zero inside. The table uses the 14,419 assigned centers with opacity above 0.3. The outside share is a diagnostic of agreement between representations. A wrong label, a stray splat, a poor box and a deliberately simplified collision shape can all contribute.

| Phone replay | Median IoU after support adjustment | Centers >10 cm outside | Total box volume¹ | Movable objects | Max settle movement |
|---|---:|---:|---:|---:|---:|
| Skip silhouette refinement | 0.291 | 23.2% | 37.1 m³ | 10 | 13.4 cm |
| Current refinement | 0.508 | 54.5% | 36.8 m³ | 10 | 148.9 cm |
| Add a penalty for distant centers | 0.520 | 25.0% | 44.0 m³ | 4 | 1.7 cm |
| Also penalize changes in volume | 0.506 | 27.3% | 35.4 m³ | 6 | 16.0 cm |

¹ Sum of individual box volumes. Overlapping volumes count more than once.

I added `0.30 × mean(clip((distance_m − 0.05) / 0.20, 0, 1))` to each object's negative mask IoU. The last row adds `0.10 × abs(log(volume / initial_volume))`. These are exploratory weights. The optimizer kept its existing acceptance check. The first penalty let boxes expand and the mobility rules fixed more objects. Even the identities of movable objects changed. On the 27 objects with masks beyond the 16 used in fitting, median IoU on those extra masks went from 0.452 to 0.444 with the first penalty. Those masks still contributed to lifting.

**Do not promote either setting yet.** Optimize geometry and mask agreement together, enforce plausible sizes and contact, and evaluate against separately labeled views and measured dimensions. Track the same movable IDs and the effect on paths. A drop in movement has little meaning if the relevant objects became static. Use a few collision primitives for objects such as tables where one solid box closes a real gap.

### D. Checking actual support catches a failure that final speed misses

[settle_mobility](../src/world2/proxy/objects.py) uses axis-aligned overlap to infer support. In the phone scene, object 51 had 57.7% overlap with object 24 under that approximation and **7.3%** using their rotated footprints. Its center lay outside the combined support area. It fell and came to rest. [The sanity check](../src/world2/eval/sim_sanity.py) measures final speed, penetration and determinism, so this can still pass.

I intersected each elevated dynamic box's oriented footprint with supporting tops within 1 mm of its base. I tested whether the projected center of mass was inside the convex hull of those contact patches. On the two saved indoor scenes this flagged precisely the four of 19 dynamic objects that moved over the logged 5 cm limit. They were phone IDs 25 and 51 and benchmark room IDs 11 and 52. The same flags held from 0.1 to 20 mm vertical tolerance. This is a retrospective check on two scenes, assuming each box has uniform density and level support.

A local search then tried horizontal shifts on a 1 cm grid within 15 cm, keeping the center at least 1 cm inside a supporting top and rejecting overlapping boxes using their oriented footprints and heights. It picked the smallest feasible shift for each flagged object.

- In the phone scene, moving 25 by 13.3 cm and 51 by 4.2 cm reduced the largest subsequent two-second displacement to 0.066 mm while retaining all ten dynamic objects. Those deliberate initial shifts are separate from the settling measurement.
- **The visual cost matters.** Object 51's mask IoU changed from 0.624 to 0.612. Object 25's fell from 0.709 to 0.342. The whole-scene median moved only from 0.508 to 0.506, hiding the damage. In the benchmark room, ID 11 had no feasible translation in this search.

Use the check to flag or reject bad placements. Allow a correction only when it also respects per-object image agreement and clearance. Otherwise revisit the segmentation, shape or support relationship. Automatically freezing or shifting every suspect would conceal errors.

### E. Density is a weak substitute for observed free space

The [coverage grid](../src/world2/sim/occupancy.py) counts Gaussian centers in vertical columns from −0.2 to 3 m, then smooths the counts. Walls can produce high density. Plain visible floors can produce very little. The original coverage mask plus robot clearance left only 0.72 m² free. The historical report records a failure, but zero of 20 episodes ran. ADR-043 makes this unmeasurable under current rules.

At the [scene-specific cut](../configs/scene/living_room.yaml) of 0.005, I reproduced 20.52 m² and 20 sampled pairs at seed 0. Only one start and one goal were on the default grid. **A sampled pair is not a completed plan.** Of 72 default free cells, 68 had a filtered sparse floor point within 25 cm horizontally. Only 378 of the additional 1,980 cells did. This uses the same track filters as §3B, without the opacity filter, and points within 5 cm of the fitted floor. Missing texture can also explain missing tracks.

Maintain separate maps for **observed free, occupied and unknown**. Fuse depth rays from multiple camera positions. Credit clear line of sight only up to a trusted surface, leave occluded space unknown, and require observations at the robot's body height. Track visual coverage for rendering separately. Validate manually labeled corridors and obstacles at fixed clearance before comparing planners on the same start–goal pairs. The stored real-photo localization median of 22.4 cm and rendered control of 23.2 cm both miss 10 cm. Improve the search on the control before attributing the gap to photo realism (ADR-048).

## 4. Recommended order of work

| Order | Change | Decision test |
|---|---|---|
| 1 | Repair the global color transform and score all held-out views. Preserve the historical eight-view result alongside it. | Paired pre/post-alignment RGB agrees to numerical tolerance on gsplat. Check per-clip means, worst views and changes by camera height. |
| 2 | Make capture quality visible before training. Guide the user to walk sideways, close loops and revisit floor edges and occluded paths at another height. Record a measured distance and reserve a second, different dimension for validation. | Check parallax, registered coverage, scale error and independent doorway or corridor widths. Repeat in a second place. |
| 3 | Add contact and point-to-box checks before rollouts. Score each object again after support adjustment and after settling. | Preserve reviewed dynamic IDs, match unseen silhouettes and dimensions, and meet the logged displacement target without large hidden pose edits. |
| 4 | Test opacity-crossing depth and visibility-weighted label votes on stored splats. Fuse evidence into the three-state map. | Compare false-free cells, surveyed usable area, path clearance and per-object edit leakage. Require 20 completed goals for the existing planning score. |
| 5 | Only if geometry is still limiting, compare confidence-weighted depth supervision and a surface-based representation against the same captures. | Hold poses, image splits and T4 budget fixed. Compare depth tails, scale, free-space error, image quality, memory and time together. |

A low-cost first comparison is depth-guided 3DGS, motivated by [depth-regularized 3DGS for sparse views](https://arxiv.org/abs/2311.13398). [2D Gaussian Splatting](https://surfsplatting.github.io/) instead uses oriented surface disks in 3D with depth and normal constraints. It would require renderer and export compatibility work. For [few-view capture](specs/S7-few-view-worlds.md), test [VGGT](https://vgg-t.github.io/) as a pose and depth initializer against COLMAP. The [local adapter](../src/world2/capture/vggt.py) is a stub. For [single-image completion](specs/S8-single-image-worlds.md), label synthesized areas and exclude them from evidence of clearance. None of these alternatives was benchmarked here.

## Reproduction notes

The local review used the archived phone capture at `171881d`, phone reconstruction at `cb0a1fe`, phone proxy v3 at `4814eeb` and benchmark room proxy v2 at `48c3ef8`. The phone and benchmark room splat SHA-256 prefixes were `60438700c4d2` and `237713b339ef`. Private inputs and diagnostic scripts stay under ignored `out/` paths on the analysis machine. The replay guide is `out/diagnosis/geometry-review-20261214/README.md`.

The CPU check projected anisotropic covariances, used 0.3 pixel-space smoothing for the phone, sorted by camera z and composited front to back. It used the full degree-3 basis, checked against SciPy. It approximates CUDA rasterization. The default SimRoom worst view median was 2.360 cm versus the stored 2.362 cm. No acceptance report was regenerated.

Replaying lifting swapped two equal-count ID pairs (62/63 and 66/67). Matching them by Gaussian membership recovered all 600,000 assignments. The zero-penalty rerun then reproduced the stored refined boxes to floating-point precision. [The group count sort](../src/world2/proxy/lift.py) lacks an explicit tie-break. Pin a deterministic secondary key for new builds and preserve existing IDs through an explicit mapping when comparing versions.
