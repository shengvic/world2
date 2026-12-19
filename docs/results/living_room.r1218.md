# Living room S4 run on Kaggle T4

**18 December 2026 · r1218.** The planner sampled **20/20** distinct routes,
completed **20/20** drives and reached **17/20** goals within 0.50 m. This passes
`M4.planning` at the original threshold. The full comparison has **21 binding
passes, zero failures, two pending reviews and one exception**. The new PLY
and shared SimRoom silhouette reviews remain **pending**. The
[archived phone report](living_room.md) keeps its own evidence.

[Measurements and hashes](living_room.r1218.json) · [Earlier floor check](living_room.floor.md) ·
[Reproduction](../runbooks/living-room-verification.md#check-the-goal-panel-on-a-new-proxy) ·
[S4 procedure](../specs/S4-phone-capture.md#65-the-run)

## What fixed the two missing goals

On each corrected r1217 grid, two requests exhausted all 50 attempts. On the
local grid, 93 of the 100 rejected pairs were over 3 m apart. Plenty of shorter
routes existed. The living room now enables `fill_missing_goals` (ADR-058).
It finishes the original draw and keeps every distinct ordered pair at its
original index with its path and yaw. It fills skips and repeats uniformly
without replacement from unused pairs in the same 1–3 m band. Each new pair
must have an A* path on the same inflated grid. A shortage still produces skips.

| Proxy with C3 B | Eligible pairs | Seed 0, original → final | Filled indices, zero-based | Complete sets before → after, seeds 0–99 |
|---|---:|---:|---|---:|
| Corrected r1217, local | 170,628 | **18 → 20** | 13, 14 | 29 → 100 |
| Corrected r1217, Kaggle CPU | 166,864 | **18 → 20** | 8, 17 | 25 → 100 |
| Fresh r1218, Kaggle T4 | 538,412 | 20 → 20 | None | 97 → 100 |

Across 300 draws, comparison with the archived sampler confirmed that the fix
preserved all 5,751 original episodes, including their paths and yaw, and filled
the remaining 249 slots. The two corrected proxies each yielded 20 distinct pairs
with 19 distinct destinations at seed 0. On the unmodified f1214 and r1217 grids,
the new code reproduced the route inputs of all 160 saved drives.

An independent test enumerated 107,255 ordered pairs on 300 small grids. The
sampler returned exactly the available count up to 20, including on the 53 grids
with one to 19 pairs and the 134 with none.

**The fresh seed-0 draw needed no replacements.** The two earlier proxies demonstrate
the fix on the original failure cases. On the new proxy only seeds 17, 38 and 47
needed a replacement. The driving test used the preselected seed 0, with 20 distinct
starts and 20 distinct destinations. Straight-line distances ranged from 1.14 to
2.98 m, with a median of 1.84 m.

Rollouts and planning kept the owner-approved C3 B configuration
(`coverage_min_frac = 0.005`, ADR-054 D2). The fresh proxy had 20.31 m² of
free floor in 15 connected regions. Six could support an eligible pair. The
draw covered three. At the default 0.1 cut, only 0.22 m² was free. All three
grids had zero eligible pairs at that cut.

## Driving results

The T4s generated 300 training rollouts of 60 frames each. V-JEPA 2 produced
finite features for every rollout. The predictor trained for 16,000 steps.
Validation held out 30 whole rollouts (630 windows). Four-step error improved
31.05% over copying the last latent. Six-step position error was 0.0882 m.
The blocked-step predictor scored 0.8858 AUROC and the critic averaged 0.8415.

| Controller | Sampled | Completed | Reached within 0.50 m | Missed indices |
|---|---:|---:|---:|---|
| Headline, commanded heading with re-localisation | 20 | 20 | **17 (85%)** | 3, 4, 18 |
| Without re-localisation | 20 | 20 | 16 (80%) | 3, 4, 6, 18 |
| Heading from the pose head | 20 | 20 | 19 (95%) | 18 |
| True simulator pose | 20 | 20 | 17 (85%) | 3, 4, 18 |
| Executed A* baseline | Same 20 | 20 | 17 (85%) | 3, 4, 18 |

All four learned-planner variants used one set of routes drawn before driving.
Local replay matched all 80 indices, starts, destinations and initial headings.
It reproduced Kaggle's drive breakdown byte for byte. The registered protocol
requires 20 completed drives and at least ten successes (ADR-043).

A* found a path for every pair. The headline planner reached all 13 goals with
zero or one corner and four of seven on paths with more turns. Each miss used
all 40 decisions. The pose-head variant reached two of those goals, with 73
blocked frames across the run compared with five for the headline.

| Goal index | Straight distance | A* path | Corners | Headline closest approach | Blocked frames in executed A* |
|---:|---:|---:|---:|---:|---:|
| 3 | 2.98 m | 3.57 m | 3 | 1.41 m | 34/80 |
| 4 | 1.14 m | 1.16 m | 2 | 1.13 m | 74/80 |
| 18 | 2.10 m | 2.75 m | 4 | 1.34 m | 42/80 |

The headline planner took 368 two-frame actions. Successful episodes also
record a final stop check. Across 20 starts and 736 simulated frames, only
19 of 756 positions were free under the default coverage cut. Every drive
used floor added by C3 B. The [previous 20/20 reach rate](living_room.r1217.md)
came from different routes on one 0.88 m² region. Neither run establishes how
the robot would perform in the physical room.

## Capture and reconstruction

Both local solves used the same two private iPhone 15 landscape clips and the
same 610 frames. Ten preflight checks passed. The remaining warning covered
the seven previously accepted soft stretches. The longest lasted 5.7 s.

| Camera solve | Registered in the largest model | Fraction | Outcome |
|---|---:|---:|---|
| First | 548/610 | 89.84% | Rejected before upload |
| Second, run in isolation | 565/610 | 92.62% | Passed the unchanged 90% gate |

Matched by frame name, all keypoints, descriptors and 6,110,131 raw matches
agreed. The inlier sets first differed at geometric verification, on 12,575
image pairs. The second solve registered all the frames the first placed plus
17 more from the first clip. The source of that variation remains uncertain.
Only the second solve entered the private campaign. Its OPENCV lens fit had
9.90 px maximum distortion. Undistortion retained 97.30% valid area.

The uninterrupted 7,000-step reconstruction produced 600,000 Gaussians,
**27.33453 dB PSNR** and **0.92929 SSIM** on eight evaluation views. An
independent interruption at step 2,000 and the three shared-checkpoint
comparisons all gave **0.00000 dB** gap against a 0.10 dB limit. Each view's
scores agreed across all five evaluations. The 70 logged losses and Gaussian
counts per trajectory agreed at printed precision. The exported parameters
matched the final checkpoint.

Across 71 held-out views, rotating the directional colour coefficients during
alignment reduced mean absolute RGB error against the original reconstruction
from 0.03435 to 0.00000170 on a 0–1 scale.

## Floor, boxes and names

The first plane left 17.94% of sparse tracks more than 4.2 cm below the floor.
The guard selected the lower surface, reducing tilt from 5.56° to 1.62°.
Only 480 of 61,509 tracks (0.78%) remained below the cutoff. A local fit
confirmed this choice. Scale still depends on the 1.40 m camera-height prior.

On 120 SAM 2 views, 130 groups produced 91 candidate boxes. Eleven were absorbed.
No box was removed for being outside the room. Five of 80 retained objects
were dynamic. The largest movement on settling was 0.013 mm.

| Box geometry | Median mask IoU | Boxes at or above 0.50 |
|---|---:|---:|
| Initial | 0.28540 | 10/80 |
| Fitted, binding | **0.57560** | 53/80 |
| Exported | **0.57560** | 53/80 |

The replay matched all 600,000 Gaussian assignments. None of the five
proposed support moves qualified. All 80 per-object IoUs stayed unchanged
at export.

CLIP ViT-B/32 accepted **14 of 80** labels against a minimum of six.
Five had three agreeing views, eight had four and one had five. Of the
remaining 66, 51 missed both thresholds, 14 missed confidence alone and
one missed agreement alone. Naming preserved the IDs, geometry and physics.

The replay reproduced all 400 crop selections. The 14 accepted objects had
14 different sets of five crops. Some views were shared, with 230 distinct
crop images across all 80 objects. Label counts measure agreement under the
configured rules. Class accuracy remains unverified.

## Re-localisation

| Input, same 40 of 71 held-out views | Median position error | Median yaw error |
|---|---:|---:|
| Real photos | 25.85 cm | 3.51° |
| Rendered control with the same offsets | 23.14 cm | 3.37° |
| No-offset control | 0.00 cm | 0.00° |

The real-photo position error exceeds 10 cm. The rendered control also
exceeds that limit, so the position check stays pending under ADR-048 C2 B.
Yaw passes its 5° limit. Both are logged checks.

## Verification and scope

The [gate register](../../configs/gates.yaml) gives a **pending** verdict.
The one gate exception is SimRoom depth alignment under ADR-024. C3 B is a
separate configuration exception under ADR-054 D2. No installation credit
is claimed. The repository check covers the clean base commit `da9bd4454a2f`.
Its CI result does not cover the uncommitted fixes.

The new PLY has SHA-256
`987547c9a5f7437c8dc8f9cf4f0335b0616acbf0ff92b4dcee419f4828d6d859`.
Only its hash was checked. The owner left its review pending. Earlier
approvals apply to other files.

The [local verifier](../../experiments/phone_audit.py) initially flagged a
single difference. The true-pose control had 369 unblocked two-frame actions
and one action with a single blocked frame. No action had a majority of its
frames blocked, so AUROC was undefined. The raw metric is `NaN`. The strict
report records `null` and the exact field path under `nonfinite_nulls` (ADR-043).
The verifier now checks both the conversion and the full list of paths.
The downloaded metrics and report are unchanged.

Independent local runs under Python 3.11 and 3.13 reproduced all gate
records apart from their generation times. Rendering the same evidence
and acceptance record gave byte-identical JSON and Markdown reports.

### Jobs and GPU time

Both raw clips stayed local. All 193 source files and 616 prepared capture files
matched the private dataset after download. The frozen source was
`da9bd4454a2f+worktree.c00576ef30795801`. Capture ran locally. All five
private Kaggle jobs completed at version 1. The audit verified all five job
receipts, 33 declared outputs and the links between stages.

| Job | Worker | Declared outputs checked |
|---|---|---:|
| Reconstruction, restart controls, proxy and colour check | 2 × T4 | 11 |
| Naming | CPU | 3 |
| Rollouts, features, training, planning and re-localisation | 2 × T4 | 12 |
| Evaluation and report | CPU | 4 |
| Independent throughput workload | 2 × T4 | 3 |

The seven accelerated stages in the ten-stage S4 chain total **2.8812 hours**
under the six-hour stage-time rule. The independent workload produced **1,000
rollouts × 64 frames**. It checked every segmentation and depth array and the
RGB and proxy video container metadata. Setup, rendering and inspection took
2,508.6 seconds on two T4s, or **1.3937 allocated GPU-hours** against a limit of
four. The workload is separate from the 300 training rollouts.

All three GPU jobs together used 4.1157 hours of script time. Including both
devices, setup, restart controls and the separate workload, the receipts
account for **8.2313 device-hours**. Kaggle billing was outside this measurement.
