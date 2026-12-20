# Living room navigation and real-photo localization

**18 December 2026 · r1218 component checks.** The [full S4 run](living_room.r1218.md)
still records 20 sampled pairs, 20 completed drives and **17 goals reached**.
The PLY and shared silhouette reviews remain pending. The diagnostic drives
below use the original proxy. All object IDs refer to its simulated occupancy
grid. Physical clearance in the room remains unmeasured.

**Real-photo localization passed on 40/40 original views and 31/31 other
views from the same capture.** The [numeric record](living_room.localization.json)
includes the paired controls, route diagnostics, logged gate results and
checksums. Navigation still uses its original search.

## Real-photo results

On the original 40 photos, the new solver reduced median position error from
**25.85 cm to 1.64 mm** and median yaw error from **3.514° to 0.017°**.
It improved position on every start. The original grid made 29 starts worse.
The last three rows show the separate check on all remaining validation views.

| Search and observation | Median position | Median yaw | Worst position | Worst yaw | Within 10 cm and 5° |
|---|---:|---:|---:|---:|---:|
| Original grid, photos | 25.85 cm | 3.514° | 56.00 cm | 7.097° | 6/40 |
| Original grid, renders | 23.14 cm | 3.368° | 56.00 cm | 7.097° | 9/40 |
| Original grid, photos from correct start | 0 | 0° | 58.21 cm | 0° | 39/40 |
| Depth, same photos | 1.64 mm | 0.017° | 8.73 cm | 1.514° | 40/40 |
| Depth, same renders | 0.010 mm | <0.001° | 2.63 cm | 0.409° | 40/40 |
| Depth, same photos from correct start | 0 | 0° | 1.15 cm | 0.091° | 40/40 |
| Depth, remaining photos | 1.50 mm | 0.010° | 2.85 cm | 0.542° | 31/31 |
| Depth, remaining renders | 0.009 mm | <0.001° | 7.28 cm | 1.398° | 31/31 |
| Depth, remaining photos from correct start | 0 | 0° | 0.69 cm | 0.059° | 31/31 |

The two [logged S4 checks](../../configs/gates.yaml) use **medians**.
Position requires the rendered control to meet 10 cm first (ADR-048 C2 B).
The original grid left position pending and passed yaw. Each new panel
passed both checks independently. The last column above also tests every
view against both limits. Worst position and yaw may occur on different views.

Two of the first 40 photo starts needed additional map views. All 31 other
starts worked without retries. When given the correct pose, the solver kept
33/40 and 21/31 unchanged and moved the others by at most 1.15 cm. All
213 new searches count, including those with no update.

The medians hide a short stretch of harder views. **34/40** original
photos and **30/31** other photos finished within 1 cm. All four errors
above 2 cm occurred at validation indices 35, 36, 38 and 39. At index 39
only 10 of the first 28 matches agreed with the fit. One update improved
the position from 20.06 cm to 8.73 cm, the largest remaining error.
The second proposal failed RGB verification. The solver kept the first.

These errors measure agreement with COLMAP on one reconstruction. The
initial estimate supplies camera intrinsics, height, pitch and roll. Each
perturbed start is 10–25 cm and 5–12° from the registered pose. This test
establishes local recovery in x, y and yaw. It does not measure global pose
recovery, accuracy against a physical survey or performance in another room.

## Where the three drives lost progress

All four planner variants used the same starts, headings and goals. The
[offline replay](../../experiments/goal_diagnosis.py) verified all 80 saved
drives against the original scene and splat hashes, timing, actions, distances
and blocked moves. The success radius was 0.50 m. Goal indices start at zero.

| Goal | Closest / final distance | Blocked moves in 80 frames | True-pose target segments crossing blocked cells | A* drive on the same grid |
|---|---:|---:|---:|---|
| 3 | 1.407 / 1.429 m | 0 | 16/40 | From frame 47, 34 refused moves at object 8 |
| 4 | 1.132 / 1.715 m | 1 | 13/40 | From frame 7, 74 refused moves at object 11 |
| 18 | 1.345 / 1.371 m | 2 | 18/40 | Eight early refusals at object 39, then 34 at the same cell as goal 3 |

All three pairs have an A* route on the grid used by the executor. The planner
adds 10 cm to that grid for its collision cost. The added clearance separates
the endpoints for goal 3 and covers the starting cells of 4 and 18. Even after
the planner snaps blocked endpoints to free cells, all three lack a route on
the larger clearance grid. Removing the capture coverage mask in a geometry
check leaves those three disconnected. The obstacle footprints alone suffice.

The planner then takes waypoints from the execution grid while its collision
cost still uses the larger clearance. It aims 0.90 m along the route, which can
put a turn between the current pose and target. The table counts straight
segments from the true-pose planner's decision pose to that target. These
counts describe the target geometry. The planner can choose a curved path.

**The learned planner kept changing direction.** No successful headline
drive switched between forward and reverse more than six times. Each miss
switched at least 13 times. The counts below exclude turns in place. The
starting position is frame 0. Successful drives can end early.

| Goal | Forward/reverse switches | With true pose | Nearest frame, headline | True-pose targets inside the extra 10 cm |
|---|---:|---:|---:|---:|
| 3 | 13 | 12 | 50/80 | 14/40 |
| 4 | 15 | 23 | 49/80 | 0/40 |
| 18 | 14 | 15 | 78/80 | 6/40 |

On **3**, the planner travelled 3.47 m, almost the 3.57 m length of the A*
route, without clearing the turn. On **4**, even the first straight segment
to a waypoint crossed a blocked cell. The true-pose planner never got closer
than its start, despite travelling 2.52 m. Its targets themselves were
outside the extra margin. On **18**, the planner got closest two frames
before time ran out. The separate clearance trial below recovered this goal.

The planner spent all 40 decisions on intermediate waypoints for each miss.
Giving it simulator poses produced the same three misses, with zero blocked
moves and zero replans on all three. Disabling relocalization also lost goal 6.
The learned heading variant reached 3 and 4 but still missed 18. Thus pose
estimation can change individual drives, but perfect pose feedback alone did
not resolve these misses. Real-photo localization runs in a separate stage.

### Three controlled checks

**Steering.** The original A* controller advances while turning. On goal 4
the 15 cm waypoint tolerance let it skip the first bend 14.1 cm from the
start. It dropped the next waypoint at 13.7 cm on frame 7 and steered
toward the goal. Its next move hit the inflated footprint of object 11.
On goals 3 and 18 the last 34 attempted endpoints all fell in one cell.

With true poses and the original budget A* reproduced the stored 17/20 and 150 blocked
moves. Doubling the budget to 160 frames left it at 17/20 with 390 blocked
moves. Holding forward speed at zero while heading error exceeded 15° reached
**20/20 with zero blocks** in the original budget. Goals 3, 4 and 18 took
64, 18 and 67 frames. This tests feasible execution and corner cutting with
the A* controller. The learned planner remains unchanged.

**Clearance.** The additional margin broke six routes, including three
successful drives (8, 11, 15). Two private T4 jobs each ran the original
planner and one change on these six pairs. The execution grid, coverage
cut (C3 B, 0.005), model, starts and frame budget stayed fixed. Both fresh
controls reproduced all six archived outcomes. Five action sequences
differed from the archive. Across the two new jobs all six control records
agreed on every original field except elapsed time. The comparisons below
use these fresh controls.

| Planner on the same six pairs | Goals reached | Blocked moves | Missed goals |
|---|---:|---:|---|
| Control, extra 10 cm | 3/6 | 29 | 3, 4, 18 |
| Remove the extra 10 cm | 4/6 | 83 | 3, 4 |
| Shorten obstructed waypoints, retain 10 cm | 3/6 | 1 | 3, 4, 18 |

Removing clearance helped goal 18 in this trial and increased blocked
moves on 3 and 4.

**Visible waypoints.** The second test kept the margin. Whenever a blocked
cell hid an intermediate target from the estimated pose, the trial planner
reduced lookahead in 5 cm steps until it found a clear segment. It used
the route heading there. It left final goals, replan checks and targets
without a visible alternative unchanged. The rule applied only when the
estimated pose lay in a free cell.

| Goal | Changed decisions | First changed target | First changed action | Closest in control | Closest with shorter lookahead |
|---|---:|---:|---:|---:|---:|
| 3 | 24 | 11 | 12 | 1.298 m | 1.292 m |
| 4 | 16 | 0 | 10 | 1.005 m | 1.140 m |
| 18 | 17 | 9 | 10 | 1.387 m | 1.372 m |

Decision indices start at zero. On all three missed drives the targets
and actions agreed until the first changed target. On 4, the first target
moved 40 cm but the first ten commands were identical. Eventually its 28
blocked moves fell to zero while switches of direction rose from 12 to 20.
On 8, 11 and 15 every target and action stayed identical.

**Conclusion.** Corner cutting explains the A* stalls. The learned planner
also struggles to make progress around the bends, even with exact pose
feedback or the shorter waypoints. Removing the margin helped
only one of the three and increased the number of refused moves.
These results support keeping the margin. A useful next test is whether
turning before translation and reducing reversals helps the learned planner
on all 20 pairs. The steering result above applies only to A*.

## Why the original photo search failed

The original 40 starts were a median 19.17 cm from their COLMAP reference.
On private T4 the grid trace reproduced all 40 rendered outcomes and render
counts. This trace used camera parameters and rendered observations only.

| Grid pass | Median position error | Farther from reference than at start | Already unable to reach 10 cm |
|---|---:|---:|---:|
| 30 cm / 15° | 27.89 cm | 31 | 12 |
| 10 cm / 5° | 26.97 cm | 29 | 23 |
| 10 cm / 5° | 25.64 cm | 27 | 31 |
| 3.33 cm / 1.67° | 23.14 cm | 28 | 31 |

On 33 first passes, the photometric winner scored better than every candidate
at the nearest sampled translation. The grid could compensate for a yaw
error with a wrong translation. Each later pass stayed near its winner.
The last column allows the sum of all remaining steps along **each** axis,
then measures the minimum possible distance to the reference. Once that
lower bound exceeds 10 cm, even perfect choices cannot recover the pose.
The error appeared on the map's own renders before any photo exposure gap.

## What changed

The [depth solver](../../src/world2/eval/depth_matches.py) receives an
image, a starting camera and the map renderer. It matches SIFT features
in both directions, lifts the rendered points with camera-axis depth,
then fits x, y and yaw with robust reprojection error. Every update stays
within 30 cm per axis and 15° of the original start. At least six matches
must agree within five pixels. A fresh render must reduce mean absolute RGB
error by more than 0.1%. The solver can accept up to six updates.

When the initial matches lack agreement, the solver can seek matches in
four map views 15 cm away along the two horizontal axes. Each retry uses the
same bounds and verification. A failed fit keeps the last verified estimate.
All starts count. The solver has no access to the scoring pose or sampled
offset. Reference colour fitting stays off.

Only `living_room` opts in. The original grid remains available with
`search=grid`. The [decision](../../memory/DECISIONS.md#adr-059--depth-assisted-planar-localization-for-real-photos-2026-12-18)
preserves ADR-048's control requirement and the two logged limits.

## Validation protocol

The [reproduction steps](../runbooks/living-room-verification.md#diagnose-navigation-and-check-real-photos)
use the original capture, recon and proxy. Development used only rendered
observations from the 40 original camera poses. We chose the feature
threshold and retry strategy before evaluating the new solver on photos.
The frozen code passed the following checks on private Kaggle T4.

| Rendered trials on the 40 cameras | Within both limits | Worst position | Worst yaw |
|---|---:|---:|---:|
| Original starts, seed 0 | 40/40 | 2.63 cm | 0.41° |
| Alternate starts, seed 1 | 40/40 | 1.41 cm | 0.21° |
| Alternate starts, seed 2 | 40/40 | 1.91 cm | 0.30° |
| Seed 0 with a simulated exposure and colour shift | 40/40 | 2.41 cm | 0.37° |

These are 160 tests on 40 views. The exposure test scaled RGB by 0.85,
0.93 and 1.10, added 0.02 and clipped to the unit interval. The solver
received the altered observation without the transform.

### Independent input check

The original reconstruction had 494 training and 71 validation cameras.
The [comparison](../../experiments/reloc_comparison.py) checks the image,
camera and map fingerprints, start offsets, controls and per-view summaries.
The two panels cover the 71 validation indices exactly once. All 71 image
digests differ. The first 40 observations match the archived inputs. A
private Kaggle CPU run reproduced all 71 T4 image and transformed-camera
hashes. On both Kaggle and the Mac, all 565 registered images were distinct
before decoding, after decoding and after resizing. All 616 files in the
prepared capture matched the T4 input archive.

On the Mac all 71 decoded validation images and original cameras matched
Kaggle. Their first differences arose in the resize to 1,024 pixels on the
long side and the camera transform into world coordinates. All 71 resized
image hashes and 52 transformed camera hashes differed. Using OpenCV 4.14
on the Mac in place of 5.0 gave the same Mac hashes. The camera parameters
agreed to ten decimal places.

To bound the image difference, both machines computed an independent area
average using integer pixel overlaps. The exact numerators matched for
every image. Adding the two maximum deviations from that average bounds
the difference to **0.001584** per channel on a scale of 0 to 1, or less
than 0.41 of one 8-bit level. The scoring comparison uses T4 inputs on
both sides. Resume checks still require exact hashes.

### Provenance and cost

The final calibration and photo runs used the same six changed files
(`reloc.48030318fbd77777`) on the frozen r1218 source. The photo job
`shengruan/world2-loc-photos-r1218` v1 ran the actual `reloc_real` stage
twice with gsplat on Kaggle T4, each time with an empty checkpoint directory.
On the same 40 photos, the search used 190 renders instead of 4,294.
Measured time for all three arms fell from 1,305.7 to 131.4 seconds.
The 31-view stage took 100.2 seconds. These times come from different jobs.

Eight private T4 jobs used 0.977 hours of script time, or 1.955 allocated
GPU-hours for two devices per job. The independent CPU check took 84.7
seconds. These figures exclude queueing and platform startup and are
separate from the full S4 run. The downloaded scripts, service metadata,
nine receipts and 17 output files verified against the recorded hashes
and settings.

Python 3.11 and 3.13 produced identical navigation and photo comparisons
and rendered the same three photo reports. Both versions recovered all
213 cached rows with the exact inputs and rejected mismatched keys.
Each of the three localization evidence maps and the full r1218 report
passed `acceptance --verify`. The archived measurements, review evidence
and thresholds are unchanged.
