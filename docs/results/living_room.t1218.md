# Living room S4 — route guidance and the t1218 run

18 December 2026 · Private Kaggle T4 · C3 B (0.005, ADR-054 D2)

**The planner reached 20/20 on the original routes and 20/20 on a fresh
reconstruction.** On the original map it recovered goals 3, 4 and 18
without losing any of the other 17. On the fresh map all four variants
finished every drive with no blocked frames. Both comparisons held the
success radius, action budget and sampling rules fixed. One full-run
finish was less than a nanometre inside the scoring radius. A direct
steering control also reached 20/20 on each map in fewer commands.

**S4 remains open.** The fresh run has 21 binding passes, zero failures,
two pending reviews and one existing exception. The new PLY review remains
pending by request. The shared SimRoom silhouette also awaits review.

[Measurements and hashes](living_room.t1218.json) ·
[Corrected repeat](#repeating-the-corrected-stages) ·
[Reproduction steps](../runbooks/living-room-verification.md#check-route-guidance) ·
[Archived phone report](living_room.md)

## Same checkpoint and same 20 routes

Kaggle loaded the [r1218](living_room.r1218.md) predictor, proxy
and cameras. The starts, goals, initial headings and A* baseline
matched exactly, including all 17 earlier successes.

A second unguided run isolated the effect of guidance. Both sides of
this comparison loaded the checkpoint in evaluation mode and ran the
same planning code. Only `route_guidance` differed. The archived
stage had used a different predictor mode. The two unguided runs took
different actions on 17 routes but missed the same three goals.

| Goal, zero-based | Archived closest | Unguided closest | Guided closest | Commands, unguided → guided | Blocked frames, unguided → guided |
|---|---:|---:|---:|---:|---:|
| 3 | 1.4074 m | 1.2984 m | **0.3977 m** | 40 → 40 | 0 → 0 |
| 4 | 1.1317 m | 1.0048 m | **0.4054 m** | 40 → 29 | 28 → 0 |
| 18 | 1.3449 m | 1.3870 m | **0.4610 m** | 40 → 39 | 0 → 0 |

The farthest guided finish was 0.497315 m on goal 19. The log rounded that to
0.50 m. Scoring used the unrounded distance and required **less than 0.50 m**.
The same 40-decision limit applied to every drive. Each decision commands two
frames at 12 Hz. Counts here use the command trace, excluding any terminal
check after success. A* ran separately with its original controller and true
pose feedback. It reached 17/20 and missed the same three as the old planner.

### What changed at the bend

The [earlier tests](living_room.localization.md) ruled out pose drift as a
sufficient explanation. Even perfect pose feedback left all three misses.
A distant waypoint could pull the robot across a bend, and reversing
direction repeatedly used up the budget. On goals 3, 4 and 18 the matched
unguided planner switched between forward and reverse **11, 12 and
21 times**. The archived run had 13, 15 and 14 such changes. Guided CEM
turned in place 12, 22 and 18 times on those drives, with no reversals.
Goal 3 never hit an occupied cell. Avoiding collisions alone could not
fix that drive.

The living room now constrains the **first command** of each candidate
before the predictor evaluates it. Starting from the known pose, the guide
integrates the commands it has already issued. It checks the intermediate
frames of each proposed turn or advance against a clear corridor on the
existing drive grid. It reserves enough decisions to turn at the remaining
bends and enter the goal radius when that continuation fits. The extra
10 cm in the collision cost stays in place. The guide takes no live pose
from the simulator. The pose head, commanded yaw and rendered localization
every five decisions still provide the estimate used in scoring.

CEM keeps its six-step horizon, 96 samples, eight elites and four iterations.
It executes the winning first action unchanged. Of 490 decisions, the model
had distinct options on 448 and chose a command different from the direct
turn or advance on 382. The guide stayed active for all 20 drives. The
matched control issued 51 reverse commands and switched direction 59
times. Guided CEM issued 275 forward commands and 215 turns in place,
with no reversals, back-offs or blocked frames.

### What the model contributed

| On the r1218 panel | Reached | Decisions issued | Blocked frames |
|---|---:|---:|---:|
| Archived CEM | 17/20 | 368 | 5 |
| Unguided CEM in evaluation mode | 17/20 | 362 | 30 |
| Guided CEM | **20/20** | 490 | 0 |
| Always take the direct command in kinematic replay | **20/20** | 346 | 0 |

The geometric control alone solved the panel in 144 fewer decisions than
guided CEM. The comparison supports the change in action search. It gives
no evidence that model ranking improves success or speed over that control.
The guide assumes a static map and the simulated differential drive. These
tests do not establish clearance or odometry accuracy on physical hardware.

An initial control job stopped before driving because a photo-stage
precondition rejected the mounted planning inputs. The rerun verified
the correct input chain. The first guided job logged all 20 successes,
then failed while serializing an undefined blocked-motion AUROC. With
zero blocked steps the score has only one class. A repeat using the
existing strict report writer listed that field as null and reproduced
all 20 printed outcomes, step counts, distances and blocked counts. The saved actions independently
reproduced the measured results on Python 3.11 and 3.13. Held-out AUROC
remains a separate measurement.

## Scope of the new run

The two private phone clips and 610 input frames matched r1218. The first
fresh COLMAP solve registered **551/610 (90.33%)** in the largest model,
above the 90% minimum. Two other models of 19 and four frames earned no
credit. Mean reprojection error was 0.635 px. Ten preflight checks passed.
The one warning covered the same seven soft stretches, longest 5.7 seconds.

Compared with r1218, all keypoints, descriptors and 6,110,131 raw feature
matches agreed by frame name. Geometric verification returned different
inlier sets on 12,550 image pairs. The new main model had 14 fewer registered
frames. The cause of that variation remains uncertain. The map and sampled
routes changed, so only the paired test above isolates the planner.

**Coverage and sampling.** Both rollouts and planning used the approved C3 B
setting of 0.005 (ADR-054 D2). It supplied 18.36 m² of free floor across 22
regions. Eight regions contained eligible pairs. The 20 routes span three
regions and have 20 distinct starts and 20 distinct destinations. Straight
distances range from 1.00 to 2.98 m, with a median of 1.88 m. The longest
A* route was 3.52 m.

Seed 0 supplied all 20 routes on the original draw from 338,926 eligible
ordered pairs. The sampler replaced none. Across seeds 0–99 the sampler
preserved 1,989 existing pairs, paths and headings and filled 11 skips.
At the default 0.1 cut, only 0.26 m² remained free and no eligible pair
existed. The result depends on C3 B.

### Reconstruction and proxy

- At step 7,000 the 600,000 Gaussians scored **27.09727 dB PSNR** and
  **0.92785 SSIM** on eight evaluation views. All five evaluations agreed
  view by view. The independent restart at step 2,000 and three
  shared-checkpoint comparisons each had a **0.00000 dB** gap against the
  0.10 dB limit. The exported parameters matched the final checkpoint.
- Across 69 validation views, rotating directional colour coefficients
  during alignment reduced mean absolute RGB difference from 0.03414 to
  0.00000102 on a 0–1 scale.
- The first plane left 19.31% of sparse tracks more than 4.2 cm below it.
  Fitting the lower surface reduced tilt from 10.06° to 1.60°. Only
  478/60,546 tracks (0.79%) remained below the cutoff. A local fit
  reproduced the choice. Scale assumes a 1.40 m camera height.
- SAM 2 ran on 120 views. The 132 groups yielded 90 boxes, of which 18
  were absorbed. Six of 72 retained objects were dynamic. The largest
  settling displacement was 0.013 mm.

| Box geometry | Median mask IoU | Objects at or above 0.50 |
|---|---:|---:|
| Initial | 0.32846 | 9/72 |
| Fitted, binding | **0.58958** | 49/72 |
| Exported | **0.58958** | 49/72 |

Replay reproduced all 600,000 Gaussian assignments. All three proposed
support moves were rejected. No object's IoU changed at export.

CLIP accepted **9 of 72** labels against a minimum of six. Seven received
five agreeing votes, one received four and one received three. Of the 63
others, 50 fell below both thresholds, ten missed confidence alone and
three missed agreement alone. Local replay reproduced all 360 crop
selections. The nine accepted objects used nine distinct crop sets.
Object IDs, geometry and physics stayed unchanged. These counts measure
view agreement and confidence. Class accuracy remains unverified.

## Planning on the fresh reconstruction

All four variants used the same 20 episodes, command constraints and
trained model. Each finished 20/20. None skipped a goal, reversed or
hit an occupied cell. The four rows total 2,009 decisions. A choice
means at least two different first commands were available. The last
column counts choices that differed from the direct turn or advance.

| Pose used for scoring | Reached | Commands | Decisions with a choice | Chose another command |
|---|---:|---:|---:|---:|
| Pose head, commanded yaw and periodic correction | **20/20** | 491 | 409 | 356 |
| No periodic correction | 20/20 | 499 | 415 | 371 |
| Pose head for yaw too | 20/20 | 503 | 420 | 374 |
| True simulator pose | 20/20 | 516 | 434 | 392 |

The headline controller turned in place 195 times and moved along a
curve 159 times. It ran 92 localization updates. Goals 2, 3 and 17
needed all 40 commands, including the route with 12 corners. The mean
closest distance was 0.4437 m. Only one of 1,002 positions, including
starts, was free under the default coverage cut. All 20 drives used
floor available only with C3 B.

Direct commands in kinematic replay again reached **20/20** with no
blocks, using 382 commands, 109 fewer than the learned planner. The
executed A* controller reached **17/20**. It missed goals 2, 13 and 19
and had 178 blocked frames out of 821. Indices refer to this map only.

### Did the robot cut corners?

An independent check intersected the line between each pair of frame
positions with occupied squares, including their edges and corners.
None of the 4,018 segments touched an occupied cell on the drive grid.
This grid already includes the robot radius and a 5 cm allowance.
For scoring, the model also penalizes paths in an extra 10 cm band.
Four of the 20 starts were in that band. The headline controller touched
it on 198 of 982 segments. Zero blocks does not imply a further 10 cm
of clearance.

### How close was the closest call?

Goal 15 ended at **0.49999999965033604 m** after 23 commands. This passes
the unchanged strict test by less than one nanometre in simulation. The
precision describes the calculation only. Requiring even one micrometre
more clearance inside the goal would leave **19/20** on the recorded
headline trajectories. Four of the 80 drives were this close to the
threshold. In a separate check, one or two more direct commands brought
all four inside 0.40 m within the original budgets. For goal 15 two more
commands reached 0.3769 m with 15 commands to spare. These commands
do not count toward any reported score.

A separate replay integrated the recorded commands at 70 decimal digits
using the same midpoint rule and exact speed scales of 0.8 m/s and
1.8 rad/s. All 80 drives still crossed the threshold. The largest
difference from the simulator's closest distance was below 7 × 10⁻¹⁵ m.
Goal 15 still passed by about 3.5 × 10⁻¹⁰ m. That confirms the calculation
for the recorded actions. It gives little margin for deviations in motion.

### Learning and prediction

The pipeline produced 300 rollouts of 60 frames, 18,000 frames in all.
It extracted 1,024-dimensional V-JEPA 2 features and trained the predictor
for 16,000 steps. The rollout split held out 30 sequences, 630 windows.

| Measure | Result | Requirement |
|---|---:|---:|
| Latent error reduction at horizon 4 | **30.058%** | ≥ 30% |
| Pose error at horizon 6 | 0.12966 m | < 0.30 m |
| Critic AUROC | 0.84222 | ≥ 0.80 |
| Blocked-motion AUROC on held-out rollouts | 0.86760 | ≥ 0.80 |
| Planning | **20/20** | ≥ 10 successes in 20 completed drives |

The latent improvement cleared the minimum by 0.058 percentage points.
No guided drive produced a positive blocked-motion example. Each of the
four closed-loop AUROCs is undefined. The strict report preserves all
four as null and lists their field paths. The held-out score above uses
a different set of examples.

## When the route estimate can fail

After the full job started, a separate kinematic test exposed an error on
the new map at seed 22, goal 13. A turn left less than a micrometre of
lateral error. The error accumulated across four short, straight legs. A
tiny steering correction then consumed a whole decision. The robot came
within 0.5503 m and ran out of time.

The final guide steers during the last short advance when the bearing error
is small enough to cover within the alignment tolerance. With midpoint
integration, turning by twice the bearing error points the middle of the
advance at the waypoint. This keeps the same speed and turn limits. A
regression test reproduces the previously missed turn at one, two and
three frames per decision.

| Map | Simulated drives reaching the goal, before → after this correction | Routes reaching under all ten choices, after |
|---|---:|---:|
| r1218 | 5,922 → 5,922 of 6,000 | 592/600 |
| t1218 | 5,999 → 6,000 of 6,000 | 600/600 |

This diagnostic sampled 20 routes for each seed from 0 to 29. On every
decision it projected 96 uniform samples. The ten ways of choosing a
command were the direct option, three rankings by speed and steering, and
six random draws. No learned score or renderer was involved. Every
trajectory stayed on free cells. Eight r1218 routes had conservative
turn-and-advance estimates above 40 decisions. One of them still succeeded
under two rankings. This limits what the two scored 20/20 results imply
about other routes.

## Why a repeat took different actions

The short-leg correction above was never needed in the 20 paired drives
or the 80 full-run drives. Both Python versions replayed those command
histories unchanged. A separate T4 job also ran the frozen and corrected
guides side by side on the same proposals. They agreed on **196,608 of
196,608** first commands across 2,048 CEM iterations.

A fresh model evaluation still chose different sequences on **16/20**
drives. It used 512 commands instead of 491. It again reached 20/20 with
no blocks. Goal 15 finished at 0.42273 m. Goal 2 now finished at
0.49999999755 m. The count remained sensitive to a tighter radius.

The T4 trace identified the reason. A newly loaded predictor was in
evaluation mode. After computing the first horizon metric the full stage
left it in training mode. The standalone job loaded the checkpoint and
started planning directly. Dropout was zero, but PyTorch used different
attention implementations.

| Check on identical inputs | Result |
|---|---:|
| First input, latent projection and action projection | Identical |
| Largest difference after the first transformer layer | 0.000942 |
| First blocked-motion probabilities reproduced in training mode | 20/20 from the full run |
| First probabilities reproduced in evaluation mode | 20/20 from the repeat |
| Evaluation with optimized attention disabled, matching training mode | 27/27 comparisons |

For goal 0 the predicted probability differed on the first decision.
The best six-step plan first differed on the third. The robot issued a
different command on the fourth. The 27 comparisons cover one decision
per goal, plus goal 0 through the fourth decision under both modes.

The metric functions now restore the caller's mode even on error. Guided
planning then runs in evaluation mode. For the original unguided stage,
the critic and planner explicitly use unfused attention to preserve the
historical S2 calculations. The process setting is restored after each
call. The [replay instructions](../runbooks/living-room-verification.md#check-predictor-mode-on-a-repeat)
distinguish recorded command replay from a fresh evaluation of the model.

### Repeating the corrected stages

On 19 December local time a private T4 job finished running
`jepa_plan_eval`, `reloc_real` and `eval` again. It used the original
t1218 map, frozen checkpoint, inputs and stage settings. It included
the small steering correction, the predictor mode fix and the photo
retries below. Every planner variant started and finished in evaluation
mode. The starts, goals, headings and A* results matched for all 80
drives.

| Scoring variant on repeat | Reached | Commands | Decisions with a choice | Chose another command |
|---|---:|---:|---:|---:|
| Pose head, commanded yaw and periodic correction | **20/20** | 512 | 429 | 374 |
| No periodic correction | 20/20 | 519 | 437 | 386 |
| Pose head for yaw too | 20/20 | 505 | 426 | 376 |
| True simulator pose | 20/20 | 517 | 432 | 383 |

All 512 headline commands and predictions matched the independent
evaluation-mode run. All 20 episode records agreed after excluding
timings. Across the four variants, 62 of 80 sequences differed from
the original full run. All 80 reached their goal again, with zero
blocked frames across 2,053 commands.

The closest call on the headline was goal 2 at **0.49999999755194513 m**
after 39 commands. Six of the 80 repeat drives came within a micrometre
of the threshold. All six passed the high-precision replay. In a separate
check, the remaining command on goal 2 brought it to 0.40 m. The score
uses only the 39 recorded commands.

Starting from an empty photo cache reproduced all 40 version 2 results
and both sets of controls. The regenerated report totalled 2.8999
accelerator hours with the original upstream times. All gate decisions
were unchanged. The later local change to preserve the unguided S2
calculations has no effect in the guided branch. After resolving that
branch, both Python versions verified that its code matched the T4
submission.

## Real photos

These tests measure local correction relative to the camera poses
estimated by COLMAP. They use held-out photos and seeded offsets.
The position and yaw checks use medians. The last three columns count
individual views within **both** 10 cm and 5°. The rendered control
replaces the photograph with a map render. The zero-offset control
starts at the reference pose.

| Reconstruction and method | Median position | Median yaw | Worst position | Worst yaw | Photos | Rendered | Zero offset |
|---|---:|---:|---:|---:|---:|---:|---:|
| t1218 full run, depth v1 | 2.00 mm | 0.0162° | 52.42 cm | 3.151° | 39/40 | 39/40 | 40/40 |
| t1218 same 40, depth v2 | 2.00 mm | 0.0162° | 2.28 cm | 0.411° | **40/40** | 40/40 | 40/40 |
| t1218 remaining 29, depth v2 | 1.38 mm | 0.0109° | 22.86 cm | 11.682° | **27/29** | 29/29 | 29/29 |
| r1218 same 40, depth v2 | 1.64 mm | 0.0173° | 6.35 cm | 0.790° | 40/40 | 40/40 | 40/40 |
| r1218 remaining 31, depth v2 | 1.58 mm | 0.0096° | 2.85 cm | 0.542° | 31/31 | 31/31 | 31/31 |

The full run passed both logged checks with version 1. The rendered
median position error was 0.0057 mm. Two **different** views missed
the per-view limits. A private T4 diagnostic reproduced both from the
same starts. Those cases informed version 2.

- On photo 42, only 7 of 25 matches supported the first fit. A 33.31 cm
  correction hit an axis bound. It lowered the image error but increased
  the position error from 19.23 to 52.42 cm.
- On rendered view 35, 421 of 458 matches agreed. Correcting the yaw
  while moving just 3.78 mm still left 10.15 cm of position error.

Version 2 lets those ambiguous first fits compete with fits from four
nearby map views. It selects by RGB error without seeing the reference
pose. The [retry check](../runbooks/living-room-verification.md#check-the-photo-retries)
used empty caches and matched every original photo, camera and offset.
The errors on the two cases fell to **6.39 mm** and **4.30 mm**. On the
40 real photos, six started extra probes and total search renders rose
from 189 to 228. The median stayed the same.

The other 29 t1218 photos were evaluated after the change. One gave no
usable matches. Another supplied at most five inliers over five views,
below the minimum of six. Both kept their starting estimates and count
as misses. Both controls passed all 29. On r1218 every previously passing
view stayed inside both limits, though the median on the other 31 rose
from 1.50 to 1.58 mm. The maps share source footage. These comparisons
provide no independent measurement of physical accuracy. This solver
runs separately from the planner's periodic localization.

## Verification and scope

Both raw clips stayed local. After upload and download, the private
dataset matched all 195 source files and 616 prepared capture files.
The full run used source `da9bd4454a2f+worktree.31e2807c1f4da34d`.
Capture ran locally. All five private Kaggle jobs completed at version 1.
The audit verified the five receipts, the 33 declared outputs and their
links across the ten stages and separate throughput workload.

| Job | Worker | Outputs verified |
|---|---|---:|
| Reconstruction, restarts, proxy and colour alignment | 2 × T4 | 11 |
| Object naming | CPU | 3 |
| Rollouts, features, training, planning and photos | 2 × T4 | 12 |
| Evaluation and report | CPU | 4 |
| Isolated throughput workload | 2 × T4 | 3 |

The seven accelerator stages totalled **2.9273 hours** against the
six-hour S4 target. Throughput separately passed at **1.37024 allocated
GPU-hours** against four, including setup for 1,000 rollouts of 64 frames.
Across these five jobs the T4 scripts ran for 4.1404 hours, or 8.2808
allocated GPU-hours on two devices. CPU scripts used 0.0839 hours.
These figures exclude the paired comparison and follow-up experiments.

The eight completed supplemental T4 jobs used 2.3663 script hours, or
4.7326 allocated GPU-hours. Their receipts verified 32 outputs. This
includes only the new work for the three-stage repeat. Its 2.8999-hour
report also counts stages reused from the original run. The two failed
attempts above are excluded. These durations measure script execution.
Kaggle quota usage can differ.

Python 3.11 and 3.13 independently replayed the drives and produced
byte-identical reports for both the full run and the corrected repeat.
The two comparisons have separate evidence maps. On Python 3.13 the fast
checks passed 1,459 tests, the full suite passed 1,693 with three GPU
tests deselected, and the isolated SimRoom CPU run passed acceptance.
Python 3.11 passed 287 focused tests.

The [gate register](../../configs/gates.yaml) gives **pending**. C3 B is
a configuration exception under ADR-054 D2. The single gate exception
is SimRoom depth alignment under ADR-024. The CI evidence covers the
clean base commit, leaving verification of the working changes to local
tests and the private runs. All original reports, thresholds, evidence
maps and attestations remain unchanged.

The new PLY has SHA-256
`d54bc078abccd167ebfbc1d678106500b728ed817668f6c55dc6b70d09970257`.
Only its hash was checked. Its review remains **pending**.
