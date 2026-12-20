# S4 phone run r1217 with both fixes

- **Status** — All ten stages complete. Acceptance failed. The new PLY review is **pending**.
- **Last updated** — 2026-12-17
- **Related** — [Measurements and hashes](living_room.r1217.json), [component tests](living_room.repair.md), [f1214](living_room.campaign.json), [S4 criteria](../specs/S4-phone-capture.md#7-acceptance-criteria), [decisions](../../memory/DECISIONS.md)

**Restarts reproduced the uninterrupted result. Mask overlap and object naming failed.**
The median mask IoU was **0.49959545**, missing 0.50 by 0.00040455.
No object met the naming rules. The floor fit put 22.17% of the sparse points below the
floor and the room boundary excluded 67 of 88 preliminary boxes.

The planner reached every goal. All 20 routes used the same 0.88 m² connected part
of the simulated room. The [floor comparison](#what-changed-with-the-floor) explains
why this result has limited value for navigation across the room.

## Two full runs on the same recording

A fresh camera solve used the same two private clips. The camera sets, scene
geometry and sampled goals differ. The [original run](living_room.md) and f1214 retain their
own evidence. The earlier **0.53420** score came from the [repair checks](living_room.repair.md)
on a new reconstruction of the f1214 camera solve. Those checks ended at proxy.

| Measure | f1214 | r1217 | Criterion |
|---|---:|---:|---|
| Registered frames | 552/610 | **549/610** | ≥ 90%, logged |
| PSNR on eight evaluation views | 27.03293 dB | 26.72712 dB | ≥ 24 dB |
| SSIM | 0.92785 | 0.92515 | ≥ 0.80 |
| Largest gap among the three shared-checkpoint comparisons | 0.33380 dB | **0.00000 dB** | ≤ 0.10 dB |
| Independent restart gap | 0.27284 dB | **0.00000 dB** | ≤ 0.10 dB |
| Median fitted IoU | 0.49436 | **0.49959545** | ≥ 0.50, binding |
| Median exported IoU | 0.47215 | 0.49959545 | Diagnostic |
| Objects retained / dynamic | 79 / 10 | 19 / 1 | Diagnostic |
| Named objects | 9 | **0** | ≥ 6, binding |
| Goals reached with C3 B | 14/20 | 20/20 | ≥ 10 with 20 completed |
| Isolated 64,000-frame workload | 1.6229 | 0.7949 | ≤ 4 allocated GPU-hours |
| GPU stage time | 3.0707 h | 2.3608 h | ≤ 6 h, logged |

### Reconstruction and restart evidence

The largest COLMAP model registered exactly 90%. The other two models contained 19 and
6 frames and contributed nothing to the count. Lens correction retained 97.38% valid area.
Ten preflight checks passed. The remaining check flagged the same seven stretches
of soft focus as before. The longest lasted 5.7 seconds.

With `recon.ordered_gradients` enabled, the primary 7,000-step run produced 600,000
Gaussians. Two workers restarted from identical copies of its step-2,000 checkpoint.
Both restored the optimiser, scheduler, strategy and random states exactly. A separate
worker was interrupted at step 2,000 and resumed. Loading its completed checkpoint added
no steps. All five evaluations matched on every view. The logged losses matched to four
decimal places at each 100-step sample. The final exported tensors matched the checkpoint.

The colour check covered all 69 held-out cameras. Mean absolute RGB error against the
reconstruction was 0.000079 on a 0–1 scale, compared with 0.03445 without rotating the
directional colour coefficients.

The new PLY review remains pending. Its SHA-256 is
`9d134fb8f551b9d4ff0dd037c2c72f61c3816cad4f8aa42e4fd948b210573691`.
No prior approval applies to this file.

## What changed with the floor

The fit to the Gaussian centres raised `points_below_floor`. Of 60,585 sparse points,
13,429 were more than 4.2 cm below that plane using the 1.40 m camera-height prior.
The stage warns above 10%. It kept this plane because it met the RANSAC criteria.
The sparse fallback runs only when no candidate qualifies.

Two local replays used the same reconstruction, cameras and 120 saved SAM 2 masks.
The first reproduced all 600,000 assignments and both median IoUs exactly.
The second changed only the floor estimator, using the existing sparse fallback.

| Measure | Kaggle and matched replay | Sparse floor replay only |
|---|---:|---:|
| Tilt from camera up | 6.92° | 1.89° |
| Sparse points below the plane | 22.17% | 0.89% |
| Scale from the same height prior | 1.3778 | 0.9191 |
| Preliminary boxes / discarded as outside | 88 / 67 | 95 / 0 |
| Retained objects / dynamic | 19 / 1 | 82 / 8 |
| Fitted and exported medians | 0.49959545 | 0.56091033 |
| Largest movement during settling | 0.013 mm | 3.585 mm |
| Free area at C3 B | 1.27 m² | 17.38 m² |
| Feasible requests sampled, seed 0 | 20/20 | 18/20 |

The floor changes scale, room bounds and which objects enter the median. The sparse replay
did not run naming, training or drives. Its 18 feasible requests would fall short of the
20 needed for planning. Neither floor has an independent scale measurement.

With `proxy.mask_guided_support` enabled, the median rose from 0.25923 to 0.49959545
across 19 boxes and 350 observations. Each object contributes the mean of
its valid member views. Nine reached 0.50. No support move was proposed, so no object
lost IoU on export. All 19 had crops. Even the highest CLIP confidence, 0.3362, fell below
0.35. None reached the required 50% view agreement.

## How to read the planning result

Rollouts and planning used **C3 B** (`coverage_min_frac = 0.005`, ADR-054 D2), the
owner-approved configuration exception for this room. The planning threshold and episode
count stayed fixed. At the default 0.1 the inflated grid had 0.26 m² free and sampled
zero goals. With C3 B it had 1.27 m² free across four connected regions.

All 20 distinct pairs came from one 88-cell region (0.88 m² on this grid). Starts were
1.08–1.70 m from the goals. All 20 drives used some floor excluded by the default cut.
Of 408 sampled positions, 52 were free at the default cut. The C3 B setting admitted
the other 356. The 20/20 result cannot establish that the planner improved over f1214.

The T4s generated 300 rollouts of 60 frames and extracted finite V-JEPA 2 features
from all 300. The predictor trained for 16,000 steps on the rollout split. On 30
held-out rollouts, four-step prediction error improved 38.81% over copying the last
latent. Six-step position error was 0.0597 m and critic AUROC was 0.8478.

The planner reached every goal within 0.50 m. The runs without re-localisation, with
heading from the pose head and with true pose each reached 20/20 on the same starts,
goals and initial headings. The executed A* baseline reached 19/20. A local replay
reproduced Kaggle's drive breakdown byte for byte.

| Re-localisation on 40 held-out frames | Median position | Median yaw |
|---|---:|---:|
| Real photo, perturbed start | 0.3270 m | 3.37° |
| Rendered reference, same perturbation | 0.3281 m | 3.46° |
| Real photo, no offset | 0.0000 m | 0.00° |

The rendered control exceeded 0.10 m, so ADR-048 leaves the logged position check
**pending**. Real-photo yaw passed its 5° limit.

## Verification and scope

The [gate register](../../configs/gates.yaml) gives **19 binding passes, 2 failures,
2 pending and 1 exception**. The pending checks are this PLY and the shared SimRoom
silhouette review. The gate exception is SimRoom depth alignment (ADR-024). C3 B is
a separate configuration exception. This failed run earns no installation credit.
The repository check reads green for the base commit `da9bd4454a2f`. The fixes were
in the working tree and are outside that CI record.

The workflow kept both raw clips local. All 193 source files and 616 capture files
matched the private dataset after download. All five Kaggle jobs ran as version 1.
Reconstruction, learning and the independent workload used T4s. Naming and evaluation
used Kaggle CPU workers. Capture ran locally. The [numeric record](living_room.r1217.json)
identifies each job and the frozen working tree `da9bd4454a2f+worktree.8aca561adc5f13d6`.

All five receipts and 33 declared outputs matched their hashes. The seven GPU stages
sum to 2.3608 hours under the S4 rule. The separate throughput job checked 1,000 rollouts
of 64 frames, including all segmentation and depth arrays and both video containers per
rollout. It took 1,430.7 seconds on two T4s. Across all three GPU jobs, including restart
controls, setup and the separate workload, the scripts occupied 6.5984 device-hours.
This last figure is calculated from the job receipts and is separate from Kaggle billing.

S4 stays open. The next useful test is a rule for rejecting a floor that conflicts with
the sparse points. Evaluate naming and goal availability alongside IoU before adopting it.
