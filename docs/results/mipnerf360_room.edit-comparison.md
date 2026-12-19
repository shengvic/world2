# What changed after the room edit?

- **Status** — FR-E8 complete. FR-E3 misses 40 dB. ADR-054 D6 covers the original demo only.
- **Last updated** — 2026-12-17
- **Related** — [S3](../specs/S3-object-edit.md), [A* results](mipnerf360_room.edit-comparison.json), [orbit replay](mipnerf360_room.locality.json)

On 17 December 2026 we replayed the [room demo](../../configs/edits/mipnerf360_room/demo.json)
that moves object 26 and removes 18. The robot reached **15 of 20 goals before the edit and
16 of 20 after**. Two routes changed. Request 6 explains the entire difference in goals
reached. The image check still fails at **37.81 dB** in view 8.

## Paired A* drives (FR-E8)

| Outcome | Before | After |
|---|---:|---:|
| Requests | 20 | 20 |
| Planned | 20 | 20 |
| Reached | 15 | 16 |
| Planned but missed | 5 | 4 |
| Refused for a blocked or invalid endpoint | 0 | 0 |
| Refused for lack of a route | 0 | 0 |

A* found a route on both sides for all 20 requests. No routes were lost or gained. The
initial waypoints matched exactly for 18 requests. **Request 6** got a different turn.
Its plan shortened by only 7 mm, yet blocked moves fell from 72 to 4. The robot ended
1.532 m away after 80 frames before the edit. After the edit it reached the goal in 34
frames at 0.486 m from the centre. **Request 0** reached the goal both times.
Its plan shortened by 54 mm and blocked moves fell from 13 to 2. Requests 2, 3, 4 and
15 ran out of frames in both layouts.

![Request 6 with the two planned routes and measured final positions](mipnerf360_room.request-6.svg)

The lines show the initial plans. Squares mark where the robot actually stopped. The
grid shows inflated obstacles after settling. The [single-operation checks](mipnerf360_room.edit-controls.json)
isolate the effect on these requests. Removing 18 alone reproduced **every** after-drive
record. Moving 26 alone reproduced every before-drive record, even though it changed some
grid cells. This one edit gives no estimate of how often removing objects improves navigation.

### All requests

Lengths and final distances are in metres. Δ is the after length minus the before length
of the initial plan, computed before rounding. The [full report](mipnerf360_room.edit-comparison.json)
includes the waypoint arrays, distances actually driven, blocked moves, replans and frames.

| ID | Shape | Plan before | Plan after | Δ | Before | After | Final before | Final after |
|---:|---|---:|---:|---:|---|---|---:|---:|
| 0 | changed | 1.300 | 1.246 | -0.054 | reached | reached | 0.499 | 0.494 |
| 1 | same | 2.119 | 2.119 | 0.000 | reached | reached | 0.469 | 0.469 |
| 2 | same | 1.992 | 1.992 | 0.000 | missed | missed | 1.364 | 1.364 |
| 3 | same | 1.444 | 1.444 | 0.000 | missed | missed | 1.102 | 1.102 |
| 4 | same | 1.655 | 1.655 | 0.000 | missed | missed | 0.916 | 0.916 |
| 5 | same | 1.579 | 1.579 | 0.000 | reached | reached | 0.492 | 0.492 |
| 6 | changed | 2.036 | 2.029 | -0.007 | missed | reached | 1.532 | 0.486 |
| 7 | same | 1.305 | 1.305 | 0.000 | reached | reached | 0.484 | 0.484 |
| 8 | same | 1.649 | 1.649 | 0.000 | reached | reached | 0.466 | 0.466 |
| 9 | same | 1.442 | 1.442 | 0.000 | reached | reached | 0.469 | 0.469 |
| 10 | same | 2.236 | 2.236 | 0.000 | reached | reached | 0.499 | 0.499 |
| 11 | same | 1.317 | 1.317 | 0.000 | reached | reached | 0.460 | 0.460 |
| 12 | same | 1.100 | 1.100 | 0.000 | reached | reached | 0.448 | 0.448 |
| 13 | same | 1.263 | 1.263 | 0.000 | reached | reached | 0.454 | 0.454 |
| 14 | same | 1.517 | 1.517 | 0.000 | reached | reached | 0.494 | 0.494 |
| 15 | same | 1.377 | 1.377 | 0.000 | missed | missed | 0.835 | 0.835 |
| 16 | same | 1.487 | 1.487 | 0.000 | reached | reached | 0.470 | 0.470 |
| 17 | same | 1.393 | 1.393 | 0.000 | reached | reached | 0.492 | 0.492 |
| 18 | same | 2.147 | 2.147 | 0.000 | reached | reached | 0.489 | 0.489 |
| 19 | same | 1.803 | 1.803 | 0.000 | reached | reached | 0.484 | 0.484 |

### What stayed fixed

We completed the [door-width study](door-width.md) first. With the production 10 cm
grid and 35 cm inflation radius, A* refused all 40 placements of an 82 cm opening.
The 5 cm grid admitted all 40. We kept the production grid for both layouts.
A refusal alone cannot establish that a robot cannot pass. The [CPU tests](../../tests/test_edit_comparison.py)
cover a blocked 82 cm doorway, a lost route, invalid endpoints and a detour. Refusals
stay in the denominator with reasons and the opening width when known.

We used the ordered requests from the 11 November room evaluation, which predates the
demo. We regenerated the full-precision coordinates and yaw from seed 0, matched all
20 to the archived millimetre and milliradian values, and froze the
[request file](../../configs/validation/room-edit-requests.json) before comparing the two
layouts. The sampler used coverage. The drives use the S3 body-clearance grid. The earlier
planning evaluation used its own grid, so both counts here come from fresh executions.

Each side starts from its own program and settles for 2 s in MuJoCo. The grid uses the
resulting poses, a 0.45 m body clearance and the same differential-drive robot. On each
drive we check the settled state hash, start at the requested position and yaw, and use
true pose feedback for up to 80 frames at 12 Hz. The goal rule is distance strictly
below 0.5 m, including the final frame. We never replace endpoints. Object 11 moved
0.384 m and object 52 moved 0.198 m during both settles. This known instability
limits interpretation of the original layout. FR-E8 has no minimum success rate.
The frozen-predictor comparison (FR-E6) is separate.

Reproduce with the original room proxy v2. The [JSON](mipnerf360_room.edit-comparison.json)
records both program hashes, the edit hash, all request hashes and the policy.

```sh
uv run world2 edit-compare --program "$PROXY/scene_program.json" \
  --edits configs/edits/mipnerf360_room/demo.json \
  --requests configs/validation/room-edit-requests.json --out out/room-comparison.json
cmp out/room-comparison.json docs/results/mipnerf360_room.edit-comparison.json
```

## Worst view (FR-E3)

The T4 replay reproduced all 24 saved orbit PSNRs exactly. Reapplying the edit
reproduced every saved Gaussian tensor. The input remained unchanged. The minimum
is **37.81034 dB against 40 dB** and the median is 66.85590 dB. Three views fail.
Each control uses the original before/after union mask with the same 10 px dilation.

| View | Both ops, dB | Move 26 only, dB | Remove 18 only, dB | Edited proxy pixels before / after | Dominant foreground proxy and share of outside squared error |
|---:|---:|---:|---:|---:|---|
| 0 | 39.890 | 39.891 | 74.956 | 1,695 / 726 | 66 · 94.16% |
| 2 | 39.165 | 39.165 | 94.615 | 2,540 / 104 | 12 · 99.91% |
| 8 | 37.810 | 37.812 | 71.342 | 0 / 0 | 10 · 99.96% |

In view 8 a small brown object disappears from a light surface. The 148 pixels with
RGB change above 0.1 in Euclidean distance lie at x = 56–75, y = 65–82. In the
original splat image, 99.46% of the scored squared error falls on object 26. In the
proxy image, box 10 lies at depths of 0.30–0.75 m, in front of box 26 at 1.60–1.94 m.
It covers all 446 pixels of box 26's projected silhouette. Neither edited proxy is
visible on either side, so all 49,152 pixels count. Dilation of an empty mask cannot
help. Of 3,124 assigned Gaussian centres, only 289 lie inside box 26. The residue
ratio is 0.894 for 26. The hole fraction is 0.000120.

Those 148 pixels account for **99.29%** of the squared RGB error in view 8. At
40 dB the sum over the three channels can be at most 49,152 × 3 × 0.0001 = 14.7456.
The measured sum is 24.4134. Reaching the target with the same mask requires a **39.6%**
reduction in squared error. Views 0 and 2 require reductions of 2.5% and 17.5%.

We tested clipping RGB, which produced the same minimum, and refitting all 67 boxes
on the original capture masks. The latter changed the program. With the same ID
assignments, operations, cameras and mask rule, median exported mask IoU rose from
0.50473 to 0.56160. View 8 still scored 37.81042 dB with no visible edited proxy.
View 7 fell to **33.88563 dB**. With the original exclusions held fixed the minimum
was 37.81042 dB. The demo keeps its original geometry.

Better object separation and foreground geometry remain open. Hiding the changed
pixels or leaving part of the assigned object in place would defeat
[S3 §§5.3 and 5.5](../specs/S3-object-edit.md#53-splat). The [dated ADR-054 D6
record](../../memory/DECISIONS.md#adr-056--phone-repairs-and-room-edit-evidence-2026-12-17)
applies only to this demo. The [logged gate](mipnerf360_room.acceptance.json) still
reads `fail`. See the [per-view evidence and checksums](mipnerf360_room.locality.json)
and [replay code](../../experiments/edit_locality.py).
