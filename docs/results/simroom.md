# Results — simroom

**SimRoom tests whether the room a robot sees agrees with the room it moves through.**
Its eight objects have known identities, sizes and poses. For example, a desk that looks
narrower than its collision box can stop the robot in an apparently clear space. Synthetic
ground truth makes the error measurable before testing a real capture.

The [19 December comparison](simroom.silhouette-surfaces.json) found **zero missing or
extra masks** across 64 saved frames. All eight objects were recovered. The owner approved this
comparison on 2026-12-29. The separate new phone PLY review remains pending.

The [capture-mask and corner-pixel diagnosis](simroom.diagnosis.md) compares the boxes with
the physical reference and traces the one extra appearance on the original poses to step 112.

- **Related:** `docs/specs/S1-audited-baseline.md` (§5.4), `configs/gates.yaml` (the register),
  `docs/03-eval-plan.md` (gates), `README.md` (scoreboard)

## Direct silhouette review

**What to inspect.** In each frame, compare the pixels labelled as the same object on
both sides. Look for a missing object, an identity swap, or a persistent one-sided shift
along the outline. A one-pixel discrepancy has a large effect when the object is distant.
The decision applies to this synthetic comparison, shared by Room and Garden. It does
not approve a real capture or a point cloud.

The CPU pipeline saved labels from the reconstructed Gaussians. A separate render assigned IDs
to the exported boxes at the same cameras, robot poses and object poses. The review includes
every object visible on either side, even for one pixel. Python 3.11 and 3.13 produced identical
counts and rollout files.

| Saved run at 64 × 48 | Object–frame unions | Median IoU | Pooled IoU | Lowest IoU | Missing / extra | Exact masks |
|---|---:|---:|---:|---:|---:|---:|
| [14 December](simroom.silhouette.json) | 223 | 0.671 | 0.766 | 0 | 13 / 1 | 4 |
| [19 December](simroom.silhouette-surfaces.json) | 209 | **0.992** | **0.990** | 0.800 | **0 / 0** | 45 |

The lowest new score is the desk in rollout 2, frame 1. Four of five pixels overlap. Across the full
run, 731 binary mask pixels differ. The maximum mean absolute difference between the rendered proxy
colour and its saved video was 0.01074 on a 0–1 scale. The [controls](simroom.surfaces-controls.json)
replayed every saved segmentation exactly. Using the same geometry for both passes gave IoU 1
throughout. At 256 × 192 the independent passes gave median IoU 0.988 and pooled IoU 0.990 over
210 unions, with no missing or extra masks. The minimum was 0.500 for a partially visible box
in rollout 1, frame 2.

![SimRoom masks at matching camera poses. The distant desk shares four pixels, the nearer desk shares 660 and the cabinet shares 961.](simroom.direct.svg)

**How to read the figure.** The saved mask marks the object as the robot sees it.
The proxy mask marks its solid shape in the simulator. Teal in the last column means
both agree. Orange marks an extension of the solid shape. Magenta marks a pixel
visible only in the saved mask. The crops have different magnifications. Rollouts
and frames start at zero.

- **Distant desk, rollout 2, frame 1.** Four pixels agree. A single pixel appears
  only in the saved mask, so the overlap score is 80%.
- **Nearby desk, rollout 1, frame 7.** The solid shape covers 22 extra pixels
  along the edges. This is the largest disagreement by area. Across all 27 frames
  showing the desk, its proxy covers more pixels in 19, fewer in two and the same
  number in six.
- **Cabinet, rollout 2, frame 10.** Nine of 970 pixels differ in the cabinet's
  largest disagreement. Inspect the right edge and the bottom corner.

The 731 differences across the eight binary masks correspond to 668 distinct
frame locations. At 63 locations the two passes assign different object IDs,
which counts once for each object. For every difference the same object appears
one pixel above, below, left or right in the other pass. This observation describes
the 64 × 48 renders only. It sets no tolerance for approval.

**Approved by the owner on 2026-12-29 (ADR-051).** The approval covers [the direct file](simroom.silhouette-surfaces.json)
with SHA-256 `4d79216fb690ffbfb3ff0f36dfdcae884c2ed92f8800b96e4d931d422232521f`
and is recorded in `configs/attestations.yaml`. If the file changes, the gate returns to pending.
There is no numerical approval threshold. The [prior examples](simroom.silhouette.svg) and
[original controls](simroom.silhouette-controls.json) remain available.

## Cabinet and desk

The coarse image masks include splat fringes. Fitting their outline expanded the cabinet to
1.981 m high. The initial desk group also contained 12 chair samples. Fitting all six measured
faces restored the physical dimensions. Settling preserved the fitted dimensions and silhouette
scores at export. The chair could move again once the desk stopped overlapping it.

| Object | Original exported size, m | New exported size, m | Reference size, m | 3D IoU before → after | Correct ownership |
|---|---|---|---|---:|---:|
| Cabinet | 0.785 × 0.576 × 1.981 | 0.800 × 0.501 × 1.800 | 0.800 × 0.500 × 1.800 | 0.611 → 0.993 | 100 → 150 of 150 |
| Desk | 1.233 × 0.940 × 0.844 | 1.400 × 0.701 × 0.751 | 1.400 × 0.700 × 0.750 | 0.582 → 0.995 | 72 → 144 of 144 |

![The worst original cabinet and desk masks before fitting, after fitting, and after ownership correction](simroom.surfaces.svg)

The [paired experiment](simroom.surfaces-comparison.json) found **1,000 of 1,000** object
samples correctly assigned, up from 583. It restored 401 unassigned samples, including 379 in
the structural exclusion band, and corrected 16 wrong owners. None of the 5,022 room samples
became furniture. Only the label tensor changed in the reconstructed splats. The synthetic
reference boxes and labels were used for scoring. The fit used the multi-view groups and the
signed surface normals of the synthetic sampler.

The new CPU run recovered 8/8 classes and boxes at the existing 0.50 3D IoU criterion, up from
7/8. Mean 3D IoU rose from 0.646 to 0.994. The separate projected-hull score against coarse
capture masks fell from 0.781 to 0.683, the same at fit and export. The real-scene mask gate
and real-scene fitting path are unchanged.

The proxy also recovered all eight objects and assigned all 1,000 samples correctly in six
runs with fewer mask views. With the trained reconstruction fixed, we left out every fourth
view in turn (four sets of 12) and then used even or odd views alone (two sets of eight).
No room samples became furniture in any run.

## Replaying the same views

Correcting geometry changes the simulated routes. To isolate each contribution, the comparison
also held the original cameras, robot, object poses and mobility fixed. A change of object ID
counts twice among the 1,572,864 binary mask pixels. Visibility can change the number of unions.

| Original 64 poses | Nonempty unions | Median IoU | Pooled IoU | Different mask pixels | Missing / extra |
|---|---:|---:|---:|---:|---:|
| Original | 223 | 0.671 | 0.766 | 18,176 | 13 / 1 |
| Cabinet and desk geometry only | 219 | 0.691 | 0.802 | 14,745 | 9 / 1 |
| All geometry only | 213 | 0.917 | 0.924 | 5,025 | 3 / 1 |
| Ownership only | 223 | 0.738 | 0.812 | 14,642 | 10 / 1 |
| Both changes | 213 | **0.992** | **0.989** | **692** | **0 / 1** |

The remaining extra cabinet pixel is at the bottom left of rollout 0, frame 0. It persisted
when the replay used reference boxes and original labels. Restoring either the pre-training
centres or the scales removed that pixel in diagnostic replays. All reported comparisons keep
the trained tensors. Over the original poses, cabinet pooled IoU increased from 0.623 to 0.988
and desk pooled IoU from 0.311 to 0.972.

A second check used 24 new cameras, half looking in from above and half looking out from near
the centre. None coincided with a capture or rollout camera. Median IoU rose from 0.749 to
0.992 and mismatched pixels fell from 16,205 to 424. The new minimum was 0.889, with no misses
or extras. See the [reproduction steps](../runbooks/living-room-verification.md#simroom-surface-fit-and-ownership).

## Downstream edit

Both the recovered and reference rooms chose the bin removal as the first reachable edit site.
The robot crossed it in frames 10–15. The 30 cm added cube has two samples per edge. Matching
their footprint to the 15 cm cell pitch raised worst-view locality from 38.32 to **44.01 dB**
on the six retained cameras. With the original masks held fixed it reached 43.94 dB. The masks
did not grow. The source remained unchanged, and determinism and settling passed. Residue
was unmeasurable because neither box had any opacity mass inside its 10% smaller interior
before the edit. The [recorded real-room edit](mipnerf360_room.edit-comparison.md) is separate.

## How the recovery score changed

The [14 December gate report](https://github.com/shengvic/world2/blob/106948c0b35a37e180fa652af2faba568f22bd34/docs/results/simroom.acceptance.json)
recorded 7/8 objects. The full evidence map now reads the [19 December recovery](simroom.surfaces-comparison.json)
from the same program as the direct review. The independent 52-camera test and the dense
depth test retain their own sources. The CPU end-to-end run checks the proxy directly
against ground truth. Both methods recovered all eight objects with the correct classes,
at minimum 3D IoU 0.982. The generated table identifies its source by name and digest.

<!-- acceptance:start -->
## Acceptance gates

Generated by `uv run world2 docs-sync` from [`simroom.acceptance.json`](simroom.acceptance.json); do not edit by hand. Status is one of pass, fail, pending (no evidence yet) or exception (an ADR measures the gate on another protocol); a logged gate is reported but does not count. Evidence names the source, its key and the first 12 hex digits of the file's SHA-256.

| Gate | Value | Condition | Status | Split | Evidence | Note |
|---|---|---|---|---|---|---|
| `M1.colmap_position` | 0.0009841 | < 0.02 | pass | — | `synthetic_acceptance` `gates.camera_pose.details.translation_m` sha256 `0288dd18f291` | — |
| `M1.colmap_rotation` | 0.01668 | < 1 | pass | — | `synthetic_acceptance` `gates.camera_pose.details.rotation_deg` sha256 `0288dd18f291` | — |
| `M2.simroom_recovery` | 1 | >= 0.8 | pass | — | `surface_comparison` `proxy.after.recovered_frac` sha256 `fcfa39f9ad23` | — |
| `M3.silhouette_alignment` | — | == true | pending | — | `attestations` `M3.silhouette_alignment` no file | no attestation for M3.silhouette_alignment on simroom |
| `M3.depth_alignment` | default 0.02362 (fails) · ADR-024 dense-profile: 0.01745 (passes) | < 0.02 | exception | — | default `synthetic_dense_alignment` `default.worst_view_median_m` sha256 `641e0ae7f11d`; dense-profile `synthetic_dense_alignment` `dense.worst_view_median_m` sha256 `641e0ae7f11d` | — |

Not in scope for this scene:

- `M0.smoke_ok`: scope repo: measured in real-scene reports
- `M0.smoke_minutes`: scope repo: measured in real-scene reports
- `M0.check_green`: scope repo: measured in real-scene reports
- `M1.psnr`: scope scene: measured in real-scene reports
- `M1.ssim`: scope scene: measured in real-scene reports
- `M1.ply_opens`: scope scene: measured in real-scene reports
- `M1.resume_steps`: scope scene: measured in real-scene reports
- `M1.resume_psnr`: scope scene: measured in real-scene reports
- `M2.named_objects`: scope scene: measured in real-scene reports
- `M2.mask_iou`: scope scene: measured in real-scene reports
- `M2.mjcf_settles`: scope scene: measured in real-scene reports
- `M2.settle_displacement`: scope scene: measured in real-scene reports
- `M3.determinism`: scope scene: measured in real-scene reports
- `M3.penetration`: scope scene: measured in real-scene reports
- `M3.throughput`: scope scene: measured in real-scene reports
- `M4.latent_gain`: scope scene: measured in real-scene reports
- `M4.pose_error`: scope scene: measured in real-scene reports
- `M4.planning`: scope scene: measured in real-scene reports
- `M4.critic_auroc`: scope scene: measured in real-scene reports
- `M4.blocked_auroc`: scope scene: measured in real-scene reports
- `M4.blocked_motion`: scope scene: measured in real-scene reports
- `M5.probe_memory`: scope scene: measured in real-scene reports
- `M5.probe_step_time`: scope scene: measured in real-scene reports
- `M5.lpips`: scope scene: measured in real-scene reports
- `M6.report_regenerated`: scope scene: measured in real-scene reports
- `S3.source_unchanged`: scope scene: measured in real-scene reports
- `S3.locality_psnr`: scope scene: measured in real-scene reports
- `S3.settle_penetration`: scope scene: measured in real-scene reports
- `S3.determinism`: scope scene: measured in real-scene reports
- `S4.registered_frac`: scope scene: measured in real-scene reports
- `S4.real_reloc_position`: scope scene: measured in real-scene reports
- `S4.real_reloc_rotation`: scope scene: measured in real-scene reports
- `S4.scale_error`: scope scene: measured in real-scene reports
- `S4.gpu_hours`: scope scene: measured in real-scene reports

Status **pending** · 3 pass · 0 fail · 1 pending · 1 exception · 34 not in scope (binding gates; 0 logged).

Report generated at commit `fbfe7aaf4e78` on 2026-12-20.
<!-- acceptance:end -->
