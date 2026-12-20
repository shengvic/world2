# Phone reconstruction and box repairs

- **Status** — Restart and mask checks pass. Full S4 remains open.
- **Last updated** — 2026-12-17
- **Related** — [Phone campaign](../runbooks/living-room-verification.md), [restart evidence](living_room.restart.json), [box scores](living_room.boxes.json)

On 17 December 2026 both failed checks cleared their original limits. We kept the
[f1214 campaign](living_room.campaign.json) closed, reused its camera solve and masks,
and ran the restart test on private Kaggle T4s. The last column below combines the
two repairs. It uses the new reconstruction as input to the production proxy stage.

| Check | Limit | f1214 | Refit on f1214 splats | New T4 reconstruction and refit |
|---|---:|---:|---:|---:|
| Median fitted mask IoU | ≥ 0.50 | 0.49436 | **0.55904** | **0.53420** |
| Median exported mask IoU | diagnostic | 0.47215 | 0.55904 | 0.53420 |
| Largest shared-prefix PSNR gap | ≤ 0.10 dB | 0.33380 | — | **0.00000** |
| Independent interruption PSNR gap | ≤ 0.10 dB | 0.27284 | — | **0.00000** |

The standard acceptance code reads `pass` for `M1.resume_steps`, `M1.resume_psnr`,
`M2.mask_iou`, `M2.mjcf_settles` and the logged displacement check on these inputs.
The component report is **pending**. It lacks the three M0 checks, direct SimRoom
silhouette approval and a matching PLY opening attestation. This test ends at proxy.
Naming, rollout generation, learning, planning, re-localisation
and a full S4 report would need a consistent new run. No old score or approval transfers.

## Fitted versus exported boxes

The score in `mask_agreement_median` averages the valid member views of each fitted
box, then takes the median over objects. It precedes support adjustment. We recovered
the old fit from the lifted bottom and fitted dimensions. Replaying the old support
step reproduced the saved positions and mobility. Every one of the 600,000 assignment
rows matched, including background. All 120 stored SAM 2 masks were reused byte for byte.

Only five old boxes moved between fit and export. Positive values mean upward.

| ID | Height change | Old fit | Old export | Repaired fit and export |
|---:|---:|---:|---:|---:|
| 31 | −1.71 cm | 0.50362 | 0.46263 | 0.67761 |
| 39 | +11.54 cm | 0.68050 | 0.15028 | 0.81723 |
| 61 | −1.50 cm | 0.61445 | 0.63004 | 0.73781 |
| 68 | −4.21 cm | 0.67855 | 0.62098 | 0.67316 |
| 76 | −13.06 cm | 0.82034 | 0.39469 | 0.81686 |

Protecting the export alone could only preserve a failing fit. The old Powell search
clipped trial points at the boundaries and held every bottom fixed. The new search
supplies bounds directly, tightens the line search, and allows elevated bottoms to
move by up to 15 cm while keeping floor contacts fixed. The cap stays at 16 large
masks and 400 evaluations per object. Invalid projections score zero during fitting.
At export, a support move must preserve or improve both the mean IoU and the sum
over the fixed target list. A rejected move leaves the pose intact. Unsupported
dynamic boxes become static under the existing rule.

Both complete fits rejected seven proposals each. Holding the top or centre fixed
and resizing to reach the same support also failed to improve those boxes within
the size bounds. Stable ordering of equal-sized lift groups prevented two local IDs
(68 and 69) from swapping. The production replay now matches the archived assignments
directly. The old and new reconstructions have different objects. Compare IDs only
within a reconstruction.

| Reconstruction | Method | Median fit | Median export | Export ≥ 0.50 | Dynamic | Max settle movement |
|---|---|---:|---:|---:|---:|---:|
| f1214 | Original | 0.49436 | 0.47215 | 36/79 | 10 | 0.013 mm |
| f1214 | Refit, allow all snaps | 0.55904 | 0.52380 | 41/79 | 11 | 0.107 mm |
| f1214 | Refit, check snaps | 0.55904 | 0.55904 | 45/79 | 8 | 0.013 mm |
| New T4 | Original | 0.51050 | 0.51050 | 46/84 | 3 | 0.013 mm |
| New T4 | Refit, allow all snaps | 0.53420 | 0.52364 | 49/84 | 11 | 85.453 mm |
| New T4 | Refit, check snaps | 0.53420 | 0.53420 | 51/84 | 5 | 0.013 mm |

The unrestricted new T4 export also ended at 0.06694 m/s, above the 0.05 m/s rest
limit. Both checked exports settled deterministically. On f1214, objects 31, 71 and
72 became static and 36 became dynamic. On the new reconstruction the three original
dynamic IDs remained movable and 30 and 47 joined them.

### What the median hides

- **Objects.** Exported IoU improved for 59 of 79 objects on f1214 and 68 of 84 on
  the new reconstruction. It fell for 20 and 16 respectively. Counting every invalid
  projection as zero left both repaired full-run medians unchanged.
- **Views.** We withheld every fifth camera from fitting and support selection. On
  f1214 the exported median went from 0.46537 to 0.56117 (74 objects, 238 observations).
  On the new reconstruction it went from 0.48328 to 0.51797 (77 objects, 231 observations).
  Initial lifting saw all 120 cameras. This tests refinement only.
- **3D agreement.** Using the [earlier distance check](../06-reconstruction-review.md),
  the share of assigned centres with opacity above 0.3 lying more than 10 cm outside
  their own oriented box fell from 40.33% to 38.03% on f1214 (14,655 centres) and
  from 51.39% to 41.09% on the new reconstruction (14,177). The sums of individual
  box volumes fell from 38.08 to 30.45 m³ and 37.08 to 32.04 m³. The remaining
  disagreement is large. A good mask does not establish dimensions or clearance.
- **Navigation.** With C3 B (`coverage_min_frac: 0.005`, ADR-054 D2), nine of the
  original 20 f1214 pairs have a blocked endpoint after the refit. Drawing from
  scratch with seed 0 yields 19/20 on the refit alone and 20/20 on the combined
  repairs. Of 20 pairs drawn with the old method on the new reconstruction, 14
  still have routes after refitting, five have a blocked endpoint and one has no
  route. We never transferred coordinates between reconstructions. The default
  0.1 cut yielded zero pairs in all four cases. These are sampling and grid checks.
  The old 14/20 goal result belongs to f1214 alone.

See the [object-level scores, controls and hashes](living_room.boxes.json).
`bounded_export` allows all support snaps. `guarded_export` checks each proposal.
Each reconstruction has a separate ID list.

## The first divergent operation

The archived worker logs sample loss every 100 steps to four decimal places.
They first show a shared-prefix difference at step 2,200. The original step-2,000
checkpoint was temporary. To locate the first difference we repeated the original
schedule on the frozen input and traced a continuation and two fresh processes
using identical checkpoint bytes. This locates the first measured divergence in
the replay. The missing historical gradients cannot be recovered.

1. **Step 2,001.** All three processes matched on the image, camera, parameters,
   random states, active projections, tile lists, forward rasterization, five SSIM
   convolutions, scalar loss and incoming gradient to the fifth convolution.
   The first different tensor was the input gradient returned by the SSIM
   convolution of the image product, `ssim/conv_xy/backward_out`.
2. **Same inputs.** In restart A, repeating the loss backward pass changed
   1,195,395 RGB gradient entries (maximum absolute difference 2.18 × 10⁻¹⁰).
   With deterministic cuDNN convolutions it changed zero. Scalar losses first
   differed at step 2,002.
3. **Independent sources.** Repeating the native pixel backward pass on the same
   inputs changed 46,118 projected-position, 65,547 conic, 63,824 colour and
   21,608 opacity gradients. After ordering those sums, the spherical harmonic
   direction gradient still differed. Splitting the colour contributions fixed
   that test. The next mismatch was the multinomial draw. Even restoring CUDA
   random state and weights before each draw could change up to two indices.
4. **Repair.** Use deterministic convolutions, sum colour and tile contributions
   in a fixed order and sample refinement indices with the checkpointed CPU
   generator. CUDA still performs the projection, compositing and noise injection.
   The [T4 parity test](../../tests/gpu/test_ordered.py) matched native RGB and
   alpha exactly at the same 8 × 8 tile size. Repeated gradients matched exactly.
   The maximum absolute gradient difference from native was 1.43 × 10⁻⁶.
   All three short traces then matched on 28 observations of step 2,001 and 200
   unrounded losses through step 2,200. A separate full run measured quality.

### Full T4 verification

| Absolute PSNR difference | f1214 | Repaired |
|---|---:|---:|
| Continuous vs restart A | 0.20189 dB | 0.00000 dB |
| Continuous vs restart B | 0.13191 dB | 0.00000 dB |
| Restart A vs restart B | 0.33380 dB | 0.00000 dB |
| Independent run killed at 2,000 and resumed vs continuous | 0.27284 dB | 0.00000 dB |

Both copies of the continuous prefix matched SHA-256 `0432726d2141…`. Both restart
workers restored optimizer, schedule, strategy, configuration and all random states
exactly. The continuation, two restarts, independent interruption and finished
checkpoint reload all reached 7,000 steps with 600,000 Gaussians. The reload took
no training steps. Every per-camera PSNR and SSIM matched over the same eight
evaluation views. Mean PSNR was **27.05267 dB** and SSIM **0.92701**. The original
continuous run measured 27.03293 dB and 0.92785. The new continuous worker took
688 s versus 617 s previously. This single comparison cannot establish a fixed overhead.

The [restart evidence](living_room.restart.json) records script and output hashes,
the frozen source and capture digests, controls, comparisons and exact state checks.
The final checkpoint parameters match the exported splat. Loading the PLY reproduced
the same tensors. Its SHA-256 starts with `a2899461ead7`. The owner’s existing
attestation covers other bytes.

## Reproduction and scope

The [experiment instructions](../../experiments/README.md#december-repair-checks) use separate
workspaces. The full test ran on private Kaggle T4s with PyTorch 2.11.0+cu130 and
gsplat 1.5.3. The script used one device of the allocated pair. Its 2,786 s include
setup, the short trace and five evaluations. All 24 output hashes verified. The four
completed phone scripts took 0.983 session-hours, or 1.966 allocated GPU-hours.
An earlier parity failure ended before a receipt, at about 74 s in the log.
These times exclude the separate room edit checks and do not measure an S4 chain.

Only `living_room` enables `recon.ordered_gradients` and `proxy.mask_guided_support`.
Changing the reconstruction mode requires a fresh checkpoint. To reproduce the old
method turn both off and use separate outputs. The benchmark room keeps its original
settings. No thresholds, attestations or archived reports changed.
