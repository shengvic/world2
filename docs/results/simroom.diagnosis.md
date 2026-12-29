# SimRoom capture masks and the corner pixel

- **Status** — Diagnostic only. The owner approved the direct comparison on 2026-12-29. The new PLY review remains pending.
- **Last updated** — 2026-12-29 (review state only)
- **Related** — [Measurements](simroom.diagnosis.json) · [Direct review and paired replays](simroom.md)

**The capture score fell because the old boxes covered more of the blurred mask edges.**
Projecting the exact reference boxes gives 0.68306, within 0.00053 of the new fit.
SimRoom's [M2 recovery check](../../configs/gates.yaml) uses 3D IoU. The surface fit
recovers all eight objects. The projected-mask gate applies to real scenes.

**The corner pixel comes from trained Gaussian footprints crossing the image edge.**
It occurs when replaying the original poses. The [new 64 saved frames](simroom.silhouette-surfaces.json)
have zero missing or extra object appearances. The owner approved them on 2026-12-29. The new PLY review remains pending.

![Chair masks against the same capture and the cabinet weight trace at the bottom-left pixel](simroom.diagnosis.svg)

## Why the capture score fell

The [mask metric](../../src/world2/proxy/refine.py) fills an integer polygon around each box's
projected corners, even where other objects hide it. The [synthetic capture](../../src/world2/capture/synthetic.py)
assigns each visible pixel to the strongest composited ID. At 20 cm sample spacing the Gaussians
extend beyond the box, with a standard deviation of 14 cm along the surface. The old refiner
optimised overlap with those masks. The new fit follows the six physical faces. For example,
the chair shrank from 0.553 × 0.556 × 0.991 m to 0.499 × 0.499 × 0.899 m. Its reference
dimensions are 0.500 × 0.500 × 0.900 m.

With identical cameras and masks, both runs [started at 0.69784](simroom.surfaces-comparison.json)
before refinement. The 16 cameras supplied 75 object–view pairs.
The bed in `ring_06` failed the same near-plane check throughout. Each row below uses the
remaining 74 pairs, averaging over views per object and taking the median over eight objects.

| Comparison | Original | After correction |
|---|---:|---:|
| Projected box vs recorded mask, at fit and export | 0.78128 | 0.68254 |
| Projected box vs projected reference box | 0.79938 | 0.99913 |
| First box hit by each ray vs recorded mask | 0.78459 | 0.69488 |
| First box hit by each ray vs first reference box hit | 0.74494 | 0.99856 |
| Box rendered as Gaussians vs recorded mask | 0.75979 | 0.99771 |
| Trained Gaussians vs recorded mask, changing only ownership | 0.90495 | 0.99253 |

The ray comparison accounts for occlusion and avoids rounding projected corners. It still
favours the old boxes against the capture. Rendering both sides with the same Gaussian
footprints reverses the ranking. In the figure the chair crop starts at (8, 44) in the
96 × 72 capture from `corner_00`.

Of 34,068 target pixels across the 74 comparisons, **4,500 lost overlap and 170 gained it**.
For 4,494 of those 4,500 losses the pixel-centre ray missed the object entirely, even with
all other objects removed. In the chair example above, all 164 losses are outside the box.
The new hull misses 7,346 target pixels, up from 3,016. Its excess coverage falls from
5,889 to 4,062 pixels. Of the latter, 948 lie behind other furniture, 939 miss the physical
box and 2,175 hit its visible surface but lack its ID in the capture.

- **Objects.** IoU fell in 66 pairs and rose in eight. The chair lost the
  most on average (0.79906 → 0.66640). The cabinet fell from 0.86614 to 0.77533. The desk
  improved from 0.62608 to 0.64472. The median now falls between the chair and bed.
- **Size and pose.** Substituting just the dimensions while retaining floor contact gave
  0.69780. Substituting just horizontal position and yaw gave 0.76422. These effects interact.
  A separate replay of fitting and settling matched all eight exported poses and sizes
  exactly in both runs. Settling changed only the old chair's mobility. The hull calculation
  has no Gaussian ownership input.
- **Edge width.** In a diagnostic render, reducing only the furniture's
  tangential standard deviation from 14 to 9.8 cm reduced off-box target rays from 8,926 to
  4,457. The ranking reversed to 0.77249 vs 0.78333. Removing only the renderer's screen-space
  blur (`eps2d=0`) left 8,456 such rays and the original ranking. All headline scores retain
  the recorded targets.

## Why one cabinet pixel appears

The [paired replay](simroom.surfaces-comparison.json) fixes the original cameras, robot,
mobility and object poses. It has 692 differing binary mask pixels across 213 nonempty
object–frame unions. Only **one** union has an object on the reconstruction side alone.
It is cabinet ID 2 at **(0, 47)** in the 64 × 48 image from rollout 0, frame 0.

The [original run](simroom.silhouette.json) had a different extra appearance, four pixels of
box ID 6 in rollout 1, frame 5. At the cabinet pose the original proxy showed 38 cabinet
pixels and the reconstruction showed zero. After both corrections those counts are zero and one.

The ray meets the floor at (1.971, −1.546, 0) m and stays at least 16.1 cm from the
reference cabinet. No pixel-centre ray in this frame intersects that cabinet.
Ten correctly owned cabinet Gaussians with centres outside the image contribute at this
pixel, along with 34 room Gaussians. The old structural exclusion left six of the ten
unassigned. Restoring their correct owners makes the footprint visible. Total opacity is
0.99998, well above the 0.2 cutoff.

| Render at (0, 47) | Cabinet weight | Room weight | Winner |
|---|---:|---:|---|
| Reference box or initial Gaussians | 0.45899 | 0.54098 | Room |
| Fitted box | 0.46585 | 0.53412 | Room |
| Trained Gaussians | 0.51055 | 0.48944 | Cabinet |

**Step 112 of 120** is the only switch. Replaying [CPU training](../../src/world2/recon/train.py)
reproduced every saved tensor exactly. The probe holds the corner camera and corrected
owners fixed while training uses the normal sequence of RGB images. On `ring_03` the
cabinet minus room weight evolves as follows.

| State | Margin |
|---|---:|
| After step 111 | −0.002570 |
| After centres | −0.000735 |
| After rotations | −0.001915 |
| After scales | **+0.002943** |
| After opacity and colour, end of step 112 | +0.003451 |
| End of step 120 | +0.021110 |

Applying just the scale update to step 111 also flips the pixel (+0.002292). Starting
immediately after the rotation update, changing only cabinet scales (+0.000693) or only
room scales (+0.000331) suffices. No single scale change among the 45 contributing rows
before or after this update is enough. The closest gets to −0.000053.

At step 120, cabinet row 5557 has gained the most weight since initialisation, from
0.07006 to 0.10271. Undoing just its 11.44 mm shift in world X returns the pixel to the
room (−0.01178). Restoring the ten cabinet centres or their scales also works. These
are sensitivity checks. All 1,000 furniture rows already have their reference owners.

### Edge and training controls

The [CPU renderer](../../src/world2/render/backend.py) limits the viewing angles used
to project each Gaussian's covariance. Padding the frame by two pixels on each side
preserves every original ray but changes those limits. The trained and fitted margins
become +0.11964 and +0.04293. Holding just the two limits fixed recovers both original
margins to within 0.0000001. At 4× resolution the cabinet wins 9 of the 16 samples
inside the original pixel for the reconstruction and 1 for the fitted box. Setting
`eps2d=0` at native resolution still leaves the trained cabinet ahead by 0.01284.

The saved RGB training images are 8-bit PNGs rendered on light grey. The CPU trainer
uses black. Recreating all 14 training images reproduced their RGB values exactly
after quantisation. The following runs vary image precision and training background
independently, keeping the same seed, fitted scene and corrected owners. Each row
covers all 64 original poses.

| Training RGB | Background | Final corner margin | Missed / extra | Differing mask pixels |
|---|---|---:|---:|---:|
| Saved PNG | Black | +0.02111 | 0 / 1 | 692 |
| Saved PNG | Light grey | +0.00673 | 1 / 1 | 813 |
| Before quantisation | Black | −0.12044 | 0 / 0 | 689 |
| Before quantisation | Light grey | −0.06296 | 0 / 0 | 665 |

Image precision changes this outcome for this seed. Even the exactly matched floating-point
first view (`corner_01`) gives a small nonzero gradient with [SSIM](../../src/world2/recon/losses.py).
The maximum centre gradient is 1.95 × 10⁻⁹ at zero loss. Adam's epsilon of 10⁻¹⁵ allows
a coordinate update of 0.623 mm. With L1 alone that first gradient and update are zero.
The controls establish sensitivity in this synthetic fixture. Keep physical dimensions and
all edge pixels in the comparison. The real-scene scoring path is unchanged.

## Reproduction

Use the [two CPU workspaces](../runbooks/living-room-verification.md#simroom-surface-fit-and-ownership)
with their own direct reviews. Run the [diagnostic](../../experiments/simroom_diagnosis.py) from
the repository root with a fresh output filename.

```sh
uv run python -m experiments.simroom_diagnosis --before "$old" --after "$new" --out "$new/diagnosis.json"
```

The diagnostic verifies the direct renders, input hashes, fitted and exported scores,
owner correspondence and training replay. It uses temporary checkpoints and writes only
the requested report. The [JSON](simroom.diagnosis.json) includes every scored pair,
contributor weights, ordered updates, all 121 margins including initialisation and the
64-pose controls. No acceptance evidence or pipeline setting changes.
