# S6 Sprint 2 · Panorama hold-out and masks

20 December 2026 · [Private Kaggle T4 run, version 2](https://www.kaggle.com/code/shengruan/world2-check-s6-s2-1220) · [Measurements and hashes](s6-sprint2.json)

**Both fixes passed on synthetic inputs.** All 55 selected tests passed, including
three CUDA tests. No source panorama appeared on both sides of the split. Changing
only excluded pixels left every fitted value and every held-out score unchanged.

The job used synthetic video with supplied poses and a 12-step gsplat fit. The
random texture makes absolute image scores unsuitable for judging scene quality.
The test measures whether changing excluded inputs changes a result. Registration,
physical scale and visibility of the actual operator still need a field check.

## Hold-out and restart

The fixture used 120 panoramas and 12 views per panorama. The old image-order
split put **all 120 sources** on both sides. With [ADR-066](../../memory/DECISIONS.md#adr-066--hold-out-entire-sampled-panoramas-2026-12-20),
sample zero and every eighth source thereafter went to validation.

| Set | Source panoramas | Views |
|---|---:|---:|
| Training | 105 | 1,260 |
| Held out | 15 | 180 |
| Shared | 0 | 0 |

The tests rejected a planted overlap. Changing the stride from eight to seven
blocked both a checkpoint restart and a new job initialized with fitted weights.
With the original stride, the CUDA run resumed at step 1 and finished step 12.
All tensors and all 180 view scores matched uninterrupted training with ordered
gradients. A separate CPU test killed a worker and restarted from its checkpoint.

A proxy and its matching capture recovered the same held-out views without a
separate reconstruction mount. A replacement flat capture, copied camera file
or missing split identity stopped the relevant job before scoring.

## What the masks excluded

The job applied the default 35° cone, then resized 48 × 48 crops to 40 × 40.
A pixel remained valid only when all contributing input pixels were valid.
Of 288,000 held-out pixels, **259,440** contributed to PSNR. For SSIM, **240,240**
centres had no excluded pixel in their 11 × 11 window inside the image.
[ADR-067](../../memory/DECISIONS.md#adr-067--exclude-unsupported-image-samples-in-s6-2026-12-20)
defines support. Masked LPIPS remains unavailable.

Each held-out panorama contributed eight level views and four tilted down by
45°. Each level view provided 1,600 pixels for both scores. A downward view
provided 1,124 for PSNR. Of these, 804 could serve as SSIM centres. The
other 320 were close enough to the mask for the window to cross it.

| Check | Observed result |
|---|---|
| Replace excluded targets with NaN after loading | 0 changed model values, 0 dB PSNR difference, 0 SSIM difference |
| Change valid targets as a positive control | 9,379 changed model values |
| CUDA loss and gradients | 0 loss difference, 0 maximum gradient difference, 0 excluded gradient, nonzero valid gradients |
| SAM 2 on synthetic shapes | 3 segments, 49,811 assigned pixels, 0 of 14,592 excluded pixels assigned, 0 changed labels |
| Local CPU SIFT, four views | Keypoints inside the exclusion fell from 1,098 of 2,573 to 0 of 1,433. The mapping inputs retained every valid RGB value. |

The 12 training steps sampled 2,380 excluded pixels. A separate ten-view control
used six training views for proxy fitting and four held out for evaluation.
The proxy and naming checks covered native 32 px labels and a 23 px resolution cap.
Naming rejected masks missing their support. The original JPEG files remain
unredacted. These checks begin at the decoded crop.

## Independent local checks

- Across 200 randomized splits, 142,046 view assignments followed their original
  panorama schedule, even when camera order changed or entire panoramas were
  lost. The eight cases without validation views stopped. The test used seed 713,
  strides 2–24 and the 120-source fixture. Each draw removed up to 39 whole
  panoramas at random, then retained each remaining view with probability
  0.62. Every 25th draw starting at zero also removed all validation sources.
  Reversing the camera list and shuffling the index left each nonempty split
  and its digest unchanged.
- For a synthetic 4,096 × 2,048 panorama, a separate direction calculation used
  dot products against the down and sector axes. All 22,118,400 mask decisions
  agreed across 12 views at 960 × 960, with and without a 40° sector centred on
  179°. Each pixel used a 2 × 2 ray grid. At 640 and 703 px, all 21,691,416
  footprint decisions agreed with an integer count of overlapping excluded
  pixels. Replacing excluded samples with NaN left the resized values unchanged.

## Reproduction and resource use

The measured source was `5e9e7b29cd567e623ce0768a880ba74ca2889f8e`. The private
job pinned the source package at version 2, wheels at 8 and models at 5. It
checked every file before running. The downloaded script matched the submitted
one. All 89 packaged files matched the commit and all 55 expected test IDs passed
without skips. A local verifier rejected 23 altered copies of the receipt.

Run the first two commands on that revision for the CPU checks. The third needs
CUDA, the project's gsplat stack and the SAM 2.1 Hiera Small weights.

```sh
uv run pytest tests/test_s6_split.py tests/test_s6_masks.py tests/test_recon_resume_validation.py
uv run pytest tests/test_s6_views.py
uv run --no-sync pytest -m gpu tests/gpu/test_s6_sprint2.py
```

Both versions ran once on two allocated Tesla T4s. The first passed before
the review fixes. The second added checks for copied poses, fitted weights,
proxy-only localization and resized labels. Each version used the same pinned
wheels and model weights.

| Version | Source | Tests passed | Worker seconds | Allocated GPU-hours |
|---|---|---:|---:|---:|
| 1 | `996af1034327` | 46 | 132.27 | 0.07348 |
| 2 | `5e9e7b29cd56` | 55 | 131.04 | 0.07280 |
| Combined | | | 263.31 | 0.14628 |

Version 2 spent 72.58 seconds in tests. Peak Torch allocation on the active
device was 1.84 GiB. Worker time includes setup and excludes queuing and notebook
conversion. Device time counts both T4s. Kaggle separately displayed 28.53 hours
remaining before version 1 and 28.45 after version 2. These checks do not measure
the runtime of a full installation.

Locally, `make check` passed 1,872 tests and deselected 6 GPU tests.
`make check-fast` took 75.00 seconds. The extracted package passed all 52 CPU
cases on Python 3.11. The flat SimRoom CPU pipeline passed its scoped acceptance
check. All 64 saved frames, 209 object-frame comparisons, the captured, fitted
and proxy splat tensors, and the edit comparison video matched the previous run.
The SimRoom silhouette and new PLY reviews remain pending.
