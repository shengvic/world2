# S6 Sprint 2 · Panorama hold-out and masks

20 December 2026 · [Private Kaggle T4 run, version 1](https://www.kaggle.com/code/shengruan/world2-check-s6-s2-1220) · [Measurements and hashes](s6-sprint2.json)

**Both fixes passed on synthetic inputs.** All 46 selected tests passed, including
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

The tests rejected a planted overlap and a restart with a changed stride. The
CUDA run checkpointed after step 1 and resumed through step 12 with ordered gradients.
All tensors and all 180 view scores matched uninterrupted training. Separate CPU
tests killed a worker after a persisted checkpoint and ran its replacement.

## What the masks excluded

The job applied the default 35° cone, then resized 48 × 48 crops to 40 × 40.
A pixel remained valid only when all contributing input pixels were valid.
Of 288,000 held-out pixels, **259,440** contributed to PSNR. For SSIM, **240,240**
centres had no excluded pixel in their 11 × 11 window inside the image.
[ADR-067](../../memory/DECISIONS.md#adr-067--exclude-unsupported-image-samples-in-s6-2026-12-20)
defines support. Masked LPIPS remains unavailable.

| Check | Observed result |
|---|---|
| Replace excluded targets with NaN after loading | 0 changed model values, 0 dB PSNR difference, 0 SSIM difference |
| Change valid targets as a positive control | 9,379 changed model values |
| CUDA loss and gradients | 0 loss difference, 0 maximum gradient difference, 0 excluded gradient, nonzero valid gradients |
| SAM 2 on synthetic shapes | 3 segments, 49,811 assigned pixels, 0 of 14,592 excluded pixels assigned, 0 changed labels |
| Local CPU SIFT, four views | Keypoints inside the exclusion fell from 1,098 of 2,573 to 0 of 1,433. The mapping inputs retained every valid RGB value. |

The 12 training steps sampled 2,380 excluded pixels. A separate ten-view control
used six training views for proxy fitting and four held out for evaluation.
Naming rejected masks missing their support. The original JPEG files remain
unredacted. These checks begin at the decoded crop.

## Reproduction and resource use

The measured source was `996af103432799afad0c7a04cb31f25a3f0872ac`. The private
job pinned the source package at version 1, wheels at 8 and models at 5. It
checked every file before running. The downloaded script matched the submitted
one. All 89 packaged files matched the commit and all 46 expected test IDs passed
without skips. A local verifier rejected 22 altered copies of the receipt.

On a checkout of that revision, run the CPU checks below. The last command needs
CUDA, the project's gsplat stack and the SAM 2.1 Hiera Small weights.

```sh
uv run pytest tests/test_s6_split.py tests/test_s6_masks.py tests/test_recon_resume_validation.py
uv run pytest tests/test_s6_views.py
uv run --no-sync pytest -m gpu tests/gpu/test_s6_sprint2.py
```

One job received two Tesla T4s. The worker took 132.27 seconds including setup,
or **0.07348 allocated GPU-hours** counting both devices. The tests took 74.11
seconds. Peak Torch allocation on the active device was 1.84 GiB. The worker timer
excludes queuing and notebook conversion. The quota display went from 28.53 to
28.49 hours remaining. The display and the device-time calculation are separate.
There was no retry. This check does not measure the full installation budget.

Locally, `make check` passed 1,863 tests and deselected six GPU tests.
`make check-fast` took 68.85 seconds. The extracted package passed all 43 CPU
cases on Python 3.11. The flat SimRoom CPU pipeline passed its scoped acceptance
check. All 64 saved frames, 209 object-frame comparisons, the captured, fitted
and proxy splat tensors, and the edit comparison video matched the previous run.
The SimRoom silhouette and new PLY reviews remain pending.
