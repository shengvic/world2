# Results

- **Status:** living (updated as Kaggle stages complete)
- **Last updated:** 2026-11-05
- **Related:** `docs/03-eval-plan.md` (gates and tables), `docs/runbooks/kaggle-run.md`, `memory/SESSION_LOG.md`

Filled from pulled Kaggle outputs (`out/kaggle/`, not in git). `make report SCENE=<scene>` regenerates
`docs/results/<scene>.md` once the `eval` stage exists; until then this page collects what each stage
produced.

## mipnerf360_room (Mip-NeRF 360 `room`, 311 images at `images_4`)

| Stage | Kernel | Wall | Result |
|---|---|---|---|
| recon | `world2-recon-mipnerf360-room` v1 (T4) | 984 s | gsplat MCMC, 7 000 steps, 600 000 Gaussians, PSNR 31.87 / SSIM 0.937 on 8 held-out views |
| proxy | `world2-proxy-mipnerf360-room` v2 (T4) | 883 s | 67 boxes (9 dynamic), median mask IoU 0.53, room 8.4 × 4.4 × 2.6 m, settles |
| rollouts | `world2-rollouts-mipnerf360-room` v4 (2 × T4) | ≈ 1190 s (stage 1074 s) | 300 rollouts × 60 frames (5 s at 12 fps, 256 × 192), rgb / depth / proxy / seg; deterministic (bit-exact CPU re-sim), 0.1 mm penetration after a 2 s settle |

### Rollouts (M3)

Each tile below is one rollout at its first and last frame: **rgb** (splat compositor: real room,
robot and moved objects) · **proxy** (flat-colour boxes, same geometry) · **seg** (object ids from
the lifted Gaussians; orange = robot). Cameras: `follow` (behind the builtin diff-drive robot),
`first` (robot's eye), `orbit` (room orbit).

| | |
|---|---|
| ![r00000 follow](mipnerf360_room/r00000_follow_rgb_proxy_seg.png) | ![r00001 first](mipnerf360_room/r00001_first_rgb_proxy_seg.png) |
| ![r00002 orbit](mipnerf360_room/r00002_orbit_rgb_proxy_seg.png) | ![r00003 follow](mipnerf360_room/r00003_follow_rgb_proxy_seg.png) |
| ![r00004 first](mipnerf360_room/r00004_first_rgb_proxy_seg.png) | ![r00005 orbit](mipnerf360_room/r00005_orbit_rgb_proxy_seg.png) |

What to look for: the robot drives through the real room (piano, plant, sofa are the splat, not a
mesh); pushed dynamic objects move in rgb, proxy and seg together; depth on robot pixels is
0.1–0.2 m nearer than the robot centre, i.e. the front face of its box. Known limits: SAM 2
fragments give noisy, over-segmented ids; views the capture never covered (looking down at the
floor near the room centre, the hallway behind the doorway) show splat floaters — rollouts v4 keep
robot and cameras out of low-density regions (`coverage_mask`).
