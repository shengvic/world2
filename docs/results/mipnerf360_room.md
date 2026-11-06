# world2 eval report — mipnerf360_room

## recon

| metric | value |
|---|---|
| backend | gsplat |
| complete | True |
| n_gaussians | 600000 |
| n_views | 8 |
| psnr | 31.87 |
| seconds | 831.7 |
| ssim | 0.9375 |
| steps | 7000 |

## proxy

| metric | value |
|---|---|
| aligned | True |
| mask_agreement | 0.5147 |
| mask_agreement_before | 0.2883 |
| mask_agreement_median | 0.5284 |
| metric_scale | 0.444 |
| mobility.fixed_overlap | 9 |
| mobility.fixed_thin | 6 |
| mobility.fixed_unsupported | 26 |
| mobility.on_floor | 18 |
| mobility.supported | 10 |
| n_boxes_raw | 89 |
| n_dynamic | 9 |
| n_groups | 122 |
| n_objects | 67 |
| n_views_total | 311 |
| n_views_used | 120 |
| per_object_iou.0 | 0.24 |
| per_object_iou.1 | 0.295 |
| per_object_iou.10 | 0.258 |
| per_object_iou.11 | 0.681 |
| per_object_iou.12 | 0.546 |
| per_object_iou.13 | 0.857 |
| per_object_iou.14 | 0.321 |
| per_object_iou.15 | 0.635 |
| per_object_iou.16 | 0.458 |
| per_object_iou.17 | 0.632 |
| per_object_iou.18 | 0.616 |
| per_object_iou.19 | 0.642 |
| per_object_iou.2 | 0.48 |
| per_object_iou.20 | 0.456 |
| per_object_iou.21 | 0.661 |
| per_object_iou.22 | 0.571 |
| per_object_iou.23 | 0.612 |
| per_object_iou.24 | 0.622 |
| per_object_iou.25 | 0.528 |
| per_object_iou.26 | 0.593 |
| per_object_iou.27 | 0.241 |
| per_object_iou.28 | 0.289 |
| per_object_iou.29 | 0.706 |
| per_object_iou.3 | 0.196 |
| per_object_iou.30 | 0.505 |
| per_object_iou.31 | 0.619 |
| per_object_iou.32 | 0.726 |
| per_object_iou.33 | 0.427 |
| per_object_iou.34 | 0.165 |
| per_object_iou.35 | 0.313 |
| per_object_iou.36 | 0.211 |
| per_object_iou.37 | 0.649 |
| per_object_iou.38 | 0.505 |
| per_object_iou.39 | 0.848 |
| per_object_iou.4 | 0.508 |
| per_object_iou.40 | 0.253 |
| per_object_iou.41 | 0.529 |
| per_object_iou.42 | 0.618 |
| per_object_iou.43 | 0.443 |
| per_object_iou.44 | 0.364 |
| per_object_iou.45 | 0.651 |
| per_object_iou.46 | 0.43 |
| per_object_iou.47 | 0.405 |
| per_object_iou.48 | 0.284 |
| per_object_iou.49 | 0.417 |
| per_object_iou.5 | 0.544 |
| per_object_iou.50 | 0.556 |
| per_object_iou.51 | 0.578 |
| per_object_iou.52 | 0.46 |
| per_object_iou.53 | 0.66 |
| per_object_iou.54 | 0.486 |
| per_object_iou.55 | 0.72 |
| per_object_iou.56 | 0.87 |
| per_object_iou.57 | 0.738 |
| per_object_iou.58 | 0.857 |
| per_object_iou.59 | 0.814 |
| per_object_iou.6 | 0.499 |
| per_object_iou.60 | 0.383 |
| per_object_iou.61 | 0.546 |
| per_object_iou.62 | 0.699 |
| per_object_iou.63 | 0.396 |
| per_object_iou.64 | 0.442 |
| per_object_iou.65 | 0.596 |
| per_object_iou.66 | 0.461 |
| per_object_iou.7 | 0.325 |
| per_object_iou.8 | 0.202 |
| per_object_iou.9 | 0.649 |
| pruned.absorbed | 19 |
| pruned.architecture | 0 |
| pruned.outside | 0 |
| pruned.tiny | 2 |
| pruned.wall_fixture | 1 |
| refined | 67 |
| room_bounds | [-5.56, 2.84, -2.62, 1.78] |
| room_height | 2.6 |
| seconds | 831.9 |
| sim_sanity.deterministic | True |
| sim_sanity.max_penetration | 0.0001063 |
| sim_sanity.max_speed | 0.002723 |
| sim_sanity.moved.11 | 0.3844 |
| sim_sanity.moved.12 | 0.01874 |
| sim_sanity.moved.18 | 1.331e-05 |
| sim_sanity.moved.23 | 5.37e-06 |
| sim_sanity.moved.25 | 1.331e-05 |
| sim_sanity.moved.52 | 0.198 |
| sim_sanity.moved.53 | 1.331e-05 |
| sim_sanity.moved.60 | 0.001028 |
| sim_sanity.moved.66 | 1.331e-05 |
| sim_sanity.n_dynamic | 9 |
| sim_sanity.ok | True |
| timings.align_s | 2.1 |
| timings.lift_s | 45 |
| timings.refine_s | 195.2 |
| timings.segment_s | 228.2 |

## rollouts

| metric | value |
|---|---|
| actions.full_speed_frac | 0.1477 |
| actions.mean_abs_omega | 0.3724 |
| actions.mean_speed | 0.2996 |
| actions.n_frames | 18000 |
| actions.n_rollouts | 300 |
| actions.policies.astar | 94 |
| actions.policies.walk | 206 |
| actions.reverse_frac | 0.03522 |
| actions.speed_hist | [0, 0.0352, 0.5086, 0.0028, 0.1438, 0.1134, 0.0484, 0.1477] |
| actions.stopped_frac | 0.1047 |
| actions.turning_frac | 0.5469 |
| complete | True |
| n_gpus | 2 |
| n_rollouts | 300 |
| requested | 300 |
| seconds | 1127 |
| shard_exit_codes | [0, 0] |
| sim_sanity.deterministic | True |
| sim_sanity.max_penetration | 0.0001063 |
| sim_sanity.max_speed | 0.002723 |
| sim_sanity.moved.11 | 0.3844 |
| sim_sanity.moved.12 | 0.01874 |
| sim_sanity.moved.18 | 1.331e-05 |
| sim_sanity.moved.23 | 5.37e-06 |
| sim_sanity.moved.25 | 1.331e-05 |
| sim_sanity.moved.52 | 0.198 |
| sim_sanity.moved.53 | 1.331e-05 |
| sim_sanity.moved.60 | 0.001028 |
| sim_sanity.moved.66 | 1.331e-05 |
| sim_sanity.n_dynamic | 9 |
| sim_sanity.ok | True |

## jepa_features

| metric | value |
|---|---|
| complete | True |
| finite | True |
| latent_dim | 1024 |
| n_gpus | 2 |
| n_rollouts | 300 |
| requested | 300 |
| seconds | 338.3 |
| shard0.complete | True |
| shard0.encoded | 150 |
| shard0.encoder | HfVjepa2Encoder |
| shard0.latent_dim | 1024 |
| shard0.n_nonfinite | 0 |
| shard0.n_rollouts | 150 |
| shard0.n_shards | 2 |
| shard0.requested | 150 |
| shard0.s_per_rollout | 1.082 |
| shard0.shard | 0 |
| shard1.complete | True |
| shard1.encoded | 150 |
| shard1.encoder | HfVjepa2Encoder |
| shard1.latent_dim | 1024 |
| shard1.n_nonfinite | 0 |
| shard1.n_rollouts | 150 |
| shard1.n_shards | 2 |
| shard1.requested | 150 |
| shard1.s_per_rollout | 1.055 |
| shard1.shard | 1 |
| shard_exit_codes | [0, 0] |

## jepa_train

| metric | value |
|---|---|
| complete | True |
| horizon.copy_last | [0.7101, 0.8165, 0.8715, 0.9055] |
| horizon.improvement_at_h | [0.4401, 0.4521, 0.4635, 0.4635] |
| horizon.predictor | [0.3976, 0.4473, 0.4675, 0.4858] |
| improvement_at_h4 | 0.4635 |
| n_windows | 6900 |
| seconds | 3238 |
| steps | 20000 |

## jepa_plan_eval

| metric | value |
|---|---|
| auroc_mean | 0.8665 |
| critic.auroc_mean | 0.8665 |
| critic.auroc_reverse | 1 |
| critic.auroc_shuffle | 1 |
| critic.auroc_wrong_actions | 0.5994 |
| critic.energy_real | 0.4469 |
| critic.energy_reverse | 0.7319 |
| critic.energy_shuffle | 0.8313 |
| critic.energy_wrong_actions | 0.4599 |
| critic.n_clips | 200 |
| planning.astar_success_rate | 1 |
| planning.context | 4 |
| planning.goal_clip | True |
| planning.mean_closest | 1.264 |
| planning.mean_final_dist | 1.438 |
| planning.mean_start_dist | 1.588 |
| planning.n_goals | 20 |
| planning.success_rate | 0.05 |
| predictor.copy_last | [0.7118, 0.8155, 0.8703, 0.904] |
| predictor.improvement_at_h | [0.4542, 0.4716, 0.4865, 0.4906] |
| predictor.n_windows | 6900 |
| predictor.predictor | [0.3885, 0.4309, 0.4469, 0.4605] |
| seconds | 933 |
| success_rate | 0.05 |
