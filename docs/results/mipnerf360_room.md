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
| per_object_iou.2 | 0.48 |
| per_object_iou.3 | 0.196 |
| per_object_iou.4 | 0.508 |
| per_object_iou.5 | 0.544 |
| per_object_iou.6 | 0.499 |
| per_object_iou.7 | 0.325 |
| per_object_iou.8 | 0.202 |
| per_object_iou.9 | 0.649 |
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
| per_object_iou.60 | 0.383 |
| per_object_iou.61 | 0.546 |
| per_object_iou.62 | 0.699 |
| per_object_iou.63 | 0.396 |
| per_object_iou.64 | 0.442 |
| per_object_iou.65 | 0.596 |
| per_object_iou.66 | 0.461 |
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
| horizon.copy_last | [0.712, 0.8196, 0.8824, 0.91, 0.8885, 0.886] |
| horizon.improvement_at_h | [0.3954, 0.4203, 0.4399, 0.4424, 0.4184, 0.4031] |
| horizon.predictor | [0.4305, 0.4751, 0.4942, 0.5074, 0.5168, 0.5289] |
| improvement_at_h4 | 0.4424 |
| n_val_windows | 630 |
| n_windows | 6300 |
| pose.available | True |
| pose.moved_m | [0.1421, 0.1729, 0.2028, 0.2313, 0.2583, 0.2832] |
| pose.pos_m | [0.00857, 0.01017, 0.01213, 0.01459, 0.01704, 0.01961] |
| pose.pos_m_at_horizon | 0.01961 |
| pose.yaw_deg | [0.9852, 1.182, 1.4, 1.566, 1.673, 1.796] |
| pose.yaw_deg_at_horizon | 1.796 |
| pose_err_deg | 1.796 |
| pose_err_m | 0.01961 |
| seconds | 4135 |
| steps | 16000 |

## jepa_plan_eval

| metric | value |
|---|---|
| auroc_mean | 0.9071 |
| critic.auroc_mean | 0.9071 |
| critic.auroc_reverse | 1 |
| critic.auroc_shuffle | 1 |
| critic.auroc_wrong_actions | 0.7214 |
| critic.energy_real | 0.4832 |
| critic.energy_reverse | 0.7097 |
| critic.energy_shuffle | 0.8207 |
| critic.energy_wrong_actions | 0.5233 |
| critic.n_clips | 200 |
| planning.astar_success_rate | 1 |
| planning.cem.collision_weight | 4 |
| planning.cem.heading_weight | 0.3 |
| planning.cem.horizon | 6 |
| planning.cem.n_samples | 96 |
| planning.cem.pose_anchor | current |
| planning.cem.pose_weight | 2 |
| planning.clip_len | 16 |
| planning.collision_margin_m | 0.1 |
| planning.context | 4 |
| planning.goal_clip | True |
| planning.localization | deadreckon |
| planning.lookahead_m | 0.9 |
| planning.mean_closest | 0.581 |
| planning.mean_drift_m | 0.381 |
| planning.mean_final_dist | 0.6312 |
| planning.mean_pose_err_1step_m | 0.03662 |
| planning.mean_start_dist | 1.588 |
| planning.metric_goal | True |
| planning.n_goals | 20 |
| planning.success_rate | 0.65 |
| planning.total_blocked_moves | 212 |
| planning.total_replans | 118 |
| planning.waypoints | True |
| planning_gt.astar_success_rate | 1 |
| planning_gt.cem.collision_weight | 4 |
| planning_gt.cem.heading_weight | 0.3 |
| planning_gt.cem.horizon | 6 |
| planning_gt.cem.n_samples | 96 |
| planning_gt.cem.pose_anchor | current |
| planning_gt.cem.pose_weight | 2 |
| planning_gt.clip_len | 16 |
| planning_gt.collision_margin_m | 0.1 |
| planning_gt.context | 4 |
| planning_gt.goal_clip | True |
| planning_gt.localization | gt |
| planning_gt.lookahead_m | 0.9 |
| planning_gt.mean_closest | 0.446 |
| planning_gt.mean_drift_m | 0 |
| planning_gt.mean_final_dist | 0.446 |
| planning_gt.mean_pose_err_1step_m | 0.0304 |
| planning_gt.mean_start_dist | 1.588 |
| planning_gt.metric_goal | True |
| planning_gt.n_goals | 20 |
| planning_gt.success_rate | 1 |
| planning_gt.total_blocked_moves | 4 |
| planning_gt.total_replans | 4 |
| planning_gt.waypoints | True |
| pose.available | True |
| pose.gate_m | 0.3 |
| pose.gate_ok | True |
| pose.horizon | 6 |
| pose.moved_m | [0.1421, 0.1729, 0.2028, 0.2313, 0.2583, 0.2832] |
| pose.n_val_windows | 630 |
| pose.pos_m | [0.00857, 0.01017, 0.01213, 0.01459, 0.01704, 0.01961] |
| pose.pos_m_at_horizon | 0.01961 |
| pose.yaw_deg | [0.9852, 1.182, 1.4, 1.566, 1.673, 1.796] |
| pose.yaw_deg_at_horizon | 1.796 |
| pose_err_deg | 1.796 |
| pose_err_m | 0.01961 |
| pose_gate_ok | True |
| predictor.copy_last | [0.7152, 0.8178, 0.8751, 0.9039, 0.8964, 0.8926] |
| predictor.improvement_at_h | [0.404, 0.4319, 0.4499, 0.4542, 0.4381, 0.4233] |
| predictor.n_windows | 6300 |
| predictor.predictor | [0.4263, 0.4646, 0.4813, 0.4933, 0.5037, 0.5148] |
| seconds | 1307 |
| success_rate | 0.65 |
| success_rate_gt | 1 |
