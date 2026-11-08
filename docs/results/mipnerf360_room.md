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
| actions.blocked_frac | 0.1152 |
| actions.full_speed_frac | 0.157 |
| actions.mean_abs_omega | 0.3196 |
| actions.mean_speed | 0.374 |
| actions.n_blocked_rollouts | 108 |
| actions.n_blocked_steps | 2073 |
| actions.n_frames | 18000 |
| actions.n_rollouts | 300 |
| actions.policies.astar | 135 |
| actions.policies.press | 108 |
| actions.policies.walk | 57 |
| actions.reverse_frac | 0.01233 |
| actions.speed_hist | [0, 0.0123, 0.445, 0.0001, 0.1558, 0.1568, 0.073, 0.157] |
| actions.stopped_frac | 0.1021 |
| actions.turning_frac | 0.4468 |
| complete | True |
| n_gpus | 2 |
| n_rollouts | 300 |
| requested | 300 |
| seconds | 1118 |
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
| seconds | 295.4 |
| shard0.complete | True |
| shard0.encoded | 150 |
| shard0.encoder | HfVjepa2Encoder |
| shard0.latent_dim | 1024 |
| shard0.n_nonfinite | 0 |
| shard0.n_rollouts | 150 |
| shard0.n_shards | 2 |
| shard0.requested | 150 |
| shard0.s_per_rollout | 1.043 |
| shard0.shard | 0 |
| shard1.complete | True |
| shard1.encoded | 150 |
| shard1.encoder | HfVjepa2Encoder |
| shard1.latent_dim | 1024 |
| shard1.n_nonfinite | 0 |
| shard1.n_rollouts | 150 |
| shard1.n_shards | 2 |
| shard1.requested | 150 |
| shard1.s_per_rollout | 1.049 |
| shard1.shard | 1 |
| shard_exit_codes | [0, 0] |

## jepa_train

| metric | value |
|---|---|
| blocked.accuracy | 0.987 |
| blocked.auroc | 0.9996 |
| blocked.auroc_at_h | [1, 0.9997, 0.9997, 1, 0.9997, 0.9977] |
| blocked.available | True |
| blocked.f1 | 0.9445 |
| blocked.n | 3780 |
| blocked.pos_rate | 0.1119 |
| blocked.precision | 0.9065 |
| blocked.recall | 0.9858 |
| blocked.teacher_forced.accuracy | 0.9892 |
| blocked.teacher_forced.auroc | 0.9998 |
| blocked.teacher_forced.f1 | 0.9498 |
| blocked.teacher_forced.n | 5670 |
| blocked.teacher_forced.pos_rate | 0.1028 |
| blocked.teacher_forced.precision | 0.913 |
| blocked.teacher_forced.recall | 0.9897 |
| blocked_auroc | 0.9996 |
| complete | True |
| horizon.copy_last | [0.6984, 0.8052, 0.8711, 0.9034, 0.8934, 0.8854] |
| horizon.improvement_at_h | [0.3277, 0.3621, 0.379, 0.3811, 0.3581, 0.3377] |
| horizon.predictor | [0.4695, 0.5137, 0.541, 0.5591, 0.5735, 0.5864] |
| improvement_at_h4 | 0.3811 |
| n_val_windows | 630 |
| n_windows | 6300 |
| pose.available | True |
| pose.moved_m | [0.2049, 0.2545, 0.3028, 0.3479, 0.3926, 0.4336] |
| pose.pos_m | [0.01081, 0.01278, 0.01489, 0.01786, 0.02111, 0.02478] |
| pose.pos_m_at_horizon | 0.02478 |
| pose.yaw_deg | [1.441, 1.622, 1.772, 1.994, 2.26, 2.388] |
| pose.yaw_deg_at_horizon | 2.388 |
| pose_err_deg | 2.388 |
| pose_err_m | 0.02478 |
| seconds | 3088 |
| steps | 12000 |

## jepa_plan_eval

| metric | value |
|---|---|
| auroc_mean | 0.8774 |
| blocked.accuracy | 0.987 |
| blocked.auroc | 0.9996 |
| blocked.auroc_at_h | [1, 0.9997, 0.9997, 1, 0.9997, 0.9977] |
| blocked.available | True |
| blocked.f1 | 0.9445 |
| blocked.gate_auroc | 0.8 |
| blocked.gate_ok | True |
| blocked.horizon | 6 |
| blocked.n | 3780 |
| blocked.n_val_windows | 630 |
| blocked.pos_rate | 0.1119 |
| blocked.precision | 0.9065 |
| blocked.recall | 0.9858 |
| blocked.teacher_forced.accuracy | 0.9892 |
| blocked.teacher_forced.auroc | 0.9998 |
| blocked.teacher_forced.f1 | 0.9498 |
| blocked.teacher_forced.n | 5670 |
| blocked.teacher_forced.pos_rate | 0.1028 |
| blocked.teacher_forced.precision | 0.913 |
| blocked.teacher_forced.recall | 0.9897 |
| blocked_auroc | 0.9996 |
| blocked_gate_ok | True |
| critic.auroc_mean | 0.8774 |
| critic.auroc_reverse | 0.9991 |
| critic.auroc_shuffle | 0.9989 |
| critic.auroc_wrong_actions | 0.6343 |
| critic.energy_real | 0.4827 |
| critic.energy_reverse | 0.7336 |
| critic.energy_shuffle | 0.7864 |
| critic.energy_wrong_actions | 0.5148 |
| critic.n_clips | 200 |
| held_out.rollout.improvement_at_h4 | 0.4022 |
| held_out.rollout.n_rollouts | 300 |
| held_out.rollout.n_val_rollouts | 30 |
| held_out.rollout.n_val_windows | 630 |
| held_out.rollout.n_windows | 6300 |
| held_out.rollout.seen_in_training | True |
| held_out.rollout.split | rollout |
| held_out.trained_split | window |
| held_out.window.improvement_at_h4 | 0.3811 |
| held_out.window.n_rollouts | 300 |
| held_out.window.n_val_rollouts | 270 |
| held_out.window.n_val_windows | 630 |
| held_out.window.n_windows | 6300 |
| held_out.window.seen_in_training | True |
| held_out.window.split | window |
| planning.astar_success_rate | 1 |
| planning.backoff_after | 3 |
| planning.backoff_steps | 2 |
| planning.blocked_head.accuracy | 0.9134 |
| planning.blocked_head.auroc | 0.475 |
| planning.blocked_head.f1 | 0 |
| planning.blocked_head.n | 277 |
| planning.blocked_head.pos_rate | 0.08664 |
| planning.blocked_head.precision | 0 |
| planning.blocked_head.recall | 0 |
| planning.cem.blocked_threshold | 0.5 |
| planning.cem.blocked_weight | 2 |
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
| planning.image | [256, 192] |
| planning.localization | deadreckon |
| planning.lookahead_m | 0.9 |
| planning.mean_closest | 0.438 |
| planning.mean_drift_after_reloc_m | 0.05053 |
| planning.mean_drift_before_reloc_m | 0.1151 |
| planning.mean_drift_deg | 0.25 |
| planning.mean_drift_m | 0.07206 |
| planning.mean_final_dist | 0.438 |
| planning.mean_pose_err_1step_m | 0.03237 |
| planning.mean_reloc_shift_m | 0.1107 |
| planning.mean_start_dist | 1.588 |
| planning.metric_goal | True |
| planning.n_goals | 20 |
| planning.reloc.every | 5 |
| planning.reloc.steps | 3 |
| planning.reloc.xy_m | 0.3 |
| planning.reloc.yaw_deg | 15 |
| planning.success_rate | 1 |
| planning.total_backoffs | 7 |
| planning.total_blocked_moves | 52 |
| planning.total_est_blocked | 0 |
| planning.total_relocs | 47 |
| planning.total_replans | 29 |
| planning.waypoints | True |
| planning.yaw_source | command |
| planning_head.astar_success_rate | 1 |
| planning_head.backoff_after | 3 |
| planning_head.backoff_steps | 2 |
| planning_head.blocked_head.accuracy | 0.9401 |
| planning_head.blocked_head.auroc | 0.4444 |
| planning_head.blocked_head.f1 | 0 |
| planning_head.blocked_head.n | 267 |
| planning_head.blocked_head.pos_rate | 0.05618 |
| planning_head.blocked_head.precision | 0 |
| planning_head.blocked_head.recall | 0 |
| planning_head.cem.blocked_threshold | 0.5 |
| planning_head.cem.blocked_weight | 2 |
| planning_head.cem.collision_weight | 4 |
| planning_head.cem.heading_weight | 0.3 |
| planning_head.cem.horizon | 6 |
| planning_head.cem.n_samples | 96 |
| planning_head.cem.pose_anchor | current |
| planning_head.cem.pose_weight | 2 |
| planning_head.clip_len | 16 |
| planning_head.collision_margin_m | 0.1 |
| planning_head.context | 4 |
| planning_head.goal_clip | True |
| planning_head.image | [256, 192] |
| planning_head.localization | deadreckon |
| planning_head.lookahead_m | 0.9 |
| planning_head.mean_closest | 0.4474 |
| planning_head.mean_drift_after_reloc_m | 0.1482 |
| planning_head.mean_drift_before_reloc_m | 0.148 |
| planning_head.mean_drift_deg | 4.275 |
| planning_head.mean_drift_m | 0.1431 |
| planning_head.mean_final_dist | 0.4474 |
| planning_head.mean_pose_err_1step_m | 0.03113 |
| planning_head.mean_reloc_shift_m | 0.1868 |
| planning_head.mean_start_dist | 1.588 |
| planning_head.metric_goal | True |
| planning_head.n_goals | 20 |
| planning_head.reloc.every | 5 |
| planning_head.reloc.steps | 3 |
| planning_head.reloc.xy_m | 0.3 |
| planning_head.reloc.yaw_deg | 15 |
| planning_head.success_rate | 1 |
| planning_head.total_backoffs | 4 |
| planning_head.total_blocked_moves | 35 |
| planning_head.total_est_blocked | 1 |
| planning_head.total_relocs | 43 |
| planning_head.total_replans | 20 |
| planning_head.waypoints | True |
| planning_head.yaw_source | head |
| pose.available | True |
| pose.gate_m | 0.3 |
| pose.gate_ok | True |
| pose.horizon | 6 |
| pose.moved_m | [0.2049, 0.2545, 0.3028, 0.3479, 0.3926, 0.4336] |
| pose.n_val_windows | 630 |
| pose.pos_m | [0.01081, 0.01278, 0.01489, 0.01786, 0.02111, 0.02478] |
| pose.pos_m_at_horizon | 0.02478 |
| pose.yaw_deg | [1.441, 1.622, 1.772, 1.994, 2.26, 2.388] |
| pose.yaw_deg_at_horizon | 2.388 |
| pose_err_deg | 2.388 |
| pose_err_m | 0.02478 |
| pose_gate_ok | True |
| predictor.copy_last | [0.7058, 0.807, 0.8654, 0.8978, 0.8939, 0.8906] |
| predictor.improvement_at_h | [0.3342, 0.3704, 0.3884, 0.3932, 0.3759, 0.3586] |
| predictor.n_windows | 6300 |
| predictor.predictor | [0.4699, 0.5081, 0.5293, 0.5448, 0.5578, 0.5712] |
| protocol.backoff_after | 3 |
| protocol.image | [256, 192] |
| protocol.localization | deadreckon |
| protocol.reloc_every | 5 |
| protocol.yaw_source | command |
| seconds | 1407 |
| success_rate | 1 |
| success_rate_head | 1 |
