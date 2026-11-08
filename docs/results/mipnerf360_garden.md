# world2 eval report — mipnerf360_garden

## recon

| metric | value |
|---|---|
| backend | gsplat |
| complete | True |
| n_gaussians | 800000 |
| n_views | 8 |
| psnr | 25.08 |
| seconds | 1036 |
| ssim | 0.802 |
| steps | 7000 |

## proxy

| metric | value |
|---|---|
| aligned | True |
| floor_area_m2 | 67.34 |
| layout | open |
| mask_agreement | 0.5475 |
| mask_agreement_before | 0.3425 |
| mask_agreement_median | 0.5816 |
| metric_scale | 0.4988 |
| mobility.fixed_overlap | 5 |
| mobility.fixed_thin | 5 |
| mobility.fixed_unsupported | 5 |
| mobility.on_floor | 27 |
| mobility.supported | 1 |
| n_boxes_raw | 85 |
| n_dynamic | 5 |
| n_groups | 115 |
| n_objects | 39 |
| n_views_total | 185 |
| n_views_used | 120 |
| n_walls | 0 |
| per_object_iou.0 | 0.457 |
| per_object_iou.1 | 0.582 |
| per_object_iou.2 | 0.374 |
| per_object_iou.3 | 0.439 |
| per_object_iou.4 | 0.519 |
| per_object_iou.5 | 0.144 |
| per_object_iou.6 | 0.703 |
| per_object_iou.7 | 0.211 |
| per_object_iou.8 | 0.735 |
| per_object_iou.9 | 0.65 |
| per_object_iou.10 | 0.546 |
| per_object_iou.11 | 0.376 |
| per_object_iou.12 | 0.436 |
| per_object_iou.13 | 0.674 |
| per_object_iou.14 | 0.741 |
| per_object_iou.15 | 0.589 |
| per_object_iou.16 | 0.574 |
| per_object_iou.17 | 0.514 |
| per_object_iou.18 | 0.682 |
| per_object_iou.19 | 0.595 |
| per_object_iou.20 | 0.269 |
| per_object_iou.21 | 0.496 |
| per_object_iou.22 | 0.618 |
| per_object_iou.23 | 0.594 |
| per_object_iou.24 | 0.497 |
| per_object_iou.25 | 0.697 |
| per_object_iou.26 | 0.583 |
| per_object_iou.27 | 0.594 |
| per_object_iou.28 | 0.502 |
| per_object_iou.29 | 0.715 |
| per_object_iou.30 | 0.742 |
| per_object_iou.31 | 0.793 |
| per_object_iou.32 | 0.638 |
| per_object_iou.33 | 0.768 |
| per_object_iou.34 | 0.13 |
| per_object_iou.35 | 0.469 |
| per_object_iou.36 | 0.706 |
| per_object_iou.37 | 0.582 |
| per_object_iou.38 | 0.416 |
| pruned.absorbed | 14 |
| pruned.architecture | 0 |
| pruned.outside | 32 |
| pruned.tiny | 0 |
| pruned.wall_fixture | 0 |
| refined | 39 |
| room_bounds | [-6.16, 4.64, -3.03, 4.97] |
| seconds | 774.7 |
| sim_sanity.deterministic | True |
| sim_sanity.max_penetration | 1.331e-05 |
| sim_sanity.max_speed | 7.792e-11 |
| sim_sanity.moved.26 | 1.331e-05 |
| sim_sanity.moved.27 | 1.331e-05 |
| sim_sanity.moved.30 | 1.331e-05 |
| sim_sanity.moved.34 | 1.331e-05 |
| sim_sanity.moved.37 | 1.654e-06 |
| sim_sanity.n_dynamic | 5 |
| sim_sanity.ok | True |
| timings.align_s | 0.7 |
| timings.lift_s | 42.8 |
| timings.refine_s | 153.1 |
| timings.segment_s | 233 |

## rollouts

| metric | value |
|---|---|
| actions.full_speed_frac | 0.2263 |
| actions.mean_abs_omega | 0.2804 |
| actions.mean_speed | 0.4765 |
| actions.n_frames | 12000 |
| actions.n_rollouts | 200 |
| actions.policies.astar | 65 |
| actions.policies.walk | 135 |
| actions.reverse_frac | 0.03642 |
| actions.speed_hist | [0, 0.0364, 0.2562, 0.0027, 0.205, 0.1924, 0.081, 0.2263] |
| actions.stopped_frac | 0.02858 |
| actions.turning_frac | 0.4242 |
| complete | True |
| n_gpus | 2 |
| n_rollouts | 200 |
| requested | 200 |
| seconds | 805.2 |
| shard_exit_codes | [0, 0] |
| sim_sanity.deterministic | True |
| sim_sanity.max_penetration | 1.331e-05 |
| sim_sanity.max_speed | 7.792e-11 |
| sim_sanity.moved.26 | 1.331e-05 |
| sim_sanity.moved.27 | 1.331e-05 |
| sim_sanity.moved.30 | 1.331e-05 |
| sim_sanity.moved.34 | 1.331e-05 |
| sim_sanity.moved.37 | 1.654e-06 |
| sim_sanity.n_dynamic | 5 |
| sim_sanity.ok | True |

## jepa_features

| metric | value |
|---|---|
| complete | True |
| finite | True |
| latent_dim | 1024 |
| n_gpus | 2 |
| n_rollouts | 200 |
| requested | 200 |
| seconds | 247.7 |
| shard0.complete | True |
| shard0.encoded | 100 |
| shard0.encoder | HfVjepa2Encoder |
| shard0.latent_dim | 1024 |
| shard0.n_nonfinite | 0 |
| shard0.n_rollouts | 100 |
| shard0.n_shards | 2 |
| shard0.requested | 100 |
| shard0.s_per_rollout | 1.089 |
| shard0.shard | 0 |
| shard1.complete | True |
| shard1.encoded | 100 |
| shard1.encoder | HfVjepa2Encoder |
| shard1.latent_dim | 1024 |
| shard1.n_nonfinite | 0 |
| shard1.n_rollouts | 100 |
| shard1.n_shards | 2 |
| shard1.requested | 100 |
| shard1.s_per_rollout | 1.079 |
| shard1.shard | 1 |
| shard_exit_codes | [0, 0] |

## jepa_train

| metric | value |
|---|---|
| complete | True |
| horizon.copy_last | [0.7003, 0.7813, 0.821, 0.8498, 0.8477, 0.8406] |
| horizon.improvement_at_h | [0.4158, 0.4248, 0.4345, 0.4438, 0.4316, 0.4118] |
| horizon.predictor | [0.4091, 0.4494, 0.4642, 0.4726, 0.4818, 0.4944] |
| improvement_at_h4 | 0.4438 |
| n_val_windows | 420 |
| n_windows | 4200 |
| pose.available | True |
| pose.moved_m | [0.2607, 0.3269, 0.3922, 0.4577, 0.5215, 0.582] |
| pose.pos_m | [0.0135, 0.01491, 0.01692, 0.01903, 0.02142, 0.02784] |
| pose.pos_m_at_horizon | 0.02784 |
| pose.yaw_deg | [0.9397, 0.9706, 0.9474, 1.097, 1.263, 1.356] |
| pose.yaw_deg_at_horizon | 1.356 |
| pose_err_deg | 1.356 |
| pose_err_m | 0.02784 |
| seconds | 4053 |
| steps | 16000 |

## jepa_plan_eval

| metric | value |
|---|---|
| auroc_mean | 0.9028 |
| blocked.available | False |
| blocked.gate_ok | False |
| blocked.reason | predictor has no blocked head |
| blocked_gate_ok | False |
| critic.auroc_mean | 0.9028 |
| critic.auroc_reverse | 1 |
| critic.auroc_shuffle | 0.9992 |
| critic.auroc_wrong_actions | 0.709 |
| critic.energy_real | 0.4197 |
| critic.energy_reverse | 0.7303 |
| critic.energy_shuffle | 0.745 |
| critic.energy_wrong_actions | 0.4643 |
| critic.n_clips | 200 |
| planning.astar_success_rate | 1 |
| planning.backoff_after | 3 |
| planning.backoff_steps | 2 |
| planning.blocked_head.available | False |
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
| planning.localization | deadreckon |
| planning.lookahead_m | 0.9 |
| planning.mean_closest | 0.54 |
| planning.mean_drift_m | 0.1616 |
| planning.mean_final_dist | 0.541 |
| planning.mean_pose_err_1step_m | 0.03151 |
| planning.mean_start_dist | 2.314 |
| planning.metric_goal | True |
| planning.n_goals | 20 |
| planning.success_rate | 0.95 |
| planning.total_backoffs | 6 |
| planning.total_blocked_moves | 40 |
| planning.total_est_blocked | 0 |
| planning.total_replans | 24 |
| planning.waypoints | True |
| planning.yaw_source | command |
| planning_gt.astar_success_rate | 1 |
| planning_gt.backoff_after | 3 |
| planning_gt.backoff_steps | 2 |
| planning_gt.blocked_head.available | False |
| planning_gt.cem.blocked_threshold | 0.5 |
| planning_gt.cem.blocked_weight | 2 |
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
| planning_gt.mean_closest | 0.4542 |
| planning_gt.mean_drift_m | 0 |
| planning_gt.mean_final_dist | 0.4542 |
| planning_gt.mean_pose_err_1step_m | 0.03075 |
| planning_gt.mean_start_dist | 2.314 |
| planning_gt.metric_goal | True |
| planning_gt.n_goals | 20 |
| planning_gt.success_rate | 1 |
| planning_gt.total_backoffs | 0 |
| planning_gt.total_blocked_moves | 0 |
| planning_gt.total_est_blocked | 0 |
| planning_gt.total_replans | 0 |
| planning_gt.waypoints | True |
| planning_gt.yaw_source | command |
| pose.available | True |
| pose.gate_m | 0.3 |
| pose.gate_ok | True |
| pose.horizon | 6 |
| pose.moved_m | [0.2607, 0.3269, 0.3922, 0.4577, 0.5215, 0.582] |
| pose.n_val_windows | 420 |
| pose.pos_m | [0.0135, 0.01491, 0.01692, 0.01903, 0.02142, 0.02784] |
| pose.pos_m_at_horizon | 0.02784 |
| pose.yaw_deg | [0.9397, 0.9706, 0.9474, 1.097, 1.263, 1.356] |
| pose.yaw_deg_at_horizon | 1.356 |
| pose_err_deg | 1.356 |
| pose_err_m | 0.02784 |
| pose_gate_ok | True |
| predictor.copy_last | [0.6955, 0.7795, 0.823, 0.8511, 0.839, 0.8339] |
| predictor.improvement_at_h | [0.4257, 0.438, 0.4525, 0.4582, 0.439, 0.4234] |
| predictor.n_windows | 4200 |
| predictor.predictor | [0.3995, 0.4381, 0.4506, 0.4611, 0.4707, 0.4808] |
| seconds | 1561 |
| success_rate | 0.95 |
| success_rate_gt | 1 |
