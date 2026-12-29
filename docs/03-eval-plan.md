# 03 — Evaluation plan and results

- **Status:** The gates are accepted. The three benchmark reports use clean commit `d71781d61a6c` and have no binding gate at `pending` or `fail`. The owner approved their shared SimRoom silhouette review on 2026-12-29 (ADR-051). The retained phone report predates ADR-043. The owner approved the three original PLY files. The new phone PLY remains pending.
- **Last updated:** 2026-12-29 (SimRoom silhouette approved by the owner, benchmark reports made again), 2026-12-28 (§4.8: what the split by band can show on the original `living_room` proxy, measured), 2026-12-28 (§4.8: the drive breakdown reads one finished run, `world2.drive-breakdown/2`, says how far the run is checked, and describes where episodes drove, not whether added floor carried the plan), 2026-12-21 (S6 synthetic report), 2026-12-20 (benchmark reports on main, S6 synthetic geometry, hold-out and masks), 2026-12-19 (Garden restart and throughput, SimRoom direct silhouette check), 2026-12-18 (floor, names, goal sampling, r1218, real-photo localization and route guidance), 2026-12-17 (paired room drives, locality replay, phone diagnostics and full S4 run r1217), 2026-12-16 (installation and pilot criteria in §1.1, accepted by ADR-054), 2026-12-15 (separate phone comparison in §4.8), 2026-12-14 (original PLYs, direct silhouettes, M5 split and one-room verification), 2026-12-12 (Status, after the merges of PR #13 to #17: the acceptance reports of room, garden and simroom regenerated at `f977b87` with the record for that commit, now with the logged `M2.settle_displacement`; §4.8: the stored room and garden reports carry that row; §4.8: ADR-048 C3 B built, not run: `coverage_min_frac` 0.005 for `living_room` in `rollouts` and `jepa_plan_eval`, why, its price and its rollback, and how to read the run with the drive breakdown; §4.8, after review: the render check's hole result restated (inconclusive for B and C2, 6 % of C2's frames over 5 % see-through), and the drive breakdown checks a run's `replay_inputs` record, which `jepa_plan_eval` now writes, and otherwise says what it did not verify; §4.8: the CPU check for ADR-048 C3 E sampled 2 of 20 goals, so option B is next); 2026-12-11 (§2 and §4.8: a logged gate `M2.settle_displacement` on the largest settle displacement, ADR-048 C4 B; §2 and §4.8: `S4.real_reloc_position` is judged only when its rendered control meets the limit, else `pending`, ADR-048 C2 B; §2 and §4.8: `S4.gpu_hours` is pending when the report's declared chain differs from the evidence map's, ADR-046 built by ADR-048; Related and §4.8: ADR-044 part C ruled by the owner, ADR-048, accepted; Status, after PR #9: the acceptance reports of room, garden and simroom regenerated at `9ca062d` with the record for that commit; §2 `M4.planning`: a value read under a gate exception is held to the same count of completed goals, as ADR-045 holds one for `S4.gpu_hours` to a complete sum; Related and §4.8: ADR-044 part C written up for the owner's ruling as ADR-047, proposed); 2026-12-10 (Status, after PR #7: the acceptance reports of room, garden and simroom regenerated at `9b66c11` with the record for that commit; after PR #5: the same at `91d6b75`, and living_room on `main` via PR #5); 2026-12-09 (§2 and §4.8: `S4.gpu_hours` is judged only on a complete sum, else `pending`, ADR-045; Related and §4.8: ADR-044 B1 to B4 accepted by ADR-045, part C open; the stored `living_room` reports are unchanged); 2026-12-07 (§2: `M4.planning` is judged on 20 completed goals, else `pending`, ADR-043; §4.8: the planning and re-localisation readings after ADR-041 and ADR-043; the stored `living_room` reports are unchanged; Related and §4.8: ADR-044 in place of ADR-042); 2026-12-05 (§4.8: where the planning diagnosis is kept); 2026-12-04 (living_room: the state sentence, the rows of §4.2 to §4.5 and §4.8)
- **Related:** `configs/gates.yaml` (gate register, IDs in §2), `docs/04-roadmap-and-risks.md`, `docs/02-kaggle-orchestration.md`, `docs/results/README.md`, `src/world2/eval/`, `docs/05-prd.md` (requirements; definition of done per release in §8; proposed, ADR-021 and ADR-022; releases accepted, ADR-052 to ADR-054), `docs/specs/S1-audited-baseline.md` (gate register, acceptance report and the two gates that fail as written; proposed), `memory/DECISIONS.md` (ADR-023 and ADR-024: the two accepted gate exceptions, §2), `docs/specs/S3-object-edit.md` (the four logged S3 gates, §2 and §4.7; ADR-029, proposed), `docs/specs/S2-blocked-motion.md` (the logged gate `M4.blocked_motion`, §2 and §4.5.1; ADR-035, proposed), `docs/specs/S4-phone-capture.md` (the five logged S4 gates, §2 and S4 §6.5; ADR-021, proposed; the S4 thresholds as measured on `living_room`, §4.8; ADR-041, accepted measurement record; ADR-044, the contract changes, in place of ADR-042: its B1 to B4 accepted by ADR-045 on 2026-12-09, its part C written up as ADR-047 (proposed) and ruled by the owner on 2026-12-11, ADR-048 (accepted); ADR-045, accepted: `S4.gpu_hours` is judged only on a complete sum; ADR-043, accepted: `M4.planning` needs 20 completed goals, strict report JSON, the re-localisation resume key)

## Acceptance audit (2026-11-09, in progress)

The [audit](runbooks/validation-first.md) tracks the evidence behind each gate.
SimRoom recovery requires matching class as well as IoU. Geometry-only matches
are reported separately. The archived CPU run recovered 7/8 objects (87.5%).
The [19 December run](results/simroom.md) recovered 8/8. Both pass the unchanged
80% gate. COLMAP on an independent textured ray-cast SimRoom
reference registers 52/52 views with median error 0.000984 m / 0.0167° after Sim(3)
alignment, passing the pose limits. The 96×72 splat smoke capture registers no views;
the camera evidence in `out/validation/synthetic-acceptance.json` comes from the
independent fixture. The full SimRoom map reads recovery from
[`proxy.after.recovered_frac`](results/simroom.surfaces-comparison.json).
Its review hash identifies the same program as the saved silhouette comparison.
Historical room holdouts contain training
rollouts. Historical A* success is reachability by construction, not executed
navigation. New reports disclose these distinctions; old result artifacts remain
unchanged. The locked environment passes Ruff, mypy and 153 CPU tests. CPU
reconstruction resume matches uninterrupted training; controlled GPU results are recorded below.
The clean room GPU run completed 16,000 steps on 2026-11-10. Downloaded checkpoint
and metrics agree on 270/30 disjoint rollout identities and training-frame normalization.
Held-out h=4 error improves 35.01% over copy-last; h=6 position error is 0.0652 m;
offline blocked AUROC is 0.9614. These pass their respective thresholds. Clean evaluation
`world2-jepa-plan-eval-mipnerf360-room-clean-1111` v1 verifies the feature fingerprint
and independent rollout holdout. Planning reaches 20/20 goals versus executed A* 16/20;
no-relocalisation reaches 19/20, learned-heading and true-pose ablations each 20/20.
Critic mean AUROC is 0.8833, but its 200 clips include training rollouts and wrong-action
AUROC is only 0.6511. Closed-loop blocked AUROC is 0.4652 with zero recall (5 positives
in 278 scored predictions); offline success does not establish navigation reliability.
Follow-up validation v1 scores exactly 30 checkpoint-held-out clips: independent critic
AUROC 0.8578 passes (wrong actions 0.5844). Dense depth fails in 12/20 views at 0.03 m
spacing (per-view median up to 0.0236 m); GPU resume reaches the correct 7,000 steps but
PSNR differs by 0.1535 dB, above 0.1 dB. Training already diverges before interruption;
the shared-checkpoint diagnostic now shows exact state restoration and differences of
0.0108/0.0746 dB (<0.1). Default smoothing still fails depth in 4/20 views at 0.015 m spacing. The controlled
GPU comparison passes 20/20 views at 0.03 m spacing with eps2d=0.05 (worst median
0.01745 m); all 80 saved case/view arrays independently reproduce the reported results.
This is an opt-in dense synthetic profile, not a real-scene quality claim. Original
failures are retained. Throughput v1 verifies 1,000 × 64 rendered frames in 2,856.84 s
including 60.46 s bootstrap on two T4s (1.587 allocated GPU-hours), below the four-hour
limit. Audit, stage metrics and kernel log agree; per-frame media were not decoded locally. Full protocol,
timing and provenance checks are in the validation runbook.

Step 2 garden paired evaluation (2026-11-13) measures 20/20 with re-localisation versus
19/20 without, mean drift 0.0666 versus 0.1616 m, and 4 versus 40 blocked moves.
Goal 2 is recovered, none regress, and executed A* reaches20/20 in both arms. The
legacy window-split checkpoint has no blocked head; this is a localisation comparison,
not independent predictor validation. See `docs/runbooks/scene-reliability.md`.

## 1. Principles

- Every stage emits `metrics.json`; `world2 eval` folds them into `eval/report.{json,md}` from
  one Kaggle push. Numbers in this document come only from those files (no hand-typed results).
- Synthetic SimRoom has ground truth for everything (cameras, boxes, poses), so it carries the
  hard gates; real scenes carry the sanity gates.
- Thresholds marked `[estimate]` are first guesses for a T4 budget; revise them after the first run
  and record the change in `memory/DECISIONS.md`.

### 1.1 Installation and pilot evidence (ADR-052 to ADR-054)

Apply [PRD §8](05-prd.md#8-definition-of-done) and the [closure plan](04-roadmap-and-risks.md#what-happens-next).
These rules, accepted by ADR-054, leave §2, thresholds and recorded reports unchanged. Neither S6 nor
S6b has field results. Freeze measurement protocols before evaluating acceptance data.

The [S6 synthetic T4 check](results/s6-sprint2.md) used supplied poses. Hold out a
panorama with all its views, then report the valid pixel and SSIM centre counts on
each scored view under [S6 §§6.5–6.6](specs/S6-360-footage.md#65-keeping-the-operator-out).
The 12-step control tests invariance to excluded pixels. It supplies no M1 quality result.

[S6 geometry](specs/S6-360-footage.md#64-poses) now counts translated, track-supported
source panoramas in one model. The [private CPU rehearsal](results/s6-sprint3.md)
recovered all eight positions in both runs. The revised run measured the withheld
metre at 1.000064 m. Two of 28 observation pairs had insufficient parallax.
Fit scale from measured height, withhold tape until evaluation and retain both a true
miss and missing evidence separately. Check every opening and actual simulated route
under [§6.8](specs/S6-360-footage.md#68-the-run-and-its-gates). ADR-068, ADR-069 and
ADR-071 define the synthetic checks. Field acceptance and the existing flat results
are unchanged.

For [S6 installation review](runbooks/kaggle-run.md#s6-installation-report), use
the generated aggregate from the completed nine-stage chain (ADR-072). Count all
sampled panoramas, report the held-out and actually scored subsets separately and
check both pixel counts against the masks. The fixture exercises report generation
with a known reference and planted stage scores. A missing duration keeps the
GPU-hour sum pending. A measured miss stays visible even if another check is
pending. M1–M4 still require their own evidence under the existing register.

| Evidence | Comparison | Interpretation |
|---|---|---|
| v1.0 [S4](specs/S4-phone-capture.md) | Keep the archived flat control, re-score and f1214 candidate separate (§4.8). | S6 cannot replace S4. The S4 scale row stays logged for v1.1. Results relying on C3 B are credited under the ADR-054 exception and must name it. |
| v1.0 [FR-E8](specs/S3-object-edit.md#55-metrics) | Execute A* on identical start/goal pairs before and after an edit. Report goals reached, path changes and refusals over all requests. | Report only, no performance gate. The [door-width study](results/door-width.md) preceded the [room comparison](results/mipnerf360_room.edit-comparison.md) (ADR-054). Locality missed at 37.81 dB against 40 dB `[estimate]`. The impossible-edit critic was negative at AUROC 0.573. |
| v1.0 [S6](specs/S6-360-footage.md) | One measured zone internally for the project owner. Count unique panoramas solved in one model over all sampled before filtering. Record rejections, directions, masks and held-out pixel counts. Verify M1–M4 independently. | The living-room walk needs authorization, camera height and an independent length. Shared source frames across splits, missing groups or missing masks invalidate scoring. Rehearsal cannot close S6. |
| v1.0 FR-H9 and v1.1 FR-F4 | Scale by camera height. Triangulate a withheld taped length from translated centres for the installation, then each own-place scene (S4 §6.6). Separately check each clearance opening under [S6 §6.8](specs/S6-360-footage.md#68-the-run-and-its-gates). | Missing units, tape or parallax leaves scale pending. Report misses against 10 % `[estimate]`. Under Q11, withhold simulated clearance for unresolved uncertainty or error above the proposed 2 cm `[estimate]`. The limit has no derivation yet. A* blocked the exact 0.82 m synthetic door. |
| v1.1 [S6b](specs/S6b-phone-at-scale.md) setup | At a different [small site](05-prd.md#proposed-zone-definitions), verify a full phone-only build, independent scale, private handoff and real-scene reports. | A second device cannot meet FR-F5. Count each 360° fallback. A second room and viewer variants remain on hold pending the independent object 20 check and owner decision. |
| v1.1 S6b checks and FR-E6 | Test same-device and cross-device attempts on both baseline types. Independently label unchanged, moved and hidden targets. Test stale writes and rollback. Compare A* with latent planning on edits using the frozen original predictor. | Weak alignment, occlusion or missing reference leaves the change unresolved. Preserve the approved parent. |

S6 could produce up to 1,440 cut views `[estimate]` against 610 input frames and 3.0707 h
for the [phone chain](runbooks/living-room-verification.md#9-work-completed-and-time-used).
[Two planning scenarios](results/s6-sprint3.md#compute-and-next-decision)
give 3.17 h or 6.42 h for the six common stages at full view count. Keep ≤ 6 GPU-hours
`[estimate]` provisional until a field rehearsal. An increase needs an ADR.

After rehearsal and before the full S6 run, an optional, separately authorized small
comparison can test the 360°-first assumption. In v1.1 compare full installations on
one unchanged layout. Alternate capture order, solve cameras separately and use common
boundaries and withheld references. Record estimates before revealing references. Report
opening errors in cm, missing area in m², time by stage, retakes and cost. This comparison
cannot satisfy the second-site requirement.

For repeat checks, freeze groups, sampling, windows, references and limits before use.
Count every assignment, retry, fallback visit and cost in a private [S6b §6 ledger](specs/S6b-phone-at-scale.md#6-does-this-scale).
Record a decision even for a complete negative pilot. Missing evidence, an undefined
comparison, false clearance, unauthorized promotion or failed rollback blocks exit.
Expansion requires agreed quality, completion, timing and evidence limits plus lower
operator visits per assignment and cost per verified outcome against matched 360° surveys.

## 2. Gates per milestone

| ID | M | Metric | Gate | Measured by |
|---|---|---|---|---|
| `M0.smoke_ok`<br>`M0.smoke_minutes`<br>`M0.check_green` | M0 | smoke report | gsplat / SAM 2 / V-JEPA 2 / MuJoCo-EGL / pycolmap all OK with timings and peak memory in < 10 min; `make check` green locally and on CI (3.11 + 3.13) | smoke `metrics.json` (kernel `world2-smoke-simroom`); `out/validation/check-record.json` (`make check-record`: local `make check` + CI run of the commit) |
| `M1.psnr`<br>`M1.ssim`<br>`M1.ply_opens` | M1 | novel-view quality (held-out every 8th view) | PSNR ≥ 24, SSIM ≥ 0.80 `[estimate]` on Mip-NeRF 360 `room` at 7k iterations; `splats.ply` opens in SuperSplat | `recon/metrics.json` |
| `M1.colmap_position`<br>`M1.colmap_rotation` | M1 | COLMAP accuracy on SimRoom renders | pose error < 2 cm translation / 1° rotation after Sim(3) alignment to GT | `eval.recon_metrics.pose_error` |
| `M1.resume_steps`<br>`M1.resume_psnr` | M1 | resumability | kill at 2k steps, re-run, identical final step count and PSNR within 0.1 dB | `recon` resume test |
| `M2.simroom_recovery` | M2 | SimRoom object recovery | ≥ 80 % of GT objects recovered with 3D IoU ≥ 0.5 | `eval.proxy_metrics` |
| `M2.named_objects`<br>`M2.mask_iou` | M2 | real-scene proxy | ≥ 6 named objects and median fitted mask IoU ≥ 0.5 across objects after averaging valid views per object — **passed on mipnerf360_room (24 named of 67 by the CLIP pass, ADR-015; IoU 0.53) and mipnerf360_garden (28 named of 39, 12 of them wrong — see §4.3; IoU 0.58)** | `proxy/metrics.json`, `name_objects/metrics.json` |
| `M2.mjcf_settles` | M2 | program → MJCF | `scene.xml` loads; `settle()` ends with all dynamic objects at rest | `eval.sim_sanity` |
| `M2.settle_displacement` | M2 | settle displacement (logged, not binding) | the largest distance a dynamic object's centre moves during `settle()` ≤ 0.05 m `[estimate]` (ADR-048, C4 B); rotation is not read, so a box that tips over in place passes; a scene with no dynamic object selects no value and reads pending; logged only until an ADR | `eval.sim_sanity` (`moved`: each dynamic object's distance; the gate reads the largest) |
| `M3.determinism` | M3 | determinism | same seed → byte-identical `rollout.npz` | `eval.sim_sanity` (`deterministic`: two settles end in the same MuJoCo state hash); `tests/test_sim_rollout_render.py` |
| `M3.penetration` | M3 | contacts | max penetration ≤ 2 cm after a 2 s settle (MuJoCo soft contacts under stacked boxes); velocities ≈ 0 | `eval.sim_sanity` |
| `M3.silhouette_alignment`<br>`M3.depth_alignment` | M3 | render alignment | object silhouettes in `seg.npz` match the proxy render; depth consistent with rasterized depth (median abs diff < 2 cm on SimRoom) | `eval.video_metrics` |
| `M3.throughput` | M3 | throughput | 1000 rollouts × 64 frames rendered within the 4 GPU-h budget | kernel log and [Garden audit](results/mipnerf360_garden.throughput.json) |
| `M4.latent_gain` | M4 | latent prediction | error at horizon 4 beats the copy-last baseline by ≥ 30 % | `jepa/metrics.json` |
| `M4.pose_error` | M4 | pose head | held-out position error of the predictor's pose head at the planning horizon < 0.3 m (prerequisite for the metric planning objective; planning still runs when it fails) | `jepa/plan_eval.json` |
| `M4.planning` | M4 | planning | Reach within 0.5 m on ≥ 50 % of 20 goals. Use **dead reckoning** with the start pose, commanded heading and pose head's translation (ADR-014), plus route guidance on the living room (ADR-060). Report the true-pose ablation and executed A* separately. Below 20 completed drives (`planning.n_goals`) the gate stays pending. Zero is unmeasurable. Apply the same count to a gate exception on its own evidence file. | `jepa/plan_eval.json` |
| `M4.critic_auroc` | M4 | critic | AUROC ≥ 0.8 separating real rollouts from corrupted ones (shuffled frames, teleported objects) | `jepa/metrics.json` |
| `M4.blocked_auroc` | M4 | blocked-step head (logged, not binding) | held-out AUROC ≥ 0.8 separating blocked from free steps; logged only, planning runs anyway (ADR-013) | `jepa/metrics.json` |
| `M4.blocked_motion` | M4 | blocked motion in closed loop (logged, not binding) | the S2 decision closes the step (`closed` true): the head is kept or retired by the S2 §6.6 rule on evaluation episodes; `false` (step open, probe measured) fails; `null` (probe pending or an input missing) and a missing decision file read pending; logged only until the owner accepts ADR-035 | `blocked-decision.json` (`closed`) |
| `M5.probe_memory`<br>`M5.probe_step_time` | M5 | refiner probe | peak memory < 14 GB and < 8 s/step at 16×256×256 fp16, else abandon — **passed on mipnerf360_room (3.30 GB, 1.07 s/step at 17×256×256; §4.6)** | `refiner_probe/probe.json` |
| `M5.lpips` | M5 | refiner quality | LPIPS(refined, splat target) < LPIPS(proxy, target) on held-out camera paths — **passed on mipnerf360_room twice: v1 0.313 vs 0.787 (12 / 12 clips), v2 recipe 0.364 vs 0.792 on 30 held-out rollouts (30 / 30; §4.6)** | `refiner_eval/metrics.json` |
| `M6.report_regenerated` | M6 | reproducibility | `eval/report.md` regenerated from scratch by one `make kaggle-push STAGE=eval` — **historical, as of 2026-11-09 (the current reading is in `docs/results/<scene>.acceptance.json`): passed 2026-11-09: `world2-eval-mipnerf360-room-final` v1 found all 9 stages of the final chain (62 s, CPU), `world2-eval-mipnerf360-garden-final` v1 all 7; the pages in `docs/results/` are those reports re-rendered with `world2 report --json`** | eval kernel log, `eval/report.json` (`sources` lists kernel, version and commit per stage); the register reads the distinct stage statuses and accepts `done` and `partial` (a budget exit, docs/02) |
| `S3.source_unchanged` | S3 | object edit: source untouched (not binding until an ADR) | the upstream program and splat hashes are equal before and after the edit run (FR-E1); logged, not binding until an ADR confirms it | edit `metrics.json` `edits.demo.gates.source_unchanged` (the edit stage index entry of the edit named `demo`; never the top-level `gates`, a copy of the last edit run) |
| `S3.locality_psnr` | S3 | object edit: locality (not binding until an ADR) | locality PSNR between before and after `orbit` renders outside the edited objects' dilated masks: minimum over views ≥ 40 dB `[estimate]` (FR-E3); logged, not binding until an ADR confirms it | edit `metrics.json` `edits.demo.gates.locality_psnr_min_db` |
| `S3.settle_penetration` | S3 | object edit: settle (not binding until an ADR) | a possible edit settles with max penetration ≤ 2 cm after `World.settle(2.0)` (FR-E4); logged, not binding until an ADR confirms it | edit `metrics.json` `edits.demo.gates.settle_penetration_m` (null when no settle ran or the edit is not possible: pending, never pass) |
| `S3.determinism` | S3 | object edit: determinism (not binding until an ADR) | the edited world's `drive/after/rollout.npz` hash equals a second in-process run (FR-E4); logged, not binding until an ADR confirms it | edit `metrics.json` `edits.demo.gates.determinism` |
| `S4.registered_frac` | S4 | phone capture: registration (not binding until an ADR) | share of ingested frames registered in the largest model ≥ 0.9 `[estimate]` (S4-R4); logged, not binding until an ADR confirms it | capture `manifest.json` `metrics.registered_frac` (evidence source `capture_manifest`; S4 §6.4) |
| `S4.real_reloc_position` | S4 | phone capture: real-photo re-localisation, position (not binding until an ADR) | median planar position error ≤ 10 cm `[estimate]` (S4-R7), judged only when the rendered control of the same file meets the same limit, else `pending` ("control misses the limit"; `control_key`, ADR-048); logged, not binding until an ADR confirms it | `artifacts/reloc_real/<scene>/real-reloc.json` `median_position_m`, control `arms.control_rendered.median_position_m` (evidence source `real_reloc`; S4 §6.7) |
| `S4.real_reloc_rotation` | S4 | phone capture: real-photo re-localisation, yaw (not binding until an ADR) | median yaw error ≤ 5° `[estimate]` (S4-R7); logged, not binding until an ADR confirms it | `artifacts/reloc_real/<scene>/real-reloc.json` `median_rotation_deg` (evidence source `real_reloc`; S4 §6.7) |
| `S4.scale_error` | S4 | phone capture: scale (not binding until an ADR) | scale error against one taped length ≤ 10 % `[estimate]` (S4-R10, v1.1); logged, not binding until an ADR confirms it | evidence source `scale_check`, key `scale_error` (S4 §6.6) |
| `S4.gpu_hours` | S4 | phone capture: GPU time of the chain (not binding until an ADR) | summed T4 hours of the scene's chain ≤ 6 GPU-h `[estimate]` (S4-R8): stage time inside the kernel from the stage manifests, not Kaggle's billed quota; judged only on a complete sum (ADR-045): a declared stage with an accelerator whose manifest is not found is pending, never pass or fail, and so is a report without a declared chain; pending too when the chain the report declares differs from the evidence map's `stages` (ADR-046, built by ADR-048); logged, not binding until an ADR confirms it | `eval/report.json` `gpu_hours.total` (the sum of `metrics.seconds` / 3600 over the accelerator stages; a stage without a manifest is listed under `gpu_hours.not_found`, not counted), judged only when `gpu_hours.missing` is an empty list (`missing_key`; for a report older than that key the acceptance step splits `gpu_hours.not_found` by the evidence map's `stages`) and, when the report holds `gpu_hours.chain`, that chain names the map's `stages` as a set (`chain_key`) |

The `ID` column names the entries of the gate register `configs/gates.yaml` (one per separately
checkable condition; `docs/specs/S1-audited-baseline.md` §5.1). `tests/test_gates.py` fails when
the column and the register differ.

### Accepted exceptions (2026-11-14)

Two gates failed as written on the original room audit. The owner accepted an exception for each on 2026-11-14.
The thresholds above do not change. What changes is the protocol the measurement is taken under.
The result under the default protocol stays in the report beside it
(`docs/specs/S1-audited-baseline.md` §6). Both are registered in `configs/gate_exceptions.yaml`;
the State column uses the [room](results/mipnerf360_room.acceptance.json) and
[Garden](results/mipnerf360_garden.acceptance.json) reports. All three S1 reports
use the depth measurement on the reference scene `simroom`.

| Gate | As written | Accepted protocol | State |
|---|---|---|---|
| M1 resumability | Two independent runs differ by 0.1535 dB, above 0.1 dB | **Shared-prefix protocol (ADR-023):** continue one run, and restart twice from a byte-identical step-2,000 checkpoint with exact restoration of optimizer, schedule, strategy and random-number state. Same final step count; every pairwise PSNR difference ≤ 0.1 dB. The independent-run difference is reported as the noise floor and is not gated | Status **`exception`** on mipnerf360_room. Exception value: 0.0746 dB, the largest of the three shared-prefix differences (0.0108, 0.0746 and 0.0639 dB at step 7,000; `out/validation/gpu-diagnostic-audit.json`, kernel `shengruan/world2-validation-diagnose-room-1111`). Default value beside it: 0.1535 dB (`recon_resume`, kernel `shengruan/world2-validation-room-1111`), which still fails 0.1 dB. `M1.resume_steps` passes. [Garden](results/mipnerf360_garden.verification.md) passes both gates directly. All runs finished at step 7,000. The independent gap was 0.05946 dB and the largest shared gap was 0.03992 dB. |
| M3 render alignment (depth) | With the default smoothing (0.3) at 0.03 m proxy spacing, 8 of 20 views pass; worst per-view median 2.36 cm | **Dense profile (ADR-024):** the committed file `configs/validation/synthetic-dense.yaml` (0.03 m spacing, `renderer_eps2d: 0.05`, the 20 recorded views), read with no command-line override. Median absolute difference < 2 cm on every view. Renderer defaults stay at 0.3 (ADR-019) | Status **`exception`** (reference scene simroom). Exception value: worst per-view median 1.745 cm (0.017452 m), 20 of 20 views, from one run of the committed profile `configs/validation/synthetic-dense.yaml` with no override: kernel `shengruan/world2-synthetic-dense-alignment-simroom` v1, `world2-src` v58 at commit 70f0b10, Tesla T4 (evidence `metrics.json`, key `dense.worst_view_median_m`; profile hash recorded in the report). Default value beside it: 2.362 cm (0.023625 m), 8 of 20 views (key `default.worst_view_median_m`), which still fails 2 cm. The earlier override measurement (`out/validation/depth-filter-audit.json`) is history |

The [Garden throughput job](results/mipnerf360_garden.verification.md#throughput) rendered
1,000 fresh rollouts of 64 frames on the original proxy v2. The timer included setup,
simulation, export and inspection. Two T4s allocated for 2,528.84 seconds used **1.40491
GPU-hours** against the 4 GPU-hour limit. The original 200 training rollouts remain separate.

Known limit that follows from ADR-024: the depth channel of real-scene rollouts is outside this
gate. Proxy objects are rendered at the scene's own spacing with smoothing 0.3, so depth at object
edges can be off by more than 2 cm. RGB and segmentation are not affected. Per-asset smoothing,
which would let the gate pass on defaults, is retrospective item RT-1 (`docs/05-prd.md` §6); when
it does, a new ADR supersedes ADR-024.

## 3. Metric definitions

- **PSNR / SSIM / LPIPS**: computed on held-out views at training resolution; LPIPS uses the AlexNet
  weights cached in `world2-models`.
- **Pose error**: after Sim(3) alignment of estimated to ground-truth camera centres (Umeyama),
  report median translation error (m) and median rotation error (degrees).
- **3D IoU**: axis-aligned IoU between the recovered box and the GT box in the world frame; an
  object counts as recovered when its best-matching box has IoU ≥ 0.5 and the same class.
- **Mask IoU** uses the projected fitted box silhouette and the union of its assigned masks in
  each view. The implementation averages valid member views per object, with zero if none
  project, then takes the median across objects with targets. This corrects the earlier prose
  describing a median over views. The gate calculation is unchanged. Report exported boxes
  separately, and check sensitivity to counting invalid projections as zero.
- **Penetration**: `-min(contact.dist)` over all contacts after `settle()`.
- **Latent error**: mean L1 between predicted and encoded latent tokens at horizon h, normalised
  by the copy-last baseline (predict `z_t` for `z_{t+h}`).
- **Pose-head error**: the predictor's pose head run in the planner's regime (context true steps,
  then its own rollout) against the robot's true pose relative to the first context step; mean
  position error (m) and absolute heading error (degrees) per horizon step on the held-out windows,
  next to how far the robot really moved (the error of predicting no motion).
- **Planning success**: fraction of goals where the robot base ends within 0.5 m of the goal
  without a collision within 200 steps.
- **Critic AUROC**: energy of real vs. corrupted clips, area under the ROC curve.
- **Locality PSNR** (S3, `world2.eval.edit_metrics`): PSNR between the before and after `orbit` renders of an
  edit outside the union of the before and after proxy masks of the edited IDs (masks rendered from the proxy
  geometry, not from labels), dilated by 3 % of the image diagonal; per view, capped at 100 dB, `None` for a
  view with no pixel left. The gate reads the minimum over views.
- **Hole fraction** (S3): the share of the before mask whose after alpha is below 0.5 (`None` for an add only).
- **Residue ratio** (S3): the opacity mass strictly inside each old box shrunk by 10 %, after ÷ before, per ID;
  `measurable` is false and the ratio `null` when nothing was inside; above 0.1 it warns (not a gate).
- **Placement** (S3): an edited object is *possible* when it overlaps no object or wall (15-axis box SAT, 5 mm
  tolerance), its 8 corners lie inside the floor polygon and below the ceiling, and it rests on the floor or a
  level object's top within 2 cm; otherwise the edit is *impossible*.
- **Settle penetration** (S3): `World.settle(2.0)` on the edited program, then the penetration above; `null`
  when no settle ran or the edit is impossible (the gate then reads `pending`).
- **Edit determinism** (S3): the SHA-256 of the edited world's `drive/after/rollout.npz` equals that of a second
  in-process run.
- **Order check** (S3, diagnostic): PSNR between a render and one with an object's rows moved last. A value
  below 100 dB means the composite depends on row order among depth ties, not that the depth sort is unstable.
- **Critic pair AUROC** (S3 §5.6): per pair, the JEPA energy of the impossible clip against the possible clip of
  the same object, seed and drive (impossible positive), with a seeded bootstrap interval, overall and per class
  (`embedded`, `floating`, `ghost`); `auroc` covers every valid pair, `auroc_distinct` the distinct ones (equal
  `clip_sha256` is one pair).

## 4. Results (filled from Kaggle outputs)

The [current evidence review](runbooks/living-room-verification.md) separates the recorded stages,
the current interpretation of the old phone run and the one-room experiment. SHA-256 verification
covers all three approved recon v1 PLY files. Room and Garden use `make check-record`
at `d71781d61a6c` with [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076). SimRoom excludes M0.
The report records the tested revision. A later revision needs its own check record.

### 4.1 Smoke (M0)

From `smoke_report.json` of the last green smoke kernels (v11 on 2026-11-04 for the gsplat per-frame time, v14 on
2026-11-04 for the wheel-cache path, v16–v18 on 2026-11-08 all green again on cu128 images; docs/02 §5).

| Field | Value |
|---|---|
| Kaggle torch / CUDA / Python | torch 2.11.0+cu128 (the image pool also serves +cu130 since 2026-11-05), driver 580 / CUDA 13.0, Python 3.13.15, 2 × T4 15 GB |
| gsplat fwd 91 604 Gaussians @ 640 × 480 (ms) | 7.7 (compiled wheel; first render 1.2 s from the cached wheel, 304–330 s when JIT-built) |
| SAM 2.1-small one image (s, peak GB) | 5.7 s at 640 × 480, 2.0 GB |
| V-JEPA 2 ViT-L 16×256×256 fp16 (s, peak GB) | 1.35–1.46 s per 16-frame clip, 2.0 GB; latents `[1, 8, 16, 1024]` |
| MuJoCo EGL render | ok, 1.07 s |
| pycolmap on 20 SimRoom views (s) | 28.1 s, 20 / 20 registered, 1 058 points |

### 4.2 Reconstruction (M1)

| Scene | Views | Steps | PSNR | SSIM | LPIPS | #Gaussians | T4 minutes |
|---|---|---|---|---|---|---|---|
| mipnerf360_room (recon v1, 2026-11-04) | 311 at 779 × 519 (every 8th held out; 8 of the 39 held-out views scored, `max_val_views`) | 7 000 (gsplat MCMC) | 31.87 | 0.937 | — (LPIPS weights not cached) | 600 000 (cap) | 14 (stage 832 s, kernel 984 s) |
| mipnerf360_garden (recon v1, 2026-11-07) | 185 at 1297 × 840 → **1024 × 663** (`max_image_side`; every 8th held out, 8 of 24 scored) | 7 000 (gsplat MCMC) | **25.08** (per view 21.0–27.7) | **0.802** | — | 800 000 (cap) | 17 (stage 1036 s incl. a 320 s gsplat JIT build on the cu130 image, kernel 1086 s) |
| simroom (pose error) | — | — | — | — | — | — | — |
| living_room (recon v1, 2026-12-03; own phone capture, S4, §4.8) | 565 registered frames at 1263 × 710 after undistortion (71 held out, 8 scored) | 7 000 (gsplat MCMC) | 27.63 | 0.9298 | — | 600 000 (cap) | 12 (stage 726.55 s, session 783.7 s) |

On 2026-12-14, the owner approved the Codex-operated local SuperSplat checks of recon v1 for room,
garden and living_room. See [the attestations](../configs/attestations.yaml) for the exact hashes.

### 4.3 Proxy (M2)

| Scene | Objects found | Recovered (IoU ≥ 0.5) | Median mask IoU | Settles |
|---|---|---|---|---|
| [simroom, CPU, 2026-12-19](results/simroom.md#cabinet-and-desk) | 8 boxes, 2 dynamic | 8/8 with matching class | 0.683 against capture masks at fit and export | yes |
| living_room (proxy **v3**, 2026-12-04; S4, §4.8) | 69 boxes (10 dynamic; 87 raw boxes, 4 walls; no GT); `name_objects` v2 (CLIP, CPU) names 11 of 69 (table 4, bush 2, box, cabinet, sofa, television, trash_bin; mean p 0.452; "bush" indoors is wrong); floor polygon 129.36 m², far larger than the room (the bounds follow the splat's extent); ceiling at the 2.6 m default | n/a (no GT) | **0.511** (mean 0.292 → 0.496 by refinement; ≥ 0.5 passes narrowly) | yes as `M2.mjcf_settles` reads it (deterministic, 0.04 mm penetration, 1.8 mm/s), **but object 51 moves 1.489 m and object 25 moves 0.114 m during the settle** (`sim_sanity.moved`). Kernels v1 (killed for memory) and v2 (settle failed: 8.1 m/s, object 46 moved 15.79 m) are not used; fixes in §4.8 |
| mipnerf360_room (proxy v2, 2026-11-04) | 67 boxes (9 dynamic; no GT) | n/a (no GT) | 0.53 (37/67 ≥ 0.5; mean 0.29 → 0.51 by refinement) | yes (2 s settle: 0.1 mm penetration, 3 mm/s) |
| mipnerf360_garden (proxy v2, 2026-11-07, `layout: open`) | 39 boxes (5 dynamic; no GT; no names — SAM 2 gives none): table top, hedges / ivy wall as tall boxes, bench, planters, the vase and ball; v1 had lifted the lawn/patio into a 5.8 × 5.6 × 0.35 m slab (fixed: room-sized thin boxes are ground) | n/a (no GT) | **0.58** (26/39 ≥ 0.5; mean 0.34 → 0.55 by refinement) | yes (2 s settle: 0.01 mm penetration, deterministic); floor polygon 67 m² (16-vertex hull of the dense lawn), 0 walls, no ceiling; robot grid 27.7 m² free in one patch |
| mipnerf360_room, `name_objects` v3 (ff8c562, CPU, 2026-11-08, ADR-015): CLIP ViT-B/32 over 5 mask crops per box from the proxy v2 output, threshold p ≥ 0.35 and ≥ 3 / 5 views | **24 named of 67** (sofa 6, shelf 5, piano 4, monitor 3, armchair 2, plant, rug, window, backpack; mean p 0.63; 10 boxes used the projected-Gaussian box because no segment held ≥ 30 % of them); the 43 others stay `object_<id>` (mostly sofa / ottoman fragments and clutter with p 0.14–0.37 or split votes) | spot check on the contact sheet (`docs/results/mipnerf360_room/name_objects_v3_sheet_first10.png`): **9 / 10 of the first ten named by id are right** (sofa ×4, armchair ×2, piano ×2, plant; the 2.9 m TV wall unit came out `monitor` — counted right as a screen) and 1 wrong (the blue footstool → `rug`); over all 24 the only other clear miss is a loudspeaker → `monitor` (not in the vocabulary) and one blurry shelf poster is undecidable → **≈ 21 / 24 right** | unchanged (0.53; names do not move boxes) | unchanged (names never change the physics) |
| mipnerf360_garden, `name_objects` v3 (ff8c562, CPU, 2026-11-08, ADR-015): same pass over the proxy v2 output (masks at 1024 × 663, frames 1297 × 840) | **28 named of 39** (garden_table 19, flower_pot 4, bush 3, wheelbarrow, ball; mean p 0.68) | spot check (`docs/results/mipnerf360_garden/name_objects_v3_sheet_first10.png`): **5 / 10 of the first ten by id are right** (the table ×3, bush ×2 incl. the ivy wall), 5 wrong — the 7.7 m and 4.0 m hedge / wall boxes behind the table, a 2.2 m tree-trunk box and the dried-flower arrangement in the vase all come out `garden_table` because the round table fills their padded crops; over all 28: ≈ 15 right (table parts, bushes, the big vase and planters as `flower_pot`, the steel ball), 12 wrong (10 of them `garden_table` on vase pieces and background boxes, a closed parasol → `wheelbarrow`), 1 undecidable. Precision ≈ 55 %: the padded crop carries the dominant object of the view, so the pass needs mask-only crops (background blanked) or a per-class size prior before it can be trusted outdoors | unchanged (0.58) | unchanged |

### 4.4 Simulation and rendering (M3)

| Scene | Rollouts | Deterministic | Max penetration (mm) | Depth diff (cm) | Frames/s |
|---|---|---|---|---|---|
| [simroom, CPU, 2026-12-19](results/simroom.md#direct-silhouette-review) | 4 × 16 frames, 64 × 48 | yes | 0.0133 | — | — |
| living_room (rollouts v1, 2026-12-04; S4, §4.8) | 300 × 60 frames on 2 × T4: 135 A* + 108 press + 57 random walks; stopped in 46 % of frames, turning 36 %, blocked 11.5 % (108 rollouts, 2 071 steps); mean speed 0.137 m/s; the coverage mask blocks 63.6 % of the robot's grid (measured in a local diagnosis, 2026-12-04), so the robot moves in small pieces of floor | yes (`sim_sanity.deterministic`) | 0.04 (2 s settle, 1.8 mm/s) | n/a | ≈ 12 per T4 (18 000 frames, stage 743.00 s on 2 × T4) |
| mipnerf360_room (rollouts **v5**, 2026-11-06) | 300 × 60 frames as v4, policy mix 94 A* (random start heading) + 206 random walks: turning in 55 % of frames (v4: 4 %), stopped 10 %, reversing 3.5 %, full speed 15 % (v4: 61 %) | yes (replayed open-loop segments; pre-simulated on the robot grid, 0 blocked steps in walks) | 0.1 (2 s settle, 2.7 mm/s) | n/a | ≈ 8 per T4 (stage 1127 s on 2 × T4) |
| mipnerf360_garden (rollouts v1, 2026-11-07, open layout) | 200 × 60 frames (5 s at 12 fps, 256 × 192, follow / first / orbit) on 2 × T4: 65 A* + 135 random walks, turning 42 % of frames, stopped 3 %, reversing 3.6 %, full speed 23 %; robot and cameras on the covered lawn (coverage mask blocks 39 % of the grid) | yes (pulled r00000–r00005 replay locally with identical actions and robot poses; object poses within 1e-11) | 0.01 (2 s settle, deterministic) | n/a | ≈ 12 per T4 (0.08 s/frame; stage 805 s on 2 × T4) |
| mipnerf360_room (rollouts v4, 2026-11-05) | 300 × 60 frames (5 s at 12 fps, 256 × 192, follow / first / orbit) on 2 × T4 | yes (pulled `rollout.npz` = local CPU re-sim bit-exactly) | 0.1 (2 s settle, 2.7 mm/s) | n/a (no GT; robot-pixel depth 0.1–0.2 m in front of the robot centre, as its box front face) | ≈ 8 per T4 (rgb+depth, seg, proxy; 0.12 s/frame) |

**Direct SimRoom silhouettes, 2026-12-19.** The [surface fit](results/simroom.md) recovered
8/8 objects in a fresh CPU run. The [saved comparison](results/simroom.silhouette-surfaces.json)
measured median IoU 0.992, pooled 0.990 and minimum 0.800 across 209 unions in 64 frames.
There were no missing or extra masks. At the original poses the two changes together reduced
binary mask errors from 18,176 to 692 with one extra pixel. Median IoU on 24 new views rose
from 0.749 to 0.992. Only the direct file is eligible for the pending ADR-051 owner decision.
Keep the archived 7/8 recovery with the original reference run.

**Direct SimRoom silhouettes, 2026-12-14.** On 64 saved CPU frames the [direct comparison](results/simroom.silhouette.json)
found median object-frame IoU 0.671, pooled 0.766, worst 0 and 13 missed appearances. This is a different
reference from the earlier 20 analytic views. ADR-051 keeps this criterion binding and pending.
[Four mask comparisons](results/simroom.silhouette.svg) illustrate the errors. The [controls](results/simroom.silhouette-controls.json)
replayed all 64 segmentations exactly. At matching geometry the two render passes agree. Using the
original reconstruction at 256 × 192 on the same poses still gave 13 misses and median IoU 0.650.

### 4.5 JEPA predictor and planning (M4)

| Scene | Latent error h=1 / h=4 (vs copy-last) | Pose head (held-out, at the horizon) | Planning success (CEM / A*) | Critic AUROC |
|---|---|---|---|---|
| simroom, tiny CPU smoke test, 2026-12-19 | 0.398 vs 0.402 at h=1, horizon 2 | 0.099 m | 0/2 vs 1/2, ten steps per goal | 0.667 |
| living_room (jepa_train v1, jepa_plan_eval v1, `split: rollout`, 2026-12-04; S4, §4.8) | **−44 % / −38 %** vs copy-last (630 held-out windows; h = 6: −35 %); window split, not the gate's: −44 % at h = 4 | **0.067 m / 2.4°** (gate ✓); blocked head AUROC 0.96 (precision 0.76, recall 0.78; gate ≥ 0.8 ✓, logged); window split, not the gate's: 0.018 m, blocked AUROC 0.996 | **No episode ran: 0 of 20 requested goals could be sampled in each of the four arms** (`n_skipped_goals` 20, `n_goals` 0); `success_rate` 0.0 is a reading from zero episodes and fails the binding gate (the page prints 0 / 0); A* 0 / 0. Cause, measured in a local diagnosis (2026-12-04): under 1 m² of free floor at the stage's 0.35 m inflation (§4.8). The passing M4 gates were measured on rollouts confined to those small pieces of floor and say less than the same gates on the room | **0.84** (shuffle 0.98, reverse 0.99, wrong actions 0.55; 30 clips) |
| mipnerf360_garden (jepa v1 predictor, **v7 planner**, ADR-010, 2026-11-07) | as above (same predictor) | as above: 0.028 m / 1.4° (gate ✓); closed-loop one-step error 0.032 m dead-reckoned / 0.029 m true pose (current-step frame) | **Dead-reckoned 17 / 20** (misses 3, 16, 19: 5 / 27 / 50 blocked moves, drift 0.78 / 0.59 / 2.44 m at the end; hits drift 0.10–0.50 m; mean closest 0.57 m from 2.31 m) vs **true-pose ablation 20 / 20 with 0 blocked moves** (mean closest 0.46 m; goal 19 goes round the table along a 3-corner A* path, 3.43 m for 2.91 m straight) vs A* 20 / 20 — gate ✓, and the ≥ 17 / 20 dead-reckoned target met on this scene | as above (0.92) |
| mipnerf360_garden (jepa v1 = v6 config, open layout, 2026-11-07) | 0.40 / 0.46 vs copy-last 0.70 / 0.85 → **−42 % / −44 %** (held-out, horizon 6, 16 k steps on 4 200 windows; all windows −43 % / −46 %; h = 6: −41 %) | **0.028 m / 1.4°** at h = 6 in rollout mode (robot moved 0.58 m; 0.014 m / 0.9° at h = 1), 420 held-out windows; gate < 0.3 m ✓; closed-loop one-step error 0.05–0.12 m on free goals, 0.27–0.38 m on goals pressed against obstacles | **16 / 20** (same default protocol as room v6) vs A* 20 / 20 — **gate ≥ 10 / 20 ✓ (and ≥ 50 %)**; mean closest 0.64 m from 2.31 m (longer goals than room's 1.59 m: open lawn); the 16 hits need 8–27 steps and 0.9–2.6 m of driving with no blocked moves (goal 17: 12), the 4 misses stop 0.9–2.5 m away with 50–73 blocked moves of 80 (the table / hedge band, as room's misses) | **0.92** (shuffle 1.00, reverse 1.00, wrong actions 0.75; 200 clips) |
| mipnerf360_room (jepa **v9-reloc** = the v8 predictor, ADR-014 protocol + **re-localisation against the splat every 5 steps**, 2026-11-08) | as v8 (same predictor). Held-out under both split protocols: **by window −38 %** at h = 4 (630 windows of 270 rollouts; the v8 training split) and **by rollout −40 %** (630 windows of 30 rollouts) — both `seen_in_training`: the v8 checkpoint was trained with the window split, so a by-rollout split holds out no rollout it never saw; the first clean by-rollout number needs a `split: rollout` retrain | as v8: pose 0.025 m (window) / 0.020 m (rollout) at h = 6, blocked AUROC 1.000 under both splits; closed-loop one-step error 0.032 m; **blocked head closed-loop AUROC 0.475** at 256 × 192 (0.50 at 128 × 96 in v8, 0.49 in v9): resolution is not the cause | **Dead-reckoned (headline) 20 / 20** — start pose + commanded heading + the pose head's translation, corrected every 5 planner steps against the observed frame by rendering the explicit world at a coarse-to-fine grid of candidate poses (±0.3 m / ±15°, then ±0.1 m / ±5°; 47 corrections, estimate drift 0.115 m before → 0.051 m after each, mean shift 0.11 m, drift at the end 0.07 m vs 0.18 m without, heading 0.3°; 52 blocked moves / 29 re-plans / 7 back-offs vs 85 / 50 / 10; mean closest 0.44 m from 1.59 m; 30 s per goal). The two v9 misses are hits: goal 6 (wedged in v9) reached in 36 steps after 39 blocked moves and 6 back-offs, goal 7 (1.10 m of drift in v9) in 14 steps once its first correction pulled 0.41 m of drift to 0.04 m. Ablations: **no re-localisation 18 / 20** (the v9 row), **head heading + re-localisation 20 / 20** (v8 head heading alone 13 / 20: drift 0.14 m / 4.3° at the end, the corrections cancel on average — 0.148 m before and after — because a wrong heading makes the photometric search trade heading for position, but they hold the heading error at 1–11° instead of 38–98°), **true pose 19 / 20** (the v9 row) vs A* 20 / 20 — gate ✓, the ≥ 18 / 20 target met with margin. Caveat: the observation is itself a splat render, so the photometric match is at its best case; the number measures what re-localisation does to dead-reckoning drift, not camera-to-splat robustness | as v9 (0.88, wrong actions 0.63) |
| mipnerf360_room (jepa **v9** = the v8 predictor, ADR-014 protocol: commanded heading, back-off, 256 × 192 observations, 2026-11-08) | as v8 (same predictor) | as v8 held-out (0.025 m; blocked AUROC 1.000 window-split); closed-loop one-step error 0.032 m; **blocked head closed-loop 0.000 on every refused step at 256 × 192 too** (AUROC 0.49) | **Dead-reckoned (headline) 18 / 20** (misses 6: wedged, 40 blocked moves, 6 back-offs, 0.76 m short; 7: 1.10 m of translation drift over 3.24 m driven; heading drift 0° on every goal, mean position drift 0.18 m, mean closest 0.47 m, 85 blocked moves / 50 re-plans / 10 back-offs in all) vs **true-pose ablation 19 / 20** (goal 6 wedged: 75 blocked moves, 12 back-offs — the back-off reverses, the carrot pulls back in) vs A* 20 / 20 — gate ✓, ≥ 17 / 20 ✓ | 0.88 on the training window (wrong actions 0.63) |
| mipnerf360_garden (jepa v1 predictor, **v8 = ADR-014 protocol**, 2026-11-08) | as above | as above (0.028 m); no blocked head | **Dead-reckoned 19 / 20** (v7: 17 / 20; miss 2 wedged against the table band, 40 blocked moves, 6 back-offs; heading drift 0°, mean drift 0.16 m, mean closest 0.54 m from 2.31 m) vs **true pose 20 / 20, 0 blocked moves** vs A* 20 / 20 — gate ✓ | 0.90 (wrong actions 0.71) |
| mipnerf360_room (jepa **v8** = rollouts v6 with press segments + blocked-step head, ADR-013, 2026-11-08) | 0.47 / 0.56 vs copy-last 0.70 / 0.90 → **−33 % / −38 %** at h = 1 / 4 (held-out, horizon 6, 12 k steps on 6 300 windows; h = 6: −34 %) — gate ✓, lower than v6's −40 / −44 % because 11.5 % of the frames now carry no motion | **0.025 m / 2.4°** at h = 6 (robot moved 0.43 m; 0.011 m at h = 1), gate ✓; **blocked head AUROC 1.000** held-out (precision 0.91, recall 0.99 at 0.5, 3 780 steps, positive rate 11 %; gate ≥ 0.8 ✓) but **0.50 closed-loop** (probability 0.011 on average on the 111 executed steps the grid refused); closed-loop one-step pose error 0.036 m dead-reckoned / 0.034 m true pose | v7 planner + blocked-aware dead reckoning (`blocked_threshold` 0.5, CEM `blocked_weight` 2.0). **Dead-reckoned 13 / 20** (misses 0, 1, 2, 6, 7, 10, 17 with 10–67 blocked moves, 0.48–1.26 m **and 38–98° heading** drift at the end; the 13 hits drift 0.04–0.28 m and 1–19°; mean closest 0.69 m; the blocked head held the estimate on 2 steps in 20 episodes) vs **true-pose ablation 20 / 20** (6 blocked moves, mean closest 0.44 m) vs A* 20 / 20 — gate ✓, the ≥ 17 / 20 dead-reckoned target missed again; the position drift per step is the same on free and blocked steps (0.019 / 0.013 m): the heading drift, not the blocked translation, is what sends the robot into the band. **Tuned re-run (`-v8-tuned`, `yaw_source: command`): dead-reckoned 18 / 20** — the heading integrates the commanded rotation (exact in the simulator; a real robot's odometry) and the translation still comes from the pose head: misses 9 (0.58 m at the end, 29 blocked moves) and 10 (wedged, 67 blocked moves); heading drift 0° on every goal, position drift 0.02–0.41 m (mean 0.18 m), 141 blocked moves in all, mean closest 0.53 m — the ≥ 17 / 20 target met under that protocol | **0.88** (shuffle 1.00, reverse 1.00, wrong actions 0.65; 200 clips) |
| mipnerf360_room (jepa **v7** = the v6 predictor, obstacle-aware planner, ADR-010, 2026-11-07) | as v6 (same predictor: −40 % / −44 %) | as v6: 0.020 m / 1.8° at h = 6 (gate ✓); closed-loop one-step error, now measured against the frame the head predicts and in the current-step frame: **0.037 m** dead-reckoned (0.02–0.06 per goal), 0.030 m with the true pose | A*-on-the-proxy waypoints (lookahead 0.9 m), CEM collision term 4.0 on the grid inflated by a further 0.1 m, poses anchored at the last context step. **Dead-reckoned (headline) 13 / 20** (the planner's pose = start pose + the pose head's one-step predictions; misses 0, 2, 6, 7, 10, 17, 18 with 14–43 blocked moves of 80 and 0.43–1.54 m of drift at the end — every miss ends with the planner believing it has arrived, predicted goal distance 0.01–0.06 m, while the robot is 0.7–1.6 m away; the 13 hits drift 0.011 m per step, 0.04–0.26 m at the end, 1 blocked move in total; mean closest 0.58 m) vs **true-pose ablation 20 / 20** (4 blocked moves in all 20 episodes, mean closest 0.45 m, 7–20 steps, 14 s per goal) vs A* 20 / 20 — gate ≥ 10 / 20 ✓ either way; the session's ≥ 17 / 20 dead-reckoned target missed. Kernel v1 of the same id (poses in the head's native first-context-step frame, collision 2.0, no margin): 13 / 20 dead-reckoned, 15 / 20 true pose — the collision term never fired on the stuck goals because after blocked steps the head imagines context motion | as v6 (0.91) |
| mipnerf360_room (jepa **v6** = v5 features + pose head, 2026-11-07) | 0.43 / 0.51 vs copy-last 0.71 / 0.90 → **−40 % / −44 %** (held-out, horizon 6, 16 k steps; all windows −40 % / −45 %; h = 6: −40 %) | **0.020 m / 1.8°** at h = 6 in rollout mode (robot moved 0.28 m; 0.009 m / 1.0° at h = 1), 630 held-out windows; gate < 0.3 m ✓; closed-loop one-step error 0.07 m on free goals, 0.15–0.22 m on goals pressed against obstacles | **15 / 20** (default protocol: start heading ±0.8 rad off, moving goal clip, 16-frame clips, 4-step context; CEM horizon 6 × 96, cost = latent + 2.0 × metres to the goal pose + 0.3 × heading) vs A* 20 / 20 — **gate ≥ 10 / 20 ✓ (and ≥ 50 %)**; mean closest 0.64 m from 1.59 m; the 15 hits need 7–39 steps and 0.76–2.02 m of driving, the 5 misses stop 1.1–1.5 m away with 61–69 blocked moves of 80 (the metric term drives into the inflated obstacle band: the pose head does not predict blocked moves) | **0.91** (shuffle 1.00, reverse 1.00, wrong actions 0.72; 200 clips) |
| mipnerf360_room (jepa **v5** on rollouts v5, 2026-11-06) | 0.40 / 0.49 vs copy-last 0.71 / 0.91 → **−44 % / −46 %** (held-out split; all windows −45 % / −49 %) | — (no pose head) | **1 / 20** (default protocol with the moving goal clip, 4-step context + past actions; mean closest 1.26 m from 1.59 m) vs A* 20 / 20; tuned run (16-frame clips for goal and context, CEM horizon 6 × 96): **2 / 20** (mean closest 1.27 m; gate ≥ 10 / 20 missed) | **0.87** (shuffle 1.00, reverse 1.00, wrong actions 0.60; 200 clips) |
| mipnerf360_room (jepa v1, 2026-11-05) | 0.36 / 0.42 vs copy-last 0.70 / 0.84 → **−48 % / −50 %** (all 6 900 windows; val split during training: −47 % / −48 %) | — (no pose head) | **0 / 20** (CEM, default: start heading ±0.8 rad off the goal) vs A* 20 / 20; tuned run (facing the goal, forward-only, CEM horizon 6 × 128 samples): **2 / 20** (mean closest approach 1.09 m from 1.59 m; gate ≥ 10 / 20 missed) | **0.93** (shuffle 1.00, reverse 1.00, wrong actions 0.80; 200 clips) |

### 4.5.1 Blocked motion in closed loop (S2, room)

S2 (`docs/specs/S2-blocked-motion.md`) asked whether the predictor's blocked-step head earns its place in
closed-loop planning. The result is the exit `open`: the head is neither kept nor retired (ADR-035, proposed).
`M4.blocked_motion` reads `pending` (logged); it is not a pass.

**What was run.** Two kernels of the stage `blocked_motion` on the free T4, both version 1: tuning
`shengruan/world2-blocked-motion-mipnerf360-room-s2-tune` (code `035ddd9`, `world2-src` v62; 20 goals, seed 0,
four arms), then evaluation `shengruan/world2-blocked-motion-mipnerf360-room-s2-eval` (code `6ff5cc5`,
`world2-src` v64; 80 goals, seed 20261116, arms `head` and `nohead`). The commits are the ones the manifests
record. Both ran the clean predictor `jepa_train -clean-20261109` v1 (checkpoint sha256 `1bbad21f…`) on the
rollouts and features `-v6` and the proxy of the room. The evaluation read only the frozen profile
`configs/validation/blocked-motion-eval.yaml`, sha256
`96477dd2423b2d05b6022ef314bbe0c60ce8ad3fbfa3008167963b5c99c73e3d`, committed in `6ff5cc5` before the push.

**Tuning (R1), 20 goals.** Executed A* reached 16 of 20.

| Arm | Goals reached | Mean final drift |
|---|---|---|
| `head` | 20 / 20 | 0.0919 m |
| `nohead` | 20 / 20 | 0.0690 m |
| `posterior` (fix B) | 20 / 20 | 0.4161 m |
| `costonly` | 20 / 20 | 0.0919 m |

- Probe of the head: pooled `pending` (4 goals with positives of the 10 needed; 339 positives in 15,050 pairs),
  recall 0.2448, precision 0.0537, AUROC 0.6911. Forward recall 0.2804 (`pending`, 4 goals of 5). Reverse
  recall 0.0 on 43 positives from 3 goals (`pending`; precision undefined).
- Fix B: margin −0.1690 on the validation rollouts, precision 0.2736 and recall 1.0 there (113 blocked steps
  of 413).
- Fix D did not fire: 0.1991 of the reverse training frames lie near the back-off speed −0.5, and it fires only
  below 0.01. `backoff_speed` stays −0.5.
- Fix C did not qualify: it needs forward recall ≥ 0.6 (plan D9); the head had 0.2804.
- Retire candidate: `nohead`. `posterior` reached as many goals (20) with a larger drift (0.4161 m vs 0.0690 m).

**Evaluation (R2), 80 goals.** Executed A* reached 73 of 80 on the same goals.

| Arm | Goals reached | Rate | Mean final drift | Executed A* |
|---|---|---|---|---|
| `head` | 79 / 80 | 0.9875 | 0.0831 m | 73 / 80 |
| `nohead` (retire candidate) | 78 / 80 | 0.9750 | 0.0782 m | 73 / 80 |

Paired difference `nohead` − `head` on the 80 goals (goal-cluster bootstrap, 2,000 replicates, seed 0):
success −1 (95 % interval −4 to 2), drift −0.0049 m (95 % interval −0.0234 to 0.0141 m).

Probe of the head (label `probe_blocked_frac > 0.5`, threshold 0.5; the `head` and `nohead` arms pooled):

| Class | Pairs | Positives | Goals with positives | Precision | Recall | AUROC (95 % interval) | Status |
|---|---|---|---|---|---|---|---|
| Pooled | 27,090 | 883 | 15 | 0.0851 | 0.2741 | 0.6625 (0.5182–0.7395) | `measured` |
| Forward | 17,415 | 646 | 12 | 0.0851 | 0.3746 | 0.7776 (0.7239–0.8158) | `measured` |
| Reverse | 5,805 | 237 | 9 | undefined | 0.0 | 0.6347 (0.5432–0.7197) | `pending` |
| Turn | 3,870 | 0 | 0 | undefined | undefined | undefined | `pending` |

Reverse precision is undefined because the head predicted no blocked reverse step; the reverse support minima
are met (237 ≥ 30 positives, 9 ≥ 5 goals).

**Decision.** The rule of S2 §6.6 (plan D12) gives `complete_all` true, `keep` false, `retire_ok` true,
`paired_ok` false, `retire` false and `probe_ok` false. The exit is `open` and `closed` is `null`.
- Not kept: the probe is far below the keep limits, and on reverse actions the head flags no blocked step.
- Not retired: `nohead` meets the outcome limits but reaches one goal fewer than `head`, and the rule retires the
  head only when the candidate is not worse.

Limits used: keep needs pooled recall ≥ 0.80 at precision ≥ 0.80 and reverse recall ≥ 0.60, with `head` no
worse than `nohead` (drift slack 0.02 m); retire needs rate ≥ 0.90, at least executed A* and drift ≤ 0.15 m,
and paired success difference ≥ 0. Support minima: 200 positives from 10 goals pooled, 30 from 5 goals reverse.
The keep limits and the support minima are `[estimate]`. The decision file's `flags` lists
`paired_success_diff_min` (the lower bound of its interval, −4, is under 0). Flags are informative and never
change the exit: the exit came from the point difference (−1), not from the interval. No default changed; see
ADR-035.

**Budget.** Session wall hours: tuning 0.8217, evaluation 1.4228, total 2.2444 of the 4.0 h ceiling. Allocated
GPU hours on two T4s: 1.6433, 2.8456, total 4.4889. The ceiling counts session wall hours (ADR-054). Each settled figure
is the stage seconds of the pulled log's line `[run] stage exit code <rc> after <N>s` plus a 180 s start-up
allowance (`LEDGER_STARTUP_H` 0.05 h); allocated hours are those wall hours times the two T4s.

**Limits of this result.**
- The probe measures the head on states the planner chose, not on a fixed set of states.
- The one-goal difference between the arms is inside its interval (−4 to 2).
- Reverse precision is undefined, so the reverse class reads `pending` under the frozen rule although its
  support is met; that is why `closed` is `null` and not `false`.
- Back-off still reads simulator truth (FR-C5 limit, plan open point 4).
- Tuning and evaluation are disjoint on exact (start, goal) pairs only: no pair repeats, but 14 of the 80
  evaluation episodes end at a tuning goal (11 distinct goals, reached from other starts) and 8 start at a
  tuning start (5 distinct starts).

**Files.** Decision `out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v1-decision/blocked-decision.json`
(schema `world2.blocked-decision/1`); evaluation pull `out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v1/`;
tuning pull `out/s2/world2-blocked-motion-mipnerf360-room-s2-tune-v1-retry1/`; ledger `out/s2/ledger/`. The
pulled files were checked against `artifact_hashes.json`, and `decide` recomputed the arm table and the probe
from `trace.npz`, before any number was written here (S2-A7).

### 4.6 Refiner (M5, only if the probe passes)

| Scene / kernel | Probe peak GB | s/step | LPIPS proxy→target | LPIPS refined→target | Decision |
|---|---|---|---|---|---|
| mipnerf360_room, `refiner_probe` v3 (523a0eb, T4, 2026-11-07): Wan2.1-T2V-1.3B fp16 + LoRA r16 on 240 attention projections + widened patch embedding (12.1 M trainable), 17 × 256 × 256 (5 × 32 × 32 latents = 1 280 DiT tokens), batch 1, 8 real (proxy, rgb, context) clips from rollouts v5, gradient checkpointing, VAE off the GPU while training | **3.30** (reserved 3.70; 4.74 incl. VAE encode/decode; weights 3.38 with the VAE) | **1.07** (first step 1.95); 20-step Euler inference 6.2 s + decode 5.3 s per 17 frames | not measured (MAE/255: proxy 77, refined 49 — the refined clip after 40 steps is an unconditioned Wan sample, see the grid) | — | **go** on the cost gate (3.3 GB < 14, 1.07 s < 8); loss 0.29 → 0.22 (mean of first / last 5 of 40 steps, noisy: 0.12–0.66); no OOM, fallback unused; the quality gate (LPIPS) needs the `refiner-train` kernel (not run: no LoRA training in this phase) |
| mipnerf360_room, `refiner_train` v1 + `refiner_eval` v1 (6659611, T4, 2026-11-08): 3 000 LoRA steps at batch 2 on 320 clips (160 rollouts × 2, native 256 × 192 = 960 tokens), held-out velocity loss 0.354 → 0.123; eval on 12 held-out clips (every 10th rollout), 20 Euler steps, LPIPS-AlexNet | 3.54 (train), 4.42 (eval) | 1.41 (batch 2); sampling 9.3 s per 17-frame clip | **0.787** (PSNR 7.7 dB, SSIM 0.36) | **0.313** (PSNR 17.1 dB, SSIM 0.48; VAE round trip of the target 0.038 / 30.5 dB) | **pass: 12 / 12 clips** (per clip 0.25–0.44 vs 0.68–0.86); the refined clips follow the proxy layout and reproduce the room's appearance (sofa, side table, floor, curtains) learned from the scene's own rollouts, with splat floaters cleaned up; small objects are approximated and the worst clip (r00009, a fast first-person turn) hallucinates plants / rug where the proxy packs many small boxes — see `docs/results/README.md` |
| mipnerf360_room, `refiner_train` **-v2** + `refiner_eval` **-v2** (manifest commits 2fc1a50 / fd19f28, T4, 2026-11-08, Part F): the v2 recipe — 270 train clips of rollouts **v6** (one per rollout, native 256 × 192), **context view = the clip's first frame**, conditioning dropout 0.1, cosine lr, 2 781 of 3 000 LoRA steps at batch 2 (budget), held-out velocity loss 0.369 → 0.137; eval on the **30 held-out rollouts** (every 10th), **UniPC 20 steps + CFG 3** over the conditioning, LPIPS-AlexNet from the cached weights | 3.52 (train), 4.42 (eval) | 1.69 (batch 2); sampling 9.1 s with CFG (4.9 s without) + decode 3.8 s = **12.9 s per 17-frame clip** | **0.792** (PSNR 7.8 dB, SSIM 0.34) | **0.364** (PSNR 15.1 dB, SSIM 0.42; VAE round trip 0.044 / 29.3 dB); without CFG **0.365** / 15.6 dB / 0.42 | **pass: 30 / 30 clips** (per clip 0.30–0.49 vs 0.68–0.86), gate held on a 2.5 × larger held-out set and the harder v6 rollouts (11.5 % blocked frames, press segments against obstacles); CFG over the conditioning adds a second DiT pass and nothing measurable (−0.001 LPIPS, −0.5 dB PSNR), so the recommended inference is UniPC without guidance; the first frame given as context is reproduced almost exactly and the later frames follow the proxy's layout with the room's appearance (piano, doors, armchair, plant in r00059 = 0.30), fast first-person turns still smear (r00159 = 0.45, r00009 = 0.39 — 0.44 in v1); v1 and v2 are not directly comparable (v4 vs v6 rollouts, 12 vs 30 clips, outside-clip vs first-frame context) — see `docs/results/README.md` |

**Split provenance checked on 2026-12-14.** The room `M5.lpips` label is `rollout` for these two
`-v2` kernels at version 1. Both use `world2-rollouts-mipnerf360-room-v6` version 2 at `4fb12bb`.
The train and eval metrics match the stored stage objects exactly. Both source revisions have the
same `refiner/data.py` (SHA-256 prefix `7f7fa429e507`). Both manifests specify every tenth rollout.
The training record enumerates 30 held out from 300, `r00009` through `r00299`. Evaluation used those
30 with the partial step-2781 checkpoint. The [map](../configs/evidence/mipnerf360_room.yaml) declares
the split because eval did not emit a split field. Recheck it if either source changes. This evidence
covers distinct trajectories in the same scene.

### 4.7 Edits (S3; gates logged, not binding)

Each number below is read from the file named in its row (paths under the evidence root `out/`, never in git).
The four S3 gates are logged until an ADR; the critic has no threshold (`threshold: null`).

| Scene / run | Edit | Locality PSNR (min / median, dB) | Hole fraction | Residue max | Settle penetration | Determinism / source unchanged | Order check | Clips | Source |
|---|---|---|---|---|---|---|---|---|---|
| [simroom, CPU, 2026-12-19](results/simroom.md#downstream-edit) | `simroom-e2e` move 6, remove 7, add box 8 | **44.01** (view 2) / 50.87 | 0.0 | unmeasurable | 0.0000133 m | pass / true | 100 dB | orbit 6 of 8 kept, drive at site 7 after skipping 6 (unreachable) | `out/sim-alignment-20261219/final313/artifacts/edit/simroom/simroom-e2e/metrics.json` |
| simroom, CPU e2e (`make e2e-cpu` on this branch, 2026-11-17) | `simroom-e2e`: move 6, remove 7, add box 8 (proxy appearance) | **41.40** (view 5) / 44.35: pass | 0.0 | 0.499 (warn) | 0.0000133 m: pass | pass / true | 100 dB | orbit 7 of 8 kept (64 × 48); drive at site 8 (add), sites 6 (`unreachable`) and 7 (`no_route`) skipped | `out/e2e/artifacts/edit/simroom/simroom-e2e/metrics.json` |
| mipnerf360_room, `shengruan/world2-edit-mipnerf360-room-s3demo-v2` (world2-src v63, T4, 2026-11-17) | `demo`: move 26 (3 124 Gaussians), remove 18 (4 508) | **37.81** (view 8) / 66.86: **fail** (< 40 `[estimate]`) | 0.00012 | 0.894 (object 26; warn) | 0.000106 m: pass | pass / true | 100 dB | orbit 24 of 24 kept (256 × 192, 1 occluded); drive at site 18 (remove), site 26 (move) skipped `no_route` | `s3/r2b-demo-20261117/artifacts/edit/mipnerf360_room/demo/metrics.json` (index `…/mipnerf360_room/metrics.json`, the register's `edit_metrics`) |

The first room run, `-s3demo-v1` (`s3/r2-demo-20261117`), ended `partial` (manifest status) and is not used.
The room locality gate fails as measured: three views of 24 fall below 40 dB (views 0, 2 and 8: 39.89, 39.16 and
37.81 dB; minimum 37.81 dB at view 8); the threshold is an `[estimate]` and stays unchanged here.

**Inspection and comparison, 17 December.** The [T4 replay](results/mipnerf360_room.edit-comparison.md#worst-view-fr-e3)
matched every view. In view 8 foreground proxy 10 hides the entire projection of 26, while
the visible splat changes when 26 moves. A full refit made the minimum worse (33.89 dB).
ADR-054 D6 applies only to the original demo. Its logged failure stays visible.

After the [door-width study](results/door-width.md), [paired drives](results/mipnerf360_room.edit-comparison.md)
reached 15/20 before and 16/20 after. Two initial plans changed, none were gained or lost,
and neither side refused a request. Only request 6 changed outcome. FR-E8 is a report only.

**Critic pairs (S3 §5.6), room `-s3demo-v2`.** Impossible positive, seeded bootstrap interval, no threshold.

| Read | Pairs | Overall AUROC [interval] | embedded | floating | ghost | Source |
|---|---|---|---|---|---|---|
| the run's own `critic` block (every valid pair) | 23 valid of 62 tries (8 / 8 / 7) | 0.5728 [0.4537, 0.6843] | 0.469 [0.281, 0.656] | 0.484 [0.328, 0.641] | 0.816 [0.571, 1.0] | `s3/r2b-demo-20261117/artifacts/edit/mipnerf360_room/demo/metrics.json` `critic` |
| CPU recompute of the saved latents (`world2 edit-critic-recompute`), distinct pairs | 21 distinct (7 / 8 / 6): two valid pairs are byte-equal repeats | 0.5692 [0.4331, 0.6916] | 0.429 [0.224, 0.612] | 0.484 [0.328, 0.641] | 0.806 [0.5, 1.0] | `s3/r3-recompute-20261117b/recomputed.json` (SHA-256 `ed362dd7…`) `auroc_distinct` |

The result is negative: the overall interval includes 0.5, so the unedited critic does not separate impossible
from possible edits on the room. Only the ghost class is above 0.5 on the point estimate, and its distinct-pair
interval reaches 0.5, so it does not clearly exclude chance either. The valid pairs come from 7 of the room's
67 objects (8 were configured; object 20 gave no valid pair; the 62 `demo/critic/*/pair.json` records, 23
valid). The run's own `critic` block predates the distinct count, which is read from `recomputed.json`. No
threshold is proposed as passed. The CPU e2e critic is a wiring check (9 tries, 0 valid pairs; not asserted).

### 4.8 Own place, living_room (S4; the S4 gates logged, not binding)

The [new phone comparison](runbooks/living-room-verification.md#7-candidate-f1214-and-the-previous-phone-run)
uses the same two clips with a new camera solve, corrected colour and the C3 B coverage setting.
The first camera solve registered 565 frames and the candidate registered 552. Keep each solve with
its own geometry, planning results and approvals.

**Candidate f1214, 2026-12-15.** The [recorded comparison](results/living_room.campaign.json) has
18 binding passes, one exception, three pending and two failures. M4 reached 14 of 20 goals on
C3 B, and M3 used 1.623 allocated GPU-hours for 64,000 frames. The largest shared-prefix PSNR
gap was 0.33380 dB (limit 0.10). Median object IoU was 0.49436 (minimum 0.50). The same code
ran throughout. [The audit](runbooks/living-room-verification.md#9-work-completed-and-time-used)
keeps the generated candidate report and workload separate from the archived evidence below.

**Component checks, 2026-12-17.** In the [private repair runs](results/living_room.repair.md),
all three shared-prefix PSNR gaps and the independent interruption gap were 0.00000 dB on a T4.
On the f1214 splat the old median IoU dropped from 0.49436 at fit to 0.47215 at export.
Refitting gave 0.55904 at both steps. The new reconstruction and proxy together gave 0.53420
at both steps. The test ended at proxy. The new PLY needs its own review. Both prior reports stand.

**Full run r1217, 2026-12-17.** The [new comparison](results/living_room.r1217.md)
uses both fixes, a fresh solve and C3 B (`coverage_min_frac = 0.005`, ADR-054 D2).
All restart gaps were zero. Mask IoU (0.49959545 at fit and export) and named objects
(0 against 6 required) failed. The planner reached 20/20 in a single 0.88 m² region.
The separate workload used 0.7949 allocated GPU-hours. The primary chain used
2.3608 stage hours. The [measurements](results/living_room.r1217.json) preserve
the floor warning and separate replay. The new PLY remains pending.

**Floor check, 2026-12-18.** [Replaying r1217 through naming](results/living_room.floor.md)
with the guarded sparse fit reduced the below-floor fraction from 22.17% to 0.89%.
The private Kaggle CPU proxy scored 0.55996 at fit and export. CLIP named 13 of 82
boxes. Two IDs used identical crops. The local replay matched the earlier sparse diagnostic.
Both proxies sampled 18/20 requests under C3 B (0.005, ADR-054 D2). On the original sparse
grid 93 of the 100 draws for the two skipped requests exceeded 3 m. These are sampling
results only. `M4.planning` still requires 20 completed episodes. The PLY review stays pending.

**Living-room goal sampling (ADR-058).** With `fill_missing_goals` enabled, first
finish the unmodified seed-0 draw. Preserve each first distinct ordered pair and
its yaw. Fill skips and repeats uniformly from the remaining eligible ordered pairs
on the same grid. Freeze the panel for all four arms before driving. The
[offline audit](../experiments/goal_sampling.py) checks endpoints, headings and
the available pair count. The corrected r1217 local and Kaggle grids each supplied
20 distinct pairs across every seed from 0 through 99. The original draw filled
20 slots on 29 and 25 of those seeds respectively. Evaluation still uses only seed 0.
Report requested, sampled, completed and reached counts separately.

**Full run r1218, 2026-12-18.** The [private T4 comparison](results/living_room.r1218.md)
registered 565/610 frames. Restart gaps were zero. Median IoU was 0.57560 at fit
and export. CLIP named 14/80. The new proxy supplied 20 distinct pairs on the
initial seed-0 draw under C3 B (0.005, ADR-054 D2). All four arms completed all
20 drives and the headline reached 17. On the two earlier corrected proxies,
the sampler filled the original two gaps on each. The default 0.1 cut still
admitted zero eligible pairs on all three grids. S4 totalled 2.8812 stage hours.
The separate throughput test used 1.3937 allocated GPU-hours. The
[numeric record](results/living_room.r1218.json) has 21 binding passes, zero failures,
two pending and one exception. The new PLY awaits review. The shared silhouette was
approved on 2026-12-29, after this record.

**Real-photo component check, 2026-12-18 (ADR-059).** The [paired T4 comparison](results/living_room.localization.md)
kept the r1218 map, registered cameras and offsets. The old grid increased position error
on 31 of the 40 rendered controls in its first pass. Using rendered depth and mutual SIFT
matches brought the real-photo median from 0.25847 m and 3.514° to 0.00164 m and 0.017°.
The remaining 31 validation views measured 0.00150 m and 0.010° separately. The rendered
control met 0.10 m on both panels, so both logged S4 rows pass for each new record.
Every no-offset control stayed within 0.10 m and 5°. These are errors against COLMAP
in one capture. The [measurements](results/living_room.localization.json) also cover
the three missed drives. Even the simulator pose left goals 3, 4 and 18 unreached.
Those trials leave the r1218 results and pending reviews unchanged.

**Guided planning (ADR-060).** In the living room, constrain CEM's first
command before prediction. Check the route against the same drive grid,
using the known start and commanded motion. Keep the learned pose estimate
for scoring. The executed A* baseline still has true-pose feedback. The
[paired check](runbooks/living-room-verification.md#check-route-guidance)
keeps the original checkpoint, map, starts, goals and headings. Verify
all 20, including every previously successful drive. Separately report
a direct-command control and how often the learned ranking chooses a
different command. A fresh run measures the whole system on its new proxy.
Its success rate cannot isolate a change in the predictor.

**Matched inference (ADR-062).** The archived validation curves left the
predictor in training mode. This changed the attention implementation even
with zero dropout. Compare both controllers directly on the same checkpoint
in evaluation mode. In the [matched control](runbooks/living-room-verification.md#check-predictor-mode-on-a-repeat),
the unguided planner still missed 3, 4 and 18. The [three-stage repeat](results/living_room.t1218.md#repeating-the-corrected-stages)
verified evaluation mode after validation. All 512 headline commands
and the prediction traces matched the independent evaluation. All four
variants again reached 20/20. Keep the original full-run scores separate.

**Full run t1218, 2026-12-18.** The [paired and fresh results](results/living_room.t1218.md)
show 20/20 on the same r1218 episodes and 20/20 on a new map under C3 B.
The three ablations also reached 20/20. All 80 fresh drives had zero
blocked frames. Closed-loop AUROC for predicting blocks is undefined.
The held-out rollout test is separate. One headline finish was less than
a micrometre inside the strict 0.50 m radius. Report the unrounded distance.
The direct option alone reached 20/20 on each map in fewer commands.
The fresh run has 21 binding passes, no failures, two pending reviews
(including its own PLY) and one exception. Keep the later photo retries
(ADR-061) separate from the measurements used for that verdict.

**Original phone run.** The owner's living room, a phone capture of two landscape clips (`docs/specs/S4-phone-capture.md`; the four
recordings and the chain in `docs/runbooks/phone-capture.md` §10). Each number below is read from the pulled
file under `out/kaggle/living_room/` or `out/capture/living_room/` named in the results page
`docs/results/living_room.md`, or from the acceptance report `docs/results/living_room.acceptance.json`.
Thresholds are unchanged and stay `[estimate]`. ADR-039 is split (2026-12-07): ADR-041 (accepted) is the measurement record, ADR-044 (it supersedes ADR-042) holds the contract changes
and the recommendations; the owner accepted its B1 to B4 on 2026-12-09 (ADR-045). Its part C (the four measured thresholds, the form of
`S4.real_reloc_position`, drivable floor, a displacement criterion for `M2.mjcf_settles`) was written up as ADR-047 (proposed) and ruled by the
owner on 2026-12-11 (ADR-048, accepted): C1a to C1d A (the four thresholds stay logged `[estimate]`), C2 B, C3 E, C4 B.
The CPU check for C3 E ran (ADR-048's note of 2026-12-12): with the coverage mask joined after inflation the stage's seed samples 2 of 20
goals, so E is not built and option B (a coverage setting for this place) is next. B's setting is used in the separate verification campaign.
Accepting the record accepts neither S4 nor a threshold and makes no logged gate binding.

**Original acceptance verdict of `fail`** (16 pass, 1 fail, 6 pending, 1 exception, 9 not in scope).

- **Binding `M4.planning` fails, and no episode ran.** In all four arms the evaluation asked for 20 goals and
  skipped all 20 (`n_requested_goals` 20, `n_skipped_goals` 20, `n_goals` 0). The 0.0 is a reading from zero
  episodes; the page prints "0 / 0" and "nan from nan". Measured in a local diagnosis on the proxy v3
  program with the stage's settings (0.1 m cells, inflation 0.35 m, coverage `min_frac` 0.1), 2026-12-04
  (its text: `out/diagnosis/living_room/plan-eval-free-floor/`): the coverage mask keeps 56.52 m² of the grid, box footprints, walls and cells outside the 129.36 m² floor
  polygon take 23.37 m² of that, and the free floor shrinks with inflation as below. The evaluation's
  sampler (start and goal 1.0 to 3.0 m apart, 50 tries) gave 0, 0 and 1 of 20 episodes for seeds 0, 1 and 2
  on the stage's grid, and 20 of 20 without the coverage mask or without inflation. Ruling of 2026-12-04:
  a measured result of this place; nothing tuned, nothing run again.
  Correction of 2026-12-07 (ADR-043): a rate from zero completed episodes is not a measurement. The stored
  report keeps its `fail` and its 0.0 as recorded on 2026-12-04; `world2 acceptance` on the same evidence now
  reads `M4.planning` `pending` with the reason "not measurable: 0 of the 20 required goals completed" and a
  null value (checked into a scratch directory, nothing regenerated). Whether this place can be planned in
  at the stage's clearance is still unanswered by a measurement.

  | inflation (m) | free floor (m²) | pieces | largest piece (m²) |
  |---|---|---|---|
  | 0 | 33.15 | 13 | 19.33 |
  | 0.05 and 0.10 | 19.42 | 23 | 5.60 |
  | 0.15 and 0.20 | 8.17 | 27 | 1.43 |
  | 0.25 and 0.30 | 3.06 | 18 | 0.92 |
  | 0.35 and 0.40 (the stage) | 0.72 | 6 | 0.43 |

- **C3 B, a coverage setting for this place (built 2026-12-12).** `configs/scene/living_room.yaml` sets
  `coverage_min_frac: 0.005` under `rollouts` and under `jepa_plan_eval`. `tests/test_living_room_coverage.py`
  holds the two equal and holds every other scene, and `blocked_motion` on every scene, on the stage default 0.1.
  The owner authorised one private free-T4 campaign after preflight. The original report stays intact.
  Why 0.005 (a CPU sweep on the downloaded
  proxy v3 output, ADR-048's note of 2026-12-12; measured): at or under 0.006 the stage's seed samples 20 of 20
  goals. At 0.005 the mask blocks 17.2 % of the grid (63.6 % at 0.1), the planning grid keeps 20.52 m² free in
  20 pieces (the largest 7.36 m²), seeds 0, 1 and 2 sample 20, 18 and 20, and executed A* reaches 20 of 20 on
  seed 0. The price (measured): at every setting that samples 20, 76 to 85 % of the free floor lies under the
  default cut (at 0.005, 15.81 of 20.52 m²), floor the capture saw thinly (62 Gaussians per m² below 0.3 m,
  against 1377 on open floor above the cut). A CPU render check from that floor (2026-12-12; 24 positions and 4
  headings per band; not gate evidence) split the 1,980 cells that 0.005 adds by their own density against the
  cut's reference: 0.1 and above, so freed only because they lie within the robot's clearance of thinner floor
  (B, 399 cells); 0.02 to under 0.1 (C2, 951); under 0.02 (C1, 630). Measured there: the median hole share is
  zero in every band; 6 % of C2's frames and 15 % of C1's are over 5 % see-through, against none from kept floor
  and none from B; over all frames the comparison of B and of C2 with kept floor is inconclusive (Cliff's delta of
  the hole share, B −0.03 and C2 +0.00, each 95 % interval spanning zero; C1 +0.16, interval +0.06 to +0.27), and
  in the two middle image bands C2's interval lies above zero (+0.09 and +0.07); C2's frames are far less sharp
  (median Laplacian variance 0.2 against 41.7) and show more opaque content on open floor that the program lacks
  (0.55 of it against 0.26). Its limits: SH0 colour on the CPU renderer, not
  the stage's gsplat with full SH; still poses, not driven rollouts; 72 cells of kept floor as the control; no
  captured frame to compare against. Inferred from it: the renders give no reason to cancel the run. Where
  the robot drove can be read after the run, but on this proxy that reading cannot show whether added floor
  carried the plan (below). Rollback: delete the two keys.

  Reading the run by where the robot drove (`src/world2/eval/drive_breakdown.py`, built 2026-12-12; the stage's only
  change is the record `replay_inputs`, below): `uv run python -m world2.eval.drive_breakdown --run <pulled
  artifacts/jepa_plan_eval/living_room> --proxy <its proxy folder> --out <a file outside the repo>` writes
  `world2.drive-breakdown/2` (2026-12-28: `/1` had no `run_status`, `complete` or `metrics_*` flags). It reads only the
  run's `metrics.json` and `manifest.json` and the proxy's `scene_program.json`, `splats.pt` and `manifest.json`.
  It reads one finished run (`read_run_record`, `docs/01` §6): a folder whose manifest reads `failed` or `running`,
  or that has no `metrics.json`, is refused with the status and its error, and a refusal writes nothing; the record
  of a run before a rerun is kept under `_history/<n>`, and `--run` may name that folder (`docs/02` §4). A manifest
  written since 2026-12-28 records the sha256 of its `metrics.json` (`metrics_sha256`): a file that hashes otherwise
  is refused, and the output reads `verified.metrics_sha256` true. A manifest from before has no hash. Its run is
  read when every value the manifest copied from `metrics.json` matches and at least one is a scalar
  (`manifest_scalars`; `verified.metrics_scalars` true, `metrics_sha256` false, and a caveat that the per-goal
  records are not covered), and refused when one differs or the manifest copied no scalar. Copied scalars tie the
  file to the manifest; they do not prove the per-goal records or the manifest's `config` belong to the same run. A
  `metrics_sha256` that is not 64 lowercase hex digits, a manifest that is not a JSON object, a `metrics` key that is
  not a JSON object, a status that contradicts `complete` (`done` with `complete` false, `partial` without it false),
  or a run manifest whose `config` is missing or not a JSON object (the replay would use the defaults) is refused
  (exit 2). `--out` may not lie in the run's folder, the proxy's, the stage folder above a `_history` entry, or any
  `_history` folder, in any letter case, through any link, and may not be a symbolic link or another name (a hard
  link) of a file the tool reads. The path counts by where it lands, read both as spelled with its `..` steps folded
  and as the disk resolves it, so `<run>/../breakdown.json` is the file beside the run folder. The report is written
  at the place that was judged, the folder as the disk resolves it and the name as given, so a spelling through a
  folder that does not exist (`<run>/_history/0777/../../../b.json`) creates no folder on the way, and a link
  spelled through one (`missing/../link.json`) is refused as the link itself is. An `--out` that names a
  folder is refused. A `partial` run (the budget left goals
  unexecuted or an ablation unrun) is read as itself, with `complete` false and a caveat. The proxy's manifest
  must read `done` or `partial`, and a proxy folder without `splats.pt` is refused. The tool hashes and loads the same
  bytes of `scene_program.json` and `splats.pt`, then hashes both again with the proxy's `manifest.json` and refuses
  when one changed while it read them.
  The run stores each episode's start, goal, start heading and actions, not its positions, so the tool drives the
  actions again with the executor's rule (each action held for the encoder's tubelet, that many simulator steps of
  1/fps s) and refuses unless the replay gives the stored steps, success, blocked moves, distance travelled, final
  and closest distance and final pose; it also refuses a proxy folder whose commit or scene is not the run's. A run
  whose `metrics.json` holds `replay_inputs` (`world2.replay-inputs/1`: the executor's `fps` and `tubelet` and the
  sha256 of the proxy's `scene_program.json` and `splats.pt`) is replayed with its own fps and tubelet; a
  `--tubelet` that differs, or a proxy file whose hash differs, is refused, and the output reads `verified` true
  for `timing` and `proxy_content`. `jepa_plan_eval` writes that record (`docs/01` §6.5); a run from before it has
  none, the stored ones included: the tool then assumes fps 12 (`planning_success`'s default, which `plan_protocol`
  does not override) and tubelet 2 (`--tubelet N` sets another), matches the proxy by commit and scene only, and
  says so: `verified` false for
  both, and `caveats` that name the assumed timing, the unchecked proxy content (two proxy outputs of one commit
  can differ and both pass the replay) and that the replay cannot tell tubelets apart on an episode that never
  moves. Each position (the start and every simulator step) falls in one band: A, free in the planning grid built
  with the stage file's own cut (the default floor); else B, C2 or C1 by its column density against the default
  cut's reference, as in the render check above. On the proxy v3 output its bands of the 0.005 grid hold the
  render check's counts (A 72, B 399, C2 951, C1 630 free cells; measured). Per episode it gives `n_steps`,
  `default_free_step_frac` (the share of positions in A) and the band counts; per planning block (`planning`,
  `planning_gt`, `planning_head`, `planning_noreloc`), the number of episodes and the success rate of those wholly
  on default floor (`default_floor`) and of those with any position on added floor (`added_floor`), and the mean
  share. The split describes where episodes drove; it cannot show whether the added floor carried the plan. An
  episode that starts on added floor is on added floor, and on the original `living_room` proxy (v3) the default grid keeps 72 cells, so
  nearly every admissible start lies below the default cut and the default-floor group is too small to compare
  (review of 2026-12-13). Success on added floor that is mostly C1 or C2 is the place to look again at the render
  check's limits. A block with no
  completed episode reads `measurable: false` with null rates, never 0.0 (ADR-043): on the stored run all four
  blocks read so (20 of 20 skipped; measured), with `verified` true only for `metrics_scalars` (its 12 copied
  scalars match) and four caveats (measured 2026-12-13, with a proxy folder that holds `splats.pt`). With no scene
  override the split is `trivial` (every position A).

  What the split can show on the original proxy (v3). Measured on the CPU on 2026-12-13 and again on 2026-12-28,
  with the planning stage's grid and sampler and executed A*, at 0.005 and seed 0. No learned planner ran. The
  later runs (f1214, r1217, r1218 and t1218) built other proxies, and these numbers do not describe them.
  - **The default-floor group is empty or fails.** Default floor is 72 cells in 7 pieces. The largest is 0.43 m²
    and 1.03 m across, and goals are drawn 1 to 3 m from their start. One of the 20 episodes starts on default
    floor. Its goal lies 0.70 m from the edge of the nearest default-floor cell, and success needs the robot
    within 0.5 m of the goal. So `default_floor` holds at most that one episode, which cannot succeed without
    leaving default floor (inferred from the executor's rule).
  - **The band shares follow the draw.** 14 of the 20 starts and 18 of the 20 goals lie in C2 or C1. Executed A*
    reaches all 20 goals and puts 413 of its 453 positions there. Of the 293,192 ordered start and goal pairs
    the sampler can draw, 2.6 % start on default floor and 83.4 % start on floor under the default cut. In a
    random draw of 4,000 of those pairs, 81 % of the A* routes have at most a fifth of their cells in A or B. A
    high share of C1 and C2 therefore says where the episodes were drawn, not what the planner chose.
  - **What the success rate means.** `M4.planning` at this setting is success on mostly thinly captured floor. It
    does not show success on well-captured floor, and it is not comparable with room or garden, which plan at the
    default cut. With 20 goals the rate is also coarse: 10 successes have a 95 % Wilson interval of 0.30 to 0.70.
  - **The seed matters without `fill_missing_goals`.** The original sampler draws all 20 goals on 555 of the seeds
    0 to 999, seed 0 among them. On the other 445 `M4.planning` would read `pending` (ADR-043; inferred).
    `living_room` now fills missing goals (ADR-058).

  The breakdown is a reading aid, not gate evidence; nothing in the register or the evidence map reads it.
  Rollback: delete the module and its test.

- **The M4 gates that pass say less here.** `M4.latent_gain` 0.3798, `M4.pose_error` 0.06706 m,
  `M4.critic_auroc` 0.8404 and the logged `M4.blocked_auroc` 0.9599 were measured on rollouts whose motion is
  confined to those pieces (stopped 46 % of frames, blocked 11.5 %, mean speed 0.137 m/s; the coverage mask
  blocks 63.6 % of the grid). The critic's wrong-actions kind reads 0.5511, near chance.
- **`M2.mjcf_settles` passes, with a caveat.** The settle check is deterministic and stays under its
  penetration and speed limits, but object 51 moves 1.489 m and object 25 moves 0.114 m during the settle
  (`sim_sanity.moved`). `M2.mask_iou` passes narrowly (median 0.511 against 0.5).
  Since ADR-048 (C4 B) the logged gate `M2.settle_displacement` reads the largest of these distances against
  0.05 m `[estimate]`. A report made again from the same evidence reads it `fail` at 1.4886 m (object 51); the
  stored `living_room` report has no row for it. The room and garden reports made again on 2026-12-12 at `f977b87`
  carry the row: room `fail` at 0.3844 m (object 11), garden `pass` at 1.3e-05 m. No scene's status changes.
- **Logged `S4.real_reloc_position` fails; rotation passes.** 40 of 71 held-out frames, started 0.10 to
  0.25 m and 5 to 12° from the COLMAP pose; fine pass 0.1 m / 5°; no `gain_offset`.

  | arm | median position (m) | median yaw (°) | worst (m / °) | within 0.1 m and 5° |
  |---|---|---|---|---|
  | real (the gates) | **0.2242** (≤ 0.1: fail) | **3.299** (≤ 5: pass) | 0.567 / 10.89 | 0.175 |
  | control_rendered (render at the reference in place of the photo) | 0.2316 | 3.246 | 0.588 / 7.10 | 0.225 |
  | control_no_offset (photo, started at the reference) | 0.000 | 0.00 | 0.137 / 0.00 | 0.95 |

  The rendered control misses the position limit by about as much as the real photos, so the error cannot
  be put on the photos alone: the search from an offset start fails on its own render. This does not show
  that capture quality has no effect, because the splat, the cameras and the proxy behind the control come
  from the same capture, and a photo effect smaller than the search error cannot be seen in this test
  (reading corrected 2026-12-07, ADR-041). Ruling of 2026-12-04: no re-run with `gain_offset`.
  Since ADR-048 (2026-12-11, the owner's ruling C2 B) the position gate is judged only when the rendered control
  meets the same limit (`control_key: arms.control_rendered.median_position_m`); a control that misses, or one
  that is absent or not a number, reads `pending` with the reason. On the stored evidence it reads `pending`
  ("control misses the limit: arms.control_rendered.median_position_m is 0.2316, not <= 0.1"; a reading on the
  CPU, held by a test). The stored acceptance report keeps `fail` at 0.2242 and is not regenerated. The
  rotation gate carries no control and still passes at 3.299°.
- **`S4.registered_frac` 0.9262** (565 of 610; ≥ 0.9: pass, logged): one model, OPENCV, 9.92 px largest
  distortion, undistorted, valid area 0.9730, 61,405 points, reprojection 0.638 px.
- **`S4.gpu_hours` 2.254** (≤ 6: pass, logged), by the eval report's rule: the sum of `metrics.seconds` ÷
  3600 over the stages whose `configs/kaggle/<stage>.yaml` names an accelerator (recon 0.2018, proxy 0.1427,
  rollouts 0.2064, jepa_features 0.0690, jepa_train 1.1919, jepa_plan_eval 0.0584, reloc_real 0.3835).
  Beside it, not in it: the two failed proxy sessions took 435.1 s (0.1209 h, kernel v1, killed for memory)
  and 598.7 s (0.1663 h, kernel v2, settle check failed), 0.2872 h together, from their logs.
  Since ADR-045 (2026-12-09) the gate is judged only on a complete sum: `pending` when a declared stage with an
  accelerator has no manifest (the total is then a lower bound), or when the report names no declared chain. The
  stored report lists five stages under `gpu_hours.not_found` (`refiner_probe`, `refiner_train`, `refiner_eval`,
  `edit`, `blocked_motion`); none is in the chain `configs/evidence/living_room.yaml` declares, so 2.254 is the
  sum over every accelerator stage of the declared chain (last-session stage time inside the kernel, not the
  spend) and the stored evidence reads pass under the rule too (a reading on the CPU, held by a test; the stored
  acceptance report is unchanged). A value read under a gate exception is held to the same condition.
  Since ADR-048 (2026-12-11, building ADR-046) a report that holds `gpu_hours.chain` is also judged only when that
  chain names the `stages` of the evidence map it is judged with, compared as sets: a stage in only one of the two
  reads `pending` ("declared chain changed since the report"), before the list's own reason. The stored report has
  no `gpu_hours.chain`, so nothing is compared and it reads pass at 2.254 as before (held by a test).
- Pending: `M0.check_green`, `M1.ply_opens`, `M1.resume_steps`, `M1.resume_psnr`,
  `M3.silhouette_alignment`, `M3.throughput`. Exception: `M3.depth_alignment` (ADR-024 dense profile). Not
  in scope: `M4.blocked_motion`, the three M5 gates, the four S3 gates and `S4.scale_error` (v1.1).
