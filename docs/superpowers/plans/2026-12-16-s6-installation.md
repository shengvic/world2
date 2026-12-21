# S6 managed 360° installation — implementation plan

> **For agentic workers** — Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` on authorized implementation. Steps are checkboxes.

**Status** — Sprints 1 and 2 verified on synthetic fixtures. [Sprint 2 T4 measurements](../../results/s6-sprint2.md) cover supplied poses. [Sprint 3](../../results/s6-sprint3.md) passed on synthetic inputs. [Sprint 4](../../results/s6-sprint4.md) verifies the synthetic report and handoff. The field rehearsal and installation remain open. **Last updated** — 2026-12-21 (ADR-072 and ADR-073). **Related** — [Sprint overview, compute and completion rules](2026-12-16-capture-sprints.md)

**Goal** — Install one measured zone internally for the project owner, preserving flat outputs. Under [ADR-054](../../../memory/DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16) the zone is the living room. The [complex-zone claim](../../05-prd.md#proposed-zone-definitions) is untested.

**Architecture** — Convert the stitched video into pinhole views at ingest. Use `views.json` to track common source frames and valid pixels through reconstruction and evaluation. Keep poses in `cameras.json` and reuse the S5 viewer bundle.

**Tech stack** — Python 3.11+, NumPy, OpenCV, pycolmap, PyTorch, gsplat, SAM 2, pytest and private Kaggle jobs.

**Spec** — [S6 §§4–10](../../specs/S6-360-footage.md#7-acceptance-criteria) · [S4 §6.6](../../specs/S4-phone-capture.md#66-scale-check) · [PRD H and §8](../../05-prd.md#8-definition-of-done)

## Global constraints

- Apply the [shared rules](2026-12-16-capture-sprints.md#global-constraints) and [change checklist](2026-12-16-capture-sprints.md#team-and-completion-rules) to every task. Run the failing test first. Keep remote CPU regression batches separate from the local release record.
- The lead integrates `src/world2/stages.py`, CLI and config changes. Paths beginning with `common/`, `capture/`, `recon/`, `proxy/`, `viewer/` or `eval/` below are relative to `src/world2/`. New interfaces, tests and output files below are proposals.
- A confirmed stitched MP4 is the v1.0 input. Keep raw `.insv` decoding and learned masking outside these sprints. A stitched panorama, the benchmark named Mip-NeRF 360 and an S4 flat clip have distinct evidence requirements.
- Preserve flat defaults, OpenCV axes, `wxyz`, z-up, object IDs, reproducible seeds, the pose contract and program v1. Keep capture free of eager GPU imports. Treat new numbers as diagnostics pending ADR review.
- Validate the [proposed settings](../../specs/S6-360-footage.md#61-scene-file) on synthetic data. Values marked `[estimate]` require confirmation before acceptance.

## Review focus

1. An ambiguous 2:1 clip bypasses the shape check through a reporting-only preflight or supplied poses. Stop before ingest in Task 1.
2. A frame appears twice with different filenames. Keep one source identity in Tasks 2–3.
3. Invalid pixels contaminate neighbouring samples after resize or windowed scoring. Check losses and metrics in Task 4.
4. A stationary camera produces many views and apparent registration. Reject unsupported geometry in Tasks 5–6.
5. A replay from another revision or a reduced coverage boundary appears complete. Reject it in Task 9.

## Sprint 1

**Deliverable** — A deterministic synthetic export with calibrated views and verifiable parent identities. S6-R1–R3, S6-A1–A3.

### Task 1 — Resolve the projection before decoding through the flat path

**Files** — Create `capture/projection.py` and `tests/test_s6_projection.py`. Update `capture/settings.py`, `capture/source.py`, `capture/preflight.py`, `src/world2/cli.py`, `src/world2/stages.py` and `configs/capture.yaml`.

**Interface** — `resolve_projection(source: Path, declared: str, evidence: ProjectionEvidence) -> Literal["pinhole", "equirectangular"]`. Use a typed record for dimensions, metadata projection, documented provenance and export hash. Invalid evidence raises `CaptureRejected` with an actionable reason.

- [x] Add `test_projection_matrix` for ordinary flat, confirmed spherical, declared flat 2:1 with documented provenance, missing or contradictory evidence, a forced-flat sphere, and raw `.insv`. Exercise both `capture-check` and capture execution, including `preflight=report` and supplied poses.
- [x] Run `uv run pytest -q tests/test_s6_projection.py` and observe the current rejection of supported spherical input or missing resolver.
- [x] Resolve projection before any flat resize or optional preflight. Aspect within 2% of 2:1 is a candidate. Require evidence. Reject ambiguous and unsupported combinations with export instructions. Preserve the existing flat path. Until camera solving is ready, block downstream completion for a sphere.
- [x] Rerun the module with `tests/test_preflight.py tests/test_capture_no_torch.py tests/test_multi_clip.py`. Require the expected route and no frame writes for rejected inputs. Review the S6 §6.2 changes and prepare `Capture: resolve projections before flat ingest`.

### Task 2 — Cut views and preserve source identity

**Files** — Create `capture/panorama.py`, `capture/views.py`, `tests/test_s6_views.py` and `tests/s6_fixtures.py`. Reuse `capture/synthetic.py`, `capture/ingest.py` and `common/camera.py`. Integrate the synthetic export through the lead.

**Interfaces** — `cut_views(panorama: np.ndarray, layout: ViewLayout) -> Iterator[CutView]` and `write_views(index: ViewIndex, path: Path) -> None`. Each crop records name, yaw, pitch, intrinsics, source frame and mask fraction. The private source record binds export SHA-256, original frame index, original source hash, decoder, dimensions, exact sampling order, layout and mask settings. Validate `world2.views/1` on read.

Agree the shared identity before parallel work. In the [S6 §6.3 example](../../specs/S6-360-footage.md#63-cutting-views), `p000120_v00.jpg` belongs to panorama `p000120`. Resolve this label through the capture manifest to the original decoded frame index and export digest. Do not confuse sequential sample numbers with decoder indices. As a fixture, let both `p000120_v00.jpg` and `p000120_v01.jpg` map to original frame 480 of one digest. Both must enter the same split. A different export with index 480 is a different group.

- [x] Write `test_direct_view_agreement` and `test_repeatable_export`. Render a synthetic SimRoom sphere and independently render reference cameras at its centre. Include a seam crossing, horizontal and downward views. A zero-error match may report infinite PSNR in the test only.

```python
assert len(views) == 12
assert all(v.fx == pytest.approx(480) and v.fy == pytest.approx(480) for v in views)
assert all((v.cx, v.cy) == (480, 480) and v.distortion == 0 for v in views)
assert min(per_view_psnr_db) >= 35  # proposed per-view target [estimate]
assert first_names == second_names and first_index_bytes == second_index_bytes
assert first_crop_sha256s == second_crop_sha256s
```

- [x] Run `uv run pytest -q tests/test_s6_views.py`. Confirm the cutter and index do not yet satisfy the assertions.
- [x] Freeze the sampled source indices before filtering. Implement S6 §6.3 using rotations of OpenCV rays, horizontal wrap, vertical bounds and area sampling for downscaling. Start with eight level and four downward views, 90° field of view and 960 px squares. Retain original frame numbers. Record skipped or fully dropped samples.
- [x] Rerun both Sprint 1 modules on a private CPU worker when available. Compare each crop independently with its direct render, check deterministic names and bytes, and verify a changed export invalidates the manifest. Review S6 §§6.1–6.3 and prepare `Capture: derive calibrated views from stitched panoramas`.

## Sprint 2

**Deliverable** — Source-level hold-out and valid-pixel processing across training and evaluation. S6-R5, R6 and part of R8. S6-A5, A6 and the relevant A13 controls.

### Task 3 — Make validation independent of the training panoramas

**Files** — Update `capture/views.py`, `recon/dataset.py`, `eval/recon_resume.py` and the training and real-photo evaluation call sites in `src/world2/stages.py`. Add `tests/test_s6_split.py`.

**Interface** — `split_views(index: ViewIndex, val_every: int) -> ViewSplit` returns the ordered training and held-out names, distinct source keys and a digest. Group by `(export_sha256, original_frame_index)` in sampled order before discarding views. For a confirmed flat scene preserve image-index splitting.

- [x] Reproduce the [December 16 check](../../../memory/SESSION_LOG.md#2026-12-16--s6-implementation-order-and-split-check) in `test_whole_panorama_split` with 120 ordered sources, 12 views each and stride 8. Check repeated filenames, reordered crop rows, duplicated identities, missing mappings, empty support and a planted overlap.

```python
assert len(old_train_groups & old_val_groups) == 120
assert (len(split.train), len(split.val)) == (1260, 180)
assert (len(split.train_groups), len(split.val_groups)) == (105, 15)
assert split.train_groups.isdisjoint(split.val_groups)
```

- [x] Run `uv run pytest -q tests/test_s6_split.py` and confirm the current image-index route leaks sibling views.
- [x] Require the index on a declared spherical capture. A missing file must never silently select the flat split. Enforce one parent per cut view, persist the split digest and invalidate incompatible resume state. Validate camera names against the retained, registered subset.
- [x] Run the new module and `tests/test_recon_resume_validation.py`. Require zero overlap and a failed validation on the planted leak. Review S6 §6.6 and prepare `Recon: hold out complete panorama groups`.

### Task 4 — Exclude the operator and stick from every image consumer

**Files** — Update `capture/panorama.py`, `capture/colmap.py`, `recon/dataset.py`, `recon/losses.py`, `recon/train.py`, `recon/eval.py`, `proxy/segment.py` and `proxy/lift.py`. Cover the downstream proxy, naming and localization stages, including their input checks. Add `tests/test_s6_masks.py` and `tests/gpu/test_s6_sprint2.py`.

**Interface** — `valid_pixels(rays: np.ndarray, mask: MaskSettings) -> np.ndarray` produces a Boolean valid-pixel mask for each view. Extend `PosedImage` with an optional `valid: torch.Tensor | None`. Only flat captures may omit masks.

- [x] Write `test_invalid_pixels_invariant` and `test_mask_policy`. Assert equal losses, gradients, scores and valid-pixel counts after changing only invalid pixels. Require zero gradients there. Cover resize, SSIM window boundaries, missing masks, no valid support and an operator sector made unreliable by stabilization.
- [x] Run `uv run pytest -q tests/test_s6_masks.py` and demonstrate the existing unmasked difference.
- [x] Start with a 35° nadir cone and optional stable yaw sector. Skip above 50% masked `[estimate]`. Store masks beside frames and include their hashes and support. Exclude invalid features and segmentation pixels. Prevent interpolation and windowed metrics from mixing masked content into valid samples. Specify the support rule in an ADR. Leave unsupported metrics unavailable until verified.
- [x] Rerun the suite including `tests/test_s6_split.py`. Verify a fully masked source remains in the denominator. Exercise the CPU trainer and both mask consumers on fixtures. Verify the gsplat path on an authorized T4 before field use. Recheck the GPU smoke kernel if dependencies change. Review S6 §6.5 and prepare `Recon: apply spherical validity masks end to end`.

## Sprint 3

**Deliverable** — Register groups in one model, exercise independent scale recovery and rehearse the capture stage. S6-R4, R7–R9 and the synthetic part of R11. S6-A4, A7–A9, A13 and the synthetic part of A11. Record synthetic completion separately if Q11 is open.

### Task 5 — Solve shared camera centres and count original panoramas

**Files** — Create `capture/rig.py` and `tests/test_s6_rig.py`. Update `capture/colmap.py`, `capture/sparse_model.py` and `capture/registration.py`. Preserve flat matcher behavior.

**Interfaces** — `pairs(index: ViewIndex) -> list[tuple[str, str]]` and `summarize_groups(index: ViewIndex, model: SparseModel, metres_per_unit: float | None) -> GroupReport`. Record translated support, solved IDs, retained directions, seam errors, multi-view counts and centre residuals.

- [x] Write `test_registration_denominator`, `test_rig_centres` and `test_no_translation`. Include repeated crops, failed samples, fully masked groups, competing models and a stationary spin. For 120 original sources, assert 108 unique supported groups meet 90% `[estimate]` and 107 miss it. Adding crops to a solved group cannot change the numerator.
- [x] Run `uv run pytest -q tests/test_s6_rig.py`. Confirm the existing image-count result cannot satisfy these cases.
- [x] Use fixed undistorted PINHOLE intrinsics. Pair neighbouring directions, like directions across nearby sources and loop candidates. Verify the installed pycolmap rig API with known rotations and zero offsets. If independent poses are needed, retain the fallback mode and reason. Calculate spread only for groups with multiple solved views. Record units and group count. Never claim metric spread without measured scale.
- [x] Rerun the module and `tests/test_capture_registration.py`. Verify exact common centres in the rig fixture and known residuals in the noisy fixture. Review the definition of centre spread and choice of largest supported model before rehearsal. Prepare `Capture: register and count source panoramas`.

### Task 6 — Check movement, view quality and scale

**Files** — Update `capture/preflight.py`, `configs/capture.yaml` and `src/world2/stages.py`. Create `eval/scale_check.py` and `tests/test_s6_geometry.py`. Reuse `proxy/metric_scale.py` and the S4 transform.

**Interface** — `check_length(observation: LengthObservation, cameras: dict[str, Camera], world_T_recon: np.ndarray) -> ScaleResult`. Store endpoint observations, source groups, positive tape value with units, estimated metres, relative error and status.

- [x] Write `test_preflight_boundaries` and `test_independent_scale`. At 90° field of view, use source widths 2,556, 2,560 and 3,840 for 639, 640 and 960 effective pixels. Assert fail, warn and no resolution warning respectively. Seed a stationary pan and a translated walk. Test known 1 m geometry against 1 m and 2 m references, missing units and two views from one centre.
- [x] Run `uv run pytest -q tests/test_s6_geometry.py` and confirm the absence of spherical preflight and scale outcomes.
- [x] Follow S6 §6.7. Warn below 960 effective pixels or above 30% masked, fail below 640 or above 50% `[estimate]`. Check usable motion and overlap. Report corrective action. Set scale from measured camera height. Triangulate each endpoint from distinct translated centres and transform with `world_T_recon`. Use `abs(estimate - reference) / reference`. Invalid evidence stays pending. Retain a genuine miss.
- [x] Apply [S6 §6.8](../../specs/S6-360-footage.md#68-the-run-and-its-gates) separately to each opening used in a simulated clearance decision. Test a pass on global scale with a width error above 2 cm `[estimate]`, an occluded edge and a borderline lower bound. Mark each unresolved. A width check alone never certifies passage.
- [x] Rerun with `tests/test_preflight.py tests/test_lens.py tests/test_multi_clip.py`. Compare existing flat outputs, including camera names, calibration and frame content. Require `make check` and `make e2e-cpu` for A8. Review the error calculation and prepare `Capture: validate spherical preflight and held-out scale`.

### Task 7 — Rehearse an approved export on a private CPU worker

**Synthetic part verified.** [Kaggle CPU](../../results/s6-sprint3.md) ran the
proposed layout on worker-generated footage. The field steps below remain open.
The provisional budget is unchanged.

**Files** — Update `capture/source.py`, `src/world2/stages.py` and `docs/runbooks/kaggle-run.md`. Add `tests/test_s6_rehearsal.py`. Keep approved files and the private rehearsal manifest outside Git.

**Interface** — `resolve_reviewed_export(mount: Path, expected_sha256: str) -> Path` accepts one explicitly approved, digest-matched input. The local registry stays authoritative. Preserve its original identity privately without needing the shared drive on the worker.

- [x] Test `test_wrong_mount_refused`, `test_hash_mismatch_before_decode` and `test_rehearsal_capture_only` with synthetic mounts. Reject an absent or ambiguous input. Require a private CPU kernel with no benchmark dependency and zero downstream submissions.
- [x] Run `uv run pytest -q tests/test_s6_rehearsal.py`. Demonstrate the missing mount resolver, then implement the verified resolver and rerun until green. Inspect manifests and logs for raw paths or identifiers. Review the runbook and prepare `Capture: verify private rehearsal inputs`.
- [ ] **Field decision** — Resolve PRD Q11 for an existing registered stitched export. Confirm the owner has inspected every direction and authorized the transfer and job. If only derived files may travel, keep the raw clip local and use a separately permitted preparation path. If no eligible route exists, keep A9 pending and continue synthetic work. Do not assume a new recording.
- [ ] **When authorized**, run capture only. Inspect the manifest, source fraction, seam error by yaw, centre spread and units, mask stability, COLMAP time and output identity. Decide rig or measured fallback, layout, sample budget and remaining verification needs. Missing scale limits this result to an engineering rehearsal.
- [ ] After rehearsal, before the full run, consider an **optional** small 360°/phone comparison only with separate authorization. Compare opening accuracy, missing area and effort. Reconsider the approach if the advantage is unclear. Keep the full comparison in v1.1.
- [x] Revisit the provisional ≤ 6 GPU-hours `[estimate]` for S6. Up to 120 × 12 = 1,440 views `[estimate]` before masking differ from [f1214](../../runbooks/living-room-verification.md#9-work-completed-and-time-used), with 610 phone frames and 3.0707 h on a different chain. Record the retained view count and projected runtime. An increase requires an ADR.

## Sprint 4

**Deliverable** — One private site revision and independently inspectable evidence. S6-R10–R12 and R16. S6-A10–A12 and A14, plus all previous criteria. Synthetic handoff fixtures can proceed before field approval.

Keep the second room and viewer variants on hold pending independent measurement of original v3 object 20 (date: owner to set) and an owner decision. A new living-room walk needs its own authorization, camera height and taped reference. A result relying on C3 B must name the ADR-054 exception. Check the [v1.0 closure plan](../../04-roadmap-and-risks.md#what-happens-next) separately. It includes the FR-E8 paired A* report on goals reached, path changes and refusals, without a performance gate.

### Task 8 — Qualify an integrated scene

**Files** — Update `eval/report.py`, `src/world2/stages.py`, `docs/03-eval-plan.md` and the S6 runbook section. Add `tests/test_s6_report.py`. Create one reviewed scene config and associated evidence map when eligible, with opaque identifiers and no private paths. Record the protocol in `memory/DECISIONS.md` when agreed.

**Interface** — `installation_summary(manifests: dict[str, dict], scale: ScaleResult) -> dict` must account for every stage, source group, valid held-out support, scale status, measured costs and dependencies.

- [x] Add `test_incomplete_chain_pending`, `test_spherical_report_identity` and `test_report_privacy`. Drop one duration, swap a source digest, remove the split identity and inject a private path in separate fixtures. Each must block a successful handoff.
- [x] Run `uv run pytest -q tests/test_s6_report.py`. Observe the missing report behavior. Implement the summary, identify spherical input explicitly and report unmasked support. Rerun with `tests/test_s4_report.py tests/test_acceptance_report.py`. Preserve existing thresholds and the archived phone verdict.
- [ ] **Before a T4 request**, inspect the rehearsal, confirm the permitted measured zone, camera height, independent tape reference, privacy, protocol, device allocation, available quota and authorized budget. Validate full source and input identities. Reject stale outputs. Scope the job to the [declared nine-stage chain](2026-12-16-capture-sprints.md#where-each-job-runs) without a refiner.
- [ ] **When authorized**, run the default pipeline with just the new scene configuration. Check resumability and generated M1–M4 evidence. Require at least 90% of sampled panoramas registered in one supported model, exact rig centres or a verified fallback median spread at most 2 cm, independent length error at most 10% and the provisional chain target of ≤ 6 GPU-hours `[estimate]` reviewed at rehearsal. These targets remain proposed. A missing input stays pending. A measured miss remains visible.
- [ ] Inspect authorized downloaded outputs by hash. Generate the numbers-only report, update the relevant results and documentation from the same evidence and record the outcome. Prepare `Eval: trace a managed installation to its checked reports`. Keep S4 acceptance independent of S6.

### Task 9 — Verify what the reviewer receives

**Files** — Create `src/world2/installation.py` and `tests/test_installation.py`. Reuse `viewer/bundle.py`. Document the handoff in `docs/specs/S6-360-footage.md` and the private operating instructions.

**Interface** — `validate_revision(record: SiteRevision, root: Path) -> RevisionCheck` verifies the S6 §6.11 site record, including evidence, rights, approved extent and deliverable hashes, operator time, retakes, cost and opening checks. `SiteRevision` is the input contract for [Sprint 5](2026-12-16-s6b-phone-pilot.md).

- [x] Write `test_wrong_replay_rejected` and `test_coverage_cannot_shrink_silently`. Assert a mismatch, missing permission, visible operator, hidden gap, unsupported clearance, missing effort or cost record, or unverified scale prevents approval. Confirm that a rejected candidate leaves the active reference unchanged.
- [x] Run `uv run pytest -q tests/test_installation.py`. Confirm absence of the reviewer checks. Implement them and rerun. Preserve the requested boundary, any narrowed extent and omitted area, observed, masked, inaccessible and unknown zones, plus a reason and next action for each gap.
- [ ] **Field acceptance** — Have an operator follow S6 §5. A reviewer opens the private S5 replay, checks reference length, opening errors, gaps, operator time, retakes and cost, verifies program and bundle hashes, then records a dated simulation-only decision. Require a privacy check of tracked reports. Reconcile all S6-A1–A14 and record remaining blockers separately from v1.0 release sign-off.
- [ ] Apply the common completion checklist, review the site record with the Sprint 5 owner and prepare `Installation: validate private coverage and replay identities`. Keep the actual site package outside version control.

## Required evidence by task

The task numbers refer to this plan. Keep a criterion open until its complete evidence is reviewed.

| Requirement | PRD | Tasks | Acceptance checks | Evidence |
|---|---|---|---|---|
| S6-R1 | FR-H1 | 1, 6 | S6-A1, S6-A8 | Projection decisions and unchanged flat fixture outputs |
| S6-R2 | FR-H2 | 2 | S6-A2 | Per-view analytic calibration and direct-render comparison |
| S6-R3 | FR-H1, FR-H4 | 2, 3 | S6-A3, S6-A5 | Deterministic sidecar, source hashes and split digest |
| S6-R4 | FR-H3 | 5, 7, 8 | S6-A4, S6-A9, S6-A10 | Rig or fallback result, centre spread and measured units |
| S6-R5 | FR-H4 | 3 | S6-A5, S6-A13 | Disjoint source keys with a planted leak caught |
| S6-R6 | FR-H5 | 4, 5, 9 | S6-A6, S6-A13, S6-A14 | Support counts, masked-pixel invariance and operator review |
| S6-R7 | FR-H7 | 1, 6 | S6-A1, S6-A7, S6-A13 | Resolution boundaries, movement and corrective guidance |
| S6-R8 | FR-H6 | 5, 8 | S6-A10, S6-A13 | Unique source counts with failures retained |
| S6-R9 | FR-H6 | 7 | S6-A9 | Inspected capture-only rehearsal manifest |
| S6-R10 | FR-H6 | 8 | S6-A10, S6-A12 | Generated private scene chain, report and ADR |
| S6-R11 | FR-H9 | 6, 8 | S6-A11 | Held-out length from translated centres and separate opening-width controls |
| S6-R12 | FR-H6 | 9 | S6-A14 | Operator walkthrough and annotated gaps |
| S6-R16 | FR-H9 | 9 | S6-A14 | One private revision with program, replay, approved extent, operator time, retakes and cost |
