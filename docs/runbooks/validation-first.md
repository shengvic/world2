# Validation-first audit

- **Status:** clean planning, independent critic, controlled resume, opt-in dense depth and throughput pass; scene reliability next
- **Last updated:** 2026-12-29 (review state of `M3.silhouette_alignment`), 2026-11-17
- **Related:** docs/03-eval-plan.md, docs/specs/S1-audited-baseline.md, configs/gates.yaml, docs/superpowers/plans/2026-11-09-validation-first.md

## Environment and baseline

Run from the repository root:

```bash
uv sync --frozen
make check
make e2e-cpu
```

The user installed the locked dependencies. `make check` now passes Ruff, mypy,
489 CPU tests and `docs-check` (2026-11-16, S1 closure); the full CPU pipeline completes.
On 2026-11-12 it was 153 tests (one GPU test deselected); those logs are
`out/validation/smoothing-full-check.log` and `out/validation/e2e-smoothing.log`.
The tiny e2e planner is a smoke diagnostic, not a model-quality gate.
For a dependency-light subset only:

```bash
PYTHONPATH=src python3 -m pytest --noconftest -o addopts='' \
  tests/test_acceptance_metrics.py tests/test_split_integrity.py \
  tests/test_validation_reporting.py
```

This focused run does not replace the full suite or prove the pipeline gates.

## Acceptance report (gate register)

`world2 acceptance` measures every gate of `configs/gates.yaml` against one scene's evidence and
writes `<out>/<scene>.json` and `.md` (schema `world2.acceptance/1`, spec S1 §5.3). The evidence
map `configs/evidence/<scene>.yaml` names each source file relative to the evidence root (default
`out/`) or the repository; every value is recorded with the file's path, SHA-256 and key. A key is a dotted path; a
`*` segment (with a `reduce`) takes every child, and a numeric segment such as `attempts.0` indexes a
list (out of range means missing, so the gate is pending).

```bash
uv run world2 acceptance --scene simroom                # out/acceptance/simroom.{json,md} + docs/results copy
uv run world2 acceptance --scene simroom --no-docs      # no docs/results/<scene>.acceptance.json
uv run world2 acceptance --scene simroom --verify       # re-hash the evidence of the existing report
uv run world2 acceptance --scene simroom --require-clean  # refuse a dirty working tree
make acceptance SCENE=simroom
```

Exit status: 0 pass, 1 fail, 2 pending (missing evidence is never pass); 3 for a configuration
error (malformed register, exceptions or map; an exception whose ADR is missing or not accepted;
`--require-clean` on a dirty tree), which writes nothing. `--verify` writes nothing, prints each
gate whose evidence file changed or is missing and exits 1 on any mismatch, else 0. The docs copy
has no evidence `path`. `make e2e-cpu` writes `out/e2e/validation/synthetic-acceptance.json` (proxy
program against the ground truth, no cameras) and then runs the report with
`configs/evidence/simroom.e2e.yaml` (only `M2.simroom_recovery` is in scope); `make` fails unless it
passes. `configs/evidence/simroom.yaml` is the full SimRoom map. Since the dense-profile run v1 was pulled
(2026-11-16, below), `M3.depth_alignment` reads `exception` there and in the room and garden reports
(which take it from the reference scene). `M3.silhouette_alignment` passes on the owner's attestation of
2026-12-29 and returns to `pending` if the attested file changes. A run in which any view has no finite median leaves
`worst_view_median_m` undefined, and the gate then reads `pending`, not `fail`.

## Dense depth profile (M3.depth_alignment, ADR-024)

`configs/validation/synthetic-dense.yaml` holds the protocol of the 2026-11-12/13 depth-filter run:
SimRoom at 256 × 192 with the robot removed, untextured proxy assets at 0.03 m spacing,
`renderer_eps2d: 0.05`, the 16 SimRoom cameras with no object moved and then every fourth camera
with object 2 moved to (1.5, 0.7, 0.45); 20 views, each held to a median depth error below 0.02 m.
The stage `synthetic_dense_alignment` (scene `simroom`, no upstream; `world2.eval.dense_alignment`)
reads that file and nothing else for these values. A stage config, scene config or `-o` override
that names a profile key fails the stage before it renders; any other change from
`configs/synthetic_dense_alignment.yaml` is recorded in `overrides`. The stage renders the 20 views
twice, at the renderer's default smoothing (0.3) and at the profile's (the renderer takes `eps2d`
through its constructor), and writes `metrics.json` with `profile {path, sha256, values}`,
`overrides`, `commit`, `renderer`, `device`, library `versions`, `n_views` and, for `default` and
`dense`, `eps2d`, `pass_views`, `worst_view_median_m`, `min_object_iou` and `per_view`.

The gate's default reads `default.worst_view_median_m`; the ADR-024 exception in
`configs/gate_exceptions.yaml` reads `dense.worst_view_median_m` and names the profile. That
measurement counts only when the run recorded the SHA-256 of the committed profile file and an empty
`overrides` list (spec S1 §5.2); otherwise it is missing with the reason, and the report records
the profile path and hash in the exception block. The CPU tests run the stage code on a tiny
profile; the committed profile is run once on a Kaggle T4 with gsplat, as the 2026-11-13 figures were:

```bash
uv run world2 kaggle src                     # snapshot of the committed tree as world2-src
uv run world2 kaggle push --stage synthetic_dense_alignment --scene simroom --pin world2-src=<N>
uv run world2 kaggle status --stage synthetic_dense_alignment --scene simroom --poll 60
uv run world2 kaggle output --stage synthetic_dense_alignment --scene simroom \
  --dest out/kaggle/synthetic_dense_alignment/simroom
uv run world2 acceptance --scene simroom     # then the room and garden reports, and world2 docs-sync
```

If the run does not give 20 of 20 the gate stays `pending` or `fail`; the profile is not edited to
make it pass (spec S1 §9), and the owner is told.

Result (2026-11-16): kernel `shengruan/world2-synthetic-dense-alignment-simroom` v1, `world2-src` v58
at commit 70f0b10, Tesla T4, `overrides` empty. Dense profile: 20 of 20 views, worst median
0.017452 m; default smoothing: 8 of 20, worst 0.023625 m. Pulled to
`out/kaggle/synthetic_dense_alignment/simroom/`; its `metrics.json` SHA-256 and the profile SHA-256
are recorded in the reports, where `M3.depth_alignment` reads `exception` (ADR-024, `dense-profile`).

## Synthetic acceptance

The 96×72 smoke images registered no cameras in COLMAP. Use a sufficiently detailed
capture for pose acceptance; keep a failed reconstruction visible. Run COLMAP in
a separate process on macOS: importing both Torch and pycolmap loads conflicting
OpenMP libraries in this environment.

An independent textured ray-box fixture at 320×240, generated by
`out/validation/render_pose_reference.py`, registered 52/52 views with 11,318 points.
It uses the SimRoom geometry with fixed world-space procedural texture; COLMAP
receives only images, no ground-truth camera parameters. Median aligned error is
**0.000984 m / 0.0167°**, passing the original pose limits. This validates the pose
estimation path on that reference, not registration from the coarse smoke splats.
Reproduce the successful pose measurement with:

```bash
OMP_NUM_THREADS=1 uv run python out/validation/render_pose_reference.py
OMP_NUM_THREADS=1 uv run world2 colmap out/validation/pose-reference/images \
  --out out/validation/pose-reference/colmap
uv run python -m world2.eval.acceptance \
  --pred-program out/validation/e2e-audited/artifacts/proxy/simroom/scene_program.json \
  --truth-program out/validation/e2e-audited/artifacts/capture/simroom/gt/scene_program.json \
  --pred-cameras out/validation/pose-reference/colmap/cameras.json \
  --truth-cameras out/validation/pose-reference/truth-cameras.json \
  --out out/validation/synthetic-acceptance.json
```

The script and generated inputs are local audit artifacts under ignored `out/`.
The following smaller smoke command remains useful for reproducing the failed
low-resolution registration attempt:

```bash
uv run world2 colmap out/e2e/artifacts/capture/simroom/frames/images \
  --out out/validation/colmap
uv run python -m world2.eval.acceptance \
  --pred-program out/e2e/artifacts/proxy/simroom/scene_program.json \
  --truth-program out/e2e/artifacts/capture/simroom/gt/scene_program.json \
  --pred-cameras out/validation/colmap/cameras.json \
  --truth-cameras out/e2e/artifacts/capture/simroom/cameras.json \
  --out out/validation/synthetic-acceptance.json
```

The exit status is 0 for pass, 1 for failure, 2 for missing measurements. Omitting
both camera arguments records the pose gate as pending. Camera poses are aligned
by matched image names using a positive-scale, proper-rotation similarity
transform. Registration coverage is reported separately. Never substitute the
capture's ground-truth cameras for COLMAP predictions.

Object recovery requires both 3D IoU ≥ 0.5 and matching class, for ≥ 80% of the
truth objects. Geometry-only recovery is reported separately. The previous
regression test's 50% threshold is not evidence that the 80% acceptance gate passed.
A failing gate must be diagnosed; do not lower it to match the output.

The revised reconstructed SimRoom pipeline recovers **7/8 objects (87.5%)**.
CPU reconstruction now preserves its 20 cm sampling metadata; the synthetic
minimum of ten points retains the small objects. Coarse Gaussian mask fringes
made unrestricted refinement distort otherwise accurate boxes (8/8 before,
4/8 after refinement). SimRoom alone bounds refinement to 5 cm translation,
10% size and 0.1 rad yaw. Real-scene defaults are unchanged. These are fixture
settings, not evidence of improved real-scene recovery.

CPU checkpoint resume preserves Adam and view-sampling state, and passes the
0.1 dB comparison plus exact parameter and step-count checks. This small regression
does not establish the 2k-step GPU interruption gate. A preliminary independent
ray/box depth comparison on the coarse capture found 0.181 m median error, above
0.02 m; dense rendering and the full M3 alignment gate remain open.

## Training isolation and compatibility

New predictors require at least two usable rollouts for `split: rollout`; there
is no silent fallback to window splitting. Normalization is fitted only to
frames used by training windows, then stored in the checkpoint. Every evaluation
consumer must use that checkpoint normalization rather than feature `norm.json`.

Checkpoints record training/validation rollout names, split parameters, and a
hash of feature/action/label contents. Resume rejects absent or changed provenance
or normalization. Historical checkpoints remain loadable for evaluation, but
must not seed the new clean-training run: choose a fresh output/kernel suffix.
`independence_verified` requires matching provenance and no evaluated rollout
in the training set. A split label alone is insufficient evidence.

## Remaining step 1 work

- Complete dense splat render alignment and GPU resume/throughput evidence.
- Clean room planning, executed A*, ablations and feature-fingerprint verification are complete.
  The follow-up independent critic passes; the original mixed-clip result remains historical.

Executed A* now uses the same start, goal, heading, collision grid and frame budget
as CEM, with true-pose feedback explicitly identified. Arrival is scored on every
executed frame. The smoke run measures A* 1/2 and CEM 0/2; neither is a real-scene
navigation acceptance result. Legacy `astar_success_rate=1.0` remains labeled as
reachability when its artifact lacks the new execution marker.

## Prepared clean room experiment

`out/validation/source-package/` contains the exact working source, a per-file
SHA-256 manifest, and private dataset metadata. Its identity is
`9b7b60364150440fb60ba530627e389aab4ab7c2+worktree.754ab8c5d3ed0519`.
The generated training kernel uses `train.split=rollout`, a fresh
`-clean-20261109` suffix, room rollouts `-v6` and features `-v6`; it mounts no old
predictor. Source dataset version 1 is pinned. This avoids `git archive HEAD`,
which would omit these uncommitted changes.

The user launched the script from a network-enabled terminal on 2026-11-10.
Kaggle reports `world2-jepa-train-mipnerf360-room-clean-20261109` as **COMPLETE**.
The user downloaded the artifacts; checkpoint and metrics were inspected locally.
Do not launch duplicate training. The command used was:

```bash
zsh out/validation/launch_clean_training.sh
```

The script verifies the archive, creates a private source dataset, waits for it
to become ready, and pushes a T4 training kernel with a three-hour timeout. It
does not overwrite the historical source dataset or model kernel. After completion,
pull its artifacts and run planning evaluation against this exact checkpoint;
training completion alone does not close the validation step.

### Verified training output (2026-11-10)

The downloaded `metrics.json`, `state.json` and checkpoint all report 16,000 steps
and completion. The checkpoint loads, has finite weights and normalization, matches
the prepared source identity, and records 270 training / 30 validation rollouts
with no shared names. Normalization scope is `training_frames`; the metric and
checkpoint provenance records agree. Artifact checks are saved in
`out/validation/clean-room-checkpoint-audit.json`.

| Measurement | Result | Gate |
|---|---:|---:|
| Held-out prediction error reduction at h=4 | 35.01% (0.580 vs copy-last 0.892) | ≥30%: pass |
| Held-out pose error at h=6 | 0.0652 m / 2.04° | position <0.30 m: pass |
| Held-out blocked-motion AUROC | 0.9614 | ≥0.80: pass |
| Blocked precision / recall at 0.5 | 0.781 / 0.716 | diagnostic |
| Validation windows | 630 from 30 rollouts | disjoint recorded identities |
| Training-stage time | 4,189.6 s (~69.8 min) | measured |

These are the downloaded run's held-out metrics, not locally recomputed scores.
The upstream feature fingerprint cannot yet be recomputed locally because the
feature dataset was not downloaded. The completed GPU evaluation reports a matching fingerprint against its mounted
features; this was not recomputed locally. Offline blocked AUROC does not establish closed-loop collision detection.

### Verified planning and critic evaluation (2026-11-11)

The generated `world2-jepa-plan-eval-mipnerf360-room-clean-1111` kernel mounts
source version 1, the clean checkpoint, room proxy, and rollouts/features `-v6`.
It retains the 20-goal protocol, re-localisation and no-re-localisation/head/true-pose
ablations, and measures executed A*. Kaggle rejected the original 52-character
title with HTTP 400: "The title cannot exceed 50 characters." The replacement
title and ID use 48 characters; execution code and input references are unchanged.
The launcher and local kernel generator now reject oversized titles before submission.
This host-side check does not require a new GPU source snapshot. The user launched
version 1 on 2026-11-11; a live status check confirms **COMPLETE**. The user downloaded
manifest, metrics and log, now inspected locally. Do not submit a duplicate. The command used was:

```bash
zsh out/validation/launch_clean_evaluation.sh
```

The launcher checks the local checkpoint SHA-256 and generated input references
before pushing the T4 evaluation with a 5,400-second timeout.

The manifest matches the frozen training source and references the clean predictor.
GPU evaluation reports matching feature-content provenance and independent rollout
validation (30 rollouts, 630 windows); the window-split diagnostic explicitly overlaps
training. Local checks reconcile per-goal counts, success distances, identical goals
across ablations, A* execution markers and its 80-frame limit. Audit:
`out/validation/clean-room-evaluation-audit.json`.

| Measurement | Result | Interpretation |
|---|---:|---|
| Dead-reckoned planning + re-localisation | 20/20 (100%) | ≥50% gate passes; radius 0.5 m |
| Executed A* with true-pose feedback | 16/20 (80%) | Same goals/frame budget; distinct controller |
| No re-localisation / learned heading / true pose | 19/20 / 20/20 / 20/20 | No goals skipped |
| Independent prediction improvement / h6 position | 35.01% / 0.0652 m | Training results reproduced |
| Critic mean AUROC | 0.8833 | ≥0.8 aggregate threshold; not independent holdout |
| Critic wrong-action AUROC | 0.6511 | Weaker than shuffle/reverse (both ≈0.999) |
| Closed-loop blocked AUROC / recall | 0.4652 / 0 | Offline 0.9614 does not transfer |

The critic samples the first 200 clips, including training rollouts; the top-level
`validation_independent` flag applies to rollout prediction/pose/blocked metrics,
not this critic. It also does not evaluate refined videos or teleported objects.
Closed-loop blocked recall is zero in all four protocols; the main run has only
5 positive labels in 278 scored predictions. Its 14 blocked simulation moves are a
different count. Step 2 must diagnose this failure rather than trust 98.2% accuracy.
Stage time is 2,220.2 s (37.0 min); log reports kernel stage exit after 2,305 s.
Training plus evaluation stage time totals about 1.78 T4-session hours, not billing.

## Masked naming option

`name_objects -o background=mean` replaces pixels outside each selected segment
with the mean foreground colour, preserving the foreground and source images.
Default `background=original` retains historical behavior; missing masks retain
the projection-box fallback. Synthetic naming tests pass, but real garden naming
precision still requires a fresh CLIP run and contact-sheet review.

Steps 2–5 remain queued in the approved order. Step 4 requires an actual phone
photo/video path; the benchmark scenes cannot stand in for that validation.


## Remaining GPU checks prepared (2026-11-11)

The critic now selects only checkpoint-recorded validation rollouts after verifying
feature/label content and training-frame normalization. Its clip limit applies after
filtering. Legacy diagnostics explicitly report independence as false. No new critic
quality score is claimed until the prepared run completes.

GPU reconstruction checkpoints now include Adam, exponential LR schedule, MCMC
strategy state and NumPy/CPU/CUDA random state. Old weights-only checkpoints remain
usable as models but cannot resume this training protocol. A changed training
configuration also requires a fresh output directory. The audit starts from room
capture points, runs 7,000 steps continuously, kills a separate process immediately
after its 2,000-step checkpoint, resumes to 7,000, and verifies a completed rerun takes
no extra step. Acceptance remains a final PSNR difference of at most 0.1 dB.

The independent surface reference intersects rays with the actual rectangular floor,
walls and oriented object boxes (including moved objects); it adds no ceiling. Dense
alignment checks use 256×192 views and spacings 0.20/0.08/0.03 m, with 0.03 m fixed
as the acceptance measurement. Missing predicted depths count as infinite errors.
The depth threshold remains 0.02 m; silhouette IoU and proxy/seg agreement are reported
for inspection, with visual review still required.

Prepared private kernels use source dataset `shengruan/world2-validation-src-20261111/1`:

- `world2-validation-room-1111`: independent critic, dense alignment, GPU resume.
- `world2-throughput-room-1111`: fresh room 1,000 × 64 frames, RGB/depth/proxy/seg,
  256×192, with no previous rollout outputs mounted. The four-hour deadline includes
  bootstrap. As in historical records, the gate uses T4 session wall time; the report
  separately records GPU count and allocated GPU-hours.

Source hashes and launchers are under ignored `out/validation/`; archive contents
include both audit payloads. The launch script verifies source hashes and pinned
metadata, records upload identity and submission receipts, and refuses duplicate
submissions. Run the shorter audit first:

```bash
zsh out/validation/launch_remaining_validation.sh
kaggle kernels output shengruan/world2-validation-room-1111 -p out/validation/remaining-gpu-results
```

Once those results are inspected, the prepared throughput command is:

```bash
zsh out/validation/launch_remaining_validation.sh throughput
kaggle kernels output shengruan/world2-throughput-room-1111 -p out/validation/throughput-results
```

The first audit has now been measured, as recorded below; throughput remains queued. Step 1 is open.


## Downloaded remaining-check results (2026-11-11)

`world2-validation-room-1111` v1 completed on a T4 (Torch 2.11.0+cu130).
The downloaded manifest matches source `9b7b60364150440fb60ba530627e389aab4ab7c2+worktree.7365454bcaf0e8f6`.
Local audit `out/validation/remaining-gpu-audit.json` verifies the critic's exact
30 checkpoint-held-out names, source identity, checkpoint counters and metric arithmetic.

| Measurement | Result | Outcome |
|---|---|---|
| Independent critic mean AUROC | 0.8578 on 30 unseen rollouts | ≥0.8 passes |
| Critic shuffle / reverse / wrong actions | 0.9967 / 0.9922 / 0.5844 | Action discrimination remains weak |
| Depth at 0.03 m splat spacing | Per-view median 0.0110–0.0236 m; 8/20 below 0.02 m | Fails declared all-view check |
| Dense depth coverage / proxy-seg pixel agreement | 100% / 100% on every view | No missing-depth or proxy-ID mismatch |
| Resume final steps | Full / resumed / completed no-op all 7,000 | Step bookkeeping passes |
| Resume held-out PSNR | 32.0232 vs 31.8698 dB; difference 0.1535 dB | >0.1 dB: fails |

The final checkpoints contain all six Adam states at step 7,000, scheduler epoch
7,000 and both CUDA generator states. This does not prove numerical equivalence.
The separate full and interrupted training logs already differ at step 100, before
the step-2,000 interruption. Thus the failed PSNR comparison includes pre-existing
training-run variability; the cause cannot yet be assigned solely to checkpoint restore.
The GPU work took 1,084.6 s, including 976.7 s for the resume comparison.

The 0.20/0.08/0.03 m sweep shows decreasing depth error as sampling gets finer.
This motivates a density diagnosis, not changing the depth threshold or claiming
production alignment has passed. Original and moved preview images were inspected;
the numeric depth failure remains decisive.

A follow-up diagnostic is prepared under `world2-validation-diagnose-room-1111`,
using the same pinned source dataset and a separately hashed embedded audit payload:

- Keep the exact checkpoint from a continuous run at step 2,000 and continue it to 7,000.
- Restart twice from byte-identical copies of that checkpoint; check restored state
  before updates and compare all three final PSNRs. This isolates restart effects
  from variation in independently trained prefixes. It does not replace the failed gate.
- Measure 0.015 m splat spacing on the same 20 views, as a diagnostic only. Defaults
  and the earlier 0.03 m acceptance result remain unchanged.

The shared-prefix subprocess workflow passes its CPU smoke test with zero PSNR
difference; actual CUDA behavior remains unmeasured. Launch from the local terminal:

```bash
zsh out/validation/launch_gpu_diagnostics.sh
kaggle kernels output shengruan/world2-validation-diagnose-room-1111 -p out/validation/gpu-diagnostic-results
```

Keep throughput queued until these failures are understood. Step 1 remains open.


## Shared-prefix and finer-spacing diagnostic inspected (2026-11-12)

`world2-validation-diagnose-room-1111` v1 completed in 1,478.6 s. Downloaded outputs
match the frozen source and payload SHA-256. The actual shared checkpoint file hash
matches both restart receipts; all three runs use identical evaluation cameras and
training configurations and finish at 7,000 steps. The audit is saved as
`out/validation/gpu-diagnostic-audit.json`.

| Comparison | PSNR / difference |
|---|---:|
| Continuous run | 31.9386 dB |
| Restart A from shared step-2,000 state | 31.9494 dB; difference 0.0108 dB |
| Restart B from that same state | 32.0133 dB; difference 0.0746 dB |
| Restart A versus B | 0.0639 dB |

Both restarts report exact restoration of optimizer, schedule, strategy and RNG
state before further updates. All controlled PSNR differences are below 0.1 dB.
This supports run variability contributing to the earlier independent-prefix
failure; it does not guarantee every independently trained run meets the tolerance.
The original 0.1535 dB failed comparison remains recorded. No checkpoint repair is
justified by the current evidence.

At 0.015 m sampling, depth passes 16/20 views, improving from 8/20 at 0.03 m, but
still fails the unchanged 2 cm criterion. Failing per-view medians are 2.167 cm
(original corner_00), 2.104 cm (corner_01), 2.060 cm (corner_02) and 2.092 cm
(moved corner_00). Increasing sample density alone has not resolved alignment.

A controlled CPU slanted-plane reproduction isolates projected-Gaussian smoothing:
with spacing 0.015 m, median absolute error is 3.188 cm at `eps2d=0.3`, versus
1.307 cm at `eps2d=0.05`, while minimum accumulated opacity remains above 0.995.
At spacing 0.03 m the corresponding errors are 3.059 and 1.896 cm. Geometry, camera
and scoring are unchanged. This is a small CPU diagnosis, not a full-scene GPU pass.
Artifacts: `out/validation/diagnose_depth_filter.py` and `depth-filter-diagnosis.json`.

Upstream gsplat exposes this smoothing term as `eps2d` (default 0.3); the checked
CUDA kernel and our reference both sample pixel centers with +0.5, so a half-pixel
convention mismatch was ruled out for that implementation.
Sources: [gsplat rasterization](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/rendering.py),
[CUDA rasterizer](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/cuda/csrc/RasterizeToPixels3DGSFwd.cu).

A depth-only GPU experiment compares `eps2d` 0.3/0.05 at spacings 0.03/0.015 m on the
same 20 views. It saves reference/predicted depth arrays, segmentation, corner RGB/proxy
previews and RGB changes relative to the default. It uses the existing pinned source,
no training and no real-scene input mounts. Production defaults remain unchanged.

```bash
zsh out/validation/launch_depth_filter.sh
kaggle kernels output shengruan/world2-depth-filter-room-1112 -p out/validation/depth-filter-results
```

The initial launch attempt from this session failed at Kaggle authentication DNS.
The user subsequently launched and downloaded the experiment; results follow.


## Depth-filter GPU results and explicit renderer option (2026-11-12)

`world2-depth-filter-room-1112` v1 completed on T4 with gsplat 1.5.3 in 252.6 s.
Its pinned source is `worktree.7365454bcaf0e8f6`; embedded payload SHA-256 is
`bd659fa78c6555320097271c97cd7ecba030c9c861f7947257c13ac318a86623`.
Downloaded arrays and metrics are under `out/validation/depth-filter-results/`;
`depth-filter-audit.json` records independent recomputation of all 80 case/view arrays.

| Spacing | eps2d | Views below 2 cm | Worst per-view median |
|---|---|---|---|
| 0.03 m | 0.3 | 8/20 | 2.3625 cm |
| 0.03 m | 0.05 | **20/20** | **1.7452 cm** |
| 0.015 m | 0.3 | 16/20 | 2.1670 cm |
| 0.015 m | 0.05 | **20/20** | **1.0020 cm** |

At 0.03 m / 0.05, depth coverage and proxy/seg pixel agreement are 100% in every view.
Maximum per-frame RGB MAE against default smoothing is 0.00139 on a 0–1 scale.
Original corner00 baseline/candidate RGB and moved corner00 proxy previews were
visually inspected; this is not a review of every frame or of real-scene appearance.
Use the less dense 0.03 m profile for this synthetic fixture. The 2 cm threshold,
reference geometry, camera poses and historical failed outputs remain unchanged.

Both renderer implementations now accept `eps2d`, for example
`GsplatRenderer(eps2d=0.05)`. Stage configuration exposes `renderer_eps2d: 0.05`.
Defaults remain 0.3, including real-scene rendering and reconstruction training.
The GPU experiment used a controlled override of frozen source; the newly integrated
API has CPU regression and adapter coverage, not a fresh CUDA execution of this revision.
Ruff, mypy, 153 CPU tests and full CPU e2e pass; independent review found no issues.

Next, launch the already prepared throughput kernel with
`zsh out/validation/launch_remaining_validation.sh throughput`.
It measures fresh room 1000 × 64 frames including bootstrap in session wall time,
with allocated GPU-hours reported separately. It intentionally retains the pinned
20261111/1 source and default real-scene renderer; it does not measure performance
of the opt-in synthetic profile. Step 1 remains open until throughput is measured.


The throughput launch attempt verified the archive and upload identity, then could not
resolve `api.kaggle.com` during dataset readiness checks. The launcher was interrupted
before submission; no throughput receipt was created. Run the command above locally.


## Throughput verified (2026-11-12)

The user launched and downloaded `world2-throughput-room-1111` v1. The audit matches
both the kernel log and stage metrics; the manifest matches the pinned source
`9b7b60364150440fb60ba530627e389aab4ab7c2+worktree.7365454bcaf0e8f6`.
All archived source hashes were rechecked. Local verification and artifact hashes:
`out/validation/throughput-verification.json`.

| Measurement | Result |
|---|---|
| Completed rollouts / rendered frames | 1,000 / 64,000 (64 each) |
| Modes / resolution | RGB, depth, proxy, segmentation / 256 × 192 |
| Bootstrap | 60.46 s |
| Workload | 2,796.38 s |
| Total measured session | **2,856.84 s = 47.61 min** |
| Hardware / allocated GPU-hours | 2 × Tesla T4 / **1.587** |
| Four-hour throughput gate | **Pass** |
| Worker exit codes | 0 / 0 |

The remote audit checks every rollout's render metadata. Individual media files
were not downloaded or decoded locally. The reported session interval starts at
kernel bootstrap and ends after workload export/metadata counting; Kaggle's later
notebook-to-HTML conversion and platform output publication are outside that timer.
The log agrees on workload completion and contains no worker failure.

This completes the planned validation measurements. Proceed to Step 2: masked
naming, closed-loop blocked-head diagnosis and garden re-localisation. This is not
an unconditional pass for all historical/default configurations: the original
independent-prefix resume failure and default-smoothing depth failures remain;
controlled shared-prefix resume and the opt-in dense synthetic profile pass.
Fresh phone capture and edit/refiner quality remain later roadmap work.

The CLI's filename filter still lists every output page. A first download was
rate-limited; increasing page size to 200 successfully retrieved the audit and log.
No GPU job rerun was required.
