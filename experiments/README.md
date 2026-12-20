# Phone verification and room edit tools

- **Status** — Research tools for the phone campaign, repair checks and room studies. Product defaults are in `configs/`.
- **Last updated** — 2026-12-19
- **Related** — [Results, decisions and CPU reproduction](../docs/runbooks/living-room-verification.md), [Kaggle runbook](../docs/runbooks/kaggle-run.md), [PRD §8](../docs/05-prd.md#8-definition-of-done)

All commands run at the repository root. Keep private files under `out/`. None of these entry points
uploads data or submits a remote job. The f1214 campaign used the same immutable World2 code as
capture. The [repair checks](#december-repair-checks) used separate workspaces with recorded changes.

## Local work

| Script | Inputs | Output |
|---|---|---|
| [route_guidance.py](route_guidance.py) | Planning and proxy directories, optional paired `guide.json` and unguided `control.json` on the original run | Replays the CEM commands, checks the route constraint and measures a direct-command control. [S4 instructions](../docs/runbooks/living-room-verification.md#check-route-guidance) |
| [goal_diagnosis.py](goal_diagnosis.py) | Completed planning and proxy directories, optional paired clearance and waypoint trials | Replays the seeded drives and A* baseline. Checks reversals, turns, obstructions and changed actions. Cell groups and object IDs identify repeated blocks without coordinates. |
| [reloc_comparison.py](reloc_comparison.py) | The [grid](../docs/runbooks/living-room-verification.md#diagnose-navigation-and-check-real-photos) or [depth v1](../docs/runbooks/living-room-verification.md#check-the-photo-retries) baseline, paired and disjoint `real-reloc.json` files | Checks the map, view fingerprints, seeded starts, frame coverage and summary arithmetic. Emits errors and counts with hashes, including paired gains and losses for depth v2. |
| [goal_sampling.py](goal_sampling.py) | Completed proxy and optionally the planning metrics | Counts eligible ordered pairs and replays the 50-try draw. Checks that `fill_missing_goals` preserves distinct episodes and fills available slots. `--legacy` reproduces the [earlier audit](../docs/results/living_room.floor.md#reproduction-and-scope). `--default-cut` adds the 0.1 control. [Verify all four arms](../docs/runbooks/living-room-verification.md#check-the-goal-panel-on-a-new-proxy) with `--plan-metrics`. Writes no coordinates or drive scores. |
| `height_sweep.py` | Original living room proxy v3 | Height and coverage comparisons over 100 seeds, with a second scoring pass on fixed C3 B goals. |
| `single_room.py` | Same proxy and an unused output directory | Private panel, hashes, predictions and a blank form. With `--common` use the distinct shared-endpoint control. With `--challenge` draw targeted disagreement and edit cases after both original panels are frozen. With `--measurements` apply independent readings to a fixed panel. |
| `mask_support.py` | Candidate capture, proxy and saved SAM 2 masks | Replays the assignment of every Gaussian. Checks the registered mask score before comparing it to the exported geometry. Use `--sampling` to compare view selection at a fixed fitting budget. |
| `observed_edit.py` | Original v3 proxy, matching cameras and the three original frozen panels | Run with `python -m experiments.observed_edit`. Verifies mask ownership for 20 and 64. Creates a separate 24-pair edit on 20, checks both endpoints and distinguishes coverage from geometry. |
| `room_survey.py` | A folder containing the panels produced above | Two shuffled CSVs under `survey/field/` and a separate analyst key. Use `--reference` for object 20, under `reference/survey/`. Use `--challenge` only for the supplementary object 64 panel. Preserve each generated key with its panel. |
| `simroom_controls.py` | SimRoom CPU artifacts and the direct review produced by `world2.eval.silhouette_alignment` | Checks segmentation playback, common geometry, and image resolution on the same 64 poses. |
| `simroom_ownership.py` | The original SimRoom profile with an untouched exclusion band | Substitutes known labels or geometry to diagnose the original 64 frames. |
| [`simroom_surfaces.py`](simroom_surfaces.py) | Two CPU workspaces with their own `review.json` and matching splat rows | Verifies the saved renders, separates measured geometry and ownership changes on the original poses, and checks 24 unseen views. See the [commands](../docs/runbooks/living-room-verification.md#simroom-surface-fit-and-ownership). |
| [`simroom_diagnosis.py`](simroom_diagnosis.py) | The same pair with capture, reconstruction and proxy artifacts | Compares projected, visible and rendered masks and traces the [extra corner pixel](../docs/results/simroom.diagnosis.md) through CPU training. |

## Private run and offline verification

The session directory contains `snapshot/` (the unchanged tree used by the local capture),
`world2-src.tgz` (that tree under `world2/`), `freeze.json` and `phone/artifacts/capture/living_room/`.
The freeze file lists file hashes in `files`, the SHA-256 of their sorted compact JSON in `sha256`,
the tarball digest in `archive`, and the base commit plus `+worktree.` and the first 16 hex digits
of the file manifest hash in `source`. It includes the runtime modules, configs, project metadata,
the base README and the directional-colour CUDA test. The marker distinguishes uncommitted changes
from the base commit. Preserve the original archive to retain its exact compressed bytes.

`phone_campaign.py` checks the freeze and capture and creates a new `jobs-<tag>/` directory.
It packages only the prepared inputs and three diagnostics. Its preflight guard is deliberately
specific to the approved recording. `phone_kernel.py` is the generated job template. The private
metadata for each job pins dataset versions. A new tag and new upstream jobs prevent mixing outputs
from other runs. Kaggle resolves upstream kernel names to their current output. Check version 1
on every run and inspect the recorded sources again after the report.

* `phone_resume.py` observes one normal reconstruction, interrupts an independent worker, then
  checks two recoveries of the same primary checkpoint in separate workspaces. Extra workers are
  removed after their measurements and logs are saved.
* `phone_colour.py` verifies all saved parameters and evaluates the original, aligned and old-basis
  render on each held-out view before learning.
* `phone_workload.py` checks a full isolated session including all depth and segmentation shapes,
  both video container headers and allocation time. The 300 training rollouts stay separate.

For an offline audit retain the local inventory, the returned dataset and metadata in
`jobs-<tag>/remote-input/`, and each returned script and service metadata in
`jobs-<tag>/provenance/<role>/`. Place the matching `job-evidence.json` and the files it lists
in `remote/<role>/` with their relative paths intact. For the diagnostic on supported objects also
pull `masks.json` and `masks.npz` from the build's proxy directory. The roles are `build`, `names`, `learn`,
`budget` and `report`. Check a role as soon as its output is available. Once all are present,
compare each primary stage's source and metrics with the downloaded files.
`phone_audit.py` applies the strict report writer's conversion to the raw inputs
and checks the resulting values and exact `nonfinite_nulls` paths, including the
capture and real-photo summaries. A score can be undefined when only one class
was observed, as on the [r1218 true-pose control](../docs/results/living_room.r1218.md#verification-and-scope).

```sh
R=out/diagnosis/world2-closeout-20261214
uv run python experiments/phone_audit.py "$R" --tag f1214 --role build
uv run python experiments/mask_support.py "$R"
uv run python experiments/mask_support.py "$R" --sampling
uv run python experiments/phone_audit.py "$R" --tag f1214
uv run world2 acceptance --scene living_room --evidence-map "$R/comparison-maps/living_room.yaml" \
  --attestations "$R/comparison-maps/attestations.yaml" --evidence-root out --out "$R/candidate-acceptance" --no-docs
uv run world2 acceptance --scene living_room --out "$R/candidate-acceptance" --verify --no-docs
uv run python experiments/acceptance_progress.py "$R"
```

The last command re-scores all four original maps and then substitutes the verified phone candidate.
It writes `progress.json` and both sets of phone results under the private run directory. Each binding ID
gets its worst applicable status. The second count includes distinct scene results but counts each
shared repository and synthetic result once. A missing ID or conflicting shared result stops the comparison.

Generate a private report with the new evidence in its own directory. The source report includes
camera and trajectory details. Keep both the JSON and rendered page under `out/`.

```sh
uv run world2 report --scene living_room --out "$R/candidate-acceptance/report.md" \
  --json "$R/remote/report/artifacts/eval/living_room/report.json" \
  --acceptance "$R/candidate-acceptance/living_room.json" \
  --eval-kernel shengruan/world2-eval-living-room-f1214 --eval-version 1 \
  --evidence-map "$R/comparison-maps/living_room.yaml" --evidence-root out
```

Use the candidate attestations file for the changed phone PLY. An approval on the old bytes cannot
validate the new file. The archived record remains in `configs/attestations.yaml`. Acceptance exit codes are 0 for pass, 1 for fail, 2 for pending and 3 for a configuration
or execution error. Verification of the hashes alone says nothing about the numerical verdict.

## Replay the measurements without another GPU job

Use the original proxy for the drive recorded by each run. In the commands below `R` is the private
campaign directory above. For f1214 use the build's proxy and the learning job's planning output.

```sh
uv run python -m world2.eval.drive_breakdown \
  --run "$R/remote/learn/artifacts/jepa_plan_eval/living_room" \
  --proxy "$R/remote/build/artifacts/proxy/living_room" \
  --out "$R/drive-recheck.json"
cmp "$R/drive-recheck.json" "$R/remote/learn/drive.json"
```

For the restart diagnosis compare the build's `resume/{full,kill,resumed,noop,resume-a,resume-b}.log`
files with the six hashes under `training_loss.worker_log_sha256` in the
[comparison](../docs/results/living_room.campaign.json). Match by completed step. The independent
prefix covers steps 100 through 2,000. The resumed traces cover 2,100 through 7,000. Each
printed value has four decimals. A no-op load has no training iterations. Use the evaluation JSON
for the PSNR gate.

The [field design](../docs/runbooks/living-room-verification.md#which-edit-can-be-identified-in-the-room)
uses the **earlier** v3 proxy with its original 565 registered views. Its four private panels retain
their own programs, keys and before/after predictions. Their public summaries are the
[original comparison](../docs/results/living_room.cpu-comparison.json) and the separate
[object 20 comparison](../docs/results/living_room.observed-edit.json).

## December repair checks

The [phone report](../docs/results/living_room.repair.md) and [room report](../docs/results/mipnerf360_room.edit-comparison.md)
use different scenes. Keep workspaces separate. These instructions describe the completed experiments.
Use the private inputs already mounted for each job. Record the actual code and input hashes.

### Phone boxes on CPU

Set `CHECK` to a fresh private output directory under `out/`. Set `CAPTURE_ROOT` and `RECON_ROOT`
to absolute paths to the corresponding `artifacts/` directories. Use the f1214 capture with either
its own reconstruction or the new T4 reconstruction. `PROXY` points to the original f1214
`artifacts/proxy/living_room` directory, including both mask files. `RUN_SOURCE` identifies the
checkout with its working-tree changes. The two replays below always use the f1214 proxy.

```sh
umask 077
mkdir -p "$CHECK"
CAPTURE="$CAPTURE_ROOT/capture/living_room"
uv run python -m experiments.refit_boxes "$CAPTURE" "$PROXY" "$CHECK/fit"
uv run python -m experiments.refit_boxes "$CAPTURE" "$PROXY" "$CHECK/split" --held-out
WORLD2_INPUT_ROOTS="$CAPTURE_ROOT:$RECON_ROOT" WORLD2_COMMIT="$RUN_SOURCE" \
  uv run python -m world2.kaggle.stage --stage proxy --scene living_room \
  --workspace "$CHECK/production" -o renderer=cpu -o n_render_views=0 -o masks="$PROXY/masks.npz"
```

The split excludes cameras 5, 10, …, 120 from both fitting and support selection. The initial lift
uses all cameras. For the old method on the new splat, repeat the stage with a different workspace
and `-o mask_guided_support=false`. Pass that output proxy to both replays in fresh directories.
Recovery requires the old bottom-preserving exporter. The replay checks all Gaussian IDs, fitted
scores and final poses before comparing methods. Inspect `comparison.json`, the production
`metrics.json` and the exported program together.

### First differing operation and full restart on T4

Use the verified f1214 source and capture archives, the Kaggle bootstrap and gsplat 1.5.3.
[The restart evidence](../docs/results/living_room.restart.json) lists each script and overlay hash.
For the original trace add only `experiments/restart_trace.py` to the frozen tree. The worker
reads the scene settings from that tree. The repaired run overlays the trainer, ordered rasterizer,
scene setting and GPU test too. The trainer and test match the repair run byte for byte. The
current trace includes the later SSIM hooks and repeated draws used for the original diagnosis.
The later proxy setting has no effect on reconstruction.

```sh
export PYTHONPATH="$PWD/src" WORLD2_INPUT_ROOTS="$CAPTURE_ROOT" WORLD2_COMMIT="$RUN_SOURCE"
mkdir -p "$CHECK"
python experiments/restart_trace.py "$CHECK/trace"
```

In the repaired workspace first run `python tests/gpu/test_ordered.py`, then repeat the trace.
Check all three pairs in `trace/diagnosis.json`. Require both first differences to be null
before spending the time on a full qualification. The diagnostic stops at step 2,200, discards
its checkpoints and supplies no quality score. The full test starts from scratch with the
original `phone_resume.py` and produces independent worker logs and `resume-evidence.json`.

```sh
python experiments/phone_resume.py --workspace "$CHECK/full" --evidence "$CHECK/resume"
```

### Room edit and doors

The [door study](../docs/results/door-width.md#reproduce-the-study) precedes the
[paired A* check](../docs/results/mipnerf360_room.edit-comparison.md#what-stayed-fixed).
Use the room proxy v2 for the drives. For the T4 image check use the original room runtime
(`world2-src/63`), that same proxy and `artifacts/edit/mipnerf360_room/demo` from the
`-s3demo-v2` edit. Keep the optional frames private.

```sh
PYTHONPATH="$PWD/src" python experiments/edit_locality.py "$ROOM_PROXY" "$DEMO" \
  "$CHECK/orbit.json" --frames "$CHECK/frames.npz"
```

For the separate refit control, the old room exporter used a different overlap rule. Use
that rule only to verify the old poses. On CPU set `ROOM_CAPTURE` to the matching capture
stage directory and run the following from the current checkout.

```sh
git show 48c3ef843618ed0fd52daa3e5d7c6ab87d268a6d:src/world2/proxy/objects.py > "$CHECK/original_objects.py"
PYTHONPATH="$CHECK:$PWD/src" uv run python - "$ROOM_CAPTURE" "$ROOM_PROXY" "$CHECK/room-fit" <<'PY'
from pathlib import Path
import sys
import original_objects
from experiments.mask_support import recover
from experiments.refit_boxes import refit
from world2.common.io import save_json_strict

capture, proxy, out = map(Path, sys.argv[1:])
data = recover(capture, proxy, export_rule=original_objects.settle_mobility)
out.mkdir()
save_json_strict(out / "comparison.json", refit(data, out, held_out=False))
PY
```

Pass `--refitted "$CHECK/room-fit/scene_program.json"` to the T4 command with new output names.
The replay first checks the untouched demo against all saved views. It reports the control
with the original mask and again with its own mask.
