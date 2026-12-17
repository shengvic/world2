# Living room verification tools

- **Status** — Research tools for one campaign and one measured-room study. Product defaults are in `configs/`.
- **Last updated** — 2026-12-15
- **Related** — [Results, decisions and CPU reproduction](../docs/runbooks/living-room-verification.md), [Kaggle runbook](../docs/runbooks/kaggle-run.md), [PRD §8](../docs/05-prd.md#8-definition-of-done)

All commands run at the repository root. Keep private files under `out/`. None of these entry points
uploads data or submits a remote job. The submitted jobs use the same immutable World2 code as capture.
The experimental scripts perform comparisons and collect evidence around that code.

## Local work

| Script | Inputs | Output |
|---|---|---|
| `height_sweep.py` | Original living room proxy v3 | Height and coverage comparisons over 100 seeds, with a second scoring pass on fixed C3 B goals. |
| `single_room.py` | Same proxy and an unused output directory | Private panel, hashes, predictions and a blank form. With `--common` use the distinct shared-endpoint control. With `--challenge` draw targeted disagreement and edit cases after both original panels are frozen. With `--measurements` apply independent readings to a fixed panel. |
| `mask_support.py` | Candidate capture, proxy and saved SAM 2 masks | Replays the assignment of every Gaussian. Checks the registered mask score before comparing it to the exported geometry. Use `--sampling` to compare view selection at a fixed fitting budget. |
| `observed_edit.py` | Original v3 proxy, matching cameras and the three original frozen panels | Run with `python -m experiments.observed_edit`. Verifies mask ownership for 20 and 64. Creates a separate 24-pair edit on 20, checks both endpoints and distinguishes coverage from geometry. |
| `room_survey.py` | A folder containing the panels produced above | Two shuffled CSVs under `survey/field/` and a separate analyst key. Use `--reference` for object 20, under `reference/survey/`. Use `--challenge` only for the supplementary object 64 panel. Preserve each generated key with its panel. |
| `simroom_controls.py` | SimRoom CPU artifacts and the direct review produced by `world2.eval.silhouette_alignment` | Checks segmentation playback, common geometry, and image resolution on the same 64 poses. |
| `simroom_ownership.py` | The same SimRoom review and CPU artifacts including the known scene program | Tests point assignment and fixed-box geometry separately, reporting mask differences on all 64 frames. |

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
compare the report's source and metric for every primary stage against its downloaded file.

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
