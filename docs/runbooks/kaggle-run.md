# Runbook — running world2 stages on Kaggle T4

- **Status:** exercised end to end with Kaggle CLI 2.2.5 (every stage of M0–M6 on two scenes, 2026-11-03 → 11-09; the commands below are the ones that ran, checked against the CLI on 2026-11-09)
- **Last updated:** 2026-12-28 (§3: what `rollouts` may resume from, and what to do when it stops), 2026-12-28 (§4a: reading the critic result after an edit rerun), 2026-12-28 (§5: the kernel's source messages: no valid `COMMIT`, a tarball that does not name the `COMMIT` commit, mounted sources that name different commits, the commit `WARNING`, a failed or other git checkout, a git URL that is not https with a token), 2026-12-24 (export-only staging, failure reporting and console output), 2026-12-23 (local export-only experiment), 2026-12-21 (synthetic S6 report and handoff), 2026-12-20 (private S6 CPU rehearsal), 2026-12-15 (selective download of rendered clips), 2026-12-11 (§4: after the `.json` beside a page changes, `make acceptance` then `make docs-sync`; the copy route's dating corrected); 2026-12-11 (§4: the page's own `.json` in "Gate evidence outside this page" is the `.json` written beside the page, or else `--json`, so the copy route lists no gate of the page itself); 2026-12-10 (§4: `world2 report` refuses to write over one of its inputs or any file it reads, compared with `os.path.samefile` too); 2026-12-07 (§3: `reloc_real` resumes only from a progress file made from the same inputs, ADR-043); 2026-12-05 (§2 and §3: `reloc_real` run on `living_room`, its budget, partial record and resume; §3: what `promote --from-dir` refuses, leaves out and searches for); 2026-11-26 (§2 and §3: the S4 stage `reloc_real`, not run yet; §3: an own capture promoted from a local folder with `promote --from-dir`, S4); 2026-11-17 (§4: `report --eval-kernel/--eval-version/--evidence-map` name the page's sources; §4a: the S3 edit scan and demo commands; R2 passes `critic_ranked`; the CPU dry plan is required before any edit push)
- **Related:** `docs/02-kaggle-orchestration.md`, `docs/03-eval-plan.md`, `Makefile`

## Review a completed run on a busy Mac

The owner chose private Kaggle jobs as the default for heavy World2 work on 2026-12-15.
Use free T4 workers for GPU stages such as reconstruction, segmentation, rollout rendering,
feature extraction, training and planning. Use private CPU workers for large CPU sweeps and
test runs that can run remotely. Keep existing validation requirements and submit jobs only
within the approved scope. The raw phone clips for f1214 stayed on the Mac.

On the M1 Pro, use the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
for status and selected downloads. Review metrics, short logs and paired clips first.
An open browser tab is unnecessary. Keep local checks focused and lightweight.

For visual inspection, start with one previously rendered clip and its matching proxy. This example
reads version 1 of the [completed private campaign](living-room-verification.md#6-single-private-campaign).
It downloads no splat set or model weights and consumes no new GPU session.

```sh
umask 077
RUN=shengruan/world2-rollouts-living-room-f1214
DEST=out/diagnosis/world2-closeout-20261214/light-review
CLIP="$DEST/artifacts/rollouts/living_room/rollouts/r00000"
kaggle kernels status "$RUN"
kaggle kernels output "$RUN/1" -p "$DEST" --page-size 200 -q \
  --file-pattern '^artifacts/rollouts/living_room/rollouts/r00000/(rgb[.]mp4|proxy[.]mp4|render_meta[.]json)$'
```

Open `rgb.mp4` or `proxy.mp4` in a local video player under `$CLIP`. Each clip is five seconds
at 256 × 192 and 12 fps. The CLI can also save the job log. Keep these outputs private under
`out/`. This is a recorded trajectory from the training rollout set. For free camera movement,
object edits or the S5-A10 device measurement, use the [viewer](viewer.md). Its WebGL renderer
runs on the browser's device. Streaming an interactive view would require a separate remote
rendering service. Preserve the M1 Pro and regular Chrome as the S5-A10 reference.

## S6 capture rehearsal

Sprint 3 uses private CPU compute for synthetic inputs only. For a field export,
keep [Q11](../05-prd.md) and [S6 §6.9](../specs/S6-360-footage.md#69-rehearsal)
open until the owner reviews every direction, approves the particular transfer
and authorizes computation. The shared registry stays authoritative and read-only.
If only derived files may travel, keep the raw export local and agree on a separate
preparation route. A synthetic rehearsal grants no field permissions.

1. Run `uv run pytest tests/test_s6_rig.py tests/test_s6_geometry.py tests/test_s6_rehearsal.py`.
   Use `world2.kaggle.rehearsal.rehearsal_metadata(kernel, dataset)` for the
   dedicated synthetic script. Both references start with `<owner>/world2-s6-`.
   Pin a positive numeric dataset version. Screen the exact source inventory and
   test selection, verify private visibility and match the downloaded checksums.
   Mount only that code archive. Leave the benchmark, models, other kernels and
   accelerators out. Use the network for pinned package installation only.
2. Generate a synthetic stitched MP4 inside an empty private temporary directory
   on the worker. Keep the export record separate. For a future authorized
   registered export, take both digests from the local review record. Never
   approve bytes by hashing a received file on the worker. Allow temporary space
   for a verified copy, the cut frames, masks and sparse mapper.
3. Call `world2.stages.rehearse_capture(mount, provenance, Workspace(scratch))`
   in a fresh private scratch directory. `mount` is a directory containing one
   regular MP4. The export must match before decoding, including after staging.
   `provenance` contains the projection, original and export SHA-256 values and
   a neutral description as in [§6.1](../specs/S6-360-footage.md#61-scene-file).
   Only the digests and a generic note enter the private capture record. The
   defaults use 120 source samples at most, 12 cuts at 960 px, a 35° nadir
   exclusion, enforced preflight and automatic rig selection. Optional `views`
   and `mask` take validated `ViewLayout` and `MaskSettings` objects. Freeze
   them before the run. Stop after capture.
4. Inspect `artifacts/capture/rehearsal/manifest.json` and `metrics.json`.
   Require `done`, the expected commit, both identities and no upstream inputs.
   Check the hashes of `views.json`, `cameras.json` and `points.npz` and call
   `read_views(..., export=clip)` before scoring. Compare sampled, retained and
   registered counts, support by original frame, yaw errors including the seam,
   centre spread and units, mask stability, fallback reason and COLMAP time.
   A stable cone alone cannot validate an operator sector on a stabilized walk.
   Retain receipts, manifests and logs privately under `out/`. Publish only
   aggregate synthetic measurements. Remove temporary frames on worker exit.
   Do not promote the capture or submit any dependent stages.

### Local export-only experiment

Use this local CPU command only for a specific MP4 approved for processing when the
original recording is unavailable. Set `APPROVED_MP4` to that file and
`EXPORT_SHA256` to its 64-character lowercase digest from the prior review record.
The worker checks the selected file and a neutral temporary copy before decoding.
An untagged 2:1 file fails. Choose a new private workspace each time.

The worker stages that copy, the cuts and the masked feature inputs inside the
workspace, not in the shared temporary folder. Keep free space on that volume for a
second copy of the MP4, the cuts, the masked feature inputs and the match database.

```sh
uv run world2 rehearse-export-only --mp4 "$APPROVED_MP4" \
  --export-sha256 "$EXPORT_SHA256" --panoramas 30 --out out/private/experiment-30
```

A rejected run prints its reason and exits with status 1. After a failed preflight
check, the full report is in `artifacts/capture/export_only/preflight.json` under the
workspace. Any other failure prints only its error type and exits with status 2. The
manifest's `metrics.error` holds the same type.

A start that records no manifest leaves no workspace folder, so the same path can be
used again. This covers a copy that cannot be staged, a copy that no longer matches
the digest and a first record that cannot be written. Once a manifest exists, choose
a new path.

The copy and the feature inputs are removed when the run ends, and a failed solve
removes its cuts as well. An interrupted run (Ctrl-C) prints no failure line, exits
with status 130 and leaves the manifest at `running`. If the process is killed or the
machine stops mid-run, delete the whole workspace. Its `tmp*`, `.sphere-*` and
`world2-colmap-*` folders can still hold the copy, unredacted cuts and masked crops.

Inspect `artifacts/capture/export_only/manifest.json` under that workspace.
Check `config.experiment` for the expected export digest, null original digest and
`acceptance_eligible: false`. Review preflight, retained views, translated support,
per-yaw errors, centre spread and solver time. For 30 sampled positions the usual
90% gate requires 27 in one model. Report spread in reconstruction units without
measured scale. A failed registration keeps diagnostics without publishing the cuts.
On success, verify all three solved file hashes and use
`read_views(path, export=clip, experimental_export_sha256=digest)` on `views.json`.

Keep the entire workspace private. Masks guide processing and leave the JPEGs
unredacted. Treat console output as private too. Native decoder and solver messages
pass through unfiltered, and a decoder error can name the workspace path. Stop at
capture. The experiment cannot supply S6-A9, reconstruction, an installation report
or a Kaggle dataset. For a formal rehearsal, obtain the original digest and complete
the reviewed procedure above in a new workspace.

## S6 installation report

Exercise the handoff locally with `uv run pytest tests/test_s6_report.py`.
The fixture cuts five synthetic panoramas, supplies poses, projects a reference
and runs eval on eight upstream records with invented scores and timings. Keep
the fixture clearly marked. It supplies no T4 throughput or model-quality result.

Before a field run, resolve Q11 and inspect the capture rehearsal. Confirm rights,
camera height, withheld length, opening checks, quota and allocation separately.
Use a new private scene, a single full source commit and the
[nine-stage chain](../superpowers/plans/2026-12-16-capture-sprints.md#where-each-job-runs).
Use an empty workspace. Mount all eight predecessors for eval, including capture,
and exclude refiners. Use the same verified split for reconstruction, proxy and
naming. Preserve the exact bytes of the manifests, metrics and checked files.
Check that all nine manifests carry the same scene flags from
[§6.1](../specs/S6-360-footage.md#61-scene-file). Keep `private: true`.
For the synthetic CPU rehearsal, both `synthetic` and `cpu_stages` are true.
Only the fixture with invented timings uses `synthetic: true` and
`cpu_stages: false`. Missing or contradictory origin flags leave timing pending.

In the private eval folder inspect `installation.json` and `installation.md`.
Check the stage times, registered fraction, camera spread, valid pixel counts,
held-out support and length error. The scene sum uses unrounded seconds for the
six accelerator stages. Separately log actual devices, allocated hours, failed
attempts, wall time and costs. Investigate any pending item or measured miss.
If the run uses C3 B, show the 0.005 setting and ADR-054 D2. This exception
applies only to the living room for v1.0.

Keep `report.json`, `report.md`, `scale_check.json`, manifests and raw metrics
private. The general `world2 report` command rejects raw manifests and
spherical reports, including partial downloads and merges, before writing
either output file. Only the checked installation aggregates are
candidates for a separate privacy review.
Do not copy site records, images, paths or identifiers into Git. Eligibility for
review grants no field approval, gate exception or new PLY decision.

## S6 private handoff

Run these commands in the repository root with the S5 viewer built (`make viewer-build`). Use a fresh
ignored destination. The example uses synthetic footage, test scores and times,
two short SimRoom rollouts and a fictional permission and cost record.

```sh
uv run python tests/s6_handoff.py --out out/s6-example
uv run world2 check-installation --root out/s6-example
uv run world2 viewer serve --dir out/s6-example/replay --port 8080
```

Open the loopback address printed by the viewer. Serve only `replay/`.
Check both rollouts, object names, identities, overlays and any blocked frames.
Keep the sibling files private. The [synthetic check](../results/s6-sprint4.md)
describes the expected values. The first command refuses to replace a folder.

To exercise the actual downstream stage writers, start with a fresh synthetic
capture and use the CPU stand-ins. This option supplies known poses and masks
and uses a short training run. Inspect the counts in the private eval page.
The six-hour accelerator comparison does not apply.

```sh
uv run python tests/s6_handoff.py --cpu-stages --out out/s6-example-cpu
uv run world2 check-installation --root out/s6-example-cpu
```

To prepare a handoff, record the expected viewer inventory **before eval**
from the trusted stock build. Keep this value independent of the replay
directory. The fixtures perform this step automatically.

```sh
uv run python -c 'from pathlib import Path; from world2.installation import viewer_inventory_sha256; print(viewer_inventory_sha256(Path("viewer/dist")))'
```

1. Keep the intended zone and all annotated cells in `survey.json`. Check
   the source views for each observed cell and the location, reason and next
   action for every omission. Set `eval.installation.viewer_inventory_sha256`
   to the value above and bind the survey digest and IDs as in
   [S6 §6.11](../specs/S6-360-footage.md#611-private-installation-record).
2. Preserve `artifacts/<stage>/<scene>/` with its manifests and metrics, solved
   capture and masks, proxy program and `splats.pt`, named program, source
   rollouts, private scale record and generated installation files. Keep the
   unedited S5 bundle in `replay/`. A data-only export lacks the viewer.
   Compare source arrays, cameras, metadata and any exported video with
   `diagnostics.replay_sources` in the rollouts manifest. The validator
   checks the stock viewer index, entry script, styles and file inventory.
3. In `revision.json`, compare original and export digests with the independent
   permission record. Check the operator's actual authorization and match
   `capture.operator_role` to `permission.operator_role`. Inspect the hold-out
   and opening evidence, survey gaps,
   allowed reviewers, expiry, operator time, all failed attempts, return visits
   and cost basis. Examine the aggregate page for private data. Compare the
   reviewed candidate hash with `SiteRevision.candidate_sha256()` and keep an
   independent protected copy of the dated decision. A changed candidate needs
   a new review. Never copy fixture permissions or a test decision to a site.
4. Run `world2 check-installation` again after transfer. Exit 2 rejects the
   candidate. Exit 0 reports a verified fixture or a package ready for separate
   acceptance. Neither outcome writes an active pointer, makes a PLY decision
   or certifies physical passage.

## 0. Prerequisites

1. **Token.** Kaggle → Settings → API → "Create New Token" (new-style token) or "Create Legacy
   API Key" (`kaggle.json` with `username` + `key`). The account must be **phone-verified**
   (internet-enabled GPU kernels need it).
2. **Secrets in the dev environment.** Set `KAGGLE_API_TOKEN=<token>` or the legacy pair
   `KAGGLE_USERNAME=<user>` and `KAGGLE_KEY=<key>` as environment secrets. Never commit them;
   `kaggle.json` is git-ignored.
3. **Network.** Allow `www.kaggle.com` in the environment's network policy (it is blocked by
   default here; `storage.googleapis.com`, used by Kaggle uploads/downloads, is already reachable).
4. **Local install.** `make install` (creates `.venv` with the `kaggle` CLI via `uv`).

Check the setup:

```bash
uv run kaggle kernels list --mine --page-size 5
```

## 1. First-time setup (once)

```bash
make kaggle-src          # (needs www.kaggle.com allowed) upload the repo snapshot as the private dataset <user>/world2-src; prints the version to --pin
make kaggle-smoke        # 10-minute T4 probe; builds gsplat/sam2 wheels the first time
make kaggle-output STAGE=smoke SCENE=simroom
cat out/kaggle/smoke/simroom/smoke_report.json
make kaggle-promote-wheels                      # saves the built wheels as <user>/world2-wheels
```

`smoke_report.json` must list torch/CUDA/Python, and green timings for gsplat, SAM 2, V-JEPA 2,
MuJoCo-EGL, pycolmap and mp4 writing. If any entry is red, fix it before spending GPU hours.

Then the CPU kernels that build the model and data caches (no GPU quota used):

```bash
make kaggle-push STAGE=fetch_models SCENE=simroom TIMEOUT=7200 && make kaggle-promote-models
make kaggle-push STAGE=fetch_data SCENE=mipnerf360_room TIMEOUT=10800 && make kaggle-promote-data SCENE=mipnerf360_room
make kaggle-push STAGE=fetch_data SCENE=mipnerf360_garden TIMEOUT=10800 && make kaggle-promote-data SCENE=mipnerf360_garden   # --merge: keeps room
```

`fetch_data` downloads the Mip-NeRF 360 archive inside Kaggle and keeps only `room` and `garden`
(`images_4`, `sparse/0`), plus the Deep Blending `playroom` backup; promote both outputs to the
`world2-models` and `world2-data` datasets with `make kaggle-promote`.

## 2. Stages in order

```bash
make kaggle-push STAGE=recon    SCENE=mipnerf360_room TIMEOUT=7200
make kaggle-status STAGE=recon  SCENE=mipnerf360_room        # polls every 60 s
make kaggle-output STAGE=recon  SCENE=mipnerf360_room        # out/kaggle/recon/mipnerf360_room/
make kaggle-push STAGE=proxy    SCENE=mipnerf360_room TIMEOUT=5400   # max_views: 120 in configs/proxy.yaml
# offline re-run of everything after SAM 2 (pull capture, recon and proxy outputs first):
#   python -m world2.kaggle.stage --stage proxy --scene mipnerf360_room --workspace out/local \
#     -o masks=out/kaggle/proxy/mipnerf360_room/artifacts/proxy/mipnerf360_room/masks.npz -o renderer=cpu
uv run world2 kaggle push --stage reloc_real --scene mipnerf360_room --upstream capture,proxy \
  -o renderer=gsplat    # T4, after proxy: real-photo re-localisation (S4 §6.7; run on living_room only); an own capture: §3
make kaggle-push STAGE=rollouts SCENE=mipnerf360_room TIMEOUT=10800
make kaggle-push STAGE=jepa_features SCENE=mipnerf360_room TIMEOUT=3600
make kaggle-push STAGE=jepa_train    SCENE=mipnerf360_room TIMEOUT=10800
make kaggle-push STAGE=jepa_plan_eval SCENE=mipnerf360_room TIMEOUT=7200
make kaggle-push STAGE=eval     SCENE=mipnerf360_room TIMEOUT=3600   # plain ids; see §4 for a suffixed chain
```

Each push generates `kaggle/kernels/<stage>/{kernel-metadata.json,run.py}` with the right
`kernel_sources` (the upstream stage kernel) and `dataset_sources`, then runs
`kaggle kernels push … --accelerator NvidiaTeslaT4 -t <TIMEOUT>`. Repeat for `SCENE=mipnerf360_garden`
and `SCENE=simroom` (SimRoom carries the ground-truth gates).

Optional refiner, only after M0–M4 are green:

```bash
make kaggle-push STAGE=refiner_probe SCENE=mipnerf360_room TIMEOUT=3600
cat out/kaggle/refiner_probe/mipnerf360_room/probe.json   # go only if peak_gb < 14 and s_per_step < 8
make kaggle-push STAGE=refiner_train SCENE=mipnerf360_room TIMEOUT=32400
```

Recipe v2 (2026-11-08, Part F: 30 held-out rollouts, first-frame context, conditioning dropout,
UniPC + CFG at eval; `world2-models` ≥ v5 carries the LPIPS AlexNet weights and CLIP) runs under
its own kernel ids over the rollouts version it trains on, then the CPU naming pass:

```bash
uv run world2 kaggle push --stage refiner_train --scene mipnerf360_room --suffix -v2 --upstream-suffix rollouts=-v6 --pin world2-src=45
uv run world2 kaggle push --stage refiner_eval  --scene mipnerf360_room --suffix -v2 --upstream-suffix rollouts=-v6,refiner_train=-v2
make kaggle-promote-latents SCENE=mipnerf360_room SUFFIX=-v2                 # once per rollouts version: the latent cache as a dataset
uv run world2 kaggle push --stage refiner_train --scene mipnerf360_room --suffix -v3 --upstream-suffix rollouts=-v6 \
  --dataset world2-refiner-latents-mipnerf360-room                           # skips the encode; the schedule fits the budget
uv run world2 kaggle push --stage name_objects  --scene mipnerf360_room      # CPU: proxy + capture kernels → named scene_program.json
uv run world2 kaggle push --stage name_objects  --scene mipnerf360_garden
```

## 3. Resuming a partial stage

A stage that hits its `TimeBudget` writes `manifest.json` with `"status": "partial"` and exits
normally. To continue:

```bash
make kaggle-push STAGE=refiner_train SCENE=mipnerf360_room TIMEOUT=32400
```

The push alternates between the `…-a` and `…-b` kernel ids and mounts the previous output as
input, so the stage resumes from its last checkpoint. For anything you want to keep across
re-runs, promote it first:

`rollouts` resumes by **seeding**: finished `rollouts/rNNNNN` folders found under an input root
(a mounted kernel output, a promoted `world2-artifacts-rollouts` dataset, or `WORLD2_INPUT_ROOTS`
locally) are copied into the new run and skipped. One root is used, the first that holds a rollout this run
wants. Its `generation.json` must equal this run's (same proxy, renderer and rollout settings; `n_rollouts` may
differ). To resume on Kaggle: `make kaggle-promote
STAGE=rollouts SCENE=<scene>`, add `world2-artifacts-rollouts` to `dataset_sources` in
`configs/kaggle/rollouts.yaml`, push again. On the dual-T4 kernel the stage runs one child process
per GPU (`n_gpus: auto` → `shard`/`n_shards`), both writing into the same `rollouts/` folder.

When a stage stops on its rollouts (2026-12-28), it has deleted nothing and overwritten no rollout or latent. The message
names the folder:

| Message | What to do |
|---|---|
| the input root has **no generation record** | The rollouts were made before records existed. Later stages still read them, but they cannot seed a run. Take that root out of `dataset_sources` or `WORLD2_INPUT_ROOTS` and make the rollouts again. |
| the rollouts were **made from other inputs** | The proxy, renderer or a setting differs; the message names the fields. Use the recorded settings, take the root out, or, for the run's own folder, start a fresh one. |
| the folder holds rollouts its `generation.json` **does not describe** | Usually two kernel outputs pulled into one folder, or a file added by hand (`.DS_Store` counts). Pull each run into its own folder, as below. |
| the rollouts input is **the output of a failed run** | Run `rollouts` again until it finishes, or read what is there with `-o accept_failed_rollouts=true`. |
| the latents were **made from other rollouts or settings**, or have **no source record** | Run `jepa_features` into a fresh folder. |

```bash
uv run world2 kaggle output --stage rollouts --scene <scene> --suffix=-v2 --dest out/kaggle/rollouts-v2/<scene>
```

After a pull, read `latents_verified` in the metrics of `jepa_train`, `jepa_plan_eval` or `blocked_motion`, and
`rollouts_proxy_verified` in the last two. False comes with a reason: for runs made before these records it means
"not checked", not "wrong".

```bash
make kaggle-promote STAGE=recon SCENE=mipnerf360_room   # → <user>/world2-artifacts-recon (new version)
```

**An own capture (S4).** The capture stage of an own scene runs on the development machine (CPU), and its
folder is promoted from disk, not from a kernel output:

```bash
uv run world2 kaggle promote --stage capture --scene living_room \
  --dataset world2-capture-living-room --from-dir artifacts/capture/living_room
```

`--subdir` and `--suffix` are refused with `--from-dir`. The folder's `manifest.json` must be a JSON object that
reads the same stage and scene and `status: done`. `colmap/database.db*` (the database with its journal, WAL and
shared-memory files) and `frames/distorted/` are left out (no stage reads them). If a staged `.json`, `.txt`,
`.md`, `.log`, `.yaml` or `.yml` file holds an absolute local path (a POSIX path that does not start with
`/kaggle/`, a Windows drive path, or this machine's home directory), the command names the files and uploads
nothing; the staged copy under `out/kaggle/promote/world2-capture-living-room/` stays for inspection. The dataset is private, like every
`world2-*` dataset (`docs/02-kaggle-orchestration.md` §3).

Real-photo re-localisation (S4 §6.7, stage `reloc_real`, T4, after `proxy`; run once, on `living_room`,
2026-12-04) mounts that dataset for recon's held-out frames and writes `artifacts/reloc_real/<scene>/real-reloc.json`,
no image. The time budget is asked before each frame and each finished frame goes to `real-reloc.progress.json`: a
stopped run ends `partial` with a partial record (no median, so the S4 gates read pending), and a re-run that
mounts that output resumes from it only when the inputs are the same: the same held-out images and cameras, proxy
splat and scene program, renderer and recon settings (key schema `world2.real-reloc-progress/2`, ADR-043). Any
other progress file, and every file written before 2026-12-07, is logged as not used (`reloc_real: <path> not used:
<reason>`, also in the manifest's `diagnostics.resume`) and the run starts from frame 0. The recon settings are
read from the recon manifest when recon is mounted (`--upstream proxy,recon`, with `--upstream-suffix recon=-vN` for
a suffixed kernel); without it the stage uses the repository's recon config and logs a warning:

```bash
uv run world2 kaggle push --stage reloc_real --scene living_room --dataset world2-capture-living-room \
  -o renderer=gsplat              # the GPU renderer or a failed run, never the CPU fallback
```

## 4. The results page: one eval kernel per scene

The `eval` stage (CPU) mounts every kernel of a scene's chain, collects their `metrics.json` into `report.json` and
renders the results page (sources, M1–M6 scoreboard, planning protocol + ablations, refiner table, all metrics). Name
the chain with `--upstream-suffix`, pin the source, pass the kernel versions the page should state, and trim the stage
list with `--upstream` when the scene has no refiner kernels:

```bash
uv run world2 kaggle push --stage eval --scene mipnerf360_room --suffix -final --pin world2-src=51 \
  --upstream-suffix rollouts=-v6,jepa_features=-v6,jepa_train=-v8,jepa_plan_eval=-v9-reloc,refiner_train=-v2,refiner_eval=-v2 \
  -o kernel_versions.recon=1 -o kernel_versions.proxy=2 -o kernel_versions.name_objects=3 -o kernel_versions.rollouts=2 \
  -o kernel_versions.jepa_features=1 -o kernel_versions.jepa_train=1 -o kernel_versions.jepa_plan_eval=1 \
  -o kernel_versions.refiner_train=1 -o kernel_versions.refiner_eval=1
uv run world2 kaggle push --stage eval --scene mipnerf360_garden --suffix -final --pin world2-src=51 \
  --upstream recon,proxy,name_objects,rollouts,jepa_features,jepa_train,jepa_plan_eval --upstream-suffix jepa_plan_eval=-v8 \
  -o kernel_versions.recon=1 -o kernel_versions.proxy=2 -o kernel_versions.name_objects=3 -o kernel_versions.rollouts=1 \
  -o kernel_versions.jepa_features=1 -o kernel_versions.jepa_train=1 -o kernel_versions.jepa_plan_eval=1
uv run world2 kaggle status --stage eval --scene mipnerf360_room --suffix -final --poll 45
uv run kaggle kernels output shengruan/world2-eval-mipnerf360-room-final -p out/kaggle/eval/mipnerf360_room-final -o \
  --file-pattern '.*\.(json|md|log)$'                                    # selective pull (regex), avoids the 429
uv run world2 report --json out/kaggle/eval/mipnerf360_room-final/artifacts/eval/mipnerf360_room/report.json \
  --scene mipnerf360_room --out docs/results/mipnerf360_room.md \
  --acceptance docs/results/mipnerf360_room.acceptance.json              # the page + its .json next to it
uv run world2 docs-sync                                                  # refresh the gate blocks and the README scoreboard
```

`--acceptance` writes the marked gate block into the page; without it the regenerated page has no markers and
`make docs-check` fails. `--eval-kernel <owner/slug> --eval-version N` name the eval kernel in the page's status line,
and `--evidence-map configs/evidence/<scene>.yaml` (paths resolved under `--evidence-root`, default `out`) adds the
section "Gate evidence outside this page": every gate whose evidence file is not this page's own `.json`, with its
file, kernel and key, so a figure in the page is never mistaken for the one a gate reads. The page's own `.json` is
the evidence file that is the `.json` written beside the page or, when none is, the `--json` input (a page rendered
elsewhere from the committed `.json` shows that file's figures); files are compared as the overwrite guard below
compares them, and a map's `repo` path is found under the repository, wherever the command runs. The room page today:
`--eval-kernel shengruan/world2-eval-mipnerf360-room-clean --eval-version 3 --evidence-map
configs/evidence/mipnerf360_room.yaml`. When the `.json` beside a page changes (a pulled report written with
`--out docs/results/<scene>.md`), run `make acceptance SCENE=<scene>` and then `make docs-sync`: until then the
page's gate block shows the verdicts and evidence hash of the old file, and `make docs-check` does not notice.

A stage the eval kernel did not mount is added to a committed page with `--add-artifacts <root>` (the pulled
output of that stage's own kernel), `--add-kernel <stage>=<owner/slug>` and `--add-version <stage>=<N>`
(`<stage>.<upstream>=…` names an upstream of the added stage). The source is marked `added_by` in the JSON and
"added" on the page; a stage already in the report, or a root with no stage, exits 2 and writes nothing. The
room page's `edit` stage (S3) was added this way on 2026-11-17, with `--json docs/results/mipnerf360_room.json`:
`--add-artifacts out/s3/r2b-demo-20261117/artifacts --add-kernel
edit=shengruan/world2-edit-mipnerf360-room-s3demo-v2 --add-version edit=1 --add-kernel
edit.jepa_train=shengruan/world2-jepa-train-mipnerf360-room-clean-20261109 --add-version edit.jepa_train=1`.
A later run of the same command needs a `--json` without the `edit` stage (the eval kernel's `report.json`).
Since 2026-12-10 `world2 report` exits 2 and writes nothing when the page or the `.json` it writes beside the
page is one of its inputs: `--json`, `--acceptance`, `--evidence-map`, and every file it reads while it builds the
page (each stage's `metrics.json` and `manifest.json` under `--artifacts` or `--add-artifacts`, each edit's own
`metrics.json`, `real-reloc.json`, the scene file and the configs it loads). Two paths are one file when they are
equal after `Path.resolve()` or, when both exist, `os.path.samefile` says so (a hard link, or another spelling of the
name on a case-insensitive file system such as APFS: `--json Page.json --out page.md` is refused). The
in-place form `--json docs/results/<scene>.json --out docs/results/<scene>.md` once wrote over its own input on
`living_room` (`docs/results/living_room.json`; NaN became null) and is now refused, on every scene: the room
command above with `--out docs/results/mipnerf360_room.md` is refused too. To rebuild a page from its committed
`.json`, copy that file elsewhere first and pass the copy; the `.json` written beside the page is then the committed
one, so the gates that read it stay off the outside list (on this route from 2026-12-10 to 2026-12-11 they were
listed, nine on the room; before 2026-12-10 the in-place form wrote the page beside its own `--json`, which kept
them off the list).

The kernel log lists `eval: <stage> ← <kernel> (<status>, commit …)` per stage; `n_stages` in its metrics must equal the
number of upstream kernels, otherwise a mount is missing (check `kernel_sources` in the rendered `kernel-metadata.json`).
`make report SCENE=<scene>` still collects from a local `out/kaggle/<stage>/<scene>/` layout when every stage was pulled.

Commit the regenerated page, update `docs/03-eval-plan.md` if a gate changed, and add a `memory/SESSION_LOG.md` entry.

## 4a. Object edits (S3): the room scan (R1) and the demo with the critic (R2)

`world2 edit` runs the `edit` stage locally (`uv run world2 edit --scene … --edits configs/edits/<scene>/<name>.json`
or `--scan`); on Kaggle it is a GPU kernel with `upstream: [proxy]` (`configs/kaggle/edit.yaml`). Pass
`-o renderer=gsplat` on every push. A suffix that starts with `-` is written with `=`; `<N>` is the `world2-src`
version `make kaggle-src` prints, never typed from memory.

R1, the scan (`scan.json`), then the demo file picked from it:

```bash
# pulls go to the main checkout's out/, also when run from a worktree
OUT="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/out"
make kaggle-src
uv run world2 kaggle push --stage edit --scene mipnerf360_room --suffix=-s3scan-v1 --pin world2-src=<N> \
  --timeout 1200 -o scan=true -o renderer=gsplat          # record "Kernel version <V>" from this output
uv run world2 kaggle status --stage edit --scene mipnerf360_room --suffix=-s3scan-v1 --poll 60   # completion only
uv run world2 kaggle output --stage edit --scene mipnerf360_room --suffix=-s3scan-v1 \
  --dest $OUT/s3/r1-scan-<date>
uv run world2 edit-pick --scan $OUT/s3/r1-scan-<date>/artifacts/edit/mipnerf360_room/scan.json \
  --program $OUT/s5/room-inputs/proxy-v2/artifacts/proxy/mipnerf360_room/scene_program.json \
  --scene mipnerf360_room --out configs/edits/mipnerf360_room/demo.json
```

`edit-pick` takes the first pair of ranked objects, in `(i + j, i)` order, whose file passes the dry plan, and prints
the pairs it rejected. It exits 1 and writes nothing when fewer than two objects are evaluable or no pair passes: R2
is then not pushed. When fewer than two objects pass 40 dB it prints the count; the owner may veto before R2.

**Required before any `edit` push: the CPU dry plan.** It runs the stage's own planning (orbit, drive and, with
`--critic`, the pair plans) with no render and no GPU, and exits 0 only when every part passes:

```bash
uv run world2 edit-plan --program $OUT/s5/room-inputs/proxy-v2/artifacts/proxy/mipnerf360_room/scene_program.json \
  --edits configs/edits/mipnerf360_room/demo.json --scene mipnerf360_room --out <scratch>/room-plan.json \
  --critic --ranked configs/edits/mipnerf360_room/demo.ranked.json \
  --rollouts-manifest <pulled rollouts kernel>/artifacts/rollouts/mipnerf360_room/manifest.json   # + the push's -o
```

Exit 1 (a part fails; the JSON says which) or 2 (bad input) means the push does not go. With the critic on, the
dry plan must pass `--rollouts-manifest` with the `manifest.json` pulled from the rollouts kernel the push will
mount (the `--upstream-suffix rollouts=…` below), and the record's `critic.rollouts_config_source` must read
`manifest`; a plan made from the local config (`local`, with a warning) does not clear the push. When the pulled
`rollouts/generation.json` stands beside that manifest, the two must agree, or the plan exits 2.

R2, the demo edit with the critic (commit `demo.json` and its `demo.ranked.json` sidecar first so
`world2-src` carries them):

```bash
make kaggle-src     # world2-src now holds configs/edits/mipnerf360_room/demo{,.ranked}.json
uv run world2 kaggle push --stage edit --scene mipnerf360_room --suffix=-s3demo-v1 --pin world2-src=<N+1> \
  --timeout 2160 \
  --upstream proxy,rollouts,jepa_features,jepa_train \
  --upstream-suffix rollouts=-v6,jepa_features=-v6,jepa_train=-clean-20261109 \
  -o edits=configs/edits/mipnerf360_room/demo.json -o critic_enabled=true -o renderer=gsplat \
  -o critic_ranked=configs/edits/mipnerf360_room/demo.ranked.json
  # record "Kernel version <V>" from this output
uv run world2 kaggle status --stage edit --scene mipnerf360_room --suffix=-s3demo-v1 --poll 60   # completion only
uv run world2 kaggle output --stage edit --scene mipnerf360_room --suffix=-s3demo-v1 \
  --dest $OUT/s3/r2-demo-<date>
```

Both runs must report `renderer == "gsplat"` in their metrics. The Makefile targets forward no `-o` overrides, so
these use `world2 kaggle push` directly.

After an edit rerun, read the edit's `metrics.json`. A null `critic` means it produced no critic result. The pair
folders kept under `critic/` are a cache, and those under `critic/_superseded/` are earlier pairs set aside. A
completed critic reports its own `n_tries` and `n_pairs_valid`, even when none of its tries was valid.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `429 too many concurrent transfers` / `Too Many Requests` on push or output | the CLI's per-repo concurrency cap and a rate limit on `kernels output` after a few calls in a row; wait ≥ 60 s and retry once, do not loop. Pull selectively: `kaggle kernels output <slug> -p <dest> -o --file-pattern '.*\.(json\|log)$'` (a **regex**, not a glob: `*.json` is rejected) |
| a stage must be re-run under a new id and the chain below it re-run on top | `--suffix -v5` on the first stage, then `--suffix -v5 --upstream-suffix rollouts=-v5` (comma-separated `stage=suffix` pairs; upstream stages not named keep their plain ids, e.g. `proxy`) on each following stage; a bare `--upstream-suffix -v5` suffixes every upstream |
| a tuned re-run must not overwrite a kernel's result | push under another id: `uv run world2 kaggle push --stage jepa_plan_eval --scene <scene> --suffix -tuned -o key.sub=value …` (overrides are YAML values, lists included; `--suffix` goes on the status/output commands too) |
| a `kaggle datasets version` must keep files of the previous version | a version replaces the whole file set; `world2 kaggle promote --merge` (used by `make kaggle-promote-data`) downloads the current version first and overlays the new output (Kaggle extracts the uploaded `artifacts.zip` at the dataset root, so the download comes back as `<stage>/<scene>/…` and is put back under `artifacts/`) |
| `make report` prints `0 stages` | the per-stage kernel outputs are not under `out/kaggle/<stage>/<scene>` on this machine (fresh container, or pulls under suffixed folders); the eval kernel's own `artifacts/eval/<scene>/report.md` is the same page — pull it (`make kaggle-output STAGE=eval …` with the `-v…` suffix) and copy it to `docs/results/<scene>.md` |
| a kernel pushed right after `make kaggle-src` / a promote mounts the previous dataset version | Kaggle attaches the version current at kernel start; pin it: `uv run world2 kaggle push --stage … --pin world2-src=<N>` (the number `wait_dataset_ready` prints, or `--pin world2-src=current`); or `dataset_versions: {world2-src: <N>}` in `configs/kaggle/kaggle.yaml` / `configs/kaggle/<stage>.yaml`. The entry becomes `<user>/<slug>/<N>` in `kernel-metadata.json` |
| kernel log says `no world2 source found under /kaggle/input` | the kernel started before the new `world2-src` version was ready, or the dataset is not in `dataset_sources`; `make kaggle-src` waits for `ready` now — re-run it, then push again |
| `git clone … could not read Username` in the log | on a kernel pushed with `--source dataset`: the source dataset was not found and no `GH_TOKEN` secret exists (fixed: the kernel now exits with the message above instead). On a kernel pushed with `--source git` and no `GH_TOKEN` secret: the kernel attempts an anonymous clone, a private repo refuses it, and the kernel stops at the clone with exit 2 (next rows); attach the secret or use the dataset source |
| `[run] ERROR: more than one world2 source is mounted under /kaggle/input, and they name different commits` | two mounted datasets (or kernel outputs) each hold a `world2-src.tgz` or an extracted `world2/` folder, and their `COMMIT` files differ. The script takes the first by name and cannot see the dataset pin, so it stops before unpacking anything; the log names each folder and its commit. Leave one `world2-src` in `dataset_sources`, then push again. Two that name the same commit run as one source |
| `[run] ERROR: the world2 source dataset at <folder> has no COMMIT file` or `… holds '…', not a commit SHA` | the attached `world2-src` version (or, since 2026-12-28, any other mounted source) has no valid `COMMIT` beside `world2-src.tgz` (or beside the extracted `world2/` folder), nor in a folder above it within the mounted dataset, so the commit of its source is unknown and the kernel stops before the install (`docs/02` §2); re-run `make kaggle-src` (every version it makes has one) or pin such a version, then push again |
| `[run] ERROR: …/world2-src.tgz holds the source of <a>, not of the commit <b> its COMMIT file names` | the tarball names another commit than its `COMMIT` file, or none on some file (`no commit`), so it is not the source `COMMIT` names; the kernel stops before unpacking it. A version made by `make kaggle-src` names its commit on every file; re-run it, then push again |
| `[run] WARNING: the source is commit <a>, not the commit <b> this kernel was rendered at` | the kernel mounts a pinned or older `world2-src` version; it runs, and the stage records `<a>`, the commit the dataset's `COMMIT` declares. Pin the version `make kaggle-src` printed for the rendered commit if the run must be of `<b>` |
| ``[run] ERROR: `git …` failed with exit code …`` or `git checked out <a>, not the commit <b>` | git path only (no source dataset and a `GH_TOKEN` secret, or a kernel pushed with `--source git`): the clone, fetch, checkout or `rev-parse HEAD` failed (a refused token fails here, git never prompts; with `--source git` and no secret the clone is anonymous, and a private repo fails it), or the checkout is another commit; the kernel stops before the install, so no stage output is made of other source. git's stderr is above it as `[git] …` lines, with the token shown as `<GH_TOKEN>`; check the secret and that the rendered commit is pushed |
| `[run] ERROR: the git source … is not an https URL` | `git_url` (`configs/kaggle/kaggle.yaml`, or a stage's `configs/kaggle/<stage>.yaml`, which overrides it) is not https while a `GH_TOKEN` secret is attached; the token goes to git over https only, so the kernel stops before git runs. Use the https URL |
| first smoke run takes > 15 min | gsplat/sam2 JIT build; promote the wheels (`make kaggle-promote-wheels`) so later kernels install from the cache |
| kernel log says `gsplat: CUDA extension has been set up successfully in 330 seconds` although `gsplat: ok(wheel, …)` | the cached wheel was built for another torch/CUDA tag (Kaggle's image pool mixes torch 2.11+cu128 and +cu130 since 2026-11-05); the bootstrap import-tests the wheel (`stale wheel` in the log). Since 2026-11-08 the kernel then **builds the wheel for its own tag** (`gsplat_wheel: … → ['gsplat-…whl']` in the `gpu stack` line, `wheels/<tag>/` in its output) and runs on it; promote it once with `make kaggle-promote-wheels-from STAGE=<stage> SCENE=<scene> SUFFIX=<-suffix>` (merges into `world2-wheels`, keeping the other tags). `make kaggle-smoke && make kaggle-promote-wheels` does the same only if the smoke run happens to land on that image (three in a row landed on cu128 on 2026-11-08) |
| kernel ends with `status: partial` immediately | `TIMEOUT` too small for the stage; raise it (max 43200 s) or lower the stage's work in its config |
| `kernels status` stays `running` long after the timeout | Kaggle queueing; GPU kernels can wait for a free T4; check the Kaggle UI |
| weekly GPU quota exhausted | wait for the rolling reset `[verify]`; run CPU stages (`fetch-*`, `eval` on cached metrics) meanwhile |
| `fetch_models` output has no weights under `hf/` | an old snapshot used the Hub cache layout whose blob links a kernel-output download drops; since 2026-11-04 the stage writes plain files under `hf/<org>/<name>/` and loaders resolve ids through `paths.resolve_model` — re-run `fetch_models` and promote again |
| `MUJOCO_GL` errors in the log | EGL not available in the image; the stage falls back to `osmesa` or skips MuJoCo rendering (the compositor does not need it) |
| HF model missing offline | `world2-models` not mounted or incomplete; re-run `fetch_models` and `make kaggle-promote-models` |
| output > 20 GB | reduce `rollouts.count`, keep `keep_frames: false`, store depth as fp16 |
| push rejected: private repo | not applicable: kernels install from the `world2-src` dataset, no git access needed |
