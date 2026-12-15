# 02 — Kaggle orchestration

- **Status:** accepted (design) and exercised end to end (M0–M6, 2026-11-03 → 11-09); unverified Kaggle limits are marked `[verify]`. §5–§5.x are the kernel history, one section per round, newest last; the final chains per scene are the ones the `eval -final` kernels mount (Part G)
- **Last updated:** 2026-12-15 (§4: a refused `accept_failed_rollouts` stops the stage before a rollout is read, not before anything is); 2026-12-15 (§4, after the re-review of the fix wave: `accept_failed_rollouts` is checked only beside a `failed` input; a shard child is given the parent's remaining time and can begin more than one short operation after the parent's stop); 2026-12-15 (§4, Both T4s: a child's stopping time lies its own start-up time after the parent's; the review's proposal is ADR-052); 2026-12-15 (§2: mounted sources that name different commits stop the kernel); 2026-12-15 (§4, Reruns: `accept_failed_rollouts` is a boolean and nothing else, and what frozen blocked-motion evaluation and seeding do instead); 2026-12-15 (§4, Both T4s: a sharded `jepa-features` parent with a spent budget still checks the latents with its encoder's class); 2026-12-15 (§4, Resume: plan evaluation and blocked motion hold the rollouts input to their own proxy, `rollouts_proxy_verified`); 2026-12-14 (§4, Resume, Reruns and Both T4s, rollout reuse round 5: a rollouts input of a failed run is refused without `accept_failed_rollouts`, a shard child stops when its parent does, which arriving latents a features run sees, only a build-named folder counts as a leftover, what the checks are for, and a correction to round 4's note on the recovery's normalization; §4, Resume and Both T4s, rollout reuse round 4: which refusals copy nothing, a run that lacks nothing consults no seed source, a shard given by hand, the features parent's recovery within the budget left and its normalization metrics; §4, Resume, rollout reuse round 4: a rollout is made in a private build folder and renamed into place when whole, leftover builds are counted; the latent's source record is inside the latent file; §4, Resume and Both T4s, rollout reuse round 3: the rollout state names its own folder and lists its files, one seed source per run, finished-only counts, features encode from a checked private copy on the encoder's device, `latents_reason`; §2 step 2: the source goes to a new folder of the run's own and nothing that exists is removed, the tarball must name the commit in `COMMIT`, where `COMMIT` is looked for, the pax comment and `COMMIT` catch a mistake and are no proof, `--source git` without a token clones anonymously, the recorded commit is git's `HEAD` or the dataset's declaration, rendering at a commit pins the source only with `world2-src` pinned; §3: `git_url` from `kaggle.yaml`, a stage file overriding it, git runs without the session's `GIT_*` variables and with no user or system configuration, the helper answers the git URL's host only, a token goes over https only, git's stderr is logged with the token masked, what the offline tests measure and what stays unverified; §4, round 3: shard summaries move to `_history`, a kill during the move, the lock lives while any shard child runs, `shard_child` set by the launcher only, a merged promotion keeps a downloaded `_history`; earlier that day: what a killed rerun can leave and who refuses it, one run per folder under a lock, a promotion leaves `_history` out, a shard child writes no record; §4, Resume and Both T4s: rollouts reused only when finished under the key (`rollout_state.json`), seeding from the first root with a missing rollout only, the latent checks of the multi-GPU features children and of the stages that read latents, dead-shard recovery without a second seeding); 2026-12-13 (§2 step 2: the stage records the commit of the source it ran, the `COMMIT` file is required, a failed or other git checkout stops the kernel; §3: `world2-src` holds `COMMIT`, the git path's token goes through a credential helper only; §4: reruns keep the run before them in `_history/<NNNN>`; a shard child moves nothing; §4, Resume and Both T4s: `rollouts` and `jepa-features` reuse only what their generation and latent source records match, `docs/01` §6.4 and §6.5); 2026-12-05 (§3: what `promote --from-dir` refuses, leaves out and searches for; §4 budget table: the measured `reloc_real` run on `living_room`); 2026-11-26 (§3: `world2-capture-<scene>`, an own capture promoted from a local folder, S4; §4 budget table: the S4 `reloc_real` stage row); 2026-11-18 (§4: `blocked_motion` budget row, S2; §4 budget table: the S3 `edit` stage row)
- **Related:** `docs/runbooks/kaggle-run.md`, `docs/04-roadmap-and-risks.md`, `memory/DECISIONS.md` (ADR-005), `src/world2/kaggle/`

## 1. Why

The only GPU available to this project is Kaggle's free tier (2× NVIDIA T4, 16 GB each,
compute capability 7.5: fp16 tensor cores, no bf16, no flash-attention 2). The development
environment has no GPU and cannot reach `huggingface.co` or `www.kaggle.com` directly. So every
GPU stage is a **Kaggle script kernel** generated from the repo, driven from the dev environment
through the Kaggle CLI once the host is allowed, and chained through kernel outputs and datasets.

Kaggle facts we rely on (check against the account page; limits move): ≈ 30 GPU-hours per week
counted as session wall time `[verify]`; a GPU session may run up to 12 h `[verify]`; ≈ 29 GB RAM
and 4 CPU cores `[verify]`; `/kaggle/working` output ≈ 20 GB `[verify]`; internet-enabled kernels
require a phone-verified account. Seen on the first smoke runs (2026-11-03): Python 3.13.15,
torch 2.11.0+cu128, driver 580 / CUDA 13.0, two T4s (15 360 MiB each); datasets are mounted at
`/kaggle/input/datasets/<user>/<slug>/` (not `/kaggle/input/<slug>/`), so all code locates inputs
through `world2.common.paths.kaggle_mounts` / `kaggle_mount`, which walk `/kaggle/input` three
levels deep (kernel outputs listed in `kernel_sources` are mounted under
`/kaggle/input/notebooks/<user>/<slug>/`, seen on the first capture kernel 2026-11-04).

## 2. Stage kernels

One kernel per (stage, scene). Everything in `kaggle/kernels/<stage>/` is generated by
`world2 kaggle push` from `kaggle/templates/run.py.j2` and the stage config; nothing is edited by
hand.

`kernel-metadata.json`:

```json
{"id": "<user>/world2-recon-mipnerf360-room", "title": "world2 recon mipnerf360_room",
 "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
 "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["<user>/world2-src", "<user>/world2-wheels", "<user>/world2-models", "<user>/world2-data"],
 "kernel_sources": ["<user>/world2-capture-mipnerf360-room"],
 "competition_sources": [], "model_sources": []}
```

`run.py` (templated, imports nothing from `world2` before installing it):
1. print Python / torch / CUDA versions and `nvidia-smi`, and list every `/kaggle/input` mount;
2. find the source: `**/world2-src.tgz` anywhere under `/kaggle/input` (or an extracted `world2/`
   folder), extract it into a new folder of this run's own and `pip install` it. The folder is made
   by `tempfile.mkdtemp` under `/kaggle/tmp` (kept out of the kernel output), or under the system's
   temporary folder when `/kaggle/tmp` does not exist, and the log prints it; a source an earlier run
   left in a reused session never mixes in, and nothing that exists is removed.
   The dataset's `COMMIT` file declares the commit of its source, and the stage records that commit
   (`WORLD2_COMMIT`, then the manifest's `commit`). `COMMIT` is looked for beside `world2-src.tgz`
   (or beside the extracted `world2/` folder), then in each folder above it up to the mounted
   dataset. A dataset without a `COMMIT` file, or with one
   that is not a 40-character SHA, stops the kernel with exit 2 before the install.
   The script takes the first source by name and never sees the kernel's dataset pin, so it asks
   every mounted source for its commit (2026-12-15): when they name different commits the kernel
   stops with exit 2 and the log names each folder with its commit, before anything is unpacked.
   One dataset seen under two paths (compared by real path), or two datasets that name the same
   commit, count as one source, and their content is not compared. A second mounted source with
   no valid `COMMIT` now stops the kernel as well (before, only the first by name was read). The
   stored logs show two mount layouts, `/kaggle/input/<slug>/` and
   `/kaggle/input/datasets/<user>/<slug>/`; whether one session can show a dataset under both is
   not known `[verify]`, which is why the rule compares commits and not path counts. `git archive`
   names the commit it archived on every file of the tarball (the pax `comment`); a tarball that
   names another commit than `COMMIT`, or none on some file, stops the kernel with exit 2 before it
   is unpacked. An extracted `world2/` folder carries no such name, so there the commit rests on
   `COMMIT` alone. Both checks catch a mistake (a stale `COMMIT`, a tarball made by hand); they are
   not proof of what the dataset holds, because whoever can write the dataset can write the pax
   comments and `COMMIT` alike. A `COMMIT` other
   than the commit the kernel was rendered at (a pinned or older `world2-src` version) is allowed:
   the log prints a `WARNING` naming both, and the stage records the dataset's commit. The dataset
   path never reads the `GH_TOKEN` secret. With no source dataset, the kernel falls back to git only
   when a `GH_TOKEN` Kaggle secret exists, otherwise it exits 2 with a message (a kernel pushed before
   the dataset version is "ready" sees nothing; `world2 kaggle src` now waits for readiness). A
   kernel pushed with `--source git` goes to git with or without the secret: with no `GH_TOKEN` it
   attempts an anonymous clone, which a private repo refuses, so the kernel stops at the clone with
   exit 2. The git
   path clones into the run's new folder, fetches and checks out the rendered commit, runs `git rev-parse HEAD` and stops with
   exit 2 when any step fails or the checked-out commit is another one, so a stage never runs on other
   source; there the stage records the commit git's `HEAD` names;
3. GPU stack via `world2.kaggle.bootstrap.install_gpu_stack`: from the `world2-wheels` mount when
   present (`pip install --no-index --find-links … sam2 lpips einops`), else `gsplat` from PyPI
   (JIT-compiled at first import; git + `BUILD_NO_CUDA=1` as fallback), `sam2` from git with
   `SAM2_BUILD_CUDA=0`, `lpips`, `einops`, `transformers`; the smoke kernel saves the sam2/lpips/
   einops wheels to `/kaggle/working/wheels/` and builds a **binary gsplat wheel** there
   (`pip wheel --no-build-isolation`, `TORCH_CUDA_ARCH_LIST=7.5`, ≈ 10 min once): with it installed,
   `gsplat.csrc` is imported and no JIT build or ninja cache is needed. The JIT cache restore stays
   as a fallback and logs ninja's own verdict (`ninja -n -d explain`), because the restored cache was
   still rebuilt (309–332 s) in recon v1, proxy v1 and proxy v2;
4. set `MUJOCO_GL=egl`, and when `world2-models` is mounted `WORLD2_MODELS_DIR=<mount>` (HF and
   SAM 2 model ids are resolved to the flat snapshots `<mount>/hf/<org>/<name>/` by
   `paths.resolve_model`; `HF_HOME` / `TORCH_HOME` / `MENAGERIE_CACHE_DIR` only when such a cache
   exists on the read-only mount);
5. `python -m world2.kaggle.stage --stage <stage> --scene <scene> --timeout-s <remaining>
   --margin-s <margin_s>` (`margin_s` from `configs/kaggle/<stage>.yaml`, default 1200 s; smoke 120 s).

The commit SHA and the config are templated into `run.py`. That pins the source only on the git path
and when `world2-src` is pinned (`--pin world2-src=N`); an unpinned `world2-src` mounts whatever
version is current when the kernel starts, so rendering at a commit does not by itself fix the
source a kernel runs. The commit a stage records is, on the git path, the commit git's `HEAD` names,
and on a dataset, the commit the dataset's `COMMIT` declares (step 2); a pinned `world2-src`
version can make it older than the rendered one.

## 3. Support datasets (made once, versioned)

| Dataset | Contents | Made by |
|---|---|---|
| `world2-src` | `world2-src.tgz` = `git archive` of the SHA of `HEAD` (every file names that SHA in its pax `comment`), `COMMIT` = that SHA (from `git rev-parse HEAD`, never `WORLD2_COMMIT`), `dataset-metadata.json` | `make kaggle-src` (dev env) |
| `world2-wheels` | `sam_2`, `lpips`, `einops` wheels (installed as `SAM-2 lpips einops`), **`<cuda tag>/gsplat-1.5.3-cp313-cp313-linux_x86_64.whl`** with the compiled CUDA extension (sm_75; built by smoke v12 in 363 s, so no JIT build in later kernels on the same torch build — Kaggle's image pool mixes torch 2.11.0+cu128 and +cu130 since 2026-11-05, the bootstrap import-tests the wheel, files wheels under `cu128/`, `cu130/` … and the smoke kernel builds the missing tag's wheel) and `torch_extensions/` = gsplat's JIT build as a fallback (`gsplat_cuda.so`, its `.o` objects and ninja's log/deps; restored by `bootstrap.restore_jit_cache`, which stamps outputs from `.ninja_log`, ages the sources and logs ninja's verdict — recon v1, proxy v1 and proxy v2 still paid 309–332 s); re-promote when torch/CUDA/Python change | smoke kernel → `make kaggle-promote-wheels` |
| `world2-models` | `hf/facebook/sam2.1-hiera-small/` and `hf/facebook/vjepa2-vitl-fpc64-256/` as plain files (`snapshot_download(local_dir=…)`, `original/*` skipped: the Hub cache layout's blob links do not survive a kernel-output download), menagerie `unitree_go2` under `menagerie/`; since 2026-11-08 (Part F) `torch/hub/checkpoints/alexnet-owt-7be5be79.pth` (the LPIPS AlexNet backbone, found through `TORCH_HOME`) and `hf/openai/clip-vit-base-patch32/` (0.6 GB, object naming, ADR-015); since 2026-11-07 (ADR-011) `hf/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/` with the transformer in fp16, VAE, scheduler, tokenizer and **`prompt_embeds.pt`** (the fixed prompt encoded once on CPU with umT5-XXL; the text encoder itself is not stored). Models already mounted are skipped by the kernel and kept by `make kaggle-promote-models` (`--merge`) | `fetch_models` CPU kernel (`make kaggle-push STAGE=fetch_models`) → `make kaggle-promote-models` |
| `world2-refiner-latents-<scene>` | the refiner's VAE-encoded (proxy, target, context) latents of one rollouts version and recipe (`train/`, `val/` with `meta.json` signatures; ≈ 110 MB on room), so a `refiner_train` kernel mounted with `--dataset world2-refiner-latents-<scene>` skips the ≈ 27 min encode | `make kaggle-promote-latents SCENE=… SUFFIX=…` from a train kernel's output |
| `world2-data` | Mip-NeRF 360 `room` + `garden` at `images_4` with their COLMAP sparse models; SimRoom renders; Deep Blending `playroom` as backup | `fetch_data` CPU kernel (`make kaggle-push STAGE=fetch_data SCENE=…`) → `make kaggle-promote-data SCENE=…` |
| `world2-capture-<scene>` (private) | an own capture (S4): the capture stage's folder `artifacts/capture/<scene>/` as made on the development machine (frames, `cameras.json`, `points.npz`, `frames/meta.json`, COLMAP's sparse model, manifest), without `colmap/database.db*` and `frames/distorted/`; never the clips | the capture stage run locally → `world2 kaggle promote --from-dir artifacts/capture/<scene>` (below) |

**An own capture, promoted from a local folder (S4 §9).** The capture stage is CPU work, so an own
capture is made on the development machine and only its output travels to Kaggle:

```
uv run world2 kaggle promote --stage capture --scene living_room \
    --dataset world2-capture-living-room --from-dir artifacts/capture/living_room
```

`--from-dir` pulls no kernel output, and it refuses `--subdir` and `--suffix` before anything is
staged (the exclusions below are relative to the stage folder; a local folder has no kernel
version). The folder's `manifest.json` must be a JSON object that names the same stage and scene
and reads `status: done`, else the command stops and names each field that differs. The folder is
staged under `out/kaggle/promote/<dataset>/artifacts/capture/<scene>/` (the artifacts layout, so
`find_input` finds it in any kernel that mounts the dataset) without the files in
`PROMOTE_EXCLUDE` (`colmap/database.db*`, i.e. the database with its journal, WAL and shared-memory
files, and `frames/distorted/`): no stage downstream reads them. Before the upload every staged
`.json`, `.txt`, `.md`, `.log`, `.yaml` and `.yml` file is searched for an absolute local path: a
POSIX path of two or more segments that starts a token and does not start with `/kaggle/`, a
Windows drive path, or this machine's home directory path (also in its JSON-escaped form). A hit
stops the command, names the files and uploads nothing; the staged folder stays for inspection. How the scene's kernels mount
the dataset is the Kaggle chain's business (S4 slice 6), not the promote's.

**Dataset versions in kernel-metadata.** By default a `dataset_sources` entry is `<user>/<slug>` and the kernel
attaches whatever version is current when it *starts* — within a minute of a promote that can still be the previous
one (`refiner_probe` v1, 2026-11-07, mounted the old `world2-models` although the new version reported `ready`).
`world2 kaggle push --pin <slug>=<N>` (or `=current`, resolved through the API at render time) writes the entry as
`<user>/<slug>/<N>`, the Kaggle CLI's `{owner}/{dataset}/{version-number}` form, so the kernel mounts exactly that
version; `dataset_versions: {slug: N}` in `configs/kaggle/kaggle.yaml` (every stage) or `configs/kaggle/<stage>.yaml`
does the same from config. `wait_dataset_ready` prints the new version number after every `make kaggle-src` /
promote, ready to paste into `--pin`.

The source dataset keeps the repo **private without putting any token in a kernel**
(ADR-005). `world2 kaggle push --source git` plus a `GH_TOKEN` Kaggle Secret (read with
`kaggle_secrets.UserSecretsClient`) remains available as an alternative. The git URL is `git_url`
in `configs/kaggle/kaggle.yaml`; a stage's `configs/kaggle/<stage>.yaml` overrides it, and without
either the kernel uses the project's GitHub URL. The kernel reads the
secret only on the git path and hands it to git through a credential helper that reads it from the
git process's environment: the token is in no URL, command line, exception text or `.git/config`
the kernel writes, and of the processes the kernel itself starts only git has it in its
environment (what git and the processes git starts do with it is not observed). git runs without the session's
`GIT_*` variables and `SSH_ASKPASS` and with no user or system configuration
(`GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_NOSYSTEM=1`), so no tracing, configured helper or
prompt program of the session sees the token. The helper is set for the git URL's host only
(`credential.https://<host>.helper`), after an empty `credential.helper` that switches off any
other helper (a `store` helper would save the token), and a token goes to git over https only: a
git URL of another scheme with a `GH_TOKEN` secret stops the kernel with exit 2 before git runs.
git's stderr reaches the log as `[git] …` lines with the token replaced by `<GH_TOKEN>`; its stdout
is not printed.
`GIT_TERMINAL_PROMPT=0` makes a refused token a failed step, not a prompt. What the tests measure,
offline with a dummy token and local git 2.54 (`tests/test_kernel_source.py`): the arguments and
environment the kernel gives each process it starts, the masked log, the helper's answer and its
host, and that a configured `store` helper saves nothing. No test runs an authenticated clone and
no token was sent to GitHub, so what git does with the token over a real connection is not
measured. Not verified: that GitHub accepts the user name `x-access-token` with a personal access
token `[verify]`; and that Kaggle's git is 2.32 or newer,
which `GIT_CONFIG_GLOBAL` needs (an older git reads the session's user configuration, where a trace
setting could print the token; the empty helper still switches its helpers off) `[verify]`.

### fetch_data (CPU kernel, no GPU quota)

Downloads the official Mip-NeRF 360 archive (`360_v2.zip`, ≈ 12 GB,
`https://storage.googleapis.com/gresearch/refraw360/360_v2.zip` `[verify URL]`) into
`/kaggle/working`, extracts only `room/` and `garden/` (`images_4/`, `sparse/0/`), and writes them
as the `world2-data` dataset (< 5 GB). Backup indoor scene: Deep Blending `playroom` from the 3DGS
authors' `tandt_db.zip` (≈ 650 MB, `https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip`
`[verify URL]`). If a Kaggle-hosted copy of Mip-NeRF 360 exists it is mounted directly instead
`[verify by searching datasets once the token works]`.

## 4. Chaining, budgets and resume

- **Inputs**: `world2.kaggle.artifacts.find_input(stage, scene)` scans every mount up to three
  levels below `/kaggle/input` for `[artifacts/]<stage>/<scene>/manifest.json`, so a stage reads the
  same layout whether its input is a kernel output (`kernel_sources` →
  `/kaggle/input/notebooks/<user>/<slug>/artifacts/…`) or a promoted dataset
  (`/kaggle/input/datasets/<user>/<slug>/`).
- **Budget**: `Stage` creates `TimeBudget(deadline = start + timeout − 20 min)`. Long loops call
  `budget.should_stop()`; checkpoints are atomic (`.tmp` + `os.replace`) with `state.json {step}`;
  on budget exit the stage writes `status: partial` and exits 0.
- **Resume**: a kernel cannot list itself as its own input `[verify]`, so resumable stages use
  **ping-pong ids** (`world2-<stage>-<scene>-a` ← `…-b`, `…-b` ← `…-a`; `kaggle push` alternates)
  or `make kaggle-promote` first (durable, versioned `world2-artifacts-<stage>` dataset).
  Resume matters for `refiner-train` (6–9 h); it is a convenience elsewhere. Since 2026-11-09 the
  refiner trainer also **fits its step count to the budget** (`fit_steps_to_budget`: after 10 probe
  steps the cosine schedule is shortened to what the remaining budget holds), so a train kernel ends
  `complete` instead of `partial` when a node is slower than planned (`-v2` ran 1.69 s/step against
  v1's 1.41 and stopped at 2 781 / 3 000).
  `rollouts` reuses a rollout, from its own folder or seeded from a mounted earlier run, only when
  that folder's `generation.json` holds the same generation key (proxy, renderer, seed, cameras,
  modes, coverage cut, rollout settings; `docs/01` §6.4) and the rollout's own `rollout_state.json`
  names that key's digest and its own folder, reads finished, and lists exactly the files the rollout
  holds (since 2026-12-14; the file list and the name since round 3 that day). Since round 4 a rollout
  is made in a private build folder (`rollouts/.rNNNNN.<16 hex>.tmp`) and gets its name by one rename
  once it is whole and its state is written, so a run that is cut off leaves no part of a rollout
  under a rollout's name: the rerun makes that rollout from the start, and nothing under a rollout's
  name is deleted or overwritten. A killed run can leave its build folder behind; it is not a
  rollout, no stage reads or deletes it, the next run counts it (`leftover_builds` in the stage's
  metrics; since round 5 only a folder with a build's name, where before any hidden folder ending in
  `.tmp` counted) and logs it, and it travels with the kernel's output until someone deletes it. Seeding takes as its
  only source the first input root that holds a non-blank rollout folder among the run's names
  `r00000` to `r{n_rollouts-1}`, whether or not the run has that rollout already, reads that root
  whole before it copies anything, and copies only finished rollouts among those names that the run
  lacks. A root before the source is looked at only for those names, a later root is not looked at,
  and no other root is copied from, so a run that has used up its source does not take another. A run
  whose own folder already holds every rollout it is to make consults no root at all (round 4).
  `jepa-features` encodes each rollout from a private copy checked against its state, and reuses a
  latent only when the source record inside it (the array `source_record`, since 2026-12-14) matches the
  rollout files, `clip_len` and encoder
  (`docs/01` §6.5). Otherwise the stage stops and names the
  rollouts and the differing inputs; no rollout or latent is deleted or overwritten. A difference the
  checks at the start can see stops the stage before it renders, copies or encodes anything. One found
  later (a build that fails its check, a rollout that changed while the run was at work, a latent that
  arrived under the name being encoded, or, since round 5, one that arrived for a rollout the run had
  not reached and does not match) stops it there, and the rollouts and latents installed before that
  stay, each whole. A latent that arrives for a rollout the run is already past is not seen by that
  run; the next stage's check reads it. These checks stop one actor's stale reuse across runs. They
  are not a defence against another process that changes a folder while a stage works in it, which
  the lock (Reruns) and Kaggle's read-only inputs cover where they apply (`docs/01` §6.4). A run made before
  2026-12-13 has no record, so its rollouts are refused as a source to seed or top up from and its
  latents are refused as a cache (a features run into a fresh folder encodes them again); its
  rollouts are still read as a features input (since 2026-12-13). `jepa-train`, `jepa-plan-eval` and
  `blocked-motion` check their features input's latents against their rollouts input before they
  read them, and record `latents_verified` with `latents_reason` (since 2026-12-14, `docs/01` §6.5).
  `jepa-plan-eval` and `blocked-motion` also stop before any metric when the rollouts input's record names
  another proxy than their own `proxy` input, and record `rollouts_proxy_verified` with
  `rollouts_proxy_reason` (false for a rollouts folder with no record; since 2026-12-15).
- **Reruns** (2026-12-13): a run into a folder that holds a record first moves the earlier
  `manifest.json`, `metrics.json` and shard summaries `shard<i>_metrics.json` into `_history/<NNNN>/`
  (`docs/01` §6), so a rerun's parent reads no summary of the run before. A kill during that move can
  leave the folder with no manifest and the record in `_history/.incoming`; the next run makes the entry
  whole first. A rerun that fails or is killed later leaves its own `failed` or `running` manifest, and
  the run before it stays whole in `_history`.
  A `metrics.json` may stand beside that manifest (a kill after the file was saved, or a stage that
  writes it while it runs); `read_run_record` refuses an unfinished manifest, so a reader through it
  never pairs that file with a record. The earlier run's other files are not moved, so a rerun may
  overwrite them. One run writes a folder at a time: the run holds an exclusive `flock` on it, and a
  second run into the same folder stops before it moves anything. The lock lives as long as the parent
  or any shard child, which inherits it (below). Where the filesystem takes no lock the run logs a
  warning and goes on. A kernel starts from an empty working folder, so `_history` comes from reruns
  into one folder, as local runs make. A promotion (`promote`, with or without `--from-dir`) leaves
  every `_history` folder out of what it copies; with `--merge` it does not clean a downloaded dataset
  version that already holds one. `find_input` still returns a manifest of any status when no `done`
  one is found. `read_run_record` refuses the unfinished ones.
  A rollouts folder whose manifest reads `failed` stops every stage that takes rollouts as an input,
  because a refused or broken rerun leaves the files of the run before under a manifest that is not
  theirs (before, `jepa-features` and `jepa-train` went on and reported success). Run the rollouts
  stage again until it finishes, or pass `accept_failed_rollouts: true` (`-o accept_failed_rollouts=true`)
  to read the finished rollouts the folder holds; the reader's manifest then records the input's status
  `failed` and the setting. The setting is a boolean and nothing else (2026-12-15): beside a `failed`
  input a quoted `"false"`, `1` or any other value stops the stage before it reads a rollout (before,
  any true-ish value read the folder and the manifest kept the odd value). Beside an input that does
  not read `failed` the setting decides nothing and is not checked. `-o accept_failed_rollouts=true` gives
  the boolean, since `-o` values are parsed as YAML. Blocked motion in `eval` mode takes no setting
  outside its launch keys, this one included: there the rollouts stage is run until it finishes.
  Seeding is another path with another rule: a `rollouts` run that seeds from a mounted earlier run
  judges it by generation, as it judges its own folder on a resume, and not by that run's status.
  A reader can still use finished rollouts from a `running` or `partial` input. For a `partial` or `done`
  manifest carrying `metrics.generation_sha256`, every stage compares that digest with the full generation
  record before using the folder. A missing or different record can indicate an interrupted pull.
  The edit critic also checks that its features manifest is `done` or `partial` and that the recorded
  latents agree with its encoder settings (`docs/01` §6.6, ADR-052).
- **Both T4s**: `rollouts` shards work across `cuda:0` / `cuda:1` with one child process per GPU
  (`n_gpus: auto` in `configs/rollouts.yaml` → each child runs `python -m world2.kaggle.stage
  --config-file …` with `shard=i, n_shards=2`, `shard_child: true` and `CUDA_VISIBLE_DEVICES=i`, same
  output folder; implemented 2026-11-05). A child is given what its parent has left (round 5): its whole
  budget is the parent's remaining working time (`--timeout-s`, with `--margin-s 0`), and a parent
  whose budget already says stop launches no child. Before, a child got the parent's deadline and
  the parent's margin again, the margin was capped against a short timeout, and a child could start
  rollouts or latents after the parent's stop, which the single-device path never did (so on `main`
  too). One limit stays (2026-12-15): a child's clock starts when its own process has started, after
  its imports and its config are loaded, so its stopping time lies that start-up time after the
  parent's, and inside that window a child can begin work the parent would not: one rollout or
  encode, or several when each is shorter than the window (a simulated 2 s start-up put the parent's
  stop at 110 s and the child's at 112 s; not measured on Kaggle).
  `shard_child` is set by the launcher
  (`_launch_shards`) only; a config never sets it by hand. A child is part of its parent's run: it
  writes its part, no manifest or `metrics.json`, moves nothing to `_history` and takes no lock of its
  own; it inherits the parent's locked folder descriptor (`pass_fds`), so the folder stays held until
  the parent and every child have exited. A run with `n_shards` > 1 and no `shard_child` is an
  ordinary run, recorded and locked; in `rollouts` it writes or checks the generation record itself,
  seeds and makes only its share, and its `complete` and status speak of that share (`requested` stays
  `n_rollouts`; round 4).
  The `rollouts` parent records the generation key and reads every rollout folder against it before
  it launches the children; each child checks the key, never writes it, and reads its own rollouts
  by their state (since 2026-12-13 and 2026-12-14). When a child dies, the parent makes the missing
  rollouts single-process from the source it chose, without seeding again. The parent's `n_rollouts`
  and `actions` count finished rollouts only.
  `jepa-features` shards the same way (each child encodes every `n_shards`-th rollout into the shared
  `latents/`, after it checks every latent of the folder with its own encoder's class; the parent
  checks the folder before and after the children, runs the single-process path with the class check
  when a child exits non-zero or rollouts are left, on the encoder's device, and writes `norm.json`;
  since 2026-12-14). A parent whose budget is spent before any child is launched runs that path as
  well (2026-12-15): it loads the encoder once, checks every latent with the class and encodes
  nothing, so a spent run on two devices refuses what a spent run on one device refuses. That
  recovery runs in the time budget left, so it can end `partial`; `norm.json`,
  `latent_dim` and `finite` are written over the latents that exist when it ends, also when it encoded
  every one that was missing (round 4; before, a recovery after children that had encoded nothing
  left `latent_dim` and `finite` out of the metrics; `norm.json` was written either way, and an
  earlier text here said all three were left out). No
  DataParallel. The refiner may split its model across both cards with
  `device_map`.
- **Quota is wall time**: every push passes `-t`, stages honour `--max-minutes`, outputs are fp16
  / mp4 to stay under the 20 GB cap, and a kernel is never left idle.

### Budget per stage: planned vs used

GPU-hours are T4 session wall time; dual-T4 kernels count once. Used = every kernel version of that stage on both
scenes through 2026-11-09 (the per-round sums are in the sections below and in `memory/SESSION_LOG.md`).

| Stage | Kernel(s) | GPU-h planned | GPU-h used | Notes |
|---|---|---|---|---|
| smoke | `smoke` ×2–3 | 0.5 | 1.6 | 18 versions: mount layout, gsplat/torch combinations, wheel builds, three cu130 hunts |
| recon | `recon` per scene | 4 | 0.6 | 7k MCMC steps, ≤ 1k px, cap 600k (room) / 800k (garden): 14–17 min per scene |
| proxy | `proxy` per scene | 1.5 | 0.9 | SAM 2.1-small on `max_views` 120 (≈ 1.9 s/view on T4), lifting, OBBs, refinement; two kernels per scene |
| reloc_real (S4 §6.7) | `reloc-real` per scene (T4, after `proxy`) | — | 0 | run once, on `living_room` (kernel v1, 2026-12-04; after this table's window, so not in its sums): 40 frames, 1380.61 s of search (`metrics.seconds`, 0.3835 GPU-h), 1432.8 s to the end of its log; recon's held-out frames searched against the proxy splat, three arms, about 107 renders per frame and arm → `real-reloc.json`; the budget is asked before each frame and every finished frame is kept in `real-reloc.progress.json`, so a stopped run ends `partial` with a partial record (no median: the S4 gates read pending) and a re-run with the same frames and settings resumes; `configs/kaggle/reloc_real.yaml`: `timeout_s` 3600, `gpu_stack: true`, `upstream: [proxy]`, the capture from `--dataset world2-capture-<scene>` (an own capture) or `--upstream capture,proxy` (a benchmark scene) |
| name_objects | `name-objects` per scene (CPU) | 0 | 0 | CLIP ViT-B/32 over ≈ 350 mask crops, ≈ 1 min; mounts the proxy + capture kernels |
| rollouts | `rollouts` | 4 | 2.6 | room v1–v4 (1.3 h of fixes), v5 (diverse actions), v6 ×2 (press segments), garden v1; 300 × 60 frames in ≈ 19 min on 2 × T4 |
| jepa | `jepa-features`, `jepa-train`, `jepa-plan-eval` | 8 | 11.0 | features 5–6 min on 2 × T4, train 52–70 min, plan eval 17–35 min; eight rounds (room v1 → v9-reloc, garden v1 → v8) because planning took five protocol iterations (ADR-008 → ADR-014) |
| refiner (optional) | `refiner-probe`, `refiner-train`, `refiner-eval` | 12 | 4.2 | probe 0.2 h, train 1.7 + 1.8 h, eval 0.1 + 0.3 h; room only |
| edit (S3) | `edit` per scene (`world2-edit-<scene>`) | — | 0 | not run yet; scan and demo, see below |
| eval | `eval` per scene (CPU) | 2 | 0 | ≈ 1 min each; regenerates `eval/report.{json,md}` = the results page |
| **total** | | **≈ 35** | **≈ 21** | one week instead of 3–4; ≤ 30 h in any week held |
| blocked_motion (S2, 2026-11-16; after the totals above) | `blocked-motion` -s2-tune, -s2-eval (room, dual T4) | 4.0 (S2 ceiling) | 2.2 | `configs/kaggle/blocked_motion.yaml`: `timeout_s` 3600, `margin_s` 300; tuning 0.8217 h (20 goals, four arms) + evaluation 1.4228 h (80 goals, two arms) from the S2 ledger, each the stage seconds plus a 180 s start-up; 4.4889 allocated GPU-h on the two T4s (docs/03 §4.5.1) |

The `edit` kernel (S3, `configs/kaggle/edit.yaml`): T4, `gpu_stack: true`, timeout 1200 s, margin 120 s,
`upstream: [proxy]`; the demo run with the critic replaces it with `--upstream proxy,rollouts,jepa_features,jepa_train`
and `--timeout 2160`. Every push passes `-o renderer=gsplat`: the template forwards only overrides, so a missing GPU
stack fails the run instead of falling back to the CPU renderer. The scan passes `-o scan=true`, the demo
`-o edits=configs/edits/<scene>/<name>.json`; commands in `docs/runbooks/kaggle-run.md` §4a.

## 5. The smoke kernel

`make kaggle-smoke` is always the first real run. Within a 20-minute `-t` it:
1. prints versions, installs or builds wheels (first build ≈ 5–10 min `[estimate]`);
2. runs `pytest tests -q -m "not gpu"` then `tests/gpu/`: gsplat rasterize 5 k Gaussians at 256 px
   forward + backward; SAM 2.1-small automatic masks on one image under fp16 autocast; V-JEPA 2
   ViT-L fp16 on a random 16×256×256 clip (token shapes, NaN check); MuJoCo EGL render of a box
   scene; pycolmap on 12 SimRoom renders; mp4 write;
3. writes `smoke_report.json {versions, timings, peak_mem}` and `wheels/`.
Pass = everything green in under 10 minutes.

### Smoke results so far

| Run (2026-11-03 unless dated) | Outcome |
|---|---|
| v7 | no source: dataset mounted at `/kaggle/input/datasets/<user>/world2-src/`, kernel looked at `/kaggle/input/world2-src/` |
| v8 | source found; `install_gpu_stack` crashed (`str` passed for a `Path`) |
| v9 | stage ran (616 s wall, 394 s stage): mp4 ok 0.4 s · mujoco_egl ok 1.1 s · vjepa2 ok 17.5 s (load) / 1.46 s per 16-frame clip, latents `[1, 8, 16, 1024]`, peak 2.0 GB · sam2 ok 5.8 s per 640×480 image, peak 2.0 GB · **gsplat failed** (JIT build 308 s, then gsplat 1.5.3 `rasterize_to_pixels` asserts on `backgrounds` with `packed=True`) · **pycolmap failed** only because its test images are rendered with gsplat. Versions: Python 3.13.15, torch 2.11.0+cu128, gsplat 1.5.3, transformers 5.16.1, mujoco 3.17.0, pycolmap 4.2.1, diffusers 0.40.0. |
| v10 | **all six green** (632 s wall, 402 s stage; installs 210 s of which sam2-from-git 119 s): mp4 ok 0.41 s · mujoco_egl ok 1.07 s · gsplat ok 325 s (315 s JIT build, 91 604 Gaussians fwd+bwd at 640×480, peak 0.06 GB; per-frame time not yet measured separately) · vjepa2 ok 16.3 s, 1.35 s per 16-frame clip, peak 1.98 GB · sam2 ok 5.6 s per image, peak 2.03 GB · pycolmap ok 28.1 s, **20/20 SimRoom renders registered, 1 058 points**. `wheels/` now carries `torch_extensions/py313_cu128/gsplat_cuda/gsplat_cuda.so` (23 MB), promoted to `world2-wheels`. |
| v11 (2026-11-04) | 730 s, all six green; gsplat **7.7 ms per 640 × 480 forward** (91 604 Gaussians); details in "First real stages" below |
| v12 (2026-11-04) | **all six green** (514 s wall, 97 s stage): wheel cache `ok`; the restored JIT cache was accepted for the first time (`ninja: gsplat_cuda: no work to do`, gsplat first render 11 s) and `gsplat-1.5.3-cp313-cp313-linux_x86_64.whl` (compiled `gsplat.csrc`, sm_75) was built in 363 s → promoted with the other wheels to `world2-wheels` |
| v13 (2026-11-04) | 152 s wall: the gsplat wheel was mounted but `pip --no-index` failed on its `jaxtyping` dependency → gsplat from PyPI again (JIT cache accepted, first render 1.2 s) |
| v14 (2026-11-04) | **146 s wall**: `gsplat: ok(wheel, csrc=True)` (installed from the cache with PyPI enabled for dependencies, pinned to the wheel's version), first render 1.2 s, no CUDA build; all six green |
| v15 (2026-11-05) | 173 s on a **cu128** image after the pool started mixing cu128 / cu130: cached wheel imports (`csrc=True`), promoted as `world2-wheels` with `cu128/gsplat-*.whl` |
| v16 / v17 / v18 (2026-11-08) | three pushes in a row to catch a **cu130** image for the missing `cu130/` wheel: all three landed on **cu128** (126–135 s wall each, `gsplat: ok(wheel cu128/, csrc=True)`, `ninja: no work to do`), while both plan-eval kernels of the same hour landed on cu130 and paid a 300 s JIT each. The image is luck, so the wheel build moved out of the smoke kernel: **every GPU kernel now builds the gsplat wheel its own tag lacks** (`install_gpu_stack(build_missing_wheel_to="/kaggle/working/wheels")` → `wheels/<tag>/gsplat-*.whl`, built with `pip wheel --no-build-isolation` in ≈ 6 min — the time the JIT would have cost — then installed, so that kernel already runs on the compiled extension) and `make kaggle-promote-wheels-from STAGE=… SCENE=… SUFFIX=…` merges it into `world2-wheels` keeping the other tags |

Pass criteria for later GPU kernels (with `world2-wheels` mounted): `gsplat: ok(wheel)` in the
`[run] gpu stack` line and no `gsplat: CUDA extension has been set up` line in the log. A kernel on a tag
without a wheel shows `gsplat_wheel: gsplat==1.5.3 → ['gsplat-…whl'] in … s` instead and `→ built <tag>/…
csrc=True` on its `gsplat` entry; promote that kernel's `wheels/` once.

### First real stages (2026-11-04)

| Kernel | Outcome |
|---|---|
| `fetch_models` v2/v3 (CPU) | v2: HF snapshots in the Hub cache layout came back without their weight blobs (links dropped by the kernel-output download); v3 (18 s): plain-file snapshots, SAM 2.1-small 0.37 GB, V-JEPA 2 ViT-L 1.30 GB, menagerie `unitree_go2` → `world2-models` |
| `fetch_data` v1 (CPU) | 360_v2.zip (11.6 GB) at ≈ 170 MB/s from `storage.googleapis.com`, stage 87 s: `room` 311 frames at images_4 (779×519), 311 registered, 112 627 points → `world2-data` (113 MB) |
| `capture` v1 (CPU) | 42 s; kernel output of `fetch_data` found at `/kaggle/input/notebooks/<user>/<slug>/artifacts/…` |
| `smoke` v11 (T4) | 730 s, all green: gsplat 7.7 ms per 640×480 forward (91 604 Gaussians), first render 304 s because the promoted cache had no `.o` objects (now saved: 29 `.o`, 48 MB, re-promoted); vjepa2 1.43 s/clip; sam2 5.7 s/image; pycolmap 20/20. `pip --no-index … SAM-2` found the wheel but not its `hydra-core` dependency → PyPI stays enabled for that step |
| `recon` v1 (T4) | 984 s wall, 832 s stage: gsplat MCMC 7 000 steps, 112 627 → 600 000 Gaussians (cap), ≈ 0.07 s/step at 779×519; **PSNR 31.87 / SSIM 0.937** on 8 held-out views (per view 28.7–33.7 dB); splats.pt 140 MB. 309 s of the stage were the gsplat JIT rebuild (cache fix above), sam2 rebuilt from git because the wheel was requested as `sam2` instead of `SAM-2`. |

### JEPA chain v6 on mipnerf360_room: pose head + metric planning objective (2026-11-06/07)

Features v5 and rollouts v5 are reused as upstream (`--upstream-suffix rollouts=-v5,jepa_features=-v5`);
`jepa_train` and `jepa_plan_eval` now list `rollouts` in `upstream` so `rollout.npz` poses are
mounted next to the latents.

| Kernel | Outcome |
|---|---|
| `jepa_train` **-v6** v1 (e8cdd73, T4) | 4215 s wall (4134 s stage): 16 000 × 32 on 6 300 windows (context 4 + horizon 6), 0.26 s/step; loss 1.06 → 0.67 (tf 0.41, ro 0.47, pose 0.009 / 0.011); held-out improvement over copy-last 40 / 42 / 44 / 44 / 42 / 40 % at h = 1–6; **pose head 0.020 m / 1.8° at h = 6** (robot moved 0.28 m); cu130 image, gsplat JIT rebuilt (the stage does not render) |
| `jepa_plan_eval` **-v6** v1 (3dfa788, T4) | 1127 s stage: predictor −40 … −45 %; critic AUROC **0.91** (shuffle 1.00, reverse 1.00, wrong actions 0.72); pose gate PASS; **planning 15 / 20** (mean closest 0.64 m from 1.59 m; hits in 7–39 steps, 7–44 s per goal; the 5 misses pressed into obstacles with 61–69 blocked moves) |
| `eval` **-v6** v1 (4da65c9, CPU) | 63 s stage: `report.json` over recon, proxy, rollouts v5, jepa_features v5, jepa_train v6, jepa_plan_eval v6 → `docs/results/mipnerf360_room.md` |

GPU: train 1.17 h + plan eval 0.33 h ≈ **1.5 GPU-h** for the round (no tuned re-run needed).

### Garden chain: the second Mip-NeRF 360 scene, open-ground layout (2026-11-07)

`mipnerf360_garden` (185 images at `images_4` = 1297 × 840, outdoor: lawn, round table with a vase,
hedges, no walls) through the whole chain on the plain kernel ids `world2-<stage>-mipnerf360-garden`
(code c0f8310 → 2eaad49). `fetch_data` → `make kaggle-promote-data SCENE=mipnerf360_garden` (now
`--merge`: the new `world2-data` version keeps `room`; v4 of the dataset holds both under
`artifacts/fetch_data/`) → `capture` → the GPU stages. The proxy runs with `layout: open` (ADR-009).

| Kernel | Outcome |
|---|---|
| `fetch_data` v1 (CPU) | 726 s wall (stage 498 s): 360_v2.zip again, `garden` 185 frames at images_4, 185 registered, 138 766 points → `world2-data` v4 (339 MB, room + garden) |
| `capture` v1 (CPU) | 38 s: 185 frames / 185 cameras copied from the dataset |
| `recon` v1 (T4, cu130) | 1086 s wall (stage 1036 s, 320 s of it the gsplat JIT rebuild): 161 train / 24 val views at **1024 × 663** (`max_image_side`, downscale 0.79), MCMC 7 000 steps, 138 766 → 800 000 Gaussians (cap), 0.1 s/step; **PSNR 25.08 / SSIM 0.802** on 8 held-out views (21.0–27.7 dB) — gate ≥ 24 / ≥ 0.80 ✓ (just); splats.pt 195 MB |
| `proxy` v1 (T4) | 801 s wall (stage 740 s: SAM 2 229 s at 1.9 s/view × 120, lift 42 s, refine 131 s): floor plane 244 912 inliers (tilt 0.4°, the lawn — the table top at 0.6–0.7 m is the second height peak and was not chosen), metric scale 0.499, **open layout**: 16-vertex hull of the dense lawn, 67 m², 0 walls, no ceiling; 36 boxes, median mask IoU 0.58, settles — but a SAM segment of the lawn/patio lifted to a 5.8 × 5.6 × 0.35 m static slab that left the robot **2.6 m²** of free floor |
| `proxy` **v2** (T4, 2eaad49) | 837 s wall (stage 775 s): `is_architecture` now also treats a box covering ≥ 30 % of the floor and thinner than a tenth of its narrower side as ground; **39 boxes** (5 dynamic), median mask IoU **0.58** (26/39 ≥ 0.5, mean 0.34 → 0.55), settles (0.01 mm, deterministic); robot grid **27.7 m²** free in one connected patch, camera grid 36 m² |
| `rollouts` v1 (2 × T4) | 863 s wall (stage 805 s, 0.08 s/frame per GPU): **200/200** × 60 frames (256 × 192, follow / first / orbit), 65 A* + 135 walks, turning 42 % of frames, stopped 3 %, reverse 3.6 %, full speed 23 %; coverage mask blocks 39 % of the grid; pulled r00000–r00005 replay on the local CPU with identical actions and robot poses (object poses within 1e-11) |
| `jepa_features` v1 (2 × T4) | 326 s wall (stage 248 s): 200/200 rollouts → (30, 16, 1024) fp16 latents, finite |
| `jepa_train` v1 (T4, v6 config) | 4127 s wall (stage 4053 s): 16 000 × 32 on 4 200 windows (context 4 + horizon 6, 420 held out), 0.25 s/step; loss 1.33 → 0.66 (tf 0.41, ro 0.46, pose 0.009 / 0.012); held-out improvement over copy-last **42 / 43 / 44 / 44 / 43 / 41 %** at h = 1–6 (gate ≥ 30 % at h = 4 ✓); **pose head 0.028 m / 1.4° at h = 6** (robot moved 0.58 m; 0.014 m / 0.9° at h = 1) — gate < 0.3 m ✓ |
| `jepa_plan_eval` v1 (T4, cu130, gsplat JIT 321 s) | 1087 s wall (stage 1010 s): predictor on all 4 200 windows −43 … −46 %; critic AUROC **0.92** (shuffle 1.00, reverse 1.00, wrong actions 0.75; 200 clips); pose gate PASS (0.028 m); **planning 16 / 20** (default protocol: start heading ±0.8 rad off, 16-frame goal clip, CEM horizon 6 × 96, latent + 2.0 × metres + 0.3 × heading): mean closest 0.64 m from a 2.31 m mean start, hits in 8–27 steps with 0 blocked moves (one with 12) and 0.9–2.6 m driven; the 4 misses (goals 6, 15, 16, 19) spent 50–73 of 80 moves blocked against the table / hedge band and ended 0.9–2.5 m away |
| `eval` v1 (CPU) | 50 s wall (stage 3 s): `report.json` / `report.md` over recon, proxy v2, rollouts, jepa_features, jepa_train, jepa_plan_eval (all found on the mounted kernel outputs) → `docs/results/mipnerf360_garden.md` |

GPU: recon 0.30 h + proxy 0.22 + 0.23 h + rollouts 0.24 h (2 × T4) + features 0.09 h (2 × T4) + train 1.15 h + plan eval 0.30 h ≈ **2.5 h of T4 session time** (2.9 h counting both cards of the dual-T4 kernels; budget 4 h).

### JEPA plan-eval v7 on mipnerf360_room: obstacle-aware metric planning, no retrain (2026-11-07)

The v6 predictor is reused as upstream (`--suffix -v7 --upstream-suffix rollouts=-v5,jepa_features=-v5,jepa_train=-v6`);
one kernel runs both localisation protocols (`localization: deadreckon`, `localization_ablations: [gt]`), so a plan-eval
kernel is ≈ 2 × 8–9 min of planning plus metrics and the gsplat JIT.

| Kernel | Outcome |
|---|---|
| `jepa_plan_eval` **-v7** v1 (34c007b, T4, cu130, gsplat JIT 313 s) | 1604 s wall (stage 1522 s): A*-on-the-proxy waypoints (lookahead 0.9 m), collision term 2.0, poses in the head's native frame (first context step). **Dead-reckoned 13 / 20** (goals 0, 2, 3, 6, 7, 10, 17 missed; drift at the end 0.00–0.21 m on hits, 0.57–1.52 m on misses; 248 blocked moves, 138 re-plans), **gt pose 15 / 20** (6, 7, 10, 17, 18 missed; 364 blocked). Diagnosis from the traces: on the stuck goals the chosen sequence's collision term is 0 and the planner's predicted goal distance reaches ≈ 0 while the robot drove 0.4–0.6 m in 40 steps — after blocked steps the pose head imagines context motion that never happened, so with the first-context-step frame every predicted horizon pose already lies past the obstacle |
| `jepa_plan_eval` **-v7** v2 (b8a672e, T4, cu130, gsplat JIT ≈ 310 s) | 1395 s wall (stage 1307 s): poses anchored at the last context step (`pose_anchor: current`), collision term 4.0 on the grid inflated by a further 0.1 m, carrot path on that grid. **Dead-reckoned 13 / 20** (misses 0, 2, 6, 7, 10, 17, 18: 14–43 blocked moves, drift 0.43–1.54 m at the end, every miss ends with the planner believing it is at the goal; hits drift 0.011 m per step; 212 blocked moves in all, 118 re-plans; 24 s per goal), **gt pose 20 / 20** (4 blocked moves in all 20 episodes, mean closest 0.45 m, 14 s per goal); one-step pose error 0.037 m / 0.030 m |
| `jepa_plan_eval` **-v7** garden v1 (ebf88db, T4, cu130, gsplat JIT 311 s) | 2142 s wall (stage 2063 s): the garden v1 predictor (v6 config) with the same v7 planner config. **Dead-reckoned 17 / 20** (v1 protocol: 16 / 20; misses 3, 16, 19 with 5 / 27 / 50 blocked moves and 0.78 / 0.59 / 2.44 m of drift; 87 blocked moves in all, 45 re-plans; hits drift 0.10–0.50 m over 8–30 steps), **gt pose 20 / 20 with 0 blocked moves** (goal 19 follows a 3-corner A* path of 3.43 m around the table, 2.91 m as the crow flies); one-step pose error 0.032 / 0.029 m |

GPU: room plan eval v1 0.45 h + v2 0.39 h + garden 0.59 h ≈ **1.43 GPU-h** for the round (budget 2 h; the eval kernel is CPU, 61 s). No retrain: the v5 rollouts hold no blocked steps (`n_blocked_steps: 0` in every pulled `meta.json`), so a blocked-step head has nothing to learn from — see the session log.

### Refiner probe, M5 (2026-11-07)

| Kernel | Outcome |
|---|---|
| `fetch_models` v4 (CPU) | 131 s: SAM 2 / V-JEPA 2 / menagerie found on the mounted `world2-models` and skipped; the Wan snapshot landed (transformer re-saved fp16) but the umT5 download ran out of disk — the scratch sat inside `/kaggle/working` (≈ 20 GB allowance; 5 shards download concurrently as `.incomplete` files) |
| `fetch_models` v5 (CPU) | 829 s: Wan2.1-T2V-1.3B-Diffusers snapshot 12 s, transformer fp16 5.68 → 2.84 GB, umT5-XXL (bf16, CPU) encoded the fixed prompt in 744 s → `prompt_embeds.pt` (1, 512, 4096) fp16, 41 real tokens; scratch under `/kaggle/tmp`, deleted; output 3.38 GB → `world2-models` (merged over the 1.6 GB current version with `make kaggle-promote-models`) |
| `refiner_probe` v1 (50ab95f, T4) | 100 s: `no local snapshot for Wan-AI/…` — pushed one minute after the new `world2-models` version reported `ready`, the kernel mounted the previous version (the dataset's file list already showed the Wan files); the stage now logs the models dir, its snapshots and the mounts |
| `refiner_probe` v2 (1643063, T4) | ≈ 300 s: snapshot found (`/kaggle/input/datasets/shengruan/world2-models`), transformer fp16 loaded in 152 s (3.38 GB with the VAE), 240 LoRA layers / 12.1 M trainable; failed in the first step — the LoRA adapters were created on the CPU next to the CUDA base layers (CPU tests never see a device mismatch) |
| `refiner_probe` v3 (523a0eb, T4) | 312 s wall, stage 260 s (load 143 s, VAE encode of 8 × 3 clips 57 s): **40 LoRA steps at 17 × 256 × 256, peak 3.30 GB, 1.07 s/step** (first 1.95 s), loss 0.29 → 0.22, 20-step inference 6.2 s + decode 5.3 s, `sample_grid.png` (proxy \| refined \| target) → `docs/results/mipnerf360_room/refiner_probe_v3_proxy_refined_target.png`; **gate: go**, fallback unused |
| `refiner_train` v1 (6659611, T4) | 6 256 s wall, stage 6 201 s: load 213 s, VAE encode of 16 val + 320 train clips (160 rollouts × 2, native 256 × 192, fp32 VAE) 1 668 s at 4.9 s per clip (3 encodes each), **3 000 LoRA steps at batch 2 in 1.41 s/step, peak 3.54 GB**, train loss 0.24 (first 100) → 0.16 (last 1 000), held-out velocity loss 0.354 → 0.123 (0.163 at 500, 0.153 at 1 000, 0.137 at 2 000; still falling), `lora.pt` 48 MB + `ckpt_latest.pt`, `complete` |
| `refiner_eval` v1 (6659611, T4) | 373 s wall, stage 327 s: load 110 s, `lora.pt` (482 adapter tensors, step 3 000) from the mounted train kernel, 12 held-out clips sampled in 9.3 s each (20 Euler steps) + VAE decode, **LPIPS-AlexNet refined 0.313 vs proxy 0.787 (12 / 12 wins), PSNR 17.1 vs 7.7 dB, SSIM 0.48 vs 0.36, VAE round trip 0.038**, peak 4.42 GB; grids + `compare_*.mp4` (proxy \| refined \| target) for 4 clips, three grids in `docs/results/mipnerf360_room/refiner_eval_v1_*` |

### Blocked-step chain v6 / v8 on mipnerf360_room: press rollouts, blocked-step head, blocked-aware dead reckoning (2026-11-08, ADR-013)

New ids for the whole chain below the proxy (`--suffix -v6` for rollouts and features, `-v8` for train, plan eval and
eval; `--upstream-suffix rollouts=-v6,jepa_features=-v6,jepa_train=-v8,…`), so the v5 / v6 / v7 outputs stay. The
rollouts kernel first ran at 62ec37f (kernel v1): a local re-simulation of its config showed 8 of 25 A* rollouts
blocked for 26–57 of 60 frames — the same stuck-after-the-turn behaviour as in v5, where `meta.json` of all 300 pulled
rollouts gives **1 603 blocked frames in 42 of the 94 A* rollouts (8.9 % of the dataset)**, so the v7 diagnosis
("zero blocked steps in v5") was wrong about the count and right about the kind: those frames are a static robot
facing a wall for most of a rollout, never the approach-then-block transition the planner meets. The A* policy was
fixed (turn in place first, re-plan a blocked `FollowPath`, half-cell clearance for path shortcuts) and the kernel
re-run as v2; v1's output is no longer reachable from the CLI (`kernels output` serves the latest version).

| Kernel | Outcome |
|---|---|
| `rollouts` **-v6** v1 (62ec37f, 2 × T4) | ≈ 24 min: press policy but the v5 A* behaviour (local re-simulation of the config: 8 of 25 A* rollouts blocked for 26–57 frames, ≈ 20 % of all frames blocked, half of them the stuck kind); superseded by v2 before anything was built on it, output no longer reachable (`kernels output` serves the latest version) |
| `rollouts` **-v6** v2 (4fb12bb, 2 × T4) | stage 1118 s (wall ≈ 20 min `[verify]`, log pull rate-limited): **300/300**, 135 A* + 108 press + 57 walks (`blocked_frac` 0.45 / `astar_frac` 0.4), **2 073 blocked frames = 11.5 %** of 18 000, in exactly the 108 press rollouts (A* and walks 0 — the fix holds on the real room); turning 45 %, stopped 10 %, reverse 1.2 %, full speed 16 %, mean \|ω\| 0.32; sim_sanity ok; the 30 pulled rollouts (r00000–r00029) re-simulate **bit-exactly** (max \|Δpose\| = 0, same actions and blocked flags, `blocked_expected` = `n_blocked_steps` on every press rollout: 14–24 of 60); r00003 (follow camera): mean \|Δrgb\| between consecutive frames 14.4 on free forward steps, **0.01 on blocked steps without rotation** (identical frames), 18.5 on blocked steps with rotation — the visual signal is there |
| `jepa_features` **-v6** v1 (544f108, 2 × T4) | ≈ 380 s wall (stage 295 s): **300/300** rollouts encoded with V-JEPA 2 ViT-L fp16, 150 per GPU at 1.05 s per rollout, latents (30, 16, 1024) finite; every latents file carries `pose` (30, 3) and the new **`blocked`** (30,) label (r00002: 12 of 30 steps, r00003: 10.5 — the half comes from a tubelet with one blocked frame) |
| `jepa_train` **-v8** v1 (5ba11ac, T4, `train.steps=12000`) | stage 3088 s: 12 000 × 32 on 6 300 windows (context 4 + horizon 6, 630 held out), 0.26 s/step; loss → 0.77 (tf 0.47, ro 0.52, pose 0.013 / 0.015, blocked BCE 0.007 / 0.011); held-out improvement over copy-last **33 / 36 / 38 / 38 / 36 / 34 %** at h = 1–6 (gate ≥ 30 % at h = 4 ✓; v6 had 40–44 % on the v5 data — 11 % of the frames now carry no motion); **pose head 0.025 m / 2.4° at h = 6** (robot moved 0.43 m; 0.011 m at h = 1; gate < 0.3 m ✓); **blocked head AUROC 1.000** in rollout mode on 3 780 held-out steps (precision 0.91, recall 0.99 at 0.5, positive rate 11.2 %; 1.000 / 0.998 per horizon step; teacher-forced 1.000) — gate ≥ 0.8 ✓, with the caveat that held-out *windows* come from the same rollouts as the training windows (the split protocol since v5), so the closed-loop score in plan eval is the honest one |
| `jepa_plan_eval` **-v8** v1 (3b8f944, T4, cu130) | 1397 s wall (stage 1318 s): predictor −33 … −39 % (h = 1–6); critic AUROC **0.88** (shuffle 1.00, reverse 1.00, wrong actions 0.65); pose gate PASS (0.025 m); blocked-head gate PASS (held-out AUROC 1.000). **Dead-reckoned 13 / 20** (misses 0, 1, 2, 6, 7, 10, 17: 10–67 blocked moves of 80, drift 0.48–1.26 m **and 38–98° of heading** at the end, vs 1–19° on the 13 hits; 249 blocked moves and 133 re-plans in all, mean closest 0.69 m from 1.59 m, 24 s per goal), **true pose 20 / 20** (6 blocked moves, mean closest 0.44 m, 14 s per goal). The blocked head fired on **2** executed steps: closed-loop its probability on the 111 steps the grid refused is 0.011 on average (median 0.000, one above 0.5; AUROC 0.50 against the executor) although it is 1.000 on held-out windows; the position drift per step is the same on free and blocked steps (0.019 vs 0.013 m) — the misses are a heading-drift problem, not a blocked-translation one (ADR-013 outcome) |
| `eval` **-v8** v1 (f93a15d, CPU) | 51 s wall (stage 3.3 s): `report.json` over recon, proxy, rollouts v6, features v6, train v8, plan eval v8 (all six found on the mounted kernel outputs) → `docs/results/mipnerf360_room.md` |
| `jepa_plan_eval` **-v8-tuned** v1 (f93a15d, T4, `yaw_source=command`, dead-reckoned protocol only) | 967 s wall (stage 889 s): the one tuned re-run — the dead-reckoned heading integrates the *commanded* rotation of the executed frames (applied in full by the executor, blocked or not), the translation still comes from the pose head. **Dead-reckoned 18 / 20** (misses 9: 0.58 m from the goal at the end, 29 blocked moves; 10: wedged against the band with 67 blocked moves, closest 2.06 m — a miss under the true pose too in v7 v1); heading drift **0.0°** on every goal, position drift 0.02–0.41 m at the end (mean 0.18 m, vs 0.39 m with the head's heading), 141 blocked moves and 77 re-plans in all (249 / 133 before), mean closest 0.53 m from 1.59 m, 19 s per goal; the blocked head still never fires (0 held steps, closed-loop accuracy 0.92 only because 73 % of the steps are free) |

GPU: rollouts v1 0.40 h + v2 0.33 h + features 0.11 h + train 0.88 h + plan eval 0.39 h + tuned 0.27 h ≈ **2.38 GPU-h** of
session time (budget 2.5 h; the eval kernel is CPU). Planning on room: v6 15 / 20 → v7 13 / 20 dead-reckoned (20 / 20
true pose) → v8 13 / 20 dead-reckoned with the head's heading, **18 / 20 with the commanded heading**, 20 / 20 true pose.

### ADR-014 planner on room (-v9) and garden (-v8): commanded heading, back-off, rollout split, 256 × 192 observations (2026-11-08, later)

Same predictors as before (room train -v8, garden train v1); only the eval protocol changed: `yaw_source: command`
(headline), `backoff_after 3 / backoff_steps 2 / backoff_speed −0.5`, `image: [256, 192]`, `critic_window: train`.

| Kernel | Outcome |
|---|---|
| `jepa_plan_eval` **-v9** room v1 (8157aa2, T4) | 1326 s wall (stage 1256 s): critic 0.88 on the training window (wrong actions **0.63** — the window did not help); **dead-reckoned 18 / 20** (misses 6: wedged, 40 blocked moves, 6 back-offs, 0.76 m at the end; 7: 1.10 m of translation drift over 3.24 m driven, 11 blocked moves), heading drift 0° everywhere, mean position drift 0.18 m, mean closest 0.47 m, 85 blocked moves / 50 re-plans / 10 back-offs in all, 20 s per goal; **true pose 19 / 20** (goal 6 wedged: 75 blocked moves, 12 back-offs, travelled 0.10 m — the back-off reverses and the carrot pulls straight back in). **Blocked head at 256 × 192: still 0.000** on the 36 refused steps (closed-loop AUROC 0.49) — the resolution hypothesis is refuted |
| `jepa_plan_eval` **-v8** garden v1 (8157aa2, T4) | 1653 s wall (stage 1561 s): the garden v1 predictor (no blocked head); critic 0.90 (wrong actions 0.71); **dead-reckoned 19 / 20** (v7: 17 / 20; miss 2: wedged against the table band, 40 blocked moves, 6 back-offs), heading drift 0°, mean drift 0.16 m, mean closest 0.54 m from 2.31 m, 40 blocked moves in all; **true pose 20 / 20** with 0 blocked moves |
| `eval` **-v9** room v1 / **-v8** garden v1 (CPU) | reports over the six stages of each chain → `docs/results/mipnerf360_room.md`, `docs/results/mipnerf360_garden.md` |
| `jepa_plan_eval` **-v9-reloc** room v1 (efbb05a, T4, **cu130**, `world2-src` pinned to v48) | 1831 s wall (stage 1407 s; **no JIT build**: the kernel found no `cu130/` wheel, built one in 346 s — `gsplat_wheel: … in 346 s (exit 0)`, `→ built cu130/gsplat-1.5.3-…whl (csrc=True)` — and ran on it; the wheel is in its output and was merged into `world2-wheels` v8 with `make kaggle-promote-wheels-from`). Same protocol as `-v9` plus **re-localisation against the splat every 5 steps** (ADR-014 amendment; ≈ 54 renders per correction at 256 × 192). **Dead-reckoned 20 / 20** (v9 without it 18 / 20: goal 6 now reached in 36 steps with 39 blocked moves and 6 back-offs, goal 7 in 14 steps — its 0.41 m of drift pulled to 0.04 m at the first correction); 47 corrections in all, estimate drift **0.115 m before → 0.051 m after** each correction, mean shift 0.11 m, drift at the end **0.07 m** (v9: 0.18 m), heading 0.3°; 52 blocked moves / 29 re-plans / 7 back-offs (v9: 85 / 50 / 10), mean closest 0.44 m, 30 s per goal (20 s without). Ablation **`head`** (the pose head's heading + re-localisation): **20 / 20** too (v8 head heading without it: 13 / 20) — drift 0.14 m / 4.3° at the end, 43 corrections that on average did not help (0.148 m before and after: with a wrong heading the photometric search trades heading for position; 11 of 43 moved the estimate away) but kept the heading error at 1–11° instead of 38–98°. **Blocked head closed-loop AUROC 0.475** at 256 × 192 (v8 at 128 × 96: 0.50; v9: 0.49) — the resolution hypothesis is refuted a second time. **Held-out under both split protocols** for the v8 predictor: by window −38.1 % at h = 4, pose 0.025 m, blocked AUROC 1.000 (630 windows of 270 rollouts); by rollout −40.2 %, 0.020 m, 1.000 (630 windows of 30 rollouts) — both `seen_in_training` (the v8 checkpoint was split by window, so no rollout is unseen; a clean by-rollout number needs a `split: rollout` retrain) |
| `eval` **-v9-reloc** room v1 (CPU) | 50 s: `report.json` over recon, proxy, rollouts v6, features v6, train v8, plan eval `-v9-reloc` → `docs/results/mipnerf360_room.md` (the headline protocol now includes re-localisation) |

GPU: room 0.37 h + garden 0.46 h ≈ **0.83 GPU-h**; the re-localisation session added smoke v16–v18 ≈ 0.13 h + plan eval `-v9-reloc` 0.51 h ≈ **0.64 GPU-h** (Part E together ≈ 1.47 GPU-h of the 1.5 h budget; garden with re-localisation not run; ≈ 17.1 h cumulative). Room dead-reckoned: v6 15 / 20 → v7 13 / 20 → v8 13 / 20
(18 / 20 tuned) → v9 18 / 20 → **v9-reloc 20 / 20 headline** (commanded heading + re-localisation); garden: v7 17 / 20 → **v8 19 / 20**.

### Part F: refiner recipe v2 and object names (2026-11-08, ADR-011 outcome / ADR-015)

| Kernel | Outcome |
|---|---|
| `fetch_models` v6 (CPU) | 3 s of stage: everything present on the mounted `world2-models` except the two new entries; `torch/hub/checkpoints/alexnet-owt-7be5be79.pth` 244 MB ok, **CLIP came back as 0.00 GB** — the snapshot ignore list had dropped `pytorch_model.bin`, and `openai/clip-vit-base-patch32` ships no safetensors (only .bin, flax and tf copies) |
| `fetch_models` v7 (CPU, adda3ae) | 17 s of stage: CLIP 0.61 GB (`pytorch_model.bin` + configs + tokenizer) and the AlexNet weights → `make kaggle-promote-models` (`--flat --merge` over the 4.7 GB current version; the upload took ≈ 10 min, Kaggle then reported `ready` for the *old* version 4 for another ≈ 10 min before version 5 appeared with the new files — wait for the version number, not for `ready`) → **`world2-models` v5** |
| `name_objects` room v1 / v2, garden v1 / v2 (CPU) | failed: v1 `AttributeError: 'BaseModelOutputWithPooling' object has no attribute 'norm'` (transformers 5 returns the projected CLIP features in `pooler_output`, 4 returned a tensor) on room and `IndexError` on garden (its proxy masks are 1024 × 663 while the frames are 1297 × 840; the old proxy manifest does not record the cap) — v2 was pushed pinned to `world2-src` 48, a snapshot of the other session's commit without the fix (the source dataset is shared; pin the version `kaggle src` just printed) |
| `name_objects` room v3 (ff8c562, CPU, `world2-src` 50, `world2-models` 5) | 143 s wall, stage 116 s (crops 45 s over 120 views × 67 objects × 600k Gaussians, CLIP scoring 61 s on 4 cores): **24 of 67 named** (sofa 6, shelf 5, piano 4, monitor 3, armchair 2, plant, rug, window, backpack; mean p 0.63; 10 boxes fell back to the projected-Gaussian box); spot check 9 / 10 of the first ten by id right, ≈ 21 / 24 over all (docs/03 §4.3) |
| `name_objects` garden v3 (ff8c562, CPU) | 170 s wall, stage 140 s (800k Gaussians): **28 of 39 named** (garden_table 19, flower_pot 4, bush 3, wheelbarrow, ball) but ≈ 15 right — the table fills the padded crops of the vase pieces and of the tall hedge / wall / trunk boxes behind it (12 wrong, 10 of them `garden_table`), the closed parasol is `wheelbarrow` |
| `refiner_train` **-v2** v1 (a21608a, T4, over `rollouts -v6`) | pushed at the fifth attempt (both GPU slots held by the other session's plan-eval kernels for 12 min); 6 618 s wall, stage 6 574 s: load 158 s, VAE encode of 30 val + 270 train clips (270 rollouts × 1, native 256 × 192, **context view = the clip's first frame**, fp32 VAE) 1 614 s at 5.4 s per clip, then **2 781 of 3 000 LoRA steps at batch 2 before the budget** (1.69 s/step — v1 ran 1.41; cosine lr 1e-6 → 1e-4 → 1.1e-5, conditioning dropout 0.1), peak 3.52 GB; train loss 0.30 (first 100) → 0.18 (last 1 000), held-out velocity loss **0.369 → 0.137** (0.169 at 500, 0.149 at 1 500, 0.139 at 2 500; still falling), one GradScaler skip; `status: partial` with `lora.pt` (47 MB, step 2 781) + `ckpt_latest.pt` + the signed latent cache — a ping-pong kernel could finish the 219 steps (≈ 0.25 GPU-h with the load and the cache copy); the eval ran on this adapter |
| `refiner_eval` **-v2** v1 (ff8c562, T4, `world2-models` 5) | 1 159 s wall, stage 1 095 s: load 141 s, LPIPS AlexNet weights from the mounted `torch/hub` (no download), **30 held-out clips** (clip 0 of every 10th rollout of `-v6`, first-frame context), UniPC 20 steps + CFG 3 over the conditioning: **LPIPS refined 0.364 vs proxy 0.792 (30 / 30 wins)**, PSNR 15.1 vs 7.8 dB, SSIM 0.42 vs 0.34, VAE round trip 0.044 / 29.3 dB; the no-CFG ablation on the same clips 0.365 / 15.6 dB / 0.42 (30 / 30) — guidance changes nothing measurable at this adapter; sampling 9.1 s (CFG: two passes) or 4.9 s (no CFG) + decode 3.8 s per 17-frame clip, peak 4.42 GB; six 3-row grids + mp4s, three in `docs/results/mipnerf360_room/refiner_eval_v2_*` |
| `world2-refiner-latents-mipnerf360-room` v1 (2026-11-09) | the `-v2` train kernel's `latents/{train,val}` (300 fp16 npz + `meta.json` signatures: rollouts `-v6`, first-frame context, 17 frames, native size) promoted with `make kaggle-promote-latents SCENE=mipnerf360_room SUFFIX=-v2`; a `refiner_train` push with `--dataset world2-refiner-latents-mipnerf360-room` over `rollouts -v6` seeds its cache from it and skips the 27 min encode |

### Part G: one eval kernel per scene over the final chains (2026-11-09)

The `eval` kernel now mounts every stage of a chain (`configs/kaggle/eval.yaml`: recon, proxy, name_objects, rollouts,
jepa_features, jepa_train, jepa_plan_eval, refiner_train, refiner_eval; `--upstream` trims the list for a scene without
some of them), records per stage the kernel slug it read, the stage's commit and status from its manifest and the
kernel version passed with `-o kernel_versions.<stage>=<N>` (Kaggle mounts the latest version of a kernel source, so
the number has to come from the push), and renders the summary tables of the results page (sources, M1–M6 scoreboard,
planning protocol with ablation columns, refiner LPIPS). `world2 report --json <report.json> --out docs/results/<scene>.md`
re-renders a pulled report, so the committed page is the kernel's report apart from the key order.

| Kernel | Outcome |
|---|---|
| `eval` **-final** room v1 (85bf292, CPU, `world2-src` 51) | 62 s wall (stage 7.7 s): **9 / 9 stages found** — recon v1 (5f3f906), proxy v2 (48c3ef8), name_objects v3 (ff8c562), rollouts -v6 v2 (4fb12bb), jepa_features -v6 v1 (544f108), jepa_train -v8 v1 (5ba11ac), jepa_plan_eval -v9-reloc v1 (efbb05a), refiner_train -v2 v1 (2fc1a50, `partial` at 2 781 / 3 000 steps), refiner_eval -v2 v1 (fd19f28) → `docs/results/mipnerf360_room.md` |
| `eval` **-final** garden v1 (85bf292, CPU, `world2-src` 51) | ≈ 40 s wall (stage 4.1 s): **7 / 7 stages found** — recon v1 (1fa2df7), proxy v2 (2eaad49), name_objects v3 (ff8c562), rollouts v1 (13e0291), jepa_features v1 (c591278), jepa_train v1 (c683f76), jepa_plan_eval -v8 v1 (8157aa2) → `docs/results/mipnerf360_garden.md` |

Commands (pinned source, chain suffixes, kernel versions for the page):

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
```

GPU: 0 (CPU kernels). Cumulative over the project ≈ **21 GPU-h** (the "≈ 17.1 h cumulative" of the Part E entry did not
count the 1.84 h of the parallel refiner v1 session; the per-stage table in §4 is the reconciled sum).

## 6. Driving it from the dev environment

Make targets (see `Makefile`): `kaggle-src`, `kaggle-smoke`, `kaggle-push STAGE=… SCENE=…
[TIMEOUT=…]`, `kaggle-status`, `kaggle-output`, `kaggle-promote`, `kaggle-promote-wheels[-from]`,
`kaggle-promote-models`, `kaggle-promote-data`, `kaggle-promote-latents`, `report`. `world2 kaggle push` adds `--suffix`,
`--upstream-suffix`, `--upstream`, `--pin slug=N`, `--dataset slug` and `-o key.sub=value`. Underneath, `world2 kaggle …`
renders the kernel folder and calls the Kaggle CLI:

```bash
kaggle kernels push -p kaggle/kernels/<stage> --accelerator NvidiaTeslaT4 -t <seconds>
kaggle kernels status <user>/world2-<stage>-<scene>
kaggle kernels output <user>/world2-<stage>-<scene> -p out/kaggle/<stage>/<scene>
kaggle datasets create  -p build/<dataset> --dir-mode zip
kaggle datasets version -p build/<dataset> -m "<sha>" --dir-mode zip
```

Logs appear only after a run ends; live progress is on the Kaggle UI. `kaggle-status` polls every
60 s until `complete` or `error`.

### What the user must provide

- The Kaggle API token as an environment secret: `KAGGLE_API_TOKEN` (new-style token from
  Kaggle settings) or the legacy pair `KAGGLE_USERNAME` + `KAGGLE_KEY`.
- `www.kaggle.com` allowed in the dev environment's network policy. Checked on 2026-11-02:
  `pypi.org` and `storage.googleapis.com` are reachable; `www.kaggle.com`, `huggingface.co` and
  `dl.fbaipublicfiles.com` are not. Until the host is allowed, the generated `kaggle/kernels/<stage>/`
  folders can be pushed from the user's own machine with the same commands.
- A phone-verified Kaggle account (required for internet-enabled GPU kernels).
