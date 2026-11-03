# Runbook — running world2 stages on Kaggle T4

- **Status:** §0–1 exercised on 2026-11-02 with Kaggle CLI 2.2.5: the smoke kernel is green (v5,
  results in `docs/03-eval-plan.md` §4.1). `make kaggle-output` / `kaggle-promote-*` are blocked by
  the dev network policy (see §0.3); §2+ unexercised.
- **Last updated:** 2026-11-02
- **Related:** `docs/02-kaggle-orchestration.md`, `docs/03-eval-plan.md`, `Makefile`

## 0. Prerequisites

1. **Token.** Kaggle → Settings → API → "Create New Token" (new-style token) or "Create Legacy
   API Key" (`kaggle.json` with `username` + `key`). The account must be **phone-verified**
   (internet-enabled GPU kernels need it).
2. **Secrets in the dev environment.** Set `KAGGLE_API_TOKEN=<token>` or the legacy pair
   `KAGGLE_USERNAME=<user>` and `KAGGLE_KEY=<key>` as environment secrets. Never commit them;
   `kaggle.json` is git-ignored.
3. **Network.** Allow `www.kaggle.com` (API, kernel logs) and `www.kaggleusercontent.com` (kernel
   **output files**: `make kaggle-output` / `make kaggle-promote*` fail with a proxy `403` without
   it, only the log downloads) in the environment's network policy; `storage.googleapis.com`,
   used by dataset uploads, is already reachable. As of 2026-11-02 `www.kaggle.com` is allowed and
   `www.kaggleusercontent.com` is not.
4. **Local install.** `make install` (creates `.venv` with the `kaggle` CLI via `uv`).

Check the setup:

```bash
uv run kaggle kernels list --mine --page-size 5
```

## 1. First-time setup (once)

```bash
make kaggle-src          # (needs api.kaggle.com + www.kaggle.com allowed) upload the repo snapshot as the private dataset <user>/world2-src
make kaggle-smoke        # 10-minute T4 probe; builds gsplat/sam2 wheels the first time
make kaggle-output STAGE=smoke SCENE=simroom
cat out/kaggle/smoke/simroom/smoke_report.json
make kaggle-promote-wheels                      # saves the built wheels as <user>/world2-wheels
```

While `www.kaggleusercontent.com` is not allowed, fetch only the log (it ends with the full report
as one `[smoke] report: {...}` line and the `[world2] smoke/simroom: ok=…` summary):

```bash
uv run kaggle kernels output shengruan/world2-smoke-simroom -p out/kaggle/smoke/simroom -o --file-pattern '^$'
```

`smoke_report.json` must list torch/CUDA/Python, and green timings for gsplat, SAM 2, V-JEPA 2,
MuJoCo-EGL, pycolmap and mp4 writing. If any entry is red, fix it before spending GPU hours.

Then the CPU kernels that build the model and data caches (no GPU quota used):

```bash
make kaggle-push STAGE=fetch_models SCENE=simroom TIMEOUT=7200 && make kaggle-promote-models
make kaggle-push STAGE=fetch_data SCENE=mipnerf360_room TIMEOUT=10800 && make kaggle-promote-data SCENE=mipnerf360_room
```

`fetch_data` downloads the Mip-NeRF 360 archive inside Kaggle and keeps only `room` and `garden`
(`images_4`, `sparse/0`), plus the Deep Blending `playroom` backup; promote both outputs to the
`world2-models` and `world2-data` datasets with `make kaggle-promote`.

## 2. Stages in order

```bash
make kaggle-push STAGE=recon    SCENE=mipnerf360_room TIMEOUT=7200
make kaggle-status STAGE=recon  SCENE=mipnerf360_room        # polls every 60 s
make kaggle-output STAGE=recon  SCENE=mipnerf360_room        # out/kaggle/recon/mipnerf360_room/
make kaggle-push STAGE=proxy    SCENE=mipnerf360_room TIMEOUT=7200
make kaggle-push STAGE=rollouts SCENE=mipnerf360_room TIMEOUT=10800
make kaggle-push STAGE=jepa_features SCENE=mipnerf360_room TIMEOUT=3600
make kaggle-push STAGE=jepa_train    SCENE=mipnerf360_room TIMEOUT=10800
make kaggle-push STAGE=jepa_plan_eval SCENE=mipnerf360_room TIMEOUT=7200
make kaggle-push STAGE=eval     SCENE=mipnerf360_room TIMEOUT=3600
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

## 3. Resuming a partial stage

A stage that hits its `TimeBudget` writes `manifest.json` with `"status": "partial"` and exits
normally. To continue:

```bash
make kaggle-push STAGE=refiner_train SCENE=mipnerf360_room TIMEOUT=32400
```

The push alternates between the `…-a` and `…-b` kernel ids and mounts the previous output as
input, so the stage resumes from its last checkpoint. For anything you want to keep across
re-runs, promote it first:

```bash
make kaggle-promote STAGE=recon SCENE=mipnerf360_room   # → <user>/world2-artifacts-recon (new version)
```

## 4. Pulling outputs into the docs

```bash
make kaggle-output STAGE=eval SCENE=mipnerf360_room
uv run world2 report --artifacts out/kaggle --scene mipnerf360_room --out docs/results/mipnerf360_room.md
```

Commit the updated `docs/03-eval-plan.md` and add a `memory/SESSION_LOG.md` entry.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `429 too many concurrent transfers` on push or output | the CLI's per-repo concurrency cap; wait 5 s and retry once, do not loop |
| kernel log: `fatal: could not read Username for 'https://github.com'` right after the torch line | the kernel did not find `world2-src.tgz` under any input root and fell back to `git clone` of the private repo; read the `[run] inputs:` line (Kaggle mounts inputs as `/kaggle/input/<slug>` **or** `/kaggle/input/datasets/<owner>/<slug>`; kernels resolve by slug since 2026-11-02) and check that `kaggle datasets status <user>/world2-src` is `ready` |
| `make kaggle-output`: `ProxyError … www.kaggleusercontent.com … 403 Forbidden` | output files are served from `www.kaggleusercontent.com`, not allowed in the dev network policy; the log still downloads and ends with the stage's `[world2] <stage>/<scene>: …` summary line |
| smoke run takes ~10 min (+ 0–8 min queue) | 3.5 min stack install (SAM 2 from git) + 5 min gsplat CUDA JIT build + 6.5 min probes; promote the wheels (`make kaggle-promote-wheels`) so later kernels install from the cache. Since the smoke kernel also writes gsplat's JIT build into `wheels/torch_extensions/` (with a stack manifest), a smoke run after 2026-11-02 + promote also removes the 5 min build from later kernels; look for `jit_cache: ok` in their `[run] gpu stack:` line |
| kernel ends with `status: partial` immediately | `TIMEOUT` too small for the stage; raise it (max 43200 s) or lower the stage's work in its config |
| `kernels status` stays `running` long after the timeout | Kaggle queueing; GPU kernels can wait for a free T4; check the Kaggle UI |
| weekly GPU quota exhausted | wait for the rolling reset `[verify]`; run CPU stages (`fetch-*`, `eval` on cached metrics) meanwhile |
| `MUJOCO_GL` errors in the log | EGL not available in the image; the stage falls back to `osmesa` or skips MuJoCo rendering (the compositor does not need it) |
| HF model missing offline | `world2-models` not mounted or incomplete; re-run `fetch_models` and `make kaggle-promote-models` |
| output > 20 GB | reduce `rollouts.count`, keep `keep_frames: false`, store depth as fp16 |
| push rejected: private repo | not applicable: kernels install from the `world2-src` dataset, no git access needed |
