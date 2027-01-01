# Session log — world2

Oldest first; the latest entry is the last one. Each entry: date, what changed, what's next, open threads.

## 2026-11-09 — Validation-first implementation, preparatory changes
- **Done:** Added class-aware recovery, Sim(3) camera accuracy, an explicit synthetic acceptance command,
  strict rollout splits, training-frame normalization, checkpoint data/split provenance and resume checks,
  checkpoint normalization in evaluation, and visible report caveats for historical holdouts/A* reachability.
  Added focused regression tests and a five-step execution plan/runbook; independent review identified
  normalization-resume and test-preprocessing issues, both addressed in source.
- **Validation:** 22 focused metric/split/report tests pass without Torch; Ruff lint/format pass.
  Acceptance CLI returns pending/exit 2 for missing camera evidence. Full pytest collection is blocked
  by missing Torch. Locked dependency install failed on package-host DNS. Full integration, e2e,
  synthetic acceptance, measured A* baseline and GPU retraining have not completed.
- **Next:** Install dependencies locally with `uv sync --frozen`, run full checks, then complete step 1
  before advancing to scene reliability, edit demo, phone capture and viewer.
- **Open threads:** Need a real phone capture path for step 4. Earlier AGENTS.md changes preserved;
  no commits, pushes, GPU jobs or deployments performed in this session.

## 2026-11-09 — Contributor guide for Codex checkout
- **Done:** Confirmed no root `AGENTS.md` existed, then added a concise contributor guide based on the Makefile, project configuration, CI, Git history, and existing project instructions. Documentation only; no runtime changes.
- **Next:** Define the new approach before implementation.
- **Open threads:** Development dependencies and baseline tests have not been run in this checkout.

## 2026-11-09 (Part H) — Defensible numbers: clean rollout-split retrain (room), 3-seed planning with Wilson intervals on both scenes, blocked-head verdict, garden refiner (M5 on the second scene), garden names at ≈ 90 % precision
[Note 2026-11-23: entry carried over from main at the merge of 07bb421; its code, kernels and pages are not
in this tree (ADR-036).]
- **Code (CPU first; 101 tests, `make check` green; commits 362ef3c, 573daaa, 5342e33, 36bf92a, 31af190, 0e7f2ea, 750e2f9 + docs / renders):**
  (1) `jepa_train` names its held-out rollouts (`val_rollouts` in metrics and checkpoint) and asserts that the rollout
  split leaks no training window. (2) `jepa_plan_eval` runs every protocol over `seeds: [0, 1, 2]` (one start / goal
  draw per seed) and pools them to k / N with a **Wilson 95 % interval** and per-seed rows (`pool_planning`,
  `wilson_interval`); on a dual-T4 kernel the (protocol, seed) jobs are **sharded over one child per GPU**
  (`_spawn_shards`, `plans/<protocol>_s<seed>.json`, merged by the parent while it computes the metrics); finished
  job files of a mounted earlier run are seeded (`_seed_plans`), a run stops between goals at the budget and a job
  starts only with time for it (after the garden kernel overran). (3) The critic is scored on the predictor's held-out
  rollouts when the checkpoint names them (`critic.clips: held_out`); `held_out.clean` asserts `seen_in_training`
  false and the same held-out set as the checkpoint. (4) Blocked-head diagnostics: `blocked_head_rule` (dead
  reckoning with or without the head), per-step traces of what the context held and of the head's best CEM sample
  (`Plan.blocked_max`), `blocked_head_diag`, and `eval.jepa_metrics.blocked_transition_metrics` (the head at the first
  horizon step grouped by context). (5) Naming (ADR-015 outcome): `SIZE_PRIORS` / `size_compatible`, `min_views`,
  `mask_only: false | true | both` (`grey_outside_mask`; `both` averages the padded crop's and the masked twin's class
  probabilities), the colour stand-in ignores the grey. (6) The report renders `k / N (95 % lo–hi)` and per-seed rows,
  the head's rule and the critic's clip set. Configs: `seeds`, `n_gpus: auto`, `blocked_head_rule: false`,
  `cem.blocked_weight: 0`, naming defaults + the garden scene override `mask_only: both`.
- **Kernels (GPU ≈ 4.2 h of the 4.5 h budget; `world2-src` 52 → 57; every GPU kernel ran on the promoted `cu130/` gsplat wheel, closing that open thread):**
  | kernel | wall (stage) | result |
  |---|---|---|
  | `jepa_train -v10` room v1 (362ef3c, T4, src 52) | 4 279 s (4 196 s), **1.19 h** | `split: rollout`, 30 held-out rollouts with no training window, 16 000 steps: held-out vs copy-last **−31 / −34 / −35 / −35 / −33 / −30 %** at h = 1–6; **pose head 0.063 m / 2.7°** at h = 6 (v8's window-split 0.025 m was measured next to training windows); **blocked head AUROC 0.967** (v8 leaky 1.000) |
  | `refiner_train` garden v1 (362ef3c, T4, src 52, `-t 3900`) | 3 197 s (3 151 s), **0.89 h** | 180 train clips of `rollouts` v1, **1 294 of 3 000 steps fitted to the budget**, 1.39 s/step, peak 3.49 GB, held-out velocity loss 0.324 → 0.128, `complete`; latents promoted as `world2-refiner-latents-mipnerf360-garden` v1 |
  | `name_objects` v4–v7 both scenes (CPU, src 53–56) | 3–4 min each | v4 mask-only: garden 10 / 39 all right, room 9 / 67; v5 `both`: 13 / 12; v6 fragment-tolerant prior (+ `-nomask` variants): room plain crops 23, garden plain 17 with 4 wrong tables; **v7 (committed config): garden 13 / 39 (bush 6, garden_table 5, flower_pot, ball; first ten 8 right / 1 wrong / 1 undecidable, over all 11 / 1 / 1 ≈ 85–92 % precision vs ≈ 55 %), room 23 / 67 (first ten 9 / 10; ≈ 20 right, 2 wrong, 1–2 undecidable)** → sheets `docs/results/<scene>/name_objects_v7_sheet_first10.png` |
  | `refiner_eval` garden v1 (31af190, T4, src 55) | 970 s (901 s), **0.27 h** | 20 held-out clips, UniPC 20 + CFG 3: **LPIPS 0.397 vs 0.818 (20 / 20)**, PSNR 14.6 vs 9.2, SSIM 0.264 vs 0.262, VAE round trip 0.076; no-CFG 0.414; 13.6 s per clip — M5 on the second scene (ADR-012 outcome); grids in `docs/results/mipnerf360_garden/refiner_eval_v1_*` |
  | `jepa_plan_eval -v10` room v1 (75cb61f, 2 × T4, src 56) | 2 578 s (2 499 s), **0.72 h** | critic on the 30 held-out rollouts **0.859** (0.996 / 0.994 / 0.587); clean held-out −35.0 % / 0.063 m / 0.967; **headline 59 / 60 (95 % 0.91–1.00; seeds 19 / 20 / 20)**, true pose **60 / 60**, head heading + reloc 39 / 40 (seeds 0–1), no re-localisation 18 / 20 (seed 0); 9 of 12 jobs in budget (`noreloc` s1 / s2, `head` s2 → the `-v10b` top-up); blocked head: 33 of 34 refused steps follow a refused frame at p 0.031, the one transition 0.949, best CEM sample 0.247 → blind in the wedged state, not selection (ADR-013 verdict) |
  | `jepa_plan_eval -v9` garden v1 (403d3a6, 2 × T4, src 56, no `head` ablation) | ≈ 2 806 s (2 732 s), **0.78 h** | **headline 60 / 60 (0.94–1.00; all three seeds 20 / 20)** — the garden's first re-localisation column: 176 corrections 0.080 → 0.047 m, drift 0.06 m, 4 blocked moves; true pose 59 / 60 (seed 1 goal 6 ends 0.54 m short); no re-localisation 20 / 20 on seed 0 (`-v8`: 19 / 20); `noreloc` s1 / s2 hit the budget; Kaggle showed the kernel `RUNNING` for over an hour after the script had exited |
  | `jepa_plan_eval -v10b` room v1 (0e7f2ea, 2 × T4, src 57, mounts `-v10`) | 1 232 s (1 150 s), **0.34 h** | seeded the 9 finished jobs, planned `noreloc` s1 / s2 (`head` s2 left by the job-start guard): **no re-localisation 58 / 60 (0.89–0.99)**; headline 59 / 60, true pose 60 / 60, head heading 39 / 40 unchanged |
  | `eval -final2` garden v1 (b933934, CPU, src 57) | 53 s (7.7 s) | **8 / 9 stages** — `jepa_plan_eval -v9` did not mount (Kaggle still lists that run as `RUNNING` two hours after its script exited); its pulled output was merged into `report.json` locally → `docs/results/mipnerf360_garden.md` (the page's header says so) |
  | `eval -final2` room v1 (946518f, CPU, src 57) | 57 s (4.9 s) | **9 / 9 stages**: recon v1, proxy v2, name_objects v7, rollouts -v6 v2, features -v6 v1, **train -v10 v1, plan eval -v10b v1**, refiner_train / refiner_eval -v2 v1 → `docs/results/mipnerf360_room.md` |
- **Findings.** (a) The clean numbers are lower and honest: the leaky window split flattered the pose head 2.5 × (0.025 → 0.063 m) and the blocked head (1.000 → 0.967), the latent gain by 3–5 points (−38 / −40 → −35 %), and the critic's wrong-action AUROC falls to 0.59 on unseen rollouts; every gate still holds. (b) Planning: room 59 / 60 and garden 60 / 60 with re-localisation — the one room miss is the wedged goal 6 of seed 0 (62 blocked moves, 9 back-offs, drift 0.05 m: a wedge, not localisation); garden's dead-reckoned planning without re-localisation is 20 / 20 on seed 0. (c) Blocked head (ADR-013 verdict): offline it is perfect on the approach-then-block transition (826 transitions, p 0.995), so the stop-segment hypothesis is dead; closed-loop it is blind exactly in the wedged state, where the executed actions are off the press distribution — it leaves the dead-reckoning rule and the CEM cost and stays a diagnostic. (d) Garden refiner: the recipe generalises with less than half the training steps (0.397 vs 0.818). (e) Garden names: the round table dominated every padded crop; mask-only crops fix precision but cost coverage indoors, so the default stays plain crops with a size prior and a two-view minimum, the garden uses combined crops.
- **GPU:** train 1.19 + refiner train 0.89 + refiner eval 0.27 + plan eval room 0.72 + garden 0.78 + top-up 0.34 = **4.19 h of the 4.5 h budget** (≈ 25.2 GPU-h over the project); the first `-v10b` push was deleted from the queue when the garden kernel seemed to overrun, re-pushed once its stage time (2 732 s) was known. Kaggle queued single GPU kernels for up to 1 h 50 min today.
- **Next:** (1) garden `noreloc` seeds 1–2 (a `-v9b` top-up, ≈ 0.25 h) for a full k / 60 column; (2) press rollouts under the planner's own action mix if the blocked head is ever to matter; (3) a wedge escape that moves the carrot past the blocked spot (room goal 6 is a miss in every protocol but the pose-head heading); (4) the critic on refined clips; (5) a proxy-edit demo through the garden refiner.
- **Open threads:** Kaggle's `kernels status` stayed `RUNNING` for the garden `-v9` kernel long after `[run] stage exit code 0` — the output was pullable, the GPU-hour count for it is unverified; `-t` did not kill it either; the `head` ablation was dropped on garden to fit the budget; `-v8` and `-v9` differ by one goal on the same seed under the same no-reloc protocol (GPU nondeterminism of the CEM rollouts, one more goal of 20).

## 2026-11-09 (Part G, M6) — One eval kernel per scene over the final chains; results pages generated; README scoreboard; docs reconciled after a week of parallel sessions
- **Done (CPU only, 0 GPU-h; 95 CPU tests pass, 1 new, `make check` green):** the `eval` stage is the results page. `configs/kaggle/eval.yaml`
  mounts every stage of a chain (recon, proxy, **name_objects**, rollouts, jepa_features, jepa_train, jepa_plan_eval,
  **refiner_train, refiner_eval**); `world2 kaggle push --upstream a,b,c` trims the list for a scene without some of them
  (a kernel source that does not exist fails the push); `report.collect` records per stage the kernel slug it read from
  the mount path, the stage's commit / status / finish time from its manifest and the kernel version passed with
  `-o kernel_versions.<stage>=<N>` (Kaggle mounts the latest version of a kernel source, so the number comes from the
  push); `report.to_markdown` renders a header block, a **Sources** table, the **M1–M6 scoreboard**, the **planning
  protocol with one column per ablation** the kernel ran (ADR-014: `planning`, `planning_noreloc`, `planning_head`,
  `planning_gt`, any other `planning_<name>`), the **refiner LPIPS / PSNR / SSIM table** (refined, every `lpips_refined_<variant>`
  ablation, proxy, VAE round trip, wins) and then every stage's flattened metrics; `world2 report --json <report.json>`
  re-renders a pulled report (stages in pipeline order whatever the JSON key order). 1 new test.
  | kernel | wall (stage) | result |
  |---|---|---|
  | eval `-final` room v1 (85bf292, CPU, `world2-src` 51) | 62 s (7.7 s) | **9 / 9 stages found**: recon v1 · proxy v2 · name_objects v3 · rollouts -v6 v2 · jepa_features -v6 v1 · jepa_train -v8 v1 · jepa_plan_eval -v9-reloc v1 · refiner_train -v2 v1 (`partial`, 2 781 / 3 000 steps) · refiner_eval -v2 v1 → `docs/results/mipnerf360_room.md` |
  | eval `-final` garden v1 (85bf292, CPU, `world2-src` 51) | ≈ 40 s (4.1 s) | **7 / 7 stages found**: recon v1 · proxy v2 · name_objects v3 · rollouts v1 · jepa_features v1 · jepa_train v1 · jepa_plan_eval -v8 v1 → `docs/results/mipnerf360_garden.md` |
- **README:** Status + a **Results** section — thesis paragraph (explicit world, MuJoCo, splat renderer, JEPA; diffusion
  only as the gated refiner), the M1–M6 scoreboard for both scenes (recon 31.87 / 0.937 vs 25.08 / 0.802; proxy 67 boxes /
  IoU 0.53 / 24 named vs 39 / 0.58 / 28 named; rollouts 300 × 60 bit-exact vs 200 × 60; predictor −38 % vs −44 %; critic
  0.88 vs 0.90; pose head 0.025 vs 0.028 m; planning 20/20 dead-reckoned (18/20 without re-localisation, 19/20 true pose)
  vs 19/20 (20/20 true pose); refiner 0.364 vs 0.792 LPIPS on 30/30 clips, probe 3.3 GB / 1.07 s per step, 12.9 s per clip;
  eval 9/9 and 7/7), GPU hours (≈ 21 of the 35 planned), two rollout tiles, the room naming sheet, the refiner v2 grid,
  and the "How to reproduce" pointer to runbook §4.
- **Docs consistency (no new experiments):** docs/03 status line rewritten to the final chains and their kernel versions,
  M6 gate marked passed, §4.1 smoke table filled from the smoke reports (was all "—"); docs/04 milestone table gained
  *Status* and *GPU-h planned → used* (smoke 0.5 → 1.6, recon 4 → 0.6, proxy 3 → 0.9, rollouts 4 → 2.6, jepa 8 → 11.0,
  refiner 12 → 4.2, eval 2 → 0; **≈ 21 h used of 35 planned**) and the cut-order note now cites ADR-012 (it said ADR-013);
  docs/02 smoke results merged into one table (v7–v18, the v11 and v15 rows were missing), the budget table is planned
  vs used, a Part G section with the two eval kernels and their push commands, the make-target list completed;
  `memory/DECISIONS.md` has a numbering note (ADR-012 / ADR-013 assigned by parallel sessions; numbers kept) and the
  `-v9-reloc` outcome paragraph that had been appended under ADR-015 sits under ADR-014 (text unchanged); runbook status
  updated, §4 is the final-eval procedure (`--upstream`, `--pin`, `-o kernel_versions`, selective pull, `report --json`),
  every command checked against the CLI (`--pin`, `--dataset`, `--upstream-suffix`, `make kaggle-promote-wheels-from`,
  `make kaggle-promote-latents` exist as written); `world2-models` "≥ v6" → "≥ v5" in two config comments and the runbook
  (v5 is the version that holds CLIP + the AlexNet weights); results README dated and pointed at the generated pages,
  the garden "no names" sentence fixed; CLAUDE.md "Current phase" / "Next" state M0–M6 done and the open candidates.
- **GPU accounting:** the "≈ 17.1 h cumulative" of the Part E entry did not include the parallel refiner v1 session
  (1.84 h); summing every entry gives ≈ 20.9 GPU-h through Part F, ≈ 21 h now (Part G is CPU).
- **Next (candidates):** (1) garden `jepa_plan_eval` with re-localisation (`-v8-reloc`, ≈ 0.5 GPU-h) and its eval
  `-final` v2; (2) a `split: rollout` retrain of room's predictor for the first clean by-rollout held-out number
  (1.2 GPU-h); (3) mask-only CLIP crops + a size prior for the garden names (CPU), then re-run `name_objects` and the
  eval kernel; (4) the critic on refined vs splat clips (ADR-003's promise); (5) a proxy-edit demo through the refiner.
- **Open threads:** the `-v9-reloc` plan-eval kernel ran only the `head` ablation next to the headline, so the room page's
  protocol table has two columns and the `noreloc` / `gt` numbers (18/20, 19/20) are the `-v9` kernel's (docs/03 §4.5);
  `refiner_train -v2` is `partial` by status (2 781 / 3 000 steps; the trainer now fits its schedule to the budget, so a
  re-run would end `complete`); `refiner_eval` metrics of that kernel predate the `width` / `height` keys (the page omits
  the size); the eval page's `per_object_iou.*` rows are string-sorted (0, 1, 10, 11, …) because `save_json` sorts keys;
  the kernel version on the page is what the push stated, not read from Kaggle (kernel sources carry no version);
  the SimRoom pose-error and 3D-IoU gates (docs/03 M1 / M2) were only ever run as CPU tests, never as a Kaggle kernel.

## 2026-11-08 (Part F) — Refiner recipe v2 on 30 held-out rollouts (LPIPS 0.36 vs 0.79, 30 / 30, UniPC + CFG) and CLIP names for the proxy boxes (room 24 / 67, garden 28 / 39; ADR-015)
- **Done (CPU first; 87 tests, `make check` green; commits a21608a, a5172bd, adda3ae, c085230, ff8c562 + docs / kernel renders):**
  (1) **refiner v2** — `data.context_view` (`first_frame` | `outside_clip`), `cache_signature` + `LatentCache.meta.json`
  (a resume seeds latents / `ckpt_latest.pt` only under the same signature: frames, size, context mode, split, model,
  rollouts manifest commit), `train.lr_at` (cosine + warm-up), `accum`, `cond_dropout` (`model.drop_condition`),
  `sample_latents(sampler=unipc|euler, cfg_scale)` (diffusers `UniPCMultistepScheduler` with flow sigmas; CFG over the
  conditioning in one batch), `eval` with `ablations`, `grid_every` 3-row grids, `infer_s_per_clip`, the context rule
  read from `lora.pt`; adapter format documented (own wrapper, docs/01 §9). (2) **fetch_models** caches
  `torch/hub/checkpoints/alexnet-owt-7be5be79.pth` (lpips) and `hf/openai/clip-vit-base-patch32`. (3) **naming**
  (`proxy/naming.py`, ADR-015): `object_crops` (Gaussians → segment per view → 5 largest mask crops, label-map scale
  aware), `ClipScorer` / `ColourLookupScorer` stand-in, `name_objects` (mean class probability ≥ 0.35 and ≥ half the
  views agree, never `other`), `naming.json` + `naming_sheet.png`, `name_objects` CPU stage (+ `proxy.naming.enabled`
  hook), `SceneObject.cls_source` / `cls_confidence`, report / CLI lists.
  | kernel | wall (stage) | result |
  |---|---|---|
  | fetch_models v6 / v7 (CPU) | 3 s / 17 s | v6: CLIP 0.00 GB (ignore list dropped `pytorch_model.bin`, the repo has no safetensors); v7: CLIP 0.61 GB + AlexNet 244 MB → **`world2-models` v5** (merge; the version number appeared ≈ 10 min after `ready`) |
  | name_objects room v1 / v2, garden v1 / v2 (CPU) | — | failed: transformers 5 returns CLIP features as `pooler_output`; garden masks 1024 × 663 vs frames 1297 × 840; v2 pinned to a `world2-src` version the other session had uploaded in between |
  | name_objects room v3 (ff8c562, CPU) | 143 s (116 s) | **24 / 67 named** (sofa 6, shelf 5, piano 4, monitor 3, armchair 2, plant, rug, window, backpack), spot check **9 / 10** of the first ten by id, ≈ 21 / 24 overall (footstool → rug, loudspeaker → monitor) |
  | name_objects garden v3 (ff8c562, CPU) | 170 s (140 s) | **28 / 39 named** but ≈ 15 right (**5 / 10** of the first ten): the table fills the padded crops of vase pieces and of the hedge / wall / trunk boxes behind it (10 × `garden_table`), parasol → wheelbarrow |
  | refiner_train -v2 v1 (a21608a, T4, rollouts -v6) | 6 618 s (6 574 s) | load 158 s, VAE encode 300 clips 1 614 s, **2 781 / 3 000 steps** at batch 2, 1.69 s/step, peak 3.52 GB, train loss 0.30 → 0.18, held-out velocity loss **0.369 → 0.137**, `partial`, `lora.pt` saved; both GPU slots were the other session's for the first 12 min |
  | refiner_eval -v2 v1 (ff8c562, T4) | 1 159 s (1 095 s) | 30 held-out clips, UniPC 20 + CFG 3: **LPIPS 0.364 vs 0.792 (30 / 30), PSNR 15.1 vs 7.8, SSIM 0.42 vs 0.34**, VAE round trip 0.044; no-CFG ablation 0.365 / 15.6 / 0.42 (30 / 30); **12.9 s per clip** (9.1 s sampling with CFG, 4.9 s without, 3.8 s decode); peak 4.42 GB |
- **Gates:** M5 quality **✓ again** (0.364 < 0.792 on 30 rollouts of the harder v6 chain; ADR-011 outcome appended — go,
  recommended inference UniPC without guidance since CFG adds a pass and nothing measurable); M2 "≥ 6 named objects"
  **✓ on room** (24, ≈ 21 right), garden named but with ≈ 55 % precision (docs/03 §4.3).
- **GPU:** train 1.84 h + eval 0.32 h = **2.16 GPU-h** (budget 3; naming and fetch_models on CPU).
- **Next:** (1) mask-only crops (background blanked or blurred) and a per-class size prior for the garden names, then
  re-run `name_objects` (CPU, free); (2) use the names: proxy palette by category, a "move the sofa" edit demo through
  the refiner; (3) finish the 219 training steps by ping-pong only if a longer-trained adapter is wanted — otherwise
  the next refiner spend is garden train + eval (≈ 2 GPU-h) or 384 px; (4) a temporal metric for the refined clips;
  (5) the critic on refined vs splat clips (ADR-003).
- **Follow-up (2026-11-09, option 2 of the "how to fix the v2 adapter" question):** the trainer now fits its step
  count to the budget (`fit_steps_to_budget`: 10 probe steps, then the cosine schedule is shortened to what the
  remaining budget holds, validations and checkpoints included → `complete` with a decayed lr; `steps_requested` /
  `steps_fit` / `s_per_step_probe` / `first_step_s` / `env` with the torch build and GPU in the metrics), and the
  latent cache is promotable (`make kaggle-promote-latents` → `world2-refiner-latents-<scene>`, mounted with
  `world2 kaggle push --dataset …`, seeded under the signature check) so a re-run skips the 27 min encode. The 219
  missing steps were not run: the lr was already at its floor (1.1e-5 vs 1.0e-5) and the held-out loss moved 0.002
  over the last 281 steps. 2 new tests (89).
- **Open threads:** the v2 adapter is 2 781 steps (budget: the kernel was 20 % slower per step than v1 at 1.69 vs
  1.41 s, cause unknown — the next run records the torch build in `env`); v1 (0.313, 12 clips, v4 rollouts, outside-clip context) and v2 are not
  comparable; the refiner's proxy videos use the fallback palette while a named program would render category colours
  (ADR-015 consequence); `kernels output` of `name_objects` v1 / v2 is gone (latest version only); the source dataset
  is shared with the other session — always pin the version `kaggle src` prints; `world2-models` reports `ready` for the
  old version while a new one processes — wait for the version number.

## 2026-11-08 (Part E, re-localisation) — Re-localisation against the splat: room 20/20 dead-reckoned (v9 18/20); cu130 gsplat wheel built in-kernel and promoted; pinned dataset versions; held-out metrics under both splits
- **Context:** a second session ran the same Part E brief in parallel (commit 016d21b: commanded heading as the headline, rollout
  split, back-off, 256 × 192, kernels `-v9` room / `-v8` garden — see the entry below). This session rebased on it and did what
  it left out: splat re-localisation, the cu130 wheel, dataset-version pinning, both held-out split protocols in the plan eval.
- **Code (CPU, 88 tests, `make check` green; 6ce7589, efbb05a + renders):** `eval/relocalize.py` (coarse-to-fine grid of candidate
  poses, 3 × 3 × 3 at ±0.3 m / ±15° then a third of the step, photometric match on 2 × 2-pooled renders; SimRoom test: an
  estimate 0.2 m / 10° off is pulled back within 0.1 m / 5°); `planning_success(reloc=RelocConfig)` corrects the estimate of the
  observed frame every `reloc_every` (5) steps with the same assets and renderer as the observation (`reloc_trace`, drift
  before / after, `total_relocs`, `mean_reloc_shift_m`); the plan-eval protocol is one dict + `protocol_ablations` (name →
  overrides → `planning_<name>`); `jepa_metrics.heldout_metrics` reports `held_out.window` / `held_out.rollout` with
  `seen_in_training`; kernel renderer pins dataset versions (`world2 kaggle push --pin slug=N|current`, `dataset_versions` in
  `configs/kaggle/*.yaml` → `<user>/<slug>/<N>`; `wait_dataset_ready` prints the new version and waits for it to register);
  every GPU kernel builds the gsplat wheel its torch/CUDA tag lacks (`install_gpu_stack(build_missing_wheel_to=…)`, installed
  in-kernel, `make kaggle-promote-wheels-from`). ADR-014 amendment, docs/01 contract, docs/02 + runbook notes.
  | kernel | wall (stage) | result |
  |---|---|---|
  | smoke v16 / v17 / v18 | 126–135 s stage each | all three on **cu128** (wheel used, `ninja: no work to do`): no cu130 image in three tries, the wheel route moved into the GPU kernels |
  | jepa_plan_eval `-v9-reloc` room v1 (efbb05a, T4, **cu130**, src pinned v48) | 1831 s (1407 s) | **no JIT**: built `cu130/gsplat-1.5.3-…whl` in 346 s and ran on it (→ `world2-wheels` v8 holds `cu128/` + `cu130/`); **dead-reckoned 20/20** (drift 0.07 m / 0.3°, 47 corrections 0.115 → 0.051 m, 52 blocked / 29 re-plans / 7 back-offs, 30 s per goal); **head heading + reloc 20/20** (drift 0.14 m / 4.3°, corrections cancel on average); blocked head closed-loop AUROC 0.475; held-out by window −38.1 % / by rollout −40.2 % at h = 4, pose 0.025 / 0.020 m, blocked 1.000 / 1.000 (both seen in training) |
  | eval `-v9-reloc` room v1 (CPU) | 50 s | report over the six stages → `docs/results/mipnerf360_room.md` |
- **Planning table (room, v8 predictor):** v8 head heading 13/20 · v8 tuned command 18/20 · v9 command + back-off 18/20 (misses 6
  wedged, 7 drift 1.10 m; true pose 19/20) · **v9-reloc command + back-off + re-localisation 20/20** · v9-reloc head heading +
  re-localisation 20/20 · A* 20/20.
- **Findings:** re-localisation removes exactly the two v9 failure modes — the drifting goal (0.41 → 0.04 m at the first
  correction) and, by keeping the estimate honest near the band, the wedged one (39 blocked moves, 6 back-offs, still a hit); it
  does **not** fix a wrong heading (with the head's heading the corrections cancel on average: the photometric grid trades
  heading for position), so the commanded heading stays the headline and re-localisation complements it. The blocked head's
  closed-loop blindness is confirmed not to be resolution (0.475 at 256 × 192). For the v8 predictor the by-rollout held-out
  numbers are no more honest than the by-window ones (every rollout contributed training windows); a clean by-rollout number
  needs a `split: rollout` retrain. The observation is a splat render, so the photometric match is at its best case.
- **Gate (docs/03 M4):** planning ✓ **20/20 dead-reckoned** on room under the headline protocol (target ≥ 18/20).
- **GPU:** smoke ≈ 0.13 h + plan eval 0.51 h ≈ **0.64 GPU-h** this session; Part E in both sessions ≈ 1.47 GPU-h (budget 1.5 h) —
  garden with re-localisation **not run** (would have exceeded it); ≈ 17.1 h cumulative.
- **Next:** (1) garden `-v8-reloc` (≈ 0.5 GPU-h) to show the 19/20 → ? with re-localisation; (2) a `split: rollout` retrain of
  v8 (1.2 GPU-h) for the first clean by-rollout held-out numbers; (3) re-localisation on the proxy render or the refiner output
  instead of the splat (camera-to-model robustness); (4) the blocked head: test the stop-segment and selection hypotheses
  offline (sibling entry); (5) verify in the next cu130 kernel that `gsplat: ok(wheel cu130/, csrc=True)` appears.
- **Open threads:** the next cu130 kernel is the real verification of the promoted wheel (this kernel ran on the wheel it built
  itself); `kaggle datasets status` reports `ready` for the previous version for about a minute after `datasets version`
  (`wait_dataset_ready` now waits for the version number); `kernels output` still rate-limits on repeated pulls; Kaggle caps
  batch GPU sessions at 2, so parallel sessions queue on each other (the smoke loop waited 10 min for a slot).

## 2026-11-08 — M5 refiner trained and evaluated on mipnerf360_room: LPIPS 0.31 vs 0.79 for the proxy (12 / 12) — quality gate passed, refiner kept as an optional per-scene post-process (ADR-012)
- **Done (78 CPU tests, `make check` green):** `refiner_train` and `refiner_eval` stages on the probe's recipe.
  `data.py` (clips at native size, context view = a real frame outside the clip, held-out split by rollout index,
  fp16 `LatentCache` resumable from any input root), `model.py` (adapter save/load, flow loss, Euler sampler),
  `train.py` (batch training, validation velocity loss at σ = 0.25 / 0.5 / 0.75, atomic `ckpt_latest.pt`, `lora.pt`,
  `history.json`, partial on budget), `eval.py` (LPIPS-AlexNet / PSNR / SSIM of refined, proxy and the VAE round
  trip against the target, grids + `compare_*.mp4`, `clips.json`); Kaggle configs (T4, diffusers + lpips extras,
  `refiner_eval` mounts rollouts + refiner_train); CLI and report stage lists; the probe reuses the shared helpers.
  | kernel | wall (stage) | result |
  |---|---|---|
  | refiner_train v1 (6659611, T4) | 6 256 s (6 201 s) | load 213 s; VAE encode of 336 clips 1 668 s (4.9 s per clip, fp32 VAE); **3 000 steps, batch 2, 1.41 s/step, peak 3.54 GB**; train loss 0.24 → 0.16; held-out velocity loss **0.354 → 0.123** (500: 0.163, 1 000: 0.153, 2 000: 0.137, still falling); `lora.pt` 48 MB; GradScaler skipped the first steps (grad norm inf while the scale settled) |
  | refiner_eval v1 (6659611, T4) | 373 s (327 s) | 12 held-out clips (every 10th rollout, clip 0), 20 Euler steps, 9.3 s per clip: **LPIPS refined 0.313 vs proxy 0.787 (12 / 12 wins; per clip 0.25–0.44 vs 0.68–0.86), PSNR 17.1 vs 7.7 dB, SSIM 0.48 vs 0.36; VAE round trip 0.038 / 30.5 dB**; grids in `docs/results/mipnerf360_room/refiner_eval_v1_*` |
- **What the clips show:** the refiner follows the proxy's layout and paints the room from memory — sofa, side table,
  wooden floor, curtains, the plant — and fills the splat's black floater streaks; small objects are approximated
  (the bowl on the table, the TV); the worst clip (r00009, a fast first-person turn with many small boxes) puts plants
  and rug where the sofa is. PSNR 17 dB says it re-imagines rather than reconstructs; LPIPS says it looks like the room.
- **Gate (docs/03 M5):** probe ✓ (previous entry) and **quality ✓** (0.313 < 0.787). ADR-012: refiner = optional
  per-scene post-process for edited / unobserved content; the splat compositor stays the renderer for rollouts,
  JEPA, planning and eval; refined clips are never targets.
- **GPU:** train 1.74 h + eval 0.10 h = **1.84 GPU-h** (M5 total with the probe ≈ 2.0 h; ≈ 14.9 h cumulative).
- **Next:** (1) the critic's AUROC on refined vs splat clips (ADR-003's promise; `jepa_plan_eval` critic over
  `refiner_eval/refined_*.mp4`); (2) a proxy-edit demo: move an object in `scene_program.json`, re-render the proxy,
  refine, compare with a splat re-render; (3) garden train + eval (≈ 2 GPU-h) before calling the recipe general;
  (4) longer training / 384 px / temporal metrics if the refiner is used for anything beyond demos; (5) the
  blocked-step rollouts for dead-reckoned planning (2026-11-07 entry) are still the M4 open item.
- **Open threads:** the eval's 12 clips are all clip 0 of a held-out rollout (no mid-rollout clips); no temporal
  consistency metric (the mp4s look stable, unmeasured); the VAE encode dominates the train kernel (27 min for 336
  clips in fp32 — fp16 VAE or sharding across both T4s would halve it); `lpips` downloads AlexNet weights from
  torchvision at kernel time (not cached in `world2-models`); the refiner is trained on the same splat it is
  evaluated against (held out by rollout, not by scene) — a cross-scene number needs garden.

## 2026-11-08 (later) — ADR-014: commanded heading as the headline, rollout-level split, back-off, critic window, 256 × 192 observations — room 18/20 dead-reckoned (19/20 true pose), garden 19/20 (20/20)
- **Code (CPU, 84 tests, `make check` green; 016d21b + renders):** `split_dataset(split="rollout" | "window")` and
  `TrainConfig.split` (rollout; plan-eval metrics read it from `train_cfg`, window for older checkpoints);
  `planner.evaluate_sequence`; eval **back-off** (`backoff_after` 3 / `backoff_steps` 2 / `backoff_speed` −0.5, `n_backoffs`,
  forced re-plan after); `critic_metrics(window=…)` + `critic_window: train`; `yaw_source: command` as the headline;
  `image: [256, 192]`. ADR-014, docs/01, docs/03 gate row.
  | kernel | wall (stage) | result |
  |---|---|---|
  | jepa_plan_eval `-v9` room v1 (8157aa2, T4) | 1326 s (1256 s) | **dead-reckoned 18/20** (misses 6 wedged: 40 blocked, 6 back-offs; 7: 1.10 m translation drift), heading drift 0°, mean drift 0.18 m, 85 blocked / 50 re-plans / 10 back-offs; **true pose 19/20** (6 wedged: 75 blocked, 12 back-offs); blocked head closed-loop **0.000 at 256 × 192** (AUROC 0.49); critic 0.88 on the training window (wrong actions 0.63) |
  | jepa_plan_eval `-v8` garden v1 (8157aa2, T4) | 1653 s (1561 s) | **dead-reckoned 19/20** (v7 17/20; miss 2 wedged, 40 blocked, 6 back-offs), mean drift 0.16 m; **true pose 20/20**, 0 blocked; critic 0.90 (wrong actions 0.71) |
  | eval `-v9` room / `-v8` garden (CPU) | ≈ 1 min each | reports → `docs/results/mipnerf360_room.md`, `docs/results/mipnerf360_garden.md` |
- **Findings:** the commanded heading holds on both scenes (room 13 → 18, garden 17 → 19); what is left are **wedged
  states** — the back-off frees the robot for two steps and the carrot path pulls it straight back into the same spot
  (room 6 even under the true pose: 75 blocked moves, 12 back-offs) — and one translation-drift miss. The blocked head's
  closed-loop blindness is **not** the render resolution; the two remaining candidates are the stop-segment ambiguity
  (static context + forward action is free in walks, blocked in presses) and selection (CEM asks the head only about
  actions the head judged free). The critic window did not change the wrong-action AUROC.
- **Gate (docs/03 M4):** planning ✓ on both scenes under the headline dead-reckoned protocol (18/20, 19/20); the
  ≥ 17/20 target met on room.
- **GPU:** 0.37 h + 0.46 h ≈ **0.83 GPU-h** (≈ 16.5 h cumulative). Deferred: the 16 000-step retrain (1.2 GPU-h).
- **Next:** (1) a wedge escape that actually moves the goal pose: after a back-off, aim the carrot at the point on
  the A* path *past* the blocked spot (or re-plan on a grid with the wedged cell and its neighbours marked occupied for
  the episode); (2) test the stop-segment hypothesis offline: encode a static-then-forward window from a walk rollout and
  a press rollout and compare the head's output — if both read ≈ 0, drop stop segments from press rollouts or add a
  "was moving before" feature; (3) make the CEM ask the head about *all* samples' probabilities in the trace (not only
  the chosen one) to separate selection from blindness; (4) a 16 k-step v8 retrain when GPU budget allows;
  (5) translation drift on long episodes (room 7: 1.1 m over 3.2 m) — re-localise against the splat every N steps.
- **Open threads:** v8 and earlier train rows are window-split (held-out numbers optimistic); room goal 6 is a miss
  under the true pose now (19/20 vs 20/20 in v8) — the back-off costs two steps per trigger and the episode cap (40
  steps) bites; `kernels output` rate limits still lose logs on the second pull.

## 2026-11-08 — Blocked-step supervision (ADR-013): press rollouts v6, blocked-step head, blocked-aware dead reckoning — train gates pass, planning stays 13/20 dead-reckoned (20/20 true pose); the misses are heading drift
- **Code first (CPU, 82 tests, `make check` green, commits 62ec37f, c9e568d, f93a15d + kernel renders):** (1) **press
  rollouts** — `RolloutConfig.blocked_frac` (0.45) makes that share of the rollouts a random walk whose `press_prob` (0.6)
  share of segments turns toward an obstacle (`obstacle_heading`: the frame-cheapest of eight ray-marched headings that
  meet an occupied cell within the drive's reach), drives at it and keeps the forward command for `press_frames` (8–20)
  frames once the grid refuses the move; the pre-simulation mirrors the executor (bit-exact replay, `blocked_expected` =
  `n_blocked_steps`), `blocked_frac` 0 reproduces the v5 mix; `Executor.last_blocked`, a per-frame **`blocked`** flag in
  `rollout.npz`, `blocked_frac` / `n_blocked_rollouts` in the stage's `actions`. (2) **blocked-step head** on the predictor
  (`PredictorConfig.blocked_head`; `forward_heads` / `rollout_heads` return the logit), BCE `blocked_weight` 1.0
  teacher-forced + rollout mode, labels per latent step = the share of the tubelet's frames refused (`blocked_from_frames`;
  `jepa_features` stores `blocked` next to `pose`, `LatentWindowDataset` derives it from `rollout.npz`, `has_blocked`);
  held-out AUROC / precision / recall (`blocked_curve`, `binary_scores`, `eval.jepa_metrics.blocked_metrics`, gate ≥ 0.8).
  (3) **planner**: `cem.blocked_weight` (2.0) × mean predicted blocked probability in the CEM cost (`Plan.blocked`), dead
  reckoning integrates a step as rotation only when p > `cem.blocked_threshold` (0.5); per goal `blocked_pred_trace` /
  `blocked_true_trace`, `n_est_blocked`, `blocked_head_acc`, `est_final` / `pose_final`; closed-loop `blocked_head` scores.
  (4) **A* rollouts fixed**: pulling all 300 v5 `meta.json` showed **1 603 blocked frames (8.9 %) in 42 of the 94 A*
  rollouts** — the robot drifted off the path while turning onto it and stood against an obstacle for 40–59 frames — so
  the v7 premise "zero blocked steps in v5" was wrong (the few pulled rollouts had none) and right about the kind (static,
  never approach-then-block). Now: turn in place onto the path first, `Executor` re-plans a blocked `FollowPath`,
  `planner.segment_free` gives path shortcuts half a cell of clearance. (5) After the v8 result: `yaw_source: head | command`
  for dead reckoning (heading from the commanded rotation, applied in full by the executor). ADR-013, docs/01 contracts.
  | kernel | wall (stage) | result |
  |---|---|---|
  | rollouts `-v6` v1 (62ec37f, 2 × T4) | ≈ 24 min | press policy on the old A* behaviour (local re-sim: 8 of 25 A* rollouts stuck 26–57 frames) — superseded by v2 before anything used it; output not reachable from the CLI any more |
  | rollouts `-v6` v2 (4fb12bb, 2 × T4) | ≈ 20 min `[verify]` (1118 s) | **300/300**: 135 A* + 108 press + 57 walks, **2 073 blocked frames = 11.5 %**, all in the 108 press rollouts (A* and walks 0); turning 45 %, stopped 10 %, full speed 16 %; the 30 pulled rollouts re-simulate **bit-exactly**; r00003 (follow camera): \|Δrgb\| 0.01 between frames on blocked steps without rotation vs 14.4 on free forward steps |
  | jepa_features `-v6` v1 (544f108, 2 × T4) | 380 s (295 s) | 300/300, 1.05 s per rollout per GPU, latents carry `pose` and `blocked` |
  | jepa_train `-v8` v1 (5ba11ac, T4, `train.steps=12000`) | 3165 s (3088 s) | held-out vs copy-last **−33 / −36 / −38 / −38 / −36 / −34 %** at h = 1–6 (gate ✓; v6 −40 … −44 %); **pose head 0.025 m / 2.4°** at h = 6 ✓; **blocked head AUROC 1.000**, precision 0.91, recall 0.99 (positive rate 11.2 %, 3 780 steps) ✓ |
  | jepa_plan_eval `-v8` v1 (3b8f944, T4) | 1397 s (1318 s) | critic 0.88 (wrong actions 0.65); **dead-reckoned 13/20** (misses 0, 1, 2, 6, 7, 10, 17: 10–67 blocked moves, drift 0.48–1.26 m and **38–98° of heading**; hits 1–19°), **true pose 20/20** (6 blocked moves); the blocked head held the estimate on 2 steps: closed-loop p = 0.011 on average on the 111 refused steps (AUROC 0.50) |
  | eval `-v8` v1 (f93a15d, CPU) | 51 s (3 s) | report over all six stages → `docs/results/mipnerf360_room.md` |
  | jepa_plan_eval `-v8-tuned` v1 (f93a15d, T4, `yaw_source=command`, dead-reckoned only) | 967 s (889 s) | **dead-reckoned 18/20** (misses 9: 0.58 m at the end; 10: wedged, 67 blocked moves); heading drift **0°** on every goal, position drift 0.02–0.41 m (mean 0.18 m vs 0.39 m), 141 blocked moves / 77 re-plans (249 / 133), mean closest 0.53 m, 19 s per goal; the blocked head still never fires |
- **Finding:** the head is perfect in-distribution and blind in the loop; the dead-reckoned position drift per step is
  the same on free and blocked steps (0.019 vs 0.013 m) and the pose head already predicts little translation on blocked
  steps — the misses come from **heading drift** (38–98° at the end), which steers the robot into the band; the blocked
  moves are the consequence. The premise of the session (blocked translation) was the v7 reading of a few rollouts.
- **Gate (docs/03 M4):** prediction ✓ (−38 % at h = 4), pose ✓ (0.025 m), blocked AUROC ✓ (1.000 held-out), planning ✓
  (13/20 ≥ 10/20; 20/20 true pose); the session's ≥ 17/20 dead-reckoned target: **met with the commanded heading (18/20, tuned run), missed with the head's heading (13/20, headline protocol)**.
- **GPU:** rollouts v1 0.40 h + v2 0.33 h + features 0.11 h + train 0.88 h + plan eval 0.39 h + tuned 0.27 h ≈ **2.38 GPU-h**
  (session time; budget 2.5 h; ≈ 15.7 h cumulative).
- **Next:** (1) make `yaw_source: command` the headline dead-reckoning protocol (it is what odometry gives; one
  config line + docs/03 row) and re-run garden's plan eval with the v8 planner for a second scene; (2) find out why the
  blocked head is blind in the loop — encode a few eval-style observations (128 × 96 first-person renders) offline next to
  the 256 × 192 training frames and compare the head's output, or train with eval-resolution clips mixed in; alternatively
  render the eval at 256 × 192; (3) a rollout-level held-out split for the JEPA metrics (windows of one rollout stay on one
  side) so held-out numbers stop being partly memorised neighbours; (4) the two remaining misses are the wedged goal 10
  (the carrot path keeps pressing into the band: a back-off manoeuvre after N blocked moves) and goal 9 (0.58 m: one more
  step or a tighter final approach); (5) a critic clip length matching the training window (wrong-action AUROC 0.65).
- **Open threads:** the v6 kernel v1 output (and its blocked statistics) is unreachable — `kernels output` serves only the
  latest version, and `kernels output` rate-limits after 2–3 calls (logs of v6 v2 and the v1 stats were lost to it);
  the held-out split is by window, not by rollout, so a held-out AUROC of 1.000 is partly memorised neighbours — the
  closed-loop score is the honest one; the blocked head's closed-loop blindness is unexplained (observation shift from
  128 × 96 eval renders vs 256 × 192 training frames, or the static-context ambiguity with stop segments, are the two
  candidates — both testable offline with the pulled latents + the predictor, not done); the critic's wrong-action
  AUROC fell to 0.65 (0.72 in v6); `train.steps` 12 000 (not 16 000) to stay inside the GPU budget after the rollouts
  re-run; the `-v8` ids carry one version each, `-v8-tuned` the `yaw_source: command` run.

## 2026-11-07 (refiner) — M5 refiner probe on mipnerf360_room: Wan2.1-1.3B LoRA fits a T4 with room to spare (3.3 GB, 1.07 s/step) → **go** on the cost gate; no LoRA training yet
- **Done (ADR-011; 75 CPU tests, `make check` green):** `world2.refiner` rewritten against diffusers 0.40–0.42:
  `WanBackend` (`WanTransformer3DModel` + `AutoencoderKLWan` from the `world2-models` snapshot, fp16, latents normalised
  with the VAE's `latents_mean/std`, `prompt_embeds.pt` instead of a text encoder) and `TinyBackend` (2-block DiT with
  Wan's module names + an 8× / 4k+1 pooling codec) behind one interface; `lora.py` (own `LoRALinear`, peft's maths,
  fp32 masters, 30 lines so CPU tests cover the path); `conditioning.py` (proxy latents + broadcast context-view latent
  concatenated to the noisy latents, `patch_embedding` widened 16 → 48 input channels with zero-initialised new
  weights: step 0 ≡ the pretrained model); `flow.py` (shifted rectified-flow schedule, s = 3, velocity loss, Euler);
  `probe.py` (real `proxy.mp4 → rgb.mp4` clips from the rollouts stage + a later rgb frame as the context view, ≥ 20
  timed LoRA steps with peak memory, loss trend, 20-step inference, proxy | refined | target grid, ONE fallback after an
  OOM). `fetch_models` now adds the Wan snapshot (transformer re-saved fp16 5.68 → 2.84 GB, VAE, scheduler, tokenizer)
  and computes the fixed prompt embedding once on CPU with umT5-XXL (bf16, 744 s, then deleted); models already mounted
  are skipped and `make kaggle-promote-models --merge` keeps them (`--flat --merge` no longer wipes the merged folder).
  Kaggle configs gained `extra_pip` and `gpu_stack` per stage (the probe installs diffusers only, no gsplat/SAM 2).
  | kernel | wall (stage) | result |
  |---|---|---|
  | fetch_models v4 (CPU) | 131 s | Wan snapshot ok, umT5 download hit `No space left on device`: scratch sat under `/kaggle/working` (≈ 20 GB allowance, 5 shards concurrently as `.incomplete`) |
  | fetch_models v5 (CPU) | 829 s (800 s) | scratch under `/kaggle/tmp`: snapshot 12 s, fp16 conversion 3 s, prompt embeds (1, 512, 4096) fp16 (41 real tokens) in 744 s; 3.38 GB → **`world2-models` new version 4.8 GB** (SAM 2 + V-JEPA 2 + menagerie kept via `--merge`) |
  | refiner_probe v1 (50ab95f, T4) | 100 s | no Wan snapshot on the mount: pushed 1 min after the dataset version reported `ready`, the kernel attached the previous version |
  | refiner_probe v2 (1643063, T4) | ≈ 300 s | snapshot found, model loaded (152 s, 3.38 GB), 240 LoRA layers / 12.1 M trainable; first step failed: LoRA adapters allocated on the CPU next to the CUDA base layers (fixed + a `meta`-device test) |
  | refiner_probe v3 (523a0eb, T4) | 312 s (260 s) | **40 steps at 17 × 256 × 256 (5 × 32 × 32 latents = 1 280 tokens), batch 1: peak 3.30 GB (reserved 3.70, 4.74 incl. VAE), 1.07 s/step (first 1.95 s), loss 0.29 → 0.22 (noisy, 0.12–0.66), inference 20 Euler steps 6.2 s + decode 5.3 s, VAE encode 2.4 s per clip; no OOM, fallback unused; grid in `docs/results/mipnerf360_room/`** |
- **Gate (docs/03 M5 probe):** **go** — 3.30 GB < 14 GB and 1.07 s < 8 s at the gate configuration (17 frames is the
  VAE-valid length nearest 16). The margin comes from Wan's 1 × 2 × 2 patching: 1 280 tokens at 256 px, so batch 2–4,
  33 frames or 384 px would still fit a T4. The quality gate (LPIPS refined < proxy) stays open: 40 steps leave the
  zero-initialised conditioning path untrained and the refined clip is an unconditioned Wan sample (wood-floor hues,
  no proxy layout), MAE/255 to the target 49 vs 77 for the flat proxy — a statistic of natural-image colours, not a
  result. No LoRA training in this phase, as planned.
- **GPU:** probe v1 0.03 h + v2 0.08 h + v3 0.09 h ≈ **0.2 GPU-h** (budget 1 h; ≈ 13.0 h cumulative); fetch_models on CPU.
- **Next:** (1) decide whether to spend the M5 budget: a `refiner_train` stage (resumable, the probe's recipe, batch 2,
  ≈ 2 000–5 000 steps ≈ 1–2 GPU-h at 1.1 s/step, held-out camera paths from rollouts v5) and a `refiner_eval` with LPIPS
  (AlexNet weights to be cached in `world2-models`) against the docs/03 quality gate; (2) alternatively keep M5 cut
  and put the hours into the blocked-step rollouts for dead-reckoned planning (previous entry); (3) garden pairs would
  need the same probe only if the refiner is trained per scene.
- **Open threads:** a kernel pushed within a minute of a new dataset version can attach the previous version (probe v1)
  — wait longer or pin the version; `peak_gb` is measured after the VAE is moved to the CPU (the full-run peak 4.74 GB is
  also recorded); the probe's context view comes from the same rollout 10 frames after the clip (a held-out view of the
  same scene, not a different scene); the transformer snapshot is diffusers 0.42's `save_pretrained` output (mixed
  F16/F32 tensors: diffusers keeps some modules in fp32) and loads in 0.40; the Euler sampler with s = 3 and no CFG is the
  probe's, the model card uses UniPC + CFG 5; the LoRA wrapper is not peft (same maths, no `PeftModel` save format).

## 2026-11-07 (later) — Obstacle-aware metric planning over the explicit world (ADR-010): room 20/20 with the true pose, 13/20 dead-reckoned; no retrain
- **Done (CPU first, 67 tests, `make check` green, two code commits):** (1) **A*-on-the-proxy waypoints** — at every
  planning step the eval aims the metric + heading terms at the point `lookahead_m` (0.9 m) ahead along the A* path from
  the planner's *estimated* pose to the goal on the robot's inflated grid (`occupancy_from_program`; `carrot`), re-planned
  after a blocked move or when the estimate leaves the path; the latent goal stays the final goal view. (2) **CEM
  collision term** — `cem_plan(…, collision=…)` adds `collision_weight ×` the fraction of a sample's predicted poses in
  occupied cells (`grid_collision`, on the grid inflated by a further `collision_margin_m` 0.1 m). (3) **Localisation is
  part of the protocol** — `localization: deadreckon` (headline: start pose + the pose head's one-step prediction of each
  executed step, `compose_pose`; the planner never reads the simulator's pose) and `gt` as the ablation; one kernel runs
  both (`localization_ablations`, `planning_gt`). (4) After kernel v1: **`pose_anchor: current`** — the head's poses are
  native to the first context step and after blocked steps it imagines context motion that never happened, so the goal
  pose, the collision term and the dead-reckoning step are now expressed in the frame of the *last* context step
  (`context_pose`, `rebase_pose`). Per goal: drift at the end (m, °) and per step, re-plans, waypoint steps, path corners,
  goal-pose and collision traces; the one-step pose error now compares with the frame the head predicts (v6 compared one
  frame late). `goals=` fixes start/goal pairs for tests. Docs 01, ADR-010, docs/02 + 03 rows.
  | kernel | wall (stage) | result |
  |---|---|---|
  | jepa_plan_eval `-v7` v1 (34c007b, T4) | 1604 s (1522 s) | waypoints + collision 2.0, native pose frame: **13/20 dead-reckoned**, **15/20 gt**; on the stuck goals the chosen sequence's collision term is 0 and the predicted goal distance ≈ 0 while the robot drove 0.4–0.6 m in 40 steps (imagined context motion) |
  | jepa_plan_eval `-v7` v2 (b8a672e, T4) | 1395 s (1307 s) | current-step anchor, collision 4.0, margin 0.1 m: **dead-reckoned 13/20** (misses 0, 2, 6, 7, 10, 17, 18: 14–43 blocked moves, drift 0.43–1.54 m; every miss ends with the planner believing it is at the goal, predicted goal distance 0.01–0.06 m, robot 0.7–1.6 m away; hits drift 0.011 m per step), **gt pose 20/20** (4 blocked moves in 20 episodes, mean closest 0.45 m, 14 s per goal); one-step pose error 0.037 / 0.030 m |
- **Finding:** with the pose known, the explicit world solves the misses outright (v6 15/20 → **20/20**, blocked moves 449 →
  4): the planner's objective was never the problem, the pose head's blindness to blocked steps was. Dead-reckoned, the
  same planner stays at 13/20 because the first blocked move (steps 2–7 of the misses) starts a vicious circle — the head
  predicts ≈ 0.07 m of motion per blocked frame, the estimate runs ahead, the planner acts on a pose that is not the
  robot's, more moves are blocked, and the estimate reaches the goal radius while the robot is a metre short. **The
  prescribed retrain with a blocked-step head is not possible on the v5 rollouts: `meta.json` has `n_blocked_steps: 0` in
  every pulled rollout** (walks are pre-simulated collision-free, A* follows free cells) — no positive labels. New rollouts
  with deliberate blocked segments + features + train + eval ≈ 2 GPU-h, outside this session's budget; recorded as next.
- **Gate (docs/03 M4):** planning ✓ either way (gate ≥ 10/20); the session's ≥ 17/20 dead-reckoned target missed (13/20).
  | jepa_plan_eval `-v7` garden v1 (ebf88db, T4) | 2142 s (2063 s) | garden v1 predictor, same planner config: **dead-reckoned 17/20** (v1 protocol 16/20; misses 3, 16, 19 with 5 / 27 / 50 blocked moves, drift 0.78 / 0.59 / 2.44 m), **gt pose 20/20 with 0 blocked moves** (goal 19 follows a 3-corner A* path around the table); one-step pose error 0.032 / 0.029 m |
  | eval `-v7` v1 (ebf88db, CPU) | 61 s (5 s) | `report.json` over recon, proxy, rollouts v5, features v5, train v6, plan_eval v7 (both protocols flattened as `planning.*` / `planning_gt.*`) → `docs/results/mipnerf360_room.md` |
- **GPU:** room plan eval v1 0.45 h + v2 0.39 h + garden 0.59 h = **1.43 GPU-h** (budget 2 h; ≈ 12.8 h cumulative).
- **Next:** (1) **rollouts with deliberate blocked segments** (a `press` policy that drives into the band for a few steps, so
  `meta.json` / `rollout.npz` carry blocked steps) → features → a `jepa_train -v8` whose pose head sees "forward action,
  no motion" (optionally a blocked-step head on the same embedding, labels then available) → the v7 planner dead-reckoned
  again (≈ 2 GPU-h); (2) alternatively re-localise against the splat (render the estimate's view, compare with the
  observation) every few steps — the explicit world again; (3) names for real-scene objects; (4) refiner probe (M5).
- **Open threads:** the dead-reckoned misses end with the planner *believing* it has arrived — a success criterion read
  from the estimate would call them hits, the eval scores the true pose; `planning_gt` is an ablation, not a protocol a
  robot has; the collision term fired on only 0–4 steps per episode (the margin grid keeps most samples clear), so the
  carrot heading and the margin do most of the work; `pose_err_1step_m` changed meaning twice (target frame, anchor frame)
  and is comparable only within v7; the `-v7` kernel id carries two versions (v1: native frame, v2: current-step anchor),
  pulled locally as `mipnerf360_room-v7.1` / `-v7`; kernels still pay the 310 s gsplat JIT on cu130 images.

## 2026-11-07 — Garden (second Mip-NeRF 360 scene) through the whole chain: open-ground layout, M1–M4 gates all pass on the first chain (planning 16/20)
- **Code first (CPU, 63 tests, `make check` green):** (1) `recon.max_image_side` is now applied —
  `ColmapDataset` derives the downscale when `downscale` is 1.0 (garden 1297 × 840 → 1024 × 663) and the
  proxy stage caps its images / cameras the same way (`proxy.max_image_side`) so masks match the trained
  splat; (2) **open-ground layout** (ADR-009): `proxy.layout: room | open`; `planes.estimate_open_layout`
  keeps `fit_floor` and outlines the **dense floor cells** (convex hull, `floor_outline: rect` for a
  rectangle) — `walls = []`, `ceiling_height = None`, `Room.layout`; schema stays v1 (every consumer already
  treats no walls / no ceiling as nothing there: MJCF floor plane only, Mundo floor surface only,
  architecture mask = floor band, occupancy = polygon ∩ coverage). `dense_floor_cells` is shared with the
  room layout and grows its cell for sparse clouds / relaxes the absolute per-cell minimum when the
  typical cell cannot meet it (SimRoom at 0.25 m spacing). `SimRoomSpec(layout="open")` variant; tests:
  open MJCF loads and settles, occupancy free area = floor patch − footprints, rollouts / cameras /
  planning goals stay on the lawn, the estimator on a synthetic lawn + far scatter + table + trees, the
  image cap, and the proxy stage e2e in open mode. (3) `kaggle promote --merge` keeps a dataset's current
  files (`world2-data` v4 holds room + garden under `artifacts/fetch_data/`). (4) After proxy v1:
  `is_architecture` treats a box covering ≥ 30 % of the floor and thinner than a tenth of its narrower
  side as ground (the lawn / patio SAM segment had become a 5.8 × 5.6 × 0.35 m slab leaving the robot
  2.6 m²). Docs 01 (layout + image cap), ADR-009.
- **Kaggle chain** (`world2-<stage>-mipnerf360-garden`, code c0f8310 → 2eaad49):
  | kernel | wall (stage) | result vs gate |
  |---|---|---|
  | fetch_data v1 (CPU) | 726 s (498 s) | 185 frames, 185 registered, 138 766 points → world2-data v4 |
  | capture v1 (CPU) | 38 s (14 s) | 185 cameras |
  | recon v1 (T4) | 1086 s (1036 s) | 1024 × 663, 800k Gaussians, **PSNR 25.08 / SSIM 0.802** (gate 24 / 0.80 ✓, SSIM just) |
  | proxy v1 (T4) | 801 s (740 s) | open layout OK (floor = lawn, 244 912 inliers, table top not chosen; 16-vertex hull 67 m², 0 walls), 36 boxes, IoU 0.58 — but the ground slab left 2.6 m² of free floor |
  | proxy **v2** (T4) | 837 s (775 s) | **39 boxes** (5 dynamic), median mask IoU **0.58** ✓, settles ✓, robot grid 27.7 m² free in one patch; "≥ 6 named objects" is a room gate: 39 objects, none named |
  | rollouts v1 (2 × T4) | 863 s (805 s) | **200/200** × 60 frames, 65 A* + 135 walks, turning 42 %; replay locally with identical actions / robot poses ✓ |
  | jepa_features v1 (2 × T4) | 326 s (248 s) | 200/200 latents (30, 16, 1024), finite |
  | jepa_train v1 (T4, v6 config) | 4127 s (4053 s) | held-out **−42 / −44 %** at h = 1 / 4 (gate −30 % ✓); pose head **0.028 m / 1.4°** at h = 6 ✓ |
  | jepa_plan_eval v1 (T4) | 1087 s (1010 s) | critic **0.92** ✓ (wrong actions 0.75); pose gate PASS; **planning 16/20** ✓ (mean closest 0.64 m from 2.31 m) |
  | eval v1 (CPU) | 50 s (3 s) | report over all six stages → `docs/results/mipnerf360_garden.md` |
- **Gates, garden vs room:** M1 PSNR 25.1 / SSIM 0.80 (room 31.9 / 0.94 — outdoor, 185 views, more
  floaters); M2 IoU 0.58 (room 0.53), settles; M3 deterministic, 0.01 mm; M4 prediction −44 % (room
  −44 %), critic 0.92 (0.91), pose 0.028 m (0.020 m), planning **16/20 (15/20)**. All gates pass.
- **GPU:** ≈ 2.5 h of T4 session time (2.9 h counting both cards of the two dual-T4 kernels); budget 4 h.
  ≈ 11.4 h cumulative.
- **Next:** (1) obstacle awareness for the metric planner (both scenes miss only by pressing into the
  inflated obstacle band: a blocked-move head or A*-on-the-proxy waypoints); (2) names for real-scene
  objects (a VLM / CLIP label per lifted box) so the M2 "named objects" gate means something; (3) refiner
  probe (M5); (4) garden's SSIM sits on the gate — more steps or a higher cap if a better splat is wanted.
- **Open threads:** the seg layer on garden is noisy (grass / leaf fragments as small boxes; 32 boxes
  pruned as "outside" the lawn's bounding box); the ground-cover rule is heuristic (≥ 30 % of the floor
  bbox, thinner than a tenth of the narrower side) — a smaller lawn segment would still become a box;
  `kaggle datasets download` of `world2-data` returns the extracted layout, handled by `--merge`;
  jepa_train / plan_eval on the cu130 image still rebuild gsplat (321 s) although train never renders;
  the container restarted once mid-chain (pollers lost, nothing else).

## 2026-11-06 (night) → 2026-11-07 — Pose head + metric planning objective: M4 planning gate passed (15/20) on mipnerf360_room
- **Done:** implemented the approved plan (ADR-008). `ActionConditionedPredictor` carries an auxiliary **pose
  head** (mean over a step's tokens → MLP → `(dx, dy, sin Δyaw, cos Δyaw)` of step s+1 relative to the
  sequence's first step, in that step's robot frame); `forward_with_pose` / `rollout_with_pose` return it,
  `PredictorConfig.pose_head` (default on), `load_predictor` builds old checkpoints without one. Labels come
  from `rollout.npz` `robot_base`: `jepa_features` writes a `pose` array (x, y, yaw at the first frame of each
  tubelet) next to the latents and `LatentWindowDataset` derives it from `<rollouts>/<id>/rollout.npz` when a
  features artifact lacks it (features v5 reused; `has_pose`). `train.losses` adds `pose_weight ×` (teacher-
  forced + rollout-mode L1); `pose_curve` reports metres / degrees per horizon step on the held-out split next to
  how far the robot moved. `cem_plan` returns a `Plan(actions, cost, pose, parts)` and takes `goal_pose` (the goal
  relative to the first context step, whose pose `planning_success` now tracks per frame): cost = `latent_weight ·`
  latent distance `+ pose_weight ·` metres at the horizon (+ ¼ mean path distance) `+ heading_weight · (1 − cos
  Δyaw)`; the eval records the planner's predicted goal distance per step and the head's one-step error.
  `jepa_plan_eval` runs `pose_metrics` before planning and gates on `pose_gate_m` 0.3 m (logs FAIL, still plans).
  Configs: train horizon 6 / 16 k steps / `pose_weight 1.0`; CEM horizon 6 × 96, `pose_weight 2.0`,
  `heading_weight 0.3`; `jepa_train` and `jepa_plan_eval` kernels mount `rollouts`. 4 new CPU tests (55,
  `make check` green; one asserts the metric term drives the planner toward a goal ahead and away from one behind).
  Docs 01 / 03 updated with the contract and the new M4 gate row; all kernels re-rendered. Kaggle (features v5 and
  rollouts v5 as upstream):
  | kernel | wall (stage) | result |
  |---|---|---|
  | jepa_train `-v6` v1 (e8cdd73, T4) | 4215 s (4134 s) | 16 000 × 32 on 6 300 windows (ctx 4 + h 6), 0.26 s/step; loss 1.06 → 0.67 (tf 0.41, ro 0.47, pose 0.009 / 0.011); held-out vs copy-last **−40 / −42 / −44 / −44 / −42 / −40 %** at h = 1–6; **pose head 0.020 m / 1.8° at h = 6** (robot moved 0.28 m) |
  | jepa_plan_eval `-v6` v1 (3dfa788, T4) | ≈ 1200 s (1127 s) | predictor −40 … −45 %; critic AUROC **0.91** (shuffle 1.00, reverse 1.00, wrong actions 0.72, up from 0.60); pose gate **PASS**; **planning 15/20** (mean closest 0.64 m from 1.59 m, 7–44 s per goal) |
  | eval `-v6` v1 (4da65c9, CPU) | 63 s stage | `report.json` over the v6 chain → `docs/results/mipnerf360_room.md` regenerated |
- **Gate (docs/03 M4):** prediction ✓ (−44 % at h = 4, gate −30 %), critic ✓ (0.91), pose head ✓ (0.02 m < 0.3 m),
  **planning ✓ 15/20** (gate ≥ 10/20; the docs/03 target of ≥ 50 % also met). Before → after on the same features:
  1/20 default, 2/20 tuned → **15/20 default**, no tuned re-run needed. **M4 passed.**
- **What the traces say:** on the 15 hits the planner's predicted goal distance falls monotonically (e.g. 1.5 →
  0.02 m) and the robot drives 0.8–2.0 m in 7–39 steps with ≤ 14 blocked moves (0 on eleven of them); the latent
  distance still ends at 0.7–1.6 (it was never the limiting term). On the 5 misses (goals 0, 3, 6, 7, 18) the robot
  drove only 0.2–1.2 m and spent 61–69 of its 80 moves blocked: the metric term pulls straight toward the goal,
  the robot presses into the inflated obstacle band, and the pose head (trained on rollouts whose blocked steps
  were pre-simulated away) keeps predicting progress (one-step error 0.15–0.22 m there vs 0.05–0.10 m on free
  goals), so the planner never looks for a way around.
- **GPU:** train 1.17 h + plan eval 0.33 h ≈ **1.5 GPU-h** (≈ 8.9 h cumulative; budget for this step was 3 h).
- **Next:** (1) obstacle awareness for the metric planner: either a learned "blocked" / progress head on the same
  embedding (labels: the executor's blocked steps are in `meta.json`), or A*-on-the-proxy waypoints as intermediate
  goal poses (the scene program already carries the geometry — planning over it is the point of an explicit
  world); (2) garden (`fetch_data` → `capture` → `recon` → …); (3) the critic's wrong-action AUROC (0.72) still
  the weakest negative; (4) refiner probe (M5) now that M1–M4 pass.
- **Open threads:** `[run] upstream input: … False` lines in the kernel log are the naive `/kaggle/input/<slug>`
  check (kernel outputs mount under `notebooks/<user>/`), the manifest confirms every upstream was found;
  `jepa_train` paid a 5-min gsplat JIT rebuild on the cu130 image although it never renders (the bootstrap
  installs the whole GPU stack per kernel); the train kernel's `history` list is empty in `metrics.json`
  because the stage pops it (the per-step losses are only in the log); the v5 `-tuned` protocol (horizon 6 × 96,
  16-frame clips) is now the default, so later rows compare with the v6 row, not the v5 default.

## 2026-11-06 — Rollouts v5 (diverse actions) + JEPA chain v5 on mipnerf360_room: prediction and critic gates pass again, planning 1/20 → 2/20 tuned (M4 still partial)
- **Done:** the rollout policy no longer drives straight at full speed. `sim/actions.Drive` open-loop
  segments; a grid-checked `Executor` (blocked steps keep the position, apply the rotation);
  `sim/rollout.sample_timeline` mixes A* navigation from a **uniform random start heading** (`astar_frac`
  0.4) with **random walks** (forward runs at 0.2–1.0 of full speed, 10 % of them backwards, arcs, turns in
  place up to the maximum rate, stops) pre-simulated on the robot's grid with the executor's own integrator
  (collision-free, bit-exact replay per seed, quaternion round trip included); `action_stats` logged as
  `actions` in `rollouts/metrics.json` (turning / stopped / reverse / full-speed fractions, speed histogram,
  policy counts). Planning eval: every executed frame observed, the predictor's training context (4 steps)
  with the executed past actions (`cem_plan(past_actions=…)`), goal latent from a clip **approaching** the
  goal (`goal_clip`), blocked moves rotate in place, per-goal latent-distance trace; after the diagnosis
  below, goal and context are encoded from **16-frame clips** (`clip_len`, as `jepa_features` does). Kaggle
  CLI: `--upstream-suffix rollouts=-v5,…` per-stage pairs so a re-run chain keeps the plain `proxy` id. 4
  new CPU tests (54 total, `make check` green). Six kernels under new `-v5` ids (the v4 / v1 outputs stay):
  | kernel | wall (stage) | result |
  |---|---|---|
  | rollouts `-v5` v1 (fbf9407, 2 × T4) | ≈ 1200 s `[verify]` (1127 s; log pull rate-limited) | **300/300**, 94 A* + 206 walks; **turning 55 %** of frames (v4: 4 %), stopped 10 %, reverse 3.5 %, **full speed 15 %** (v4: 61 %), mean \|ω\| 0.37; deterministic, settles; pulled videos: follow r00000 sweeps 215° of heading, first-person r00001 pans 186° (strips in `docs/results/mipnerf360_room/v5_*`) |
  | jepa_features `-v5` v1 (2 × T4, cu130) | 444 s (338 s) | 300/300 latents (30, 16, 1024), 1.07 s per rollout per GPU, finite |
  | jepa_train `-v5` v1 (T4) | 3296 s (3238 s) | 20 000 × 32, loss 1.06 → 0.61 (tf 0.40, ro 0.43); held-out improvement over copy-last **44 / 45 / 46 / 46 %** at h = 1–4 (v1: 47 / 48; the turning data is harder) |
  | jepa_plan_eval `-v5` v1 (T4) | 990 s (933 s) | predictor −45 … −49 %; critic AUROC **0.87** (shuffle 1.00, reverse 1.00, wrong actions 0.60 — down from 0.80); planning **1/20** (goal 7), mean closest 1.26 m from 1.59 m, 1.8–3.9 m driven, 24 s per goal |
  | jepa_plan_eval `-v5-tuned` v1 (0e33eb3, T4) | 1568 s (1516 s) | 16-frame clips + CEM horizon 6 × 96: **2/20** (goals 0, 5), mean closest 1.27 m, 51 s per goal |
  | eval `-v5` v1 (CPU) | 75 s (5 s) | `report.json` over recon, proxy, rollouts v5, jepa_features v5, jepa_train v5, jepa_plan_eval v5 (all found on the mounted kernel outputs) → `docs/results/mipnerf360_room.md` regenerated |
- **Diagnosis (one pass, as planned):** the per-goal traces show the objective being minimised (latent
  distance to the goal ≈ 2.5 → 1.0) while the robot stays 0.7–2 m away. Over 5 220 same-rollout pairs of
  first-person v5 latents the normalised token MSE is **1.1 at the same pose**, 1.6 after 1 rad of heading or
  1.2 m of travel, 1.9 two metres away (fit: 1.28 + 0.32·Δpos[m] + 0.19·Δyaw[rad]): position is encoded,
  but weakly under a high floor, and 1 rad ≈ 1.2 m. The eval's distances (2.3–3.3 start, ≈ 0.9 minima) were
  off that scale because training latents come from 16-frame clips (V-JEPA attends over the clip) while the
  eval encoded 8-frame contexts and 2-frame goals; with 16-frame clips the tuned run sits on the training
  scale (3.4–4.7 → 0.8–1.6) but still 2/20. What the planner does now: turns onto a heading whose view
  resembles the goal view and drives 2–4 m per episode (blocked moves fell from ≤ 69 to 0–36) but circles
  at 0.7–2 m — the objective cannot separate "1 m short" from "at the goal, slightly turned".
- **Gate (docs/03 M4):** prediction ✓ (−46 % at h = 4), critic ✓ (0.87), **planning ✗** (1/20 default,
  2/20 tuned; gate 10/20). Chain stopped here per plan.
- **GPU:** rollouts 0.33 h + features 0.12 h + train 0.92 h + plan eval 0.28 h + tuned 0.44 h ≈ **2.1 GPU-h**
  (≈ 7.4 h cumulative; chain budget was 5 h).
- **Next:** (1) a goal representation with positional signal — pool V-JEPA tokens less aggressively (8 × 8
  instead of 4 × 4) or learn a goal-distance / progress head on the predictor's latents from the rollouts'
  known poses, and evaluate that head's correlation with metric distance *before* another planning run;
  (2) a longer planning horizon (8 steps ≈ 1 m of travel) once the objective is positional; (3) the critic's
  wrong-action AUROC (0.60) deserves a look — with diverse actions the predictor should separate them better,
  so the 29-step critic clips (trained on 8) are the suspect; (4) garden.
- **Open threads:** rollouts v5 kernel wall time not read (`kernels output` 429 on every log pull after the
  first); the `-v5` kernels are new ids, so `make kaggle-push STAGE=… SCENE=mipnerf360_room` without a suffix
  still targets the v4 / v1 chain; r00004 is a first-person turn-in-place next to the door (blurry wall
  close-ups) — such samples are legitimate but low-information; `jepa_plan_eval` default `clip_len` changed
  to 16, so the v1 / v5-default rows are not directly comparable with later runs.

## 2026-11-05 (later) — JEPA chain on mipnerf360_room: prediction and critic gates pass, planning gate missed (M4 partial)
- **Done:** five kernels, no failed runs; every stage pulled selectively (`--file-pattern`, a regex) because
  `kernels output` rate-limits (HTTP 429) after a few calls.
  | kernel | image | wall (stage) | result |
  |---|---|---|---|
  | `jepa_features` v1 (9b521a4, 2 × T4) | cu130 | 353 s (276 s) | **300/300** rollouts encoded with V-JEPA 2 ViT-L fp16 from `world2-models`, sharded across both GPUs (150 each, exit 0/0), 1.07 s per rollout per GPU (4 clips of ≤ 16 frames; 0.27 s per clip), latents (30, 16, 1024) fp16 per rollout, `norm.json` finite (std 0.33–11.2) |
  | `jepa_train` v1 (bbdb4ef, T4) | cu130 | 3482 s (3420 s) | 20 000 steps × batch 32 on 6 900 windows (context 4 + horizon 4), 0.17 s/step; loss 1.03 → 0.56 (teacher-forced 0.36, rollout 0.40), plateau from ≈ 10k; held-out L1 0.37 / 0.42 / 0.43 / 0.44 at h = 1–4 vs copy-last 0.70 / 0.78 / 0.82 / 0.85 → **improvement 0.47 / 0.47 / 0.48 / 0.48** (gate ≥ 0.30 at h = 4 ✓), `complete` |
  | `jepa_plan_eval` v1 (bbdb4ef, T4) | cu130 (gsplat JIT 393 s) | 1015 s (946 s) | predictor on all windows −0.48 … −0.50; **critic AUROC 0.93** (shuffle 1.00, reverse 1.00, wrong actions 0.80; gate ≥ 0.8 ✓); **planning 0/20** (default protocol: start heading ±0.8 rad off the goal, CEM horizon 4 × 64 samples, 40 steps = 6.7 s, 17 s per goal): the robot drove 1.0–3.2 m per goal but its closest approach ≈ the start distance (mean 1.46 vs 1.59 m), 6–53 blocked moves per goal |
  | `jepa_plan_eval` **tuned** (`…-tuned` v1, a535698, T4) | cu130 (JIT 301 s) | 1447 s (1385 s) | start facing the goal (`yaw_noise 0`), speed bounded to [0, 1], CEM horizon 6 × 128 samples × 5 iterations: **2/20** (goals 4, 12), mean closest 1.09 m, 47 s per goal; most goals crept (0.2–0.5 m) or pressed into the inflated obstacle band (30–69 blocked moves of 80) |
  | `eval` v1 (bfbd204, CPU) | — | 61 s | `report.json` / `report.md` over recon, proxy, rollouts, jepa_features, jepa_train, jepa_plan_eval, all found on the mounted kernel outputs; `make report SCENE=mipnerf360_room` → `docs/results/mipnerf360_room.md` from the pulled layout |
  Fixes (6 commits on main, 48 CPU tests green): **`jepa_features` shards across both GPUs** (shared
  `_launch_shards` with rollouts; each child encodes every `n_shards`-th rollout into `latents/`, the parent
  writes `norm.json`, finishes leftovers and reports `partial` on budget); `encode_rollouts` honours the
  TimeBudget and flags non-finite latents; **device bugs the CPU tests never hit** (`critic.energy` and the
  planner normalised cuda latents with cpu mean/std); **`_observe` fed float frames to `frames_to_tensor`**
  (scaled by 1/255 again → near-black observations in every planning run so far, incl. the CPU e2e);
  `report.collect` finds upstream `metrics.json` through `find_input` and the pulled layout (the eval
  kernel's report was empty before) and flattens nested metrics; planning eval takes the rollouts'
  coverage mask, `goal_radius`, `yaw_noise`, per-dimension CEM bounds, and records start/goal, A* length,
  distance driven, closest approach, blocked moves and seconds per goal; docs/03 recon row restored (the
  rollouts row had replaced it) and the rollouts row moved to the M3 table.
- **Gate (docs/03 M4):** latent prediction ✓ (−48 % vs copy-last at h = 4, gate −30 %); critic ✓ (0.93,
  gate 0.8); **planning ✗** (0/20 default, 2/20 tuned; gate 10/20). Diagnosis: the training rollouts follow
  simplified A* paths that are almost always one straight segment at full speed — over 30 pulled latent
  files the angular action is non-zero in 4 % of steps and the speed is 1.0 in 61 % — so turning is
  untrained and the CEM's heading dimension is noise; the latent objective is fine (distance to the final
  first-person view falls monotonically along real rollouts, correlation −0.80).
- **GPU:** features 0.10 h + train 0.97 h + plan eval 0.28 h + tuned 0.40 h ≈ **1.75 GPU-h** today (≈ 5.3 h
  cumulative; chain budget was 6 h).
- **Next:** (1) rollouts v5 with random start headings and turning / stop segments (and maybe a
  wandering policy instead of A* only), then `jepa_features` → `jepa_train` → `jepa_plan_eval` again
  (≈ 2 GPU-h); (2) goal latent from a short moving clip rather than a static 2-frame one; (3) a cu130
  gsplat wheel (`make kaggle-smoke && make kaggle-promote-wheels` on a cu130 image) — every GPU kernel
  today paid a 300–390 s JIT build; (4) garden.
- **Open threads:** the critic's wrong-action AUROC (0.80) is the weak negative — expected with v ≈ 1
  everywhere; `critic_metrics` runs the predictor over 29-step clips while it was trained on 8-step
  windows (`step_pos` beyond 8 untrained; AUROC still 1.0 on shuffle/reverse); planning uses a 2-step
  context (4 frames) against a 4-step training context; the tuned run's 47 s per goal is CEM-bound
  (128 × 5 × 6 predictor rollouts per step); `make check` runs the sharded `jepa_features` test with two
  child processes (≈ 10 s); the GitHub push hit a transient 500 once (retried).

## 2026-11-05 — Rollouts stage on mipnerf360_room: M3 gate passed (300 rollouts on 2 × T4, kernel v4)
- **Done:** four rollouts kernels plus one smoke kernel; everything after the first run was driven by
  inspecting pulled frames (rgb | proxy | seg tiles) and a local MuJoCo re-sim of the pulled rollouts.
  | kernel | image | wall (stage) | result |
  |---|---|---|---|
  | rollouts v1 (68a2563) | torch 2.11.0+**cu130** | 1273 s (1210 s) | **300/300**, 2 shards; gsplat JIT **328 s per shard** (the cached cu128 wheel does not import on cu130); 0.13 s/frame steady; follow camera started behind a wall (r00003), orbit passed through a curtain box (r00005), robot idle > 50 % of frames (goals ≥ 1 m only), sim_sanity `ok: false` only because the stage settled 1 s (6.5 cm/s) |
  | rollouts v2 (b17c896) | cu130 | 1151 s (1103 s) | 300/300; cameras on free cells, longest plannable path per rollout (robot 1.0–2.3 m per 5 s, ≈ 60 % frames moving), pushes visible (8–85 cm); but rollouts spawned in the **hallway** behind the doorway (x < −2 m, 1–10 % of the main room's Gaussian density) render blurred frames and the orbit (free-floor centroid, looking at 0.8 m) mostly showed floor + floaters |
  | smoke v15 (3830386) | **cu128** | 173 s | all six green on the *other* image of Kaggle's pool: cached wheel imports (`csrc=True`, first render 1.9 s, `ninja: no work to do`) → promoted as `world2-wheels` with `cu128/gsplat-*.whl` |
  | rollouts v3 (ed43a54) | cu130 | 1105 s (1049 s) | **partial 150/300**: both shards JIT-built gsplat at once in the same build dir and gsplat's `rmtree` killed shard 0 (`FileNotFoundError … py313_cu130/gsplat_cuda`); shard 1's 150 rollouts with the coverage mask look right (robot x ≥ −2.2 m, orbit frames the piano / sofa / door) |
  | rollouts v4 (b8eeece) | cu130 `[verify]` (log pull rate-limited, HTTP 429) | ≈ 1190 s (1074 s) | **300/300 `done`**, both shards exit 0; the nine pulled rollouts re-simulate bit-exactly, robot drives 1.4–2.4 m per 5 s (≈ 55 % of frames moving), pushes move objects 19–31 cm, every camera on covered free floor; six tiles in `docs/results/` |
  Fixes (8 commits on main, 48 CPU tests green): **compositor assets on the renderer device + vectorised
  seg one-hot** (the CPU-side concat / Python one-hot / H2D copies cost ≈ 0.8 s per frame at 600k
  Gaussians); **`n_gpus: auto` shards** across both T4s (one `world2.kaggle.stage --config-file` child per
  GPU, `CUDA_VISIBLE_DEVICES=i`, shared output folder and deadline; the parent builds gsplat once first
  and finishes what a dead shard leaves); **resume by seeding** finished `rollouts/rNNNNN` from any input
  root; **cameras on free floor cells** (0.15 m clearance grid; follow eye pulled toward the robot, orbit
  eye toward the free-floor centroid, orbit looks at 1.1 m from 1.5 m); **longest plannable path** among
  sampled start/goal pairs (the room has ≈ 5 m² of free floor at the robot's clearance in three pockets,
  so a distance threshold never held); **coverage mask** from splat density (`coverage_grid`: 0.2 m
  columns, 1 m box-smoothed, blocked below 10 % of the 90th percentile → 55 % of the grid incl. the
  hallway and the wall bands); sim_sanity in the stage settles 2 s (docs/03 gate); **bootstrap
  import-tests the gsplat wheel and files wheels per CUDA tag** (`wheels/cu128/…`; a stale wheel is
  uninstalled, PyPI JIT for that kernel, the smoke kernel builds the missing tag). Results page
  `docs/results/README.md` with six rgb | proxy | seg tiles under `docs/results/mipnerf360_room/`.
- **Gate (docs/03 M3):** determinism — the pulled `rollout.npz` of every inspected rollout matches a local
  CPU re-sim bit-exactly (max |Δpose| = 0); contacts — 0.1 mm penetration, 2.7 mm/s after a 2 s settle;
  render alignment — robot pixels in `depth.npz` are 0.1–0.2 m nearer than the robot centre (its front
  face), `seg.npz` silhouettes sit on the rgb objects; throughput — ≈ 0.12 s per frame per T4 for
  rgb+depth, seg (128-channel one-hot) and proxy at 256 × 192 with 580k background Gaussians, i.e. 300 × 60
  frames in ≈ 18 min on two T4s. Output ≈ 300 × (rgb.mp4 + proxy.mp4 ≈ 0.3 MB, depth.npz ≈ 1.5 MB fp16, seg.npz ≈ 0.3 MB) ≈ 0.7 GB `[estimate]`.
- **GPU:** v1 0.35 h + v2 0.32 h + smoke 0.05 h + v3 0.31 h + v4 0.33 h ≈ **1.4 GPU-h** today (≈ 3.5 h cumulative).
- **Next:** (1) `jepa_features` → `jepa_train` → `jepa_plan_eval` → `eval` on mipnerf360_room (the
  rollouts kernel v4 output is the input; `jepa_features` is still single-process); (2) a smoke run
  that lands on a cu130 image builds `wheels/cu130/gsplat-*.whl` (`make kaggle-smoke && make
  kaggle-promote-wheels`) — until then every cu130 kernel pays one 310 s JIT build; (3) garden.
- **Open threads:** which image a kernel gets (cu128 vs cu130) is luck; seg ids are SAM-2 fragments
  (noisy, over-segmented) and two of nine dynamic objects (sofa parts 11, 12) are wedged and never move
  when pushed; orbit views still contain floaters where the capture looked at the room centre; the
  `first` camera ignores `fov_x_deg` (80° built in); the Kaggle CLI rate-limits `kernels output`
  (HTTP 429) after a few calls — pulls need retries with ≥ 60 s pauses; `jepa_features` reads
  `rollouts/*/rgb.mp4` so the 300-rollout output (several GB) must stay a kernel output, not be promoted.

## 2026-11-04 (later) — Proxy stage on mipnerf360_room: M2 gate passed on kernel v2 (67 boxes, median IoU 0.53, settles)
- **Done:** two proxy kernels (T4) plus three offline CPU re-runs on the pulled outputs (the stage reuses
  `masks.npz`, so everything after SAM 2 iterates locally in ≈ 6 min).
  | kernel | wall | views | result |
  |---|---|---|---|
  | proxy v1 (20a0aaf) | 763 s (stage 722 s: SAM 2 150 s at 1.9 s/view, lift 19 s, refine 201 s, gsplat JIT **309 s**) | 80/311 | 94 boxes in a 17 m × 8 m "room" (cloud reaches through the doorway; COLMAP units), median IoU 0.52, **sim_sanity failed** (floating SAM parts fell, 15 m/s) |
  | proxy v2 (48c3ef8) | 883 s (stage 832 s: SAM 2 228 s, lift 45 s, refine 195 s, gsplat JIT **332 s**) | 120/311 | **67 objects** (9 dynamic, 19 absorbed), room 8.4 m × 4.4 m × 2.6 m at metric scale 0.444, mean IoU 0.29 → 0.51, **median 0.53** (37/67 ≥ 0.5), **sim_sanity ok** (0.1 mm penetration, 3 mm/s after 2 s), `complete` |
  Objects are unlabelled (`object_<id>`, SAM 2 has no names) with size priors: the largest are the
  sofa back (2.9 × 0.3 × 1.1 m), curtains/speaker stand/TV wall as 2.4–2.9 m tall boxes, the armchair,
  footstool, coffee table, subwoofer; median object extent 0.5 m; 10 boxes < 0.3 m. Proxy renders
  (distinct colour per id) put every box where the photo has the object, coarse and over-fragmented.
  Fixes (7 commits on main, 45 CPU tests green): view subsampling `max_views` (120); sparse-matrix
  lifting (segment co-occurrence `MᵀM`, votes `M·S`; the Python loops were O(views²) per Gaussian);
  refiner caps (16 largest masks, 400 Powell evals); floor RANSAC with local hypotheses, heights along
  the camera-up hint, "lowest well-supported plane with all cameras above"; **metric scale from the
  camera-height prior** (`metric_scale: camera_height`, 1.5 m → 0.444 on this scene; similarity-aware
  `GaussianSet.transformed` / `Camera.transformed`); **room layout** from the largest floor patch
  (density-relative cells), outermost strong vertical plane per side, ceiling peak or 2.6 m default;
  `prune_objects` (outside / tiny / wall-like / wall-hugging / absorbed ≥ 70 % into a bigger box) and
  `settle_mobility` (rest on floor, snap onto support, else fixed; deep overlaps and slabs < 10 cm
  fixed); sim_sanity settles 2 s and tolerates 2 cm soft-contact penetration (docs/03 M3 row).
  Wheel cache: `wheel_cache: ok` (SAM-2 from `world2-wheels`) in both kernels. gsplat JIT cache:
  rebuilt in both kernels despite the restore; a local ninja experiment showed the old restamp broke
  ninja's deps check ("stored deps info out of date"); stamping outputs from `.ninja_log` and ageing
  the sources passed locally but v2 still rebuilt (reason unknown: the kernel log has no ninja output).
  Fix: the smoke kernel builds a **binary gsplat wheel** (`gsplat.csrc` compiled, no JIT) and
  `restore_jit_cache` logs `ninja -n -d explain`. Smoke v12 (514 s, all green): wheel built in 363 s
  (`gsplat-1.5.3-cp313-cp313-linux_x86_64.whl`), and the restored cache was accepted there
  (`ninja: no work to do`, first render 11 s) — so the proxy-kernel rebuilds have a cause the smoke
  path does not share (open, moot with the wheel). Wheels promoted to `world2-wheels`. Smoke v13
  (152 s) still took gsplat from PyPI: `pip --no-index` failed on the `jaxtyping` dependency; fixed
  (PyPI enabled for dependencies, pinned to the wheel's version). **Smoke v14 (146 s): `gsplat:
  ok(wheel, csrc=True)`, first render 1.2 s, no CUDA build** — every later GPU kernel skips the JIT.
- **GPU:** proxy v1 763 s + v2 883 s + smoke v12 514 s + v13 152 s + v14 146 s ≈ **0.7 GPU-h** today
  (≈ 2.2 h cumulative).
- **Next:** (1) `rollouts` → `jepa_features` → `jepa_train` → `jepa_plan_eval` → `eval` on mipnerf360_room
  (the program has 9 dynamic objects; the robot starts at the origin if free);
  (2) `fetch_data` + `capture` + `recon` + `proxy` for `mipnerf360_garden` (outdoor: no walls, the
  floor-based room layout will need `align`/`room` overrides).
- **Open threads:** the room's −x side still reaches the hallway wall (−5.6 m; the doorway floor
  strip connects the patches at low density, and "outermost strong plane" prefers the far wall);
  no ceiling is visible in hand-held captures (2.6 m default); the metric scale rests on the 1.5 m
  camera-height prior `[estimate]`; median mask IoU is just above the 0.5 gate and the largest boxes
  (sofa 0.30, TV wall 0.46) are the worst; SAM 2 fragments one object into several boxes (19 absorbed,
  more remain) and finds no labels — a VLM/CLIP naming pass is the obvious next step for classes;
  `Camera.up` averaging as the floor-normal hint is only valid for roughly level captures.

## 2026-11-04 — First real Kaggle stages: fetch_models, fetch_data, capture, recon (room PSNR 31.9)
- **Done:** chain run from the dev env with Kaggle CLI 2.2.5 (`uv sync --extra kaggle`).
  `world2-src` versioned four times (15f9f00 → 5f3f906 → 8794680 → wheel-cache fix).
  | stage / kernel | wall | result |
  |---|---|---|
  | `fetch_models` v2 (CPU) | 65 s | HF snapshots in the Hub cache layout; the pulled output had no weight blobs (the new huggingface_hub layout links per-model blobs to a shared store and the kernel-output download drops the links; 4.8 GB `original/model.pth` downloaded for nothing) |
  | `fetch_models` v3 (CPU) | 50 s | plain-file snapshots: SAM 2.1-small 0.37 GB, V-JEPA 2 ViT-L 1.30 GB, menagerie `unitree_go2` → **`shengruan/world2-models`** (1.6 GB, replaces a 6.3 GB broken version) |
  | `fetch_data` v1 (CPU) | 108 s | 360_v2.zip 11.6 GB at ≈ 170 MB/s; `room` 311 frames at images_4 (779×519), 311/311 registered, 112 627 points → **`shengruan/world2-data`** (113 MB) |
  | `capture` v1 (CPU) | 42 s | copies the fetch_data kernel output; kernel outputs mount at `/kaggle/input/notebooks/<user>/<slug>/` (resolved `[verify]`) |
  | `recon` v1 (T4) | 984 s | gsplat 1.5.3 MCMC, 7 000 steps, 112 627 → 600 000 Gaussians, ≈ 0.07 s/step; **PSNR 31.87 / SSIM 0.937** on 8 held-out views (28.7–33.7 dB per view); `complete: true`, first try |
  | `smoke` v11 (T4) | 730 s | all six checks green; gsplat **7.7 ms per 640×480 forward** (91 604 Gaussians), first render 304 s (the old cache had no `.o`: rebuilt as expected), V-JEPA 2 1.43 s/clip, SAM 2 5.7 s/image, pycolmap 20/20; `wheels/` now holds 29 `.o` + `.so` (48 MB) → **`world2-wheels`** re-promoted. Wheel-cache install still failed: SAM-2 was found but `--no-index` blocked its `hydra-core` dependency → fixed (PyPI stays enabled for that step), unverified on GPU |
  Fixes (3 commits on main, 40 CPU tests green): `snapshot_models` writes `hf/<org>/<name>/` as real
  files and skips `original/*`; `paths.resolve_model` + `WORLD2_MODELS_DIR` route V-JEPA 2
  (`from_pretrained(folder)`) and SAM 2 (`build_sam2` on the `.pt`) to the mounted dataset;
  `kaggle_env` only sets `HF_HOME`/`TORCH_HOME` when such a cache exists on the read-only mount;
  recon's optimizer step now precedes the MCMC post-backward hook (gsplat's reference order) and the
  background is composited outside gsplat; the wheel cache installs `SAM-2` (not `sam2`, which fell
  back to a 2-min git build); the gsplat JIT cache keeps its `.o` objects and is restored after the
  installs with fresh mtimes (recon v1 recompiled gsplat for 309 s although the `.so` was restored).
  GPU used today: recon 0.27 h + smoke 0.20 h ≈ **0.5 GPU-h** (≈ 1.5 h cumulative this week).
- **Next:** (1) `make kaggle-push STAGE=proxy SCENE=mipnerf360_room TIMEOUT=7200` (SAM 2.1 from
  `world2-models`, first real-scene segmentation; expect to tune `min_area_frac` / lifting on 311
  views); (2) `rollouts` → `jepa_features` → `jepa_train` → `jepa_plan_eval` → `eval`;
  (3) `fetch_data` + `capture` + `recon` for `mipnerf360_garden`; (4) `uv run world2 report` into
  `docs/results/mipnerf360_room.md` once eval exists.
- **Open threads:** the JIT-cache restore (`.o` + fresh mtimes) and the `SAM-2` wheel install are only
  verified by the next GPU kernel: expect `jit_cache: restored 1 .so, 29 .o`, `wheel_cache: ok` and no
  "CUDA extension has been set up" line in its log; recon's first 100 steps include image loading from the mount (≈ 18 s) — fine;
  `max_image_side` in `ReconConfig` is not applied by `ColmapDataset` (irrelevant at 779 px, matters
  for `garden` images_4 at 1297 px); LPIPS weights are not cached in `world2-models` (`lpips: false`
  in recon); `world2-models` has two identical versions (duplicate upload). Proxy / rollouts / JEPA
  GPU paths remain `[verify]`.

## 2026-11-03 (later) — Smoke v10 all green; wheels + gsplat JIT cache promoted
- **Done:** one more round approved by the orchestrating session. Smoke kernel v10 (source at 373b9df)
  passed all six checks: mp4 0.41 s · mujoco_egl 1.07 s · gsplat 325 s (315 s JIT build; 91 604
  Gaussians fwd+bwd at 640×480, peak 0.06 GB) · vjepa2 16.3 s, 1.35 s per 16-frame clip, peak 1.98 GB ·
  sam2 5.6 s/image, peak 2.03 GB · pycolmap 28.1 s, 20/20 images registered, 1 058 points. Stage 402 s,
  kernel 632 s. `make kaggle-promote-wheels` → `shengruan/world2-wheels` now has `sam_2`, `lpips`,
  `einops` wheels and `torch_extensions/py313_cu128/gsplat_cuda/gsplat_cuda.so` (23 MB). Smoke now
  mounts `world2-wheels` and times the first (JIT) render separately from the per-frame forward.
- **Next:** (1) optional smoke v11 to confirm the JIT cache restores and read the real gsplat
  per-frame time; (2) `make kaggle-push STAGE=fetch_models SCENE=simroom TIMEOUT=7200 &&
  make kaggle-promote-models`; (3) `fetch_data` for `mipnerf360_room` → promote → recon.
- **Open threads:** kernel-output mount path for `kernel_sources` still `[verify]`; gsplat per-frame
  speed unknown (the 39.5 s "fwd" in v10 was the JIT amortised over 8 renders); SAM 2 found only 2
  segments on the synthetic probe image (expected for a flat image; real-scene recall untested).
  Kaggle budget used today: ~0.6 GPU-h over four smoke kernels.

## 2026-11-03 — First Kaggle T4 smoke runs (v7–v9): 4/6 checks green, gsplat fix pending re-run
- **Done:** Kaggle CLI 2.2.5 works from the dev env (token + `www.kaggle.com` allowed). `make kaggle-src`
  versions `shengruan/world2-src` and now waits for `ready`. Three smoke kernels:
  v7 found no source (Kaggle mounts datasets at `/kaggle/input/datasets/<user>/<slug>/`, not
  `/kaggle/input/<slug>/`); v8 found it but `install_gpu_stack` got a `str` for a `Path`; v9 ran the
  whole stage in 616 s: **mp4 ok, mujoco_egl ok, vjepa2 ok** (latents `[1, 8, 16, 1024]`, 1.46 s per
  16-frame clip, peak 2.0 GB), **sam2 ok** (5.8 s/image at 640×480, peak 2.0 GB), **gsplat failed**
  (gsplat 1.5.3 asserts on `backgrounds` with `packed=True`; its JIT build took 308 s), **pycolmap
  failed** only because its images are rendered with gsplat. Image: Python 3.13.15, torch 2.11.0+cu128,
  driver 580 / CUDA 13.0, 2× T4 15 GB, transformers 5.16.1, mujoco 3.17.0, pycolmap 4.2.1, gsplat 1.5.3.
  Fixes committed (3 commits on main): mount discovery (`paths.kaggle_mounts/kaggle_mount`, used by
  `find_input`, `kaggle_env`, `install_gpu_stack`), robust source lookup + clear failure in `run.py`,
  source extracted to `/kaggle/tmp` (not output), per-stage `margin_s` (smoke 120 s), `SMOKE_TIMEOUT=1800`,
  gsplat background composited in `GsplatRenderer` instead of `backgrounds=`, gsplat JIT build
  saved/restored through the `world2-wheels` dataset, version reporting for sam2/lpips.
  `make kaggle-promote-wheels` uploaded `sam_2`, `lpips`, `einops` wheels to `shengruan/world2-wheels`.
  Docs 02 + runbook updated; 39 CPU tests green.
- **Next:**
  1. `make kaggle-src && make kaggle-smoke` once more (kernel v10) to confirm gsplat + pycolmap go
     green and that the JIT cache lands in `wheels/torch_extensions/`; then `make kaggle-promote-wheels`
     again so later kernels skip the 5-min gsplat build.
  2. `fetch_models` (CPU) → promote; `fetch_data` for `mipnerf360_room` → promote; then recon.
- **Open threads:** kernel-output mount path (`kernel_sources`) still `[verify]` — `find_input` walks
  three levels so either layout works. SIFT on flat-coloured SimRoom renders may register few images
  (the pycolmap check has never run to completion). gsplat 1.5.3 on torch 2.11 is JIT-only (PyPI
  sdist); sam2 from git builds in ~110 s. Kaggle budget used: ~0.4 GPU-h.

## 2026-11-02 — M0–M4 code on CPU; Kaggle kernels generated (no GPU run yet)
- **Done:** Research memo on Mundo (`docs/00`), architecture/data contracts (`docs/01`), Kaggle
  orchestration (`docs/02`), eval plan (`docs/03`), roadmap/risks (`docs/04`), runbook, ADR-001..007.
  Package `world2`: common (OpenCV cameras, wxyz SE3, atomic IO, TimeBudget), capture (ingest,
  pycolmap wrapper, synthetic SimRoom), recon (GaussianSet .pt/.ply, CPU fit + gsplat MCMC trainer,
  NVS metrics), proxy (SAM2/synthetic segmenters, z-buffer mask lifting with co-occurrence merging
  and bounded label growth, floor/room estimation, cluster-filtered yaw boxes with class priors,
  scene_program.json v1 + Mundo geometry export, MJCF compiler, mask-IoU GeometricRefiner), sim
  (MuJoCo World with mocap diff-drive robot, occupancy + A*, action timeline, camera paths, rollout
  recorder), render (exact CPU EWA splatter + gsplat backend, mesh→Gaussians, one-call compositor →
  rgb/depth/proxy/seg), jepa (HF V-JEPA 2 wrapper + TinyEncoder, latent windows, block-causal
  action-conditioned predictor, CEM planner, energy critic), eval (3D box IoU matching, sim sanity,
  horizon curves, critic AUROC, closed-loop planning success, report), stages + typer CLI, Kaggle
  stage runner / artifacts / bootstrap / smoke probe / data fetcher / refiner probe / push CLI and
  43 generated kernels. 36 CPU tests; ruff + mypy clean; `make e2e-cpu` runs the whole pipeline on
  SimRoom in ~3 min (recon PSNR 44.5 from GT init, 7 objects found with 4/8 at IoU ≥ 0.5, 4 rollouts,
  tiny predictor + planner + critic exercised end to end).
- **Decisions:** ADR-001..007 (explicit state + MuJoCo; splat compositor renderer, refiner gated;
  JEPA predictor on self-generated rollouts; CPU-testable backend protocols; Kaggle stage kernels
  with a source dataset; COLMAP first; Mundo-compatible proxy schema + quantitative refinement).
- **Next:**
  1. User: Kaggle token as environment secret (`KAGGLE_API_TOKEN` or `KAGGLE_USERNAME`+`KAGGLE_KEY`),
     allow `www.kaggle.com` in the dev network policy, confirm `user:` in `configs/kaggle/kaggle.yaml`.
  2. `make kaggle-src && make kaggle-smoke` → fix whatever the smoke report flags (gsplat/torch
     combo, SAM2 id, V-JEPA token shapes, pycolmap options, MuJoCo EGL) → promote wheels/models.
  3. `fetch_data` for `mipnerf360_room`/`garden` → capture → recon → proxy → rollouts → jepa_* → eval.
  4. Refiner probe only after M1–M4 pass their gates.
- **Open threads:** every GPU path is written against documented APIs but unexecuted `[verify]`
  (gsplat MCMC strategy call signature, `facebook/sam2.1-hiera-small` id, V-JEPA 2 HF feature
  layout, pycolmap 4.x `FeatureExtractionOptions`, menagerie `Robot.path()`/MjSpec attach, Kaggle
  `machine_shape` field, Mip-NeRF 360 mirror URL). Proxy recall on small objects at coarse spacing
  is low (bin/box missed in SimRoom at 0.2 m); real scenes use ~0.03 m spacing. Planning success on
  the tiny CPU run is 0 (150 training steps) — only the GPU run is meaningful. CI on GitHub not yet
  observed. The `fetch_data` stage needs ~13 GB scratch for the Mip-NeRF 360 archive `[verify
  /kaggle/tmp]`.

## 2026-11-02 (later) — Kaggle username set to shengruan
- **Done:** `configs/kaggle/kaggle.yaml` now says `user: shengruan`; all 43 kernels re-rendered so
  kernel ids, `kernel_sources` and `dataset_sources` use `shengruan/...` (the GitHub owner stays
  `shengvic`). CI run 4 was green on 3.11 and 3.13.
- **Next:** user adds the Kaggle token as an environment secret and allows `www.kaggle.com` (+
  `storage.googleapis.com`); then `make kaggle-src && make kaggle-smoke`.
- **Open threads:** unchanged (GPU paths `[verify]`).

## 2026-11-09 — Dependencies installed; CPU validation and reference-pose checks executed
- **Done:** Continued authorized step 1 after the user installed 54 packages. Added executed A* with
  equal frame budgets, per-frame CEM goal scoring, CPU reconstruction state/metadata preservation,
  synthetic recovery settings and optional masked naming. Preserved the existing AGENTS.md.
- **Validation:** `out/validation/full-check-final.log`: Ruff, mypy, 129 passed / 1 GPU deselected;
  one existing undefined-AUROC warning on a tiny fixture. Full fresh e2e in
  `out/validation/e2e-audited/` records source identity
  `9b7b60364150440fb60ba530627e389aab4ab7c2+worktree.754ab8c5d3ed0519`.
  Proxy recovery 7/8 (87.5%); A* 1/2 vs tiny CEM 0/2. CPU resume regression passes.
  COLMAP independently estimates all 52 textured ray-box reference views: median 0.98 mm / 0.017°.
  Combined camera/object acceptance JSON passes. Coarse splat registration fails and the preliminary
  exact-surface depth comparison is 0.181 m, above 0.02 m. GPU resume remains untested.
- **Review:** Reviewer caught goal crossings within a tubelet; fixed and regression-tested. Follow-up
  review found no important issues in scoring, naming, CPU resume or refinement-limit changes.
- **Next:** Run `zsh out/validation/launch_clean_training.sh` from a network-enabled terminal. It verifies
  the prepared source archive, creates private dataset `shengruan/world2-validation-src-20261109`, waits
  for version 1 and starts fresh T4 kernel `world2-jepa-train-mipnerf360-room-clean-20261109`. Source upload
  failed here on api.kaggle.com DNS, so no GPU job was launched. Then pull/evaluate that checkpoint and
  close dense render/GPU gates before steps 2–5. See docs/runbooks/validation-first.md.
- **Open threads:** Actual phone capture path still required for step 4. Real masked CLIP naming, garden
  re-localisation, edit demo and viewer remain queued. No commits, pushes or deployments. The slow
  high-resolution CPU-splat diagnostic was stopped and replaced by the documented ray-box reference;
  no background task needs monitoring from this session.

## 2026-11-10 — Retried clean GPU launch at user request
- Ran `zsh out/validation/launch_clean_training.sh`. Source archive verification passed.
- Kaggle authentication failed resolving `api.kaggle.com`; script exited 1 before dataset upload or kernel push.
- No training job was started. The prepared launch script requires a terminal with network access.

## 2026-11-10 — Clean room training confirmed running
- User ran the prepared launch script locally. Kaggle status now reports
  `shengruan/world2-jepa-train-mipnerf360-room-clean-20261109` as `RUNNING`.
- Prepared metadata pins validation source dataset version 1, uses T4 and mounts room rollouts/features
  `-v6`, with no old predictor input. Runtime metrics and checkpoint provenance are not yet inspected.
- Next: when complete, retrieve output, verify disjoint rollout identities and checkpoint normalization,
  then run held-out metrics and executed-A* planning ablations. Do not count a running job as validation passed.

## 2026-11-10 — Clean room kernel complete; artifact retrieval blocked
- Live Kaggle status reports `world2-jepa-train-mipnerf360-room-clean-20261109` COMPLETE.
- Output listing includes manifest.json, metrics.json, predictor.pt and state.json. Contents have not
  been inspected, so training-step completion, split provenance and quality gates remain unverified.
- `kaggle kernels output ... -p out/validation/clean-room-training` failed on api.kaggle.com DNS in this
  session. Next: download from a network-enabled terminal, then inspect checkpoint and held-out metrics.

## 2026-11-10 — Downloaded clean predictor inspected; evaluation prepared
- Confirmed active repository is World2 via cwd, Git root and README before writing. User supplied the
  downloaded training output under out/validation/clean-room-training/.
- Checkpoint, state and metrics agree on 16,000 completed steps. Model loads with finite weights;
  normalization is finite/positive and marked training_frames. Checkpoint/metrics provenance agrees:
  270 training and 30 validation rollouts, zero overlap, source identity ending worktree.754ab8c5d3ed0519.
- Reported held-out metrics: h4 error .579963 vs copy-last .892426 (35.01% improvement, ≥30% gate passes);
  h6 position .065208 m (<.30 m gate passes), heading 2.036°; offline blocked AUROC .961420 (≥.80 passes),
  precision .7811 / recall .7161. Training stage 4,189.6 s. No critic/planning results yet.
- Saved checkpoint consistency audit to out/validation/clean-room-checkpoint-audit.json. Checkpoint SHA-256:
  1bbad21fd3a0a9dd9edd998cfcb088befb66555da37295b83bfe4c682ccf6306. Upstream feature hash was not recomputed
  locally (features not downloaded); the evaluation stage will verify against mounted features.
- Prepared clean jepa_plan_eval kernel mounting validation source version 1, this predictor, proxy and
  room rollouts/features -v6. Original 20-goal protocol and ablations retained. Direct push failed on
  api.kaggle.com DNS. No evaluation job launched. Next command in network-enabled terminal:
  zsh out/validation/launch_clean_evaluation.sh
- Step 1 remains open for planning/critic and dense rendering/GPU resume evidence. No commits or pushes to Git.

## 2026-11-11 — Investigating evaluation SaveKernel HTTP 400
- User's local launch reached Kaggle but SaveKernel returned HTTP 400; no evaluation run confirmed.
- Active repository verified as World2. Compared evaluation metadata against successful training;
  inspected installed Kaggle 2.2.4 client and official kernel metadata documentation. Proxy and clean
  predictor upstream kernels both remain accessible and COMPLETE. The 52-character evaluation name
  is a hypothesis only; no confirmed kernel-name limit or server rejection reason was available.
- Installed CLI catches HTTPError and prints only its generic text. Updated local audit launcher to
  invoke the same installed Kaggle SDK with a safe response-message handler, without verbose request
  logging. It also fails on structured push errors or omitted required inputs. Metadata is unchanged.
- Diagnostic helper lives at out/validation/push_clean_evaluation.py; shell syntax, structured-message
  extraction and credential redaction checks pass. Next user retry of the same launch command will
  print/save server validation messages in out/validation/evaluation-submit-error.json.

## 2026-11-11 — Confirmed and corrected evaluation title limit
- Kaggle's detailed response confirmed HTTP 400 / INVALID_ARGUMENT: "The title cannot exceed 50 characters."
  The previous evaluation title had 52 characters; this was a generated-launcher error, not a model failure.
- Prepared `world2-jepa-plan-eval-mipnerf360-room-clean-1111` (48 characters), updating title/ID,
  launcher and diagnostic helper together. Compared the old/new generated files: execution code and
  all upstream/source/GPU settings are identical. No new source dataset or retraining is required.
- Added a local render_kernel length guard before output writes. Regression reproduced the missing
  rejection; boundary coverage accepts exactly 50 characters. Launcher also checks title/ID agreement.
- Corrected launcher was attempted here; Kaggle authentication still fails on session DNS. No new
  evaluation job confirmed. Same user command: zsh out/validation/launch_clean_evaluation.sh.
- Final verification: make check passed Ruff, formatting, mypy and 131 CPU tests (one GPU test
  deselected; existing empty-AUROC fixture warning). Log: out/validation/title-limit-check.log.

## 2026-11-11 — Corrected clean evaluation accepted and running
- User's local launch successfully pushed version 1 of
  shengruan/world2-jepa-plan-eval-mipnerf360-room-clean-1111.
- Independently queried Kaggle; status is RUNNING. The title-length fix resolved submission rejection.
- Next: once complete, retrieve metrics/manifest/log, verify input fingerprint and independent holdout,
  inspect 20-goal planning results, executed A*, ablations and critic AUROC. Results remain pending;
  step 1 is not complete. Do not push a duplicate evaluation.

## 2026-11-11 — Clean evaluation kernel complete; results pending retrieval
- Live Kaggle status: shengruan/world2-jepa-plan-eval-mipnerf360-room-clean-1111 is COMPLETE.
- Output listing contains manifest.json and metrics.json. No quality or planning gate is inferred
  from kernel completion alone; contents remain uninspected.
- Download attempt to out/validation/clean-room-evaluation failed resolving api.kaggle.com.
  Next: user downloads the output locally, then inspect provenance, executed A*, ablations and critic.

## 2026-11-11 — Clean evaluation artifacts audited
- Verified active World2 repository against README and read contributor/project instructions; AGENTS.md unchanged.
- User downloaded clean evaluation v1 metrics, manifest and log. Manifest matches frozen training source;
  GPU reports feature-content provenance verified and independent rollout validation (30 rollouts / 630 windows).
- Reconciled all four protocols against per-goal records: main 20/20, no-reloc 19/20, head 20/20, GT 20/20;
  executed true-pose A* 16/20 each, failed goals 2/3/4/15. Identical goals and 80-frame baseline budget verified.
- Independent prediction improvement 35.01%, h6 position 0.0652 m and offline blocked AUROC 0.9614 reproduced.
  Closed-loop blocked AUROC 0.4652, recall zero (5/278 positives); all ablations also have zero recall.
- Critic mean 0.8833, wrong actions 0.6511, shuffle/reverse near 0.999. Frozen source confirms sampling first
  200 clips includes training rollouts: validation_independent does not certify critic independence.
- Saved out/validation/clean-room-evaluation-audit.json with artifact hashes and consistency checks.
  Updated evaluation plan, roadmap, implementation checklist and validation runbook. No source changes.
- Stage time 2220.2 s; log stage exit 2305 s. Training + eval stage time about 1.78 T4-session hours;
  this is measured runtime, not GPU billing. No tests rerun for artifact/docs-only changes.
- Step 1 remains open: dense splat alignment, GPU interruption/resume, throughput and independent critic.
  Step 2 remains queued for masked naming, blocked-head diagnosis, garden re-localisation. No Git commit/push.

## 2026-11-11 — Remaining validation implemented and packaged; GPU upload blocked
- Continued authorized Step 1 in confirmed World2 feature branch. Preserved AGENTS.md and earlier artifacts.
- Added checkpoint-provenance critic sampling: only recorded validation rollouts, filtering before the clip cap,
  rejecting missing/overlapping trajectories, mismatched contents or non-training normalization. Legacy scores
  explicitly lack independence. Planning evaluation now supplies provenance for clean rollout-trained models.
- GPU trainer persists Adam, LR schedule, strategy and NumPy/CPU/CUDA RNG. Legacy or changed-config training
  resumes fail explicitly; completed reruns retain their step count. Added actual SIGKILL subprocess audit,
  with unchanged schedule and full/resumed held-out PSNR comparison (CPU protocol passes; CUDA pending).
- Independent box-surface depth/ID reference includes floor/walls/moved boxes and penalizes missing depth.
  Prepared density sweep 0.20/0.08/0.03 m, accepting depth only at predefined 0.03 m; silhouettes await review.
- New tests observed failing before implementation, then green. Fresh review found bootstrap time missing from
  throughput gate; fixed kernel-T0 budget/report and added regression for 3h58 work + 8min bootstrap.
- make check passes Ruff/format/mypy and 145 CPU tests, one GPU deselected, no warnings; log
  out/validation/remaining-checks-final.log. Full CPU e2e completes (e2e-remaining.log); synthetic recovery 7/8,
  tiny planner 0/2 remains a smoke diagnostic, not a model-quality gate pass. Critic sampling is independent.
- E2E raw manifests use base HEAD; SOURCE_IDENTITY.json sidecar records the tested uncommitted snapshot.
- Frozen source 9b7b60364150440fb60ba530627e389aab4ab7c2+worktree.7365454bcaf0e8f6 contains 151 source/config/test/payload files. Archive hashes, compiled
  Python, <=50-character titles and pinned metadata verified. Private dataset world2-validation-src-20261111/1;
  prepared kernels world2-validation-room-1111 and world2-throughput-room-1111. No source retraining requested.
- Launch attempt failed at Kaggle authentication DNS for api.kaggle.com, before upload; neither new kernel launched.
  User command: zsh out/validation/launch_remaining_validation.sh. After results inspection, throughput launcher
  accepts the argument throughput (fresh 1000×64, includes bootstrap in four-hour session budget).
- Updated runbook, roadmap, plan, current memory and ADR-018. No Git commit/push. Step 1 remains open for real GPU
  evidence and silhouette review; later roadmap steps remain queued. No acceptance threshold weakened.

## 2026-11-11 — GPU audit measured: critic passes, alignment/resume fail
- Inspected user-downloaded world2-validation-room-1111 v1 outputs. Source identity matches
  worktree.7365454bcaf0e8f6. Verified exact 30 held-out critic names against predictor provenance;
  all disjoint from training. Independent mean AUROC 0.857778 passes; wrong actions 0.584444 remains weak.
- Dense 0.03 m spacing: only 8/20 views have median depth error <0.02 m (range 0.010989–0.023625 m).
  Depth coverage and proxy/seg pixel agreement are 1.0 throughout. Original RGB and moved proxy previews
  inspected. Sampling errors decrease across 0.20/0.08/0.03 m; no production alignment pass claimed.
- Full/resumed/completed-noop each finish at 7,000 steps; all six Adam steps and scheduler epochs match.
  Full PSNR32.023209 vs resumed31.869753: delta0.153456 dB fails the unchanged0.1 dB gate.
  Full/interrupted logs already differ at step100 (.1214 vs .1215 loss), before the2,000-step kill.
  CUDA/run variability is a hypothesis; this comparison cannot isolate checkpoint restore as sole cause.
- Saved remaining-gpu-audit.json with source/metric hash, holdout verification and checkpoint summaries.
  Updated runbook, roadmap, evaluation plan, checklist and CLAUDE current phase. Throughput stays queued.
- Prepared diagnostic-only world2-validation-diagnose-room-1111 using the existing pinned source dataset
  and hashed embedded payload. It retains the continuous run's exact2,000-step checkpoint, continues it
  to7,000, then compares two restarts from byte-identical copies, checking state immediately after restore.
  Also measures0.015 m sampling on the same20 views. Original failed gates/defaults remain unchanged.
- Shared-prefix CPU subprocess smoke initially exposed a missing CUDA-only state-report file; CPU mode
  now explicitly reports that comparison unmeasured. Three CPU runs then match PSNR exactly; embedded
  payload/source checks and shell syntax pass. Production src/tests unchanged, so full suite not rerun.
- Diagnostic submission attempt failed at api.kaggle.com DNS before push; no diagnostic kernel launched.
  User command: zsh out/validation/launch_gpu_diagnostics.sh. No new source dataset upload needed.
- Step1 remains open. No Git commit/push; no acceptance thresholds weakened or historical metrics changed.

## 2026-11-12 — Shared-checkpoint diagnostic verified; depth smoothing isolated on CPU
- Confirmed World2 cwd/README and project context before updates. User downloaded diagnostic v1.
- Verified payload/source hashes, actual shared-prefix checkpoint SHA-256, restart receipts, identical
  eval cameras/configs and 7,000-step counts. Restore reports are exact before both continuations.
  Full/restart-A/restart-B PSNR:31.9386/31.9494/32.0133 dB; differences0.0108/0.0746 dB, within0.1.
  This supports variability in the earlier independent-prefix result; historical0.1535 failure preserved.
- Finer0.015 m spacing improves depth pass views to16/20; original corner00/01/02 and moved corner00
  still fail, maxima0.02167 m. Saved gpu-diagnostic-audit.json with verification and failed-view details.
- Official gsplat1.5.3 source confirms default eps2d0.3 and +0.5 pixel-center rasterization (same as reference).
  CPU slanted-plane experiment reproduces front-biased depth: spacing0.015/eps0.3 error0.03188 m,
  eps0.05 error0.01307 m; alpha min>0.995. Density alone is insufficient; GPU confirmation still required.
- Prepared world2-depth-filter-room-1112, using the same pinned source with hashed embedded payload,
  no input data/training. Paired0.3/0.05 smoothing and0.03/0.015 spacing on same20 views; saves raw depth,
  reference/seg arrays, corner previews and RGB change. Production defaults and thresholds untouched.
- Launcher syntax, payload hashes/compilation and CPU diagnostic verified. Submission failed during
  authentication on api.kaggle.com DNS; no new job launched. User command: zsh out/validation/launch_depth_filter.sh.
- Updated current docs/checklist/runbook and memory. No production src/tests changed; previous145-test
  result remains the latest suite run. No Git commit/push. Step1 open; throughput and steps2–5 queued.


## 2026-11-12 — Depth-filter GPU pass verified and renderer option integrated
- Inspected downloaded world2-depth-filter-room-1112 v1. Verified source/payload identity and
  independently recomputed all 80 saved case/view depth metrics. At 0.03 m / eps2d=0.05,
  all20 views pass unchanged2 cm gate (worst median1.7452 cm), coverage/proxy-seg agreement1.0.
  Finer0.015 m /0.05 also passes20/20 (worst1.0020 cm). Original default failures retained.
- Inspected original corner00 baseline/candidate RGB and moved corner00 proxy. Maximum per-frame
  RGB MAE at0.03 m is0.00139. No blanket real-scene appearance claim.
- Added explicit eps2d constructors/factory and renderer_eps2d stage configuration, default0.3
  preserved. Eight new tests failed before implementation; focused14 then passed. Full make check
  passes Ruff/format/mypy and153 CPU tests (one GPU deselected); full CPU e2e exits0.
  Logs: smoothing-full-check.log, e2e-smoothing.log. GPU trial used a frozen-source override;
  newly integrated API has CPU/adapter validation, not a fresh CUDA rerun.
- Fresh narrow smoothing review approved without findings. Updated runbook, eval plan, roadmap,
  task ledger, CLAUDE and ADR-019; AGENTS unchanged. No Git commit/push.
- Throughput launcher verified pinned archive and existing upload identity, but dataset readiness
  polling returned no status. Direct status command confirms api.kaggle.com DNS failure.
  Interrupted launcher (exit130) before submission; no throughput receipt created.
  Next local command: zsh out/validation/launch_remaining_validation.sh throughput.
- Step1 remains open for throughput; controlled shared-prefix resume passes but earlier independent
  comparison failure remains historical. Approved steps2–5 remain queued.


## 2026-11-12 — Throughput verified; validation measurements complete
- User downloaded throughput-audit.json and kernel log after CLI listing hit HTTP429.
  Page size200 resolved retrieval. No repeat GPU job or source changes.
- Verified audit equals logged report after JSON key normalization, stage metrics match,
  manifest source matches frozen archive, all archive hashes match, both workers exit0.
- Completed1,000 rollouts ×64 rendered frames; bootstrap60.460 s, workload2796.376 s,
  measured session2856.836 s (47.61 min), two TeslaT4s,1.587 allocated GPU-hours. Gate passes.
  Verification/hashes saved out/validation/throughput-verification.json. Remote audit counts
  render metadata; individual media not downloaded/decoded locally. Platform publication
  and later notebook HTML conversion are outside the measured workload interval.
- Updated runbook, eval plan, roadmap, CLAUDE and checklist. Documentation-only turn;
  no production code/test edits, no full suite rerun; latest prior suite153 passed.
- Planned Step1 measurements complete with explicit limits: controlled shared-prefix resume
  and opt-in dense synthetic depth pass; original failed configurations remain historical.
  Next approved Step2: masked naming, closed-loop blocked-head diagnosis, garden re-localisation.
  Phone input still needed for Step4. No Git commit/push; AGENTS unchanged.


## 2026-11-12 — Step 2 diagnostic reporting and paired experiments prepared
- Confirmed World2 cwd/README, feature branch codex/new-approach and existing uncommitted work.
  Continued the approved incremental plan; AGENTS and historical GPU results unchanged.
- Audited saved clean room blocked traces: main run5 majority-blocked +4 half-blocked steps;
  all majority-blocked scores round to0. Thresholds0.05–0.5 give zero true positives in all
  four protocols. Saved hashed diagnosis out/reliability/room-blocked-diagnosis.json. Rounding
  prevents an exact-zero conclusion; no threshold-only fix or calibration improvement claimed.
- Added unrounded blocked probabilities, normalized actions and context padding/RMS/max traces.
  Added diagnostic confusion/sweep summaries and paired-navigation comparison that rejects
  different starts/goals/headings. Original threshold/majority definition unchanged.
- New tiny-probability test failed at rounded0 before implementation, then passed. Review found
  missing coverage checks for equally truncated prediction/truth arrays. Four additional cases
  failed then passed; headless legacy checkpoints explicitly unavailable. No other review findings.
- Final make check166 passed,1 GPU deselected, Ruff/format/mypy clean; full CPU e2e exits0.
  Both naming/planning payloads pass synthetic smoke checks against exact frozen-source overlays.
  Logs out/reliability/final-check.log, frozen-naming-smoke.log, frozen-planning-smoke.log;
  full pipeline out/validation/e2e-reliability.log. No remote quality claim from CPU stand-ins.
- Prepared CPU paired original/mean naming on room+garden, T4 clean-room blocked diagnosis,
  T4 legacy-garden re-localisation/no-reloc on20 matched goals. Training image resolution is
  read from rollout manifest; garden holdout independence is not borrowed from room.
- Reuse pinned source20261111/1 with hashed reporting overlays+payload. Full identity in
  out/reliability/package.json ends reliability.b0a31d00ebb91644. No retraining or dataset upload.
- Launch attempt failed on api.kaggle.com DNS before submission; no receipts/jobs. Ready command
  zsh out/reliability/launch.sh submits naming (CPU), room and garden (T4); receipts prevent duplicates.
- Step2 remains open for real crop-sheet precision review and raw blocked/garden results.
  Updated runbook scene-reliability.md, roadmap, CLAUDE and plan. No Git commit/push.


## 2026-11-13 — Naming and room Step2 outputs inspected
- Naming and room v1 downloaded; garden queried COMPLETE. Garden download fails api.kaggle.com
  DNS in session. No jobs relaunched or inputs overwritten.
- Verified source identity, clean checkpoint hash, paired20 goals and all blocked diagnostic
  summaries. Naming selected crops/views and non-label scene/physics fields match exactly.
  Raw file hashes saved out/reliability/results-verification.json.
- Visually reviewed fixed IDs0–9 on original/mean sheets. Garden counts right/wrong/undecidable/
  abstained:3/4/2/1→5/0/1/4. Decidable named precision3/7→5/5 with coverage9/10→6/10.
  Room counts2/0/2/6→1/0/1/8; masking loses clear sofa/armchair names. Assistant spot-check,
  not independent full-scene truth; per-object notes in naming-visual-review.json. Defaults retained.
- All-object label coverage:room24/67→19/67; garden28/39→11/39. No automatic adoption.
- Room reloc20/20 vs19/20, recoveredgoal6, no regressions; mean drift0.1066 vs0.2469 m,
  blocked moves14 vs79, mean extra runtime12.87 s/episode.
- Raw blocked AUROC0.23663 (no-reloc0.11947), recall0/5 (0/37). Positive scores8.82e-14–2.06e-6.
  Rounding exactly reproduces historical traces/AUROC0.46520 (0.46109); no new model regression.
  Misses with padded/full history, reverse actions3/5 (35/37). Context RMSnear1 does not establish
  feature equivalence. Action coverage/encoding remain hypotheses; no threshold/weight change.
- Updated current docs/plan. No production changes/tests rerun; latest suite166 passed.
  Next: download garden using runbook command, inspect pair, then decide remaining Step2 work.
  No Git commit/push; AGENTS unchanged.


## 2026-11-13 — Garden re-localisation verified
- User downloaded garden v1. Recomputed matched20-goal comparison, no skipped goals,
  blocked-head unavailable status, source identity and logged checkpoint hash. Saved
  out/reliability/garden-verification.json with output hashes. Checkpoint bytes not downloaded.
- Re-localisation20/20 vs19/20, recoveredgoal2, no regressions; mean final drift0.06656
  vs0.16161 m, blockedmoves4 vs40, actions366 vs387. A* executed20/20 both arms.
  Added runtime23.60 s/episode;66 corrections reduce immediate mean drift0.08376→0.04491 m.
  Stage1774.43 s, matched training image256×192. Legacy window split, no blocked head,
  validation_independent=false; rendered-observation comparison only.
- All three Step2 experiments now audited. Naming stays opt-in, re-localisation supported
  on both scenes; room blocked detector generalisation remains unresolved. No automatic
  threshold tuning or new training claim. Updated runbook, eval plan, roadmap, CLAUDE and
  checklist. Documentation-only turn; latest prior checks166 passed; no test rerun needed.
- No Git commit/push; AGENTS and original experiment artifacts unchanged.


## 2026-11-13 — Shared capture registry on the 6.SLI data root
- Checked the data move to `/Volumes/WD Passport/6.SLI`: world2 reads nothing from it, so the
  pipeline is unaffected. Owner then asked for one shared capture pool with per-product result
  tracking and chose the index-only option (ADR-020). Spec and plan under `docs/superpowers/`.
- Added `src/world2/capture/sli_sources.py` (registry, ingest records, CLI; stdlib only, Python 3.9+)
  and `tests/test_sli_sources.py`. Capture stage accepts `source: {kind: video, capture: <id>}` via
  `SLI_DATA_ROOT` and records a `world2` ingest; directory ingest skips `._*` sidecars.
- Drive, additions only: `tools/sli_sources.py`, `sources/captures.json` (22 captures, 8.09 GB),
  `products/{wldex,spatial-data-foundry,world2}/ingests.jsonl` (4 + 1 + 0 backfilled records),
  new entries in `catalog.json` and `README.md`. `verify --full`: 0 problems.
- Checks: ruff/format/mypy clean on src and tests; `make check` lint is red only because of the
  unrelated `.claude/skills/diagram-design/scripts` folder.
  Next: exclude that folder from ruff or remove it; have Foundry and WLdex call `record` on new
  ingests; 360-footage reconstruction input remains separate work.
- Review fix pass (one fresh reviewer, 0 critical, 6 important + 2 re-graded): `record` hashes by
  default (`--skip-hash`); stage refuses non-mp4 and changed captures before writing frames, records
  `failed` runs with frame counts, links re-runs with `supersedes`, and survives a record that cannot
  be written; torn record lines and corrupt registries are reported by name; `report` flags orphaned
  and mismatched records; the CLI no longer guesses a root without `sources/`; writes are fsynced.
  24 registry tests. Deferred minors are listed in the session's final report.
- No Git commit/push. Nothing on the drive moved, renamed or deleted.

## 2026-11-14 — PRD, definition of done and specs for steps 1–5 (work spanned 13–14 Nov)
- Owner asked for a status review against the PRD's definition of done. Neither existed. Reviewed
  the implementation against `docs/03` §2 and the approved order instead: M1 resume and M3 depth
  fail as written, the blocked-motion detector fails in closed loop, step 1 has evidence but is
  not closed, step 2 is in progress, steps 3–5 are not started. README still says every gate is
  met on room.
- Owner then asked for a PRD and product specs. Added, docs only (ADR-021, proposed):
  `docs/05-prd.md` (problem, goals, personas, v1.0 scope, roadmap, FR/NFR with acceptance
  criteria, definition of done in §8, success metrics, risks, open questions Q1–Q9) and
  `docs/specs/S1-audited-baseline.md`, `S2-blocked-motion.md`, `S3-object-edit.md`,
  `S4-phone-capture.md`, `S5-browser-viewer.md`.
- Updated: doc map and current phase in `CLAUDE.md`; Related lines in `docs/03` and `docs/04`
  (plus a pointer in `docs/04`); eleven glossary terms; ADR-021.
- No code, config, gate, threshold or result changed. Every new number is tagged `[estimate]`.
- Found while writing, all recorded in the specs: capture keeps `fx fy cx cy` and drops the
  distortion term with no undistortion (S4 §6.3); the registered captures are wide-angle or 360
  footage, so S4 defaults to a fresh phone clip; `relocalize` is planar with 0.1 m / 5°
  resolution, so the S4 real-photo target sits near the method's limit (S4 §6.7);
  `GaussianSet.transformed` does not rotate colour coefficients (S3 §8).
- Checks: none run; docs only. `make check` lint is still red from the untracked `.claude/skills`
  folder (S1 specifies the ruff exclude).
- Next: owner answers PRD §11, first Q3 (the two failing gates, S1 §6) and Q4/Q5 (which capture,
  private upload). Then build S1 slices 1–2 (gate register, then the acceptance report on
  SimRoom; CPU only). S3 slices 1–3 and S5 slice 1 also need no GPU and no owner input.
- Open: work since the 9 Nov commit is uncommitted on `codex/new-approach`. No Git commit/push.

## 2026-11-14 — Release plan v1.0 / v1.1 / v2.0, specs S6–S8, real-robot spinoff
- Owner asked what version reaches the PRD's objective (v1.0 does), why 360 footage is left out
  of reconstruction, and whether later versions could build worlds from one image, from 360
  footage, and drive a real robot. Owner then decided: real-robot work is a potential spinoff
  project, outside every definition of done; the PRD and specs carry v1.0, v1.1 and v2.0.
- Rewrote `docs/05-prd.md` (ADR-022, proposed): scope by release (§4), roadmap steps 1–8 with a
  spinoff section (§6), a Rel column on every requirement (§7), new groups H (360 footage),
  I (few-view), J (single image and completion), NFR-8 provenance, NFR-9 model licences, a
  definition of done per release (§8), goals G6–G8, open questions Q10–Q15. Section numbers are
  unchanged. The v1.0 definition of done is unchanged.
- Added `docs/specs/S6-360-footage.md` (v1.1), `S7-few-view-worlds.md` and
  `S8-single-image-worlds.md` (v2.0). Tagged S1–S5 with their release; moved rows: S3-R9, S4-R10
  and S4-R12 are P0 in v1.1; S5-R12 is P1 in v1.1; S3-R12 became S8-R5; S4-R13 became S6.
- Updated: `CLAUDE.md` (current phase, doc map), `docs/04` (pointer, §4 mapping note), glossary
  (16 terms), ADR-022.
- No code, config, gate, threshold or result changed. New numbers are `[estimate]`; facts about
  third-party models and pycolmap rig behaviour are `[verify]`.
- Design calls recorded in the specs: 360 panoramas are cut into ideal pinhole views and grouped
  in a sidecar `views.json`, so `cameras.json` is untouched, and the hold-out unit is the
  panorama (S6); unknown floor is blocked, and few-view quality is measured by withholding views
  from room and garden (S7); provenance needs `scene_program.json` v2, generation happens once
  and is frozen, and the model-free `plane_patch` is both stand-in and baseline (S8).
- Checks: none run; docs only.
- Next: owner answers PRD §11 Q10–Q15, after Q3, Q4 and Q5, which still block steps 1 and 4.
  Build order is unchanged: S1 slices 1–2 first. S6 slices 1–3 need nothing from step 4 and no
  GPU; S7 slices 1–4 need no GPU and no owner decision.
- Open: all work since the 9 Nov commit is uncommitted on `codex/new-approach`. No Git commit/push.

## 2026-11-16 — Owner decisions on PRD §11 Q3, Q4, Q5, Q9 recorded (given 2026-11-14)
- The owner answered four open questions on 2026-11-14. Each is now an accepted ADR.
  - **Q3 → ADR-023, ADR-024.** Both gate exceptions accepted. M1 resume is measured on the
    shared-prefix protocol; M3 depth is measured from the committed dense profile
    `configs/validation/synthetic-dense.yaml`. Thresholds (0.1 dB, 2 cm) are unchanged and the
    default-protocol result stays in the report. Per-asset smoothing is retrospective item RT-1.
  - **Q4 → ADR-025.** A fresh phone clip is the step-4 source. A registered Insta360 clip in
    flat form is the second option.
  - **Q5 → ADR-025.** Private Kaggle upload is allowed. No image of the place goes in git. The
    room is chosen with nothing sensitive in view while the free hosted GPU is used. Once the
    hypothesis holds, a paid GPU on RunPod becomes an option beside the free T4.
  - **Q9 → ADR-026.** No public licence. v1.0 is not a public release and the repo stays private.
- Updated `docs/05-prd.md`: NFR-1 and NFR-4 wording, new NFR-10 (private compute option), a
  "Retrospective: tuning after a release" list in §6 with RT-1, §8 note that the retrospective
  list is outside every definition of done, §9 and §10 rows, §11 answers kept in place, new Q16.
- Updated `docs/specs`: S1 (§6 rewritten as accepted decisions, example exception entries, new
  S1-A12, build step 6), S4 (S4-R9 rewritten, new S4-R14 and S4-R15, capture-guide bullets, §6.5
  source and privacy rules, new §6.8 private compute option, S4-A11 rewritten, new S4-A13),
  S5 (hosting bounded by ADR-025 and ADR-026), S6 (privacy rule), S7 and S8 (Q14 note).
- Updated `docs/03` (an "Accepted exceptions" block under the §2 table; no threshold changed),
  `docs/04` (pointer), `CLAUDE.md` (current phase, ADR range), glossary (5 terms).
- Readings of the owner's words that the owner should confirm: (1) the retrospective is a list
  of tuning that refines released results, and RT-1 is judged on the refiner's result as well as
  on depth; (2) "public hosting" is read as the free hosted GPU service, so public hosting of an
  own-place world is recorded as not granted; (3) "no public license" is read as: not public, no
  licence chosen, repo private. `README.md` and this project's `CLAUDE.md` still say
  "open-source"; that wording states the aim and was left as is.
- Evidence state: the 2026-11-13 shared-prefix file already satisfies ADR-023, so M1 needs no
  new run. The 2026-11-13 depth result used a command-line override, so M3 stays `pending` until
  one run from the committed profile passes (S1-A12; 0–0.5 GPU-hour allowance).
- No code, config, gate threshold or result changed. `configs/gate_exceptions.yaml`,
  `configs/validation/synthetic-dense.yaml` and any RunPod runner are specified, not built.
  NFR-10 placement (v1.1, P1), the cost cap and the GPU choice are `[estimate]`; RunPod facts are
  `[verify]`.
- Checks: docs only; no test or pipeline run. A cross-reference check over the PRD, the eight
  specs, `docs/03`, `docs/04`, `CLAUDE.md`, the ADRs, the glossary and this log found 0
  unresolved references (26 ADRs, Q1–Q16, NFR-1…10, RT-1, every S-R and S-A ID, every cited spec
  and PRD section).
- Next: S1 slices 1–2 (gate register and acceptance report on SimRoom, CPU only), then the dense
  profile file and its one run. S4 slices 1–4 need nothing from the owner.
- Open: who records the step-4 clip and in which room (Q4, the one answer S4 slice 5 still
  needs); Q16 (private compute option: release, cost cap, GPU, storage); Q1, Q2, Q6–Q8 and
  Q10–Q15; whether `.claude/`, `AGENTS.md` and `skills-lock.json` are tracked; the go-ahead to
  commit. All work since the 9 Nov commit is uncommitted on `codex/new-approach`. No Git
  commit/push.

## 2026-11-16 — Owner records the step-4 clip; paid GPU moved out of the development plan (ADR-027)

- The owner said they can record the room clip and asked what format and procedure to follow.
  The owner also said that RunPod is optional, for when the Kaggle T4 cannot satisfy the needs,
  because it is an extra cost in the development plan, and that it could be used at production
  time under a corresponding paid contract.
- Recorded as **ADR-027** (accepted): development runs on the free T4; the paid GPU belongs to no
  release, has no build slice and no spend; NFR-10 and S4-R14 are now P2. Two cases only: a
  measured shortfall of the T4, started by its own ADR with a cost cap; or production under a
  paid contract. The owner records the step-4 clip and chooses the room. ADR-027 supersedes the
  "Privacy, later" clause of ADR-025 and its "v1.1, P1" placement. PRD §11 Q16 is answered and Q4
  is answered in full. Q13 stays open.
- The option is renamed from "private compute option" to "paid compute option" (PRD, S4, S6,
  glossary). Consequence stated in the docs: a place with something sensitive in view is not
  captured during development; it waits for production under a paid contract.
- Updated: `docs/05-prd.md` (status, step-4 row, NFR-1, NFR-4, NFR-10, two risk rows, owner
  dependencies, Q4, Q5, Q13, Q16), `docs/specs/S4-phone-capture.md` (status, §2 gaps, anti-goal,
  S4-R14, §5 guide, §6.8 rewritten, §8 slices 5 and 8, §9 rows, §10), `docs/specs/S6` (privacy
  line), `docs/04` (pointer), `CLAUDE.md` (current phase, ADR range), glossary (one term).
- Capture guide (S4 §5) corrected against the code, read on 2026-11-16:
  - The hand-over step named the shared registry, which does not take a phone clip:
    `sli_sources scan` reads four fixed Insta360 folders and only `.mp4` / `.insv`, and a capture
    named by ID must be an `.mp4`. Today the clip goes under `data/captures/` and the scene file
    names it by `capture.source.path`. `ingest` reads `.mp4`, `.mov`, `.avi` and `.mkv`.
  - Metric scale comes from the median camera height over the clip (`stages.py`), so the guide
    now asks for four loops of similar length, a steady chest height on loops 1 and 4, and that
    height written down as `proxy.camera_height_m`.
  - One lens, no zoom (COLMAP fits a single camera). H.264 and standard dynamic range are a
    precaution `[verify]`: decoding goes through OpenCV and nothing handles HDR.
  - The scene file fixes the frame count (240 in the S4 example), so a longer clip spreads the
    same frames thinner.
- Gaps found and written into S4 §9, not fixed (docs only):
  - No route takes an own clip into a Kaggle capture kernel: `configs/kaggle/capture.yaml` lists
    `world2-src` only and takes `fetch_data` as upstream. Two routes for S4 slice 6: run the
    capture stage on the development machine (CPU) and promote its output to the private
    `world2-data` dataset, or attach a private dataset that holds the clip.
  - `.gitignore` lists `*.mp4` but not `*.mov`, `*.MOV` or `*.insv`. Clips stay under `data/`.
    Adding the patterns awaits the owner's word.
  - The pre-flight check, lens handling and the registration gate are specified, not built.
    Today the capture stage reports `ok` when one frame registers.
- Readings the owner should confirm: (1) "cannot satisfy the needs" is read as a measured
  shortfall of the T4 on a requirement of the release in hand, recorded by ADR with a cost cap
  and the owner's approval of the spend; (2) "production" and "paid contract" are read as
  conditions, not as a plan or a release; (3) work for a paying party is commercial use, so a
  licence check on every model and dataset comes first (Q14) `[verify]`.
- No code, config, gate threshold or result changed. No RunPod runner exists and none is planned.
- Checks: docs only; no test or pipeline run. Cross-reference check re-run after the edits.
- Next: the owner records the clip and a spare take. Then S4 slices 1–4 (pre-flight, lens,
  registration gate), which need nothing more from the owner, and a CPU dry run of `ingest` and
  COLMAP on the clip before any upload. S1 slices 1–2 are unchanged.
- Open: the readings above and those of the previous entry; Q1, Q2, Q6–Q8 and Q10–Q15; the
  `.gitignore` patterns; whether `.claude/`, `AGENTS.md` and `skills-lock.json` are tracked; the
  go-ahead to commit. All work since the 9 Nov commit is uncommitted on `codex/new-approach`.
  No Git commit/push.

## 2026-11-16 — Owner defines the two paid-GPU cases (ADR-028)

- The owner answered two readings left open by the previous entry. "Cannot satisfy the needs"
  means that the specs and performance of the Kaggle T4 cannot satisfy the GPU needs of the
  product. "Paid work" means the commercial projects that apply the product.
- Recorded as **ADR-028** (accepted). It supersedes the wording of the two cases in ADR-027 and
  the sentence that marked case 1 as the writer's reading. The procedure for case 1 is carried
  over: the shortfall is shown on the T4 by a failed run or a measurement, and its own ADR names
  the need, the evidence and a cost cap, with the owner's approval of the spend.
- Updated: `docs/05-prd.md` (status, NFR-10, risk row, Q13 note, Q14 note, Q16),
  `docs/specs/S4-phone-capture.md` (status, S4-R14, §6.8 cases, §9 row, §10), `docs/04`,
  `CLAUDE.md` (current phase, ADR range), glossary (paid compute option; new term "production").
- Consequences written down: commercial use is the owner's stated meaning of production, so a
  licence check on every model and dataset is a precondition of that case `[verify]`; Q14 stays
  open, and its default (research-only licences accepted while no release is public) would keep
  a feature built on such a model out of a commercial project.
- One reading left for the owner: a GPU need of the product is a requirement written in the PRD
  or a spec, and a shorter wait for the developer is not one.
- No code, config, gate threshold or result changed.
- Checks: docs only; no test or pipeline run. Cross-reference check re-run after the edits.
- Next: unchanged. The owner records the clip and a spare take; then a CPU dry run of `ingest`
  and COLMAP on it, and S4 slices 1–4.
- Open: Q1, Q2, Q6–Q8 and Q10–Q15 (Q14 now bears on commercial projects); the `.gitignore`
  patterns for `*.mov` and `*.insv`; whether `.claude/`, `AGENTS.md` and `skills-lock.json` are
  tracked; the go-ahead to commit. All work since the 9 Nov commit is uncommitted on
  `codex/new-approach`. No Git commit/push.

## 2026-11-16 — Video patterns added to `.gitignore`

- The owner said yes to the question left open by the two previous entries. `.gitignore` now
  lists `*.mov`, `*.MOV` and `*.insv` beside `*.mp4`.
- Why: ADR-025 keeps every image of the place out of git. `data/` was already ignored whole; the
  patterns guard a clip saved anywhere else in the repository. An iPhone writes `.MOV` and an
  Insta360 writes `.insv`.
- Updated: `.gitignore`; S4 §5 (hand-over step) and S4 §9 (the gap row now states the guard).
- Checks: `git check-ignore` matches `clip.mov`, `clip.MOV`, `clip.insv` and `docs/take2.MOV`;
  no tracked file matches the new patterns; no video file sits outside `data/`. No test or
  pipeline run.
- Not covered: `.avi` and `.mkv`, which `ingest` also reads, are not listed. `.MP4` is matched
  on this Mac only because git ignores case here (`core.ignorecase=true`); on a case-sensitive
  machine it would not be.
- No other code, config, gate threshold or result changed.
- Next: unchanged. The owner records the clip and a spare take; then a CPU dry run of `ingest`
  and COLMAP on it, and S4 slices 1–4.
- Open: Q1, Q2, Q6–Q8 and Q10–Q15; the reading of "a GPU need of the product" (previous entry);
  whether `.claude/`, `AGENTS.md` and `skills-lock.json` are tracked; the go-ahead to commit.
  All work since the 9 Nov commit is uncommitted on `codex/new-approach`. No Git commit/push.

## 2026-11-16 — S1 closure: accepted exceptions, audited state, build-state note

- Done: S1 build task 6 (docs only). The S1 work is committed on `codex/new-approach` (register,
  evidence maps, acceptance reports, `docs-sync`, `check-record`, the dense-profile stage and its
  kernel run v1, regenerated reports at b85e592); this entry closes it in the docs.
- Audited state (`docs/results/<scene>.acceptance.json`): every scene `pending`, none `fail`.
  Room 22 pass · 3 pending · 2 exception; garden 17 pass · 6 pending · 1 exception · 3 not in
  scope; simroom 3 pass · 1 pending · 1 exception. `M1.resume_psnr` is `exception` (ADR-023,
  0.0746 dB vs default 0.1535 dB); `M3.depth_alignment` is `exception` (ADR-024, dense-profile
  run v1: 20/20, 1.745 cm vs default 8/20, 2.362 cm).
- Updated: `docs/03` (header now states the audited state; "Accepted exceptions" gives status,
  exception value and default value, "still owed" removed), PRD §5, §8 (annotation), §9, §11 Q3
  and Q7, spec S1 (§7.1 build state, S1-A1…A12; not marked accepted), `docs/04`, `docs/01` (eval
  contracts), both runbooks, `CLAUDE.md` (current phase, dev commands, register invariant),
  README status (outside the markers), glossary (gate register, acceptance report, gate
  exception, evidence map, attestation, legacy split).
- Checks: `make check` 425 passed, 1 deselected, Ruff, mypy and `docs-check` clean; `make e2e-cpu`
  green. No code, config, gate threshold, ADR status or result changed.
- Next: S2–S5 are being built in `.worktrees/`: `s4/phone-capture` has build tasks 1–4 done, the last
  two wait on the owner's capture drive and room clip; `s3/object-edit`, `s5/browser-viewer` and
  `s2/blocked-motion` have plans committed and first build tasks in progress. Nothing is pushed or
  merged.
- Open: owner acceptance of S1; the go-ahead to push, so CI runs and `make check-record` can
  record `M0.check_green` (S1-A10, S1-A11); CI (push to `main`, pull request; Python 3.11 and 3.13)
  runs `make lint`, `make typecheck`, `make test` and `make e2e-cpu`, and covers docs-check only through
  `make test` (`test_docs_sync.py`), with no step of its own; the `M1.ply_opens`
  attestation; a decision on `M3.silhouette_alignment`; garden resume and throughput runs; room
  closed-loop blocked motion fails (logged, not binding; S2); Q1, Q2, Q6–Q8, Q10–Q15; whether
  `.claude/`, `AGENTS.md` and `skills-lock.json` are tracked.

## 2026-11-17 — S1 final-review fix wave (A1–A16) and the room page from the clean chain

- Done: the fix wave of the two whole-branch reviews of S1 (brief
  `.superpowers/sdd/2026-11-16-s1-audited-baseline/final-fix-brief.md`), each behaviour change test-first.
  Attestations name a file and its SHA-256 (else `pending`) and unknown gate or scene is exit 3; the
  ADR-023 resume exception checks every protocol condition on its evidence; the dense exception needs the
  profile's view count and `device: cuda`; `--verify` re-hashes every named file and fails on what it cannot
  verify; `M0.check_green` counts only for the commit at HEAD and `world2 check-record` takes the local result
  explicitly (`--local-green`); `M3.determinism` carries its proxy note; `M6.report_regenerated` requires every
  declared stage in `sources`; `docs-check` fails on a page with markers and no report; the doc/register test
  compares thresholds; `M5.lpips` split provenance reads `unknown` when the evidence names none.
- Room page: `docs/results/mipnerf360_room.json` is now the byte copy of the clean CPU eval kernel
  `world2-eval-mipnerf360-room-clean` v2 (name_objects v7, jepa_train -clean-20261109, jepa_plan_eval
  -clean-1111); `world2 report` gained `--eval-kernel`, `--eval-version`, `--evidence-map` (status line names the
  kernel; a section lists gate evidence read from other files; the critic row is labelled as this
  evaluation's own figure).
- Audited state after regeneration: room `fail` (21 pass · 1 fail · 3 pending · 2 exception;
  `M6.report_regenerated` fails: no `refiner_probe` block in the clean eval report; `M2.named_objects` 23;
  `M5.lpips` split `unknown`); garden and simroom unchanged (`pending`).
- Checks: `make check` 488 passed, 1 deselected; Ruff, mypy, docs-check clean.
- Open: room M6 (a clean eval run that mounts `refiner_probe`, or an owner ruling); everything open on
  2026-11-16 stays open (S1-A10, S1-A11); docs/03 §2 prose for `M2.named_objects` ("24 named") and
  `M6.report_regenerated` ("passed 2026-11-09") is gate wording and was left unchanged.

## 2026-11-17 — S1 closure: room page from eval -clean v3, clean-tree acceptance reports

- Done: the residuals of the S1 final re-review (brief
  `.superpowers/sdd/2026-11-16-s1-audited-baseline/closure-brief.md`). The controller pushed the CPU eval kernel
  `shengruan/world2-eval-mipnerf360-room-clean` v3 (`world2-src` v59 = d52fcfd) with `refiner_probe` in an explicit
  `--upstream`; `docs/results/mipnerf360_room.json` is its byte-for-byte `report.json` (SHA-256 `3bf45831…`) and
  the room page is rebuilt from it. `git_state` no longer counts the tracked `docs/results/*.acceptance.json`
  copies as dirty (test first), so the three reports are made from a clean tree at commit 190e425 and record
  `dirty: false`; `check_record.git_head` is unchanged. docs/03's M6 result note is marked historical; report
  dates follow the UTC `generated.when` (2026-11-16).
- Audited state after regeneration: room `pending` (22 pass · 0 fail · 3 pending · 2 exception;
  `M6.report_regenerated` passes, the only gate that changed); garden (17 pass · 6 pending · 1 exception ·
  3 not in scope) and simroom (3 pass · 1 pending · 1 exception) unchanged, both `pending`.
- Checks: `make check` 489 passed, 1 deselected; Ruff, mypy, docs-check clean.
- Next: owner review of S1; S2–S5 continue in `.worktrees/`.
- Open: the owner items of S1 — the push that lets CI run (S1-A10, then `make check-record` for
  `M0.check_green`), the `M1.ply_opens` attestation, a decision on `M3.silhouette_alignment`; garden resume and
  throughput runs; re-review Minor 2 (`outside_evidence` table) and Minor 3 (ADR-023 conditions) are owner items.

## 2026-11-17 — S5 browser viewer built and closed on `s5/browser-viewer` (not merged, not pushed)

- Built S5 (roadmap step 5) by subagent tasks with a review after each: `world2 viewer export` writes a
  viewer bundle `world2.viewer-bundle/1` (per-object splat pieces, program, labels overlay, rollout tracks
  matched by accepted program hashes; ADR-032, proposed); the web app under `viewer/` (three + Spark 2.4.0,
  ADR-033, proposed) shows the splat, object boxes and names, replays rollout tracks, previews and exports
  an edit file `world2.edits/1`, loads an edit file, and switches between the before and after world of an
  edited bundle (`--edit NAME --with-before`); `world2 viewer serve` binds `127.0.0.1` only; bench mode and
  `viewer bench-record` exist for the owner's bench.
- Final whole-branch review in two seats, one fix wave (`99ce156..9132b8c`), one re-review: 48 findings
  addressed, none open, no Critical or Important left; six new minors are parked in the S5 ledger.
- Acceptance (S5 §6.1): A1–A9 met; A10 pending (owner bench on the reference device); A11 pending (INT-1,
  timed `make check` on the merged branch); A12 partly met (ADR-033 proposed, two runner-up claims `[verify]`).
- S5-A9 on the room: bundle exported after the fix wave with the viewer built at `9132b8c` (`bundle.json`
  sha256 `98e1b273…35ea`), `make viewer-e2e-room`: 592 corners on frames [0, 14, 29, 44, 59], largest error
  2.571e-6 px (limit 2 px); the 5 cm fault gives 9.75 px and fails. The bundle is under `out/` and not in git.
- Checks at the closing commit: `make check` exits 0 (652 passed, 1 deselected, generated blocks current;
  a plain run with Node on the PATH, the Node-free run is repeated at INT-1); the fix wave recorded
  `make viewer-check` (166 tests), `make viewer-e2e` (9 browser tests) and `make e2e-cpu` green at `9132b8c`.
- No gate threshold changed. `docs/results/viewer.json` has no bench entry. Nothing pushed, merged or published.
- Next: integration of the v1.0 branches (INT-1 timing and the Node-free run, INT-2 goldens), the owner's
  bench for A10, the owner's review of the CI viewer job (`.github/`, commit `99ce156`).
- Open: ADR-032 and ADR-033 are proposed; the S5 thresholds stay `[estimate]`; the reference device is this
  Mac, provisional; CI runs `make viewer-check` only (no browser test); the parked minors and every
  controller ruling are listed in the S5 report to the owner.

## 2026-11-18 — S3 object edit: built, final review and fix wave, not merged

- Done: S3 is built on branch `s3/object-edit` (33 commits on S1's head 01e54fe, which is merged in; nothing
  pushed, not merged). Plan `docs/superpowers/plans/2026-11-16-s3-object-edit.md`, Tasks 1–9 plus the R2 fix,
  M1 (merge of S1's head) and 6b, each with a task review: edit files and ops (`move`, `remove`, `add` of a box,
  `set`; ADR-029, ADR-031), splat edit and residue, placement and settle, the `edit` stage with its merged index,
  scan and `edit-pick` with a CPU dry plan, the critic on impossible edits, the four `S3.*` gates in the register
  (logged, `binding: false`), the Edits section of the results page and `world2 report --add-artifacts`.
  Room GPU runs on the free T4, 0.989 allocated GPU-h of the 2.0 h ceiling: R1 scan (`-s3scan-v1`, 0.595; 39 of
  67 objects, all with at least 1,000 Gaussians), R2 demo (`-s3demo-v1`, 0.156; ended `partial`, clip planning
  failed on the real room and was fixed on CPU), R2b demo (`-s3demo-v2`, 0.238; complete). Pulls are under the
  main checkout's `out/s3/`.
- Room demo (move 26, remove 18): source unchanged, determinism and settle (0.000106 m) pass; locality fails,
  minimum 37.81 dB at view 8 against 40 dB `[estimate]` (median 66.86 dB; 3 of 24 views below 40); residue 0.894
  for object 26 against the 0.1 warn level (reported, not gated). Critic, 23 valid pairs of 62 tried on 7 of 8
  objects: AUROC 0.573 (95 % interval 0.454–0.684), embedded 0.469, floating 0.484, ghost 0.816; over the 21
  distinct pairs 0.569 (0.433–0.692). The result is negative: the interval includes 0.5. ADR-030 (proposed)
  records it and sets no threshold; 0.70 stays `[estimate]`.
- Final review (whole branch): 0 Critical, 2 Important, 9 Minor. One fix wave (edeb66c, 7b02077, 2afb2ed): the
  register reads the demo edit by name, `edits.demo.gates.*`, never the index's top-level copy (I1, spec
  amendment (s)); absolute local paths removed from the runbook and the plan (I2); `add` mass must be positive;
  `edit_splats` checks the program's base; an unreachable seed check removed from `pair_valid`; citations and
  long lines. The scoped re-review approved all ten fixes. One Minor (`bootstrap_auroc` `paired` argument in the
  shared `jepa/critic.py`) is deferred to integration.
- Audited state after regeneration (reports made from a clean tree at 2afb2ed, commit 19ea842): room `pending`
  (22 pass · 0 fail · 3 pending · 2 exception; five logged gates, `S3.locality_psnr` reads fail (logged));
  garden `pending` (17 pass · 6 pending · 1 exception · 7 not in scope); simroom `pending` (3 pass · 1 pending ·
  1 exception · 27 not in scope). The room report's four S3 rows name `edits.demo.gates.*`; values, statuses and
  the evidence hash are unchanged. This commit also corrects the Edit index row of `memory/GLOSSARY.md`.
- Checks: `make check` 705 passed, 1 deselected (124 s on an idle machine, 580 s on the closing run under
  load); Ruff, mypy, docs-check clean. `make e2e-cpu` passes on 19ea842 (SimRoom acceptance: 1 pass, 31 not in
  scope).
- Next: owner review of S3; S2 closes after its evaluation kernel; then the integration of S1–S5 (INT-1: timed
  `make check` on the merged branch, where S3 alone already reads about 124 s against the 120 s mark; INT-2: the
  stable tie sort of the CPU renderer against S2's goldens).
- Open: the locality failure on the room must be addressed before any ADR makes the S3 gates binding; ADR-029,
  ADR-030 and ADR-031 are proposed, not accepted; spec amendments (m)–(p) await the owner (S3 §9), and (j), (k),
  (q), (r), (s) are controller amendments open to veto; the critic does not see embedded or floating edits on
  the room; the scan covered 39 of 67 objects and R1's locality ranks predate the camera fix; mesh `add` is
  deferred; the deferred minors are in the workspace ledger. S3 counts GPU in allocated hours, S2 in session
  wall hours; the owner confirms the unit.

## 2026-11-18 — S2 blocked motion: built, evaluated (exit `open`), final review and fix wave, not merged

- Done: S2 is built on branch `s2/blocked-motion` (32 commits on S1's head 01e54fe, this one included; S1's closure is
  merged in; nothing pushed, not merged). Plan `docs/superpowers/plans/2026-11-16-s2-blocked-motion.md`, Tasks 1–10,
  the freeze follow-ups F1–F4 and the closing task C1, each with a task review: the shared episode sampler and
  `plan_protocol`, the counterfactual probe of the blocked head (14-action panel) and `probe_metrics`, the four arms
  (`head`, `nohead`, `posterior`, `costonly`) and the `blocked_correction` protocol key, fix B (posterior
  moved-or-stayed check) and the fix D check, the stage `blocked_motion` with its kernel config, the frozen evaluation
  profile with identity, pairing and disjointness checks, the decision CLI (`decide`, `closed` true / false / null)
  and the S2 ledger, and the logged register entry `M4.blocked_motion` (`binding: false`).
- Room runs on the free T4 (both kernel version 1): tuning `…-s2-tune` (code 035ddd9, `world2-src` v62, 20 goals, four
  arms: all 20 / 20, executed A* 16 / 20; fix D did not fire, fix C did not qualify, retire candidate `nohead`), then
  evaluation `…-s2-eval` (code 6ff5cc5, `world2-src` v64, 80 goals, frozen profile sha256 `96477dd2…`). Evaluation:
  `head` 79 / 80 (drift 0.0831 m), `nohead` 78 / 80 (0.0782 m), executed A* 73 / 80; paired `nohead` − `head` success
  −1 (95 % interval −4 to 2). Probe of the head, pooled: recall 0.2741, precision 0.0851, AUROC 0.6625 on 883
  positives from 15 goals; reverse recall 0.0 on 237 positives (precision undefined). Exit `open`, `closed: null`: the
  head is neither kept nor retired, no default changes (ADR-035, proposed; `docs/03` §4.5.1). Budget: 2.2444 session
  wall hours of the 4.0 h ceiling (4.4889 allocated hours on two T4s); the unit awaits the owner.
- Final review (whole branch): 0 Critical, 2 Important, 7 Minor, plus a triage of the 78 deferred ledger lines. One
  fix wave (1acc5cc, a74ba59, 1077c46, c47c5f7, 20078fc): the spec's §6.6 states the probe rule as built and as frozen
  before the evaluation (a class is `pending` when its support is unmet or a point metric is undefined; I1), the stale
  `eval` lines of the spec (I2), a pool over different episode lists is refused, `choose_margin` refuses non-finite
  distances, a `blocked` array of the wrong length raises, the eval manifest names the profile values that ran, the
  non-JSON fallback nulls the rule block, the paired drift flag is named `paired_drift_slack_m`, ledger rows carry
  `charged_s` and settle checks the version, refusal and test hardening, the doc items, and the move-only split of the
  decision and the ledger into `eval/blocked_decision.py` and `eval/blocked_ledger.py`. After the wave `decide` on the
  pulled evaluation gives a file byte-equal to the committed evidence (sha256 `a35bec08…`), and `ledger show` prints
  the same totals. The scoped re-review found all 43 findings addressed and no new Critical or Important issue; its
  one new Minor (the episode-list refusal does not reach rows rebuilt from `trace.npz`, so `decide` still relies on
  the stage's pairing check) is parked with a ruling.
- Audited state after regeneration (reports made from a clean tree at 20078fc, commit 6b22886): room `pending` (22
  pass · 0 fail · 3 pending · 2 exception; logged gates `M4.blocked_auroc` pass 0.9614 offline and `M4.blocked_motion`
  pending); garden `pending` (17 pass · 6 pending · 1 exception · 4 not in scope); simroom `pending` (3 pass · 1
  pending · 1 exception · 24 not in scope). No gate changed status.
- Checks: `make check` 667 passed, 1 deselected (312 s on the closing run; during the fix wave, under load, the
  SimRoom stage fixture hit the 600 s test timeout twice and passed on rerun); Ruff, mypy, docs-check clean. `make
  e2e-cpu` passes on 6b22886 (SimRoom acceptance: 1 pass, 28 not in scope; the run resumed the predictor checkpoint
  already under `out/e2e`).
- Next: owner review of S2; S4 Tasks 5–6 wait on the owner (capture drive, room clip); then the integration of S1–S5
  (INT-1: timed `make check` on the merged branch, with the SimRoom stage fixture of
  `tests/test_blocked_motion_stage.py` a first slow-tier candidate; INT-2: S3's stable tie sort against S2's macOS
  goldens).
- Open: the exit `open` itself (paths out: a larger evaluation set, a paired-interval retire condition, more reverse
  data or fix C); whether an undefined precision at met support should read `measured`, which would turn `closed` from
  `null` to `false` (`decide` can be re-run on the pull at no GPU cost, as a new rule version); the unit of the 4.0 h
  ceiling; ADR-035 is proposed, not accepted; the keep limits and support minima are `[estimate]`; back-off still
  reads simulator truth; S2-R9 (fix C) and S2-R10 (garden) were not run; the S2 value goldens are compared on
  Darwin/arm64 only; the deferred minors are in the workspace ledger. The re-review's notes (a second `yaw_noise`
  default in `planning_success`, list-length checks in the golden structure test, a private import across the split)
  are ruled on there and go to integration.

## 2026-11-18 — Local integration `int/v1.0`: S2 + S3 + S5 merged on S1, final review and fix wave, not pushed

- Done: the closed spec branches are merged locally on branch `int/v1.0` (worktree `.worktrees/int-v1`), which
  starts at S2's head 3e1afa6 (S1's head 01e54fe is in it). Six commits before the review: merge 7f14970
  (`s3/object-edit` at 6f46829), d259723 (S2's three value goldens re-recorded), ef713af (wording of the golden
  recorder), merge 3ea9af0 (`s5/browser-viewer` at 2e3df3b), 9500cff (the viewer's edit schema regenerated),
  fbedec9 (acceptance reports regenerated on the merged tree, counts and phase note). S4 (phone capture) is not
  in the merge: its Tasks 5–6 wait on the owner's drive and clip. Nothing is pushed; no spec is accepted.
- Goldens (INT-2): S3's stable tie order in the CPU renderer (`src/world2/render/backend.py`) moves S2's value
  goldens. They were recorded again from S2's base 1d4d1d7 with only that one line applied, and the result is
  byte-equal to a recording on the merged tree without S2's three keys. 428 floats differ (plain 18, weighted
  20, stage 390), 19 NaN-to-NaN pairs are unchanged, no integer, boolean, string, null or list length differs;
  the largest shift is 17 % in the SimRoom drift after re-localisation. The message of d259723 says 447
  (19 / 21 / 407): it counted the NaN pairs. The message is not rewritten; 428 is the count.
- Viewer schema: `viewer/src/generated/edits.schema.json` predated S3's `set` operation and `AddObject.mass` > 0
  (S5 had merged an early S3 state). It is regenerated with `uv run world2 viewer schema`, never hand-edited; a
  test keeps it equal to the model.
- Rulings that stand: the ADR headings in `memory/DECISIONS.md` read 029, 031, 030, 035, 032, 033 (each
  branch's own append order, then merge order; ADR-034 is unused); `.github/workflows/ci.yml` is S5's file
  unchanged and still awaits owner review before any push.
- Final review (whole branch, 3e1afa6..fbedec9): 0 Critical, 3 Important, 7 Minor. One fix wave (d6e5782):
  a home-directory path in the S5 plan document is made relative and a test now refuses such a path in any
  tracked file; S3's `set` operation in the viewer gets its own reason text, a pinned test and its place in the
  spec and the runbook (a `set` still holds back the preview of its object's moves, because it may change
  mobility and the page's export writes moves only); a damaged `edits.json` makes `world2 viewer export --edit`
  refuse instead of ending in a traceback; a test exports an edited world whose edit holds a `set`; `CLAUDE.md`
  (ADR range, repo layout), `docs/05-prd.md` §5, the S3 spec status, the `docs/03` Related line, one test
  docstring and this file's header line are brought up to the merged tree.
  The re-review of the wave reads all ten findings addressed and no new breakage. The review's second Important
  finding (I2), that the integration had no entry in this file, is closed by this entry.
- Audited state (reports made from a clean tree at 9500cff, committed in fbedec9; not regenerated after the fix
  wave, which touches no gate, evidence map or generated block; `acceptance --verify` passes on the closing
  head): room `pending` (22 pass · 0 fail · 3 pending · 2 exception; six logged gates: `M4.blocked_auroc` pass,
  `M4.blocked_motion` pending, `S3.source_unchanged` pass, `S3.locality_psnr` fail, `S3.settle_penetration`
  pass, `S3.determinism` pass); garden `pending` (17 pass · 6 pending · 1 exception · 8 not in scope); simroom
  `pending` (3 pass · 1 pending · 1 exception · 28 not in scope). No gate changed status against its branch.
- Checks: `make check` passes on the closing tree (986 CPU tests, 1 deselected); on d6e5782 `make viewer-check`
  passes (168 Vitest tests) and `make viewer-e2e` passes (9 Playwright tests); `make e2e-cpu` passed on fbedec9.
- Next: owner decisions (below); S4 Tasks 5–6 when the drive is mounted and the clip exists; then S4 joins
  `int/v1.0` and the v1.0 definition of done is read against the merged branch.
- Open: push, pull request or merge of `int/v1.0` (the owner's call; nothing is pushed); owner review of
  `ci.yml`, with the `npm audit` report of `viewer/` (5 high-severity advisories in S5's lockfile) and the
  bundle-size warning; INT-1, the timing of `make check` (one run takes about 340 s on the loaded machine; the
  median of three idle runs and a slow-tier split by ADR are still to do, and S5-A11 stays pending on it);
  `S3.locality_psnr` fails on the room (logged, 37.81 dB against 40 `[estimate]`); ADR-029 … 033 and ADR-035 are
  proposed; S2's goldens are compared on Darwin/arm64 only (the first Linux CI run is the test); the status
  columns of the PRD requirement tables are out of date (a sweep at v1.0 acceptance); the deferred minors are
  in the workspace ledger. Four statements in `docs/05-prd.md` §5 are still out of date and go
  to the same sweep (reports "generated 2026-11-16"; "Edit, own capture, viewer — not built"; "489 CPU tests" on
  `codex/new-approach`; blocked motion "subject of S2"). The message of d6e5782 labels the export refusal (I4) and
  the `set` export test (T1); the review calls them M3 and M7, and the message is not rewritten. S3's amendments
  (q), (r), (s) stay open to veto, as S3's own entry says; (m)–(p) await the owner.

## 2026-11-23 — `int/v1.0` pushed as PR #3; `main` merged in with the v1.0 tree kept, Part H not carried

- Done: `int/v1.0` (1ffc050) was pushed on 2026-11-18 and PR #3 was opened against `main`. The PR conflicts with
  `main` in 21 files, so it cannot be merged and its CI run does not start. The cause: the two are parallel lines
  from the base 9b7b603 (Part G). `main` is 37 commits past it: Part H of 2026-11-09 (32 commits, which reached
  `main` without a pull request), the shared capture registry (PR #1) and `.github/CODEOWNERS` (PR #2).
  `int/v1.0` is 120 commits past it and never held Part H; its five registry files are byte-identical to main's.
  Ruling of the orchestrating session (2026-11-23, taken because the owner's answer could not be collected):
  Part H is not carried. Merge f850d03 (parents 1ffc050, 07bb421) keeps the tree of 1ffc050 and carries only
  `.github/CODEOWNERS` and main's Part H entry of this file, word for word, between the second 2026-11-09 entry
  and the Part G entry, with a dated note under its heading. ADR-036 (proposed) lists the eight groups that are
  not carried, each with its counterpart in this tree, and three candidates for a later port (garden refiner
  evidence, seeded plan evaluation, naming crop modes and size prior). Found while writing it: the room evidence
  map already reads the Part H output `name_objects` v7, whose naming code (size prior, minimum views) is not in
  this tree; no evidence file changes. `CLAUDE.md` now states the push, PR #3 and the merge.
- Validation (final tree): `git diff --quiet 1ffc050 HEAD -- src tests configs viewer kaggle docs/results Makefile
  pyproject.toml uv.lock` exit 0; `make check` exit 0 (986 passed, 1 deselected); `uv run world2 docs-sync
  --check` exit 0; acceptance dry runs into a scratch folder exit 2 (`pending`) for room (22 pass · 0 fail ·
  3 pending · 2 exception), garden (17 pass · 6 pending · 1 exception · 8 not in scope) and simroom (3 pass ·
  1 pending · 1 exception · 28 not in scope), equal to the committed reports except the `generated` block, and
  `--verify` exit 0 for each. Before the merge commit, `make lint docs-check` exit 0. The viewer is not re-run
  (`viewer/` is byte-identical to the tree checked on d6e5782).
- Next: the controller pushes `int/v1.0` to update PR #3; the first CI run on Linux (also the first comparison
  of S2's goldens off Darwin/arm64); the owner reviews `.github/workflows/ci.yml` and ADR-036.
- Open threads: S4 Tasks 5–6 wait on the owner's drive and clip; INT-1, the timing of `make check`; the Part H
  port candidates of ADR-036, each its own reviewed task.

## 2026-11-23 — PR #3 merged by the owner; first CI run of the v1.0 tree: two test defects, fix on a branch

- Done: the owner merged PR #3 (`int/v1.0` into `main`, https://github.com/shengvic/world2/pull/3) on 2026-11-23
  at 03:17:56 UTC. Merge commit `173bfb5`, parents `07bb421` (the previous `main`) and `b171c28` (the reviewed head
  of `int/v1.0`); its tree is identical to the tree of `b171c28` (`git diff --quiet b171c28 173bfb5` exits 0). The
  PR description said "**ADR-036** is `proposed`: merging this PR is the owner's acceptance of leaving Part H out
  of the tree." and "ADR-029 … 033 and ADR-035 are `proposed`; no spec is accepted by this PR." So the merge is
  recorded (ADR-037) as the acceptance of ADR-036 and of nothing else: ADR-029 … 033 and ADR-035 stay proposed,
  no spec is accepted, ADR-021 and ADR-022 stay proposed. `main` holds S1, S2, S3 and S5; S4 is not on `main`
  (its Tasks 5–6 wait on the owner's drive and clip, in `.worktrees/s4-phone-capture`). The spec branches `s2/…`,
  `s3/…`, `s4/…`, `s5/…` and `codex/new-approach` are not pushed.
- CI: the workflow `ci` has three jobs: `check (3.11)`, `check (3.13)`, `viewer`. Run 45103574756 (pull request,
  head `b171c28`), attempt 1, 2026-11-23 03:02 UTC: no job started; the annotation on each job read "The job was
  not started because recent account payments have failed or your spending limit needs to be increased." No step
  ran; this was an account state, not a test result. Attempt 2 (re-run of the failed jobs, started 03:10:55 UTC)
  did start on GitHub's `ubuntu-latest` runners: `viewer` passed (168 Vitest tests; `npm ci` reported 0
  vulnerabilities); `check (3.11)` and `check (3.13)` failed in the Test step, each with `2 failed, 979 passed,
  5 skipped, 1 deselected`. Lint and type check passed; the "CPU end-to-end" step did not run, because it follows
  Test. Run 45105149588 (push to `main`, `173bfb5`): the same result. `main` is red on CI at `173bfb5`. The owner
  merged while the two `check` jobs of attempt 2 were still in the Test step.
- The two failing tests are test defects that show only on the runner; no product code is involved.
  `tests/test_check_record.py::test_make_target_runs_check_first_then_the_record`: CI starts pytest with
  `make test`, so the test's child `make -n check-record` inherits `MAKELEVEL` / `MAKEFLAGS`, and GNU Make 4 prints
  `make[N]: Entering/Leaving directory` lines; the record line was then not the last line (`assert 9 == (11 - 1)`).
  `tests/test_edit_cli.py::test_edit_help_shows_the_dedicated_command`: on the runner (`GITHUB_ACTIONS` set) the
  help text is rendered with ANSI styling, which splits the option names, so `--edits` was not found.
- Fix: commit `c5a27c5` on the branch `fix/ci-linux-tests` (from `173bfb5`), tests only
  (`tests/test_check_record.py`, `tests/test_edit_cli.py`): the child `make` gets a clean Make environment and
  `--no-print-directory`; the help text is matched after the ANSI sequences are removed; no assertion is removed.
  Task review: 0 Critical, 0 Important, 4 Minor (deferred). Checked on GNU Make 4.4.1 in a container: the unfixed
  call gives the 11 lines of the CI failure, the fixed call gives 7 lines with the record line last. The branch is
  not pushed; the push and its pull request wait for the owner. Until it is merged, `main` stays red on CI.
- Corrections to earlier statements (the PR #3 description, and for the second also the entry of 2026-11-18):
  "S2's value goldens were compared on Darwin/arm64 only; that CI run will be the first on Linux." Not so:
  `tests/s2_golden.py::compare_values` skips off the recording platform by design; the 5 skipped tests of the CI
  runs are those value comparisons. On Linux only the structure of the goldens is checked
  (`test_golden_structure`); the values are still compared on Darwin/arm64 only. "`npm audit` reports 5
  high-severity advisories in `viewer/package-lock.json`": on 2026-11-23 both the CI install (`npm ci`) and a local
  `npm audit` in `viewer/` report 0 vulnerabilities; the lockfile did not change, the earlier count was read on
  2026-11-18.
- Checks: `make check` on `c5a27c5`: 986 passed, 1 deselected. Gate verdicts are unchanged: room 22 pass · 0 fail ·
  3 pending · 2 exception; garden 17 · 0 · 6 · 1; simroom 3 · 0 · 1 · 1.
- Next: push `fix/ci-linux-tests` and open its pull request on the owner's go-ahead; after a green CI run on
  `main`: `make check-record` for `M0.check_green`, then regenerate the acceptance reports; S4 Tasks 5–6 when the
  drive is mounted and the clip exists.
- Open: `M0.check_green` is still pending: `make check-record` needs a green CI run of the commit it records, and
  there is none yet. For the owner, unchanged: review of `.github/workflows/ci.yml` (the viewer job; the bundle-size
  warning of the build); `S3.locality_psnr` 37.81 dB against 40 dB `[estimate]` (logged, not binding); ADR-029 …
  033 and ADR-035; S3's amendments; S5-A10 (the frame-rate bench on the reference device); INT-1 (the timing of
  `make check`); the room evidence reads `name_objects` v7, made with Part H naming code that is not in the tree
  (ADR-036); the PRD sweep named in the entry of 2026-11-18.

## 2026-11-23 — PR #4 merged by the owner; CI green on `main`; `M0.check_green` recorded at `8f177d4`

- Done: the branch `fix/ci-linux-tests` (head `003cd30`: test fix `c5a27c5` + docs commit `003cd30`) was pushed on the
  owner's go-ahead on 2026-11-23 and opened as PR #4 against `main`. CI run 45109703263 (pull request, head `003cd30`)
  concluded success: `viewer` success; `check (3.11)` and `check (3.13)` each `981 passed, 5 skipped, 1 deselected`
  (1071.43 s and 1178.40 s); the step "CPU end-to-end" ran on CI for the first time and passed in both jobs. The
  5 skips are the S2 value goldens, which compare only on the recording platform (Darwin/arm64) by design. The owner
  merged PR #4 at 04:32:12 UTC: merge commit `8f177d4`, parents `173bfb5` and `003cd30`, its tree identical to that of
  `003cd30` (`git diff --quiet 003cd30 8f177d4` exits 0). The merge accepts no spec and no ADR. CI run 45112444538
  (push to `main`, `8f177d4`) concluded success: `viewer`, `check (3.11)` and `check (3.13)` success, each check job
  `981 passed, 5 skipped, 1 deselected` (782.83 s and 1329.53 s), "CPU end-to-end" success in both. `main` is green on
  CI at `8f177d4`; at `173bfb5` it was red (run 45105149588).
- The record: on the clean tree at `8f177d4` (branch `eval/check-green`) `make check-record` ran `make check` and wrote
  `out/validation/check-record.json`: commit `8f177d413f6fb49008bc4410eb45eec197e3c911`, `dirty: false`, local green,
  CI run 45112444538 with `check (3.11)`, `check (3.13)` and `viewer` success, `all_green: true`. The first attempt
  was stopped by its own 25-minute timeout at 43 % of pytest (the machine was loaded); the second ran to the end.
  I copied the record (not moved) to the evidence root, the main checkout's `out/validation/check-record.json`, the
  only write outside the work tree; both files have sha256
  `ca0a2b6e8092bfc0f31076c8d6d1fa22b013fedb44f0cac5dbeb98378b855be4`.
- The reports (regenerated on the clean tree at `8f177d4`, `generated.when` 2026-11-23 UTC, each `pending`, exit 2):
  room 22 pass · 0 fail · 3 pending · 2 exception → 23 · 0 · 2 · 2; garden 17 · 0 · 6 · 1 (8 not in scope) →
  18 · 0 · 5 · 1 (8); simroom 3 · 0 · 1 · 1 (28) unchanged. `M0.check_green` reads `pass` on room and garden and is not
  in scope on simroom. The gate counts only while `8f177d4` is HEAD at report time; a report regenerated at a later
  commit needs a new record for that commit. The room page was re-rendered with `world2 report --acceptance …`
  (its header names the new report; `docs/results/mipnerf360_room.json` is byte-identical).
- By hand: the README paragraph above "Quick start", the Status line and date of `docs/03`, the acceptance-reports
  row, the step-1 roadmap row, the owner-dependencies paragraph, the repository row and the date of `docs/05`, §7.1
  of S1 (rows S1-A10 and S1-A11) and the date, and "Current phase" of `CLAUDE.md`. S1-A10 moves to `met`: its text
  ("`make check` and `make e2e-cpu` green on a committed revision; CI green on 3.11 and 3.13") is covered by `make
  check` and `make e2e-cpu` on `8f177d4` and CI run 45112444538. S1-A11 stays `open` (pending: room
  `M1.ply_opens`, `M3.silhouette_alignment`; garden those two and `M1.resume_steps`, `M1.resume_psnr`,
  `M3.throughput`; simroom `M3.silhouette_alignment`). S1 stays built, not accepted.
- Correction of the record: the claim that a CI run would be "the first Linux run of S2's value goldens" (corrected in
  the entry before this one) also stands in two earlier entries. (1) The entry of 2026-11-18 "Local integration
  `int/v1.0`: S2 + S3 + S5 merged on S1, final review and fix wave, not pushed", in its "Open:" bullet: "S2's goldens
  are compared on Darwin/arm64 only (the first Linux CI run is the test)". (2) The entry of 2026-11-23 "`int/v1.0`
  pushed as PR #3; `main` merged in with the v1.0 tree kept, Part H not carried", in its "Next:" bullet: "the first CI
  run on Linux (also the first comparison of S2's goldens off Darwin/arm64)". Both are wrong for the reason given in
  the entry before this one: the values compare only on Darwin/arm64, and the 5 skips on CI are those comparisons.
  Those entries are not edited; this is the correction.
- Checks: `make check` on `8f177d4`: 986 passed, 1 deselected in 389.29 s (0:06:29), exit 0 (inside `make
  check-record`); `make e2e-cpu` exits 0 (acceptance simroom pass, 1 pass, 32 not in scope); `acceptance --verify`
  exits 0 on the three scenes; `docs-sync --check` current.
- Next: push `eval/check-green` and its pull request on the owner's go-ahead; S4 Tasks 5–6 when the drive is mounted
  and the clip exists.
- Open: the owner's `M1.ply_opens` attestation and a decision on `M3.silhouette_alignment`; the garden runs (resume,
  throughput) are unmade; the review of `.github/workflows/ci.yml` (the viewer job; the bundle-size warning);
  `S3.locality_psnr` 37.81 dB against 40 dB `[estimate]` (logged, not binding); ADR-029 … 033 and ADR-035 stay
  proposed; S3's amendments; S5-A10 (the frame-rate bench on the reference device); INT-1 (the timing of `make
  check`); the room evidence reads `name_objects` v7, made with Part H naming code that is not in the tree
  (ADR-036); the PRD sweep named in the entry of 2026-11-18. The spec branches and `codex/new-approach` are not
  pushed; `eval/check-green` is local.

## 2026-11-23 — INT-1: `make check` measured at 3 to 4 times the limit of NFR-2; `make check-fast` added; ADR-038 proposed

- Done: INT-1 timed `make check` on the clean merged tree `1699afc` (Darwin/arm64, 8 cores, machine not idle: load
  average 3.0 to 104 from other work). Five runs, each `986 passed, 1 deselected`: `make check` 1283 s, 745 s and
  430 s wall; pytest 375.75 s, 529.06 s, 425.49 s, 468.50 s (Node-free run) and 404.11 s (durations run). The best
  pytest time is 3.1 times the 120 s limit of NFR-2; no idle-machine figure exists. A Node-free run (`node`, `npm`,
  `npx` absent, `uv` present) exits 0, so the Node-free half of S5-A11 holds. Durations: 57 tests take 1 s or more
  (355.8 s), the other 929 about 48 s; `tests/test_blocked_motion_stage.py` takes 181.2 s. Built on the branch
  `chore/check-fast-tier`: `make check-fast` (lint, type check, `pytest -m "not gpu and not slow"`, docs-check) and
  `test-fast`; 68 more tests carry `slow` (call or fixture setup of 1 s or more; the marking rule is in ADR-038);
  three new tests (the `make -n check-fast` order, `make check` still plain pytest, the Node walk of `check-fast`).
  `make check`, `make test`, `make check-record` and CI are unchanged. ADR-038 (proposed) records the decision.
  By hand: NFR-2 in `docs/05-prd.md`, row S5-A11 and the Status line of `docs/specs/S5-browser-viewer.md`,
  `CLAUDE.md`, `README.md`, `AGENTS.md`. The PRD success-metric row "CPU checks" (target and source columns) follows
  NFR-2; only its "489 tests" count is left to a separate sweep.
- Checks: `make check-fast` three times, 46 s, 42 s and 43 s wall (pytest 41.71 s, 39.18 s, 39.99 s; load average
  16.4, 11.6, 8.7 before each), each `848 passed, 142 deselected`; Node-free `make check-fast` 44 s, exit 0; full
  `make check` at the end (load average 6.75 before): `989 passed, 1 deselected in 419.16 s`, 425 s wall, exit 0.
- Next: the owner decides ADR-038 (accept, alternative (a), or keep NFR-2 as written); the sweep of the "489 tests"
  counts in the PRD.
- Open: ADR-038 is proposed, so S5-A11 stays pending; no idle-machine time of `make check` exists;
  `tests/test_blocked_motion_stage.py` (181 s) could be sped up later (alternative (b)); the other open items of the
  entry before this one are unchanged.

## 2026-12-04 — S4 own-place capture: `living_room` built and run on the T4; acceptance `fail`; ADR-039 proposed

- Done: spec S4 is built and reviewed on the branch `s4/phone-capture` (Tasks 1–12 of
  `docs/superpowers/plans/2026-11-16-s4-phone-capture.md`, each with its own review; not pushed, not merged, not
  accepted). Code: pre-flight `world2 capture-check` with the checks `soft_run`, `orientation` and, for several
  clips, `join`; the lens step with the `focal_aspect` stop; the registration gate with a per-clip report; several
  clips as one source (`capture.source.paths`); the S4 report and its five logged gates; the local promote of a
  capture as its own private dataset; the T4 stage `reloc_real`; during the run, three proxy fixes (below).
  Documents: the runbook `docs/runbooks/phone-capture.md` §10 (four recordings, the capture of record, the chain on
  Kaggle), `docs/03` §4.8, the spec's status and §7, `docs/05` step 4, the glossary, ADR-039.
- Capture: four recordings of the owner's living room. The first (2026-11-24, three clips at three heights),
  the re-take (2026-12-01) and the third (2026-12-02) did not give a capture of record: the first and the re-take
  were portrait, against the guide; the re-take and the third failed pre-flight on overlap; their mappings
  registered 0.648, 0.501 and 0.48 of the frames, so the pre-flight warnings were right each time. The fourth
  (2026-12-03, landscape, chest height, two of its four clips: `IMG_1820`, `IMG_1821`) is the capture of record:
  pre-flight `warn` on `soft_run` (longest 5.7 s against 2.0 s `[estimate]`), accepted (S4-A7) because the mapping
  registered 0.9262 of 610 frames in one model. Owner statements that nothing sensitive is in view: 2026-11-24,
  2026-12-01 and 2026-12-03; the last covers what was uploaded. The third recording has none and nothing made from
  it was uploaded. One height, not three: every loop of the capture of record is at chest height (owner,
  2026-12-01 and 2026-12-03).
- Chain on the free T4 (2026-12-03 and 2026-12-04): recon, proxy (third session), name_objects, rollouts,
  reloc_real, jepa_features, jepa_train, jepa_plan_eval, eval; acceptance `fail` (16 pass, 1 fail, 6 pending,
  1 exception, 9 not in scope), page `docs/results/living_room.md` (numbers only, `private: true`).
- The two failures. Binding `M4.planning` reads 0.0, a reading from zero episodes: the evaluation requested 20 goals
  and skipped all 20 in every arm, so no episode ran. Measured in a local diagnosis (2026-12-04): the coverage mask
  blocks 63.6 % of the robot's 0.1 m grid and at the stage's 0.35 m inflation 0.72 m² of free floor is left, in six
  pieces. Ruling (2026-12-04): a measured result of this place; nothing tuned, no re-run. Logged
  `S4.real_reloc_position` reads 0.2242 m against 0.1 m `[estimate]`; the rendered control reads 0.2316 m, so the
  limit as written measures the search from an offset start; ruling (2026-12-04): no re-run with `gain_offset`.
  Rotation 3.299° passes.
- Caveats on passes. The M4 gates that pass (`M4.latent_gain` 0.3798, `M4.pose_error` 0.06706 m,
  `M4.critic_auroc` 0.8404, logged `M4.blocked_auroc` 0.9599) were measured on rollouts confined to those small
  pieces of floor. `M2.mjcf_settles` passes, but object 51 moves 1.489 m and object 25 moves 0.114 m during the
  settle check.
- GPU: `S4.gpu_hours` 2.254 of 6 (logged pass, the report's rule). Beside it, not in it: the two failed proxy
  sessions, 435.1 s (kernel v1, out of memory) and 598.7 s (kernel v2, settle check failed), 0.2872 h together.
  Kaggle's quota read 0.00 h used on 2026-12-03 and 2.67 h used, 27.33 h left on 2026-12-04.
- Failed proxy sessions and fixes. v1: the floor fit found no plane on the thinly seen floor (11 inliers), the metric scale came
  out at 0.077 and `main_cluster`'s pair list ran out of memory; fixed by the thin-floor path
  (`7f95613`) and a bounded-memory `main_cluster` with the same result (`923195e`). v2: object 46, dynamic,
  overlapped the smaller static object 27 and was launched out of the room, because the overlap pass skipped every
  neighbour of smaller volume, against its docstring and `docs/01` §6 (local diagnosis, 2026-12-04); fixed by the
  overlap rule (`4814eeb`: a dynamic box that overlaps a
  neighbour by more than 3 cm on every axis is fixed, whatever the sizes; of two dynamic boxes both are fixed). On a
  future proxy run of `mipnerf360_room`, object 11 becomes static; no stored evidence was re-run.
- Task 5, the rehearsal on a registered flat Insta360 clip (`5079b5a`): 252 of 252 frames registered at 0.527 px,
  but the fit read fy 4.41 times fx, which gave the `focal_aspect` stop (ruling 40); its pre-flight took 239–252 s
  against the two-minute `[estimate]`. The owner has not looked through that clip; it was not uploaded and its
  capture is never promoted.
- Checks: `make check` on the Task 11 head `6cdf205`: 1151 passed, 1 deselected; `make docs-check` and
  `make e2e-cpu` on the documents commit of this entry. The older acceptance reports were not regenerated.
- Next: the owner reads ADR-039 and decides the four S4 thresholds and the two planning questions; the branch's
  final review and fix wave (the open code items below); then the merge of `s4/phone-capture` on the owner's word.
- Open: for the owner, ADR-039 (thresholds; the form of `S4.real_reloc_position`; a proxy that leaves drivable
  floor in a cluttered real room; an evaluation that reports "not measurable" in place of 0.0 from zero episodes);
  the scale check against a taped length (`S4.scale_error`, v1.1); a second own place (v1.1). Code items for the
  fix wave (no verdict changes): a skipped goal leaves no log line and the stage ends done on zero episodes; no
  stage reports the free floor; `random_navigation_timeline` records `astar` when no path was found; `run_real_reloc`
  has no budget check; `run_colmap` must empty `sparse/` first; the proxy manifest reads done when `sim_sanity`
  fails; manifests carry `started` equal to `finished`.

## 2026-12-05 — S4 final review and its one fix wave: `sparse/` cleared, promote guard, `reloc_real` budget

- Review: the whole-branch review of `s4/phone-capture` against `2471a41` found 0 Critical, 3 Important and
  15 Minor; verdict "with fixes". One fix wave (W1–W9) followed, on the branch, not pushed or merged. No
  acceptance report or results page was regenerated, no threshold changed, and nothing ran on a real scene.
- W1, `run_colmap`: it now removes `database.db*`, `sparse/` and the stage-level `cameras.json`, `points.npz` and
  `colmap_info.json` of an earlier run first, then writes each model once: the best in `sparse/0`, COLMAP's model 0
  in the best model's folder. `colmap_info.json` gains `best_model_index` and `sparse_folders` (folder → COLMAP's
  index). The four stale folders of 2026-12-03 were moved by hand at the time (runbook §6); the code now does it.
- W2, `promote --from-dir`: `--subdir` and `--suffix` are refused before anything is copied; the search finds any
  absolute local path (home, `/Users`, `/home`, `/Volumes`, `/private`, `/mnt`, `/media`, a Windows drive), not a
  URL, a `/kaggle/` path, a relative path or a fraction; `.yml` is searched; `colmap/database.db*` is left out; a
  malformed manifest names the file.
- W3, `reloc_real`: it asks the time budget before each frame, writes `real-reloc.progress.json` atomically after
  each, resumes from it (its own folder or an input root, matching key only) and gives the uninterrupted record. A
  record short of frames has `status: partial`, `n_done`, `partial_arms`, empty `arms` and null medians, so the two
  S4 gates read pending; the manifest is `partial`; the page says so. A complete record only gains `n_done`; the
  pulled `living_room` record and every committed report stay as they were.
- W4–W7: the `living_room` evidence-map comment says where the failed sessions' GPU time is stated and names
  `attempts/name_objects-v1/`; `capture-check` exits 2 on an unknown capture id or a missing clip (1 stays a check
  fail); `rehearsal_flat.yaml` says at its top that it records the refused Task 5 run and a new run needs
  `camera_model: RADIAL`; the plan evaluation logs how many goals it skipped and when no episode remains (log only).
- W8–W9, documents: `docs/01`, `docs/02`, `docs/03`, both runbooks, the S4 spec §9 (one row per item left for
  later with a trigger), ADR-039 (one sentence: the search ended closer than it started in 15 of 40 frames real,
  13 of 40 control; median 0.1917 m at the start, 0.2242 m real and 0.2316 m control at the end), the
  `settle_mobility` docstring, the `living_room` scene comment (0.648, 0.501). The planning diagnosis of
  2026-12-04 is kept at `out/diagnosis/living_room/plan-eval-free-floor/`; the overlap-rule diagnosis text was
  not kept.
- Checks: `make check` on the fix-wave tree: 1211 passed, 1 deselected; `make e2e-cpu` passes; `make
  docs-check` reads no stale block.
- Left for later, bound to a trigger (S4 spec §9): before another scene runs the chain, what a zero-episode plan
  evaluation reports (ADR-039), the free floor of the robot grid, `random_navigation_timeline` recording `astar`
  with no path; before a private scene runs `edit` or the refiner, the media filter covers only "All metrics";
  before `reloc_real` runs on a scene whose recon was pushed with overrides, it reads recon's file config; before
  the next eval run, 20 bare `NaN` in the report JSON, the "not found" list naming stages outside the chain, the
  constant start-offset sentence with copied arm names; once, `run_colmap` with real pycolmap (Kaggle session or
  marked slow test).
- Left for later, no trigger: lens leftovers (review Minor 11); floor-fit leftovers (Minor 12); setting and
  pre-flight items of the ledger; manifests with `started` equal to `finished`; the `--from-dir` paragraph sits
  under "Resuming a partial stage" in `docs/runbooks/kaggle-run.md`; stale dated room rows in `docs/05` §5 and §9;
  the proxy manifest reads done while an object moves in the settle check (the owner decides with ADR-039).
- Re-review of the fix wave (`2471a41..ee2d23f`, the one scoped re-review): every item W1–W9 addressed, no
  Critical or Important breakage. Three Minor items are parked, not fixed (there is one fix wave): (1) the
  `reloc_real` resume key names the scene, the renderer, the frame names and the settings but not the map, and
  `real-reloc.progress.json` stays after a complete run, so a re-run in the same workspace after a new proxy,
  recon or capture (or with an earlier `reloc_real` output mounted as an input) takes the old rows and writes
  them as a new record; before any such re-run, delete the progress file or fix the key (S4 spec §9). The pulled
  `living_room` record was made before this code and is not affected. (2) `docs/01` §6.5.2 does not list the
  manifest metric `complete`. (3) The "Latest checks" sentence of `CLAUDE.md` names the tree, not a commit.
  `make check` was run again on `ee2d23f`: 1211 passed, 1 deselected, no stale block.
- This entry supersedes the sentence "Code items for the fix wave" of the 2026-12-04 entry, which stays as written.
- Next: the owner reads ADR-039 and the review; the merge of `s4/phone-capture` on the owner's word.

## 2026-12-07 — ADR-038 accepted with corrections (ADR-040); ADR-039 split (ADR-041 accepted, ADR-042 proposed); evaluation validity fixed (ADR-043)

- Instruction: the owner's message of 2026-12-07 after the review of ADR-038, ADR-039 and the `living_room`
  evaluation. It accepts ADR-038 with corrections, splits ADR-039 into observations and decisions, and orders
  the evaluation fixes. It forbids a merge into `main`, a push, a GPU job, an upload and any regeneration of
  stored evidence. None of those was done.
- Tree: branch `int/s4-adr-038-039` in `.worktrees/int-s4`, made from `chore/check-fast-tier` (`ee3e568`) with
  `s4/phone-capture` (`57decc5`) merged in (`b02aec2`). Commits on it: `63f7704`
  (evaluation fixes, ADR-041, 042, 043), `7e88ef4` (slow marks, ADR-040, tier documents), then this entry. The
  main tree, `.worktrees/int-v1` and `.worktrees/s4-phone-capture` are as they were.
- ADR-040 (accepted): `make check-fast` is the edit loop and carries NFR-2's limit of 2 minutes; `make check`,
  `make test`, `make check-record` and CI stay the full CPU suite, and the Darwin/arm64 value goldens of S2 stay
  in the local full run. It withdraws "this cannot close a gap of 3 times" (faster fixtures stay an open
  option) and replaces the undo clause (targets, the 140 marks added for the tier, two tests, the documents,
  NFR-2, the reading of S5-A11). ADR-038 keeps its text, with a note.
- Fast tier with S4 integrated: 81 `@pytest.mark.slow` lines added (43 on six S4 test files, 25 on the tests of
  the evaluation fixes, 13 after two profiles of the tier). 1340 tests collected, 1339 run by `make check`, 1111
  in the fast tier, 228 slow. `make check-fast`: 72 s, 40 s and 40 s wall (pytest 67.10 s, 36.83 s, 37.15 s;
  1-minute load average 18.6 → 18.7, 18.7 → 13.1, 13.1 → 10.6), and 40 s with `node`, `npm` and `npx` absent
  from `PATH` (load 9.3 → 7.6); Darwin/arm64, 8 cores, machine not idle. Reading taken under load, the
  orchestrator's: a test is marked when it met the 1 s rule in every profile; 68 tests met it in one or two of
  three profiles and are not marked (41 of them only through the fixture `viewer_ws`: 1.21 s, 0.77 s, 0.36 s).
  ADR-040 lists them and leaves the stricter reading to the owner.
- ADR-039: its text is kept and it stays `proposed` as written, with a note that it is split. ADR-041 (accepted)
  is the measurement record of the one `living_room` run: provenance, the failed attempts, the controls, the
  limits and the recorded acceptance `fail`. It accepts neither S4 nor a threshold and promotes no logged gate.
  It corrects one reading: the rendered control fails as the photos do, so the error cannot be put on the
  photos alone; that does not show that the capture has no effect. ADR-042 (proposed) holds the decisions: the
  changes that keep behaviour apart from the contract changes (capture, report, proxy), GPU accounting, the
  floor fit, and the overlap rule with its effect on future physics (`mipnerf360_room` object 11 becomes
  static on a re-run), compatibility, validation and rollback steps.
- ADR-043 (accepted) and its code: `M4.planning` is judged only on 20 completed goals (`count_key`,
  `min_count` in `configs/gates.yaml`), else `pending` with a reason; the threshold stays 0.5. The planning
  block counts requested, sampled, completed, sampling-skipped and budget-unexecuted goals; with no completed
  goal every rate is `null` with `not_measurable_reason`. The stage writes `planning_status` and is `partial`
  on a budget cut. `real-reloc.progress.json` is schema `/2`, keyed by a fingerprint of the images, cameras,
  `splats.pt`, `scene_program.json` and the effective settings (recon settings read from the producing
  manifest when it states them); legacy and unequal checkpoints are rejected with a logged reason. Reports are
  strict JSON (`null` for NaN and infinite values, `nonfinite_nulls`); the real-photo text and arm labels come
  from the record; `gpu_hours` separates stages outside the declared chain from declared stages that are
  missing, and keeps its definition; the scoreboard shows the largest move during the settle (object 51,
  1.489 m on `living_room`) as information, with no new gate.
- Stored evidence: nothing under `docs/results/` changed (`git diff --stat b02aec2 HEAD -- docs/results` is
  empty). `living_room.acceptance.json` keeps `fail` and 0.0 for `M4.planning`, and `living_room.json` keeps its
  20 `NaN`. On the same evidence the new code reads the scene `pending` (checked in a scratch directory with
  `--no-docs`); only an explicit `make acceptance SCENE=living_room` by the owner writes that.
- Judgment calls to confirm: (1) a planning run whose goals were all skipped at sampling writes a `done`
  manifest with `planning_status: not_measurable`; `partial` is kept for budget cuts (alternative in ADR-043).
  (2) the slow marks follow the lowest time over the profiles (ADR-040).
- Checks, all on this machine (Darwin/arm64, 8 cores, not idle): targeted runs while building (the three new test
  files, the acceptance, stage, report and re-localisation tests, the tier tests) pass. On `7e88ef4`: `make check`
  exits 0 in 486 s wall, ruff and mypy clean (126 source files), `1339 passed, 1 deselected in 483.26s`, no
  stale generated block (1-minute load 11.1 at the start, 8.6 at the end); `make e2e-cpu` exits 0 in 158 s wall
  and reads `acceptance simroom: pass`, and its `report.json` and acceptance report parse as strict JSON.
  `make check-fast`: the times above, each run `1111 passed, 229 deselected`. After this entry: `make lint` and
  `make docs-check` on the final commit.
- Not claimed: no new `living_room` measurement, no GPU validation, no acceptance of S4 or S5. Limits as built:
  the headline planning run has no stop check between goals (the `partial` path is tested by injecting a
  stop); stage `metrics.json` files may still hold NaN (only reports are strict); a gate reason can read "got
  nan"; nothing enforces the 1 s rule or the 2-minute limit; no idle-machine time exists.
- Next: the owner reads ADR-042 (proposed) and decides its groups; says whether the empty planning run is
  `done` or `partial` and whether the 68 near-limit tests are marked; then the merge of `int/s4-adr-038-039`
  (or of its parts) on the owner's word, `make check-fast` timed on `main` after it (S5-A11), and
  `make acceptance SCENE=living_room` if the stored reading is to be replaced.

## 2026-12-07 — ADR-042 reviewed; ADR-044 (proposed) supersedes it
- **Done:** the owner asked for a review of ADR-042, then for its eight findings to be fixed in a superseding
  proposed ADR. ADR-044 (proposed) restates every item of ADR-042 in three parts: A, the two changes that keep
  behaviour; B, four decisions the owner may take one by one (B1 capture and report rulings, B2 GPU
  accounting, B3 the thin-floor path, B4 the overlap rule), each with its reach, how it can fail, a complete
  rollback and a recommendation; C, the open questions of ADR-042's group 3, unchanged. ADR-042 keeps its
  text and heading, with a note of supersession under it. Documents only: no code, gate, threshold, config or
  stored report changed.
- What ADR-044 adds over ADR-042, by finding: (1) the rollback of the overlap rule is six places by hand, not
  `git revert 4814eeb` (its `objects.py` and `docs/01` hunks no longer apply in reverse); (2) the thin-floor
  path can stop the proxy stage with a `ValueError` the earlier fallback never raised, and has its own
  refinement; (3) `S4.gpu_hours` reads `gpu_hours.total` alone, so a declared GPU stage with no manifest can
  leave it `pass`; a rule is proposed and not built (judge only when `gpu_hours.missing` is empty); the twelve
  counted stages and the four names in `NOT_IN_CHAIN` are stated; (4) a recommendation on each of B1 to B4
  (accept as built; build the `S4.gpu_hours` rule before that gate is ever binding); (5) the room's object 11
  with figures; (6) reach, compatibility and rollback of rulings 40 and 42 (clip and photo scenes only; not
  fetched scenes, not SimRoom); (7) the census with the path and SHA-256 of each program read, the garden's
  marked as a `name_objects` program; (8) five gates added, four thresholds measured; proxy v2 wrote
  `sim_sanity.ok` false under a manifest that reads `done`.
- Local checks (CPU, this machine, stored programs under the main tree's `out/`, read only; indications, not
  gate evidence): object 11 of `mipnerf360_room` (dynamic) overlaps the smaller static object 29 by 0.152,
  0.528 and 0.040 m, the case the earlier pass skipped. Settle check on the stored room program, 2 s: as
  stored `ok` true, 9 dynamic, object 11 moves 0.3844 m (equal to the stored `sim_sanity`); with object 11
  static, and with the present pass over all objects, `ok` true, 8 dynamic, and the moves above 1 cm are
  object 52 (0.198 m) and object 12 (0.0187 m). The pass is not idempotent on a stored program (it raises
  object 43 by 0.1497 m), so a census is not a re-run.
- Two statements of the review are corrected in ADR-044: the thin path does have a least-squares refinement
  of its own (at most four rounds inside the window); the room's floor path cannot be closed from stored
  inputs (no recon means in the capture frame and no capture cameras under `out/`), so it stays `[verify]`.
- Checks: `make docs-check` and `make lint` on the commit of this entry. No test was run again: no code changed.
- Not claimed: no new `living_room` measurement, no GPU validation, no acceptance of S4; nothing accepted by
  ADR-044.
- **Next:** the owner decides B1, B2, B3 and B4 of ADR-044, says whether the `S4.gpu_hours` rule is to be
  built, and answers part C. The earlier open items stand (the all-skipped planning run `done` or `partial`,
  the 68 near-limit tests, the merge of `int/s4-adr-038-039`, S5-A11).
- **Open threads:** the room's floor path (`[verify]`: a room proxy re-run from this tree, or its recon and
  capture outputs pulled from Kaggle); the garden's census row rests on a `name_objects` program `[verify]`;
  whether the fourth recording registers under COLMAP's default mapper options was not measured `[verify]`.

## 2026-12-09 — ADR-044 B1 to B4 accepted (ADR-045); the `S4.gpu_hours` completeness rule built
- **Done:** the owner accepted B1, B2, B3 and B4 of ADR-044 and asked for the rule proposed in B2 to be
  built. ADR-045 (accepted) records it; ADR-044 keeps its text and its heading (`proposed`, because its part C
  is open), with a note under it. Accepted: the capture and report rulings 24, 26, 28, 31, 32, 34, 39, 40, 41
  and 42; the GPU accounting definition; the thin-floor path with its stop; the overlap rule for every scene,
  with no config key. Not accepted: S4, any threshold, any change of a logged gate to binding.
- **Built:** `S4.gpu_hours` is judged only on a complete sum. The register entry carries
  `missing_key: gpu_hours.missing` (a new optional field; numeric comparator, no wildcard). An empty list is
  judged against 6.0 as before; a list that names a stage is `pending` ("incomplete sum: no manifest with
  metrics.seconds for …"); a null list is `pending` ("no declared chain"); a list that cannot be read is
  `pending` with the reason. The partial sum stays visible. For a report older than the key the acceptance step
  splits `gpu_hours.not_found` by the evidence map's `stages` and records where the list came from. The gate's
  block gains `missing`; the acceptance page and the generated blocks print the condition. Unchanged: the
  comparator, the threshold, `binding: false`, the gate's text and scope, and `gpu_hours()` in
  `src/world2/eval/report.py`. Files: `src/world2/eval/gates.py`, `acceptance_report.py`, `docs_sync.py`,
  `configs/gates.yaml`, `tests/test_gpu_hours_complete.py` (40 tests), one reworked test in
  `tests/test_s4_report.py`; documents `docs/01` §6.5, `docs/03` §2 and §4.8, S4 spec (Status, §6.5, S4-A10),
  `docs/05` row 4, `README.md`, `CLAUDE.md`, `memory/GLOSSARY.md`.
- Stored evidence: nothing under `docs/results/` changed (`git status --short docs/results` is empty). A test
  reads the stored `docs/results/living_room.json` against `configs/evidence/living_room.yaml` under the
  rule: the five stages under `not_found` lie outside the declared chain, so the gate reads pass at 2.2538.
  That is a reading of stored evidence on the CPU, not a new measurement.
- Review (independent subagent, before the commit): no blocking defect, the six hard constraints hold, eight
  findings. Fixed: (1) ADR-045's "To undo" named too few tests and documents; (2) a value read under a gate
  exception was not held to the completeness condition (latent: no exception exists for the gate), now it is,
  on the exception's own evidence file; (3) ADR-045 said the score cell shows the reason only for an incomplete
  sum, it shows it whenever a value was read and not judged; (4) the reason said "no manifest" also for a
  manifest without `metrics.seconds`, so it now reads "no manifest with metrics.seconds" (it adds two words to
  the wording ADR-044 proposed; stated in ADR-045), and limit (c) says a manifest with seconds counts whatever
  its `status`; (6) tests for the exception path, a key without a parent and an evidence map without stages;
  (7) `docs/03` §4.8 no longer calls 2.254 "the whole sum". Not built: (5) comparing the report's
  `gpu_hours.chain` with the map's `stages` (kept as limit (a) of ADR-045); (8) a pointer in the runbook §10.
- Checks, on this machine (Darwin/arm64, not idle: 1-minute load 82 near the start, 8 at the end): `make check`
  on the final tree exits 0, ruff and mypy clean (126 source files), `1379 passed, 1 deselected in 416.32s`,
  no stale generated block. 1379 is the 1339 of `7e88ef4` plus the 40 new tests. An earlier full run was
  stopped before the review fixes and is not a result.
- Not claimed: no new `living_room` measurement, no GPU validation, no acceptance of S4. Nothing pushed or
  merged, no GPU job, no upload, no stored report made again.
- **Next:** the owner answers part C of ADR-044 (the four measured thresholds, the form of
  `S4.real_reloc_position`, drivable floor, a displacement criterion for `M2.mjcf_settles`); the earlier open
  items stand (an all-skipped planning run `done` or `partial`, the 68 near-limit tests, the merge of
  `int/s4-adr-038-039`, S5-A11, `make acceptance SCENE=living_room` if the stored reading is to be replaced).
- **Open threads:** limit (a) of ADR-045 (a map whose `stages` changed after a report was written is not
  detected for a report that carries its own list); the same exception-path gap exists for `count_key`
  (ADR-043; no exception is registered for `M4.planning`), seen and not changed here; ADR-044's `[verify]`
  marks stand (the room's floor path, the garden's census row, the fourth recording under COLMAP's default
  mapper options).

## 2026-12-10 — PR #5 merged by the owner; CI green on `main`; `M0.check_green` recorded at `91d6b75`

- Done: PR #5 (`int/s4-adr-038-039`, head `192d73f`, 51 commits over `8f177d4`: `eval/check-green`,
  `chore/check-fast-tier`, `s4/phone-capture` and the work of ADR-040, 041, 043 and 045) was pushed on 2026-12-10. CI
  run 48470674808 (pull request, head `192d73f`) concluded success: `viewer` success; `check (3.11)`
  `1374 passed, 5 skipped, 1 deselected` (1437.31 s) and `check (3.13)` the same (752.39 s). The owner merged PR #5 at
  05:57:30 UTC: merge commit `91d6b75`, parents `8f177d4` and `192d73f`, its tree identical to that of `192d73f`. The
  merge accepts no spec; ADR-040, 041, 043 and 045 were accepted before it (2026-12-07, 2026-12-09) and are now on
  `main`; ADR-044 part C stays open, and ADR-029 … 033 and ADR-035 stay proposed. CI run 48483506550 (push to `main`,
  `91d6b75`, attempt 1) concluded success: `viewer` (05:57:59 UTC), `check (3.13)` (06:25:06 UTC,
  `1374 passed, 5 skipped, 1 deselected`, 1417.52 s) and `check (3.11)` (06:28:47 UTC, the same counts, 1590.91 s),
  "CPU end-to-end" success in both.
- The record: on the clean tree at `91d6b75` (branch `eval/record-after-pr5`) `make check-record` ran `make check`
  (`1379 passed, 1 deselected in 413.54s`, ruff and mypy clean, generated blocks current; exit 0, 423 s wall) and
  wrote `out/validation/check-record.json`: commit `91d6b7576a67348c1934c6b365b29e19b60e42ba`, `dirty: false`, local
  green, CI run 48483506550 with `check (3.11)`, `check (3.13)` and `viewer` success, `all_green: true`.
  `make e2e-cpu` exited 0 on the same tree (acceptance simroom pass, 1 pass, 37 not in scope). In the evidence root,
  the main checkout's `out/validation/`, the record for `8f177d4` was kept as `check-record.8f177d4.json` (sha256
  `ca0a2b6e8092…`) and `check-record.json` was replaced by the new record (sha256 `f653f329b…`); these were the only
  two writes outside the work tree.
- The reports (regenerated with `--require-clean` on the clean tree at `91d6b75`, `generated.when` 2026-12-10 UTC,
  each `pending`, exit 2; pass · fail · pending · exception, not in scope in brackets):
  room 23 · 0 · 2 · 2 (0) → 23 · 0 · 2 · 2 (5); garden 18 · 0 · 5 · 1 (8) → 18 · 0 · 5 · 1 (13);
  simroom 3 · 0 · 1 · 1 (28) → 3 · 0 · 1 · 1 (33). No verdict changed. The new not-in-scope rows are the five S4
  gates (no `capture`, `reloc_real` or `scale_check` stage); `M4.planning` now carries its `count` block (ADR-043;
  20 of 20 on room and garden); `M0.check_green` reads `pass` on room and garden for `91d6b75` and is not in scope
  on simroom. The record counts only while `91d6b75` is HEAD at report time: a report made at any later commit
  reads `M0.check_green` `pending` until a record is made there.
- The room page was re-rendered with `world2 report --acceptance …` (evidence root `out`, relative): its header names
  the report of 2026-12-10 at `91d6b75`, and the two rows "largest move during the settle" (M2 proxy, M3 rollouts)
  appear, from `SETTLE_MOVE_METRIC` of `63f7704`, now on `main`; `docs/results/mipnerf360_room.json` is unchanged
  (sha256 checked).
- Test: `test_stored_acceptance_reports_render_without_count_text` (`tests/test_planning_validity.py`) read the stored
  reports as they stood at `63f7704`; reports made under ADR-043 carry the `count` block, so it failed on the
  regenerated reports. On the controller's ruling it was replaced, in its own commit before the reports, by two tests
  of the property: a stored report with every `count` block removed renders no count text, and an `M4.planning` gate
  with a `count` block renders `on `planning.n_goals` >= 20 (20)`.
- Fast tier and S5-A11: `make check-fast` on the clean tree at `91d6b75` (2026-12-10, 14:17 to 14:19 local) took 39 s,
  38 s and 37 s wall, each exit 0 with `1151 passed, 229 deselected` (pytest 35.74 s, 35.27 s and 34.45 s), and 38 s,
  exit 0, with `node`, `npm` and `npx` absent from `PATH` (35.03 s); the 1-minute load average fell from 3.66 to 3.07
  (15-minute 13.79 to 11.99). `test_make_check_needs_no_node` passes. S5-A11 is met (box ticked, §6.1 row); S5 stays
  built, not accepted. Four earlier runs (45 s, 43 s, 42 s and 38 s, exit 2, `6 failed, 1145 passed`) ran on a tree
  where only the three reports had changed, before the generated blocks and the test above: an invalid ordering, not
  the S5-A11 result.
- By hand: the README paragraph above "Quick start"; the Status line and date of `docs/03`; in `docs/05` the
  acceptance-reports, Repository and CPU-checks rows, the rows of steps 1, 3, 4 and 5, the owner-dependencies
  paragraph and the date (the rows of steps 3 and 5 said "merged locally on `int/v1.0`" and now say on `main` since
  PR #3); §7.1 of S1 (S1-A10 stays met, its evidence moved to `91d6b75` with the HEAD-only limit; S1-A11 stays open,
  same pending gates) and the date; the Status and date of S4; the Status, the S5-A11 box and row and the date of S5;
  "Current phase" of `CLAUDE.md`. S1 stays built, not accepted; S4 is not accepted and every S4 gate stays logged.
- Checks: `make check` on the final tree (2026-12-10) passes: ruff, format and mypy (126 source files) clean,
  `1380 passed, 1 deselected` (435.99 s of pytest, 439 s wall; no test skipped, so `test_make_check_needs_no_node`
  ran), docs-sync current. `world2 acceptance --verify` reads every evidence file unchanged for room, garden and
  SimRoom (exit 0), and `docs-sync --check` reads every generated block current.
- `living_room`: its report was not made again in this branch. The stored report (`fail`, made at `3f2153a`) is
  kept; replacing that reading is the owner's act.
- Next: the push of `eval/record-after-pr5` and its pull request, on the owner's go-ahead;
  `make acceptance SCENE=living_room` if the stored reading is to be replaced (owner's act).
- Open: the owner's `M1.ply_opens` attestation and a decision on `M3.silhouette_alignment`; the garden runs (resume,
  throughput) are unmade; ADR-044 part C (the four measured thresholds, the form of `S4.real_reloc_position`, drivable
  floor, a displacement criterion for `M2.mjcf_settles`); an all-skipped planning run `done` or `partial`; the 68
  near-limit tests; limit (a) of ADR-045; the exception-path gap for `count_key` (ADR-043); ADR-044's `[verify]`
  marks; S5-A10 (the owner's bench). The spec branches and `codex/new-approach` are not pushed;
  `eval/record-after-pr5` is local.

## 2026-12-10 — PR #6 and PR #7 merged by the owner; `M0.check_green` recorded at `9b66c11`

- Done: PR #6 (`eval/record-after-pr5`, head `2af05c1`; the record for `91d6b75` and the reports made with it) was
  merged by the owner on 2026-12-10 at 08:40:01 UTC, merge commit `0f03d71`; CI run 48506770406 (push to `main`,
  `0f03d71`) succeeded. No record was made at `0f03d71`. Cleanup the same day, on the owner's go-ahead: the six
  worktrees (`int-s4`, `int-v1`, `s2-blocked-motion`, `s3-object-edit`, `s4-phone-capture`, `s5-browser-viewer`) were
  removed after their git-ignored data was moved to `out/worktree-archive/2026-12-10/<worktree>/`; the merged local
  branches were deleted, the remote branches are untouched, and the main checkout is on `main`.
- PR #7 (`fix/deferred-findings`, head `4a9093a`, 10 commits over `0f03d71`; "Fix: deferred review findings (report
  overwrite guard, yaw_noise default, paired AUROC, blocked decide episode binding)") fixes five findings deferred
  from the reviews of PR #5 and PR #6:
  - `world2 report` exits 2 before writing when its page or the `.json` beside it is any file it reads (`--json`,
    `--acceptance`, `--evidence-map`, metrics, manifests, the scene file, the configs it loads); paths are compared
    after `Path.resolve()` and by `os.path.samefile` (`ac1485b`, `ee87cf3`; runbook §4, `366bd5c`).
  - `planning_success` takes its `yaw_noise` default from `STAGE_POLICY_DEFAULTS` instead of a second copy (0.8); a
    scan of the package's AST guards against a numeric copy; S2 goldens unchanged (`78553f9`, `a8ca63f`).
  - `bootstrap_auroc(..., *, paired=False)`: equal length no longer implies pairing; the edit critic passes
    `paired=True`, so the stored room `-s3demo-v2` `critic.auroc` is reproduced exactly (`9582773`; `docs/01` §6.6).
  - Blocked decide binds the episode list the run drew (`tuning_episodes.json` or `evaluation_episodes.json`): an arm
    whose goals are not that list, in order, is refused, and with two or more complete arms `eval_result.json` must
    read `pairing: ok`; the recorded eval-v1 decision is byte-equal (`51f7a76`, `c1eb2da`; S2 §6.6 corrected, reflowed
    in `4a9093a`).
  - `blocked_motion._resolve_pull` is the public `resolve_pull`, behaviour unchanged (`71fa36c`).
- PR #7 had one review (0 Critical, 1 Important, 5 Minor) and one fix round. CI run 48548687193 (pull request)
  succeeded: `viewer` success; `check (3.11)` `1393 passed, 6 skipped, 1 deselected` (1395.75 s) and `check (3.13)`
  the same (1408.83 s); the sixth skip is the case-variant test of the report guard, which skips on a case-sensitive
  file system. The owner merged PR #7 on 2026-12-10 at 15:40:59 UTC: merge `9b66c11`, parents `0f03d71` and `4a9093a`,
  its tree identical to that of `4a9093a` (`git diff --quiet 4a9093a 9b66c11`, exit 0). No measurement, gate,
  threshold, evidence map, exception, attestation or stored report changed; the merge accepts no spec and no ADR. CI
  run 48583409484 (push to `main`, `9b66c11`) concluded success: `viewer` (15:41:31 UTC; Vitest 168 passed),
  `check (3.11)` (16:00:03 UTC, `1393 passed, 6 skipped, 1 deselected`, 979.23 s) and `check (3.13)` (16:04:23 UTC,
  the same counts, 1195.02 s), "CPU end-to-end" success in both.
- The record: on the clean tree at `9b66c11` (branch `eval/record-after-pr7`) `make check-record` ran `make check`
  (`1399 passed, 1 deselected in 455.08s`, ruff and mypy clean, generated blocks current; exit 0, 482 s wall) and
  wrote `out/validation/check-record.json`: commit `9b66c1146f8d7c0de1a1b7c134357e36f950a5eb`, `dirty: false`, local
  green, CI run 48583409484 with `check (3.11)`, `check (3.13)` and `viewer` success, `all_green: true` (sha256
  `3b3114c6cebc…`). `make e2e-cpu` exited 0 on the same tree (65 s wall; acceptance simroom pass, 1 pass, 37 not in
  scope). In the evidence root, the main checkout's `out/validation/`, the record for `91d6b75` (sha256
  `f653f329bdae…`, checked before the copy) was kept as `check-record.91d6b75.json` and `check-record.json` was
  replaced by the new record (sha256 `3b3114c6cebc…` in both places); `check-record.8f177d4.json` stays. These were
  the only writes outside the work tree.
- The reports (regenerated with `--require-clean` on the clean tree at `9b66c11`, `generated.when` 2026-12-10 UTC,
  each `pending`, exit 2; pass · fail · pending · exception, not in scope in brackets):
  room 23 · 0 · 2 · 2 (5) → 23 · 0 · 2 · 2 (5); garden 18 · 0 · 5 · 1 (13) → 18 · 0 · 5 · 1 (13);
  simroom 3 · 0 · 1 · 1 (33) → 3 · 0 · 1 · 1 (33). No verdict changed (compared gate by gate, 38 gates per
  scene); only `generated.commit`, `generated.when` and the evidence hash of `M0.check_green` differ.
  `M0.check_green` reads `pass` on room and garden for `9b66c11` and is not in scope on simroom. Pending: room
  `M1.ply_opens` and `M3.silhouette_alignment` (logged: `M4.blocked_motion`);
  garden `M1.ply_opens`, `M1.resume_steps`, `M1.resume_psnr`, `M3.silhouette_alignment` and `M3.throughput` (logged:
  `M4.blocked_auroc`); simroom `M3.silhouette_alignment`. The record counts only while `9b66c11` is HEAD at report
  time. The commit that carries these reports moves HEAD, so a report made at it or any later commit reads
  `M0.check_green` `pending` until a new record is made there.
- The room page: `docs-sync` rewrote the three acceptance blocks. Since PR #7 `world2 report` refuses to write over
  its `--json` input, so the room page was rendered with `--json docs/results/mipnerf360_room.json`, `--acceptance …`
  and evidence root `out` (relative) into a scratch directory and copied in; only its header line changed (acceptance
  report at `9b66c1146f8d`). The `.json` written beside it equals `docs/results/mipnerf360_room.json` byte for byte,
  and that file is unchanged (sha256 `3d110a346825…`). The runbook's route, a copy of the `.json` passed as `--json`,
  was tried in scratch and not used: it adds nine rows to the page's "outside evidence" table, the gates whose evidence
  file is the page's own `.json` (`M1.psnr`, `M1.ssim`, `M2.named_objects`, `M2.mask_iou`, `M2.mjcf_settles`,
  `M3.determinism`, `M3.penetration`, `M5.lpips`, `M6.report_regenerated`).
- Fast tier: `make check-fast` twice on the clean tree at `9b66c11`, after the record and before the reports
  (2026-12-10, 23:16:00 to 23:17:21 local): 41 s and 40 s wall, each exit 0 with `1171 passed, 229 deselected` (pytest
  38.16 s and 37.24 s), generated blocks current; the 1-minute load average fell from 6.71 to 4.98 and 4.15. No run
  failed or passed 120 s, so S5-A11 stays met; S5 keeps its `91d6b75` figures (the run without Node was not repeated).
- By hand: the README paragraph above "Quick start" (the `M0.check_green` sentence, and one sentence on the HEAD-only
  limit); the Status line and date of `docs/03`; in `docs/05` the acceptance-reports, Repository and CPU-checks rows,
  the row of step 1 and the date; §7.1 of S1 (S1-A10 stays met, its evidence moved to `9b66c11` with the HEAD-only
  limit and `91d6b75` kept as earlier evidence; S1-A11 stays open, same pending gates) and the date; "Current phase"
  of `CLAUDE.md` (report commit, the `M0.check_green` sentence, latest checks, fast tier, PR #6 and PR #7, the
  branches). Not changed: S4 and S5, the rows of steps 4 and 5 and the owner-dependencies paragraph of `docs/05`
  (still true), the ADR list of `CLAUDE.md` (correct). S1 stays built, not accepted.
- Checks: a first `make check` was stopped at about a tenth of pytest to fix two over-long lines, then run again. The
  second `make check` on the edited tree (2026-12-10 UTC): ruff and `ruff format --check` clean (239 files), mypy
  clean (126 source files), `1399 passed, 1 deselected in 406.48s`, generated blocks current; exit 0, 410 s wall.
  `world2 acceptance --verify` exits 0 for room, garden and simroom (every evidence file unchanged), and
  `docs-sync --check` reads every generated block current.
- `living_room`: its report was not made again. The stored report (`fail`, made at `3f2153a`) is kept; replacing that
  reading is the owner's act.
- Next: the push of `eval/record-after-pr7` and its pull request, on the owner's go-ahead; a second fix PR for the
  remaining code items (the `count_key` exception-path gap of ADR-043, limit (a) of ADR-045, the literal
  `backoff_speed` / `blocked_correction` defaults, and the page's own `.json` in `world2 report`: it is found by
  matching the evidence map against `--json` (`src/world2/cli.py`), so the copy route of `docs/runbooks/kaggle-run.md`
  §4 lists those nine gates as outside evidence; match the `.json` beside `--out` instead, or change the runbook).
- Open: the owner's `M1.ply_opens` attestation and a decision on `M3.silhouette_alignment`; the garden runs (resume,
  throughput) are unmade; ADR-044 part C (the four measured thresholds, the form of `S4.real_reloc_position`, drivable
  floor, a displacement criterion for `M2.mjcf_settles`); an all-skipped planning run `done` or `partial`; the 68
  near-limit tests; limit (a) of ADR-045; the exception-path gap for `count_key` (ADR-043); ADR-044's `[verify]`
  marks; S5-A10 (the owner's bench); `trace.npz` holds no start/goal/yaw positions, so the S2 decide binds goal ids
  and the stage's pairing verdict only. The spec branches and `codex/new-approach` are not on `origin` and no longer
  exist locally; `eval/record-after-pr7` is local.

## 2026-12-11 — PR #8 and PR #9 merged by the owner; `M0.check_green` recorded at `9ca062d`

- Done: PR #8 (`eval/record-after-pr7`, head `daec90d`; the record for `9b66c11` and the reports made with it; one
  review, approve, 4 Minor, all applied) was merged by the owner on 2026-12-11 at 03:01:12 UTC, merge commit
  `4c0b7da`, its tree identical to that of `daec90d`; CI run 48702631898 (push to `main`, `4c0b7da`) succeeded
  (`viewer`, `check (3.11)`, `check (3.13)`). No record was made at `4c0b7da`. Tidy-up, on the owner's go-ahead: since
  2026-12-10 the repository deletes a branch on GitHub when its PR is merged (`delete_branch_on_merge`), and
  `origin/eval/record-after-pr7` and `origin/fix/deferred-findings-2` went that way; on 2026-12-11 the local branch
  `eval/record-after-pr7` and its worktree were removed, the worktree's git-ignored `out/` first copied to
  `out/worktree-archive/2026-12-11/record-after-pr7/` in the main checkout.
- PR #9 (`fix/deferred-findings-2`, head `b906ff2`, 5 commits over `daec90d`; "Fix: deferred findings 2 (report
  page's own .json, exception count condition, policy defaults; ADR-046 proposed)") fixes the three code items the
  last entry named as next and proposes ADR-046:
  - `world2 report` takes as the page's own `.json` the evidence file that is the `.json` written beside `--out`, or
    else `--json`, so the copy route of runbook §4 lists no gate of the page itself (it listed nine on the room); a
    map's `repo` path is found under the repository, not under the working directory (`2785f8d`).
  - A gate exception is held to the gate's count condition (`count_key`, `min_count`) as to its `missing_key`: too
    few items read `pending`, zero items not measurable; no registered exception names a gate with a count, so no
    stored verdict moves (`c5576e1`; `docs/03` §2, `docs/01`).
  - ADR-046 (proposed): a register field `chain_key` on `S4.gpu_hours`, with which the acceptance step would compare the
    report's `gpu_hours.chain` with the evidence map's stages and read `pending` on a mismatch (ADR-045 limit (a)); no
    code built (`672b623`).
  - `planning_success` takes `backoff_speed` and `blocked_correction`, and `blocked_motion.backoff_coverage` takes
    `backoff_speed`, from `STAGE_POLICY_DEFAULTS` instead of literal copies; the stage's posterior branch reads the
    arm's own `blocked_correction`; the AST scan covers all three policy keys; S2 goldens unchanged (`9578f0e`;
    S2 §6.3).
  - Review fixes (`b906ff2`): an exception whose condition is not shown keeps A5's reason, a short count follows it
    (S1 §5.2); the policy scan also reads subscript assignments and `default=`; runbook §4 says to run
    `make acceptance SCENE=<scene>` and then `make docs-sync` after a page's `.json` changes, and dates the copy
    route's listing of the page's own gates (2026-12-10 to 2026-12-11); ADR-046's `chain_key` compares stage names
    only.
- PR #9 had one independent review (0 Critical, 0 Important, 5 Minor) and one fix round (`b906ff2`). CI run
  48711159088 (pull request) succeeded: `viewer` success; `check (3.11)` `1411 passed, 6 skipped, 1 deselected`
  (1096.08 s) and `check (3.13)` the same (1243.96 s). The owner merged PR #9 on 2026-12-11 at 04:36:29 UTC: merge
  `9ca062d`, parents `4c0b7da` and `b906ff2`, its tree identical to that of `b906ff2` (`git diff --quiet b906ff2
  9ca062d`, exit 0). No measurement, gate, threshold, evidence map, exception, attestation or stored report changed;
  the merge accepts no spec and no ADR, and ADR-046 stays proposed (the owner decides it). CI run 48714510282 (push
  to `main`, `9ca062d`) concluded success: `viewer` (04:36:34 to 04:36:51 UTC), `check (3.13)` (to 05:04:24 UTC,
  `1411 passed, 6 skipped, 1 deselected`, 1437.49 s) and `check (3.11)` (to 05:05:20 UTC, the same counts,
  1492.80 s), "CPU end-to-end" success in both.
- The record: on the clean tree at `9ca062d` (branch `eval/record-after-pr9`) `make check-record` ran `make check`
  (`1417 passed, 1 deselected in 502.55s`, ruff and mypy clean, generated blocks current; exit 0, 529 s wall) and
  wrote `out/validation/check-record.json`: commit `9ca062dc01f8bc3c1171c129b3e36a8704f384ec`, `dirty: false`, local
  green, CI run 48714510282 with `check (3.11)`, `check (3.13)` and `viewer` success, `all_green: true` (sha256
  `6283b8776e2b…`). `make e2e-cpu` exited 0 on the same tree (80 s wall; acceptance simroom pass, 1 pass, 37 not in
  scope). In the evidence root, the main checkout's `out/validation/`, the record for `9b66c11` (sha256
  `3b3114c6cebc…`, checked before the copy) was kept as `check-record.9b66c11.json` and `check-record.json` was
  replaced by the new record (sha256 `6283b8776e2b…` in both places); `check-record.91d6b75.json` and
  `check-record.8f177d4.json` stay. These were the only writes to the main checkout.
- The reports (regenerated with `--require-clean` on the clean tree at `9ca062d`, `generated.when` 2026-12-11 UTC,
  each `pending`, exit 2; pass · fail · pending · exception, not in scope in brackets):
  room 23 · 0 · 2 · 2 (5) → 23 · 0 · 2 · 2 (5); garden 18 · 0 · 5 · 1 (13) → 18 · 0 · 5 · 1 (13);
  simroom 3 · 0 · 1 · 1 (33) → 3 · 0 · 1 · 1 (33). No verdict changed (compared gate by gate, and the not-in-scope
  lists); only `generated.commit`, `generated.when` and, on room and garden, the evidence hash of `M0.check_green`
  differ. `M0.check_green` reads `pass` on room and garden for `9ca062d` and is not in scope on simroom. Pending: room
  `M1.ply_opens` and `M3.silhouette_alignment` (logged: `M4.blocked_motion`); garden `M1.ply_opens`,
  `M1.resume_steps`, `M1.resume_psnr`, `M3.silhouette_alignment` and `M3.throughput` (logged: `M4.blocked_auroc`);
  simroom `M3.silhouette_alignment`. The record counts only while `9ca062d` is HEAD at report time. The commit that
  carries these reports moves HEAD, so a report made at it or any later commit reads `M0.check_green` `pending` until
  a new record is made there.
- The room page: `docs-sync` rewrote the three acceptance blocks. The room page was rendered as on 2026-12-10, with
  `--json docs/results/mipnerf360_room.json`, `--acceptance …` and evidence root `out` (relative) into a scratch
  directory, and copied in; only its header line changed (2026-12-11, acceptance report at `9ca062dc01f8`). The
  `.json` written beside it equals `docs/results/mipnerf360_room.json` byte for byte, and that file is unchanged
  (sha256 `3d110a346825…`).
- Fast tier: `make check-fast` twice on the clean tree at `9ca062d`, after the record and before the reports
  (2026-12-11, 12:17:10 to 12:18:41 local): 46 s and 45 s wall, each exit 0 with `1189 passed, 229 deselected`
  (pytest 42.73 s and 42.97 s), generated blocks current; the 1-minute load average went from 7.05 to 6.64 and 6.37.
  No run failed or passed 120 s, so S5-A11 stays met; S5 keeps its `91d6b75` figures (the run without Node was not
  repeated).
- By hand: the README paragraph above "Quick start" (the `M0.check_green` sentence and the HEAD-only limit, now for
  `9ca062d`); the Status line and date of `docs/03`; in `docs/05` the acceptance-reports, Repository and CPU-checks
  rows, the row of step 1 and the date; §7.1 of S1 (S1-A10 stays met, its evidence moved to `9ca062d` with the
  HEAD-only limit and `9b66c11` added as earlier evidence; S1-A11 stays open, same pending gates) and the date;
  "Current phase" of `CLAUDE.md` (report commit and date, the `M0.check_green` sentence with the kept records, latest
  checks, fast tier, PR #8 and PR #9, the branches). Not changed: S4 and S5, the rows of steps 4 and 5 and the
  owner-dependencies paragraph of `docs/05` (still true), the ADR list of `CLAUDE.md` (it names ADR-046). S1 stays
  built, not accepted.
- Checks: `make check` on the edited tree (2026-12-11, 05:25:52 to 05:33:34 UTC): ruff and `ruff format --check`
  clean (239 files), mypy clean (126 source files), `1417 passed, 1 deselected in 458.75s`, generated blocks
  current; exit 0, 462 s wall. `world2 acceptance --verify` exits 0 for room, garden and simroom (every evidence
  file unchanged), and `docs-sync --check` reads every generated block current.
- `living_room`: its report was not made again. The stored report (`fail`, made at `3f2153a`) is kept; replacing that
  reading is the owner's act.
- Next: the push of `eval/record-after-pr9` and its pull request, on the owner's go-ahead.
- Open: the owner's `M1.ply_opens` attestation and a decision on `M3.silhouette_alignment`; the garden runs (resume,
  throughput) are unmade; ADR-044 part C (the four measured thresholds, the form of `S4.real_reloc_position`, drivable
  floor, a displacement criterion for `M2.mjcf_settles`); an all-skipped planning run `done` or `partial`; the 68
  near-limit tests; ADR-046 (proposed; ADR-045 limit (a)) awaits the owner; ADR-044's `[verify]` marks; S5-A10 (the
  owner's bench); `trace.npz` holds no start/goal/yaw positions, so the S2 decide binds goal ids and the stage's
  pairing verdict only. The spec branches and `codex/new-approach` are not on `origin` and no longer exist locally;
  the local branch `fix/deferred-findings-2` and its worktree `.worktrees/fix-deferred-2` remain (merged in PR #9).

## 2026-12-11 — PR #10 merged by the owner; tidy-up; handoff for a new session

- Done: PR #10 (`eval/record-after-pr9`, head `3161bdb`: `8b30c35`, the record for `9ca062d` and the reports made
  with it, and `3161bdb`, the one Minor of its review, a session-log wording fix) passed CI run 48728747854
  (`viewer`; `check (3.11)` `1411 passed, 6 skipped, 1 deselected in 1474.53s`; `check (3.13)` the same counts in
  1423.18s) and was merged by the owner on 2026-12-11 at 07:17:19 UTC; merge commit `10ed541`, its tree identical
  to that of `3161bdb`. It accepts no spec and no ADR; no verdict changed.
- Tidy-up, on the owner's go-ahead: GitHub deleted `origin/eval/record-after-pr9` on merge. The worktree's
  git-ignored `out/` was copied to `out/worktree-archive/2026-12-11/record-after-pr9/` in the main checkout (the
  copy compared equal), then the worktree `.worktrees/record-after-pr9` and the local branch were removed. The
  worktree `.worktrees/fix-deferred-2` (no `out/`; only caches and `.venv` ignored) and the local branch
  `fix/deferred-findings-2` (in `main` since PR #9) were removed. The main checkout's `main` was fast-forwarded from
  `9b66c11` to `10ed541`.
- By hand: the branch sentence of "Current phase" in `CLAUDE.md` (PR #10 merged, `main` = `10ed541`, the record
  does not count at `10ed541`, the merged branches removed). Nothing else changed; no check was run beyond
  `git diff --check`, since this branch changes only `CLAUDE.md` and this log.
- `M0.check_green`: the record in `out/validation/check-record.json` is for `9ca062d`; it does not count at
  `10ed541` or later. A new acceptance report needs `make check-record` on the then-current `main`, after its CI is
  green.
- Handoff: a prompt for a new session is kept outside git in `.superpowers/sdd/NEXT-SESSION-PROMPT.md`.
- Next: the owner's choice between building ADR-046's check (once accepted) and writing up ADR-044 part C for a
  ruling; the push of `chore/session-log-2026-12-11` and its pull request on the owner's go-ahead.
- Open: as in the entry above, less the local branch `fix/deferred-findings-2` and its worktree (removed). The old
  remote branch `origin/claude/vigilant-volta-4s1wgb` (2026-11-03, not in `main`) awaits the owner.

## 2026-12-11 — PR #11 merged; ADR-047 (proposed): ADR-044 part C written up for the owner's ruling

- Done: PR #11 (`chore/session-log-2026-12-11`, `ec86d94`) passed CI run 48737261821 (`viewer` 168 passed;
  `check (3.11)` and `check (3.13)` 1411 passed, 6 skipped, 1 deselected) and was merged by the owner (`main` =
  `a3dd6ca`); its worktree and local branch were removed (no `out/`), and the main checkout fast-forwarded.
- Done (owner chose (b)): ADR-047 (proposed) on `docs/adr-044-part-c`: a ruling table with one row per question of
  ADR-044 part C (C1a to C1d, the four measured S4 thresholds; C2, the form of `S4.real_reloc_position`; C3, drivable
  floor; C4, a settle-displacement criterion for `M2.mjcf_settles`), each with stored evidence, options with their
  files, verdicts, cost, failure mode and rollback, and a recommendation. Recommended: C1a to C1d keep logged and
  `[estimate]`; C2 the real arm judged only when the rendered control meets the limit, a better search later; C3 a
  stage setting for the coverage-after-inflation order (E), after a CPU check on the downloaded proxy v3 output;
  C4 a new logged gate `M2.settle_displacement` at 0.05 m `[estimate]`. Pointers to ADR-047 in `CLAUDE.md`,
  `README.md`, `docs/03`, `docs/05` and the S4 spec. Writer, independent review (changes needed: 0 Critical,
  1 Important, 3 Minor: option C broke S2's frozen room profile and `replay-check` without saying so), one fix
  round (option E added and recommended; the review's three slips corrected). `make docs-check` and
  `make check-fast` pass (1189 passed, 229 deselected).
- Nothing decided: no gate, threshold, config, code or stored report changed; no GPU or Kaggle work.
- Next: the owner's rulings on ADR-047's table; the push of `docs/adr-044-part-c` and its PR on the owner's
  go-ahead. Then the follow-up work each ruling starts (listed in ADR-047).
- Open: as in the entry above; ADR-046 awaits acceptance before its check is built.

## 2026-12-12 — PR #12 merged; ADR-048 (accepted) built, PR #13 open, not merged; hand-written state refreshed

- Done: PR #12 (`docs/adr-044-part-c`, head `3bb5e4f`: ADR-047, proposed) was merged by the owner on 2026-12-11
  (`main` = `6e60200`, its tree identical to that of `3bb5e4f`). It accepts no spec.
- Done (the owner's rulings of 2026-12-11): ADR-048 (accepted) accepts ADR-046 and rules ADR-047 as recommended
  (C1a to C1d A, C2 B, C3 E, C4 B). On the branch `feat/adr-048-rulings`, from `6e60200`: `77b89ad` ADR-048's text;
  `dc12f53` the `chain_key` check on `S4.gpu_hours` (ADR-046); `f423543` `control_key` on `S4.real_reloc_position`
  (C2 B); `346aa9a` the logged gate `M2.settle_displacement`, `<=` 0.05 m `[estimate]` (C4 B); `5d37175` one review
  fix round; `a250825` ADR-048's note of 2026-12-12 and three doc sentences. Inferred verdicts of reports made again
  (ADR-048 decision 5): `M2.settle_displacement` fails on room (0.3844, object 11) and `living_room` (1.4886, object
  51) and passes on garden (1.3e-05); `S4.real_reloc_position` on `living_room` reads `pending` (control 0.2316, not
  `<=` 0.1). No stored report was made again.
- Review: an independent Codex review of the four build commits read 0 Critical, 1 Important (a list-index
  `chain_key` compared nothing, so the gate passed) and 1 Minor (the score cell hid the control's reason in some
  combinations). Both were confirmed against the code and fixed in `5d37175`; the six affected test files pass and
  `docs-sync --check` reads every block current. A second Codex review, of `5d37175` and `a250825`, read 0 Critical,
  0 Important and 0 Minor and approves; it did not assess the accuracy of the measurements, and it read the tests
  that write files without running them.
- C3 (ADR-048's note of 2026-12-12; CPU only, on the downloaded proxy v3 output at `6e60200`): C's order samples 2 of
  20 goals on the stage's seed 0 (seeds 1 and 2: 7 and 5; no seed of 0 to 99 reaches 20, largest 9, mean 4.08), so
  E is not built and B is next. B's sweep: `coverage_min_frac` at or under 0.006 samples 20 of 20 on seed 0; at
  0.005 the planning grid keeps 20.52 m² (largest piece 7.36 m²), seeds 0, 1 and 2 sample 20, 18 and 20, 59 of 100
  seeds reach 20, and executed A* reaches 20 of 20 on seed 0; at every setting that samples 20, 76 to 85 % of the
  free floor lies under the default cut. Nothing is built for C3, and A holds.
- C3 B render check (CPU only, the SH0 CPU renderer on the same proxy output at `6e60200`, still poses, 96 frames a
  group at 256x192 and 128x96, two runs equal; not in ADR-048's note): of the 1,980 cells that 0.005 adds, the 68 %
  with at least 0.02 of the p90 count show no more see-through pixels than the 72 cells kept at 0.1 (Cliff's delta
  within 0.04, every interval spans 0). From the other 32 %, 15 % of frames have over 5 % of pixels see-through,
  against none from kept floor, mostly above the floor and in two of four headings. From the cells between 0.02 and
  0.1 (48 % of the added floor) the frames are much less sharp (median 0.2 against 41.7, delta -0.58). Inferred:
  rendering gives no reason against the GPU run at 0.005, and its planning result should be read by where the robot
  drove. Not measured: gsplat with full SH, driven rollouts, the encoder on these frames.
- Shipped: `feat/adr-048-rulings` pushed; PR #13 open against `main`, not merged (`origin/main` still `6e60200`).
  Its CI run 48845206337 (2026-12-11 UTC) read `viewer` and `check (3.13)` green on the first attempt. `check (3.11)`
  failed there: `1495 passed, 6 skipped, 1 deselected, 2 errors in 1936.02s`, both errors the 600 s per-test timeout
  at the setup of the `eval_run` fixture of `tests/test_blocked_motion_stage.py` (S2, a file this branch does not
  touch; the fixture sets up in 101 s locally, where the module reads 53 passed in 160.12 s). The failed job was run
  again with no code change and passed: `1497 passed, 6 skipped, 1 deselected in 1770.06s`. So the run is green at
  `a250825`, and the near-limit tests (open since PR #5) have now cost one CI rerun.
- Docs, on `docs/state-refresh-2026-12-12` (stacked on `a250825`; pushed with this entry as a pull request on top
  of PR #13): the hand-written state brought up to
  the reports and the build (definition of done item 5): `docs/05` §5 (heading, intro, rows for edit, own capture,
  viewer and the repository), §6 step 5, the §7 State columns and the §8 annotation; the S3 Status line;
  "Current phase" of `CLAUDE.md` (PR #11 and PR #12, PR #13 open, the merge history shortened, the viewer job).
- Checks: `make check-fast` at `a250825`: 1275 passed, generated blocks current. On the docs branch:
  `make check-fast` exits 0, 1275 passed, 229 deselected (42.95 s of pytest at the last run), every generated block
  current.
- Not claimed: nothing is accepted beyond ADR-048's text; no spec, threshold or binding flag changed; S4 is not
  accepted; no stored report changed; no GPU or Kaggle run.
- Next: the owner's merge of PR #13; then a C3 B branch (B's two keys in `configs/scene/living_room.yaml`, their
  docs, a per-episode breakdown of the floor the robot drove on, and the GPU run of about 2.1 h `[estimate]` on the
  owner's word), with the owner's call on whether a scene-file key is "the default configuration" of PRD §8 rule 1;
  a new `make check-record` on the then-current `main` before any new report.
- Open: as in the entry of 2026-12-11 (PR #9), less ADR-044 part C and ADR-046 (ruled and accepted by ADR-048). For
  the owner: the `M1.ply_opens` attestation, the `M3.silhouette_alignment` decision, S5-A10 (the bench), whether an
  all-skipped planning run is `done` or `partial`, the 68 near-limit tests, ADR-044's `[verify]` marks, the old
  remote branch `origin/claude/vigilant-volta-4s1wgb`. Deferred: start, goal and yaw in `trace.npz` (it would change
  S2's frozen trace format). Unmade GPU runs: garden resume and throughput.

## 2026-12-12 — ADR-048 C3 B built and reviewed (coverage cut for `living_room`, drive breakdown); not run

- Goal: let the `living_room` planning evaluation sample its 20 goals (the binding `M4.planning` read 0.0 from zero
  episodes), and make the coming run readable by where the robot drove. Built, not run: the GPU run is the owner's.
- Done, on the branch `feat/c3-b-living-room-coverage` (stacked on `docs/state-refresh-2026-12-12`, `e415524`):
  `f4d5733` `coverage_min_frac: 0.005` under `rollouts:` and `jepa_plan_eval:` in `configs/scene/living_room.yaml`
  (no other scene, no stage default); `2808438` the drive breakdown `python -m world2.eval.drive_breakdown`
  (`world2.drive-breakdown/1`): it replays a pulled planning run's stored actions with the executor's rule, refuses
  unless the replay gives the stored episode numbers, and splits each episode's positions by band (A default
  floor; B, C2 and C1 the floor the cut adds). One fix round after review: `ff9660b` the tool reads the run's
  `replay_inputs` record and says what it did not verify (`verified`, `caveats`); `c5814b4` executor success cases
  for the replay; `d114627` the render check's hole result restated; `239eacc` `jepa_plan_eval` writes
  `replay_inputs` (`world2.replay-inputs/1`: fps, tubelet, sha256 of the proxy's `scene_program.json` and
  `splats.pt`). The stage's planning code is otherwise unchanged; a run stored before the key reads `verified` false.
- Correction to the entry above (C3 B render check): "the 68 % with at least 0.02 of the p90 count show no more
  see-through pixels than the 72 cells kept at 0.1 (Cliff's delta within 0.04, every interval spans 0)" overstated
  the result. Measured, from the same stored output: the median hole share is zero in every band; 6 % of C2's and
  15 % of C1's frames are over 5 % see-through, against none from kept floor and none from B; over all frames the
  comparison of B and of C2 with kept floor is inconclusive (Cliff's delta −0.03 and +0.00, intervals spanning
  zero), and in the two middle image bands C2's interval lies above zero (+0.09 and +0.07). `docs/03` §4.8 and
  `docs/runbooks/phone-capture.md` §10 carry the corrected text. The inference stands with that caveat: the renders
  give no reason to cancel the run, and its planning result is read by where the robot drove.
- Review: an independent Codex review of the two build commits requested changes: 1 Important (the proxy was matched
  by commit, not content: another proxy output of the same commit passed the replay and moved an episode's
  default-floor share from 0.5238 to 1.0) and 3 Minor (a wrong tubelet passes on an episode that never moves; no
  independent oracle for a successful stop; "no more holes" overstated). All four were confirmed and fixed in the
  four commits above. The second Codex review, of the fix round, approves: all four closed, no new finding; it ran
  ten fast tests and read the stage tests without running them.
- A ruling in the fix round: the S2 guard `tests/test_s2_helpers.py` refuses any new top-level key of the stage's
  metrics outside its allow-list `NEW_STAGE`. `replay_inputs` was added to that list, as the keys of ADR-043 were;
  the golden JSON did not change and the guard still asserts the exact set of new keys.
- Checks: at `239eacc` `make check` exits 0, 1539 passed, 1 deselected (521.89 s of pytest); `make check-fast` exits
  0, 1310 passed, 230 deselected (45.28 s of pytest), every generated block current. On the stored `living_room` run
  the tool's output before and after the fix round differs only in the new `verified` and `caveats` keys.
- CI (not this branch's defect): the run of PR #14 (48858122108, prose only) failed on both Pythons with the same
  600 s timeout at the setup of the `eval_run` fixture of `tests/test_blocked_motion_stage.py` that cost PR #13 one
  rerun: 3 failures in 4 `check` jobs on this stack. It was not run again. The fix is PR #15 (branch
  `fix/ci-eval-run-timeout`, off `main`; tests and pytest options only): the two tests that request the fixture get
  a 2400 s limit, and pytest lists its 20 slowest steps in every log. Root cause, measured locally: the test settings
  shrink every cost of the stage but re-localisation (about 55 CPU renders per goal, 20 goals for each of three
  arms; rendering is 86 % of the set-up). The fixture was not made cheaper: three of four cheaper settings measured
  turn the tuning run's pick from `posterior` to `nohead`, so the module would check less, and the fourth keeps it
  by 0.6 mm of drift. PR #15's CI run 48876165434 is green on all three jobs: the set-up took 850.87 s on Python
  3.11 and 889.33 s on 3.13 (measured, from the run's own durations list), so both would have failed under 600 s;
  1411 passed, 6 skipped, 1 deselected on each (2360.05 s and 2402.64 s of pytest).
- ADR-044's `[verify]` marks (CPU checks on stored evidence; a dated note under ADR-044 records them): three of four
  are settled. The room floor path is `candidate` (a replay of the floor fit of `48c3ef8` on the stored room proxy
  gives 124576 inliers and the recorded normal); the garden census row holds (a control on the room, not a direct
  check); the fourth recording registers under COLMAP's default mapper options (the mapper alone on the archived
  database, two unseeded runs: one model of 565 of 610 frames each, the same 565 frames as the capture of record).
  The garden floor path stays `[verify]`: no garden proxy output is stored.
- Not claimed: no GPU or Kaggle run; no stored report or evidence changed; nothing is accepted; no threshold, gate
  or binding flag changed; the stored `living_room` report still reads `fail`.
- Next (owner): merge PR #15, then PR #13, PR #14 and this branch's pull request in that order; the word for the GPU
  run (`rollouts` through `jepa_plan_eval` on `living_room`, about 2.1 h on the free T4 `[estimate]`); and whether a
  key in a scene file is "the default configuration" of PRD §8 rule 1 or a rule 3 exception with its own ADR
  (recommended: rule 3, an ADR that names the key, its reach and its rollback).
- Open: as in the entry above; of ADR-044's `[verify]` marks only the garden floor path.

## 2026-12-12 — ADR-033's two runner-up claims measured (PlayCanvas, SimRoom); PRs #13 to #16 green, not merged

- Why: ADR-033 (browser splat library: Spark, proposed) waits for the owner's ruling, and two of its statements
  about the runner-up PlayCanvas carried `[verify]` since the note of 2026-11-17 (S5-A12). This is item A9 of the
  v1.0 gap audit. Docs and a throwaway harness only; no tracked code changed.
- Result (a dated note under ADR-033 holds the numbers; `docs/specs/S5-browser-viewer.md` row S5-A12 and the S5
  bullet of `CLAUDE.md` follow it): neither claim holds as written. Measured on SimRoom (9 pieces, 4118 splats) with
  PlayCanvas 2.23.3 in headless Chrome 153, on ANGLE Metal and on SwiftShader. (1) PlayCanvas redraws every page
  frame by default (`autoRender` reads `true`; 300 to 301 renders per 5 s window idle on Metal); rendering on demand
  is a mode the app turns on, and the bake-off's harness had turned it on. (2) Its camera needs an adapter, but one
  built from public properties passes the viewer's corner rule on 156 corners (largest error 0.0085 px on Metal,
  0.0153 px on SwiftShader; the 5 cm fault fails at 7.896 px, as it must), and the private field `_projMatDirty`
  changes no pixel.
- Not claimed: the choice of Spark is not touched and ADR-033 stays proposed. Not checked: a full PlayCanvas backend
  with moving pieces, the three.js overlays (which PlayCanvas does not draw), the room bundle, WebGPU, a headed
  browser, the reference device. The corner check ran once per graphics path.
- Review: the orchestrator re-read the raw counts and the bake-off's source; an independent Codex review of the
  commit approves with no finding (it recomputed the stored evidence and did not run the browser again).
- Checks: `make check-fast` exits 0, 1310 passed, 230 deselected; every generated block current.
- CI since the entry above: PR #14 (run 48884008579, with PR #15's fix merged in) and PR #16 (run 48885231053, the
  C3 B branch) are green; with PR #13 and PR #15 all four open pull requests are green and none is merged. Over six
  `check` jobs the `eval_run` set-up took 328 s to 889 s (measured), so the old 600 s limit failed on slow runners
  only.
- Next (owner): as in the entry above, and the ruling on ADR-033 with this note in hand.
- Open: as in the entry above.

## 2026-12-12 — PRs #13 to #17 merged; the record for `f977b87`; room, garden and simroom reports made again

- Done: on the owner's word of 2026-12-12 ("yes, handle the merges too, in that order") the orchestrator merged
  PR #15, #13, #14, #16 and #17, in that order, with merge commits `53a8756`, `e09b1b5`, `ced457a`, `e32df9b` and
  `f977b87` (merged 08:08:48 to 08:09:48 UTC); `main` = `f977b87`, its tree identical to that of `3c0b25b`
  (PR #17's head). The push runs of the four intermediate merge commits were cancelled. The merges accept no spec.
  PR #15 adds `--durations=20` to pytest's options and gives the two tests of `tests/test_blocked_motion_stage.py`
  that use the `eval_run` fixture a 2400 s limit; every other test keeps 600 s. The five worktrees of the merged PRs
  and their local branches were removed; no PR is open.
- CI run 48950746406 (push to `main`, `f977b87`) concluded success: `viewer` (08:09:53 to 08:10:12 UTC),
  `check (3.13)` (to 08:36:43 UTC, `1533 passed, 6 skipped, 1 deselected`, 1384.50 s) and `check (3.11)` (to
  08:44:37 UTC, the same counts, 1791.82 s), "CPU end-to-end" success in both.
- The record (commit `5e96bbe` on `eval/record-after-pr17`): on the clean tree at `f977b87` `make check-record` ran
  `make check` (`1539 passed, 1 deselected in 511.17s`, ruff clean on 244 files, mypy clean on 127 source
  files, generated blocks current; exit 0, 522 s wall) and wrote `out/validation/check-record.json`: commit
  `f977b87c0f7f…`, `dirty: false`, local green, CI run 48950746406 with `check (3.11)`, `check (3.13)` and `viewer`
  success, `all_green: true` (sha256 `382fc9c39820…`). The record for `9ca062d` (sha256 `6283b8776e2b…`) is kept
  as `check-record.9ca062d.json`; the records for `9b66c11`, `91d6b75` and `8f177d4` stay.
- The reports (made again on the clean tree at `f977b87`, `generated.when` 2026-12-12 UTC, each `pending`, exit 2;
  pass · fail · pending · exception, not in scope in brackets): room 23 · 0 · 2 · 2 (5), logged rows 6 → 7; garden
  18 · 0 · 5 · 1 (13), logged rows 1 → 2; simroom 3 · 0 · 1 · 1, not in scope 33 → 34. The one new row is the
  logged `M2.settle_displacement` (ADR-048 C4 B, 0.05 m `[estimate]`): room `fail` at 0.3844 m (object 11), garden
  `pass` at 1.33e-05 m, simroom not in scope. Every other verdict is unchanged; beside the row only
  `generated.commit`, `generated.when` and, on room and garden, the evidence hash of `M0.check_green` differ.
  `docs-sync` rewrote the README scoreboard (one new row) and the results-page blocks; the room page's header names
  the report at `f977b87c0f7f`. The `living_room` report was not made again; it is kept as stored (`fail`, made at
  `3f2153a`) and has no row.
- The pinned test: `make check-fast` on the first form of the commit (`3da959c`) failed 1 of 1310 tests:
  `tests/test_settle_displacement.py::test_stored_acceptance_reports_have_no_row_and_render_as_before` asserted that
  no stored report has the row, true only until the reports were made again. The orchestrator replaced it in that
  commit (now `5e96bbe`) with two tests: the stored `living_room` report has no row and its blocks do not name it;
  the room, garden and simroom reports carry it (room `fail`, logged, 0.3844 m, room status still `pending`;
  garden `pass`; simroom not in scope only).
- By hand (this commit): the README paragraph above "Quick start" (the logged row, and the `M0.check_green`
  sentence now for `f977b87`); the Status line, §4.8's sentence on the stored reports and the date of `docs/03`; in
  `docs/05` the §5 heading, the acceptance-reports, own-capture and Repository rows, the rows of steps 1 and 5
  (step 5: the CI run only), FR-D4, the §8 annotation and the date; §7.1 of S1 (S1-A10 stays met, its evidence
  moved to `f977b87` with `9ca062d` added as earlier evidence; S1-A11 stays open, same pending gates) and the date;
  "Current phase" of `CLAUDE.md` (report commit and date, the logged row, the `M0.check_green` sentence, latest
  checks, the merges, the CI run of the viewer job, the stored rows in the S4 bullet). Kept as history: the
  fast-tier timings at `9ca062d` and `91d6b75`, the record for `9ca062d` as earlier evidence.
- Checks: `make docs-check` passes (every generated block current); `git diff --check` is clean; `make check-fast`
  passes at the tip (ruff clean, 244 files formatted, mypy clean on 127 source files, `1311 passed, 230 deselected
  in 52.97s`, 57.08 s wall).
- Review (read-only Codex, before the push): the report audit passed (only `generated.*`, the `M0.check_green`
  evidence hash and the new row differ). Two Important findings on standing state in `docs/05`, fixed in a third
  commit: FR-A2 read "met" while `M1.ply_opens` is `pending` on room, garden and `living_room`; the §8 annotation
  said item 3 "holds by labels" while room's `M5.lpips` reads split `unknown`. Minor, fixed with them: §2 of S1 is
  marked as the baseline of the proposal (kept as history), §6's first sentence of `docs/05` says milestone runs,
  `CLAUDE.md` no longer says a phone capture is still needed, one stale test docstring.
- Not claimed: no GPU or Kaggle run; no evidence, gate, threshold, binding flag, exception or attestation changed;
  nothing is accepted; `make e2e-cpu` was not run locally at `f977b87` (CI ran it on both Pythons).
- Next (owner): the word for the GPU run (`rollouts` through `jepa_plan_eval` on `living_room`, about 2.1 h on the
  free T4 `[estimate]`); whether a key in a scene file is "the default configuration" of PRD §8 rule 1 or a rule 3
  exception with its own ADR (recommended: rule 3, an ADR that names the key, its reach and its rollback). Then:
  the push of `eval/record-after-pr17` and its pull request; a new `make check-record` on the then-current `main`
  before any new report.
- Open: for the owner, the `M1.ply_opens` attestation, the `M3.silhouette_alignment` decision, S5-A10 (the bench),
  whether an all-skipped planning run is `done` or `partial`, the 68 near-limit tests, of ADR-044's `[verify]`
  marks the garden floor path, the old remote branch `origin/claude/vigilant-volta-4s1wgb`. Deferred: start, goal
  and yaw in `trace.npz` (it would change S2's frozen trace format). Unmade GPU runs: garden resume and throughput.

## 2026-12-12 — ADR-049: the owner accepts ADR-033 (the viewer renders with Spark)

- Done: on 2026-12-12 the owner answered the open ruling on ADR-033 with "accept Spark for ADR-033". ADR-049
  (accepted) records it; ADR-033's text is unchanged and carries a dated note. The tree already is the decision
  (`@sparkjsdev/spark` 2.4.0 and `three` 0.187.0 behind `viewer/src/render/backend.ts`, `spark.ts` the only
  importer), so no code, configuration, gate or stored report changes.
- By hand: `memory/DECISIONS.md` (the note under ADR-033 and ADR-049), `docs/specs/S5-browser-viewer.md` (Status
  line, the S5-A12 box and its §6.1 row: met), `docs/05` (the viewer rows of §5 and §6), `CLAUDE.md` (the S5 bullet
  and the ADR reading list).
- Not accepted by it: S5, ADR-032 (the bundle format, still proposed), any `[estimate]` threshold. S5-A10 still
  waits on the owner's bench; ADR-033's fps table compares candidates and is not that bench.
- Checks: `make docs-check` passes; `make check-fast` passes (`1311 passed, 230 deselected`); `git diff --check` clean.
  A read-only Codex review of the ADR commit found nothing and approved.
- Next (owner): as in the entry above (the GPU word for `living_room`; PRD §8 rule 1 or rule 3). The ruling on
  ADR-033 is no longer open.
- Open: as in the entry above.

## 2026-12-14 — Review of 2D capture, 3D reconstruction and physical consistency

- Added `docs/06-reconstruction-review.md` against `main` at `1f834eb`. The CPU replay guide and private
  intermediates are in ignored `out/diagnosis/geometry-review-20261214/`. No change to runtime code, scene
  settings, gates, recorded evidence or acceptance. No GPU run, upload or new architecture decision.
- A full degree-3 CPU replay of 71 held-out phone cameras gave 23.18 dB after alignment and 26.25 dB when
  sampling colors in the original basis. The first eight corrected scores matched the stored pre-alignment
  GPU values within 0.003 dB. A 50% opacity crossing fit sparse tracks better than expected depth, but gave
  fewer passing views on the default SimRoom test. The report separates internal consistency from accuracy.
- Replayed mask lifting, matching two swapped pairs of equal-count IDs by membership, then reproduced the
  stored box fit. Tested two constrained fits. Both improved point containment but reduced the movable set.
  A contact-polygon check flagged all four objects moving over 5 cm on the two indoor programs. A local
  clearance search stabilized the phone boxes while damaging ID 25's mask agreement.
- Checks passed for 70 CPU tests covering camera, rendering, proxy, simulation, settling and coverage, as
  well as `make docs-check`, local report links and Ruff on the scratch scripts.
- Suggested next work is a joint camera/splat color-invariance regression on gsplat, an independent scale
  and layout check, then contact-aware fitting evaluated per object. The experiments make no release ruling.

## 2026-12-14 — Applicability of the spatial intelligence report

- CPU diagnostics on `1f834eb`, with no product, configuration or acceptance change. In the archived phone
  capture the two clip medians in the scaled frame were 1.3631 and 1.4261 m. Forcing each separately to
  1.40 m would give lengths differing by 9.1 cm over a nominal 2 m. This is sensitivity, not measured drift.
- A synthetic 90 cm opening under a lintel at 2 m tested as a closed U-shaped mesh in MuJoCo 3.17 gave
  contact on 71 of 101 centerline probe positions (sphere radius 30 cm at z 0.5 m, y −0.5 to 0.5 m).
  Three boxes gave zero. Using World2 A* in a 1.6 by 3.2 m corridor with the three boxes, shifting the
  frame and endpoints together in 1 cm steps from 0 to 9 cm, the count of paths was 0/10 at the default
  10 cm grid, 1/10 filtering by the 40 cm body top, 10/10 with that filter at 5 cm resolution. Inflation
  was 35 cm. All three rejected the 65 cm opening and a 1.1 m opening with only 25 cm headroom.
- On the phone proxy v3, keeping all dynamic footprints, coverage cut 0.1, 35 cm inflation and seed 0,
  filtering static footprints by body height changed free area from 0.72 to 1.89 m² and sampled pairs
  from 0 to 16 of 20. At 5 cm with that filter, 3.86 m² and only 12 pairs. These are samples, not
  executed episodes. Next test fixed start–goal pairs and independently measured clearances before
  drawing conclusions about the planner. No GPU or remote stage run.

## 2026-12-14 — Research on spatial accuracy and navigation after an edit

- Added the Vietnamese study `docs/07-spatial-intelligence-research.md` and linked it from the README.
  The editable manuscript and the 19-page PDF describe one study. Local replay scripts, logs and the PDF
  are in ignored `out/diagnosis/world2-research-20261214/`. The study uses `main` at `1f834eb` as its
  code reference. No ADR, product code, configuration, acceptance record or GPU job changed.
- Reproduced the 120-view scale check (69 and 51 cameras). Independent rescaling would give a 9.1 cm
  difference over 2 m. Using all 565 cameras gives 8.5 cm. These are sensitivity estimates.
- Repeated the doorway contact and grid controls. At equal 40 cm axial inflation with the height filter,
  the 90 cm opening admitted a path at 1 of 10 offsets on a 10 cm grid and 10 of 10 at 5 cm. In a separate
  move-and-return test, the 5 cm grid correctly blocked the chair at the doorway in both closed states.
  Executed A* with true pose reached the goal for all 10 open cases. At two offsets the sampled center
  distance to the jamb reached 39.56 cm, below the experimental 40 cm margin. This is a synthetic test.
- Counted 9,592,884 fixed pairs on the private phone proxy v3 in 12 grid variants. Two counting methods
  agreed. On the historical 72 free cells the native float comparison admits two reachable unordered
  pairs. Integer distances admit three. No M4 measurement changed. Repeated seven CPU scripts and
  checked the tables against the outputs. All 167 targeted tests and `make docs-check` passed.
- Next evidence is a surveyed before-and-after edit with independent lengths and fixed routes, then a
  second site kept for replication. Real2Sim3D's 4 GB / 180 frames / 224 m combination remains `[verify]`.

## 2026-12-14 — Acceptance coverage and a comparison of research variants

- Re-scored the four scenes in memory at `1f834eb` using the local evidence and verified the hashes.
  Counting binding IDs once across all applicable scopes gives 20/27 satisfied. Counting each ID and
  scope once gives 45 passes, 2 approved exceptions and 12 pending (47/59 satisfied). These unweighted
  summaries are diagnostic. All four re-scored scenes remain pending. ADR-043 leaves the zero-episode
  phone result unmeasurable and the stored check record is for `f977b87`. Published reports unchanged.
- Compared 12 grid variants on the phone proxy v3 at two sampling offsets. At the 0.005 density cut
  and 40 cm axial inflation, 253,324 pairs had both endpoints free in all four height/grid controls at
  the 2.5 cm offset. Of these, 143,774 connected at 10 cm, 164,565 at 5 cm, 157,099 with height filtering
  alone and 197,148 with both changes. Repeated at 7.5 cm. Connectivity alone cannot verify clearance.
- Checked separate workspaces and two data-only SimRoom viewer exports with before and after states.
  The same-stage lookup preferred the first complete root. Corresponding programs and object IDs matched
  between exports, but the capped export lost all object splats on this fixture. Keep a run index outside
  the strict v1 viewer bundle and check per-object visibility if comparing profiles.
- Local `make check` passed (1540 CPU tests, 1 deselected, docs in sync). A separate `e2e-cpu` workspace
  passed its only in-scope gate, M2 SimRoom object recovery at 7/8. Neither run updates the four verdicts.
- Local analysis and replay tools are in ignored `out/diagnosis/world2-progress-20261214/`. No change to
  product code, configuration, ADRs or recorded acceptance evidence. No GPU or remote run. Next evidence
  is a measured edit and paired routes at a first site, then replication at a second site held out.

## 2026-12-15 — Own-place verification, direct masks and one-room pilot

- Reviewed `main` at `1f834eb` with the owner's existing research files in place. The tracked phone results
  remain the first S4 run. Current comparison, controls and working commands are in
  [living-room verification](../docs/runbooks/living-room-verification.md) and the
  [experiment guide](../experiments/README.md). The private directory is
  `out/diagnosis/world2-closeout-20261214/`. The date in the path is UTC at the start of the task.
- ADR-051 records Q8, the owner's three recon v1 PLY approvals after Codex opened the files locally
  in SuperSplat 3.10.2, and the binding direct silhouette decision. S5-A10 on this M1 Pro in regular
  Chrome measured 59.88 fps median, 2.852 s to frame one and 47.085 MB. The refiner's 270/30 rollout
  split is verified on room's recorded checkpoint and labelled on M5.lpips. Re-scoring the previous
  evidence gives 21/27 binding IDs and 50/59 distinct scopes including accepted exceptions. The original
  reports of room, garden and SimRoom were regenerated. The archived phone report remains unchanged.
- SimRoom saved segmentation versus proxy IDs gave 0.671 median IoU, 13 misses on 64 CPU frames and
  a minimum of zero. All saved labels replay exactly. Identical geometry gives 1.0. At 256 × 192
  the discrepancy remains (0.650 median, 13 misses). M3 stays pending. No gate was weakened.
- ADR-050 preceded the world-frame SH fix. A replay of 71 old phone views gave 23.18 → 26.25 dB.
  Kept motion and edits under world-fixed lighting. One CPU height/coverage sweep retained C3 B
  at 0.005. Stored separate one-room predictions on two 24-pair panels and a private field sheet.
  Connectivity differed on 4,338 of 35,038 common pair-states. Physical accuracy is unlabelled.
  No second site or viewer variant selector was introduced.
- The owner authorised a single private free-T4 campaign and allowed the blur warning if the remaining
  checks passed. All ten passed and 552/610 frames registered. A frozen source manifest
  `93f1401b4a3e9fb5` covers the local capture and the submitted stages. The private dataset creation
  first rejected Kaggle's `copyright-authors` value. The successful v1 used `other` with a rights
  notice. All 189 source and 616 capture files round-tripped exactly. No original clips were uploaded.
- Build v1 of `f1214` passed both colour checks. The camera-matched CUDA comparison over 69 views gave
  23.91 → 26.59 dB. The independent interrupted run recovered step 7,000. The shared-prefix A/B state
  checks were exact but the largest PSNR difference was 0.3338 dB, failing ADR-023. The proxy mask median
  was 0.49436 against 0.5. After the support adjustment, measuring the exported program gave 0.47215.
  The 79-object program moved at most 0.0133 mm in a two-second settle. The grid sampled 20 goals on
  its own seed. The CPU naming stage linked to that exact program and retained all IDs and poses.
- Local `make check` passed with 1,567 tests and two GPU deselections. A prior run with restricted
  thread counts changed five S2 floating-point comparisons. The ordinary settings passed with the
  original references and tolerances. The CPU end-to-end run in a separate workspace passed its
  single applicable gate. CI 48961624774 passed on the base commit. The changed worktree needs its
  own clean CI record.

### Further checks on 2026-12-15 (local time)

- Replayed the 64 saved SimRoom states against the fitted proxy. The obstruction filter excluded
  379 of 1,000 synthetic object points as architecture. Restoring known labels alone reduced binary
  mask errors from 18,176 to 14,642, while replacing only the seven fixed boxes with known geometry
  reduced them to 5,180. The original direct evidence stays unchanged. These diagnostic comparisons
  use synthetic truth and provide no attestation.
- On phone candidate f1214, reserved every fifth target observation for 23 objects with more than
  16 remaining views. Direction and mask area helped 15, for a median paired gain of 0.0030. The
  14 objects reaching 0.50 in each arm and the larger settle movement give little reason to switch.
  The views were reserved from fitting only. The lifting pass had seen all of them.
- Straight-line predictions from C3 B and height alone agreed on all 96 original pair-states.
  Kept the two frozen panels and added 28 distinct targeted cases in the same room, with a separate
  blind key and field sheets. C3 B and the combined setting differed on 24 of 56 states, partly
  because the stricter coverage test rejected endpoints. All 224 direct answers replayed in both
  directions. No measured clearances or external labels have been supplied. The counts are in
  [the CPU comparison](../docs/results/living_room.cpu-comparison.json).
- Final code passed local `make check` on Python 3.11.14 (1,577 passed, 2 deselected in 566.13 s)
  and 3.13.7 (same counts in 425.84 s). Both `e2e-cpu` runs used their own output directories
  under the private workspace so the existing run remained intact. Each passed its one applicable
  gate and reproduced all 223 direct mask comparisons exactly. The local viewer checks passed
  168 tests. Playwright needed its pinned headless shell 1248 alongside the existing 1243, so the
  test used a run-local cache. All nine SimRoom browser tests and the room corner test passed.
  The room test covered 592 corners across five frames. A 5 cm test error produced a 9.75 px
  discrepancy. This smoke test is separate from the real Chrome bench.

### 2026-12-15 — private campaign f1214 and field preparation

- All five private v1 jobs completed once. The [aggregate record](../docs/results/living_room.campaign.json)
  contains the build, naming, learning, report and independent throughput results. Verified 33 declared
  outputs, upstream metadata and the eight contributing report stages. The 129 product source files
  still match the frozen input. Local replay reproduced all four planning arms on 20 common starts
  and the 20 executed A* controls. Camera poses, frames, field keys and raw results remain in the
  private run directory. The candidate report is `candidate-acceptance/report.md` there.
- The initial private Kaggle dataset description inherited an Apache licence reference from project
  metadata. Codex corrected that description to follow ADR-026. The dataset remained private with
  licence field `other`. A fresh metadata and payload download confirmed that only the description
  changed and all five payload hashes matched. The packaging test checks the private rights notice.
- The learning arm used 300 × 60 frames, 300 complete feature records, and 16,000 predictor steps.
  M4 passed the registered comparisons at 30.62% latent gain, 0.0918 m pose error, 14/20 goals
  and critic AUROC 0.8537. No drive position among 896 was on a cell retained by the standard 0.1
  cut. The blocked-motion head detected zero of 27 fully blocked decisions in the primary rollouts.
  One goal contributed 24. The rendered position control missed the limit, so the logged photo
  position at 0.2342 m is pending. Rotation passed at 3.51°.
- The independent M3 job verified 1,000 × 64, measured 2,921.28 s and used 1.6229 allocated
  GPU-hours by the gate's convention. The logged normal chain sum is 3.0707 hours, no missing
  stages. All GPU scripts together took 4.3618 hours on two T4s (8.7237 device-hours). The
  comparisons and capacity measurement account for work outside the normal chain. No further
  submission was made.
- Six additional build logs show different four-decimal losses at step 200 of the independent
  launches, before interruption. The three common-prefix runs print identical loss at 2,100,
  different values at 2,200 and diverge on 48/50 observations for each pair. Counts match.
  Compare the first 200 updates with component hashes before repeating a long quality test.
- The phone candidate fails M1.resume_psnr and M2.mask_iou, with 18 passes, one accepted depth
  exception and three pending. The owner asked to leave the new PLY pending. M0.check_green
  and the shared direct silhouette review also remain open. Replacing only the phone would give
  20/27 binding IDs and 51/59 distinct checks satisfied including exceptions. Keep the historical
  phone report intact. Permission to run C3 B does not by itself resolve the §8 opt-in question.
- All 15 masks on object 64 touched the outer 1% of the image, none reached 0.50 IoU, and the
  photos did not establish a distinct movable object. Keep its three panels as simulation evidence.
  On the same original proxy v3, object 20 matched 4,599 points exactly and 24/25 masks reached
  0.50. A [separate one-metre edit](../docs/results/living_room.observed-edit.json) defined
  24 additional pairs with a blind R sheet. Coverage alone blocked 372/693 predicted box closures
  before the edit and both coverage and geometry blocked the rest. All 16 C3 B closures with
  valid endpoints still had 0.432–0.463 m continuous box clearance. The panel, predictions and
  summary replayed byte for byte. These discrepancies still need physical measurements.
- The owner confirmed there is no separate survey. All four panels are unlabelled. The private
  Vietnamese worksheet `reference/survey/field/guide.html` links two original photos and both
  CSVs. Local browser checks covered all 24 codes, the coordinates, four blank readings per row,
  desktop, mobile and print layout with no external requests. Keep the second room and viewer
  switch on hold. The [verification record](../docs/runbooks/living-room-verification.md)
  includes the protocol, current counts and next investigations.

### Final local verification, 2026-12-15

- After adding the observed-edit checks, both final `make check` runs passed 1,582 CPU tests and
  deselected two GPU tests (3.11.14 in 788.54 s of pytest and 3.13.7 in 670.79 s). Both isolated
  `e2e-cpu` runs passed the one applicable synthetic gate. Replaying their 64 frames reproduced
  all 223 object-frame counts of the direct review on each Python. This repeatability leaves the
  observed mask errors and pending human review intact.
- The four local re-scores and candidate report passed evidence verification. The three generated
  S1 reports matched their current re-scores apart from the generation timestamp. No archived
  phone report was changed. The viewer tests, private worksheet check and generated documentation
  checks passed. The local checks do not satisfy the clean CI requirement. No staging, commit,
  push, additional campaign or release promotion.

### 2026-12-15 — lightweight review on the M1 Pro

- The owner asked about moving work off Chrome while the Mac is busy. For a review, prefer
  [selected outputs from completed private jobs](../docs/runbooks/kaggle-run.md#review-a-completed-run-on-a-busy-mac).
  Use the CLI for remote status and downloads. The S5-A10 reference remains the M1 Pro in regular Chrome.
- Retrieved only the first rollout's RGB, proxy and metadata from the existing f1214 learning job v1,
  plus the log returned by the CLI. Both H.264 clips decoded all 60 frames at 256 × 192, 12 fps.
  The files remain in `out/diagnosis/world2-closeout-20261214/light-review/`. No new GPU job or
  fresh acceptance run was needed. No browser settings were changed.
- The owner selected private Kaggle jobs for future heavy work and lightweight review on the
  Mac. No job was submitted. With permission, lowered the CPU scheduling priority of the active
  `review-fixes` pytest process (PID 72696) from nice 5 to 15. Verified that it continued running
  and that its `uv` and `make` parents stayed at nice 5. The change applies to that run only.

## 2026-12-15 — World2 roadmap and engineering onboarding videos

- Created a 6:41 engineering guide and 1:28 roadmap overview under the ignored
  `out/onboarding-2026-12-15/film/`. Open `Watch.html` for the chapter player, transcript and
  interactive chair experiment. The portable bundle is `out/onboarding-2026-12-15/World2-Onboarding.zip`.
- Used the 15 December PRD, specs S1–S8 and current reports. Kept the proposed releases distinct
  from sign-off and the f1214 comparison separate from the archived phone verdict. The visuals use
  the Mip-NeRF 360 room benchmark and synthetic SimRoom. No private phone footage was included.
- Verified both MP4s, all 11,742 frames, chapter timing, English audio with and without music,
  English and Vietnamese subtitles and 51 simulated chair positions. The CPU lab reproduced both
  drives (1.50 m and 0.52 m) and the first block at zero-based step 25. All 105 focused tests and
  `make docs-check` passed. No product code or acceptance evidence changed.
- For a future refresh, recheck PRD §§6 and 8 and the generated scene verdicts before updating the
  status screens. Existing release decisions remain open.

## 2026-12-16 — Which position details matter to a navigation decision?

- Reviewed the proposed shared state for VLMs, VLAs, JEPA and simulation. Replayed the frozen
  f1214 inputs locally. The private note, CPU scripts and aggregates are in the ignored directory
  `out/diagnosis/state-resolution-20261216/`. No product code, acceptance files or defaults changed.
- Across 1,729 commands on the same 20 goals in four arms, substituting cell centres missed 77 of
  154 commands with at least one refused substep. With correct cell and yaw, translating the whole
  cell certified 1,370 clear commands under the grid rule. Of 359 unresolved commands, 205 went
  through at the recorded position. With exact positions already in memory, the Python cell test
  plus fallback took 9.55 µs per command versus 4.86 µs directly. These are correlated simulation
  samples and local function timings. They supply no physical labels or end-to-end latency estimate.
- Replay reproduced the aggregate JSON byte for byte. Both scripts passed Ruff and mypy. The
  remaining question is whether a measurement worth acquiring changes a decision on held-out routes.
  The independent object 20 survey on the earlier v3 reconstruction is still pending.

## 2026-12-16 — World state research and proposed implementation roadmap

- Wrote the Vietnamese research study in `docs/08-decision-sufficient-world-state.md` and its
  implementation proposal in `docs/09-world-state-roadmap.md`. The README links both. The
  offline diagram in `docs/diagrams/world2-decision-loop.html` shows the proposed evidence,
  constraint and feedback paths. The W codes belong only to the proposal.
- Added `docs/results/living_room.decision-state.json` with aggregate counts and hashes only.
  Reconstructing the union of independently inflated masks on f1214 located 148 first refusals
  in geometry alone and 6 in coverage alone. These counts condition on the drives that were
  executed. Widening each side of the cell by 5 cm and allowing 5 degrees of initial heading
  error reduced whole-cell certificates from 1,370 to 919 in the hypothetical sensitivity test.
- The PDF and the reproducibility bundle live under ignored `out/world2-research-20261216/`.
  Replayed both reports from the unpacked bundle byte for byte. Independent repeat medians were
  4.96 and 9.46 microseconds per command for direct and adaptive checks on this machine. Checked
  all 34 PDF pages, internal links, the standalone example, diagram geometry and `make docs-check`.
- Next proposed work is a CPU-only replay and read-only decision record on synthetic cases.
  The original v3 survey still needs independent measurements. No release, viewer, second-room
  or GPU decision changed. Product code, acceptance evidence and defaults were left alone.

## 2026-12-16 — World2 scope review and go-to-market options

- Compared the original project at `a7c3664` with ADR-016, ADR-022, the PRD and the proposed
  world-state research. The private brief is in
  `out/strategy-2026-12-16/output/pdf/World2-Scope-and-GTM.pdf`. The buyers, pilot and targets
  are proposals. No acceptance criterion, release decision or permission changed.
- [Mundo](https://github.com/Luo-Yihang/Mundo) now reports a 30 November inference-code and
  weights release. Recheck the PRD §2 availability assumption before planning a comparison.
  No head-to-head run or customer outreach took place.
- Replayed the SimRoom chair exercise locally (1.50 m before, 0.52 m after). Reviewed all
  four rendered pages and checked the eleven embedded web links and four bookmarks.

## 2026-12-16 — 360° installation and phone contributions

- Reviewed the [Mundo study](https://arxiv.org/html/2611.37932v1) and released view sampler,
  [Scaniverse guidance](https://www.nianticspatial.com/en/blog/scaniverse) and Niantic's
  historical crowd mapping figures. The proposal separates a managed baseline from reviewed
  phone reports. Cross-device map updates and independent physical accuracy remain untested.
- Checked the proposed 120 × 12 unmasked S6 input order. Selecting 48 evenly spaced images
  picks 48 distinct panoramas. This tests indices only, with no Mundo inference or new capture.
- Saved the private brief and offline economics model under `out/strategy-2026-12-16/output/`.
  Inspected the four rendered pages and 15 source links, tested the calculator at mobile and
  desktop widths, checked the printed view and CSV and cross-checked 500 scenarios.
- A future same-zone comparison would need an independent reference and authorization.
  No product, release, viewer, second-room or GPU decision changed.

## 2026-12-16 — Capture roadmap, PRD and specifications

- Recorded the owner's installation priority in ADR-052. The proposed v1.0 combines the
  existing S1–S5 requirements with a managed 360° installation under S6. The S4 flat phone
  control retains its own evidence. Direct raw import stays v1.1 P1.
- Added [S6b](../docs/specs/S6b-phone-at-scale.md) for v1.1. Staff can set up a smaller
  site by phone alone or check a known zone against an approved 360° or phone revision.
  The pilot compares installation methods in the same zone, then evaluates repeat checks,
  reviews, rollback, actual visits and cost per verified outcome. FR-F5 still needs a
  different physical place. The S7/S8 research scope stays in v2.0.
- Updated the [roadmap](../docs/04-roadmap-and-risks.md), [PRD](../docs/05-prd.md),
  evaluation protocol, guide and release references. The historical M0–M6 table, gate
  definitions, measured results and generated scoreboard are unchanged.
- `make docs-check` and `git diff --check` passed. All 336 focused CPU tests passed across
  docs sync, gates, pre-flight, registration, lens handling and acceptance reporting. Checked
  Markdown tables and links, the S6 YAML and JSON examples, the S6b counting example and
  traceability of both P0 requirement sets to their proposed checks.
- Next, use synthetic fixtures for the S6 projection and grouping tests. Q11 concerns
  eligible footage and independent measurements. Q17 covers pilot conditions before field
  work. Keep the original v3 object 20 survey first, separate from the object 64 simulation.
  No product code, release verdict, field permission, second-room hold, viewer hold or GPU
  authorization changed.

## 2026-12-16 — World2 videos for the 360° installation and phone rollout

- Updated the 1:57 product roadmap and 9:58 engineering guide in the ignored
  `out/onboarding-2026-12-16/film/`. Open `Watch.html` for both cuts or use
  `out/onboarding-2026-12-16/World2-Onboarding.zip` offline. The December 15 cuts remain intact.
- Followed ADR-052 and PRD §§6 and 8. The proposed v1.0 S6 installation uses a trained
  operator and a stitched 360° walk. The S4 flat phone control has separate evidence.
  S6b in v1.1 covers staff phone setup at a second site and reviewed changes against an
  approved 360° or phone revision. The comparison of both methods in one zone and the
  repeat-visit cost example are illustrative. S7 and S8 stay in v2.0.
- Rebuilt the transcript, first-day guide, English narration, score and English and Vietnamese
  subtitles. Added an offline panorama split exercise. SimRoom supplies the new camera views.
  The Mip-NeRF 360 benchmark and aggregate phone metrics provide no S6 installation evidence.
- Decoded all 17,168 frames and checked native playback, both audio mixes, the four subtitle
  tracks, all 11 chapter jumps and the extracted archive. Tested all eight split assignments.
  All 51 chair positions matched the CPU simulator. The 245 focused CPU tests passed.
- For the next update, revisit S6-A5, the permitted footage and scale checks in Q11 and
  the S6b pilot conditions in Q17. No product code, approvals or acceptance results changed.

## 2026-12-16 — S6 implementation order and split check

- Checked the current `ColmapDataset` split in memory with 120 synthetic panorama IDs and 12
  consecutive view names per ID. With the default stride of 8, all 120 IDs appeared in both
  training and validation. Applying the same stride to the IDs in a separate calculation
  gave 105 training panoramas, 15 validation panoramas and zero overlap. Both partitions
  kept 1,260 training views and 180 validation views. This checks indexing only.
- Proposed first implementation under [S6 §8](../docs/specs/S6-360-footage.md#8-build-order)
  covers projection routing, the synthetic view cutter and source identity (A1–A3), with
  the overlap case as a regression test for A5. The independent object 20 measurement and
  Q11 footage decision remain open. No product implementation, field work or GPU run began.

## 2026-12-16 — Five capture sprints and Kaggle offload

- Linked the proposed [five-sprint plan](../docs/superpowers/plans/2026-12-16-capture-sprints.md)
  from the roadmap. The [S6 installation tasks](../docs/superpowers/plans/2026-12-16-s6-installation.md)
  and [S6b phone pilot](../docs/superpowers/plans/2026-12-16-s6b-phone-pilot.md) map 21 P0
  requirements to 22 acceptance criteria. Checked the references, links and task coverage.
- Prefer private Kaggle T4s for GPU stages and private CPU workers for heavy CPU work.
  Keep focused tests, privacy, local M0 evidence and the reference Chrome check on the Mac.
  Rendered nine default and nine proposed scripts offline with placeholder pins. The proposed
  chain selects six T4 stages and three CPU stages. Override the default capture and evaluation
  inputs to omit benchmark data and optional refiners. The current uploader takes HEAD only.
- Start with S6-A1–A3 on synthetic input and the A5 regression fixture. Prepare task C1 for
  validating candidate changes remotely in parallel. The worker has yet to be built or timed.
  The object 20 survey, Q11 export and Q17 pilot decisions remain open. No product code,
  upload, job launch, field work, spending or release decision resulted from this review.

## 2026-12-16 — Review of installation and phone pilot exits

- Drafted [ADR-053](DECISIONS.md#adr-053--installation-and-pilot-exits-2026-12-16) and
  aligned the [closure plan](../docs/04-roadmap-and-risks.md#what-happens-next), PRD,
  evaluation plan, specs and sprint plans. All four rulings remain proposed. The stored
  phone report and f1214 stay separate. Verified the external publication and capture guidance.
- Proposed one internal measured zone, paired A* reporting in v1.0 and latent comparison
  in v1.1. A complete negative pilot can support a decision against expansion. Missing
  evidence or a safety failure blocks exit. The opening tolerance needs review.
- Next, review the isolated diff under `out/review/adr-053/` and resolve Q10, Q11 and Q17.
  Original v3 object 20 (date: owner to set), the second room and viewer holds remain open.
  No code, results, gates, permissions or release decisions changed.

## 2026-12-16 — ADR-053 follow-up review

- Reproduced the synthetic doorway refusal at 0.82 m. The proposed opening
  tolerance still lacks a derivation. Updated the stored phone displacement note and requested rulings on the
  exception count, pilot restarts and v1.0 blockers. D1–D7 remain proposed. See
  `out/review/adr-053-r2/`. No field or GPU run was authorized.

## 2026-12-16 — ADR-054: the owner accepts ADR-053

- The owner answered "accept as recommended, yes to a third exception, then commit". Recorded as
  [ADR-054](DECISIONS.md#adr-054--adr-053-accepted-installation-and-pilot-exits-accepted-2026-12-16)
  with a note under ADR-053. PRD Q10 is answered. Aligned CLAUDE.md, README, the PRD, the roadmap,
  the evaluation plan, S2, S3, S6, S6b, the glossary, `docs/09` and the three sprint plans.
- Added two points ADR-053 left out. Keeping S4 probably means using the C3 B exception. ADR-035
  names two further routes for FR-C5.
- Open: the date of the object 20 survey, which did not come with the ruling, then the D5
  diagnoses, the D6 worst-view inspection and the CPU study of door-width passages. Q11 and the
  rest of Q17 remain open. No spec, threshold, run or spending was accepted or authorized.
- The documentation commit includes the result records it links to, except the viewer bench page
  (`docs/results/viewer.json`, `viewer.md`): its renderer and test are code changes and go together.
  The code, tests, configs, kernels and experiments of the earlier sessions stay uncommitted.

## 2026-12-16 — The world-frame colour fix and the campaign code, committed as their own change

- The code, tests, configs, kernels and experiments that the ADR-054 entry left uncommitted are now on
  `feat/sh-world-frame-campaign-evidence`, stacked on `docs/adr-054-accept-adr-053` because the evidence map
  and a test read `docs/results/simroom.silhouette.json` from that branch. The viewer bench page goes with its
  renderer here. No threshold, gate or run changed.
- Two docs on the documentation branch failed `ruff format --check` on their Python blocks; formatted there.
- `make check` on this change: 1582 passed, 2 deselected, 496 s of pytest; the docs check is current.
- Open: GitHub reports the repository as public, while ADR-026 says it stays private. The owner settles this
  before either branch is pushed.

## 2026-12-17 — ADR-055: repository visibility is not a release

- The push of the documentation and code branches was held on 2026-12-16 because GitHub reports the
  repository as public while ADR-026 says it stays private. The owner said: "I made the repo
  originally private but changed to public occasionally due to limit free minutes of github
  private", and chose to correct the record. Recorded as
  [ADR-055](DECISIONS.md#adr-055--repository-visibility-is-not-a-release-accepted-2026-12-17) with
  a note under ADR-026. `CLAUDE.md` and PRD Q9 say the same.
- Still true: no release is public, no licence is chosen, and no image or raw data of the owner's
  place goes in git.
- A scan of the 462 commits behind the two branches found no secret and no image of the place.
  Five commits of November hold a home-directory path. Commit metadata carries the authors' email
  addresses.
- Open: the licence of the Mip-NeRF 360 benchmark images shown in `docs/results/` has not been
  checked. The reading of PRD Q14 in ADR-055 is the orchestrator's and awaits the owner. The date
  of the object 20 survey is still to be set.
- CI then failed on both branches at the `check (3.13)` type check, in code neither branch touches:
  CI installs the newest packages, and mypy 2.5.0 rejects three `.max()` calls in
  `src/world2/proxy/planes.py`. Fixed as its own change (PR #22, `np.max`, same values) and merged
  into both branches. CI still installs without the lock file, so the next release can do the same.

## 2026-12-17 — CI installs the versions of `uv.lock`

- The owner asked: "make CI use uv.lock, then run make check-record". Until now CI installed the
  newest packages that `pyproject.toml` allows, which is how mypy 2.5.0 broke the type check
  earlier today.
- `.github/workflows/ci.yml`: the install step exports `uv.lock` as constraints
  (`uv export --locked`) and installs with `uv pip install --torch-backend=cpu … --constraints`.
  Every version now comes from the lock. Torch stays the CPU build of the locked version: the lock
  pins torch from PyPI, which on Linux is the CUDA build with 15 `nvidia-*` packages, so a plain
  `uv sync --locked` was not used. `--locked` fails the job when `uv.lock` is stale.
- Checked before the push with `uv pip compile` for Linux x86-64 on Python 3.11 and 3.13: 53
  packages each, every one at the lock's version (mypy 2.4.1, numpy 2.4.6 and 2.5.4, pytest 9.2.0,
  ruff 0.17.3, torch 2.15.0+cpu), no `nvidia-*` package.
- Consequence: a newer package no longer reaches CI by itself. Someone has to run `uv lock --upgrade`
  and commit the lock. Kaggle is unchanged (`uv pip install --system`, no lock).
- Next: `make check-record` on the merge commit, once its CI run on `main` has finished. The record
  is under `out/` and is not in git.

## 2026-12-17 — Phone restart and mask repairs, room locality, doors and FR-E8

The owner requested both f1214 repairs, a look at the first divergent operation with
a private Kaggle T4 if needed, the room edit's worst view, a door-width study and
then the paired report. Worktree based on `da9bd44`. [ADR-056](DECISIONS.md#adr-056--phone-repairs-and-room-edit-evidence-2026-12-17)
records the engineering choices and the dated ADR-054 D6 finding.

- **Phone boxes.** Recovered the old fit and reproduced all 600,000 assignments. Five
  support changes took the median from 0.49436 to 0.47215. The largest losses were
  on 39 and 76. Use stable ties for equal lift counts. On the phone enable bounded
  refinement with adjustable elevated bottoms and check proposed supports against
  all member masks. Keep the registered fit score and report the export separately.
  [The two replays](../docs/results/living_room.repair.md) scored 0.55904 on 79 old
  objects and 0.53420 on 84 new ones at both steps. The 24-camera refinement holdout
  scored 0.56117 and 0.51797. The lift used all views. Mobility changed. With C3 B,
  nine of the old requests have a blocked endpoint on the old splat after refitting.
  No downstream score carries over.
- **T4 restart.** The saved logs show step 2,200 at four decimals. The diagnostic replay
  first differed at step 2,001 in the SSIM image-product convolution's backward pass.
  Tests on fixed inputs also isolated unordered pixel and direction derivatives and
  differences in the multinomial draw. The first ordered version failed gradient parity.
  Splitting the colour contributions passed that test but the trace still differed at
  sampling. Using the restored CPU generator there completed the repair. The short
  trace matched through step 2,200. In the separate full trial the three shared-prefix
  PSNR gaps and the independent interruption gap were all zero at step 7,000. Five
  evaluations matched per camera, including a no-op reload. Verified all 24 output
  hashes and matched the 600,000 checkpoint Gaussians to both exports. The new PLY
  remains pending. The [numeric evidence](../docs/results/living_room.restart.json)
  records the overlays and hashes. The four completed scripts used 0.983 session-hours
  on T4 pairs (1.966 allocated GPU-hours). The earlier failed gradient test stopped at
  about 74 s without a receipt. These diagnostics are outside full-chain accounting.
- **Room.** Two separate T4 orbit jobs took 102 s and 135 s. All 24 original scores
  matched. Foreground box 10 hides box 26 in view 8. Moving 26 alone reproduces the
  loss. The score remains 37.81034 dB against 40 dB. The first CPU replay stopped at
  a support mismatch. Checking the archived exporter with its own overlap rule
  reproduced the old poses. Refitting raised mask agreement but dropped the minimum
  to 33.88563 dB. Keep the original demo. D6 covers this demo only.
- **Navigation.** Ran the [door-width study](../docs/results/door-width.md) first.
  For the 82 cm gap the default grid admitted 0/40 placements and the 5 cm grid
  admitted 40/40 at the same margin. No planner change. Added `world2 edit-compare`
  and the [paired room report](../docs/results/mipnerf360_room.edit-comparison.md).
  The same 20 requests reached 15 goals before and 16 after. Plans 0 and 6 changed.
  No refusals. Only 6 gained a reached goal. Removing 18 alone reproduced every
  after-drive record. The original settle still moved object 11 by 0.384 m.
- **Validation.** `make check` passed on Python 3.11 and 3.13 (1,599 passed and
  three deselected on each). SimRoom CPU end to end and acceptance passed on both.
  Both interpreters reproduced the study and paired JSON byte for byte. Forcing
  one CPU thread in an earlier local run changed five S2 reference comparisons
  at the last decimal places. Both normal checks passed without touching tolerances
  or reference data. Rechecked the phone evidence with `acceptance --verify`. The
  component report is pending, with zero binding failures. No archived reports,
  gate thresholds, attestations or generated scoreboard blocks changed.
- **Private review.** The standalone `phone-report.html` and `room-report.html` and
  the private inputs and logs stay under ignored `out/repair-20261217/`. Browser
  checks covered all 1,171 original object observations and the 20 paired drives,
  the three failed views and doorway controls. Git-facing phone results are numeric.
- **Open.** S4 still needs a complete consistent chain and its own approvals. The
  prior campaign stays closed. No new recording, upload, full run or release follows
  from the checks. The hold on another place and the independent object 20 survey
  are unchanged. Better ownership and foreground geometry remain open for future edits.

## 2026-12-17 — Full S4 phone pipeline with both fixes, r1217

- **Scope.** The owner requested the complete T4 run with both fixes and left the
  new PLY review pending. [Comparison](../docs/results/living_room.r1217.md) and
  [measurements](../docs/results/living_room.r1217.json). The source was
  `da9bd4454a2f7ea9d7aaf5b78dfe9bba7d286274+worktree.8aca561adc5f13d6`. New local
  capture on the same two clips registered 549/610. Both raw clips stayed local.
  All 193 source files and 616 capture files matched the private dataset download.
  The five private Kaggle jobs used version 1. GPU jobs each reported two Tesla T4s.
  The checks below refer only to this run and the shared repository and SimRoom gates.
- **Both fixes.** Ordered gradients gave zero PSNR gap for the independent restart
  and all three comparisons from a shared step-2,000 checkpoint. The eight evaluation
  views matched in all five evaluations. Mask-guided fitting raised median IoU from
  0.25923 to 0.49959545. The exported median was identical. The local replay matched
  all 600,000 object assignments. No support move was proposed. Nine of 19 objects
  cleared 0.50. Naming accepted zero, with a maximum confidence of 0.3362.
- **Floor.** The plane left 22.17% of the sparse points below the threshold and 67 of
  88 preliminary boxes fell outside the room. With only the estimator switched to the
  sparse fallback, a local replay retained 82 boxes, reached 0.56091 at fit and export
  and sampled 18 of 20 goals. That diagnostic stops at sampling. None of its outputs
  fed the full chain.
- **Learning and evaluation.** 300 × 60 training frames, 300 V-JEPA 2 feature sequences,
  16,000 predictor steps on the rollout split. Dead reckoning and all three controls
  reached 20/20 using C3 B (`coverage_min_frac = 0.005`, ADR-054 D2). All requests
  were in one 0.88 m² component. The default sampled zero. The local drive breakdown
  matched the T4 output byte for byte. Real-photo position remains pending under ADR-048
  because the rendered control missed with 0.3281 m. Real medians were 0.3270 m and
  3.37°. The primary GPU stages used 2.3608 h. The separate 1,000 × 64 benchmark
  passed at 0.7949 allocated GPU-hours.
- **Verification.** All five receipts and 33 declared outputs verified under ignored
  `out/s4-full-20261217/`. The private report is `candidate-acceptance/report.md`.
  Re-scoring matched the first record apart from its timestamp. The rerendered Markdown
  and JSON matched byte for byte. `acceptance --verify`, `make docs-check`,
  `git diff --check`, 317 focused tests and `make check-fast` (1,369 passed) succeeded.
  The shared CI record is for clean `da9bd4454a2f` and does not cover the working-tree fixes.
- **Open.** Acceptance failed with 19 binding passes, 2 failures (mask IoU and naming),
  2 pending (new PLY and shared silhouette review) and 1 depth exception. The PLY was
  hashed only. No attestation, gate, archived report, scoreboard or original evidence
  map changed. Investigate floor selection before attributing the result to better
  planning. The hold on the second place and the original object 20 survey are unchanged.

## 2026-12-18 — Check the floor, names and skipped planning requests (ADR-057)

- **Scope.** The owner requested a floor fix, a naming check and an explanation for
  the sparse 18/20 draw. Kept the r1217 PLY review pending. Reused the fixed r1217
  reconstruction, capture, masks and model cache. The full campaign remains closed.
- **Cause and change.** One plane met the 5% RANSAC cutoff (3,260 of 60,000).
  Its warning had no effect on alignment. `living_room` now enables
  `proxy.verify_floor_candidate`. A sparse alternative must clear the warning,
  increase clearance, span two directions and reproduce its peak in held-out
  tracks. The initial normal search also respects smaller caller tilt limits.
  The count below the floor cutoff fell from 13,429 to 539 out of 60,585 tracks.
  Five held-out folds gave 519 of 60,585. The other two reconstructions kept
  identical planes. The 1.40 m scale prior still lacks an independent measurement.
- **Controls.** A full-rank strip and an accidental height peak in uniform clutter
  defeated the initial check. After adding the span and split checks, all 300
  spurious controls retained the candidate and all 200 floor controls selected
  the lower layer. Regression tests include a rotated capture, a same-slab
  lower face, insufficient clearance and a missing window.
- **Results.** [Floor, naming and sampling](../docs/results/living_room.floor.md)
  and the [measurements](../docs/results/living_room.floor.json). Private Kaggle CPU
  `world2-floor-living-room-p1218` v2 ran the final code
  `da9bd4454a2f+worktree.b65c493e46b9684e`. Verified all 12 inputs and 18 outputs.
  Its program, object assignments, labels and named program matched the initial
  v1 comparison. Both fitted and exported medians were 0.55995636 on Kaggle and
  0.56091033 locally. All 600,000 assignment rows matched on each replay. The
  local program reproduced the original sparse diagnostic byte for byte.
- **Naming.** The original CLIP rows reproduced exactly. With the corrected
  proxy, 13/82 passed the unchanged criteria, up from 0/19. Verified 410
  corrected crop selections. Of the 65 crops for accepted labels, 46 were
  distinct image windows. Two box IDs shared all five. The backpack label
  came from projected bounds and is visually ambiguous. The count alone cannot
  establish accuracy. No geometry, physics or ID changed during naming.
- **Sampling.** The [offline audit](../experiments/goal_sampling.py) reproduced
  the original sparse 18/20 draw under C3 B (0.005, ADR-054 D2). At seed 0,
  requests 13 and 14 spent 100 attempts on 93 too far, four too close and
  three disconnected. The grid had 170,628 feasible ordered pairs. On the
  corrected Kaggle proxy, requests 8 and 17 exhausted their 50 attempts.
  Swapping four footprints into the local program reproduced the 50 changed
  cells and the Kaggle draw. The default cut gave zero eligible pairs.
  No draw, gate, rollout or planning setting changed. No corrected drives ran.
- **Verification.** `make check` passed 1,615 CPU tests under Python 3.13. The
  focused Python 3.11 run passed 166 tests. All three two-cut sampling audits
  matched across versions. The isolated SimRoom end-to-end target and acceptance
  verification passed. The component map keeps learning and drive results out.
  Mask IoU, naming and settling passed. Planning and the new PLY review remain
  pending. All 20 preserved hashes matched, including the original full report,
  acceptance evidence, thresholds and attestations. Private checks and receipts
  are under ignored `out/floor-20261218/`.
- **Timing control.** The first naming pass on v2 took 972 seconds. A separate
  private Kaggle CPU job, `world2-floor-cached-p1218` v1, staged eight verified
  CLIP files on worker-local storage. Its original and corrected passes took
  52 and 68 seconds. Verified 14 JSON outputs and matched all eight comparison
  hashes against v2. The different worker prevents attributing the delay to
  storage alone. Both jobs finished. Control receipts are under ignored
  `out/floor-cache-20261218/`.

## 2026-12-18 — Complete the goal draw and rerun S4 on Kaggle T4 (ADR-058)

The owner requested 20/20 sampled goals, another full S4 run and a pending PLY
review. [r1218](../docs/results/living_room.r1218.md) uses the same two private
clips. Its [measurements](../docs/results/living_room.r1218.json) and private
workspace `out/s4-full-20261218/` are separate from the earlier campaigns.

- **Sampling.** Enable `jepa_plan_eval.fill_missing_goals` only for
  `living_room`. Finish the original draw, retain each first distinct ordered
  pair in place and fill skips and repeats from remaining eligible pairs
  before any drive. All four arms receive the same episodes. The distance
  band, yaw, seed, grid, budget and success rules stay fixed. On the two
  corrected r1217 grids, seed 0 kept all 18 valid episodes and filled
  indices 13 and 14 locally, 8 and 17 on the Kaggle proxy. The default
  0.1 cut still admits zero eligible pairs.
- **Controls.** Compared the archived sampler in a separate process with
  the new one over seeds 0–99 on both corrected proxies and the fresh solve.
  All 5,751 valid episodes matched, including paths and headings. Filled
  the remaining 249 slots. All 300 sets now have 20 distinct pairs.
  Confirmed the 160 route inputs on the unmodified f1214 and r1217 proxies.
  A separate A* census over 300 small grids and 107,255 ordered pairs
  checked directional exclusions and genuine shortages.
- **Capture.** The first solve registered 548/610 and failed before upload.
  An isolated second solve registered 565/610 under the same 90% minimum.
  Keypoints, descriptors and 6,110,131 raw matches agreed by image name.
  Geometric verification differed on 12,575 pairs. The exact cause of the
  variation remains unknown. All 193 source and 616 prepared capture files
  matched the private round trip. The raw clips stayed local. The frozen
  runtime is `da9bd4454a2f7ea9d7aaf5b78dfe9bba7d286274+worktree.c00576ef30795801`.
- **Reconstruction and proxy.** The T4 run reached 27.33453 dB and 0.92929
  SSIM at 7,000 steps. All four restart gaps were zero. The floor guard
  reduced the fraction of low tracks from 17.94% to 0.78%. All 600,000
  assignments matched. Median mask IoU was 0.57560 at fit and export.
  No candidate box was pruned outside the room. CLIP named 14/80 with 14
  distinct crop sets. Reproduced all 400 crop choices.
- **Driving.** On C3 B (0.005, ADR-054 D2) the fresh grid had 20.31 m² free.
  Seed 0 already filled the 20 slots. The four arms each completed 20 drives.
  The headline reached 17, without re-localisation 16, pose-head heading 19
  and true pose 17. Executed A* missed the same three goals as the headline.
  The local breakdown matched the remote bytes. Real-photo median position
  error was 25.85 cm and the rendered control missed at 23.14 cm. Position
  stays pending under ADR-048. Real-photo yaw passed at 3.51°.
- **Offline verification.** Added `--plan-metrics` to the sampler audit.
  Python 3.11 and 3.13 reproduced all 80 inputs. In the true-pose arm,
  one action had one blocked frame and none had two. The majority label
  therefore had no positives. The first local comparison stopped at the
  undefined AUROC. Applied the strict report writer to source metrics,
  capture and real-photo summaries in `phone_audit.py`. The verifier now
  compares the converted values and every replacement path. It verified
  all three full campaigns. Both local tools stayed outside the frozen
  runtime and uploaded payload. No remote output changed.
- **Jobs.** Verified all five private Kaggle jobs at v1 and 33 declared
  outputs. The source and capture used `shengruan/world2-lr-r1218/1`.
  Each of the three GPU jobs reported two T4s. Naming and evaluation used
  CPU workers. The seven GPU stages in the ten-stage chain totalled 2.8812
  hours. The independent 1,000 × 64 workload took 2,508.6 seconds with
  setup and inspection, or 1.3937 allocated GPU-hours. Total script time
  for GPU jobs was 4.1157 hours or 8.2313 device-hours, including controls.
- **Acceptance.** The separate map gave 21 binding passes, zero failures,
  two pending and one exception (SimRoom depth, ADR-024). The new PLY and
  the shared SimRoom silhouette stay pending. The PLY hash is
  `987547c9a5f7437c8dc8f9cf4f0335b0616acbf0ff92b4dcee419f4828d6d859`.
  No PLY review took place. The clean-base CI record does not cover the
  uncommitted work. No prior gate register, report or attestation changed.
- **Verification.** Final `make check` on Python 3.13 passed 1,626 tests
  with three GPU tests deselected. The isolated SimRoom `make e2e-cpu`
  and acceptance passed. Python 3.11 passed the focused planning, S2 and
  audit tests. Independently verified the five receipts and regenerated
  the acceptance results under both versions. Every gate record agreed.
  Rendering the same evidence and acceptance record gave byte-identical
  JSON and Markdown. The numeric summary matched on regeneration. Checked
  47 figures in the narrative against that summary and rechecked all 29
  preserved hashes.

## 2026-12-18 — Diagnose missed drives and fix real-photo localization (ADR-059)

The owner asked about goals 3, 4 and 18 on r1218, requested a real-photo
localization fix and left PLY review pending. The [component report](../docs/results/living_room.localization.md)
and [numbers](../docs/results/living_room.localization.json) use the existing
private inputs. Job records and checks are under `out/reloc-20261218/`.

- **Navigation.** Replayed all 80 saved drives. Both the headline and the
  true-pose control missed the same three. The headline switched between
  forward and reverse 13, 15 and 14 times on those drives. No successful
  drive switched more than six times. Extra clearance disconnected six
  routes. The fallback uses waypoints from the execution grid while the
  cost still uses the extra 10 cm. In the true-pose replay, 16, 13 and 18
  of 40 segments to the target crossed occupied cells.
- **Controls.** The executed A* baseline repeated the same refusals at
  objects 8 and 11. Doubling the time raised blocked moves from 150 to 390
  without reaching another goal. Turning first reached 20/20 with zero
  blocks in that diagnostic. On the six disconnected routes, dropping
  the extra planner margin recovered goal 18 but raised blocked moves
  from 29 to 83. The production planner remains at 17/20.
- **Localization.** Traced all 40 archived rendered controls on private
  T4. The first grid pass increased position error on 31. Twelve could
  no longer recover even with optimal remaining steps. The new
  `sift_depth` search uses mutual SIFT matches, rendered camera-axis depth
  and a bounded planar fit. It verifies each accepted update by rendering.
  Only `living_room` opts in. The search has its own resume key. The
  original grid and planner remain available with their prior settings.
- **Real photos.** Used renders of the first 40 cameras to choose the
  solver. Froze `reloc.48030318fbd77777` and passed 160 rendered trials
  before using the new solver on photos. On the same 40 photos, median
  position fell from 25.85 cm to 1.64 mm and yaw from 3.514° to 0.017°.
  On the remaining 31 views, medians were 1.50 mm and 0.010°. Every view
  met both limits with both controls. Both logged S4 checks passed on
  each panel. COLMAP is the reference for one capture.
- **Inputs.** All 616 prepared capture files matched. The private CPU
  check reproduced all 71 T4 image and camera fingerprints. No overlap
  with the 494 training images by file, decoded pixels or resized pixels.
  On the Mac, hashes first differed during resize and the camera transform.
  An exact area comparison bounded the image difference below 0.41 of an
  8-bit level. Both Python versions reproduced all 213 cached rows from
  matching keys and rejected the grid and the different Mac fingerprints.
- **Waypoint trial.** Tested the same six routes on private T4 with the
  original margin. When a blocked cell hid an intermediate target, shortened
  lookahead in 5 cm steps until a target was visible. The two fresh control
  runs matched except for timing. Both reproduced all six archived outcomes
  with five different action sequences. Shorter lookahead changed targets
  first at decisions 11, 0 and 9 on goals 3, 4 and 18. The first different
  commands came at 12, 10 and 10. Blocked moves fell from 29 to one, with
  no additional goals reached. Every action on the three successful routes
  stayed the same.
- **Scope and cost.** Eight private Kaggle T4 jobs totalled 0.977 hours of
  script time, or 1.955 allocated GPU-hours. The CPU input check took 84.7 s.
  All nine receipts and 17 files verified. The six changed source and config
  files matched the photo job exactly. These are component measurements.
  The original full run, evidence maps, thresholds, exceptions and all
  attestations remain unchanged. The r1218 PLY and shared silhouette await
  review. No new capture or PLY review took place.
- **Verification.** The final `make check` passed 1,651 tests with three
  GPU tests deselected on Python 3.13. Python 3.11 passed 113 focused tests.
  Earlier CPU thread limits changed five S2 golden values by less than
  0.0000001. Both ordinary full runs passed without changing references or
  tolerances. Isolated SimRoom `e2e-cpu` and acceptance passed. Both Python
  versions agreed on the original 80 drives, the 24 new drives and the photo
  comparisons. All four evidence maps verified on both versions. The photo
  reports rendered identically. Checked 126 table entries in the component
  report and 35 protected file hashes. A low-priority `make check-fast`
  took 153 s. The ordinary repeat took 56 s. After the last trial tests,
  the final ordinary run passed 1,419 tests in 85.6 s including all checks.

## 2026-12-18 — Guided planning and full S4 run t1218 (ADR-060 to ADR-062)

- **Request.** Reach all 20 goals, repeat S4 on private Kaggle T4 and leave
  the PLY review pending. The [comparison](../docs/results/living_room.t1218.md)
  and [numeric record](../docs/results/living_room.t1218.json) separate the
  original panel, fresh reconstruction and downstream checks.
- **Planner.** Bound the first action of every CEM sample before rollout.
  Check intermediate frames against a corridor and budget for later turns.
  The guide uses only the start, grid and command history. Keep model
  scoring and execution separate. Only the living room opts in. Independent
  replay on Python 3.11 and 3.13 verified 20 paired and 80 fresh guided
  drives. A separate stress test exposed a near-alignment error on seed 22.
  A midpoint correction recovered the turn and preserved every scored
  drive. Synthetic success was 6,000/6,000 on t1218 and 5,922/6,000 on
  r1218. Eight routes exceeded the conservative step estimate.
- **Matched test.** On the same r1218 checkpoint, map, starts and headings,
  the evaluation-mode control again missed 3, 4 and 18. Guidance reached
  20/20, with blocked frames down from 30 to zero. A* reached 17/20.
  Direct steering also reached 20/20 in 346 commands against 490 for CEM.
  The first guided job failed while writing an undefined AUROC after all
  drives. The repeat verified all 20 printed outcomes and stored a null.
  An unguided setup attempt expected a photo-only workspace. It stopped
  before driving. The corrected setup verified the planning inputs.
- **Full run.** Capture registered 551/610 locally. The two clips stayed
  local. All five private jobs and 33 outputs verified, including the
  throughput workload. Restart gaps were zero. Median mask IoU was 0.58958
  at fit and export. CLIP named 9/72 objects. C3 B gave 18.36 m² free and
  all 20 distinct pairs at seed 0. The default cut offered none. Every
  guided arm reached 20/20 with zero blocks. The headline issued 491
  commands. Goal 15 crossed the strict threshold by less than one nanometre
  of simulated distance. Keep that caveat with the score. The stage sum
  was 2.9273 h. Throughput took 1.37024 allocated GPU-hours. The T4 jobs
  used 4.1404 h of script time and 8.2808 device-hours across both devices.
- **Photos.** Logged medians passed. Separate T4 checks recovered two
  ambiguous first fits on different real and rendered views. Depth v2
  reached both per-view limits on the same 40 photos and on 27/29 remaining
  t1218 views. Two had insufficient matches. Every r1218 photo and every
  rendered and zero-offset control passed. The two maps share footage.
- **Predictor mode.** The guide agreed on all 196,608 first commands in
  the paired projection check. Fresh evaluation of the same checkpoint
  took 512 commands, differing on 16 of 20 drives. The first horizon
  check switched the model to training. A T4 comparison localized the
  difference to the first transformer layer and reproduced all 20 initial
  probabilities in each mode. Restore the prior mode through validation
  and preserve unfused attention for the unguided stage's critic and
  planner. Two SimRoom numeric comparisons caught an initial change. The
  original reference files and tolerances stay intact.
- **Repeat completed on 2026-12-19, local time.** The corrected T4 job
  reused t1218 inputs through training and repeated planning, real photos
  and evaluation. All four variants stayed in evaluation mode. All 80
  drives succeeded again, with zero blocked frames. The 512 headline
  commands and predictions matched the standalone evaluation run. Only
  four of 20 command sequences matched the original training-mode stage.
  Goal 2 finished just inside the radius with one decision left. The
  separate 70-digit replay verified all 80. The empty photo cache
  reproduced all 40 photos and both controls. The new stage sum was
  2.8999 h including reused stages. Eight completed supplemental jobs
  supplied 32 verified outputs and used 4.7326 allocated GPU-hours,
  excluding the two failed attempts. The later local attention change
  only affects unguided planning. Both Python versions confirmed the
  guided branch was unchanged.
- **Disposition.** Both records have 21 binding passes, zero failures,
  two pending reviews and one existing depth exception. S4 stays open.
  Keep both the new PLY review and shared SimRoom silhouette pending.
  Use separate comparison maps. No threshold, reference, evidence map
  or attestation in the archive changed. The repository check on record
  covers the clean base commit. Local tests and private runs cover the
  uncommitted changes.
- **Checks.** Python 3.13 passed `make check-fast` (1,459 tests) and
  `make check` (1,693 tests, three GPU tests deselected). The isolated
  SimRoom CPU run and acceptance verification passed. Python 3.11 passed
  287 focused tests in two disjoint groups. Both interpreters reproduced
  the planner and real-photo comparisons. A 70-digit kinematic replay
  confirmed the strict successes. An independent line–square intersection
  check found zero contacts in all 4,018 full-run frame segments on the
  drive grid. The extra scoring band is a preference. The headline path
  touched it on 198 segments. Verified 48 unchanged archived files and
  matched the two intentionally changed photo modules against the frozen
  version 1 code and the private version 2 submission.
  Both report formats matched byte for byte across Python versions for
  each run. The final audit checked 134 data cells in ten tables, their
  evidence hashes, local links and both pending review records.

## 2026-12-19 — SimRoom surface alignment (ADR-063)

- **Request.** Fix cabinet and desk geometry first, then Gaussian ownership. Keep
  the new PLY review pending. Worked locally with the synthetic CPU renderer.
  Preserved the original evidence, approvals, thresholds and phone runs.
- **Diagnosis.** The original CPU run reproduced the archived program and all
  223 object–frame unions, including all 13 misses and one extra mask. The
  cabinet reached 1.981 m instead of 1.8 m. The desk lift included 12 chair samples.
  With the original poses fixed, correcting just those two shapes reduced differing
  binary mask pixels from 18,176 to 14,745. Correcting all shapes left 5,025.
- **Change.** Fit supported boxes from oriented samples, then reconcile ownership.
  The cabinet and desk reached 0.993 and 0.995 3D IoU. All 1,000 object rows now
  have the correct ID, up from 583. Of the 401 missing labels, 379 were in the
  structural exclusion band. Sixteen more had the wrong owner. No room samples
  moved to furniture. The trained tensors other than IDs matched exactly.
  Fit and export agreed. Capture-mask hull IoU fell from 0.781 to 0.683.
  Disable with `-o fit_surface_boxes=false` at the proxy stage. That replay matched
  every original rollout hash and count row. Reusing a copy of the old workspace
  also reproduced the fresh outputs after archiving incompatible caches.
- **Measurements.** The [new direct review](../docs/results/simroom.silhouette-surfaces.json)
  has SHA-256 `4d79216fb690ffbfb3ff0f36dfdcae884c2ed92f8800b96e4d931d422232521f`.
  The two Python versions produced identical render inputs, rollouts and counts.
  A rewritten Torch archive can have a different file hash. Median IoU rose from
  0.671 to 0.992. The 64 fresh frames had 209 nonempty unions, 45 exact matches
  and zero missed or extra masks. Replaying saved labels matched all 64 frames.
  The same-geometry control scored 1 throughout. At 256 × 192 there were no misses
  or extras and the minimum was 0.500. In the [paired comparison](../docs/results/simroom.md)
  the original 64 poses retained 692 differing mask pixels including one extra
  corner pixel, also present with reference geometry and labels. A further 24
  cameras had 424 differences, with no misses or extras.
- **Robustness.** The proxy recovered 8/8 with correct labels in every one of
  four 12-view and two 8-view mask subsets of the fixed reconstruction. Regression
  tests include decoy reference boxes, erased labels, shuffled rows and perturbed
  coordinates. A separate seed-19 check of 256 individual boxes with random yaw,
  3 mm centre noise and floor points under the bottom faces gave minimum 3D IoU
  0.982 with zero ownership errors. The scratch scripts and local outputs are in
  `out/sim-alignment-20261219/` under `work`, `baseline`, `final311` and `final313`.
- **Downstream checks.** The chair is dynamic. Both the corrected and reference
  room drive through the bin removal in frames 10–15. Using the actual sample
  pitch of the added cube raised minimum locality from 38.32 to 44.01 dB across
  six views, or 43.94 dB with the old masks frozen. The residue ratio was
  unmeasurable. The tiny four-rollout smoke test reached 0/2 with CEM and 1/2
  with executed A*. The held-out split had no positive blocked examples. These
  figures are independent of the S4 run and the logged real-room edit.
- **Review status.** Verified the two CPU acceptance reports and the combined
  report. Recovery passed on 8/8. The stored camera and depth evidence retains
  the prior 7/8 recovery, three passes, no failures, the ADR-024 exception and
  a pending ADR-051 silhouette decision. The PLY review remains pending.
- **Verification.** `make check` passed 1,705 tests on Python 3.13, with three
  GPU tests deselected. Added a check that each resampled proxy has the observed
  number of Gaussians. Removing the grid correction failed that check on the bed
  and also changed the desk from 144 to 160 samples. All 11 surface tests then
  passed on both versions with the correction enabled. The short decoy rollout
  had 11 exact masks out of 18 and 0.996 pooled IoU. `make check-fast` passed
  1,469 tests in 66 seconds including lint, typing and documentation. Python
  3.11 passed 202 focused tests. Both ran the complete CPU pipeline, including
  the edit. The independent audit matched all report rows, artifact hashes and
  the 43 local SimRoom links. No GPU run was needed.

## 2026-12-19 — Diagnose SimRoom capture masks and the corner pixel (ADR-063)

- **Scope.** Added the [paired diagnosis](../docs/results/simroom.diagnosis.md),
  its [measurements](../docs/results/simroom.diagnosis.json) and
  [mask overlays and trace](../docs/results/simroom.diagnosis.svg). Use
  `experiments.simroom_diagnosis` with the two CPU workspaces described in
  the [runbook](../docs/runbooks/living-room-verification.md#simroom-surface-fit-and-ownership).
  No runtime, configuration, thresholds or acceptance sources changed.
- **Capture.** Both branches started at median 0.69784. A fresh fit from the
  saved lift matched all eight exported poses and dimensions in each branch.
  For the same 74 scored pairs, 4,494 of 4,500 lost matches missed the physical
  box. Unrounded projected hulls confirmed every ray classification. Reference
  boxes score 0.68306 against the rendered masks, close to the fitted 0.68254.
  Rendering the boxes as Gaussians gives 0.75979 before and 0.99771 after.
- **Corner.** Cabinet ID 2 wins (0, 47) on the original rollout 0, frame 0.
  The ray misses by 16.1 cm. All ten contributing cabinet centres are outside
  the image. An uninterrupted CPU replay matched the 121 margins and all
  seven final tensors. Optimizer hooks confirmed that rotations precede
  scales. The step 112 scale update changes the margin from −0.001915 to
  +0.002943. Cabinet-only or room-only scale updates suffice. No single row
  suffices at that update. The strongest gain over all 120 steps is row 5557.
- **Controls.** Changing the RGB training background alone leaves the extra
  appearance and adds a miss. Both pre-quantisation controls have zero
  misses or extras on the same 64 poses. The measured resolution, projection
  clamp and SSIM controls apply to this synthetic fixture and seed.
- **Artifacts and next steps.** Local scripts and replays are in
  `out/sim-diagnosis-20261219/`. Inputs are `baseline`, `final311` and
  `final313` under `out/sim-alignment-20261219/`. The direct 64 frames have
  zero misses or extras. The ADR-051 owner decision remains pending on the
  unchanged direct file. The separate PLY review stays pending.
- **Verification.** The full `make check` run passed the 1,710 tests it
  collected, with three GPU tests excluded. After adding five more CPU
  regressions, `make check-fast` passed 1,479 tests in 60.18 seconds. All
  32 focused tests passed on both Python 3.11 and 3.13. Ruff and explicit
  mypy checks passed on both new Python files. The complete 3.13 report
  matched the independent control results byte for byte with the 3.13
  review hash. The two workspaces have different torch archive hashes and
  identical measurements. The three existing acceptance reports verified.
  The SVG reproduces all three mask crops, 121 margins and the 25 corner
  values. The diagnostic refused to overwrite an existing output.

## 2026-12-19 — Garden restart and throughput on Kaggle T4

- **Scope.** Ran version 1 of the private kernels `world2-resume-garden-g1219`
  and `world2-throughput-garden-g1219`. Both used the same 141-file snapshot
  `da9bd44+worktree.d7b5650eb616db31`, wheels v8, PyTorch 2.11.0 with CUDA
  13.0 and gsplat 1.5.3. Each received two Tesla T4s. The source archive and
  submitted scripts matched the downloads. No training defaults changed.
- **Restart.** Checked capture v1 and all 185 camera names. Five runs finished
  at step 7,000. SIGKILL followed step 2,000 of the independent run and the
  completed checkpoint reopened without training. The independent gap was
  0.05946 dB. Both copies of the continuous run's checkpoint matched SHA-256
  and restored all eight state fields. The ADR-023 gaps were 0.03867, 0.03992
  and 0.00126 dB. Five of eight views had a spread over 0.10 dB, largest
  0.30342 dB on `DSC07988`. The gate uses the differences of the means.
- **Throughput.** The historical proxy v2 supplied 800,000 Gaussians. Each T4
  rendered 500 fresh rollouts. Both exited successfully. Checked 64,000 frames,
  the complete 1,000-entry index and 8,000 nonempty exports. Depth and segmentation
  checks read the arrays. Video checks read container metadata. Setup through
  inspection took 2,528.84 seconds or 1.40491 allocated GPU-hours.
- **Report.** The [results and instructions](../docs/results/mipnerf360_garden.verification.md)
  link both original JSON outputs and the audit. Only three rows changed against
  a fresh score with the old map. The clean base record for CI run 49969083114
  accounts for a fourth pass since 14 December. Garden now has 22 binding
  passes, zero failures, one pending shared silhouette review and the ADR-024
  depth exception. The original PLY approval stands. New PLY review stays pending.
- **Verification.** The two downloads agreed on 24 files, including both job
  receipts and logs. The 288 focused tests passed, including three new evidence
  checks. `make check-fast` passed 1,482 tests, Ruff, mypy and documentation
  checks. Five in-memory controls rejected a mismatched checkpoint copy, an
  altered view score, an omitted GPU, an existing rollout input and a changed
  receipt hash. All acceptance file hashes verified.
  Raw inputs, jobs, prior reports, logs, index and checks are under
  `out/garden-verification-20261219/`. No PLY was reviewed and no attestation changed.

## 2026-12-19 — Integrate the repaired pipelines and resolve video projection (ADR-064)

- Replayed the saved SimRoom segmentation against an independent proxy pass. The JSON
  matched the 19 December file byte for byte. A fresh CPU pipeline also reproduced
  all 209 mask comparisons, 64 camera frames, video checks and rollout digests.
  PyTorch used a new temporary ZIP root for each checkpoint. Every archive member
  and all seven tensors per stage matched the earlier capture, reconstruction and proxy.
  Keep the original evidence file and the separate new PLY review unchanged.
- The first 38 routing cases reproduced the missing resolver and flat-path bypasses.
  Tested explicit and inferred projection, metadata conflicts, changed export bytes,
  registered inputs, report mode and supplied poses. Added checks for decoding errors,
  malformed provenance and invalid source kinds. A broken registered clip retains its
  zero-frame failure record. Ordinary flat clips still support quality warnings and
  a report-only rehearsal. No registered footage was read for the synthetic tests.
- Checked all 209 rows against the independent projected masks and provided a
  local viewer with the proxy recording, both masks and their differences. The
  five-pixel desk in rollout 2, frame 1 has one saved-only pixel at (51, 1).
  The largest difference is the desk in rollout 1, frame 7 with 22 proxy-only
  pixels. The history of the original-pose diagnostic remains separate.
- An initial full check with one CPU thread changed S2 planning values on this Mac.
  Repeating the same seeded planning test with one and six Torch threads gave mean
  drift 0.7796559136 m and 0.7796559703 m. The normal six-thread result matched
  the original reference. All five affected checks passed at the default. The
  golden files, comparison tolerances and planner defaults were left intact.

## 2026-12-19 — Bind SimRoom recovery to the direct review

The previous full SimRoom map took both recovery and camera evidence from an older
record. The new recovery reference points at the 19 December proxy in the paired
surface study. The pose reference retains its previous hash. The corresponding
regression first failed on the missing map entry. The 98 review and acceptance
tests then passed, and the scorer verified every evidence file. Both the saved and
freshly generated programs had digest prefix `d24d5e70e9db`, mean 3D IoU 0.99414,
minimum 0.98210 and 8/8 class-correct matches. Preserve the original phone report
and keep the new PLY review pending.

## 2026-12-19 — Cut and replay synthetic panoramas (ADR-065)

- Began S6 Sprint 1 on synthetic fixtures. The first test run reproduced the missing
  cutter. The next exposed the missing CLI. Two additional controls reproduced a crop
  and digest swap and a masked fraction of 0.30000000000000004 at a 30% limit. Replay
  now regenerates digests without writing. The threshold uses the direct masked count.
- All 87 projection and view cases passed on Python 3.11 and 3.13. Direct full-image
  PSNR in ring order was 45.4121, 46.5419, 45.1159, 46.5608, 46.4350, 46.4278,
  47.0299, 45.6187, 47.6725, 46.6416, 46.2475 and 46.6298 dB. Each mirrored
  control scored below 30 dB. A second CLI check using a 4096 × 2048 synthetic MP4V
  frame verified all 12 JPEGs, 12 masks and the sidecar with identical bytes on
  repeat. The encoded views scored 36.43–37.22 dB against the independent cameras.
- Opened [draft PR #24](https://github.com/shengvic/world2/pull/24) for CI. Kept the
  new phone PLY and the exact SimRoom owner decision pending. Provided a local offline
  walkthrough with the three room representations, recorded edit and all 209 direct
  silhouette comparisons. No registered footage entered the synthetic checks.

## 2026-12-19 — Verify the input and report boundaries

- The private Kaggle CPU check of `bd3a632` passed all 87 synthetic tests on four
  CPUs with no GPU. The 12 direct SimRoom comparisons ranged from 45.12 to 47.67 dB.
- Reproduced a quarter turn hiding the encoded ratio and a namespaced spherical tag
  contradicting a flat record. Both now stop before flat extraction. A rejected
  replacement in the same workspace blocks reads of the previous capture. Checked
  both reconstruction and report generation. The earlier files remain available.
- Aligned the cutter and preflight on single exports. A malformed source or unknown
  registry entry exits 2. The seven-frame regression now samples exactly four source
  frames when asked for four. All 94 projection and view tests passed locally on
  Python 3.11 and 3.13.
- Regenerated a private planning report from the saved t1218 learning artifacts.
  The generated text and JSON now record route guidance, goal replacement and the
  C3 B exception at 0.005 (ADR-054 D2). Added negative controls for other scenes,
  thresholds, mask settings and disagreement with the recorded configuration.
  Left the archived t1218 results and both pending owner decisions unchanged.

## 2026-12-19 — Python 3.11 mask typing

- [CI on 7aae737](https://github.com/shengvic/world2/actions/runs/50513246646)
  exposed a NumPy 2.4.6 type error on Python 3.11 after the local Python 3.13 check
  passed. Reproduced it with the locked 3.11 environment. Reducing the two subpixel
  axes always leaves a 2D mask. Make that array return explicit without a type ignore.
- Python 3.11 mypy then passed all 137 modules. Before and after the change, the
  same 90 synthetic views on NumPy 2.4.6 had identical image bytes, mask bytes and
  excluded fractions. The 12 JPEGs, 12 PNG masks and `views.json` from the MP4
  control also matched the original export byte for byte.
- The private CPU check of `7aae737` passed all 94 extraction tests. The second
  job used only the pinned synthetic input and no GPU. No visual review status changed.

## 2026-12-19 UTC — Integrate the synthetic checks and refresh the benchmark reports

- [Draft PR #24](https://github.com/shengvic/world2/pull/24) remains open against
  `main`. On clean source `03414bbc591b`, `make check-record` passed 1,821 CPU tests
  with three GPU cases deselected. [CI run 50514894556](https://github.com/shengvic/world2/actions/runs/50514894556)
  passed on Python 3.11 and 3.13. Each ran 1,815 tests successfully, skipped six
  and deselected three. Both end-to-end checks passed, as did the 168 viewer tests.
  During report preparation `make check-fast` ran the same code in 108.58 seconds
  (1,584 passed, 240 deselected).
  The benchmark copies record the source commit tested before publication.
- A fresh `make e2e-cpu` matched all 64 reviewed frames and 209 mask comparisons,
  the program, cameras and edit video. The ZIP root names inside `splats.pt` differ
  across saves. Every member payload and each of the seven tensors matched at capture,
  reconstruction and proxy. The [review examples](../docs/results/simroom.direct.svg)
  were checked against the two ID maps. Each of the 731 mask differences had a
  four-connected neighbour with the same ID in the other pass.
- Verified the earlier [S4](../docs/results/living_room.t1218.md) and
  [Garden](../docs/results/mipnerf360_garden.verification.md) evidence separately.
  The updated benchmark reports share the corrected 8/8 recovery source. Room has
  24 binding passes, Garden 22 and SimRoom three. All three have zero binding
  failures and await the same ADR-051 decision. The raw comparison, three earlier
  PLY attestations, gate thresholds and exceptions are unchanged. The new phone
  PLY review stays pending. Room view 8 remains a logged miss at 37.81 dB.
- The private synthetic CPU worker v3 checked `03414bbc591b` on Python 3.13.18.
  All 94 tests passed with 12 direct scores in 45.12–47.67 dB. The script used
  40.70 seconds, 4 CPUs and no GPU. Verified the single versioned input,
  all source files, test IDs and results. Rejected 11 altered receipt controls.
  Input SHA-256 `e031498e128b2a091eff13dee490797d38fdab8daacd47b3fdd95d6cd1eb8479`.
  Receipt SHA-256 `c7a55f5d329f7612f6d255b0c908541f842ce2e559453cc3527ec401d1fbba83`.
  This run covers the two synthetic modules. Grouped hold-out, masked training,
  camera solving, scale, coverage and field approval remain open.

## 2026-12-20 — Hold out panorama sources in S6 Sprint 2

- Reproduced leakage across all 120 source panoramas. The image-level path also
  accepted missing sidecars and scored training views. The new split holds out
  180 crops from 15 parents and trains on 1,260 from 105, with no shared source.
- The 168 focused CPU cases passed, including an injected overlap, omitted cameras,
  a changed scale and a process interruption. Keep the PLY and SimRoom decisions pending.
  Next, apply pixel validity through each consumer and verify both changes on T4.

## 2026-12-20 — Carry S6 validity through image consumers

- Verified equal CPU training parameters, held-out scores, counts and gradients
  under changes to excluded pixels. The CPU SIFT database contained no excluded
  centres after the fix. The mapping input retained the original valid pixels.
- On the ten-view fixture, proxy fitting previously consumed all ten. It now uses
  the six training views under stride three. Naming rejects missing support.
  Both localization searches use the verified footprint. The flat control remains
  separate. No owner decision was recorded.
- Prepare a private Kaggle T4 check of both fixes from the committed source.
  Keep real media out of the job. The shared-pose solve belongs to Sprint 3.

## 2026-12-20 — Verify S6 Sprint 2 on Kaggle T4

- [Verified run and measurements](../docs/results/s6-sprint2.md) for source
  `996af103432799afad0c7a04cb31f25a3f0872ac`. Private kernel
  `shengruan/world2-check-s6-s2-1220` v1 passed 46/46 in one attempt.
  The worker took 132.27 seconds on two allocated T4s (0.07348 GPU-hours).
  Verified the script, all 89 source files, test IDs, output hashes, nonempty
  controls and numeric results. Rejected 22 changed receipt controls.
- The 105 training and 15 validation sources shared no identity. A changed stride
  failed to resume. With ordered gradients a restart from step 1 matched step 12
  exactly. Changing only excluded pixels changed zero model values, gradients,
  scores or SAM 2 labels. Changing valid targets changed 9,379 values.
- Local `make check` passed 1,863 tests. The fast run took 68.85 seconds. The
  isolated Python 3.11 package passed 43 CPU cases. Fresh SimRoom CPU output
  matched all 64 saved frames and 209 object-frame comparisons, all three
  sets of splat tensors and the edit comparison video. PLY and SimRoom reviews
  remain pending. Field registration and scale remain open.

## 2026-12-20 — Close S6 split and mask gaps found after the first T4 run

- Reproduced a copied pose file losing the spherical index, fitted weights taking
  a different split, and a proxy being scored with a replacement flat capture.
  Both trainers check prior model identity. A proxy and its matching capture
  can reproduce the held-out set without a separate reconstruction mount.
- A 23 px resolution cap exposed native 32 px segmentation labels. Resize
  categorical labels with nearest-neighbour sampling and apply image support
  afterwards. The same proxy, naming and localization test covers both sizes.
- Eight of ten targeted cases failed before the changes. The first T4 result
  covers the earlier source. Repeat the synthetic T4 verification with a
  mismatched warm start as a separate control. Leave both reviews pending.

## 2026-12-20 — Verify revised S6 Sprint 2 source

- [Private version 2](../docs/results/s6-sprint2.md) ran `5e9e7b29cd567e623ce0768a880ba74ca2889f8e`
  on two Tesla T4s and passed all 55 cases. Version 2 used 131.04 seconds,
  or 0.07280 allocated GPU-hours. Both versions together used
  0.14628 allocated GPU-hours. Verified 89 packaged files against Git,
  all expected test IDs and the submitted script. The log matched the receipt
  and 23 altered receipts failed verification.
- The CUDA split, held-out scores, masked changes and restart measurements
  matched version 1. A different split also blocked a warm start from a
  fitted model. Local checks covered 200 randomized assignments and both
  960 px mask configurations, including a sector crossing the panorama seam.
- `make check` passed 1,872 cases, `make check-fast` passed 1,631 in
  75.00 seconds, and the isolated Python 3.11 package passed all 52 CPU cases.
  The fresh SimRoom CPU pipeline passed. Both owner decisions remain pending.
- An extra run with one CPU thread changed the last digits in five existing
  S2 comparisons. On `b844c43`, `OMP_NUM_THREADS=1` reproduced all five
  differences. With the normal six threads the same checks passed on the
  revised source. The original reference values and tolerances stayed in place.
- Next planned work is Sprint 3 on synthetic shared poses, translation and
  independent scale. Real footage remains subject to Q11.

## 2026-12-20 — S6 Sprint 3 shared poses and registration

- Added the fixed rig and independent CPU solve, explicit view pairs and translated
  source counting (ADR-068). The mapper receives masked images without supplied poses.
- The first real rig attempt exposed stale frame IDs during database conversion.
  Writing the new frames before assigning images fixed it. On a synthetic 5 × 4 m
  room pycolmap 4.2.1 then registered all eight positions and 72 views. After one
  similarity alignment for evaluation, the largest position error was 0.37 mm
  (rounded up) and the largest orientation error was 0.013°. All centres within
  each group agreed to less than 1e-10 reconstruction units.
- A simulated unavailable rig API exercised actual independent recovery. Eight
  positions registered and metric spread remained pending. A stationary spin had
  no supported model. 57 targeted checks passed including 108/120 and 107/120,
  the competing-model case, identity changes, masks, flat capture and torch isolation.
- Synthetic work only. Field selection and measurements, PLY review and SimRoom
  silhouette approval remain pending.

## 2026-12-20 — S6 Sprint 3 motion and independent scale

- Connected verified spherical sources to preflight and capture (ADR-069).
  The initial tests reproduced the former projection-only warning for a 639 px
  view. It now fails with retake instructions. The 640 and 960 px limits produce
  a warning and a pass respectively. All seven neighbouring pairs linked on both
  the seeded walk and the turn. After fitting rotation, residuals were 5.62–9.98°
  on the walk and under 0.06° on the turn. Only the walk passed.
- A fresh CPU solve on the 3840 × 1920 fixture recovered all 72 poses across eight
  positions. Sparse floor alignment with 1.4 m camera height gave 1.00759 m for
  a withheld metre. The same marks missed an intentionally wrong 2 m reference
  by 49.62%. A separate OpenCV triangulation on the 1280 px fixture recovered
  1.00746 m. Both inputs were synthetic.
- Proxy and evaluation fixtures checked missing scale, program changes, masked
  endpoints, tiny baselines, wrong units, excessive independent spread and
  unresolved simulated openings. Keep measured height explicit on spherical
  scenes. ADR-069 sets no public acceptance gate.
- 181 targeted tests passed. Synthetic inputs exercising two flat video configs
  with supplied poses and three fetched-scene configs retained all 36 frame
  hashes, camera files, metadata and normalized preflight outputs from 31840ad.
  The isolated SimRoom CPU pipeline passed. No field upload or review decision.

## 2026-12-20 — S6 Sprint 3 private capture boundary

- Five failing rehearsal tests exposed the missing verified mount, private CPU
  metadata and capture-only entry point. The local synthetic worker recovered
  eight translated source panoramas with no registry, benchmark or other stage.
  Bad input, decode errors and replacement before decoding have regression tests.
- ADR-070 records the private manifest and scratch copy. A separate run of
  `make check` on the preceding geometry tree passed 1,894 tests. Fresh SimRoom
  CPU artifacts matched the existing 64 frames and all 209 object-frame
  comparisons. S6-A8 is checked. The PLY and SimRoom reviews remain pending.

## 2026-12-20 — S6 Sprint 3 synthetic evidence

- [Private CPU rehearsal](../docs/results/s6-sprint3.md) v1 ran the 47-file
  package from `90fcaadb3b47`. All 27 tests passed. The worker generated the
  synthetic video, posed 96/96 views on 8/8 supported source panoramas and
  stopped after capture. No real media, registry, accelerator or downstream job.
- The fixed rig had 0.3380 px model reprojection error and 0.3660 px mean
  per-view error at the wrap. COLMAP took 400.44 s. Maximum position error
  was 0.105 mm after one global alignment. An independent fit corrected the
  sign ambiguity of a planar path by requiring a proper rotation. It matched
  the native calculation. The similarity was used only to assess pose accuracy.
- A measured synthetic height of 1.40 m produced 0.997454 m on the withheld
  metre. Independent OpenCV triangulation agreed to six decimals. Changing the
  reference to 2 m left the estimate fixed and produced a miss. With 4 px
  perturbations, 131/300 checks stayed pending and 16 estimates missed by
  more than 20 mm. The synthetic result cannot qualify an opening in the field.
- The downloaded script, source, receipt, outputs and test inventory matched.
  All 30 altered receipts were rejected. Checks on the measured revision passed
  1,900 tests, 1,650 in the fast suite in 84.75 s, and the isolated CPU pipeline.
  Synthetic parity held for the five flat configurations and SimRoom.
- Keep the six-hour estimate provisional. The six matching phone stages project
  to 3.17 or 6.42 h at 1,440 views under the two stated assumptions. Q11, the
  registered rehearsal and physical measurements remain open. No change to
  the archived results, PLY review or SimRoom decision.

## 2026-12-20 — S6 Sprint 3 review corrections

- Reproduced all six review findings. A turn in a room with repeated wall
  textures reached the independent fallback. It wrongly accepted 2/2 positions.
  The revised preflight stopped the same video before mapping. The residual
  fell from 5.53° to 0.019° (ADR-071).
- Compared 96 stationary turns with 96 real steps in the synthetic room. The
  old check credited 64 turns. Taking the best match separately for each
  direction still credited nine. Comparing against one shift across the
  ring credited zero and retained all 96 steps. A separate 96 pairs with
  mixed pitch, roll and yaw also separated all turns from moving controls.
- Preflight now uses the same full-frame blur cutoff as extraction. It
  reports the attainable registration fraction and leaves gaps in the
  motion sequence. Rejected spherical inputs leave a test registry intact.
- Verify all three registered files, including the point cloud. A missing
  measurement stays pending even for mounted inputs with no local scene
  file. An explicit 1.5 m measurement is distinct from the S4 default.
  Flat evaluation keeps its optional scale key and clears stale results.
- The 16 focused checks passed locally. The v1 receipt still covers
  `90fcaadb3b47`. Repeat the authorized synthetic capture on private CPU
  with the revised code. Both owner reviews remain pending.

## 2026-12-20 — Sprint 3 revised private CPU rehearsal

- [v2 on Kaggle](../docs/results/s6-sprint3.md) used the 47-file archive from
  `23def16f3b14`, byte-identical to the locally tested package. All 34 selected
  tests passed. The downloaded script matched the private CPU submission.
  Only synthetic capture ran. The verifier rejected 35 modified records.
- One fixed rig recovered 8/8 source positions, 96/96 cut views and 91,631 points.
  All seven neighbouring steps had translated support. The mean reprojection
  error was 0.3380 px. The maximum position and orientation errors after one
  global alignment were 0.104 mm and 0.0027°. COLMAP took 423.27 seconds.
- The withheld metre measured 1.000064 m from the independent 1.40 m height.
  The two Kaggle runs used identical cut views and masks. Their sparse solves
  differed by 2.61 mm on the length check. This is variation across solves.
  Attributing the difference to preflight would require a controlled study.
- The same reference passed on 26/28 camera pairs. Two had a minimum ray angle
  of 1.16° and stayed pending. A separate local run of the published example
  gave 0.99990 m with the same pending pairs. Perturbing the marks by up to
  4 px left 131 of 300 trials pending and 11 measured errors over 20 mm.
- The revised source passed 1,915 CPU tests, 1,658 fast tests in 79.08 s
  and the isolated end-to-end run. The five flat configurations and 64-frame
  SimRoom comparison matched. The PLY and silhouette reviews stay pending.
  The field walk, real openings and the installation still require Q11.

## 2026-12-20 UTC — Merge the S6 stack and refresh the benchmark reports

- Reviewed and merged [#24](https://github.com/shengvic/world2/pull/24) (`9ebac2f94667`,
  [CI 50530294713](https://github.com/shengvic/world2/actions/runs/50530294713)) as `c0c1546d0ab8`,
  [#25](https://github.com/shengvic/world2/pull/25) (`31840ad5b1d9`,
  [CI 50605067664](https://github.com/shengvic/world2/actions/runs/50605067664)) as `fc03820b4bae`
  and [#26](https://github.com/shengvic/world2/pull/26) (`5910430ee49e`,
  [CI 50629450100](https://github.com/shengvic/world2/actions/runs/50629450100)) as `fbfe7aaf4e78`.
  The three main runs [50637871340](https://github.com/shengvic/world2/actions/runs/50637871340),
  [50638118629](https://github.com/shengvic/world2/actions/runs/50638118629) and
  [50638252068](https://github.com/shengvic/world2/actions/runs/50638252068)
  passed on Python 3.11, Python 3.13 and the viewer. The final tree matched the reviewed Sprint 3 head.
- On clean `fbfe7aaf4e78`, `make check-record` passed 1,915 CPU tests with six GPU
  cases deselected. Local and CI revisions matched. `make e2e-cpu` passed. The synthetic
  program and all 20 files across four rollouts matched the direct comparison by hash.
  Three missing numeric inputs were recovered and checked against their recorded hashes.
  The three benchmark generations returned 2 for the outstanding review. Each
  `--verify` returned 0. Only the M0 evidence digest changed in the Room and Garden
  gate rows. SimRoom excludes M0. The [reports](../docs/results/README.md) refer to the
  tested source before the documentation commit.
- Room has 24 binding passes, Garden 22 and SimRoom three. Each has zero binding failures
  and awaits the same [direct silhouette review](../docs/results/simroom.md#direct-silhouette-review).
  In a disposable gate-only test, the matching SimRoom entry resolved that row for all
  four scenes. A mismatched digest, mismatched source or entries only on real scenes
  left it pending. The 64 frames had 209 object comparisons and 731 differing mask
  pixels, all at edges. The original PLY approvals stand. The editor displayed 800,000
  splats for the original Garden reconstruction, 6,022 for SimRoom and 600,000 for
  each of five later phone files. No new approval was entered.
- [S6 §7](../docs/specs/S6-360-footage.md#7-acceptance-criteria) has nine of fourteen
  checked on synthetic data (A1–A8 and A13). Local synthetic capture repeated with
  72/72 and 96/96 registered views at eight positions. The fixed worker evidence
  covers the dedicated capture suite. General worker qualification remains open.
  A9–A12 and A14 still require Q11, registered capture, independent measurements,
  the full run, a report and private handoff. Across the two phone baselines the
  six-stage estimate for 96 panoramas spans 3.01–5.46 GPU-hours. No budget changed.
- [PRD §8](../docs/05-prd.md#8-definition-of-done) items 1, 2 and 6 remain open.
  The corrected [guided planning repeat](../docs/results/living_room.t1218.md#repeating-the-corrected-stages)
  reused earlier inputs. Keep the stored phone failure. A new unchanged flat control
  needs permission and must disclose C3 B under ADR-054 D2 if used. No GPU submission,
  real-data transfer, field work, phone scoring, gate change or spec acceptance occurred.
  The eight historical worktrees were clean. Of 64 distinct commits, one change was
  present on main and 63 were missing, including six merges. Retain the local histories.

## 2026-12-21 — S6 Sprint 4 synthetic installation report (ADR-072)

The owner requested synthetic fixtures and left the new PLY review pending.
Work started from the merged Sprint 3 revision `fbfe7aaf4e78`.

- [Eval](../docs/runbooks/kaggle-run.md#s6-installation-report) checked eight
  upstream manifests and its own record. Five synthetic panoramas produced
  60 cut views. Three groups went to training and two to validation. The
  fixture scored two views from one validation panorama.
- The independent half-metre check passed. Changing only the reference to
  one metre exposed a 50% miss. Removing tape kept the geometry visible.
  The timing fixtures tested six GPU-hours exactly and a small excess.
  These are test inputs. No accelerator, field footage or real scores were used.
- The combined report, scale, stage, acceptance and rehearsal selection passed
  201 tests. The private index, synthetic outputs and owner decisions stay
  outside the repository. Q11, field evidence and both owner reviews remain open.

## 2026-12-21 — S6 Sprint 4 synthetic site handoff (ADR-073)

- The [handoff](../docs/results/s6-sprint4.md) keeps the 6 m² request,
  2 m² fixture decision and four omitted cells. Recomputed the reference,
  opening errors, 27 operator minutes, one retake, one return visit and the
  illustrative total. Checked two S5 rollouts against their original tracks.
- A changed mask, hidden gap, expired permission, unreviewed page,
  reassigned object piece, changed
  display name and rehashed track swap all prevented verification. The active
  pointer stayed unchanged.
- Single-stage downloads and merges could expose a private stage index.
  The projection now follows those inputs. Check the configured CLIP
  identifier separately from private paths. Two objects had the same number
  of Gaussians, so a rehashed byte swap needed a source comparison. The full
  and capped S5 exports remained identical to the previous exporter.
- The CPU rehearsal ran eight downstream stage writers with supplied poses
  and masks. It found an undefined blocked-motion AUROC in training and
  planning that prevented replay verification. Preserve the original
  metrics and use strict manifest JSON with the replaced paths per ADR-043.
  The short run reached 0 of 2 completed goals. Neither M4 nor GPU time
  can be assessed from it.
- Headless Chrome passed both S5 checks on the synthetic export, including
  loading, drawing, object identities, playback and quick rollout changes.
  The stock viewer source and lockfile match the existing local build.
- Review exposed missing checks on a raw manifest, isolated metrics,
  changed simulation inputs before re-export and a replaced viewer script.
  Record the rollout hashes at production and the trusted stock viewer
  inventory before eval. Check all nine scene declarations, independently
  verify the eval metrics, compare the permission and capture roles and
  reject invalid opening names without printing private paths.
- Keep the site package under ignored storage. No field submission, deployment
  or real owner review was performed. A9–A12 and A14 still require Q11 and
  separate evidence. Leave the new PLY and shared silhouette reviews pending.

### Sprint 4 CPU checks and timing

At `c24c5c2` the review fixes had passed the 171 report and handoff cases
on Python 3.11 and the full CPU run on Darwin arm64, Python 3.13.7
(2,086 passed, six GPU cases excluded). The first fast runs passed
1,828 tests in 237.71, 138.29 and 295.03 seconds under load.

Two profiles timed each new fixture and test call separately. The shared
installation fixture took 1.42 and 1.43 seconds. The independent bad-opening
test took 1.11 and 1.31 seconds. Applied ADR-040 to that test and all users
of that fixture. The 86 cases still run in the full suite and CI. Only
the markers changed. The first two runs of the revised fast tier passed
1,742 tests in 136.78 and 167.26 seconds. The one-minute load averages
went from 34 to 77 and 67 to 66 respectively. Both runs exceeded the
120-second limit.

## 2026-12-21 — Reconcile Sprint 4 with the benchmark reports

- [PR #27](https://github.com/shengvic/world2/pull/27) merged as `ec93f0fd8db3`.
  Its [main checks](https://github.com/shengvic/world2/actions/runs/50762916914)
  and local run passed. All three benchmark reports verified against their
  original evidence at `fbfe7aaf4e78`.
- Resolved the four documentation conflicts in [PR #28](https://github.com/shengvic/world2/pull/28).
  The [synthetic report and replay checks](../docs/results/s6-sprint4.md)
  retain their own results. No thresholds or pipeline code changed during
  conflict resolution.
- S6 remains at nine of fourteen criteria. A9 requires Q11 permission and a
  registered capture rehearsal. The measured installation, private handoff
  and both owner reviews remain open.

## 2026-12-23 — Local export-only capture experiment

- Added [`world2 rehearse-export-only`](../docs/runbooks/kaggle-run.md#local-export-only-experiment)
  for one approved, tagged MP4. The worker verifies the export and a neutral
  snapshot, records the missing original as null and stops after CPU capture.
  The ordinary two-digest rehearsal, extraction and geometry gates remain in force.
- Ran the requested experiment with 30 source panoramas. Verified the registered
  export, sample schedule, images, masks and saved sparse geometry locally.
  Private evidence stays under ignored `out/`. The shared registry was unchanged.
- ADR-074 keeps experiments outside pipeline discovery, train/validation splits,
  dataset promotion and field acceptance. S6 stays at 9/14. A9 and Q11 still
  need a reviewed original-to-export record, site permissions and independent
  field measurements. The second-site hold remains in place.
- Python 3.11 passed 173 focused tests. Python 3.13 `make check` passed 2,095
  CPU tests, with six deselected. The isolated SimRoom `make e2e-cpu` run passed.

## 2026-12-24 — Export-only rehearsal review fixes

- Reviewed the [local export-only experiment](../docs/runbooks/kaggle-run.md#local-export-only-experiment)
  against ADR-074, S6 §6.9 and the PRD definition of done. Six defects were
  reproduced by failing tests and fixed. A start that records no manifest now
  leaves the workspace path free for a retry. The neutral copy, masked feature
  inputs and match database stay inside the private workspace. Input discovery
  and promotion read the marker from the configuration and the metrics
  separately, so a part of the wrong type neither raises nor hides it. An
  unexpected failure prints only its error type and exits with status 2. A
  quality rejection points to the report inside the workspace.
- The reviewed two-digest rehearsal and ordinary capture keep their staging
  and messages. The runbook, S6 §6.9 and `CLAUDE.md` describe the staging, the
  retry rule, the exit statuses and the cleanup after a killed run. Native
  decoder and solver messages reach the console unfiltered and can name the
  workspace path, so console output stays private. No threshold, protocol or
  contract changed.
- Python 3.13.7 and 3.11.14 each passed `make check` with 2,111 CPU tests,
  with six deselected, and the isolated SimRoom `make e2e-cpu` run. One-off
  runs on both versions solved a rehearsal from a relative workspace path. An
  interrupt through the entry point on Python 3.13 exited with status 130 and
  left the manifest at `running`. Viewer inputs are unchanged since `d2b3a92`.
- Next: the pull request's CI jobs did not start. Run 51549911014 ended in
  seconds with an account-level notice, not a test failure. The M0 record for
  the new HEAD stays open until CI runs. S6 stays at 9/14. A9 and Q11 are
  unchanged.

## 2026-12-27 — Merge the export-only rehearsal

- [CI run 51593710934](https://github.com/shengvic/world2/actions/runs/51593710934)
  for `6cefcf0794af` passed on its second attempt on 2026-12-25. Python 3.11
  and 3.13 each passed 2,105 CPU tests, with six skipped and six deselected,
  and the CPU end-to-end run. The viewer job passed.
- On the owner's word, [PR #29](https://github.com/shengvic/world2/pull/29)
  merged as `e10492e07677` with a merge commit. Its tree is identical to that
  of the reviewed head.
- On clean `e10492e07677`, `make check` passed 2,111 CPU tests with six
  deselected on Python 3.13.7. Its [main checks](https://github.com/shengvic/world2/actions/runs/52136736592)
  passed on Python 3.11, Python 3.13 and the viewer, with the same counts as
  the pull request run. The check record for this commit reads all green.
  Local and CI revisions matched.
- The stored benchmark reports still refer to `fbfe7aaf4e78`. No threshold,
  protocol or contract changed.
- Next: this entry and the `CLAUDE.md` line arrive in a later commit, which
  needs its own record before a new report. A new flat chain still needs
  authorization and a record for the revision it runs from. S6 stays at 9/14.
  A9 and Q11 are unchanged. The shared silhouette review stays open.

## 2026-12-28 — Child-process test results travel in a file

- [CI run 52142299782](https://github.com/shengvic/world2/actions/runs/52142299782)
  for `9449bc29ea83`, which changed two Markdown files, failed on Python 3.13.
  One test failed: `tests/test_s6_rig.py::test_real_mapper_spin` raised
  `JSONDecodeError`. The other 2,104 passed. Python 3.11 and the viewer
  passed on the same commit.
- Cause: `tests/child_process.py` took the last line of the child's standard
  output as the JSON result. Here the last line was OpenBLAS's notice
  `BLAS : Bad memory unallocation!`. C stdio holds such a line until the
  process exits, after Python has flushed the result.
- Fix: the result travels in a file, in a folder the calling process makes
  and removes. The exit code check, the torch check and the time limit are
  unchanged. A clean exit that leaves no result fails with a reason.
- `tests/test_child_process.py` adds three tests. Each failed against the old
  helper: one with the error CI showed, one by returning the stray line's
  value as the result, one with an `IndexError`.
- Before the commit, on Python 3.13.7: the three new tests and the ten files
  that call the helper passed together (167 tests, slow ones included), and
  `make check-fast` passed 1,768 tests with 352 deselected. The three new
  tests also passed on Python 3.11.14.
- Not covered: the notice itself. It no longer fails a test, and a passing
  run does not show it. Which bundled OpenBLAS printed it, and why on this
  run, is not established. The helper is test-only; product code is
  unchanged. No threshold, protocol or contract changed.
- Next: the full check and the CI run for the commit that carries this entry
  are reported on [PR #30](https://github.com/shengvic/world2/pull/30). The
  commit that pull request adds to `main` needs its own record before a new
  report. S6 stays at 9/14.

## 2026-12-28 — Review fixes brought to main in small pull requests

- On the owner's word, [PR #30](https://github.com/shengvic/world2/pull/30) is
  merged as `48d2b74`. Seven side worktrees that held nothing `main` lacks were
  removed and their branches kept. `fix/review-1f834eb`, which existed only on
  one Mac, is on `origin` as a backup. Its worktree stays.
- That branch was made from `1f834eb`, before the later phone and S6 work. Its
  fixes were ported to `main` one subject at a time, with their tests and docs:
  - [PR #31](https://github.com/shengvic/world2/pull/31): kernels keep the git
    token out of the clone URL and record the commit they ran.
  - [PR #32](https://github.com/shengvic/world2/pull/32): the plan evaluation
    asks the time budget before every episode.
  - [PR #33](https://github.com/shengvic/world2/pull/33): stages keep the run
    before a rerun, and readers check that a run is finished.
  - [PR #34](https://github.com/shengvic/world2/pull/34): `write_mp4` puts a
    whole video or a whole frame folder in place.
  - [PR #35](https://github.com/shengvic/world2/pull/35): the edit critic reuses
    only its own pairs.
  - [PR #36](https://github.com/shengvic/world2/pull/36): rollouts and latents
    record what they were made from, and readers check it.
- Merge order: #31, #32 and #34 in any order, #33 and #35 before #36, and the
  pull request of this entry after #33. The expected conflicts are the header
  dates of three documents and one passage of `docs/01` §6.4 (#34 with #36, keep
  both).
- After #36, `rollouts` does not resume a folder made before it, and
  `jepa_features` does not reuse older latents in its own output folder. Start a
  new folder. Later stages still read older rollouts and latents, and report
  them as unverified.
- `docs/03` §4.8 and the phone runbook §10 now say what the C3 B drive breakdown
  can show on the original `living_room` proxy (v3). The numbers were measured
  again on the CPU with current code. They do not describe the later proxies.
- No GPU or Kaggle job ran. No threshold, gate or stored report changed.
- Not ported: the branch's proposed ADR. Its number, ADR-052, belongs to an
  accepted decision on `main`, so it needs a new one, and its rulings are the
  owner's. They cover the source check on `world2-src`, the policy for older
  rollouts and latents, failed rollouts, shard budgets, the run-record rules, an
  optional density diagnostic and the first C3 B rollouts.
- Next: the owner decides the merges and the ADR. The merged `main` needs its
  own check record before a new report. S6 stays at 9/14. A9 and Q11 are
  unchanged. The shared silhouette review stays open.

## 2026-12-28 — Review fixes merged, ADR-075 opened as proposed

- On the owner's word, PR #31, #32, #34, #33, #35, #36 and #37 are merged in
  that order. `main` is `17b59bf`. The later pull requests took in the earlier
  ones first, so their conflicts were resolved and tested before the merge. The
  files on `main` are the ones CI passed at `8b327b0`, the head of #37.
- ADR-075 (proposed) replaces the unported draft of `fix/review-1f834eb`. It
  asks the owner for seven rulings. The merges did not accept them.
- Two recommendations changed from the draft, because four C3 B runs
  (`coverage_min_frac` 0.005, ADR-054 D2) finished after it. The density
  diagnostic is now "not now", since no drive in any of them stayed on default
  floor. The first C3 B rollouts are now "keep as history", since they belong to
  the original proxy.
- Found on the way, not fixed: `test_resolve_model_prefers_local_snapshot` calls
  the real `kaggle_env()`, which leaves `MUJOCO_GL=egl` set for the rest of the
  test process. On a Mac, `test_stage_imports_no_pycolmap` then fails if it runs
  later. The normal alphabetical order avoids it. `48d2b74` does the same.
- No GPU or Kaggle job ran. No threshold, gate or stored report changed.
- Next: the owner rules on ADR-075. `main` needs its own check record before a
  new report. S6 stays at 9/14. A9, Q11 and the shared silhouette review stay
  open.

## 2026-12-28 — ADR-075 accepted as ADR-076

- The owner ruled on ADR-075: "go with your recommendations and merge #38". PR #38
  is merged (`main` is `455edbd`). ADR-076 records the seven rulings: yes on 1 to
  5, "not now" on the density diagnostic, and no on building on the first C3 B
  rollouts (`coverage_min_frac` 0.005, ADR-054 D2).
- `17b59bffa0f9`, the merge of #37, now has an all-green check record: the local
  check (2,466 passed, 6 deselected) and CI run 52298484720. The local check ran at
  `8b327b0`, whose files are the same. This replaces the "needs its own check
  record" line of the entry above for that commit.
- Documentation only. No GPU or Kaggle job ran. No threshold, gate or stored
  report changed.
- Next: read the log of the first two-GPU rollouts run for the shard time limit
  (ruling 4). A new `main` commit needs its own check record before a new report.
  S6 stays at 9/14. A9, Q11 and the shared silhouette review stay open. The
  `MUJOCO_GL` test-order fault is not fixed.

## 2026-12-29 — Owner approves the SimRoom silhouette comparison

- The owner wrote "open docs/results/simroom.direct.svg for me. approve silhouette".
  `configs/attestations.yaml` now holds the ADR-051 attestation for
  `M3.silhouette_alignment` on SimRoom. It names
  `docs/results/simroom.silhouette-surfaces.json` with SHA-256
  `4d79216fb690ffbfb3ff0f36dfdcae884c2ed92f8800b96e4d931d422232521f`. The file hash
  was checked again before the entry was written, and the figure names the same hash.
- The approval covers this synthetic comparison: 64 frames, 209 object masks, median
  IoU 0.992. It sets no numerical cutoff, adds no exception and approves no real
  capture or PLY. If the file changes, the gate returns to pending.
- Documents that called the review open now give the approval and its date. Reports
  of finished runs (r1217, r1218, t1218, the localization, repair and S6 sprint pages,
  the stored `living_room` report) keep their text and verdicts.
- The approval commit `d71781d61a6c` has an all-green check record: the local check
  (2,466 passed, 6 deselected), `make e2e-cpu` and
  [CI run 52474304076](https://github.com/shengvic/world2/actions/runs/52474304076)
  on Python 3.11, 3.13 and the viewer.
- The local suite ran in parts to save time. The first file list held only the files
  directly in `tests/`, so both halves passed with 103 tests missing (`tests/viewer/`,
  `tests/gpu/`). The missing files then ran on the same commit. The sum was checked
  against `pytest --collect-only` (2,466 of 2,472). Do that check whenever the suite is split.
- The Room, Garden and SimRoom reports were made again on that commit and read `pass`.
  Binding gates: Room 25 pass and 2 exceptions, Garden 23 and 1, SimRoom 4 and 1, none
  pending or failing. Logged findings remain: on Room `M2.settle_displacement` and
  `S3.locality_psnr` fail and `M4.blocked_motion` is pending. On Garden
  `M4.blocked_auroc` is pending.
- S1-A11 is met. The owner has not accepted S1 or any other step.
- No GPU or Kaggle job ran. No threshold or gate changed.
- Next: PRD §8 item 2 stays open because the archived phone report still reads `fail`.
  Item 1 needs a flat phone run on frozen code. S6 stays at 9/14 and waits on A9 and Q11.
  The new phone PLY reviews are pending.

## 2026-12-29 — PR #40 merged before CI finished, one test fixed

- The owner asked to merge PR #40 without waiting for CI. It is merged (`main` is
  `9c75a346a406`). CI on the report commit `4705230b4d18` then failed on Python 3.11 and
  3.13 with one test, `test_the_stored_reports_made_since_carry_the_row`. It expected
  the stored Room report to read `pending`, and the refreshed report reads `pass`.
- The reports are right and unchanged. The check record of `d71781d61a6c` still holds,
  since that commit carried the older reports. The test now checks its rule directly:
  a logged fail does not move the scene's status, and no binding row fails.
- Why it was missed: after the refresh only `test_docs_sync.py` and
  `test_acceptance_report.py` ran locally. Run the full suite, or at least every test
  that reads `docs/results/`, after a report refresh.
- No GPU or Kaggle job ran. No threshold, gate or stored report changed.

## 2026-12-31 — Opt-in learning-rate decay for the predictor

- `jepa_train` accepts `train.lr_schedule: cosine`, which lowers the learning rate from
  `train.lr` to 0 over `train.steps`. The default stays `constant` and no scene enables
  the setting. The rate depends only on the step number, so a resumed run stays on its
  curve. A cosine checkpoint resumes only with the same schedule, `lr` and `steps`.
- Training with the default was compared with `ed7e87cdca0b` on synthetic latents,
  including one resume. The weights and held-out scores were bit-identical.
- `test_resolve_model_prefers_local_snapshot` leaves `MUJOCO_GL=egl` set. On a Mac,
  `test_stage_imports_no_pycolmap` fails if it runs later in the same process. The
  normal order is not affected. Keep the file order when splitting the suite. The leak
  is also on `main` and is not fixed here.
- The owner authorized the change and a private comparison of it on stored data. No
  threshold, gate, exception or stored report changed.
- Next: report the comparison to the owner. Enabling the setting for a scene is a
  separate decision.

## 2026-12-31 — Opt-in held-out pool for the predictor

- `jepa_train` accepts `train.val_pool: N`. The held-out rollouts are then drawn from the
  first N rollouts only, with the same draw as a run that has just those N. Every later
  rollout is trained on. A run with more rollouts can so be scored on the held-out
  rollouts of a smaller one. `jepa_plan_eval` reads the setting from the checkpoint and
  repeats the same split. The setting needs `split: rollout` and 2 <= N <= all rollouts.
- The default is unset and no scene enables it. Training with the default was compared
  with `73e92f0` on synthetic latents for both splits. The weights, held-out scores and
  provenance were identical.
- With `OMP_NUM_THREADS=2`, five exact-value tests in `test_s2_helpers.py` fail in the
  seventh digit, on `main` as well. They pass with the default thread count. Leave the
  variable unset when splitting the suite.
- The owner authorized the change and a private comparison of it on stored data. No
  threshold, gate, exception or stored report changed.
- Next: report the comparison to the owner. Enabling the setting for a scene is a
  separate decision.
