# Session log — world2

Newest first. Each entry: date, what changed, what's next, open threads.

## 2026-11-09 (Part H) — Defensible numbers: clean rollout-split retrain (room), 3-seed planning with Wilson intervals on both scenes, blocked-head verdict, garden refiner (M5 on the second scene), garden names at ≈ 90 % precision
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
