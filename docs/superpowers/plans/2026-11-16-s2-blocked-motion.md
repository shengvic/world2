# S2 blocked motion: implementation plan v2

**Status:** v2 (revised after `plan-review-1.md` rulings A1–A13, "Also", B1–B16 and the 16 findings in
`plan-check-codex.md`; patched in place after `plan-review-2.md` R-a…R-d and findings 1–15; scoped re-check
passed 2026-11-16; accepted for the build). The review, check and notes files named here are in the git-ignored
workspace `.superpowers/sdd/2026-11-16-s2-blocked-motion/` of the main checkout.
**Last updated:** 2026-11-17 (Task 1 fix round 1: goldens per recording platform)
**Related:** `docs/specs/S2-blocked-motion.md` (§6.1 :101, §6.2 :128, §6.3 :141, §6.4 :157, §6.5 :176,
§6.6 :193, §7 :213), `docs/05-prd.md` (FR-C3, FR-C5, FR-D1, FR-D3), `docs/03-eval-plan.md` §2,
`docs/runbooks/scene-reliability.md`, `configs/gates.yaml`, ADR-013, ADR-014, ADR-021…028,
`plan-draft.md` (superseded), `plan-v2-notes.md` (item table, probe output, budget), S3 plan
`../2026-11-16-s3-object-edit/plan-v3.md` (shared files)
**Base commit:** `4350654f964bfb1858710b2c9ded32bf9d089a3a` (branch `codex/new-approach`)

## Context

The blocked head (ADR-013) has two uses: a planner cost (`cem.blocked_weight` 2.0 × mean probability) and a
dead-reckoning correction (rotation only when p > 0.5, `planning_eval.py:485–487`). On the clean room run its
closed-loop AUROC is 0.237 and recall 0/5 with re-localisation; its offline validation AUROC is 0.961. The
closed-loop numbers score only the actions the planner chose, and the planner avoids actions the head flags.

S2 replaces them with a counterfactual probe (a fixed panel of actions scored and labelled at every step), runs
paired outcome arms on the same episodes, and ends step 2 with one of three exits: `keep`, `retire` or `open`.
The exit is written by code into `blocked-decision.json` with `closed: true | false | null`.

This plan:

1. extracts the planning helpers both stages share, without changing `jepa_plan_eval` results;
2. adds the probe, the arms, fix B and the fix-D check as CPU-tested code;
3. adds one new Kaggle stage, `blocked_motion`, a frozen evaluation profile and a decision CLI;
4. runs tuning (R1), conditionally fix C (R3), then evaluation (R2) as controller steps;
5. closes with ADR-035 written as proposed.

Garden is out of this plan (A13). S2-R10 stays open.

## Global Constraints

| Rule | Source |
|---|---|
| Free Kaggle T4 only; no RunPod | ADR-027, ADR-028 |
| Ceiling: 4.0 session wall-clock hours for all S2 launches, bootstrap included | S2 §6.5, B1 |
| Allocated hours (wall × 2 GPUs) are recorded beside wall hours; the owner confirms the unit | B1 |
| Ledger rows per launch at push and at settlement, failures and retries included (§Budget) | B1, F8 |
| Every push's `--timeout` ≤ `floor((4.0 − used − 0.05) · 3600)`; no push if its estimate does not fit | B1, R-a |
| Every push pins `--pin world2-src=N` | task brief |
| Statuses are exactly `pass` / `fail` / `pending` / `exception`; missing evidence reads `pending` | `gates.py` |
| No threshold, `[estimate]` tag or gate wording changes so that a failure reads as a pass | S2 §6.6 |
| No number is typed into evidence by hand; numbers reach JSON only through code | S1 |
| The S2 worktree's own `out/e2e` and `out/acceptance` are regenerable | B3 |
| Nothing in the main tree's `out/` is written | B3 |
| Every pull and decision goes to a new `out/s2/<kernel-slug>-v<N>[-decision]/`; it fails if that exists | B3 |
| No real data in git; committed files hold numbers and hashes only | CLAUDE.md |
| Never import torch and pycolmap in one process on the Mac | task brief |
| Commits stage files by name; `.claude/`, `skills-lock.json`, `.github/CODEOWNERS` stay untracked | task brief |
| Rollouts and closed-loop episodes are deterministic per seed and program hash | CLAUDE.md |
| CPU tests: SimRoom, CPU stand-ins, tiny settings; `@pytest.mark.slow` on tests ≥ 3 s | B15 |
| S2 claims no NFR-2 result | B15 |
| ADR numbers 035–037 are reserved for S2 (S3 029–031, S5 032–034) | B16 |
| `M4.blocked_motion` is non-binding until the owner accepts ADR-035 | A6, B14 |
| Existing M4 thresholds and recorded failures are untouched | B14 |
| A tuning/evaluation disjointness breach raises; the kernel exits non-zero (`run.py.j2:94–106`) | Also |

At integration the controller *adds* the pulled evidence directories to the main tree's `out/` at the same relative paths.

## Design rulings

Each ruling states what, why, and the cost if it is wrong. Numbers tagged `[estimate]` are fixed in config before
tuning (A7) and are not changed after R1 is launched.

**D1. Shared helpers first (B13, B16).** Three helpers are extracted from existing code before any S2 logic:

```
# eval/planning_eval.py, replaces the goal loop at :285–310
sample_episodes(grid, n_goals, seed, yaw_noise, min_dist, max_dist, goals=None) -> list[Episode | None]
# eval/planning_eval.py, replaces :374–399
encode_context(encoder, frames, actions, context, tb, clip_len, norm) -> ContextOut
# stages.py (module level), replaces the _plan closure at :1048–1077
plan_protocol(ctx, program, assets, renderer, encoder, model, norm, protocol, cem, *,
              seed, n_goals, probe=None, correction="head") -> dict
```

`Episode` is a frozen dataclass `(goal: int, start: ndarray(2), goal_xy: ndarray(2), path: list, heading: float,
yaw0: float)`. The rng order is the one at base: per goal, up to 50 tries of two `random_free_point` draws
(`:297`), then one yaw draw (`:310`); with explicit `goals` only the yaw is drawn. Unrounded `start`, `goal_xy`
and `yaw0` are added to the per-goal dict as new keys `start_full`, `goal_full`, `yaw0_full`; existing rounded
keys stay as they are.
*Reason:* both stages must draw the same episodes and plan the same way; pairing and the replay check need them.
*Cost if wrong:* `jepa_plan_eval` results drift; the golden test in Task 1 catches it before any GPU spend.

**D2. Probe placement and isolation.** The probe runs after `cem_plan` (and after the back-off override,
`:429–439`) and before the executor (between `:446` and `:457`). It reads the true pose, `grid` and `tb`, makes one
batched model call, draws from no rng, and writes only to the trace. Back-off steps are probed too and carry
`is_backoff: true`.
*Reason:* S2-R6, S2-A2. *Cost if wrong:* the head arm's decisions change; S2-A2's equality test fails.

**D3. Batched probe function (B4).** A new function sits next to `evaluate_sequence`, which stays unchanged:

```
probe_first_step(model, z_ctx: Tensor (C, N, D), panel: ndarray (K, 2),
                 past_actions: ndarray (C-1, 2) | None) -> tuple[ndarray (K,) float64, Tensor (K, N, D)]
```

It builds `z = z_ctx[None].expand(K, C, N, D)` and `acts (K, C, 2) = cat(past_one (C-1, 2) broadcast, panel[:, None])`
with zero past when `None` (as `planner.py:197–222`), calls `model.rollout_heads(z, acts)` once, and returns
`sigmoid(blk_logit[:, 0])` as float64 and the first predicted latent. Index 0 of an action is `v`, index 1 is `w`,
both in the planner's normalised space.
*Reason:* the predictor is block-causal and autoregressive, so the first-step output for horizon 1 equals the first
step of any horizon; one call scores the whole panel. *Cost if wrong:* scores differ from what the planner sees;
Task 2 tests equality per action against `evaluate_sequence` within 1e-6.

**D4. Panel K = 14 (A9).** Forward `v ∈ {0.33, 0.67, 1.0} × w ∈ {0, +0.5, −0.5}` (9), turn in place `(0, ±1)` (2),
reverse `−0.5 × w ∈ {0, ±0.5}` (3). Classes: `forward`, `turn`, `reverse`. The panel is `probe.actions` in config and
is written once per episode. The §6.1 amendment (K = 12 → 14) lands in Task 2, the commit that adds the panel.
*Reason:* reverse is the class that failed (3 of 5 room positives). *Cost if wrong:* +17 % probe pairs; one model
call per step either way.

**D5. Labels.** `step_blocked_fraction(grid, pos, yaw, v, w, tb, dt) -> float` repeats the executor exactly
(`:457–476`: scale by `max_v`/`max_w`, `tb` sub-steps of `integrate(pos, yaw, v, w, 1/fps)`, refuse when
`not grid.is_free(p2[:2])`) and returns refused sub-steps / `tb`. Majority label: `> 0.5`; any label: `> 0`.
*Reason:* S2-A3; the label must equal what the executor would do. *Cost if wrong:* labels disagree with
`blk_true_trace`; a Task 2 test compares them on every executed action of one SimRoom goal.

**D6. Arms and the correction switch (B2, A10).**

| Arm | `cem.blocked_weight` | `blocked_correction` | Priority |
|---|---|---|---|
| `head` | 2.0 | `head` | 1 |
| `nohead` | 0 | `none` | 2 |
| `posterior` | 0 | `posterior` | 3 |
| `costonly` | 2.0 | `none` | 4 (dropped first) |

`blocked_correction ∈ {head, none, posterior}` is a protocol key wired through `stage_jepa_plan_eval`,
`plan_protocol` and `configs/jepa_plan_eval.yaml`, next to `cem.blocked_weight`. Its default is `head`, so existing
protocols give identical results. In the `blocked_motion` stage the arm keys are checked strictly (unknown keys
raise); in `jepa_plan_eval` the ablation merge keeps its base behaviour (finding F1 is reported, not changed).

The default stage resolves the policy from these keys of `configs/jepa_plan_eval.yaml` (verified at base):
`cem.blocked_weight` (2.0, `:15`; parsed into `CemConfig` at `stages.py:967`), `cem.blocked_threshold` (0.5, `:16`),
`backoff_after` (3, `:22`; via `protocol`, `stages.py:1044`), `backoff_steps` (2) and `backoff_speed` (−0.5, `:24`;
both read from `ctx.cfg` directly, `stages.py:1074–1075`, not through `protocol`). Two keys are new in S2: top-level
`blocked_correction` (Task 3) and top-level `posterior_margin` (Task 5; read only when the correction is
`posterior`). `default_policy_arm(stage_cfg: dict, profile: BlockedProfile) -> str` returns the arm whose settings
resolved through `build_arm` (`cem.blocked_weight`, `blocked_correction`, `posterior_margin` when `posterior`,
`backoff_speed`) equal what the default stage resolves, and raises `ValueError` when none matches.
*Reason:* B2, finding 2; retirement must install the evaluated policy as a config change. *Cost if wrong:* the
retire commit leaves one use of the head on, or installs a policy that was not evaluated; the Task 3
`default_policy_arm` tests catch both.

**D7. Fix D before tuning (B6, A7).** One definition: a training reverse frame is *near* the back-off speed when
`|v − backoff_speed| ≤ 0.05`. Fix D fires when `n_near / n_reverse < 0.01` `[estimate]`. If it fires, the
replacement speed is `−round(p90(|v| of training reverse frames), 2)`, set by the key `fix_d.replacement: p90`
and used on all tuning arms. It runs inside the tuning stage, before the arms.
*Reason:* one rule, computed by code. Training reverse is `−U(0.2, 0.5)` (`rollout.py:516`), so about 1/6 of
reverse frames are near −0.5 and fix D is expected not to fire. *Cost if wrong:* a back-off the predictor never
saw; the tuning trace shows it.

**D8. Fix B, posterior check (B10, B11).** Two steps.

*Step 1, next-encoding cache.* After an executed step, the post-step context is encoded once and cached, keyed on
`len(frames)`; the next iteration's `encode_context` reuses it. Encoder calls per episode: `1 + S` for `head` and
`nohead` (goal latent + one context per step), `2 + S` for `posterior` (goal latent + the first context + one
post-step encode per executed step, each reused as the next context). A test asserts the counts and that the
cached latent equals a fresh encode.

*Step 2, the check.*

```
posterior_check(model, z_ctx: Tensor (C, N, D), z_next_last: Tensor (N, D), action: ndarray (2,),
                past_actions: ndarray (C-1, 2) | None, margin: float) -> tuple[bool, float, float]
```

Actions are a (2, C, 2) batch: the past actions plus either `a` or `(0, a[1])` (rotation only). Distances are the
mean square over (N, D) in normalised latent space between each prediction and `z_next_last`. `stayed` is
`d_cmd − d_rot > margin`; then translation is dropped from dead reckoning. The `head` arm is unchanged.

*Calibration (causal).* On the checkpoint's `val_rollouts`, with the same rolling window and the same functions as
the planner: pre-context `frames[: s·tb + 1]`, post `frames[: (s+1)·tb + 1]`, action = tubelet mean, label =
`mean(blocked[s·tb : (s+1)·tb]) > 0.5`. Frames come from `rgb.mp4` (`read_mp4`). The margin maximises F1.
A seeded subsample is allowed: every blocked step plus 300 others (`fix_b.subsample`). Cost ≈ 900 encodes ×
0.5 s ≈ 450 s `[estimate]`, inside R1's reserve. Calibration on cached features stays only as a CPU test path and a
diagnostic. The §6.4 B amendment ("calibrated causally on validation rollouts; costs encoder passes") lands in
Task 5.
*Reason:* B11; the cached features are not the planner's rolling window. *Cost if wrong:* a margin calibrated on
a different distribution; the tuning arm shows it.

**D9. Fix C, conditional (A4, B6).** Built only if all three hold on R1, read from the decision file:
`probe.by_class.forward.recall ≥ 0.6`; `probe.by_class.reverse.recall < 0.6` with reverse support met (D11); and
`remaining_wall_h >= 1.15 * (est_R3a + est_R3b + est_R3c + est_R3d + est_R2(n_goals))` (R-a, §Budget), where
`est_R2(n_goals)` uses the D13 `n_goals` and the `s_goal_arm` measured on R1. The 60 % concentration rule is dropped.
New `RolloutConfig` keys: `reverse_press_prob: 0.0` and `reverse_press_speed: [0.4, 0.5]`. At probability 0 no
rng draw happens, so defaults are byte-identical. The manoeuvre turns to face `psi + π` (obstacle behind), reverses
into it and keeps reversing for `press_frames`. The fix-C run also sets `reverse_prob: 0.25`. R3d runs `head` with
the probe. A fix-C checkpoint is selected when its tuning probe meets the probe thresholds only: `probe_ok`,
`probe.recall >= 0.80`, `probe.precision >= 0.80`, `probe.by_class.reverse.recall >= 0.60` (D12). Outcome
comparisons with `nohead` are not part of the selection; they are measured in R2, with the M4 predictor gates.
*Reason:* A4, B6, finding 6. *Cost if wrong:* 1.80 wall hours (R3 estimate) for nothing; the last run may be cut
short (§Budget).

**D10. Frozen profile (A1, B7, B12).** `configs/validation/blocked-motion-eval.yaml` mirrors the dense profile
(`dense_alignment.load_profile`: repository-relative path, strict keys, sha256 of the raw bytes) through a sibling
loader `load_blocked_profile`. It holds the fully resolved config: planner/cem, image, clip, reloc, masks,
`max_steps`, arms, seeds (tuning 0; evaluation 20261116), `n_goals`, fix-B margin, retire candidate, pooling
population, support minima, the suffix and version of rollouts, features and train, and the checkpoint sha256.
It also records `tuning.seed`, `tuning.n_goals` and `tuning_episodes_sha256` (the hash of the canonical tuning
episode list, which the tuning stage writes with its hash; the freeze command copies them). It is frozen once,
immediately before R2: after R1 without fix C, or after R3d with it (checkpoint sha256, `n_goals` and its inputs
then come from R3d's tuning output) (R-c). At evaluation the stage regenerates the tuning episodes with
`sample_episodes` from `tuning.seed` and `tuning.n_goals`, checks `tuning_episodes_sha256`, and refuses to run if
any evaluation `(start, goal)` equals a tuning one; no extra mount (finding 4).
`python -m world2.eval.blocked_motion print-push-args` prints the push command from it. Before evaluating, the stage
verifies: checkpoint bytes; `scene_program.json` bytes; the feature fingerprint (`data_signature(ds.clips, ds.names)`
vs `provenance["data_sha256"]`, as `jepa_metrics.py:94–113`); held-out membership (`train_rollouts`); and norm
provenance (`normalization == "training_frames"`, `norm["scope"] == "training_frames"`). Any mismatch raises.
*Reason:* S2-R5; identity, not a filename, decides what was evaluated. *Cost if wrong:* the wrong checkpoint is
reported; the stage refuses it.

**D11. Support and statistics (B9, A3).**
- Probe: ≥ 200 pooled majority positives from ≥ 10 goals; reverse: ≥ 30 positives from ≥ 5 goals; both
  `[estimate]`. Below either, that quantity is `pending` and `keep` cannot fire.
- Pooling population: the complete evaluation arms, stated in the profile.
- Undefined outputs: AUROC and AP are `null` when a class is absent; precision is `null` with no predicted positive;
  recall is `null` with no positive. `null` reads as pending.
- Bootstrap: goal clusters resampled jointly for all arms (2000 replicates, seed 0); a replicate with an undefined
  metric is dropped and counted (`n_invalid`); an interval with more than 5 % invalid replicates is `null`.
- Paired differences (candidate − head) in success and drift are reported with intervals.
- The point estimate decides. The decision file lists in `flags` each threshold whose interval lower bound is
  under it (A3).
- `probe.status ∈ {measured, pending}`, `probe.by_class.reverse.status` and `probe_ok` are recorded. Retirement
  always needs `paired_ok` (D12). If the head is retired with `probe_ok` false, ADR-035 says it was retired on
  outcomes with its accuracy unmeasured.
The §6.6 amendment (support minima, the pending-probe retire path) lands in Task 9 and is flagged for the owner.

**D12. Decision table (B8, B9, §6.6, finding 1).** Fields come from the evaluation `eval_result.json` (finding 9)
and the profile. `succ(a)` is goals reached of `n_goals`, `rate(a) = succ(a)/n_goals`, `drift(a)` the mean final
drift in m, `astar` the executed A* successes on the same goals, `cand` the frozen retire candidate.

```
required     = {head, nohead, cand}
complete_all = all(arms[a].complete for a in required) and identity_ok
               and config_sha256 == profile.sha256 and not missing
probe_ok     = probe.status == "measured" and probe.by_class.reverse.status == "measured"
keep         = probe_ok and probe.recall >= 0.80 and probe.precision >= 0.80
               and probe.by_class.reverse.recall >= 0.60
               and succ(head) >= succ(nohead) and drift(head) <= drift(nohead) + 0.02
retire_ok    = rate(cand) >= 0.90 and succ(cand) >= astar and drift(cand) <= 0.15
paired_ok    = succ(cand) >= succ(head) and drift(cand) <= drift(head) + 0.02
retire       = not keep and retire_ok and paired_ok
```

| Exit | When | `closed` |
|---|---|---|
| `open` | `not complete_all` | `null` (pending) |
| `keep` | `complete_all and keep` | `true` |
| `retire` | `complete_all and retire` | `true` |
| `open` | `complete_all and not keep and not retire and not probe_ok` | `null` (pending) |
| `open` | `complete_all and not keep and not retire and probe_ok` | `false` |

Retirement always needs `paired_ok`: a candidate that does worse than `head` never closes the step. A pending probe
that does not end in retirement stays `null`, never `false`. The decision file records `probe_ok`.

`decide()` is total (finding 3): it never raises on a missing arm, block or field. It reads every input through one
accessor that returns "missing" for an absent or `null` value; any missing input the expressions need is listed in
`missing: [...]` and makes `complete_all` false. Always needed: each required arm's `complete`, success count and
drift, `astar`, `identity_ok`, `config_sha256`, `probe.status`, `probe.by_class.reverse.status`. `probe.recall`,
`probe.precision` and `probe.by_class.reverse.recall` are read only when `probe_ok` is true (`keep`
short-circuits); a `null` there is then missing. So a pending probe (whose recall may be `null`, D11) still reaches
the retire and `probe_ok` rows.

Retire candidate (chosen on tuning, frozen): `posterior` if `succ(posterior) > succ(nohead)`, or equal with lower
mean drift; otherwise `nohead`. If `posterior` is incomplete on tuning, `nohead`. Evaluation runs `head`, `nohead`,
and `posterior` only if it is the candidate. When a fix-C checkpoint is selected (D9), the candidate is `nohead`
and evaluation runs `head` and `nohead` only (R-d): R3d runs `head` alone, so `posterior` has neither a margin
calibrated on the new checkpoint nor a tuning comparison with `nohead`; `posterior_margin` is then `null` in the
profile. The cost is stated: when `keep` does not hold and `nohead` fails `retire_ok` or `paired_ok`, the step ends `open`,
never falsely closed; the `keep` row of the table is unchanged on this path.
*Reason:* B8; the exits are expressions, not prose. *Cost if wrong:* a wrong exit; Task 9 has one literal test per
row (five) and the missing-input cases.

**D13. Evaluation `n_goals` (A1).** Let `ppg` be majority positives per goal summed over the evaluation arms on
tuning, and `rpg` the same for reverse; `gpos` and `grev` are the fractions of tuning goals with at least one
majority positive, pooled and reverse (finding 7). Then

```
need    = max(200 / ppg, 30 / rpg, 10 / gpos, 5 / grev)   # inf when any denominator is 0
n_goals = 20 * ceil(1.25 * need / 20)
cap     = 20 * floor((remaining_s − bootstrap_s − margin_s − setup_s) / (s_goal_arm * n_arms) / 20)
n_goals = min(n_goals, cap)                         # no push if cap < 20
```

`s_goal_arm` is measured seconds per goal per arm on R1. If the cap binds, R2 runs at the cap and the probe may be
pending. No near-wall goals. The values and the formula's inputs (`ppg`, `rpg`, `gpos`, `grev`, `s_goal_arm`) are
written into the profile. The §6.1/§6.2
amendment ("20 goals" → this rule) lands in Task 8.
When a fix-C checkpoint is selected (R-d), the support inputs `ppg`, `rpg`, `gpos` and `grev` are those of R3d's
`head` arm alone, not scaled to the arm set: the positives depend on the checkpoint, so R1's counts do not carry
over, and one arm's count is a lower bound of the evaluation's, which can only raise `n_goals` (the cap still
bounds it). `s_goal_arm` is the larger of the R1 and R3d values and `n_arms` is 2. D9's budget clause is evaluated
before R3 on the R1 figures; the push rule of §Budget and this cap apply again after R3d.

**D14. Back-off on simulator truth (A5).** Back-off fires on simulator truth (`:429–439`), a bump-sensor stand-in.
It is a stated limit in the decision file (`limits`) and an owner item, not changed here.

**D15. Gate (A6, B5).** `M4.blocked_motion`: scope scene, `requires_stage: blocked_motion`, `binding: false`,
`comparator: "=="`, `threshold: true`, evidence `{source: blocked_decision, key: closed}`, like `M0.smoke_ok`
(`configs/gates.yaml:43–51`). `null` reads as pending (`gates.py:383–384`); the read path is
`acceptance_report.py:322–342`. Adding `blocked_motion` to the room evidence map's `stages` keeps garden out of
scope, not pending (`acceptance_report.py:422–441`). It is not binding before the owner accepts ADR-035.

## Budget and ledger (B1)

Unit: session wall-clock hours on a Kaggle T4 session, bootstrap included; allocated = wall × 2 (the key
`allocated_gpu_hours`, `eval/throughput.py:28`). The owner confirms the unit. Margin: `TimeBudget.from_timeout`
stops the stage `min(margin_s, 0.9·timeout)` before the timeout (`kaggle/stage.py:38`); the default `margin_s` is
1200 s (`kaggle/cli.py:55`), so `configs/kaggle/blocked_motion.yaml` sets `margin_s: 300`.

| Run | Content | `--timeout` (s) | Estimate (wall h) | Reserve (wall h) | Allocated reserve |
|---|---|---|---|---|---|
| R1 tune | setup 80 + fix D 10 + fix B 450 + 4 arms × 600 + posterior 150 = 3,090 s | 3600 | 0.86 | 1.05 | 2.10 |
| R3a rollouts | measured 1118 s | 1800 | 0.31 | 0.55 | 1.10 |
| R3b features | measured 295 s | 900 | 0.08 | 0.30 | 0.60 |
| R3c train | measured 4190 s | 5100 | 1.16 | 1.47 | 2.94 |
| R3d tune-c | `head` + probe, 20 goals | 1200 | 0.25 | 0.38 | 0.76 |
| R2 eval (minimum) | 20 goals × 2–3 arms × ≈ 35 s + setup + margin | ≥ 2800 | 0.78 | ≥ 0.83 | ≥ 1.66 |

Reserve = timeout + 0.05 h for start-up and upload outside `T0`. R3's timeouts assume `margin_s: 300` on those
stages (Task 11).

R1 runs four arms. If R1 must shrink, `costonly` is dropped first (priority 4, D6).

Consequences (R-a):
- Fix C's budget condition is evaluated on measured-basis estimates with a 15 % allowance, not on reserves:
  `remaining_wall_h >= 1.15 * (est_R3a + est_R3b + est_R3c + est_R3d + est_R2(n_goals))`. With today's figures:
  R3 1.80 h + R2 0.78 h = 2.58 h, × 1.15 = 2.97 h. With R1 at its estimate (0.86 h) 3.14 h remain, so fix C can
  fit.
- Every push's `--timeout` is capped at `floor((4.0 − used − 0.05) · 3600)`; a push that cannot fit its estimate
  is not made. Stated cost: the last run may be cut short, its arms read `complete: false`, and the step ends
  `open`.
- In allocated hours fix C never fits; that reading stays an owner item (open point 1).

Ledger (finding 8), printed by `python -m world2.eval.blocked_motion ledger`. Each event is a separate new JSON file
under `out/s2/ledger/`, never rewritten. A *push* row is written at push time and charges the reserve (`--timeout`
+ 0.05 h). After the pull a *settlement* row replaces that charge with the parsed session seconds. When the log
line `[run] stage exit code <rc> after <N>s` (`run.py.j2:105`) is absent (bootstrap failure, external kill, no log),
the settlement charges the full reserve and is marked `charged: reserve`. The running total counts every launch,
failures and retries included. `ledger` prints:

| kernel | version | charged | session s | GPUs | wall h | allocated h | running total wall h | remaining wall h |
|---|---|---|---|---|---|---|---|---|

`session s` is the parsed `<N>` plus 0.05 h start-up and upload; it is never typed. The template gives the stage at
least 600 s (`run.py.j2:92`), so a push whose remaining budget is under 0.2 h is refused. The `ledger` subcommand
refuses to print a push whose estimate does not fit the remaining hours.

## Spec-versus-code findings

| # | Finding | Where |
|---|---|---|
| F1 | Unknown protocol override keys merge silently in `jepa_plan_eval` | `stages.py:1087–1102` |
| F2 | Seed is `cfg.get("seed", 0)`, no YAML key: tuning seed 0 = the audited goals | `stages.py:1061` |
| F3 | Back-off fires on simulator truth (A5) | `planning_eval.py:429–439` |
| F4 | Per-goal dict rounds start, goal and yaw to 3 places; no unrounded episode | `planning_eval.py:545–604` |
| F5 | Pressing is forward only, `v ~ U(0.4, 1.0)`; reverse is `−U(0.2, 0.5)` | `sim/rollout.py:473–477,516` |
| F6 | Rollout cost measured 0.31 h vs spec 0.24 h (A12) | spec §6.4 C; `docs/results/mipnerf360_room.json` |
| F7 | Reverse share 1.25 % on the throughput run vs spec 3.5 %; v6 is `[verify]` (A12) | spec :44, docs/03 :167 |
| F8 | §6.5 tuning row omits `costonly`; §6.3 defines it | spec :141–155, :178–183 |
| F9 | §6.1 expects ≈ 9,600 pairs per arm; room episodes average ≈ 15 steps → ≈ 4,200 at K = 14 | spec :125 |
| F10 | `CemConfig()` default `blocked_weight` 0.0; YAML sets 2.0 | `jepa/planner.py`, `configs/jepa_plan_eval.yaml` |
| F11 | New stages must join `GPU_STAGES` | `kaggle/cli.py:21–33` |
| F12 | Default `margin_s` 1200 s is taken off every stage timeout | `kaggle/cli.py:54–55,164`, `stage.py:38` |
| F13 | Spec output path `out/reliability/<scene>/blocked-decision.json` conflicts with B3 | spec §6.6 |
| F14 | `allocated_gpu_hours` is a dict key in `throughput_metrics`, not a function | `eval/throughput.py:8,28` |
| F15 | The episode rng draws only goals and yaw; the sampler extraction is clean | `planning_eval.py:297,310` |
| F16 | Validation frames come from `rgb.mp4`; the planner sees live renders | `jepa/features.py:26–51` |

## Shared files and merge (B16)

Files this plan touches that S3 plan-v3 also touches:

| File | S2 change | S3 change |
|---|---|---|
| `src/world2/stages.py` | `plan_protocol`; `stage_blocked_motion`; `blocked_correction` | `stage_edit` (near `:1298`) |
| `src/world2/kaggle/cli.py` | `GPU_STAGES` (`:21–33`); `margin_s` on `render_kernel`/`push` (Task 11) | `GPU_STAGES` |
| `src/world2/cli.py` | `--margin-s` on `kaggle push` (Task 11 only) | `e2e_cpu`, `edit-critic-recompute` |
| `configs/gates.yaml` | `M4.blocked_motion` | `S3.*` rows |
| `tests/test_gates.py` | non-binding allow-list | non-binding rewrite |
| `docs/03-eval-plan.md` | §2 row | §2 rows, §3–§4 |
| `configs/evidence/mipnerf360_room.yaml` | `stages` += `blocked_motion`; source `blocked_decision` | Task 7 source |
| `memory/DECISIONS.md` | ADR-035 (proposed) | ADR-029…031 |
| `docs/01-architecture.md` | blocked-head text (retire only) | edit stage |

Merge rules:
- `tests/test_gates.py:670–671` allows exactly `M4.blocked_auroc` and `M4.blocked_motion` as non-binding. Merged
  with S3's rewrite it reads: every `M*` gate binding except `M4.blocked_auroc` and `M4.blocked_motion`; every
  `S3.*` gate non-binding.
- ADR numbers follow B16: S3 029–031, S5 032–034, S2 035–037 (S3 `plan-v3.md:71–72` reserves the same numbers).
- **S1 must be merged into the S2 base before Task 10 and C1** (register, docs/03 §2, evidence map, acceptance
  report). Tasks 1–9 and 11 do not need it.

## Tasks

Each task is one commit. Tests are written first and fail before the code. Each brief runs
`uv run pytest <files> -q --durations=10`, then `make check`; tasks marked † also run `make e2e-cpu` in the S2
worktree. Tiny settings for integration tests: 2 goals, `n_samples` 16, `n_elite` 4, `n_iter` 1, horizon 3,
`max_steps` 6, image 64 × 48, bootstrap 50 replicates, TinyEncoder.

### Task 1: shared helpers, unrounded episodes, replay check †

- **Files:** `src/world2/eval/planning_eval.py` (`Episode`, `sample_episodes`, `encode_context`, per-goal
  `start_full`/`goal_full`/`yaw0_full`), `src/world2/stages.py` (`plan_protocol`, `_plan` removed),
  `src/world2/eval/blocked_motion.py` (new: `__main__` with `replay-check`), `tests/test_s2_helpers.py` (new),
  `tests/goldens/s2_golden_simroom.json`, `tests/goldens/s2_golden_simroom_weighted.json` and
  `tests/goldens/s2_golden_simroom_stage.json` (new, numbers only; all recorded from the code at base, before the
  refactor; `tests/goldens/`, not `tests/data/`, because `data/` is git-ignored), and the sidecar
  `tests/goldens/s2_golden_env.json` naming the recording platform and versions.
- **Interfaces:** as D1. `replay-check --trace <metrics.json> --sha256 <hex> --seed 0 --n-goals 20` recomputes the
  episodes and compares `start`, `goal_xy`, `yaw_off` at 3 decimals; it exits non-zero on any mismatch or on a
  sha256 mismatch.
- **Tests first:**
  - golden: SimRoom `planning_success` output recorded at base equals the output after the change on every existing
    key except timing keys (`test_plan_eval_unchanged`);
  - weighted golden: the same with the production planner block of `configs/jepa_plan_eval.yaml:11–16`
    (`pose_weight` 2.0, `heading_weight` 0.3, `collision_weight` 4.0, `pose_anchor: current`, `blocked_weight` 2.0,
    `blocked_threshold` 0.5) at tiny settings (`test_plan_eval_unchanged_weighted`); SimRoom's own block
    (`configs/scene/simroom.yaml:42`) replaces `cem` whole and leaves these weights at the `CemConfig` zero defaults;
  - `stage_jepa_plan_eval` on SimRoom gives the same `metrics.json` (existing keys except timing keys) before and
    after (`test_jepa_plan_eval_stage_unchanged`);
  - timing keys are excluded by name, at any depth: `seconds` only. It is written per goal
    (`planning_eval.py:602`, under `planning.per_goal[*]` and `planning_<ablation>.per_goal[*]`) and at top level
    by the runner (`stages.py:1318`); no other elapsed field is written by `planning_success` or
    `stage_jepa_plan_eval` at base;
  - `sample_episodes` with explicit `goals` draws only the yaw;
  - `start_full` rounds to `start`.
  - The golden values are compared only on the recording platform named by the sidecar; elsewhere the value tests
    skip, naming both environments, and only the structure is checked (keys and JSON leaf types). The reason is
    measured: on linux/arm64 and linux/amd64 the same code reproduces itself exactly, but across platforms the BLAS
    floats differ and the CEM and closed loop amplify them (floats up to rel 2, replan counts differ), so no honest
    tolerance exists; the episode draws are equal on every platform and stay checked everywhere.
- **Commands:** `uv run pytest tests/test_s2_helpers.py -q --durations=10`; `make check`; `make e2e-cpu`. The
  controller then runs `uv run python -m world2.eval.blocked_motion replay-check --trace
  out/reliability/results/room/artifacts/reliability/room/artifacts/jepa_plan_eval/mipnerf360_room/metrics.json
  --sha256 b96afa72f4e569df296dcd659b30f86f25818959fb26af8ab658378d1ef89ecd --seed 0 --n-goals 20` (read only;
  goal 0 must give start [-1.307, -0.27], goal_xy [-0.207, -0.67], yaw_off -0.774).
- **Commit:** `Eval: shared episode sampler, context encoder and plan_protocol helper (S2 B13, B16)`

### Task 2: probe function, labels, trace and `probe_metrics` †

- **Files:** `src/world2/jepa/planner.py` (`probe_first_step`), `src/world2/eval/planning_eval.py`
  (`step_blocked_fraction`, probe block, trace keys), `src/world2/eval/reliability.py` (`probe_metrics`),
  `configs/blocked_motion.yaml` (new: `probe.actions` K = 14), `docs/specs/S2-blocked-motion.md` (§6.1 K amendment),
  `tests/test_blocked_probe.py` (new).
- **Interfaces:** D3, D5. `planning_success(..., probe: dict | None = None)`. Trace per step: `probe_p` (K, float64,
  unrounded), `probe_blocked_frac` (K), `is_backoff`, `true_pose` (3,); per episode `probe_panel` (K, 2),
  `probe_classes` (K). `probe_metrics(traces: list[dict], threshold=0.5, n_boot=2000, seed=0, min_pos=200,
  min_goals=10, min_rev_pos=30, min_rev_goals=5) -> dict` with `auroc`, `ap`, `recall`, `precision`, `n_pairs`,
  `n_pos`, `n_goals_pos`, `ci95`, `n_invalid`, `by_class`, `status`, `shortfall` (D11).
- **Tests first:**
  - S2-A1: literal 2-episode trace gives hand-computed AUROC 0.75, recall 0.5, precision 1.0; `1.2339e-4` survives
    `json.dumps`/`loads`;
  - `probe_first_step` equals `evaluate_sequence(...).blocked[0]` per action within 1e-6, and horizon 1 equals the
    first step of horizon 3;
  - S2-A3: labels equal an independent `grid.is_free` loop; forward into a wall from 0.1 m is 1.0, the same action
    in open floor 0.0;
  - `step_blocked_fraction` equals `blk_true_trace` on every executed action of one SimRoom goal;
  - undefined metrics are `null`; < `min_pos` gives `status: pending` with `shortfall`.
- **Commit:** `Eval: counterfactual blocked probe, its labels and probe_metrics; S2 §6.1 panel K=14 (S2-R1, R2)`

### Task 3: arms and the `blocked_correction` switch †

- **Files:** `src/world2/eval/planning_eval.py` (`blocked_correction` branch at `:485–487`),
  `src/world2/stages.py` (`plan_protocol` and `stage_jepa_plan_eval` pass it), `configs/jepa_plan_eval.yaml`
  (`blocked_correction: head` next to `cem.blocked_weight`), `src/world2/eval/blocked_motion.py` (`ARMS`,
  `build_arm`, `check_pairing`, `default_policy_arm`), `tests/test_blocked_probe.py`, `tests/test_s2_helpers.py`.
- **Interfaces:** `ARMS: dict[str, dict]` per D6. `build_arm(protocol: dict, cem: dict, arm: str) -> tuple[dict,
  CemConfig]` raises `KeyError` on keys outside `{localization, yaw_source, reloc_every, backoff_after, image,
  blocked_weight, blocked_correction, posterior_margin, backoff_speed}`. `check_pairing(arms: dict[str,
  list[dict]])` raises `ValueError` unless `goal`, `start_full`, `goal_full`, `yaw0_full` match per goal.
  `default_policy_arm(stage_cfg, profile) -> str` per D6 (finding 2).
- **Tests first:**
  - S2-A2: head arm with probe on equals probe off (actions, poses, outcome; `np.array_equal`);
  - `jepa_plan_eval` with the default `blocked_correction` equals the Task 1 golden;
  - `test_default_policy_is_head`: loads the real `configs/jepa_plan_eval.yaml` through `load_stage_config` and
    asserts `default_policy_arm(...) == "head"`; the retirement commit (C1) changes this assertion to
    `== profile.retire_candidate` (the test passes a literal profile mapping until Task 8 adds the loader);
  - a config matching no arm makes `default_policy_arm` raise (`test_default_policy_no_match_raises`);
  - S2-A4: unknown arm key raises; unequal episodes raise.
- **Commit:** `Eval: blocked-motion arms and the blocked_correction protocol key (S2-R3, R6)`

### Task 4: next-encoding cache †

- **Files:** `src/world2/eval/planning_eval.py`, `tests/test_blocked_probe.py`.
- **Interfaces:** `encode_context(..., cache: dict[int, ContextOut] | None)`; the cache key is `len(frames)`.
- **Tests first:** encoder call counts `1 + S` for `head`/`nohead` with a counting TinyEncoder; the cached latent
  equals a fresh encode; a goal reached at the first step (terminal) makes no extra call; head-arm outputs equal the
  Task 1 golden.
- **Commit:** `Eval: cache the post-step context encoding in closed-loop planning (S2 B10)`

### Task 5: fix B, posterior check and causal calibration †

- **Files:** `src/world2/jepa/planner.py` (`posterior_check`), `src/world2/eval/planning_eval.py` (`posterior`
  branch), `src/world2/eval/blocked_motion.py` (`calibrate_posterior`, `choose_margin`),
  `docs/specs/S2-blocked-motion.md` (§6.4 B amendment), `tests/test_blocked_probe.py`.
- **Interfaces:** D8. `calibrate_posterior(model, encoder, rollouts_dir, val_names, norm, context, tb, subsample:
  int | None, seed: int) -> dict(d_cmd, d_rot, labels, n_steps, n_pos, seconds)`; `choose_margin(d_cmd, d_rot,
  labels) -> dict(margin, precision, recall, f1, n_pos)`; a cached-feature path `calibrate_posterior_cached(...)`
  for CPU tests and diagnostics only.
- **Tests first:** literal distances and labels give the hand-picked margin; causal windows: step s uses exactly
  `frames[: s·tb + 1]`; posterior arm runs on SimRoom and records `posterior_stayed`, `d_cmd`, `d_rot` per step;
  encoder calls `2 + S`; head arm unchanged.
- **Commit:** `Eval: fix B posterior moved-or-stayed check and causal margin calibration; S2 §6.4 B (S2-R8)`

### Task 6: fix D reverse-coverage check

- **Files:** `src/world2/eval/blocked_motion.py` (`backoff_coverage`), `configs/blocked_motion.yaml` (`fix_d`),
  `tests/test_blocked_probe.py`.
- **Interfaces:** `backoff_coverage(rollouts_dir, names, backoff_speed=-0.5, near=0.05, min_frac=0.01,
  replacement="p90") -> dict(n_frames, n_reverse, reverse_frac, n_near, near_frac, n_reverse_blocked, p90_abs_v,
  fires, replacement_speed)`.
- **Tests first:** a 3-rollout fixture with known actions gives literal counts; `fires` false at ≥ 1 % near; when it
  fires, `replacement_speed == -round(p90, 2)` and the tuning arms use it.
- **Commit:** `Eval: fix D check of the back-off speed against training reverse actions`

### Task 7: stage `blocked_motion` (tuning mode) and its kernel config †

- **Files:** `src/world2/stages.py` (`stage_blocked_motion`, registered), `src/world2/kaggle/cli.py` (`GPU_STAGES`),
  `configs/blocked_motion.yaml`, `configs/kaggle/blocked_motion.yaml` (`timeout_s` 3600, `margin_s` 300, upstream
  `[proxy, rollouts, jepa_features, jepa_train]`, sources `[world2-src, world2-wheels, world2-models]`),
  `docs/specs/S2-blocked-motion.md` (§6.3 new stage; A12 numbers: rollouts 0.31 h measured, reverse 1.25 % on the
  throughput run, v6 `[verify]`), `tests/test_blocked_motion_stage.py` (new).
- **Interfaces:** config keys `mode: tune` (this task builds tuning mode only; `eval` raises until Task 8), flat
  `budget_s`, `seed`, `n_goals`, `arms`, `probe`, `fix_b`, `fix_d`. Outputs under `artifacts/blocked_motion/<scene>/`:
  `metrics.json` (`arms.<a>.{complete, per_goal, summary}`, `probe`, `fix_b`, `fix_d`, `episodes`, `identity`,
  `config_sha256`; the runner adds `seconds`), `trace.npz` (numbers only), `grid.npz`, `tuning_episodes.json` (the
  canonical episode list; its hash is `tuning_episodes_sha256` in `eval_result.json`), then, last,
  `eval_result.json` (every field `decide` reads) and `artifact_hashes.json` (SHA-256 of every file the stage
  wrote, `eval_result.json` included). The stage puts no hash in `manifest.json` and does not hash
  `metrics.json`: the runner writes both after the stage returns (`stages.py:1318–1327`) and is not changed
  (finding 9). A `TimeBudget` is checked between episodes and between arms; on expiry the stage writes atomically
  with `complete: false` for each unfinished arm.
- **Tests first:** SimRoom stage run (tiny settings) writes every field; `artifact_hashes.json` matches the files on
  disk; a budget of 1 s leaves arms `complete: false`; unknown arm key raises; `mode: eval` raises here;
  `world2 kaggle render` for the stage writes `kernel-metadata.json` with the four upstreams.
- **Commit:** `Stages: blocked_motion stage and kernel config; S2 §6.3 stage and measured spec numbers (S2-R3, R4)`

### Task 8: frozen profile, evaluation mode and identity checks

- **Files:** `src/world2/eval/blocked_motion.py` (`load_blocked_profile`, `check_profile_overrides`,
  `verify_identity`, `plan_n_goals`, `print-push-args`), `configs/validation/blocked-motion-eval.yaml`
  (`frozen: false` until the freeze before R2), `src/world2/stages.py` (`mode: eval`: reads the profile from its
  fixed path, regenerates and checks the tuning episodes, refuses overlap; moved here from Task 7, finding 5),
  `docs/specs/S2-blocked-motion.md` (§6.1/§6.2 `n_goals` rule), `tests/test_blocked_motion_stage.py`.
- **Interfaces:** D10, D13. `verify_identity(profile, ckpt_path, program_path, ds, provenance, norm) -> None` raises
  with the failing field. `plan_n_goals(ppg, rpg, gpos, grev, remaining_s, s_goal_arm, n_arms, bootstrap_s,
  margin_s, setup_s) -> dict(n_goals, need, cap, capped)`.
- **Tests first:** a changed frozen key in the stage config raises; a 1-byte checkpoint change raises; a feature
  fingerprint mismatch raises; on SimRoom, an equal `tuning_episodes_sha256` passes, a changed `tuning.seed` fails
  the hash, and an injected overlap of tuning and evaluation episodes is refused with a non-zero stage exit
  (`test_eval_tuning_disjoint_raises`); `plan_n_goals` literal cases (support-bound, cap-bound, `ppg == 0`,
  cap < 20 → 0, and 400 positives with 60 reverse all in one of 20 goals gives `need` far above 20);
  `print-push-args` output contains `--pin world2-src=` and the upstream suffixes.
- **Commit:** `Eval: frozen blocked-motion profile, identity checks and the n_goals rule; S2 §6.1/§6.2 (S2-R5)`

### Task 9: decision CLI and ledger

- **Files:** `src/world2/eval/blocked_motion.py` (`decide`, `ledger`, `retire_patch`, subcommands `decide`,
  `ledger`, `print-retire-patch`),
  `docs/specs/S2-blocked-motion.md` (§6.6 support and pending-probe amendment, flagged for the owner; output path
  `out/s2/<slug>-v<N>-decision/blocked-decision.json`), `tests/test_blocked_decision.py` (new).
- **Interfaces:** `decide(result: dict, trace: dict, profile: BlockedProfile, astar_success: int) -> dict`, total
  (D12, finding 3), schema `world2.blocked-decision/1`: `config_sha256`, `inputs_sha256`, `probe`, `probe_ok`,
  `arms`, `paired`, `flags`, `limits`, `missing`, `exit`, `closed`, `retire_candidate`, `adr: "ADR-035"`. CLI:
  `python -m world2.eval.blocked_motion decide --pull <dir> --profile configs/validation/blocked-motion-eval.yaml
  --dest <new dir>`; it verifies `artifact_hashes.json` against the pulled files, reads the inputs from
  `eval_result.json`, recomputes the arm summaries and the probe from `trace.npz`, and fails if they differ from
  the remote values. `retire_patch(profile) -> dict` gives, from the frozen profile, every default-config key by
  which the candidate differs from `head` (`cem.blocked_weight`, `blocked_correction`, `posterior_margin` when the
  candidate is `posterior`, `backoff_speed` when `fix_d.fires`); `print-retire-patch --profile <path>` prints it
  (finding 2). `ledger` per §Budget: subcommands write a push row or a settlement row (parsing the pulled log) as a
  new file under `out/s2/ledger/` and print the table.
- **Tests first:** one literal case per D12 row (five); reverse support pending with pooled support measured and
  `cand` worse than `head` gives `open`/`null`; a missing required arm, a missing probe block and a `null` metric in
  a required arm each give `open`/`null` with the field named in `missing`; a hash mismatch gives `open`/`null`;
  `--dest` existing fails; `test_retire_patch_installs_candidate` (unchanged by retirement) applies the
  `print-retire-patch` output to an in-memory copy of the default config and asserts `default_policy_arm` returns
  the candidate, for `nohead` and `posterior`; `ledger`: a missing log line charges the reserve
  (`charged: reserve`), a retry adds to the running total, an over-budget push is refused.
- **Commit:** `Eval: blocked-decision CLI with closed true/false/null and the S2 ledger; S2 §6.6 (S2-R7)`

### Task 10: register entry, docs/03 row, evidence map (needs S1 merged)

- **Files:** `configs/gates.yaml` (`M4.blocked_motion`, D15), `docs/03-eval-plan.md` §2 row (same commit,
  `test_gates.py:658`), `configs/evidence/mipnerf360_room.yaml` (`stages` += `blocked_motion`; source
  `blocked_decision` with base `evidence`, path filled in C1), `tests/test_gates.py` (allow-list), 
  `tests/test_acceptance_s2.py` (new).
- **Tests first:** e2e through `build_report`: `closed: true` → pass, `false` → fail, `null` → pending, missing
  file → pending; garden is out of scope; the allow-list is exactly `{M4.blocked_auroc, M4.blocked_motion}`.
- **Commit:** `Eval: non-binding M4.blocked_motion register entry and its docs/03 row (S2-R7)`

### Task 11 (conditional on D9): fix C rollouts and push margin

Built only after R1, if D9 fires and the budget clause holds.
- **Files:** `src/world2/sim/rollout.py` (`reverse_press_prob`, `reverse_press_speed`), `configs/rollouts.yaml`
  (unchanged defaults), `src/world2/kaggle/cli.py` (`render_kernel(..., margin_s: int | None = None)`,
  `push(..., margin_s=None)`), `src/world2/cli.py` (`kaggle push --margin-s`), `tests/test_rollout_reverse_press.py`.
- **Tests first:** at defaults, rollouts are byte-identical to base (sha256 of `rollout.npz` for 2 SimRoom seeds);
  with `reverse_press_prob: 1.0` SimRoom shows non-zero reverse-blocked frames; `--margin-s` reaches the rendered
  `run.py`; omitting it keeps 1200.
- **Commit:** `Sim: reverse-press manoeuvre behind a zero-default key; Kaggle: optional push margin (S2-R9)`

## GPU runs (controller steps)

Before each push: `make kaggle-src`, note the new `world2-src` version N, render with `world2 kaggle render`, inspect
`kaggle/kernels/<slug>/kernel-metadata.json`, compute `--timeout` with `ledger`, push, and write the push row.
After each run: pull to a new directory with the guard `test ! -e <dest> && …` (finding 12), then write the
settlement row.

### R1: tuning (seed 0, 20 goals, arms head, nohead, posterior, costonly)

```
uv run world2 kaggle push --stage blocked_motion --scene mipnerf360_room --suffix -s2-tune \
  --upstream-suffix rollouts=-v6,jepa_features=-v6,jepa_train=-clean-20261109 \
  --pin world2-src=N --timeout 3600 -o mode=tune -o seed=0 -o n_goals=20 \
  -o 'arms=[head,nohead,posterior,costonly]'
DEST=out/s2/world2-blocked-motion-mipnerf360-room-s2-tune-v<N>/
test ! -e "$DEST" && uv run world2 kaggle output --stage blocked_motion --scene mipnerf360_room \
  --suffix -s2-tune --dest "$DEST"
```

- Arms run in priority order; `costonly` runs last and is the first lost to the budget (A10).
- Checks: `identity.checkpoint_sha256 == 1bbad21fd3a0a9dd9edd998cfcb088befb66555da37295b83bfe4c682ccf6306`; replay of
  the tuning episodes equals the audited goals; pairing passes; `fix_d.fires`; `fix_b` margin, precision, recall.
- Then (controller): choose the retire candidate (D12), read D9, compute `n_goals` with `plan_n_goals` (D13). If D9
  does not fire, fill and commit the profile with `frozen: true` now, immediately before R2, copying
  `tuning.seed`, `tuning.n_goals` and `tuning_episodes_sha256` from the R1 output, and record its sha256 in the
  commit message (S2-A5). If D9 fires, the profile is frozen after R3d instead (R-c).

### R3 (conditional, before R2): fix C

Only if D9 fires including its budget clause. Pushes, each with `--margin-s 300` and the timeouts of §Budget:
`rollouts -v7` (`-o reverse_prob=0.25 -o reverse_press_prob=<cfg>`), `jepa_features -v7`, `jepa_train -s2c`
(split rollout, seed 0), then `blocked_motion -s2-tune-c` with arm `head` and the probe. Each push's `--timeout` is
capped as in §Budget; each pull uses the guard of finding 12 with a new `<dest>`. The new checkpoint is selected
when its tuning probe meets the probe thresholds only (`probe_ok`, `probe.recall >= 0.80`,
`probe.precision >= 0.80`, `probe.by_class.reverse.recall >= 0.60`; D9). Then the profile is frozen, immediately
before R2: if selected, it names the new checkpoint sha256, `n_goals` and its inputs from R3d's tuning output,
with candidate `nohead`, arms `head` and `nohead`, and what R1 tuned that does not depend on the checkpoint
(fix D) kept (R-d, D12, D13);
if not, it is frozen from R1 as above (R-c). R2 also records the selected checkpoint's M4 predictor metrics (same
calls as `stages.py:923–1012`).

### R2: evaluation (seed 20261116, `n_goals` from the profile)

```
uv run python -m world2.eval.blocked_motion print-push-args --profile configs/validation/blocked-motion-eval.yaml
# prints, e.g.:
uv run world2 kaggle push --stage blocked_motion --scene mipnerf360_room --suffix -s2-eval \
  --upstream-suffix rollouts=-v6,jepa_features=-v6,jepa_train=-clean-20261109 \
  --pin world2-src=N --timeout <from ledger> -o mode=eval
DEST=out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v<N>/
test ! -e "$DEST" && uv run world2 kaggle output --stage blocked_motion --scene mipnerf360_room \
  --suffix -s2-eval --dest "$DEST"
uv run python -m world2.eval.blocked_motion decide \
  --pull out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v<N>/ \
  --profile configs/validation/blocked-motion-eval.yaml \
  --dest out/s2/world2-blocked-motion-mipnerf360-room-s2-eval-v<N>-decision/
```

No push if the cap in D13 is under 20; the exit is then `open` with `closed: null`.

### C1: closing (controller; needs S1 merged)

- Write ADR-035 as **proposed**: a controller decision under the owner's delegation of 2026-11-16, open to veto,
  with the numbers from `blocked-decision.json`, the ledger total, and (if retired with `probe_ok` false) the
  sentence that the head was retired on outcomes with its accuracy unmeasured. The decision file links it.
- Same commit: on `retire`, apply to `configs/jepa_plan_eval.yaml` every key printed by
  `uv run python -m world2.eval.blocked_motion print-retire-patch --profile configs/validation/blocked-motion-eval.yaml`
  (`cem.blocked_weight`, `blocked_correction`, `posterior_margin` if the candidate is `posterior`, `backoff_speed`
  if fix D fired; never typed), change `test_default_policy_is_head` to assert `== profile.retire_candidate`, and
  update the `docs/01` blocked-head text; on `keep` or `open`, no default change. Set the evidence-map path to the
  decision directory.
- `M4.blocked_motion` stays `binding: false`; existing M4 thresholds and recorded failures untouched.
- Run `uv run world2 acceptance --scene mipnerf360_room`, `uv run world2 docs-sync`, then `make check`.
- Commit: `Eval: close S2 with ADR-035 (proposed) and the blocked-decision evidence`.
- INT-1 (controller item, on the merged branch): time `make check` three times; if the median exceeds 120 s, a tier
  split by the `slow` marker goes in with its own ADR. Until then S2 claims no CPU-time criterion. Each task runs
  its tests with `--durations=10` and marks tests of 3 s or more `slow`; the marker alone excludes nothing today
  (`pyproject.toml:73`, `addopts = "-q -m 'not gpu' --timeout=600"`).
- Owner items: accept or veto ADR-035; CI on both Python versions (needs a push; not claimed).

## Acceptance map

| ID | Where | Checked by |
|---|---|---|
| S2-R1 | Task 2 | `test_probe_labels_match_grid` |
| S2-R2 | Task 2 | `test_probe_metrics_literal`, `probe.by_class`, `ci95` |
| S2-R3 | Tasks 3, 7; R1, R2 | `test_arm_keys_strict`, `metrics.json.arms` |
| S2-R4 | Task 8; R2 | `test_eval_tuning_disjoint_raises` |
| S2-R5 | Task 8; freeze before R2 | `test_frozen_key_override_raises`, `config_sha256` |
| S2-R6 | Tasks 2, 3 | `test_probe_does_not_change_head_arm` |
| S2-R7 | Tasks 3, 9, 10 | `test_decide_*`, `test_default_policy_is_head`, `blocked-decision.json` |
| S2-R8 | Task 5; R1 | `test_choose_margin_literal`, `fix_b` |
| S2-R9 | Task 11, R3 (conditional) | `head` arm on `-s2-tune-c` |
| S2-R10 | not in this plan (A13) | open point 6 |
| S2-A1 | Task 2 | `test_probe_metrics_literal`, `test_probe_p_unrounded` |
| S2-A2 | Tasks 2, 3 | `test_probe_does_not_change_head_arm` |
| S2-A3 | Task 2 | `test_probe_labels_match_grid`, `test_wall_blocked_free_not` |
| S2-A4 | Tasks 3, 8, 9 | unequal episodes, missing trace, changed frozen key all raise |
| S2-A5 | freeze before R2, R2 | profile commit sha256 == `blocked-decision.json.config_sha256` |
| S2-A6 | Tasks 2, 9; R2 | `probe.status`, `probe.shortfall` |
| S2-A7 | Tasks 7, 9; R2 | `artifact_hashes.json` check, `eval_result.json` recompute |
| S2-A8 | C1 | ADR-035 (proposed), config/docs diff, acceptance report |
| S2-A9 | ledger, C1 | ledger total wall h ≤ 4.0 (push and settlement rows) |

## Open points

1. Unit of the ceiling: wall vs allocated hours (B1). In allocated hours fix C never fits and R1 + R2 use ≈ 3.7.
2. Fix C fits the R-a budget clause on today's estimates (2.97 h needed, 3.14 h left after R1); the last run may be
   cut short and end `open` (§Budget).
3. Probe support: SimRoom gave 0 majority positives in 5,320 pairs; the room head trace has ≈ 5 over 20 goals. The
   probe may stay pending and the paired retire path decide (D11, D12).
4. Back-off on simulator truth under FR-C5 (A5).
5. When `M4.blocked_motion` becomes binding (A6); the gate reads step closure (`closed`), not head quality.
6. S2-R10 (garden) is outside this plan (A13).
7. Validation frames from mp4 vs live renders in the planner (F16), a stated limit of the fix-B margin.
