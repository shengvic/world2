# S2 — Blocked motion and the scene-reliability exit (roadmap step 2)

- **Status:** proposed 2026-11-13 (ADR-021); release v1.0 (ADR-022); built and measured 2026-11-18; blocked motion ended on the exit `open` (ADR-035, proposed): step 2 stays open; for v1.0 the owner accepted a documented FR-C5 exception on 2026-12-16, kept the default and set the GPU ceiling in session wall hours (ADR-054), which accepts neither this spec nor ADR-035; thresholds tagged `[estimate]` and the §6.6 amendment await the owner
- **Last updated:** 2026-12-16 (Status and S2-A9: ADR-054); 2026-12-11 (§6.3: `planning_success` takes the `backoff_speed` and `blocked_correction` defaults, and `backoff_coverage` the `backoff_speed` default, from `STAGE_POLICY_DEFAULTS`); 2026-12-10 (§6.3: `planning_success` takes the `yaw_noise` default from `STAGE_POLICY_DEFAULTS`; §6.6: `decide` holds each arm to the pull's episode list and, with two or more complete arms, requires the stage's `pairing: ok`); 2026-11-18
- **Related:** `docs/05-prd.md` (FR-C3, FR-C5, FR-C6, FR-A5), `docs/runbooks/scene-reliability.md` (evidence), `docs/superpowers/plans/2026-11-12-scene-reliability.md`, `memory/DECISIONS.md` (ADR-013, ADR-014, ADR-035), `docs/03-eval-plan.md` §4.5.1 (S2 results), `src/world2/eval/planning_eval.py`, `src/world2/eval/reliability.py`, `src/world2/jepa/planner.py`, `configs/jepa_plan_eval.yaml`, `configs/rollouts.yaml`

## 1. Intent

Step 2 has three parts. Two are measured and closed (§2). The third, the blocked-step head
(ADR-013), scores 0.96 AUROC offline and fails in closed loop: AUROC 0.237 and recall 0 of 5.

This spec does not assume the head must be made to work. It asks a narrower question: **does the
product need a learned blocked-motion detector, and if so, does this one work when measured
fairly?** It fixes a fair measurement, a short list of cheap fixes, a budget and a rule for
stopping, so that step 2 ends with a decision either way.

## 2. Where things stand

**Closed parts of step 2** (no further work; numbers from the reliability runbook):

| Part | Result | Decision |
|---|---|---|
| Masked naming | Garden spot check 3/7 → 5/5 right, but coverage 9/10 → 6/10; room loses correct labels (24 → 19 names) | Defaults stay. Name precision becomes PRD FR-A5 (P1, v1.1). |
| Room re-localisation | 20/20 vs 19/20 goals; drift 0.107 vs 0.247 m; blocked moves 14 vs 79; +12.87 s per episode | Kept on. |
| Garden re-localisation | 20/20 vs 19/20; drift 0.067 vs 0.162 m; blocked moves 4 vs 40; +23.60 s per episode | Kept on. Legacy window-split weights, **no blocked head**. |

**The open part.** How the head is used today (`planning_eval.py`, `planner.py`):

1. **Before acting**, as a planner cost: `blocked_weight` (2.0) × the mean predicted probability
   over the candidate sequence. The planner also has a geometric cost from the occupancy grid
   (`collision_weight` 4.0).
2. **After acting**, to correct dead reckoning: if the probability for the executed action exceeds
   `blocked_threshold` (0.5), only the rotation is integrated. This decision uses the context and
   the action alone, although the next camera frame is available by then.

Truth comes from the simulator: a move is blocked when the occupancy grid refuses it
(`rollout.py`, `planning_eval.py`).

What the audit found on room, 20 goals, 278 executed steps:

- 5 majority-blocked steps (9 with any blocked sub-step). Every one scored between 8.8e-14 and
  2.1e-6. No threshold between 0.05 and 0.5 catches any.
- 3 of the 5 misses are reverse actions (35 of 37 without re-localisation). Reverse is about 3.5 %
  of training frames (`reverse_prob: 0.1`). Measured since: 1.25 % on the 1,000-rollout throughput run
  (S2 plan, finding F7) `[verify]`; the room's v6 rollouts give 1.23 % (`docs/results/mipnerf360_room.json`,
  `stages.rollouts.actions.reverse_frac` 0.012333; `docs/03` gives 3.5 % for v5). The scripted back-off
  (`backoff_speed: -0.5`, taken after 3 blocked steps) issues exactly this kind of action.
- Planning still succeeds on 20/20 goals, and garden reaches 20/20 with no head at all.

**Outcome (2026-11-18).** Two runs of the stage `blocked_motion` on the room: tuning (20 goals, four arms) and
evaluation (80 goals, frozen profile). On the evaluation goals `head` reached 79 of 80 (drift 0.0831 m) and `nohead`
78 of 80 (0.0782 m), against 73 for executed A*; the paired success difference is −1 (95 % interval −4 to 2). In
closed loop the head is a poor detector of blocked moves: pooled precision 0.0851 and recall 0.2741 on 883
positives from 15 goals, and on reverse actions it flags none (recall 0.0, precision undefined). The exit is
`open` with `closed: null`: not kept, not retired (ADR-035, proposed; `docs/03` §4.5.1). No default changed.

## 3. Why the current measurement cannot settle the question

- **Selection.** The planner avoids actions the head scores as blocked. So the blocked actions
  that do get executed are, by construction, mostly the ones the head missed. Recall measured on
  executed actions is biased toward zero for any head the planner listens to.
- **Sample size.** With 0 of 5, the 95 % upper bound on recall is about 52 %. Five positives
  cannot separate a broken head from a mediocre one.
- **Mixed causes.** Back-off actions are scripted, not planned, and lie at the edge of the
  training distribution. Their misses say something about coverage, not about the head in general.
- **Reuse.** The 20 audited episodes have been inspected step by step. Any threshold or fix chosen
  now is tuned on them; they can no longer serve as the test.

## 4. Goals, non-goals, anti-goals

**Goals**

- A measurement of the head that is free of selection and has enough positives.
- A measurement of what the head is worth to the product: success, drift, blocked moves.
- A decision, by ADR, to keep the head with thresholds it meets, or to retire it from planning.
- Step 2 exits within a fixed budget.

**Non-goals**

- A new predictor architecture, or a second scene's retraining (garden stays legacy; FR-C6 is P1 in v1.1).
- Improving name precision (FR-A5 is P1 in v1.1 and outside this step).
- Removing re-localisation. It stays on in every arm that reports product numbers.

**Anti-goals**

- Tuning anything on evaluation episodes.
- Changing planner decisions as a side effect of instrumentation (the plan of 2026-11-12 forbids it).
- Reporting rounded probabilities. Rounding to three decimals turned 0.237 into 0.465.

## 5. Requirements

All rows belong to release v1.0 (PRD §7). P2 rows are not scheduled in any release; S2-R10 would
serve FR-C6 (v1.1) if it is taken up.

| ID | Requirement | Pri | PRD |
|---|---|---|---|
| S2-R1 | A counterfactual probe: at each visited state, score a fixed panel of actions with the head and label each with simulator truth (§6.1). | P0 | FR-C5 |
| S2-R2 | Probe metrics with confidence intervals, split by action class (forward, turn, reverse). | P0 | FR-C5 |
| S2-R3 | Outcome arms on paired goals: head on, head off, and each candidate fix (§6.3). | P0 | FR-C3, FR-C5 |
| S2-R4 | Four disjoint sets: training rollouts, validation rollouts, tuning episodes, evaluation episodes (§6.2). | P0 | FR-D3 |
| S2-R5 | Settings are frozen and hashed before the evaluation run starts. | P0 | FR-D3 |
| S2-R6 | Instrumentation leaves the head-on arm's decisions unchanged. | P0 | — |
| S2-R7 | A decision report that the acceptance report (S1) reads. | P0 | FR-D1 |
| S2-R8 | A posterior moved-or-stayed check for dead reckoning (§6.4, fix B). | P1 | FR-C5 |
| S2-R9 | One retraining attempt with better reverse and pressing coverage (§6.4, fix C). | P1 | FR-C5 |
| S2-R10 | The same probe and arms on garden. | P2 | FR-C6 |

## 6. Design

### 6.1 Counterfactual probe

At every planning step of a closed-loop episode, in addition to what the planner does:

- Take a fixed panel of K actions in the planner's normalised action space. K = 14 `[estimate]`:
  forward at three speeds (v 0.33, 0.67, 1.0) × straight / left / right (w 0, ±0.5), turn in place
  left and right (w ±1), and reverse at the back-off speed (v −0.5) × straight / left / right. The
  panel is configuration (`probe.actions` in `configs/blocked_motion.yaml`), recorded in the trace.
  Amended 2026-11-17 from the proposed K = 12 by plan ruling D4 (9 forward + 2 turn + 3 reverse).
- **Score** each action with the head from the current context, through
  `planner.probe_first_step`, which equals the first-step probability of
  `planner.evaluate_sequence` (the predictor is block-causal). One batched call; no rendering.
- **Label** each action with truth: from the true pose, integrate the same number of sub-steps the
  executor would (`DiffDriveController.integrate`, `grid.is_free`), and record the fraction
  refused. Keep both existing definitions: majority-blocked (> 0.5) and any-blocked (> 0).
- Truth is used for labels only. Nothing from the probe reaches the planner or the pose estimate.

Trace additions per step: `probe_p` (K, unrounded), `probe_blocked_frac` (K), the panel once per
episode. `eval.reliability` gains `probe_metrics(trace)`:

- AUROC, average precision, and recall and precision at the operating threshold;
- the same per action class;
- 95 % intervals by bootstrap over episodes;
- the number of positives. Fewer than 200 positives `[estimate]` in the evaluation set makes the
  result `pending`, not a verdict.

Expected size: 20 goals × up to 40 steps × 14 actions ≈ 11,200 labelled pairs per arm.
Amended 2026-11-17 by plan D13: the evaluation `n_goals` is not fixed at 20. From the tuning run's trace
(evaluation arms only) `freeze` measures the probe positives per goal `ppg`, the reverse positives per goal `rpg`,
and the shares of goals with any positive `gpos` and with any reverse positive `grev`, and sets
`need = max(200/ppg, 30/rpg, 10/gpos, 5/grev)` and `n_goals = 20·⌈1.25·need/20⌉`, capped at
`cap = 20·⌊(remaining_s − bootstrap_s − margin_s − setup_s) / (s_goal_arm · n_arms) / 20⌋`, where
`remaining_s` is the eval launch's push timeout, `bootstrap_s` = the tuning run's push timeout minus its
`budget_timeout_s`, `margin_s` is the stage's Kaggle margin (`configs/kaggle/blocked_motion.yaml`), `setup_s` comes
from the tuning run's timing and `s_goal_arm` is its slowest evaluation arm's mean seconds per goal. A cap under 20
gives `n_goals` 0 and `freeze` refuses. `need` is written as `null` when a denominator is 0. Every input and result
is kept in the `plan` block of the profile `configs/validation/blocked-motion-eval.yaml`. The existing
executed-action metrics stay in the report, labelled "selection-biased; diagnostic only".

### 6.2 Data hygiene

| Set | Content | Used for |
|---|---|---|
| Training rollouts | 270 (existing split) | fitting the predictor and heads |
| Validation rollouts | 30 (existing split) | offline metrics, calibrating fix B |
| Tuning episodes | the 20 audited goals (already inspected), plus any others on the tuning seed | choosing thresholds, margins, the panel |
| Evaluation episodes | `n_goals` goals (the D13 rule, §6.1) on a fresh seed, never run before the frozen launch | the reported numbers and the decision |

Before the evaluation launch, the full configuration (thresholds, margins, panel, arm list,
checkpoint identity, seed) is written to the package manifest with its hash, as the reliability
package does today. A report whose configuration hash differs from the frozen one is `pending`.
Amended 2026-11-17 by plan D10: the frozen configuration is the profile
`configs/validation/blocked-motion-eval.yaml` (schema `world2.blocked_profile/1`, written by
`python -m world2.eval.blocked_motion freeze`). The eval-mode manifest records `config_sha256`, the sha256 of the
profile's raw bytes, and `resolved_config_sha256`, the hash of the canonical JSON of the effective configuration
(the profile's config with the launched `budget_s`). Only `mode` and `budget_s` may be launched; eval mode
regenerates the tuning episodes, checks their hash and that the evaluation episodes are disjoint from them, and
checks the checkpoint identity, all before it writes the trace.
Amended 2026-11-18 (S2 final review M1): beside its `config` block (the launched configuration, kept as it was),
the eval-mode `manifest.json` has a `profile` block naming the values that ran: the profile's `path` and
`sha256`, `seed`, `n_goals`, `arms`, `retire_candidate`, `posterior_margin`, `backoff_speed` and the resolved
`config`. Tune mode writes no `profile` block.

`freeze` (run on the developer's machine, not in the kernel) checks, in this order: (1) the pulled
`tuning_episodes.json` hashes (sha256 of its bytes) to `tuning_episodes_sha256` of `eval_result.json`, a missing file
being the same refusal; (2) the tuning episodes redrawn from `grid.npz` equal the pulled ones by value: same count,
`null` only against `null`, `goal`, `start`, `goal_xy` and `path` exactly, `heading` and `yaw0` within an absolute
`1e-12` rad (`REDRAW_ATOL`, a numerical-equality tolerance, not a gate threshold); a mismatch names the first episode
index and field; (3) the evaluation episodes are disjoint from them. The profile records the kernel's
`tuning_episodes_sha256`. The canonical episode hash is taken over `repr`-exact floats, so it is bound to the platform
that drew the episodes (`np.arctan2` differs in the last bit between macOS and Linux): the eval stage's check is
byte-exact and must run on the platform of the tuning run (Kaggle), while `freeze` compares values.

Amended 2026-11-17 (S2 F2): the evaluation episodes are the evaluation seed's (20261116) draw in which a candidate
pair that repeats a tuning `(start, goal)` is rejected inside the sampler (`planning_eval.sample_episodes(exclude=...)`
with the keys of the tuning episodes; the rejected pair uses up one of the goal's 50 tries and is logged). The reason
is that start and goal are cell centres of the occupancy grid, so two seeds can draw the same pair: on the room, episode
1 of the plain draw of seed 20261116 repeats tuning episode 10. A plain redraw of that seed without the exclusion
therefore gives other episodes from the first rejected pair on; the episodes of a run are the ones written to
`evaluation_episodes.json`. The stage draws the list once and every arm runs exactly that list
(`plan_protocol(..., episodes=...)`); `freeze` draws it the same way before its disjointness check;
`check_disjoint` (S2-R4) remains and a breach still raises, in `freeze` and in the kernel (non-zero exit).

### 6.3 Outcome arms

All arms use the same goals, starts and initial yaw (the paired check in `eval.reliability`
already enforces this), with re-localisation on. Added through the existing `protocol_ablations`
mechanism:

| Arm | Planner cost | Dead-reckoning correction |
|---|---|---|
| `head` (today) | head + grid | head, before the fact |
| `nohead` | grid only (`blocked_weight: 0`) | none; re-localisation corrects |
| `costonly` | head + grid | none |
| `posterior` (fix B) | grid only | moved-or-stayed check on the observed frame |

Reported per arm: success of `n_goals` (20 on tuning, the profile's value on evaluation), final position error,
drift, blocked moves per episode, steps, seconds per episode, and executed A* on the same goals.

Each arm is two settings: `cem.blocked_weight` (the planner cost) and the protocol key
`blocked_correction` (`head` | `none` | `posterior`, the dead-reckoning correction), top-level in
`configs/jepa_plan_eval.yaml` with default `head`, so existing protocols give identical results.
`world2.eval.blocked_motion` holds the arms (`ARMS`; `head` 2.0/`head`, `nohead` 0/`none`, `posterior`
0/`posterior`, `costonly` 2.0/`none`), `build_arm` (unknown keys raise), `check_pairing` (equal goals,
starts, goal poses and initial yaw, else it raises) and `default_policy_arm` (which arm the committed
config runs, from the stage's own policy settings: `stages.stage_policy`, whose defaults `STAGE_POLICY_DEFAULTS` are the
one copy of `blocked_correction` `head`, `backoff_speed` -0.5 and `yaw_noise` 0.8; `planning_success` called without
`yaw_noise` (since 2026-12-10), `backoff_speed` or `blocked_correction` (since 2026-12-11) and
`blocked_motion.backoff_coverage` called without `backoff_speed` take them from there too, and the package holds no
other literal copy beside each arm's own `blocked_correction` in `ARMS`). In `jepa_plan_eval` the key applies to the
headline and every ablation. `plan_protocol` takes the correction only from its `correction` argument and the back-off
speed only from the stage config; a protocol holding `blocked_correction` or `backoff_speed` with another value raises
before any episode runs. Under `blocked_correction: posterior` the top-level `posterior_margin` (default `null`) is
required: a protocol without one raises, and a protocol holding another `posterior_margin` raises like the other keys.

The arms run in the stage `blocked_motion` (`stages.stage_blocked_motion`, config `configs/blocked_motion.yaml`,
kernel `configs/kaggle/blocked_motion.yaml`: T4, upstream proxy, rollouts, jepa_features and jepa_train). Its key
`mode` is `tune` (tuning episodes) or `eval` (evaluation episodes): in `eval` every setting comes from the frozen
profile (§6.2), a launch that overrides any key of the committed stage config but `mode` and `budget_s` raises, and
an evaluation episode that repeats a tuning `(start, goal)` is refused (`check_disjoint`). The planner keys equal
those of `configs/jepa_plan_eval.yaml` (a test keeps them equal). In `tune`, fix D runs first and sets the back-off
speed of every arm, and fix B calibrates the `posterior` margin on the predictor's validation rollouts (without a
margin that arm is skipped `no_margin`); in `eval` both are the profile's values and neither is re-run. Then the
arms run in priority order (`head`, `nohead`, `posterior`, `costonly`) on one episode list. Outputs under
`artifacts/blocked_motion/<scene>/`, written in this order: `trace.npz` (numbers only), `grid.npz`,
`tuning_episodes.json` (the canonical episode list), `eval_result.json` (schema `world2.blocked-eval-result/1`:
per-arm policy, completeness and summary, pairing, probe, the D13 inputs, fix B, fix D, upstream identity,
`tuning_episodes_sha256`, `config_sha256` taken before fix D, retire candidate), then
`artifact_hashes.json`, the SHA-256 of every other output file except `metrics.json` and `manifest.json`. Hashed
outputs hold no timestamps: `trace.npz` is written with a fixed member date. Budget rule: the stop check runs
before each arm and each episode, and stops on the runner's time budget or on `budget_s` (seconds from the
stage start, `null` for none). An arm cut short is `complete: false`; only complete arms enter pairing, the probe
and the retire candidate, and the manifest reads `partial`.

### 6.4 Candidate fixes, cheapest first

- **A. Retire (no training).** The `nohead` arm. Garden already runs this way.
- **B. Posterior check (no training).** After an action, the next frame is known. Compare its
  latent with two predictions from the same context: the predictor's output for the commanded
  action, and its output for "rotation only". If the observation is closer to "rotation only" by a
  margin, treat the step as blocked. The margin is calibrated on validation rollouts, which carry
  per-frame blocked labels. This replaces use 2 of the head with evidence instead of a forecast.
  As built (`planner.posterior_check`): one batched predictor pass over the commanded action and its
  rotation-only twin `(0, a_yaw)` from the step's context; each distance is the mean square over
  tokens and channels against the observed next latent (the post-step context's last latent), and the
  step stayed when `d_cmd − d_rot > posterior_margin`. The planner records `posterior_trace`
  (`posterior_stayed`, `d_cmd`, `d_rot` per executed step) and encodes the context after every step,
  so an episode makes 2 + S encoder calls instead of 1 + S. Calibration is causal on the validation
  rollouts (`blocked_motion.calibrate_posterior`): step s uses the planner's rolling window before and
  after the tubelet, the tubelet-mean action and the label "more than half the tubelet's frames
  blocked"; the cached `jepa_features` latents come from whole clips, not that window, so they serve
  only diagnostics (`calibrate_posterior_cached`). Calibration costs encoder passes, about one per
  scored step; `choose_margin` takes the margin with the best F1 (ties to the smaller margin).
  Without a pose head the check still runs and is recorded in `posterior_trace`, but it never corrects:
  the correction rewrites the pose head's step, and without one the dead-reckoning step is the commanded
  kinematics.
- **C. Coverage and one retrain.** Raise reverse and pressing coverage in `configs/rollouts.yaml`
  (for example `reverse_prob` 0.1 → 0.25 and pressing segments that end in a reverse at the
  back-off speed `[estimate]`), regenerate rollouts, features and the predictor once. Cost of one
  attempt, from the measured chain: rollouts 0.24 + features 0.09 + training 1.15 + evaluation
  0.30 ≈ 1.8 GPU-hours. The rollouts stage measured 1,118 s ≈ 0.31 h on the room's v6 rollouts
  (`docs/results/mipnerf360_room.json`, `stages.rollouts.seconds`).
- **D. Keep the back-off inside the training range (no training).** Check `backoff_speed: -0.5`
  against the distribution of reverse actions in the training rollouts `[verify]`. If it lies
  outside, change the manoeuvre to one the predictor has seen. This is tried on tuning episodes
  with fix A or B, not as a separate arm.
  Amended 2026-11-17 by plan D7 (`blocked_motion.backoff_coverage`, `fix_d` in `configs/blocked_motion.yaml`): a
  training reverse frame is near the back-off speed when `|v − backoff_speed| ≤ 0.05`; fix D fires when fewer
  than 1 % `[estimate]` of the reverse frames are near, and the back-off speed becomes minus the 90th
  percentile of `|v|` of the reverse frames, rounded to 0.01. The distribution claim stays `[verify]`.

### 6.5 Budget and stop rule

| Run | GPU-h `[estimate]` |
|---|---|
| Tuning episodes: probe + arms `head`, `nohead`, `posterior` | 1.0 |
| Evaluation episodes: probe + the arms still in play | 1.0 |
| Fix C: one retrain and its evaluation, only if the rule below calls for it | 2.0 |
| **Ceiling** | **4.0** |

Stop rule:

1. Run A, B and D first. They need no training.
2. Attempt C **only if** the probe on tuning episodes shows the head is useful somewhere (forward
   recall ≥ 0.6 `[estimate]`) and its failure is concentrated in reverse or pressing actions. If
   the head is poor across classes, go straight to the decision.
3. At most one retrain. At the ceiling, decide with the evidence in hand.

### 6.6 Decision rule (step exit)

On evaluation episodes, with the frozen configuration:

- **Keep the head** if all hold: probe recall ≥ 0.80 at precision ≥ 0.80 on majority-blocked
  labels `[estimate]`; reverse-class recall ≥ 0.60 `[estimate]`; and the `head` arm is no worse
  than `nohead` (success not lower, drift not higher by more than 0.02 m `[estimate]`). The ADR
  then makes these thresholds a binding gate, `M4.blocked_motion`.
- **Retire the head** otherwise. The ADR sets `blocked_weight: 0` and removes the before-the-fact
  correction from the default protocol; adopts fix B if it beat `nohead`; keeps the head's
  training and offline AUROC as a logged value; and states that FR-C5 is carried by the grid cost
  and re-localisation. Condition: the chosen arm reaches success ≥ 90 % and ≥ executed A*, and
  drift ≤ 0.15 m `[estimate]`.
- **Neither arm meets its condition:** step 2 stays open, and that is reported plainly. Steps 3
  and 5 do not depend on it; step 4 inherits the limit.

Output: `out/reliability/<scene>/blocked-decision.json` (schema `world2.blocked-decision/1`:
frozen configuration hash, probe metrics, arm table, which rule fired, ADR ID). S1's register
reads it for `M4.blocked_motion`.

Amended 2026-11-17 (Task 9, plan D11/D12), awaiting the owner. `python -m world2.eval.blocked_motion decide`
applies the rule above to a pulled, hash-checked evaluation output, after recomputing the arm table and the
probe from `trace.npz` (integers and statuses exactly, floats to 1e-9):

- The pooled probe (`probe.status`) is `measured` only when the probe support minima of the frozen profile
  (`support_minima`: probe positives and goals with a positive) are met and each of its point metrics (AUROC,
  average precision, recall, precision) is defined; otherwise it is `pending`, with the shortfall named.
- The reverse class (`probe.by_class.reverse.status`) is `measured` only when the reverse support minima
  (reverse positives and goals with one) are met and each of its point metrics is defined; otherwise it is
  `pending`, with the shortfall named.
- **Keep** needs both statuses `measured`, besides the conditions above; the probe metrics are read only then.
- **Retire** needs, besides the condition above for the profile's `retire_candidate`, the paired condition:
  the candidate's success is not lower than `head`'s and its drift not higher by more than 0.02 m. The record
  also carries the paired differences candidate − `head` with goal-cluster bootstrap intervals (2000
  replicates, seed 0); the intervals raise flags and never change the exit.
- A pending probe that is not retired leaves the step open, and an input that is missing, mismatched or not
  verified leaves it open as well.
- `closed` is `true` when the head is kept or retired, `false` when the step stays open with both statuses
  `measured`, and `null` when it stays open because either status is `pending` or an input is missing.

Corrected 2026-11-18 (S2 final review I1): the first two bullets state the rule as built. The earlier wording named
only the support minima; the rule did not change, and the code that applied it (`reliability.probe_metrics`,
`decide`) was committed before the evaluation run. On the evaluation pull the reverse class meets its support but
its precision is undefined (the head flagged no reverse step), so it reads `pending` and the exit is `open` with
`closed: null`. Whether an undefined precision at met support should read `measured` is an open question of
ADR-035, left to the owner.

The output path is `out/s2/<kernel slug>-v<N>-decision/blocked-decision.json`, replacing
`out/reliability/<scene>/blocked-decision.json`; the file holds no absolute path. `print-retire-patch` prints,
as one JSON object with sorted keys, the `jepa_plan_eval` keys that make the candidate the default policy, and
`ledger push | settle | show` keeps the GPU ledger against the ceiling of §6.5 (S2-A9).

Amended 2026-11-18 (S2 final review [226], [227], [229], [230]; the schema stays `world2.blocked-decision/1`, and
the recorded decision file is unchanged by these points):

- `flags` names the limits whose interval lies on the wrong side: `probe_recall_min`, `probe_precision_min`,
  `reverse_recall_min`, `paired_success_diff_min` and `paired_drift_slack_m` (the paired drift interval's upper
  bound over 0.02 m; the limit itself keeps its key `drift_slack_m` under `limits`, which the keep test reads
  too). Flags are informative only.
- When an input holds a value JSON cannot carry, the decision drops the copied probe block (`probe: null`, `probe`
  in `missing`), the exit is `open` with `closed: null`, and `rule` takes its null form: `complete_all: false`,
  `keep`, `retire_ok`, `paired_ok` and `retire` null, `blockers` as found.
- `ledger settle --version <n>` is refused when the push being settled named another version; a push without a
  version gets it from the settle, which records both (`version`, `push_version`). Each `ledger show` row carries
  its whole charged seconds (`charged_s`), and `ledger push` checks the budget on them. Rows written before this
  amendment are read as they are.

Corrected 2026-12-10 (S2 ledger ruling [336], the follow-up of [93]): rows rebuilt from `trace.npz` carry a goal id
and no episode keys, so `decide` also reads the episode list the run drew from the pull. The stage runs every arm
on one list: `tuning_episodes.json` in tune mode, `evaluation_episodes.json` in eval mode. Problems are written
into `missing` like the others, and each leaves the exit `open` with `closed: null`:

- `file:<name>` when the list is missing or is not a list of episodes (null for a goal without one);
- `mismatch:<mode>_episodes_sha256` when `eval_result.json` hashed other bytes;
- `mismatch:episodes.<arm>` when an arm's goals are not the list's goals in order (a goal without an episode is
  skipped; an incomplete arm must have run a prefix);
- `mismatch:pairing` when two or more arms are complete and `eval_result.json` does not read `pairing: ok`, the
  verdict of the stage's `check_pairing`. The stage writes the field on every run (`not_checked` below two complete
  arms, where nothing is paired and `decide` does not read it), so a missing field is refused too.

The list is not hashed into `inputs_sha256`, which still names `artifact_hashes.json`, `eval_result.json` and
`trace.npz`, so the recorded decision is unchanged (`decide` on the evaluation pull gives the same bytes; that pull
reads `pairing: ok` over its two complete arms). What `decide` binds is each arm's goal ids and their order, and,
with two or more complete arms, the stage's pairing verdict. `trace.npz` holds no start, goal pose or initial yaw,
so `decide` does not compare positions itself: two arms that ran other positions under the same goal ids are caught
only by the stage's `check_pairing`, whose verdict `decide` reads. That limit of [336] stays open.

## 7. Acceptance criteria

- [ ] **S2-A1** CPU test: on a literal trace with known probabilities and labels, `probe_metrics`
      returns the hand-computed AUROC, recall and precision; a sub-0.0005 probability survives
      serialisation unrounded.
- [ ] **S2-A2** CPU test: with the probe on, the `head` arm's executed actions, poses and outcome
      on SimRoom are identical to a run with the probe off (same seed).
- [ ] **S2-A3** CPU test: probe labels on SimRoom equal an independent recomputation from the
      occupancy grid; an action into a wall is labelled blocked, the same action in free space is not.
- [ ] **S2-A4** CPU test: unequal goal sets between arms, a missing probe trace, or a changed
      frozen configuration fail explicitly.
- [ ] **S2-A5** The evaluation run was launched after the configuration hash was recorded; the
      report shows the same hash.
- [ ] **S2-A6** The evaluation probe has ≥ 200 positives `[estimate]`, or the report says `pending`
      and names the shortfall.
- [ ] **S2-A7** Remote outputs were downloaded, matched to their recorded identity and recomputed
      locally before any number was written to `docs/03`.
- [ ] **S2-A8** An ADR records the decision of §6.6 with the numbers; `configs/jepa_plan_eval.yaml`,
      `docs/01` and `docs/03` match it; the acceptance report shows `M4.blocked_motion` as pass,
      or the head as retired with the outcome numbers of the chosen arm.
- [ ] **S2-A9** GPU-hours used are recorded and do not exceed the ceiling.

### 7.1 Build state per criterion (2026-11-18)

The checkboxes above are the owner's to tick.

| Criterion | State | Evidence |
|---|---|---|
| S2-A1 | met | `tests/test_blocked_probe.py::test_literal_trace_metrics`, `tests/test_blocked_probe.py::test_unrounded_probability_survives_json` (green in `make check`, 2026-11-18) |
| S2-A2 | met | `tests/test_blocked_probe.py::test_head_arm_probe_on_equals_probe_off`, `tests/test_blocked_probe.py::test_probe_does_not_change_the_run` (green in `make check`) |
| S2-A3 | met | `tests/test_blocked_probe.py::test_labels_equal_independent_loop`, `tests/test_blocked_probe.py::test_forward_into_wall_is_blocked_and_open_floor_is_not` (green in `make check`) |
| S2-A4 | met | unequal goal sets: `tests/test_blocked_probe.py::test_check_pairing_accepts_equal_and_rejects_unequal_episodes`; missing probe: `tests/test_blocked_decision.py::test_missing_probe_block_is_open_null`; changed frozen configuration: `tests/test_blocked_decision.py::test_astar_none_identity_and_config_hash`, `tests/test_blocked_motion_stage.py::test_eval_mode_override_raises`, `tests/test_blocked_motion_stage.py::test_unfrozen_profile_raises_before_any_input` (green in `make check`) |
| S2-A5 | met | `configs/validation/blocked-motion-eval.yaml` sha256 `96477dd2423b2d05b6022ef314bbe0c60ce8ad3fbfa3008167963b5c99c73e3d` (`shasum -a 256`) equals `config_sha256` in `eval_result.json` and in `blocked-decision.json`; the profile was committed in `6ff5cc5` (2026-11-17 15:04 UTC) before the eval push (ledger, 15:09:48 UTC) |
| S2-A6 | met | `probe.status` `measured`: 883 positives (minimum 200 `[estimate]`) from 15 goals (minimum 10); the reverse class meets its support (237 from 9 goals; minima 30 and 5) and reads `pending` with the shortfall named (precision undefined); turn reads `pending` (0 of 30 positives, 0 of 5 goals) |
| S2-A7 | met | `decide` checked the pull against `artifact_hashes.json` and recomputed the arm table and the probe from `trace.npz`; the decision file's `inputs_sha256` names `artifact_hashes.json`, `eval_result.json` and `trace.npz`; a re-run of `decide` on the same pull gives an equal file |
| S2-A8 | met in part | ADR-035 records the decision with its numbers; `configs/jepa_plan_eval.yaml` (unchanged: `blocked_correction: head`, `cem.blocked_weight: 2.0`), `docs/01` and `docs/03` match it. The acceptance report shows `M4.blocked_motion` as `pending` (logged): neither a pass nor a retired head |
| S2-A9 | met (unit set to session wall hours by ADR-054) | Ledger (`out/s2/ledger/`): 2.2444 session wall hours (tuning 0.8217, evaluation 1.4228) against the 4.0 h ceiling; 4.4889 allocated GPU hours on two T4s, above 4.0. The owner set the unit on 2026-12-16 (ADR-054). A settled figure is the stage seconds of the log line `[run] stage exit code <rc> after <N>s` plus the 180 s start-up allowance |

- S2-R9 (fix C, one retraining attempt with better reverse and pressing coverage) was not run: its condition
  (forward recall ≥ 0.6, plan D9) did not hold on tuning (forward recall 0.2804).
- S2-R10 (the same probe and arms on garden, P2) is outside this plan and was not run.

## 8. Build order

1. Probe panel, trace fields and `probe_metrics`, with S2-A1 … S2-A3.
2. Arms `nohead` and `costonly`; pairing and failure checks (S2-A4).
3. Fix B offline on the 30 validation rollouts: calibrate the margin, report its precision and
   recall there. Causal calibration encodes the rollouts' frames, so it needs encoder passes (§6.4 B).
4. Fix D check against the training action distribution.
5. Package and run tuning episodes; choose thresholds; apply the stop rule for fix C.
6. Freeze, run evaluation episodes, download, verify, recompute.
7. ADR, config and docs; regenerate the acceptance report.

## 9. Risks and open questions

| Risk or question | Response |
|---|---|
| Too few blocked labels even in the probe (the robot rarely stands next to an obstacle) | The panel includes actions toward obstacles by design; S2-A6 makes a shortfall visible. If needed, add goals near walls on the tuning seed first. |
| The probe measures the head on states the planner chose | Stated as a limit. It removes selection over actions, not over states. |
| Fix B confuses "blocked" with "moved through a textureless area" | Calibrated and reported on validation rollouts before any closed-loop run. |
| Kaggle unreachable from the dev environment | Launch scripts are prepared to run from the owner's terminal, as on 2026-11-12. |
| 20 evaluation goals give coarse success numbers | Decisions use paired differences and the probe; success alone never decides. |
| **Owner:** are the thresholds in §6.6 and the 4 GPU-hour ceiling acceptable? | Used as written unless changed before the freeze. The decision of 2026-11-18 used the thresholds as written; ADR-035 lists the owner's open choices. |
| **Owner:** the §6.6 amendment of 2026-11-17 (support minima make the probe pending; retirement also needs the paired condition; a pending probe that is not retired leaves the step open with `closed: null`; output under `out/s2/`) | Applied by `decide` as written; awaiting the owner's acceptance. The decision of 2026-11-18 used the thresholds as written; ADR-035 lists the owner's open choices. |

## 10. Calls made by the designer, and what is left to the builder

**Calls made**

- Retiring the head is an acceptable outcome, not a failure of the step.
- The probe labels with simulator truth; this is evaluation-only use, like the existing `gt` arm.
- The 20 audited episodes are demoted to tuning episodes.
- At most one retrain.
- Before-the-fact (planner cost) and after-the-fact (dead reckoning) uses are judged separately.

**Left to the builder**

- The exact action panel, and the distance measure and margin form in fix B.
- How arms are packaged into kernels to stay under the ceiling.
- Trace field names and the report layout.
