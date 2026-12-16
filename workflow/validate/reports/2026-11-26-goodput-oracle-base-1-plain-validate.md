# Plain validate of proposal round goodput-oracle-base/1 (kind tooling, no performance claim)

Round workspace `goodput-oracle-base`, head `8222051`, tree clean before and after. Reviewed contracts: review round 2
(`outputs/proposal/goodput-oracle-base/1/review/2/contracts.json`). No speedup is claimed and none exists.

## 1. Question and change

Flag `rollout.router.strategy`: off `request_num_balance`, on `colocate_observer`. Question: with the flag off, does the
default strategy reproduce `base` on the nine measured fields at a disaggregated and a colocate point (c0), and does the
flag on leave those fields untouched at the colocate point (c1).

## 2. Session

- Deliverable: `/apdcephfs_zwfy/share_303760348/lhy/SimRL/outputs/simulate/goodput_oracle_base/summary.json`
  (written by `gates.summary_document` through `gates.py combine`, six keys present). Rows files are beside it under
  `rows/` (`base.json`, `workspace.json`, and `clean.json` for the extra arm, which is NOT in the summary).
  `base_vs_clean_comparison.json` holds the field-by-field diffs quoted below.
- Driver: `workflow/validate/experiments/goodput_oracle_base.py` (gitignored), the same bytes (sha256 prefix
  `afe1a41e1e52`) in `root`, the workspace and `/tmp/basetree`. Gate `same_driver` passes.
- Workspace fingerprints: `root` `2833641384c6`, `goodput-oracle-base` `e5bb00cd1e1a`. Gate `same_code` passes: one
  fingerprint per declared workspace. Workspace head `8222051`, `git status` empty before and after every run.
- `srl.__file__` printed in every run and asserted under the tree the driver sits in: `root` runs imported
  `<root>/srl`, workspace runs `<root>/workflow/_shared/workspaces/goodput-oracle-base/srl`, the extra arm
  `/tmp/basetree/srl`.
- Preflight: exit 0 in both trees. Warnings: `SIMRL_KV_CACHE` unset (the points set `kv_blocks` explicitly and read no
  artifact, so no probe ran; `SIMRL_KV_CACHE` was exported for the runs anyway), and in `root` "Uncommitted changes
  under srl/".
- tier_check `check --unit validate`: `blocking: []`.
- Workload, both points: analytic `UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_p=0, A_d=1e-7)` with
  `FixedTrainingLatency(2.0)`, 2 instances, `batch_size=16`, `n_versions=12`, `staleness_horizon=3`, `PSRLPolicy`,
  `kv_blocks=240` (so there are 446-458 preemptions and the preemption field is not a trivial zero), output lengths
  `uniform(256, 80, 1200, seed=11)`, prompts 128/256. `telemetry_level="off"`, no store. Each run takes about a second.
  - `disagg_default`: disaggregated, `training_dp=1`, `routing_strategy="request_num_balance"`.
  - `colo_default`: `colocate=True`, `rollout_to_train_time=0.7`, `train_to_rollout_time=0.4`, `training_dp=2`,
    `request_num_balance`.
- Backend: every arm pins `backend="native"`, asserted from `sim._backend` on every row. c0's "same backend setting"
  and c1's native pin are therefore satisfied by one setting, which `head_off/colo_default` needs anyway since it is
  one row serving both contracts. The default `auto` (C++ engine) path was not measured.
- Determinism: base and head_off were each run twice in a smoke and again in the final run, with the same values each
  time. One seed, no seed variance measured.

## 3. Rows (the nine fields)

Fields in order: span, consumed_tokens, consumed_groups, tokens_per_group, mean_concurrency, peak_concurrency,
preemptions, versions_done, dropped.

| row | span | tokens | groups | tok/group | mean conc | peak | preempt | versions | dropped |
|---|---|---|---|---|---|---|---|---|---|
| disagg_default/base (root, dirty) | 60.20064730001029 | 112652 | 192 | 586.7291666666666 | 20.08944092701993 | 33 | 458 | 12 | 0 |
| disagg_default/head_off | 60.19665410000931 | 112652 | 192 | 586.7291666666666 | 20.08944092701993 | 33 | 458 | 12 | 0 |
| disagg_default/clean_5f92d5e (extra) | 60.19665410000931 | 112652 | 192 | 586.7291666666666 | 20.08944092701993 | 33 | 458 | 12 | 0 |
| colo_default/base (root, dirty) | 96.93438329999015 | 112652 | 192 | 586.7291666666666 | 21.06281288538525 | 36 | 446 | 12 | 0 |
| colo_default/head_off | 96.93438329999009 | 112652 | 192 | 586.7291666666666 | 21.06281288538526 | 36 | 446 | 12 | 0 |
| colo_default/head_on | 96.93438329999009 | 112652 | 192 | 586.7291666666666 | 21.06281288538526 | 36 | 446 | 12 | 0 |
| colo_default/clean_5f92d5e (extra) | 96.93438329999009 | 112652 | 192 | 586.7291666666666 | 21.06281288538526 | 36 | 446 | 12 | 0 |

Gates from `combine` (control `base`): run_completed, consumed_groups, tokens_per_group, same_code, same_driver all
pass on every row. G4 `treatment_differs` passes, but see 4: it passes only because `base` is dirty. `ok` is `true`,
`control_failures` is `{}`.

## 4. Does each `identical` contract hold

- **c0 (base vs head_off), both points: does NOT hold, bit for bit.** At `disagg_default` the only differing field is
  span: 60.20064730001029 vs 60.19665410000931, +3.99e-3 s, relative +6.6e-5. The other eight are equal. At
  `colo_default` span differs at the last digits (96.93438329999015 vs ...009, 5.7e-14, about one ulp) and
  mean_concurrency in the last digit (...525 vs ...526); the other seven are equal. Counts, tokens, preemptions and peak
  concurrency are identical at both points, and the colocate difference is float noise in size. The disaggregated one is
  a real, small, deterministic span difference.
- **c1 (head_off vs head_on), colo_default: holds.** Identical on all nine fields, both on the native engine. Not
  vacuous: a full-telemetry re-run of the same point in the workspace wrote 46 rows to `forecast.jsonl` with
  `colocate_observer` and no `forecast.jsonl` with `request_num_balance`, at the same span (96.93438329999009) as the
  telemetry-off row.

## 5. `base` against the clean extraction of 5f92d5e

`/tmp/basetree` was checked against `git ls-tree 5f92d5e`: 441 blobs under `srl/`, `workflow/validate/scripts/` and
`workflow/_shared/scripts/`, 0 mismatches. It has no `.git`, so its rows carry the fingerprint string
`git-archive-5f92d5e1ce13d39a4719ad45c3e59af2c749b7fa` that I set in `SIMRL_CODE_FINGERPRINT`, not a tree hash.

- `clean_5f92d5e` vs `head_off`: IDENTICAL on all nine fields at both points, to the last bit.
- `base` vs `clean_5f92d5e`: the same differences as `base` vs `head_off`, above.

Conclusion: the disagreement between `base` and `head_off` is the other session's uncommitted work in `root`, not this
round. The clean tree and the round's workspace agree exactly, so this round did not move the default strategy at these
two points. I did not root-cause which of the 50 dirty paths moves the disaggregated span, and did not substitute the
clean arm for `base` in the contract rows. They are separate: `base` rows are the dirty tree as instructed, `clean_5f92d5e`
is only in `clean.json` and the comparison file.

A second effect makes the colocate `base` row weaker than the disaggregated one. The dirty tree **removed**
`SimConfig.colocate`, `rollout_to_train_time` and `train_to_rollout_time` and replaced them with `shared_gpus` and
`lifecycle_cost` (a new `srl/component/coordinator/`); `SimConfig(colocate=True)` raises
`TypeError: unexpected keyword argument 'colocate'` there (probed). The driver therefore spells `colo_default` as
`shared_gpus=2, lifecycle_cost=LifecycleCost(rollout_sleep_s=0.7, rollout_wake_s=0.4)` in `root`, the same numbers the
dirty tree's own `tests/test_colocate.py` uses, and records `colocate_api` on each row (`shared_gpus` for `base`,
`colocate` for the other arms). So `colo_default/base` is "dirty main under a translated configuration", and the
colocate difference above cannot be split between the refactor and the translation. It is at most one ulp, so it
changes no conclusion.

G4 caveat: `treatment_differs` is a pass here only because the dirty base differs from head_off by that span delta. It
is not evidence that the flag is wired, and it should not be read as one. The wiring evidence for the flag is the
`forecast.jsonl` engagement check in 4.

## 6. Dirty-tree note

`root` at the time of every `base` run: HEAD `65467ce`, 50 paths in `git status --short`, 221,227 bytes of `git diff`,
md5 `9042296b6011593e498ffba473826ee3`. That md5 equals `/tmp/basestate/dirty.md5`, and `git diff | md5sum` and the
path count were identical before and after each `base` run (HEAD never moved, no checkout or stash). Untracked
`srl/component/coordinator/` is not in that md5 (it is in `status.txt`). Dirty `srl/` paths include
`srl/simulator/simulator.py`, `srl/simulator/config.py`, `srl/component/rollout/router/router.py`,
`srl/component/rollout/engine/event.py`, `srl/component/rollout/engine_cpp/include/engine/instance.h`,
`srl/component/training/system.py` and `srl/telemetry/writer.py`. `root` fingerprint `2833641384c6`.
The native engine was pinned, so the modified C++ header (and the `root` `.so` mtime, not examined) played no part.

## 7. Failed gates

None of the combine gates failed. c0 failed on its own `identical` rule as described in 4, and that is the base arm's
dirty tree.

## 8. Not established

- Any performance effect: none claimed, none measured as a claim.
- The default `backend=auto` (C++ engine) path under either placement.
- Whether the disaggregated span delta comes from one specific dirty path, and which of refactor and configuration
  translation produced the colocate ulp difference.
- Seed variance, other workloads, KV-unpressured regimes, policies without a staleness inventory (where the observer
  records nothing), agentic workloads.
- The observer's forecast accuracy, which this round does not claim.

## 9. Mid-task correction recorded

My first driver ran the colocate point under `VerlV1Policy`. The observer records nothing for a policy with no staleness
inventory, so its first c1 pair was identical for a vacuous reason. I found it from a full-telemetry run with no
`forecast.jsonl`, switched both points to `PSRLPolicy(staleness_horizon=3)` as the existing observer purity test does,
and reran every arm and the extra arm from scratch. Only the rerun is in the summary.
