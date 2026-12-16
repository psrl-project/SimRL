# Forced-origin trajectory-sticky, Qwen3.5-9B SkyRL-293 SWE-Gym single-batch (TP1)

## 1. Question and change

Does making every `ThunderAgentScheduler.decide()` continue target forced to the session's own
last placement (so `continue_scope="global"` can no longer re-pack a hung session onto a different
instance) change the TP1 single-batch result on the `byid` trace, and does it stall or livelock any
run? Change under test: an uncommitted edit to `srl/simulator/simulator.py::_session_tick`, gated
by `router.enable_trajectory_sticky` (already `True` on every arm run here). Control:
`outputs/simulate/sky_swe_9b_single_batch_byid_stickyowns/` (same flag, same trace, the pin-path
code from before this edit landed, where `_session_tick` passed the scheduler's own `to_continue`
targets straight through to `apply_continue`).

## 2. Session

- Ran entirely in `root` (the uncommitted `srl/` change under test is only in the main checkout's
  working tree, not a commit, so a dev workspace -- which forks a branch at a commit via
  `git worktree add` and does not carry uncommitted changes -- cannot host it; `AGENT.md`'s "`run
  root` ... for one side when the main checkout as it stands is what is compared" is exactly this
  case).
- `preflight.py` under `workspace run root`: first attempt exited 70 ("the code changed while the
  command ran", naming `workflow/proposal/scripts/proposal/commands.py`, a path this task never
  touches -- a concurrent session's own edit, consistent with the 2026-11-23 shared lesson on
  `run root`'s whole-tree fingerprint). Second attempt (after `SIMRL_KV_CACHE` was exported) was
  clean: `blocking: []`, `dirty_srl_files` = the 3 files named above (`router.py`,
  `session_pinned.py`, `simulator.py`), git head `1b6ef74`, warnings only "uncommitted changes
  under `srl/`" and nothing else.
- Every arm (smoke point `tp1_n4_b16` alone, then the 4-point `--points` run) reported the same
  `workspace: running on 3667eb06e9a474f404489603afc2de0f51e62770`, and every row's own
  `code.fingerprint` in `summary.json` is `3667eb06e9a474f404489603afc2de0f51e62770` -- one
  fingerprint across the whole sweep, so no edit landed in `srl/` (or in the driver) between the
  smoke and the full run.
- `SIMRL_KV_CACHE=$HOME/.cache/srl/kv_capacity.json`; `PYTHONPATH` set to the `psrl` editable tree
  per the standing shared lesson (not needed for an error here, exported defensively).
- Driver: `workflow/validate/experiments/sky_swe_9b_tp_sweep.py` (gitignored, pre-existing from
  earlier sessions in this same thread of work; unmodified by this task). Command:
  `--single-batch --placement thunder --trace outputs/workload/sky_swe_9b_agentic_byid.jsonl
  --sort-by-trajectory-id --trajectory-sticky true --out-suffix byid_stickyforce --points
  tp1_n4_b16[,tp1_n4_b32,tp1_n8_b32,tp1_n4_b64]`. Output tree:
  `outputs/simulate/sky_swe_9b_single_batch_byid_stickyforce/`.
- Smoke (`tp1_n4_b16` alone): wall clock 37s, span 1385.6s, matched the control row to every field
  except `code.fingerprint` and the (relative vs absolute) `trace_path` string -- confirmed byte
  diff below. Full 4-point run (`--workers 4`, all 4 in one process) then launched; wall clock
  ~13 min, b16/b32/n8_b32 finished within the first ~4 min, b64 took the rest (matches the standing
  note that b64 dominates this grid's per-point cost).
- `tier_check.py check --unit validate` at the end flagged 4 files as tier-2:
  `tests/test_proposal_cli.py`, `workflow/proposal/reference/record.md`,
  `workflow/proposal/review-half.md`, `workflow/proposal/scripts/proposal/commands.py`. **None of
  these were touched by this task** -- confirmed three ways: (1) their diff content is proposal-CLI
  and review-half wording, unrelated to routing/scheduling/sticky; (2) their mtimes
  (1795440060-1795440226, i.e. ~21:21-21:23) are all after the tier-check snapshot
  (1795439239, 21:07:19) and after this task's own sweep window (~21:11-21:17), consistent with a
  concurrent session's own edits landing mid-task; (3) `git status --short -- srl/` and
  `git diff --stat -- srl/` after the run show exactly the same 3 files and the same 6/7/27-line
  diff as at the start of this task -- `srl/` itself is untouched by me. Not reverted, per
  `AGENT.md`'s instruction not to `git checkout` a file that may have been dirty before the task
  started (here, actively edited by someone else during it).

## 3. Verification (one batch, zero staleness), all 4 points, both arms

| point | arm | consumed_groups | consumed_groups_expected | dropped | max_staleness | staleness_strict | versions_done | n_train_steps | livelocked | tokens_per_group |
|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| tp1_n4_b16 | stickyforce | 16 | 16 | 0 | 0 | True | 1 | 1 | False | 319213.5 |
| tp1_n4_b32 | stickyforce | 32 | 32 | 0 | 0 | True | 1 | 1 | False | 362139.0625 |
| tp1_n8_b32 | stickyforce | 32 | 32 | 0 | 0 | True | 1 | 1 | False | 362139.0625 |
| tp1_n4_b64 | stickyforce | 64 | 64 | 0 | 0 | True | 1 | 1 | False | 373501.84375 |

All four identical to the `stickyowns` control at every one of these fields (same `tokens_per_group`
to 4 decimals at every point -- same consumed work). **No stall, no livelock, full completion**:
read directly from `tp1_n4_b64`'s own `request.jsonl` (not inferred from the summary), there are
exactly 1024 `complete` events for 1024 unique `rid`s (`batch_size=64 * group_size=16`), 1779 `hold`
events and 21355 `resume` events. The forced-origin path that the prediction worried about -- "a
forced origin that cannot accept the session would leave it queued until the next tick" -- did not
produce a stall: every session that held eventually resumed and every request completed.

## 4. Prediction vs result

### b16 / b32 / n8_b32: identical, as predicted

| point | force span | owns span | fields differing |
|---|---:|---:|---|
| tp1_n4_b16 | 1385.5771562271084 | 1385.5771562271084 | none (only `code.fingerprint`, and an absolute- vs relative-path `trace_path` string) |
| tp1_n4_b32 | 2723.295159128558 | 2723.295159128558 | none |
| tp1_n8_b32 | 1924.4596831916474 | 1924.4596831916474 | none |

Every other field checked (`rollout_makespan_s`, `train_s`, `hit_rate`, `preemptions`,
`mean_concurrency`, `peak_concurrency`, `prefill_share`) is byte-identical between the two arms at
these three points. `session_holds` on these three points is `{"episodes": 0}` in both arms -- zero
hold episodes, so there is nothing for the forced-origin rule to act on, exactly the stated reason
these three were predicted to be unaffected.

### b64: differs, as predicted -- cross-instance count is exactly 0

`session_holds`, read directly from each run's `request.jsonl` `hold`/`resume` pairs:

| metric | stickyowns (control) | stickyforce (treatment) |
|---|---:|---:|
| episodes | 1460 | 1779 |
| sessions_held | 581 | 607 |
| peak_concurrent_held | 435 | 427 |
| released_on_another_instance: episodes | **1082** | **0** |
| released_on_another_instance: share | 0.741 | **0.0** |
| held_session_seconds (sum) | 1,517,010.8 | 1,403,791.6 |
| seconds p10 / p50 / p90 / max / mean | 6.40 / 405.53 / 3131.32 / 5475.89 / 1039.05 | 4.38 / 199.95 / 2661.90 / 5057.86 / 789.09 |
| unreleased_at_end | 0 | 0 |

Cross-instance moves on resume go from 1,082/1,460 (74.1%, the number the task names) to **exactly
0/1,779** -- every hold now returns to its own origin instance, with no exception. This is the
mechanical result of the edit: `to_continue` targets are rewritten to `origin.get(sid, iid)` before
`apply_continue` ever runs, so the scheduler's own fleet-rebalancing choice of instance is discarded
unconditionally once `enable_trajectory_sticky` is on.

A second, unpredicted effect: hold *episode count* rose (1460 -> 1779, +21.9%) and *sessions_held*
rose (581 -> 607), while total held time and every duration percentile fell. Read together with the
per-instance preemption/concurrency numbers below, this reads as forced origin producing more,
shorter hold/release cycles -- a session can only resume once capacity frees specifically on its one
named instance, rather than on whichever of 4 happens to free next, so it is held, briefly denied,
and re-held more often, each episode shorter, rather than one long wait for elsewhere to open.

## 5. span / rollout_makespan / hit_rate / preemptions, b64 vs `..._byid_stickyowns`

| field | stickyforce | stickyowns | delta |
|---|---:|---:|---:|
| span (s) | 9954.231440306703 | 9784.40092613014 | **+1.74%** (worse) |
| rollout_makespan_s | 8526.336969886012 | 8356.506455709447 | **+2.03%** (worse) |
| train_s | 1427.8944704206915 | 1427.8944704206933 | ~0 (unchanged, as expected -- training is not touched by this routing change) |
| hit_rate | 0.4694783884013085 | 0.4766696229609963 | -0.0072 absolute (worse) |
| preemptions | 425 | 443 | -18 (fewer) |
| peak_concurrency | 256 | 274 | -18 (lower) |
| mean_concurrency | 135.18107021243355 | 138.28437330726803 | -2.24% (lower) |
| prefill_share | 0.5954716727370652 | 0.5897048249679584 | +0.0058 absolute (slightly higher) |

**Forced origin hurts at `tp1_n4_b64`.** Span and rollout makespan are both ~1.7-2.0% worse, and
`hit_rate` is also slightly *lower* (not higher) under forced origin, despite forced origin
mechanically maximizing nominal cache affinity (every resume is now guaranteed to land on the
instance that last held its KV state). The two effects that plausibly explain this move together:
pinning every resume to one specific instance removes a degree of freedom the scheduler previously
used to spread load (`peak_concurrency` -18, `mean_concurrency` -2.2%), so the run takes longer in
elapsed time; a longer elapsed run gives ordinary LRU eviction more opportunity to evict a held
session's own cached blocks before it is finally allowed back onto its one named instance, which
would show up as a lower hit rate even though the routing rule itself never sends the session
anywhere else. Preemption count fell (425 vs 443) consistent with less fleet-wide churn, but that
did not translate into a net win: this is the trade-off the task named up front -- forced origin
trades load rebalancing for cache affinity, and on this point the rebalancing was worth more.

## 6. Plots

`instance_load.png` rendered by the driver for all 4 new points, non-empty:
`outputs/simulate/sky_swe_9b_single_batch_byid_stickyforce/{tp1_n4_b16,tp1_n4_b32,tp1_n8_b32,tp1_n4_b64}/plots/instance_load.png`
(750KB / 814KB / 1.3MB / 861KB).

## 7. Not established

- No seed variation; every run is one deterministic simulation.
- The `composed` kernel-table cost model's ground-truth caveats from the earlier reports in this
  thread (attention/collective/elementwise/gemm/gdn_decode fits above this project's 5% holdout
  gate for Qwen3.5-9B) still apply; every span here is directional.
- The exact mechanism behind b64's episode-count rise (1460->1779) and the hit-rate drop is
  inferred from the aggregate numbers above (fewer available resume targets -> more frequent,
  shorter hold cycles -> longer elapsed run -> more LRU eviction opportunity), not traced through
  individual session timelines request by request.
- Only `tp1_n4_b64` has any hold episodes at all among the 4 points tested; whether forced origin
  helps or hurts at a different, lighter-but-nonzero-hold workload point is untested here.
- This compares `stickyforce` (uncommitted) against `stickyowns` (the pin-path-authoritative
  variant, itself a different in-session change from the original pinned-at-resume behavior); it is
  not a comparison against the very first (`enable_trajectory_sticky` off, or the original
  `set_pin`-at-resume) baseline in this thread.
