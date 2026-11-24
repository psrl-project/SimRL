# Lessons

Things a later run would otherwise rediscover: a check that fired and why, a row that is
unreplayable, a command that needed a workaround, a telemetry cost worth knowing before enabling a
stream. One bullet each, newest last, with the date. **Never record result numbers.** Remove a
bullet when it stops being true.

- 2026-10-22: For the extreme long-tail point (`long_tail_baseline.py`), a full-telemetry replay's
  `instance/*` streams dominate trace size, not `rollout_step`. That makes `rollout_step` a weaker
  size lever than it looks: excluding it via `JsonlStore(exclude=...)` only trades away the
  busy-fraction and instance-imbalance measurement (`diagnosis/fleet.py`'s `_rollout_segments`) for a
  modest size reduction, while the dominant `instance/*` streams cannot be excluded without losing
  phase reconstruction (`diagnosis/timeline.py`'s `_engine_phases`), which is the diagnosis itself.
- 2026-10-22: `span_tail_only` and `span_solo_all(charge_reprefill=True)` can both clamp to the
  observed span and report a headroom of exactly 1, which looks like a measured absence of headroom
  and is not. Their chain charges a request from the previous step's end while also charging its
  **observed** re-prefill duration, which carries co-residency inside it, so when a request's
  re-prefill exceeds the idle window it sat in, the chain prices the counterfactual slower than the
  run it came from. Before reading a 1.0 as a verdict, re-run the chain by hand per step and check
  whether the binding charge or the other members' completions set `ready`. The clamp-free
  alternative is a chain that makes a chosen subset infinitely fast and free, charging it nothing.
- 2026-10-22: `srl/visualizer/diagnosis.py`'s `plot_binding_requests` draws one matplotlib patch per
  phase. A resident that lives for a very long run appears in a huge number of consecutive
  `instance/N` records, so its phase count is enormous and this figure does not terminate in usable
  time (it sits in `Axes._update_patch_limits` while RSS climbs). The other three figures cost under
  two minutes per row. Call `plot_critical_path`, `plot_buffers` and `plot_idle_windows` directly
  instead of `plot_all` on a long-residency workload. `DiagnosisPlotter` needs no `Simulator`, only
  the store, timelines, steps, windows and imbalance, so the figures can be produced in a separate
  process after the diagnosis numbers are written.
- 2026-10-22: A baseline-only diagnosis has no `summary.json` to gate against, and the earlier sweep
  that chose the operating point may have persisted none. Do not skip the gate: run each spec once
  with telemetry **off** through the same `build`, measure it with `workflow/validate/scripts/collect.py`'s
  `measure`, and use that as the row. It still tests the one thing that can differ between a sweep
  row and this unit's replay, namely telemetry logging and the store, and it costs about half of
  what the telemetry replay costs.
- 2026-10-24: Forcing KV pressure (lower `kv_scale`) on an LPT-admission + protect-long-eviction
  pair does not necessarily grow its margin over the baseline -- it can shrink it. LPT concentrates
  deep contexts in the resident pool by design, which raises *aggregate* committed KV (and so total
  preemption/reprefill churn across the whole consumed set) faster than a protect-long eviction
  strategy's per-event victim choice claws back. Compare the count of distinct requests ever
  preempted and total reprefill tokens summed over every consumed request between arms, not just
  the step's binding request's own `reprefill_seconds` -- the binding request can look only mildly
  worse while the population-wide churn more than doubles.
- 2026-10-24: For a single-step run (`n_versions=1`), `idle_windows`/`instance_imbalance` collapse
  to one trivial window/one instance (nothing to compare across steps or instances). The signal for
  "why did arm A finish before arm B" lives in `binding_decompositions[rid]` (solo/interference/
  queue seconds for the step's binding request) and `steps[i].sibling_spread` (how tightly the
  binding group's members finished together), not the fleet tables.
- 2026-10-27: A replay that disagrees with its row on `mean_concurrency` or `fleet_idle_frac` by far
  more than on `span` has been the signature of a changed `SimConfig` default, not of
  non-determinism. Check mtimes first; the mechanism is in the shared lessons.
- 2026-10-27: `diagnose.build()`'s cross-source check (`srl.diagnosis.timeline.request_phases`)
  can fail for a `request_num_balance`-capped control row even after that row's `replay.fidelity()`
  passes bit-for-bit -- these are two separate gates, and passing the first does not imply passing
  the second. Observed failure modes cluster at the highest-contention point tried so far and
  include `reprefill_present` (a request charged reprefill tokens with no reconstructed reprefill
  phase) alongside `decode_tokens_match` and `completion_time_match`, all on the capped control
  arm, never on the lane-strategy arm at the same points. Not yet root-caused to a specific missing
  sync point; `cadence_report` (`srl.diagnosis.cadence`, reads `train.jsonl`/`rollout_step.jsonl`
  directly) does not depend on this reconstruction and stays available even when this check fails,
  which is the fallback to reach for rather than widening the check's own tolerance.
- 2026-10-28: Re-ran the above cadence-lanes diagnosis against a regenerated sweep (same driver,
  `enable_trajectory_sticky=True` now pinned, `t_sat` recalibrated) and the cross-source check
  failure recurred -- still only on a `request_num_balance`-capped control, still only at the
  point with the highest contention of the set tried, with the same `decode_tokens_match` /
  `reprefill_present` shape. One point that passed the check in the earlier dataset's sample now
  also passes here (5 of 6 rows this time vs 4 of 6 before), but a point with comparable
  contention still fails. The failure survived both the `ingress_lifetime_cap` fix and the
  `enable_trajectory_sticky` fix, i.e. it is not an artifact of either config-default bug -- it is
  some property of `request_num_balance`'s capped admission at high contention. Still not
  root-caused; do not assume a config fix elsewhere will make it go away without checking.
- 2026-10-28: A training step's wall-clock `dt` (`end - start` in `train.jsonl`) is not always
  equal to its priced cost (`train_time + sync_time + recompute_time`), even though
  `reference/metrics.md` already has a name for the difference (`weight_load`) and
  `weight_load_time=0.0` was configured. `_train`'s `_run_engine(deadline=...)` can settle past
  its nominal deadline before `_publish_weights()` runs, and the telemetry records whatever `self.t`
  that leaves as the step's `end`. This showed up as `cadence_report.train_busy` differing between
  two arms at the same point (`request_num_balance`-capped control higher) while
  `consumed_tokens`/`consumed_groups` were bit-identical between them (ruling out a genuine
  training-cost difference) -- confirmed by checking `diagnose.build()`'s `train_seconds_total`
  (which sums the *priced* components only) was bit-identical between the same two arms, then
  finding the gap lived entirely in 1-2 individual steps' `dt` on the capped-control arm only
  (never on `slack_lane`, 0 of 3 rows checked). Before reporting "arm X trains less/more" from
  `cadence_report`'s `train_busy` alone, diff it against `train_seconds_total` (or sum
  `train_time+sync_time+recompute_time` from the raw `train.jsonl` directly) to rule out this
  per-step residual being mistaken for a training-cost effect.
- 2026-10-28: A request's last `generated` in `request.jsonl` is stale for anything still in
  flight at run end (rows are written only at enqueue/admit/complete/consume). Fleet work must
  come from `rollout_step` `n_decode` or the per-resident `generated` in `instance/*`, otherwise
  the "generated but never consumed" tail is understated.
- 2026-10-28: Fitting `rollout_step` segment `dt` against (steps, n_decode, n_prefill_computed) by
  least squares gives a negative decode coefficient (steps and decode tokens are collinear, and
  decode cost depends on context). To price re-prefill, run env-gated counterfactuals instead
  (`pause_mode=in_place`, scaled `kv_blocks`), injected via `sitecustomize.py` as the shared
  lessons describe.
- 2026-10-28: Comparing prefetch depths over a short horizon, check that both arms consume the
  same set (tokens per step). With ample KV and no abort, a deep prefetch consumes a shorter-biased
  set within the window (short groups finish first under FIFO-among-ready), so a tokens/s gap can
  appear at an identical step rate.
- 2026-11-09: `tests/conftest.py` used to replace the real `psrl` with empty stub classes on every pytest
  start, which made `PSRLPolicy()` fail with `StalenessInventory() takes no arguments` in about 175
  tests. It is gone. Never `import conftest` or stub `psrl.workers.ps.staleness` in a scratch script
  either. Check `python -c "from psrl.workers.ps.staleness import StalenessInventory"` from `/tmp` first.
- 2026-11-11: Every built-in reader skips a run whose `request` stream holds `park` rows (agentic multi-turn),
  so `diagnose.write` with default readers writes a `diagnosis.json` with only `readers.skipped`, no figures,
  and `deepen.unexplained_share` then raises `KeyError: 'steps'`. Pass your own readers by name and compute the
  share from your own sections. The scratch readers `agentic_lifetime`, `agentic_ledger` and `agentic_hang`
  (in `workflow/analysis/experiments/readers/`) are the starting point, with `probes/session_hung.py` for what
  no stream records (which sessions a session scheduler is holding).
- 2026-11-11: In `instance_detail`, a `waiting_len` resident with `prefilled < ctx` is not necessarily being
  computed. `timeline.py` calls it prefill. Under KV pressure most of them sit at `prefilled == 0` for minutes, and
  counting them as prefill hides the queue. Classify by whether `prefilled` advances in the next record.
- 2026-11-11: `prefilled` jumps from 0 to the whole context in one record when the prefix cache hits, so its
  progress counts cached tokens as computed. Computed tokens come from `rollout_step.n_prefill_computed`, or per
  turn from the growth of the request row's cumulative `prefix_hit_tokens`.
- 2026-11-11: The step that finishes a prefill also emits a token, so a decode-token check that credits
  `generated` increments only inside decode intervals is short by one per turn. Credit them in every state, and at
  departure credit up to the turn's final count from the request row.
- 2026-11-11: Two neighbouring turns share a `generated` value when a tool returns nothing at zero latency, and
  nearly every long trajectory has such a pair. Do not exclude those trajectories from a token check, it empties
  the check. Assign an instance record to a turn by `generated`, break ties by overlap with the turn's request-row
  window, and credit a departure to the turn that ends nearest.
- 2026-11-11: Under a session scheduler the `resume` row of a tick-continued session is stamped later than the
  instance's own record of the same turn (by seconds), and now and then later than that turn's own `park` row.
  Tool-return resumes are stamped at the tool's fire time and do not show it. The turn's state is identical in both
  streams, so it is one event on two clocks. A check phrased as "residency lies inside [resume, park]" fails on those
  rows and passes on a passthrough control. Measure the lead as its own term instead of tiling it, and say so.
- 2026-11-11: A hang is not in any stream. The exact figure is arm minus control: tool latency per turn is the
  workload's, identical in every arm and placement, so `away(arm) - away(control)` is the hang. A probe that reads
  `agent_proxy.hung` at `dispatch_router` starts each hang after the clock alignment and so reads a little low per
  episode. Use the probe for the per-instance and per-size structure and the paired figure for the total.
- 2026-11-11: `request_num_balance` with sticky pinning puts the same trajectories on the same instances in every
  arm of a sweep, so per-instance numbers are directly paired across arms. A scheduler that pins continues to the
  session's own instance can let one instance run hot while the others drain, and a mean busy fraction hides it. Read
  per-instance last-consumed completion and per-instance computed prefill tokens.
- 2026-11-11: `tier_check.py check` blocked on two `examples/` files this session never wrote. Their mtimes were
  within 3 ms of each other, ten minutes after the snapshot, which is one operation by another actor. Compare mtimes
  with the snapshot time before assuming it is your own change, and do not undo it.
- 2026-11-11: Supersedes the first two bullets above for any replay made after the fix. The built-in
  reconstruction now cuts a request at its `park` and `resume` rows, so `diagnose.write` with default readers
  reads an agentic run, and a diagnosis has `tool_wait`, `hang` and `recompute` beside the old components.
  `deepen.unexplained_share` returns None for a diagnosis with no `steps`, and `decide` stops on `undefined`.
  A tick-continued `resume` row is stamped at the tick's due time, so the lead over the instance's own record is
  gone. With `log_agent_turns` a `hold` row marks where a withheld session's tool wait ends, so a hang is in the
  stream and no probe is needed for its total. A replay made before the fix has no `hold` rows and still needs the
  probe, and its `resume` rows still lead.
- 2026-11-12: Supersedes the two bullets above about `deepen.unexplained_share`. `deepen.py` is gone. The share
  is a bookkeeping residual of `wait_cause`: readers and probes only add streams, so it sat at 1.0 on real data
  and could not move, and it would mean something different in every scenario. Deepening is now a tree of at
  most 10 hypotheses in `hypotheses.json`, each with a prediction frozen before its evidence, a conclusion, and
  a confidence that must cite files. See `scripts/hypotheses.py`.
- 2026-11-13: A verl `request_trace` row carries no prompt/group id (`request_id` is a fresh `uuid4().hex` per
  turn), so the true GRPO group cannot be recovered from it, and `extract_workload_trace` chunks requests in
  `request_id` order. Two consequences for any group-level diagnosis of a verl-aligned run. First, the run's own
  log records the replay buffer's `pending/running/finished/failure` group counts every poll (60 s here); that is
  an exact finished-group curve and is what to validate a reconstruction against, not a spread guessed from
  telemetry. Second, a `prompt_tokens` bucket is a usable stand-in for a group: every prompt contributes `n`
  responses of identical length, so bucket sizes are multiples of `n`, and chunking a bucket in completion order
  reproduced every poll sample in the run this was tested on. Treat within-group spread from that proxy as an
  estimate (it is biased down by the completion-order chunking), but the all-`n`-at-cap test is robust: random
  grouping cannot produce many groups whose every response hit the cap.
- 2026-11-16: `srl/telemetry/brief/sections/rollout.py`'s `_events` (a boundary-merge loop whose `prior = [e for e
  in events if ...]` rescans the growing list, plus a final `_phase_at` linear scan of `intervals` per event) and
  `_numbers_fn`'s `_attributed_steps` (re-reads and re-parses the *entire* `rollout_step.jsonl` from disk on every
  call, once per final segment plus once per `fixed_bins` bin) make `build_brief` -- and so `prepare.py`'s
  `_ensure_brief`, and the whole brief/diff/observer pipeline `scripts/prepare.py` and the SKILL's "Observing" step
  depend on -- impractically slow on any full-telemetry run whose `rollout_step` stream reaches the hundreds of
  thousands of rows (an 8-instance agentic run spanning a few thousand seconds got there easily). Not a hang: it
  is real, eventually-terminating O(n·m)-ish work, just not in session time (confirmed still running after 80+
  minutes via `py-spy dump`, on a single bundle, before the second bundle's own replay had even started). Outside
  this unit's permission to fix (`srl/telemetry/brief/*` is not `insert_only`). When it bites, skip `prepare.py`
  entirely and call `diagnose.context()` + `diagnose.assemble()` (see next bullet) directly instead -- that code
  path is a separate implementation (`srl/diagnosis/timeline.py`'s `_engine_phases` is a single `pairwise` pass,
  `srl/diagnosis/fleet.py` is linear/sorted) and does not share this bug.
- 2026-11-16: `diagnose.write()` always builds `ctx.timelines`/`ctx.steps_` for `DiagnosisPlotter`'s figures
  regardless of which `readers=[...]` were named -- it only catches `MissingTelemetry`, not
  `CrossSourceCheckError` -- so naming only readers that never touch the reconstruction (e.g. `instance_load`,
  `residency`, `resume_cache`, which read `read_trajectories`/`FleetTrace` straight from the raw streams) still
  raises if `request_phases` fails its cross-source check. Call `diagnose.context(sim, trace_dir)` then
  `diagnose.assemble(ctx, readers)` directly and skip the figure step to actually get a diagnosis from readers
  that do not depend on the broken reconstruction.
- 2026-11-16: Adds a root cause to the two 2026-10-27/2026-10-28 bullets about `reprefill_present` cross-source
  check failures (neither found one, and both saw it only on a `request_num_balance`-capped control). One
  concrete instance, reproduced under `thunder_agent_original` (no `request_num_balance` involved): a request
  aborted while **parked** (between a `park` row and the next `resume`, so no `instance_detail` activity exists
  for that stretch at all) and rerouted to a different instance recomputes its entire prior context there. The
  `request` stream's `reprefill_tokens` counter (global: any cache-discard-forced recompute) correctly counts
  this. `srl/diagnosis/timeline.py`'s `_engine_phases` calls it the new turn's first "prefill" instead, never
  "reprefill", because its `prefill_done`/`in_reprefill` bookkeeping is keyed per `(rid, turn)` and this is that
  turn's first computation. A genuine semantic gap between a global counter and a per-turn classification, not a
  simulator defect, and not specific to `request_num_balance`.
- 2026-11-24: To see what `PSRLPolicy.admit_quota` returns between publishes, a wrapper that logs it on change shows
  nothing in the recorded run: the simulator only asks the policy when a staged group is waiting at the router, and
  staging is credit-driven (one batch per publish), so the policy is never queried between publishes. Re-run with
  `ingress_window_groups` large (the router then always holds staged groups) or query `admit_quota` from a wrapper on
  `Simulator._start_training`. Both are read-only on the policy and reproduced the row bit-for-bit. A driver can patch
  a module-level helper (here `_ingress_window_groups` in the experiment script) instead of copying `build`.
- 2026-11-24: `colocate_vs_disaggregate_9b.py::_ingress_window_groups` reads the module constant `STALENESS`, not the
  row's `staleness`, so a spec with `staleness=2` under-admits at t=0 unless the driver also overrides it. Check this
  before reading any staleness sweep on that script.
- 2026-11-24: Importing an experiment script by path with `importlib.util.spec_from_file_location` needs
  `sys.modules[name] = module` before `exec_module`, or its `@dataclass` classes raise `AttributeError: 'NoneType' object
  has no attribute '__dict__'`.
- 2026-11-24: `rollout_step.jsonl`'s `n_running_after` is not the `num_running_reqs` of the `instance/*` streams (it never
  reaches zero in a run whose instance streams show long idle stretches). Fleet-idle accounting reads the instance
  streams, and splits a zero into "nothing admitted is unfinished" (starved) and "unfinished groups all parked in tool
  calls" using the `request` stream's admit and last-complete times per group.
- 2026-11-24: Running no subagent (none was available) and acting as both observer and hypothesis agent in one
  process still has to obey the model-split rule's *intent*: write `observations.json` with no causal language before
  any hypothesis, and freeze every prediction in the same `add-hypothesis` call that states the claim, never editing
  it after seeing the test's result. A standalone `--row` re-run's own logs can answer a *different* row's prediction
  check for free: `outputs/simulate/<experiment>/<other_row>/logs` from the original sweep is standard telemetry
  already on disk, readable by any read-only reader without `rerun.run`, `fidelity`, or touching the row the task
  said not to re-run.
- 2026-11-24: `brief.json`'s rollout `saturated_share` is the cost model's compute-saturation regime per committed
  engine step (`srl/telemetry/brief/sections/rollout.py:231`, backed by `engine_cpp/bindings.cc`'s `StepStat.saturated`),
  not a measure of spare concurrency/admission slack. A hypothesis test that wants "was there idle capacity" needs
  `mean_running`/`peak_running` against the known request count, not this field -- confirmed by reading the C++
  binding, not assumed from the name.
- 2026-11-24: `hypotheses.py`'s `conclude --tool` only accepts `reader:<name>`, `probe:<name>` or `figure:<name>` --
  passing `new experiment:<name>` (the same string `add-test`'s free-text `tool: new experiment <name>` line uses)
  raises `ValueError`. Omit `--tool` for a standalone-experiment-backed conclusion; the evidence file's own command
  line already names the script.
- 2026-11-24: `close-question` requires `question_status(...) == "unanswered"`, which needs at least one hypothesis
  directly under that question id; a question whose real answer lives entirely in child questions attached to one of
  its *hypotheses* (D6's "go to the bottom" shape) stays `open` forever and cannot be closed. Add a thin pair of
  summary hypotheses directly under the parent question (citing the child questions' own confirmed/refuted
  hypotheses as evidence) instead of trying to `close-question` it.
- 2026-11-24: A `diagnose_row.py`-style script that re-runs a row in-process and then calls `diagnose.write` can
  finish the re-run (full telemetry streams land on disk) and still be killed by an outer `timeout N` before
  `diagnose.write`'s own reconstruction finishes, with the kill masked as exit 0 by a trailing `| tail` in the
  command. Check for the actual output file (`diagnosis.json`), not the shell's reported exit code, before trusting
  a "succeeded" background-task notification on a piped command.
