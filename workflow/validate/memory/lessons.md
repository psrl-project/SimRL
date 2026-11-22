# Lessons

Things a later run would otherwise rediscover: a gate that fired and why, a workload point that is
unreliable, a command that needed a workaround. One bullet each, newest last, with the date.
Never record result numbers. Remove a bullet when it stops being true.

- 2026-10-20: `forecast_accuracy._medium_workload` hardcodes `np.random.default_rng(0)`, and there
  is no seed knob on `MediumRegime`. A multi-seed sweep on that harness needs its own copy of the
  workload builder with an explicit seed, not a patch of the module-level regime dataclass.
- 2026-10-20: To see whether `horizon_buffers` ever reaches a 3rd live buffer in the real
  `InventoryDeadline` router (not just periodic forecast samples), monkeypatch `PlanSession.build`
  or the `compare` name as imported into `inventory_deadline.py` in-process. Patching
  `srl.forecast.pipeline.compare` itself has no effect because the strategy module already bound
  the name at `from ... import compare` time.
- 2026-10-20: To recover which of several candidates a pricing loop picked (e.g. `burst_plan.py`'s
  `plan_burst` choosing among `generate_candidates`'s per-isolation-size dicts) without
  reimplementing the pricing logic, wrap the lower primitive that *builds* each candidate (here
  `_assign_isolated_block`, same module, bare-name call so the patch takes) to record
  `id(candidate_dict)` alongside the label you want (here the isolation size `k`). The dict object
  is mutated in place and returned by reference all the way up, so `id()` on the final winner
  matches one of the recorded calls. No need to duplicate the filtering/selection logic.
- 2026-10-20: At this simulator's `headroom_probe`/`long_tail_isolation` harnesses, scaling `batch`
  up 4x (to hold per-instance pressure constant while sweeping `n_instances` to 8) makes full
  16-arm comparison grids impractical within a session — `py-spy dump` on a live worker showed the
  cost is in the KV-manager's own `allocate`/`can_allocate` event processing, not the strategy
  being tested, and it does not scale linearly with batch. A single-arm instrumentation run (one
  strategy, one point) stays tractable far longer than a full grid; prefer that when the point is a
  mechanism check rather than a speedup number.
- 2026-10-21: `long_tail_isolation.py`'s `long_len=524288` point (`p512_n2`) does not finish inside
  a session-reasonable window even at a single cap: 18 cells in parallel were still at 2-3/10
  versions after ~18 minutes wall clock with per-version ETA still climbing. Doubling `long_len`
  from the 262144 points is not a roughly-2x cost increase for this harness; budget for it
  separately or skip it rather than let it block the points that already answer the question.
- 2026-11-01: `SimConfig.undoable_events` and `SIMRL_UNDOABLE_EVENTS` are gone. Every event now
  carries an undo log unconditionally, so the two 2026-10-21 entries below that reach for the
  fast-undo knob no longer describe anything you can do. They are kept as the record of what those
  runs were measured under. The speedup they cite is not available any other way for a
  `dynamic_parallel` arm, which is forced onto the native backend, so an experiment that was only
  tractable with fast-undo may now be intractable again. Reach for a smaller workload or the C++
  backend instead, and say which in the report.
- 2026-10-21: `examples/analysis/long_tail_isolation.py::build()` hardcodes its own `SimConfig`
  call and does not expose `undoable_events`. To apply the fast-undo knob
  (`undoable_events=frozenset({"request_complete"})`) uniformly across arms, construct `SimConfig`
  directly (copy `build()`'s body into the experiment script) rather than calling `build()`.
  Confirmed correctness-neutral and far faster than the full default
  `{"request_complete","preempt","iteration_done"}` on this harness's workloads; apply it to every
  arm in a comparison, not just a treatment, so it stays a speed knob and not a confound.
- 2026-10-21: `DynamicParallelConfig`/`ShapeReplanner`'s tail/bulk TP split, tested end to end with
  a real TP4 kernel database and `undoable_events` fast-undo (so it is no longer tractability-
  blocked), does reshape the fleet repeatedly across a 6-version run and does not revert to the
  uniform shape by the run's end. A heterogeneous-TP split chosen this way is not automatically a
  win — check mean/peak concurrency alongside span, since a treatment can show higher concurrency
  than every static baseline while still finishing later, which reads as congestion rather than
  throughput.
- 2026-10-22: On the real Qwen3-8B DAPO trace (`outputs/workload/qwen3_8b_dapo_38912_tp1/joint.jsonl`,
  8x shorter tail and real within-group variance vs the earlier synthetic `TailPoint`), the
  near-zero-headroom verdict from the synthetic-point diagnosis reproduces: `length_aware`
  (`order="lpt", balance="load"`) does not clear `request_num_balance` at its own best cap at any
  of n_instances in {2,4,6} with proportionally scaled batch. The earlier verdict was not an
  artifact of the synthetic workload's extreme tail.
- 2026-10-23: `real_dapo_tail.py`'s full `TP_GRID=(1,2,4,8)` sweep (after `kernel_tp4`/`kernel_tp8`
  gained complete gemm/attention/elementwise/collective tables) shows no TP degree where
  `length_aware` reliably clears `request_num_balance`'s best cap across n_instances -- the earlier
  ungated single-point TP=2 hint does not generalize once n_instances is swept against it at the
  same TP; wins and losses of similar magnitude appear at every TP degree with no TP-correlated
  trend. Also: merging this sweep's output into an earlier TP=1-only `results.json` leaves the old
  run's unsuffixed point names (`n2`, `n4`, `n6_base`) sitting alongside the new `_tp1` compound
  names for the same cell -- same values, but double-counts that cell unless filtered out before
  taking an overall geometric mean.
- 2026-10-24: `length_aware`'s `order="lpt"` reorders the *router's* dispatch sequence
  (`rank_queued`), not anything inside `NativeInstance`. At `n_instances=1` that is sufficient to
  make the single instance admit longest-first too, since the router is the only gate before
  `add_request` appends to `waiting` in call order -- no engine-level admission-order code is
  needed for a single-instance LPT test. Verify it actually took effect by comparing
  `target_len` of the requests admitted in the first wave (`req.admit_time == 0.0`, i.e. the ones
  the router placed before any completion freed a `max_concurrent_seqs_per_instance` slot)
  between arms, not by trusting the config was accepted.
- 2026-10-24: At `cap=40` with the real measured TP1 H20 KV budget
  (`MEDIUM_KV_TOKENS_PER_INSTANCE=500_192`, confirmed against
  `$HOME/.cache/srl/kv_capacity.json`'s own TP1 probe entry) and a 256-request/32-group single
  step off `qwen3_8b_dapo_38912_tp1`, a single instance never reaches KV pressure -- zero
  preemptions in either arm. An eviction-strategy comparison (e.g. `shortest_ctx` vs `vllm_lru`)
  is untested at that point; it needs either a smaller KV budget or more concurrent long
  trajectories to ever call `select()`.
- 2026-10-26: For a closed-batch makespan search over heterogeneous TP shapes, an exhaustive
  shape enumeration paired with a generic per-shape greedy-LPT + light-SA seed can land on a
  WORSE result than a single well-seeded SA run started from `heddle_presorted_dp`'s own
  construction, even with a comparable total iteration budget spread over more shapes. The
  presorted-contiguous (sort-by-length, cut into tiered contiguous blocks) construction is a
  structurally stronger starting point for this cost model than naive load-balancing greedy;
  don't read a cheap generic-greedy multi-shape sweep scoring worse than the incumbent as
  evidence the incumbent's shape is optimal -- it mainly shows the sweep's own seed was weaker.
  Isolate shape-coverage checks (fixed membership heuristic, vary shape) from membership-depth
  checks (fixed incumbent shape, vary membership search effort) rather than conflating both in
  one pooled search.
- 2026-10-27: A multi-hour sweep driver that writes its `summary.json` only once, at the very end,
  shows no new bytes on disk for long stretches. That is the healthy shape, not a stall; the
  shared lessons say how to tell a hang from it.
- 2026-10-27: The gate-pass boolean that reads as `gated` in one script's local variable name is
  stored on the summary row as `_gated` (leading underscore) by the actual summarizer. The shared
  lessons cover confirming a field name against a real row.
- 2026-10-27: A driver's `build()` must pin every `SimConfig` field it depends on explicitly, not
  rely on a dataclass default. The shared lessons explain why a long-lived sweep process and a
  fresh replay process can see different defaults.
- 2026-10-27: When a new arm comes back byte-identical to an existing one across every point in
  a grid, do not report "no additional benefit" from the aggregate alone -- instrument the new
  code path directly on at least one point with full telemetry and classify every call's
  outcome (search never attempted vs. attempted and failed vs. attempted and tied). A null
  result that looks clean in the summary file can be hiding a guard clause that bails out before
  the new logic ever runs, which is a design-input problem (a badly chosen bracket/threshold),
  not evidence against the mechanism itself. Cheap to check: wrap the new function, recompute its
  own fallback path inline, and compare -- a handful of representative points is enough to see
  the pattern, no need to re-run the full grid under instrumentation.
- 2026-10-28: A driver shaped like `_add_group_sticky_arms.py` (build every arm's rows in one loop
  first, then gate-and-print in a separate second loop) emits zero of its per-row print lines until
  every simulate call across every point/arm has finished. The shared lessons cover judging
  progress without it.
- 2026-11-06: A session-scheduler tick that rolls back and realigns the fleet costs ~12% of span
  on the SWE-gym run even when it decides nothing, because realignment truncates the batching in
  progress. `SessionScheduler.peek_wants_tick` is the cheap filter that keeps a no-op tick free;
  without such a guard, any timer-driven policy in `_run_engine` has to be checked against a
  no-op arm before its result means anything.
- 2026-11-06: Under heavy KV pressure almost every scheduler tick acts, and each acting tick
  aligns the fleet, so the arm's wall clock explodes: at `kv_scale=0.03` a thunder_agent arm did
  not finish version 0 of 5 in 18 minutes at a 1 s tick. Use a coarse tick (5 s, ThunderAgent's
  own delta-t) and keep `kv_scale >= 0.06` on this workload.
- 2026-11-22: To force `VerlV1Policy` to admit exactly one batch at startup
  (`admit_quota = floor(num_warmup_batches * batch_size) + batch_size`), do not eyeball a "small"
  `num_warmup_batches`: compute `floor(x * b)` for every `b` the sweep actually uses before
  picking `x`. `0.1` looks small but gives `floor(0.1*64) == 6`, admitting 7 batches' worth, not
  1; `0.01` is what actually floors to 0 at 16/32/64. Also, `n_versions=1` is not a rollout-only
  span -- `_publish_weights` still runs once for the batch that was taken (one trailing
  train+sync), it just grants no second batch; split `rollout_makespan_s` from `train_s` via
  `result.train_timestamps` rather than reading the whole `span` as pure rollout.
- 2026-11-23: When adding an arm flag to a driver whose `build()` picks mode-dependent constants
  (`n_versions`, `num_warmup_batches`) from a keyword, a `spec["mode"]` override must be popped
  BEFORE that branch, or `rerun.spec` and the live path build different runs (it crashed here on
  the warmup guard, which is how it was caught). Prove an added arm leaves the old one untouched by
  dumping every `SimConfig` field per point before and after the edit and diffing, and give the
  finished arm a hard refusal to be rewritten rather than relying on a default. Never `pkill -f`
  a driver name from the same shell command line: the pattern matches the shell itself.
