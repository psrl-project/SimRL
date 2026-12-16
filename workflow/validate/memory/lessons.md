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
- 2026-11-23: On `sky_swe_9b_tp_sweep.py`'s single-batch grid, `request_num_balance`'s very high
  hit rate in every prior report was not its own cache-affinity logic (it has none) -- it was
  entirely borrowed from `SimConfig.enable_trajectory_sticky`'s then-default, a router-level
  blanket pin unrelated to the named routing strategy. A routing strategy with no built-in
  cache-affinity mechanism showing a suspiciously high hit rate is a sign to check that global
  flag's value explicitly, not an endorsement of the strategy. `ThunderAgent`'s own hit rate is a
  useful control: it barely moved when that flag was flipped, confirming it carries its own
  affinity and does not depend on the blanket pin.
- 2026-11-23: To test an uncommitted (or deliberately not-yet-landed) `srl/workload/agentic`
  trace-reader patch without editing `srl/`, replicate the transform at the driver call site using
  `AgenticWorkload.from_groups(...)` plus the public `AgenticGroup`/`AgenticTrajectory`/`ToolTurn`
  dataclasses, fed from `srl.workload.trace_io.iter_trace_records` read manually -- not
  `AgenticWorkload.from_trace`, which calls the private reader you can't touch. Verified
  bit-reproducible against the landed patch's own reported summary statistics (a correlation
  coefficient and per-slot means) before trusting it for a real comparison.
- 2026-11-23: `import psrl.workers.ps.staleness` failed at driver start (editable `build/` tree incomplete); the
  run then dies silently under `nohup` and writes nothing, and `timeout`-wrapped foreground runs hide it. Export
  `PYTHONPATH=<lhy>/psrl` before launching, and read the log tail, not the output dir, to see a dead launch.
  A `find /` for a script path hangs the shell for minutes on this host; use `git worktree list` instead.
- 2026-11-23: The isolation cell for the bullet above (a direct `(byid trace, enable_trajectory_sticky=True)`
  run on `sky_swe_9b_tp_sweep.py`'s TP1 single-batch points, the cell that was missing) confirms the
  hit-rate-based inference exactly, not just approximately: every field on `session_pinned`/`thunder_agent_original`
  rows (span, `rollout_makespan_s`, `train_s`, `hit_rate`, `preemptions`, per-instance `generated`/`complete_time`)
  came back identical between `sticky=True` and `sticky=False` at every TP1 point checked, including the
  KV-pressured one. `request_num_balance` (no routing-level affinity of its own) is the only arm the flag moves.
  A placement whose own hit rate is flag-invariant is the right control to trust without needing the missing
  cell, but running the missing cell anyway is what turns "barely moved" into "exactly zero delta."
- 2026-11-23: `sky_swe_9b_tp_sweep.py` predates `rerunspec.attach`'s `script_sha256` parameter (added after this
  driver was last touched); every one of its five call sites (`_run_sanity`, `_run_grid`, `_write_summary_single`,
  `_rerun_tp` x2) raised `TypeError: attach() missing 1 required positional argument` the first time this session
  ran `--single-batch` after that change landed. Fix once at import time
  (`SCRIPT_SHA256 = rerunspec.driver_digest(Path(__file__))`, module level, before any call site) and pass it at
  every `attach(...)` call -- the simulate run itself had already finished by the time this raised, so a crash
  here does not mean the point needs re-running, only the summary-writing tail of the driver.
- 2026-11-23: Re-ran the ThunderAgent (`session_pinned`/`thunder_agent_original`) arm on the 4 TP1 single-batch
  points (byid trace) after `router.py`'s `_candidates` fix landed (trajectory-sticky now decides before the
  strategy, not after -- `b75f68b`, confirmed byte-identical uncommitted-then-committed throughout this
  session). Every field of every row is still byte-identical to the pre-fix `..._byid_sticky` tree, at every
  point, flag true or false -- the fix is a real wiring change (confirmed on `request_num_balance` by the
  2026-11-22/23 entries above) but a genuine no-op for THIS placement, not a sign the fix didn't take. Mechanism
  check at the one KV-pressured point (`tp1_n4_b64`, 443 preemptions) wrapping `narrow_candidates` directly:
  0 of 21,355 trajectory-sticky-applicable router dispatch calls ever had the strategy's own narrowed answer
  disagree with `req.instance_id` -- not just "sticky won anyway," but the two mechanisms never disagreed in the
  first place, at any KV pressure level tested (the 3 light points have zero `hold` events at all; only `b64` has
  any, and even there `park->resume` is 0/19895 changed by construction (`simulator.py:1089-1097` hard-codes
  `set_pin(resumed.rid, resumed.instance_id)` for an active session) while `hold->resume` is 1082/1460 changed
  (74%) -- but that churn is `ThunderAgentScheduler.decide()`'s own fleet rebalancing at `_session_tick`
  (`simulator.py:1220-1267`), which calls `set_pin(sid, instance_id)` with ITS OWN chosen target before the
  router ever runs `_candidates()` again, so `req.instance_id` already equals the strategy's answer by the time
  the router-level sticky-vs-strategy order could matter. A high instance-change rate on resume is not evidence
  a pin was ignored; check which upstream call already wrote `req.instance_id` before blaming the router's own
  candidate-filtering order.
- 2026-11-23: Re-ran the same 4 points after the follow-up change that makes trajectory-sticky structurally
  authoritative (`_resume_from_tool_call` no longer writes the pin when `enable_trajectory_sticky` is on;
  `session_pinned.pick_queued` now offers a request whose own `instance_id` is live instead of waiting for a
  pin) -- `outputs/simulate/sky_swe_9b_single_batch_byid_stickyowns/`. Every field of every row (`span`,
  `rollout_makespan_s`, `train_s`, `hit_rate`, `preemptions`, `tokens_per_group`, `consumed_groups`,
  `max_staleness`, `dropped`) is byte-identical to the pin-path `..._byid_stickyabs` tree at all 4 points, and
  `session_holds`'s hold->resume cross-instance count is exactly 0/0/0/1082, matching the pin-path run exactly.
  Same conclusion as the entry above, now confirmed for the authority-moved version too: the router's own
  `set_pin` write and the strategy's own `req.instance_id` fallback are two routes to the same already-agreed
  answer on this placement, so moving which one is authoritative is a real wiring change with a genuine null
  effect here, not evidence either change is unwired. Still worth re-checking on any placement whose own
  resume path does not already agree with the strategy's narrowed candidate before this ran.
- 2026-11-23: Forcing `ThunderAgentScheduler`'s own continue targets back to each session's origin instance
  (overriding `to_continue` with `{session_id: last instance_id}` before `apply_continue`, on
  `outputs/simulate/sky_swe_9b_single_batch_byid_stickyforce/tp1_n4_b64`) does make `session_holds`'s
  cross-instance count exactly 0/1,779 (down from 1,082/1,460 on the pre-edit `..._byid_stickyowns` tree, same
  point, same code otherwise) -- confirms the mechanism, no stall (1024/1024 `complete` events, `versions_done
  == 1`, not livelocked). But it is a net loss on this point: span +1.74%, `rollout_makespan_s` +2.03%, and
  **`hit_rate` is also lower** (0.4695 vs 0.4767), not higher, despite forced origin mechanically maximizing
  nominal cache affinity. `peak_concurrency`/`mean_concurrency` both fall (-18 / -2.2%) and hold episode count
  *rises* (1460->1779) while total held time and every duration percentile fall -- forcing removes the
  scheduler's freedom to resume a session on whichever of 4 instances frees next, so it is held and briefly
  denied more often (shorter episodes, more of them), the run takes longer in elapsed time, and that longer
  elapsed time gives ordinary LRU eviction more chance to evict the very session's own cached blocks before its
  one named instance finally reopens -- a hit-rate drop that is the opposite of what "better cache affinity"
  would suggest, and only visible by reading `hold`/`resume` pairs directly, not from the summary row alone.
  Preemptions did fall (425 vs 443), so the trade-off runs partly as predicted, but not enough to net positive
  here.
- 2026-11-24: `gates.judge` matches the treatment to the control **by point name**, so a driver that names its
  point after its arm (`colocate_b16` against `disaggregate_b16`) gates with "No control row at [...]" after
  every run has already finished. Name the point after the workload (`b16`) and keep the arm in `row["arm"]`;
  give each arm its own output directory in a separate field. Relabelling a finished summary is safe because
  `rerun.spec` does not contain the point name, but it has to be done by a reader script, and every later
  gate/table reads the relabelled rows.
- 2026-11-24: cProfile is unusable on this workload: one 2-version batch-64 segment did not finish a version in
  20 minutes per arm, because most work is inside the C++ engine and the profiler charges the Python
  bookkeeping around it. Wrap a fixed set of methods with `perf_counter` accumulators instead (inclusive time,
  calls, tokens). On the 9B colocate arm that attributed 99% of wall to `_run_engine` and showed the extra
  colocate cost is the fleet-wide per-event machinery (`_seed_events`,
  `_rollback_rollout_fleet_and_align`), whose per-call cost grows with instance count, not the colocate
  interrupt (`_take_fleet_offline` is 0.2% of wall).
- 2026-11-24: Before proposing to narrow the simulator's broadcast undo/align/reseed, read
  `notes/design/incremental-undo.md`. The naive version (roll back only the instances dispatch
  changed) is unsound in both orders: dispatch asserts no open speculation and reads
  applied-but-undoable state, and the event queue cannot skip an instance's next event after its
  prediction is discarded. The probe (`incremental_undo_probe.py`) measures a 27% lower bound on
  skippable instances on both the 8-instance colocate and 4-instance disaggregate fleets; the sound
  fix is a backend predict/apply split, worth about 10-15% of off-mode wall and 5-8% of standard
  wall, so it is not the first lever for a slow sweep.
- 2026-11-24: A policy's staleness parameter is not always the true staleness bound. `VerlV1Policy`'s
  `max_off_policy_threshold` is an *inclusive admission span*, `span = v_train - admit_version + 1`
  (`srl/policy/rules/sampling.py`), and it evicts when `span > threshold`. A threshold of 2 therefore
  admits consumption one version after admission, which is true staleness 1; a threshold of 1 admits
  only staleness 0. A whole verl grid was run and reported as "staleness 1" at threshold 1 before this
  was caught, so it was really a staleness-0 experiment and had to be discarded. Before trusting a
  staleness label, read the policy's own definition and check `SimResult.max_staleness_true` (and the
  per-row `max_staleness`) on a finished run; record the parameter, the effective staleness, and the
  `SimConfig.staleness_horizon` separately (`policy_threshold`, `staleness`, `sim_staleness_horizon`
  in the colocate driver). PSRL's preset `staleness` is a true staleness and needs no +1.
- 2026-11-26: A c1-style pair "strategy A vs observer strategy B must be identical" is vacuous if B records nothing for
  the workload's policy. `colocate_observer.begin_dispatch` returns early unless the policy has a staleness inventory,
  so under `VerlV1Policy` it is inert and a perfect match proves nothing. Build the pair under `PSRLPolicy`, and confirm
  engagement from one full-telemetry run (`forecast.jsonl` exists with rows on the on arm and not on the off arm), not
  from the measured fields, which cannot show it.
- 2026-11-26: When `root` is a side and carries another session's uncommitted refactor, the same driver may not even
  build the same config in each tree (that WIP replaced `SimConfig.colocate` + handover times with `shared_gpus` +
  `lifecycle_cost`). Probe `SimConfig.__dataclass_fields__` in each tree first, spell the point per tree, put the API used
  on the row, and say the row is translated. A `treatment_differs` pass against a dirty base is not wiring evidence.
- 2026-11-26: A clean `git archive` extraction has no `.git`, so `workspace run` cannot launch it. Run the driver there with
  `SIMRL_CODE_ROOT`, `SIMRL_CODE_FINGERPRINT` (any string naming the commit) and `PYTHONPATH` set to the tree, from inside
  it, and verify the extraction against `git ls-tree` with `git hash-object` per file before trusting it as a reference.
- 2026-11-29: A `differs` contract on an `inventory_deadline` point needs two checks beyond "the drain sees an Interrupt". The run
  must complete (`livelocked` false, all versions consumed): at the 240-block, uncapped point it livelocks short of the last version
  on every arm and all arms come out byte-identical, which proves nothing. And most completing configs are still byte-identical to
  the unfixed tree even with thousands of straddling publishes, because decisions are eps-tied, so sweep a small kv_blocks x
  `max_concurrent_seqs_per_instance` grid against the `clean` extraction and report how many cells moved, not just the chosen one.
- 2026-11-29: `root` being "dirty with another session's rewrite" can go stale between the brief and the run: here the rewrite had
  been committed (155f16b) and `srl/` was clean, yet base still differed from the round's `head_at_open` by a few ms of span. Read
  `git rev-parse HEAD` and `git status --porcelain` at the base run, and keep the `clean` arm, because base vs head then carries the
  commit as well as the change under test.
- 2026-11-29: When the round's default-path contract is `identical`, `gates.py combine` MUST come back `ok` false: its
  `treatment_differs` gate fails on exactly the fields an identity contract asks to be equal, and `n_gated` drops that point.
  Read the per-field comparison as the contract verdict and say explicitly in the report that the failing gate is the
  contract holding, so the `ok: false` is not read as a defect.
- 2026-11-29: An engagement probe for a "the code forgot to take the max" bug is blind on the unfixed side: `_Drain.run`
  assigns `self.t = self.resume_at` before calling `_resume`, so a counter that asks "was the clock already past
  `resume_at` when the resume ran" reads 0 there by construction, while the fixed side reads the real count. Instrument
  the treatment tree and read the control's zero as the bug's signature, not as "nothing happens on base".
- 2026-11-29: A contract the brief expects to fail may hold, and a pass is not the end. Where a fix changes what a forecast prices, log
  every `select_context` and the `compare` name the strategy module imported, in both trees, and diff the logs: it shows whether
  the pricing moved, whether any comparison flipped, and why (a shift applied equally to every option cancels in `compare`).
  Then sweep a small kv_blocks x max_seqs x staleness grid against root, since one point can sit in an eps-tied region where the
  change is invisible and a neighbour does not.
- 2026-11-29: Verifying a `git archive` extraction against `git ls-tree` needs `ls-tree -z` and bytes paths: a non-ASCII filename is
  quoted in the text form and reads as a false mismatch.
- 2026-11-29: A forecast-accuracy filter of `n_priced_queued == 0 and n_placed_after == 0` keeps a few percent of the rows, and
  under hybrid some kept rows price an instance with nothing resident, which gives a gap of exactly zero by construction. Count
  distinct observations, not instance rows, and say how many survive.
