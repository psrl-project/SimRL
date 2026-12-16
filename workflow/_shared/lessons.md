# Shared lessons

Things any unit would otherwise rediscover: the environment, the tool harness, git and filesystem
and cache state, repo assets, and `srl/`-level API contracts. One bullet each, newest last, with the
date. **Never record result numbers.** Remove a bullet when it stops being true.

A bullet belongs here only if all three hold. Otherwise it stays in the unit's own `memory/lessons.md`.

1. Its subject is not a path under `workflow/<unit>/` or a script symbol that one unit owns.
2. Its subject is the environment, the harness, git, the filesystem, a cache, a repo asset, or an
   `srl/` API contract. It is not a metric, gate, bound or step that one unit defines.
3. A third unit doing a different job would hit it too.

When in doubt, keep it local. A bullet shared by mistake reads as a general rule when it is one
unit's caveat, which costs more than a duplicate.

A bullet that splits across the line goes in two places: the mechanism here, one line in the unit
that points back. Do not re-date a moved bullet; the date is its identity.

- 2026-10-20: Launching two `ProcessPoolExecutor`-based sweep scripts against the same psrl
  editable install at the same time intermittently raises `ModuleNotFoundError:
  psrl.workers.ps.staleness` in one of them (the other finishes clean). Not reproducible when
  rerun alone immediately after. Treat it as sweep-launch contention, not a real import gap, but
  don't run two of these sweeps concurrently on the same host without a retry plan.
- 2026-10-21: A single `sleep N` with `N` above ~115s in the Bash tool gets killed by the tool's
  own 2-minute default foreground timeout (exit 143), independent of whether the background job
  it's waiting on is still healthy. Poll a long-running background sweep with repeated short
  (<120s) `sleep` calls, not one long one.
- 2026-10-21: Sourcing `env/simrl.sh` and then running python must happen in the *same* Bash tool
  call — the tool resets shell state between calls, so a `conda activate` from one call is gone by
  the next and bare `python`/`psrl` imports silently fall back to the wrong interpreter (surfaces
  as `ModuleNotFoundError` for a submodule, e.g. `psrl.workers.ps.staleness`, not an obvious env
  error) rather than failing to find `python` at all.
- 2026-10-22: Running a unit's script directly puts that unit's `scripts/` directory at the front
  of `sys.path`, so a sibling file named like a standard-library module shadows it, and a later
  `import subprocess` or `import matplotlib` can resolve to that sibling instead and break. For an
  ad hoc driver that needs a sibling script (hit again on 2026-10-24 via `sys.path.insert` +
  `import replay`), load it with `importlib.util.spec_from_file_location` and never touch
  `sys.path`; `rerun.py` and `workflow/validate/scripts/collect.py` have no cross-file imports of
  their own, so that works for both.
- 2026-10-24: `FixedTrainingCost`/`FixedTrainingLatency` raises `ValueError` on `latency_s <= 0`
  (`srl/cost/training/fixed.py`). To isolate a pure-rollout span (no training/sync tax) use a
  negligible positive epsilon (e.g. `1e-6`), not `0.0`. `FixedSyncCost` has no such floor and
  accepts `0.0` directly.
- 2026-10-26: `preflight.py`'s `run_sim.environment_home()`/`activate_environment()` expect
  `SIMRL_ENV_HOME` to point at the directory that HOLDS `env/simrl.sh` (one level above this
  repo checkout), not at the repo root itself. Pointing it at the repo root raises
  `Environment script not found` as a blocking error even though the real env script
  (`/.../lhy/env/simrl.sh`, outside the repo) sourced fine in the same shell.
- 2026-10-26: `outputs/profile/<model>/kernel_tp{N}/kernel/h20/attention/{flashinfer,vllm}/<version>/`
  missing `floors.json` (present for other families like `collective`/`elementwise` in the same
  `kernel_tpN` root) is easy to miss because the run still completes and only logs a warning
  per op, not a hard failure. Check with `find <root> -iname floors.json` against a sibling TP
  degree's tree before trusting any attention-heavy prediction at that TP; `srl-profile kernels
  fit-floor --config <the tp's own profile yaml>` regenerates it in place from the existing
  parquet tables (no new profiling run needed).
- 2026-10-27: `$HOME/.cache/srl/kv_capacity.json` is keyed by (model, tp, `max_model_len`, gpu
  util), not just model/tp. A new `MAX_PROMPT_LENGTH`+`MAX_OUTPUT_LENGTH` combination the cache
  has never seen (e.g. a new workload variant) is a cache miss and triggers a real
  `vllm.LLM(load_format="dummy")` probe. Launching several points that share a brand-new
  `max_model_len` in parallel starts that many real vLLM engines on the same GPU at once (each
  requesting `gpu_memory_utilization=0.9`), which is the same "parallel vLLM servers contaminate
  each other" failure mode as a real-engine benchmark. Run the first point of any new
  length-cap combination alone to populate the cache, then parallelize the rest once the probe
  has written its entry -- cheap simulation-only reruns of an already-cached combination are
  fine to parallelize freely.
- 2026-10-27: `JsonlStore(output_dir)` writes `output_dir/*.jsonl` directly -- it does not nest
  under a `logs/` subdirectory. That nesting convention belongs to `simulate.sh`'s own CLI
  wrapper, not to `JsonlStore` itself. Passing a path built on the `logs/`-nested assumption to a
  driver that instantiates `JsonlStore` directly (bypassing `simulate.sh`) raises
  `FileNotFoundError`; pass the directory itself.
- 2026-10-27: Judge a long background sweep by the OS process, not by its output or by a
  subagent's self-report. Two shapes look like a stall and are not. A driver that writes its
  `summary.json` only once, at the end, leaves hours with no new bytes on disk. A driver that
  builds every arm first and prints gate results in a second loop emits none of its per-row
  lines until every simulate call is done. Check the python pid with `ps aux`: a healthy run's CPU
  time tracks wall clock roughly 1:1, a hung one's stops climbing while wall clock keeps going.
  For progress, count completed `tqdm` 100% terminations in the log. A single run can emit two
  near-identical 100% substrings, an instantaneous-rate one and a final-rate one sharing the same
  `t=` value, so the count is not an exact per-run multiple. A dispatched subagent can be
  correctly waiting on its own spawned child process with nothing new to say.
- 2026-10-27: A sweep's per-row result schema is not guaranteed to match the field name used
  elsewhere in the same codebase for the same concept. Confirm a field name against one real
  row's own keys before writing a verification script around it. A wrong assumed name silently
  filters to an empty set rather than raising, which reads as "zero gated rows" instead of
  "wrong key".
- 2026-10-27: A driver that loops over many points/arms in ONE long-lived process (`build()`
  called repeatedly, no subprocess-per-point) freezes whatever `srl` module state existed at
  process start. Later on-disk edits to `srl/` from a concurrent session have zero effect on it.
  A replay attempted afterward in a fresh process is NOT protected this way and silently picks up
  whatever is on disk at replay time. Real cause of a fidelity-gate failure: a concurrent,
  uncommitted edit to `srl/simulator/simulator.py` added a new `SimConfig` field whose default
  flips ingress-admission behavior, landing on disk mid-sweep. The sweep's frozen process never
  saw it, a later fresh-process replay did, and `mean_concurrency` and `fleet_idle_frac` (far
  more than `span`) diverged. Before reading a replay-fidelity mismatch as non-determinism or a
  different physical node, check `git status --short` and `ls -la --time-style=full-iso` on
  every module the driver's `build()` imports against the sweep's own start and end wall-clock
  window. It is cheap, and it was the cause here; telemetry on/off, `PYTHONHASHSEED` and a
  rebuilt native `.so` were each ruled out first and none of them is where to look first. The
  fix is to pin every config field `build()` depends on explicitly, rather than rely on what a
  dataclass default happens to be at call time.
- 2026-10-28: If the checkpoint at `rollout_cost.model_path` disappears, `resolve_kv_blocks`
  misses `~/.cache/srl/kv_capacity.json` and tries to launch vLLM. The cache key is
  `checkpoint_fingerprint` (config.json + safetensors index size), not the path, so any copy with
  the same files hits the same entry. Verify with a control run before trusting it.
- 2026-10-28: To inject an env-gated counterfactual into a run without editing `srl/` (for
  example `pause_mode=in_place` or a scaled `kv_blocks`), put a `sitecustomize.py` on
  `PYTHONPATH`. Patch `Simulator.__init__`, not `srl.cli.main`: `python -m srl.cli.main` executes
  a fresh `__main__` copy that ignores patches to the imported module.
- 2026-10-28: `examples/simulate/staleness_throughput` sweeps suppress `instance` and
  `rollout_step`, so they have no fleet telemetry. A replay through the same `common.sh` +
  `psrl_aligned.sh` with `EXTRA_OVERRIDES` minus the `+log_exclude` reproduces `request.jsonl`
  and `train.jsonl` byte for byte, which is the fidelity gate for these rows.
  Compare the `log_telemetry=false` entry below: that one diverged by a large margin on another
  workload, so whether a sweep-versus-replay logging difference changes the result is something
  to measure per workload, not assume either way.
- 2026-11-06: `log_telemetry=false` is NOT a free speed knob. It makes
  `SimTelemetry.instance_stream_suppressed` true, which sets `batches_iterations` on every
  `RolloutComponent`, and the batched path is measurably not equivalent to the per-event one:
  on `swe_gym_aligned.sh` the same control arm spans 16049.7 s with telemetry off and 11367.4 s
  with it on, and `round_robin` moves 15332.0 -> 11341.0. Any sweep that toggles telemetry to
  go faster is measuring a different simulator. Leave it on and pay the wall clock.
  The trigger is wider than the flag. `SimTelemetry._suppressed` is `store is None or
  store.excluded(stream)`, so `store=None` and `exclude=("instance",)` let the engine batch too, even
  with `log_telemetry=True`. Writing `instance_detail` keeps it unbatched.
  Re-measured 2026-11-09 against the real `psrl` policy, with the batching confirmed on for the
  logging-off arms: `swe_gym_aligned.sh` (1280 requests, span 10668 s) and a dozen smaller scenarios,
  four of them aborting or preempting, were bit-identical, and the `request` and `train` streams were
  byte-identical. The 41% above predates the instance-clock fix and has not been reproduced since,
  but whether that fix removed it is unconfirmed, because the history is one squashed commit. Batching
  is the faster path, so a sweep should log nothing and rely on the replay's `fidelity` check.
- 2026-11-06: Hydra cannot override a key inside an empty dict from the YAML defaults:
  `rollout.session_scheduler_args={a: 1}` fails with "Could not override", and only the
  per-key form `+rollout.session_scheduler_args.a=1` composes. Same for
  `rollout.router.strategy_args`.
- 2026-11-16: `rollout.kv_blocks` (or a probed `capacity_tokens`) is a measured physical capacity
  tied to the GPU count one instance spans, not a model-level constant. A value probed at TP=N
  (`examples/profile/kv/kv_capacity.sh`) applied unchanged to a TP=M point silently over- or
  under-credits that point's real KV pool -- `SimConfig` accepts any int, no warning. Before
  comparing across TP degrees (or any other knob that changes GPUs-per-instance), probe or derive
  KV capacity per degree; do not reuse one degree's measured value for another.
- 2026-11-16: A grid of independent `build -> run` points gains nothing from a plain `for` loop on
  a real-engine workload -- one 12-point sweep ran ~2 hours on a single core of a 384-core shared
  host. `workflow/validate/scripts/parallel.py` now provides `run_grid` for this; its default
  worker count is deliberately conservative (not core count), see its module docstring. Related to
  the `ProcessPoolExecutor` import race recorded above -- more simultaneous worker starts make that
  race more likely.
- 2026-11-17: The conda environment's editable install maps `srl` to one fixed directory, and its import hook
  runs after `sys.path`. A script started by path, from any directory, and an in-process
  `validate` driver import that directory whatever checkout the caller is in. Only `PYTHONPATH=<tree>`,
  `python -m` or `python -c` from the repository root, or `pytest` under this repository's `pythonpath`
  setting, change it. Run workflow commands through
  `python workflow/_shared/scripts/workspace run <workspace|root> --`, with every arm of a comparison in one workspace
  (`run --commit` and `pin.py snap` no longer exist), and check `srl.__file__` before trusting a result from a
  worktree. Do not reinstall the package to fix it, which repoints every concurrent session.
- 2026-11-19: `srl-profile kernels holdout --fraction 1.0`'s leave-one-out MRE can get WORSE after
  deliberately adding grid points to bracket a known hard discontinuity (e.g. a GPU
  occupancy/wave-count step) tightly on both sides. Holding out either of the two
  now-adjacent-in-log2-space points leaves the OTHER one as its only close neighbor, and that
  neighbor sits on the wrong side of the real step -- the leave-one-out test is adversarial
  specifically for a point whose closest neighbor is a deliberate same-axis bracket across a
  discontinuity. This does not mean real queries got worse. Check directly instead: call
  `table.grid(slice_key, sol_fn).utility(coords)` (not `evaluate_holdout`) at off-grid integers on
  both sides of the boundary and confirm each lands near its own regime's measured cluster, not
  blended across it. Trust that direct check over the holdout gate number for any grid that
  intentionally brackets a known step.
- 2026-11-23: `tier_check.py check` can flag a file as a tier-2 violation that the current agent
  never touched, if a different concurrent session committed changes to the shared main checkout
  after the snapshot was taken -- it diffs file content against the snapshot, not authorship.
  Before assuming the flagged change is your own: `git status --short` on the flagged paths (clean
  means no uncommitted diff) and `git log` for commits newer than the snapshot. Clean status plus
  new commits in that window means someone else's committed work, not yours; do not revert it.
- 2026-11-23: `workspace run root`'s own code fingerprint is a whole-tree hash, not a hash scoped to
  `srl/` plus the command's own script. Two `run root` invocations of the same comparison, back to
  back, got two different fingerprints because a concurrent session committed to
  `workflow/validate/scripts/gates.py` and `workflow/validate/experiments/smoke.py` in between --
  files neither arm's driver imports, and `srl/` itself was untouched (confirmed with
  `git show --stat <commit>` on every commit that landed in the window). The mismatch is real by
  the letter of "same fingerprint," but is not evidence the two runs saw different simulator code;
  check which paths actually changed before treating a fingerprint mismatch from a `root` run as a
  same-code violation, and prefer a dev workspace for any multi-arm comparison so this can't happen.
- 2026-11-23: The "prefer a dev workspace" advice above does not apply when the change under test is
  itself uncommitted in the main checkout. `workspace new --from root` forks a branch at `git
  rev-parse HEAD` via `git worktree add` (`workspace/dev.py::new_dev`/`_fork_source`) -- it carries
  none of root's uncommitted paths, and warns exactly that ("the main checkout holds N uncommitted
  paths the new workspace does not get"). Testing an uncommitted `srl/` edit has to run in `root`
  itself (`run root`, AGENT.md's documented case for "the main checkout as it stands is what is
  compared"), accepting the whole-tree-fingerprint false positives the entry above describes, not a
  dev workspace -- a dev workspace there would silently test the *last committed* tree, not the
  change actually under test.
- 2026-11-24: A router strategy with `python_engine_only = True` (`colocate_observer`, `slack_lane`, `inventory_deadline`) makes
  `backend=auto` resolve to the native Python engine, while `request_num_balance` resolves to the C++ engine
  (`srl/component/rollout/backend.py:build_rollout_fleet`). An on/off comparison of such a strategy against the default
  therefore compares two engines unless both arms pin `backend=native`.
- 2026-12-11: **Pin `backend="cpp"` for every simulator run whose components allow it.** A driver
  copied from a study whose launch script passed `--backend cpp` can default to the Python engine
  and silently cost an order of magnitude in wall time without changing a number. Measured on the
  same point (Qwen3.5-9B, TP1, b16, 2 versions, thunder, kv0.6): native 275.6 s vs cpp 18.0 s
  (15.3x), and the two JSON rows are bit-identical (span 2586.1562601376713, tokens, concurrency,
  preemption count all equal). The 4-version b64 points that took 1.5 h on native finish in 5-8 min
  on cpp. Native is only *required* for components that declare `python_engine_only = True`
  (`inventory_deadline`, `slack_lane`, `colocate_observer`, `latest_deadline`, `dynamic_parallel`);
  agent session schedulers (`thunder_agent_original`, `forecast_admit_agent`, `shadow_length_agent`)
  and `session_pinned` do not, and `backend="auto"` resolves to cpp for them. Before a sweep, read
  the driver's default and pass the backend explicitly; after a suspiciously slow point, compare
  `wall_s` for one small point on native vs cpp and check the row matches exactly.
