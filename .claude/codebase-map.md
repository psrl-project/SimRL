# Codebase Map

## System Architecture

SimRL is a discrete-event simulator for async disaggregate RL training. It is organised in three
layers with a versioned on-disk seam between each pair.

Measure: `srl/profiler/` drives vLLM, Megatron-Bridge, an FSDP2 launcher or individual CUDA
kernels and normalises what it observes into `ProfileRecord` JSONL (`schema.py`, `io.py`) or
kernel parquet (`kernel/measurements.py`). Adapters record and never model.

Model: `srl/cost/` turns those records into predictions. Fitted models (`roofline`, `psrl`,
`distserve`, `hydraulis`, `fsdp`) write a `CostArtifact` (`cost/artifact.py`). Composed models
(`ComposedRollout`, `ComposedTraining`) sum measured kernels through `cost/kernel/database.py`.
Models interpolate and never measure.

Simulate: `srl/simulator/` drives one unified event queue (`Simulator._run_engine`) over admit ->
dispatch -> generate -> complete -> select batch -> recompute + train + sync -> publish, under one
of thirteen typed policy presets, asking the cost models for every step. Three kinds of component
share that queue: a `RolloutInstance` per fleet member, the single `TrainingSystem`, and the
single `AgentProxy` (multi-turn tool-call park/resume). `srl/component/` holds all three plus the
per-stage cost model wiring, `srl/policy/` the staleness presets, `srl/workload/` the request
source (single-turn and agentic), `srl/forecast/` what a scheduler may predict ahead of time,
`srl/diagnosis/` what a finished run can be shown to have done after the fact, `srl/telemetry/`
and `srl/visualizer/` the outputs, and `srl/cli/` the nine console scripts.

The rollout engine has two interchangeable backends: `PythonRolloutInstance` in Python and
`CppRolloutInstance` in `component/rollout/engine_cpp/` (C++, pybind11), selected by the
`Simulator(backend=...)` argument (`auto`, `cpp`, `native`). The C++ module is built to
`srl/_engine_cpp*.so`. A feature that needs Python-only request state forces `native`, and
`Simulator` raises if `cpp` is requested anyway: `python_engine_only_components` returns the
configured router strategy or eviction that declares `python_engine_only` (`inventory_deadline`,
`slack_lane`, `latest_deadline`), plus `"dynamic_parallel"` whenever a `SlotFleet` is in play.
Agentic trajectories are not on that list. Both backends run them and
`tests/test_agentic_simulator.py` asserts identical results.

`srl/component/coordinator/` owns every GPU consumer's lifecycle. A `PodTable` states the pod
budget and the legal shapes, and an `Assignment` gives each rollout instance and the training
singleton the pods it claims at one version. Whether the two sides are disaggregated, colocated
or partially overlapping is then a set query, not a mode. `SimConfig.placement.shared_gpus`
says how many of rollout's leading GPUs training also claims, and `SimConfig.lifecycle_cost` prices
each side's sleep and wake. Claims normally stay fixed for the run, and with
`SimConfig.elastic` enabled a planner may propose a new version, which `Simulator` runs as
sleep, install and wake. `Coordinator` is a fourth queue participant
(`ComponentKind.COORDINATOR`): `plan_serving`/`apply` turn a target awake set into
`WAKING`/`SLEEPING` states with per-resource `ready_at`, and its own event flips them at that
instant. Sleep strictly precedes wake on a shared GPU by construction. `Router` reads routability
from it (`routable=coordinator.is_routable`), so there is one authority and no `Router.awake` field.

`srl/simulator/dynamic_parallel/` adds a second fleet shape on top: a `SlotFleet` of fixed-identity
TP slots whose awake subset a `ReshapePlanner` changes mid-run. Setting `SimConfig.dynamic_parallel`
makes `Simulator.__init__` build the `SlotFleet` in place of the static instance list, and
`_run_engine` calls `_maybe_reshape` after every batch-ending completion. A reshape is an ordinary
coordinator transition, so it can run alongside training sharing some of the same GPUs. The shipped
planner (`resident_threshold`) merges and splits same-degree sibling slots on a per-slot
resident-count threshold.

`Simulator._start_training` consumes a batch, then asks the coordinator for training's GPUs; the
step is priced at its wake completion (`_begin_training_step`), so its train row covers training
alone. `_publish_weights` hands the GPUs back before staging, so interrupted partials and the new
batch are placed together, oldest version first. Every applied change writes a `transition` row and
per-resource `lifecycle` rows (`srl/telemetry/offline.py:offline_windows` derives each instance's
offline stretches from them), which the plot, the timeline's `offline` phase, the brief and
`srl-compare`'s offline fraction read. A strategy with `bind_runtime` is refused only when training
takes every rollout GPU, where its forecast would be wrong.

Configuration is Hydra: structured dataclasses in `config/schema.py`, typed policy presets in
`config/policies/`, YAML defaults in `config/defaults/`, overrides via `srl key=value`.

`deprecated/` is an archive. It is not packaged, not collected by pytest and not importable.
`workflow/` holds two agent-oriented units, `validate/` (does a change improve end-to-end
performance, from real simulator runs) and `analysis/` (where did a finished run's span go,
diagnosed from telemetry, never re-simulated) -- renamed from the single `workflow/validate_performance/`
directory this file used to describe.

## Directory Tree

```
srl/
├── __init__.py
├── _logging.py              # srl_logger, SIMRL_LOG_LEVEL
├── _vllm_server.py          # VLLMServer: shared workload collection server
├── _engine_cpp*.so          # Committed build of engine_cpp (CPython 3.12, linux x86_64)
├── buffer/
│   └── queue.py             # CompletionBuffer and friends, between pipeline stages
├── cli/                     # The nine console scripts (see pyproject.toml [project.scripts])
│   ├── main.py               # srl: Hydra entrypoint, runs a simulation end to end
│   ├── profile.py             # srl-profile: YAML-driven vLLM / Megatron-Bridge / FSDP profiling
│   ├── regress.py             # srl-regress: fit rollout/training cost artifacts from profile JSONL
│   ├── plot.py                 # srl-plot: re-render plots from a prior run's logs, no re-simulation
│   ├── psrl_plot.py            # srl-psrl-plot: convert+plot a real PSRL run's logs
│   ├── verl_plot.py            # srl-verl-plot: convert+plot a real verl separate_async run's telemetry
│   ├── staleness_plot.py       # srl-staleness-plot: draw a staleness-throughput sweep from finished runs
│   ├── compare.py              # srl-compare: scalar sim-vs-real error report, no plotting
│   └── workload.py             # srl-workload: collect/validate joint grouped workload traces
├── component/               # One subpackage per RL-loop participant, all wired into Simulator
│   ├── agent/                # Multi-turn agentic trajectory orchestration (new)
│   │   ├── trajectory.py        # Trajectory, PendingToolCall: one response's full multi-turn container
│   │   ├── proxy.py             # AgentProxy, AgentEvent: the shared-queue participant, also the
│   │   │                        #   session router for session/'s hang/continue policy (new)
│   │   └── session/             # Session schedulers: hang/continue, PSRL's own vocabulary (new)
│   │       ├── base.py              # SessionScheduler, SESSION_SCHEDULER_REGISTRY, register_session_scheduler,
│   │       │                        #   build_session_scheduler. Importing the package registers both
│   │       ├── passthrough.py       # passthrough (default, hangs nothing)
│   │       ├── thunder_agent.py     # thunder_agent, PSRL's corrected variant of the paper's policy
│   │       ├── thunder_agent_original.py  # thunder_agent_original: the paper's own algorithm,
│   │       │                              #   first placement included; needs the paired strategy
│   │       └── shadow_length_agent.py # shadow_length_agent: the same policy pricing each session
│   │                                  #   by its planned next turn under an explicit watermark
│   ├── recompute/cost.py    # Fixed, Analytical, TrainingForward recompute models
│   ├── rollout/
│   │   ├── backend.py        # RolloutBackend protocol, build_rollout_fleet (one place a fleet is built)
│   │   ├── engine/           # The Python engine
│   │   │   ├── request.py       # Request, Segment, ReqStatus (shared vocabulary)
│   │   │   ├── instance.py      # PythonRolloutInstance: continuous batching, KV, preemption
│   │   │   ├── event.py         # EventKind, EngineEvent
│   │   │   ├── state.py         # StepStat, InstanceLoad, InstanceView, TrajView, traj_view
│   │   │   ├── snapshot.py      # record_request: what an event must register to reverse
│   │   │   ├── eviction/        # Which resident pays when a decode step cannot fund its token
│   │   │   │   ├── strategy.py      # EvictionStrategy, EVICTION_REGISTRY, register_eviction,
│   │   │   │   │                    #   build_eviction. Importing the package registers all
│   │   │   │   ├── vllm_lru.py      # vllm_lru (default)
│   │   │   │   ├── longest_ctx.py   # longest_ctx
│   │   │   │   ├── shortest_ctx.py  # shortest_ctx (new)
│   │   │   │   └── latest_deadline.py  # latest_deadline
│   │   │   ├── kv/              # KV block pool, a state machine
│   │   │   │   ├── block.py         # KVBlock
│   │   │   │   ├── free_list.py     # LRU queue of unheld blocks
│   │   │   │   ├── lineage.py       # Block hashes from workload provenance
│   │   │   │   ├── pool.py          # BlockPool
│   │   │   │   └── manager.py       # KvCacheManager, what PythonRolloutInstance talks to
│   │   │   └── undo/            # Reversible mutations for speculative events
│   │   │       ├── protocol.py      # The reversible-mutation protocol
│   │   │       ├── entries.py       # Captured-old-value shapes
│   │   │       └── log.py           # UndoLog for one event
│   │   ├── engine_cpp/       # C++ engine (pybind11), built to srl/_engine_cpp*.so
│   │   │   ├── CMakeLists.txt, bindings.cc  # exposes CppRolloutInstance, CppRequest, CppSegment, ...
│   │   │   ├── include/engine/  # block, cost_model, event, free_list, instance, kv_manager,
│   │   │   │                    #   lineage, pool, request, undo, version
│   │   │   └── src/             # cost_model, free_list, instance, kv_manager, pool, request,
│   │   │                        #   smoke, undo
│   │   └── router/           # Cross-instance routing: dwell queue + strategies
│   │       ├── request_queue.py # RouterQueue, SortKey (one heap per version)
│   │       ├── strategy.py      # RoutingStrategy, RoutingContext, STRATEGY_REGISTRY,
│   │       │                    #   register_strategy, build_strategy, optional-hook dispatch
│   │       ├── router.py        # Router (queue + AdmissionGate + dispatch)
│   │       └── strategies/      # Importing the package registers every strategy (13 total)
│   │           ├── request_num_balance.py  # default
│   │           ├── round_robin.py, random_choice.py
│   │           ├── kv_cache_aware.py, prefix_aware.py, throughput_balance.py
│   │           ├── cache_aware_v1.py       # (new) ported from PSRL's smg cache_aware_v1 policy
│   │           ├── length_aware.py         # group ordering + predicted-load placement
│   │           ├── inventory_deadline.py   # forecasts each option against forecast/plan.py
│   │           ├── length_lane.py          # (new) lane placement keyed on predicted length
│   │           ├── slack_lane.py           # (new) lane placement keyed on deadline slack
│   │           └── tier_threshold.py       # (new) tiered placement for heterogeneous-TP fleets
│   ├── sync/cost.py         # Fixed and Bandwidth sync models
│   └── training/
│       ├── __init__.py       # Namespace only, the training cost models live in cost/training/
│       └── system.py         # TrainingSystem, TrainEvent: the shared-queue training-step participant
├── config/
│   ├── __init__.py          # register_configs() for the Hydra ConfigStore
│   ├── schema.py            # SimulateConfig and its blocks
│   ├── policies/            # One typed preset per system: 13 modules, PRESETS, preset_config
│   └── defaults/
│       ├── simulate.yaml
│       ├── policy/          # 13 YAML files, one per preset
│       ├── rollout_cost/    # roofline, psrl, distserve, composed
│       ├── training_cost/   # fixed, analytical, linear, hydraulis, fsdp
│       └── workload/        # uniform, normal, bimodal, lognormal, powerlaw, dapo_trace, agentic_trace
├── cost/
│   ├── artifact.py          # CostArtifact, ArtifactEntry, FitMetrics
│   ├── kernel/              # Kernel cost path, torch-free
│   │   ├── ops/             # One class per op. Importing the package fills OP_REGISTRY
│   │   │   ├── base.py        # KernelOp protocol, OP_REGISTRY, op_for/ops_for_family/
│   │   │   │                  #   families/ops_in
│   │   │   ├── gemm.py, attention.py, attention_training.py, elementwise.py, collective.py,
│   │   │   │   gdn.py, moe.py, optimizer.py   # moe.py is new
│   │   ├── database.py      # Query dataclasses, KernelDatabase (SOL / interpolated utility)
│   │   ├── floor.py         # fit_floors, fit_floors_report, load_floors, write_floors
│   │   ├── hardware.py      # GpuSpec, gpu_slug, load_gpu_spec, data/gpu_specs.yaml
│   │   ├── holdout.py       # evaluate_holdout, holdout_report, bracketing_indices
│   │   ├── interp.py        # UtilitySample, UtilityGrid, KernelCoverageError
│   │   ├── model_ops.py     # ModelOps: a checkpoint's per-step op list, sharded for one TP
│   │   ├── sol.py           # SOL formulas, SolComponents, FALLBACK_FLOORS_S
│   │   ├── surface.py       # UtilitySurface, PchipSurface, ShepardSurface, SURFACE_REGISTRY
│   │   ├── table.py         # KernelTable (load, slice, dedupe)
│   │   └── validate.py      # load_baseline, score_model (ComposedRollout vs vLLM JSONL)
│   ├── rollout/
│   │   ├── __init__.py      # ROLLOUT_MODEL_REGISTRY
│   │   ├── base.py          # RolloutCostModel ABC, RolloutWorkload
│   │   ├── roofline.py      # UnifiedRoofline, LinearLPS
│   │   ├── psrl.py          # PSRLFitted
│   │   ├── distserve.py     # DistServe
│   │   ├── composed.py      # ComposedRollout
│   │   ├── advance.py       # Closed-form decode advance (crossing_step, elapsed, steps_within)
│   │   ├── segment.py       # LatticeIntegrator
│   │   ├── kv_cache.py      # KvCacheGeometry, kv_blocks_from_memory, parameter_bytes_from_checkpoint
│   │   ├── kv_probe.py      # probe_kv_capacity, KV capacity cache
│   │   ├── _fit.py          # RolloutSample, shared fitting helpers
│   │   └── plot.py          # plot_vllm_rollout_regression
│   └── training/
│       ├── __init__.py      # TRAINING_MODEL_REGISTRY (hydraulis, fsdp)
│       ├── base.py          # TrainingCostModel, latency/memory ABCs, TrainingWorkload
│       ├── analytical.py, fixed.py, linear.py
│       ├── fsdp.py          # FsdpTrainingCost, FsdpLatencyModel, FsdpMemoryModel
│       ├── fsdp_inventory.py
│       ├── hydraulis.py     # HydraulisTrainingCost (Megatron 1F1B)
│       ├── composed.py      # ComposedTraining (not in the registry)
│       ├── training_ops.py  # TrainingOps: kernel inventory, PLUMBING_LAUNCHES_PER_LAYER
│       ├── latency.py       # The shared four-term form and its diagnostics
│       ├── microbatch.py    # BatchingMode, MicrobatchPlanner, verl_workload
│       ├── inventory.py, activation.py, fitting.py, validate.py
├── diagnosis/                # Post-hoc diagnosis of a finished run. Reads telemetry, never simulates (new)
│   ├── __init__.py            # Entry points: request_phases, steps, staleness_breakdown, bounds
│   ├── timeline.py            # RequestTimeline, Phase, Check: reconstructs per-request phases from telemetry
│   ├── critical_path.py       # Decomposition, StepWait, decompose, steps: which request bound each training step
│   ├── fleet.py                # IdleWindow, InstanceImbalance: what the fleet was doing while the trainer waited
│   ├── pricer.py               # SoloPricer: prices a request as if it had an instance to itself
│   ├── bounds.py                # Bound, span_solo_all, span_tail_only: optimistic counterfactual spans
│   └── staleness.py             # StalenessBreakdown, staleness_breakdown: throughput by staleness level
├── forecast/
│   ├── drain.py             # InstanceForecast, DrainResult (replays one instance)
│   ├── fleet.py             # FleetForecast, forecast, estimate_queued, evaluate_placement
│   ├── lanes.py             # (new) LaneJob and lane placement: which instance an unplaced request goes to
│   ├── length.py            # LengthPredictor, OracleLength, NoisyOracleLength
│   ├── pipeline.py          # Pipeline, PipelineForecast, TrainState, compare, group_etas
│   ├── plan.py              # PlanSession (one dispatch burst)
│   └── snapshot.py          # Resident, Arrival, Interrupt, InstanceState
├── policy/
│   ├── base.py              # StalenessPolicy ABC, SimState, CompleteAction, Cancel
│   ├── ledger.py            # GroupLedger, GroupView
│   ├── registry.py          # POLICY_REGISTRY (12 policies)
│   ├── rules/               # Shared L1/L2/L3 primitives (admission, sampling, runtime)
│   └── psrl, areal, roll, slime, verl, verl_v1, skyrl, openrlhf, dressage, nemo_rl, trl,
│       prime_rl  # One module per system
├── profiler/
│   ├── schema.py            # ProfileRecord and its descriptors
│   ├── io.py                # read_records, write_records, profile_digest
│   ├── hf.py                # model descriptors from a checkpoint or YAML
│   ├── adapters/
│   │   ├── __init__.py      # Re-exports the CLI-safe surface of all three adapters
│   │   ├── base/            # run.py (run_candidate, read_status, OOM markers), sidecar.py
│   │   ├── vllm/
│   │   │   ├── config.py, prepare.py, execute.py, parse.py, collect.py
│   │   │   └── prefix_cache/  # probe.py (vLLM prefix-cache measurement), counters.py
│   │   ├── megatron/
│   │   │   ├── config.py, prepare.py, execute.py, launch.py, measure.py, collect.py
│   │   │   └── search_space.py  # ModelConstraints, TrainingCandidate, enumerate_training_candidates
│   │   └── fsdp/
│   │       ├── config.py, prepare.py, execute.py, launch.py, measure.py, collect.py, ulysses.py
│   │       └── search_space.py  # FsdpCandidate, enumerate_fsdp_candidates
│   └── kernel/
│       ├── config.py        # KernelProfileConfig, MeasurementConfig (torch-free)
│       ├── measurements.py  # PerfTableWriter (atomic parquet, columns from the op)
│       ├── introspect.py    # verify_shapes (meta-device module graph, torch inside)
│       ├── collective.py    # Multi-node collective driver (torchrun / ssh)
│       ├── collective_launch.py  # torchrun child, named as a string by collective.py
│       ├── grid/            # Which shapes a sweep enumerates. TORCH-FREE
│       │   ├── families.py      # ModelFamily, FAMILY_REGISTRY, imports every families_* module at its tail
│       │   ├── families_dense.py, families_hybrid.py, families_moe.py, families_qwen3_moe.py
│       │   │                    # hybrid/qwen3_moe are new (GDN hybrid attention, plain-MoE architectures)
│       │   ├── shape.py         # GemmShape
│       │   └── gemm, attention, attention_training, elementwise, gdn, moe, optimizer
│       ├── sweep/           # One *Sweep parsed from each op's YAML subtree. TORCH-FREE
│       ├── runner/          # The GPU measurement loops, torch imported inside run()
│       │   ├── base.py          # KernelRunner: time()/row(), not the loop
│       │   ├── attention.py, attention_training.py, gemm.py, elementwise.py, gdn.py, moe.py,
│       │   ├── optimizer.py
│       │   └── _vllm_attn.py, _flashinfer_attn.py  # backend probes
│       └── utils/           # timing.py (the one torch importer), model_dims.py, validators.py
├── simulator/
│   ├── config.py            # SimConfig, SimResult, clip_total_length, clip_agentic_trajectory
│   ├── simulator.py         # Simulator: _run_engine (the unified event queue), stage, dispatch, train, publish
│   ├── runtime.py           # SchedulingRuntime, the read-only facade for strategies
│   ├── report.py            # StalenessReport, summarize
│   └── dynamic_parallel/    # SlotFleet mid-round reshape (new), wired into Simulator
│       ├── plan.py             # DynamicParallelConfig
│       ├── planner.py          # ReshapeState, ReshapePlanner, ResidentThresholdPlanner
│       └── fleet.py             # SlotFleet: owns every slot's instance, reshapes through the coordinator
├── telemetry/
│   ├── levels.py            # (new) LEVELS = off/standard/full: which streams each telemetry.level writes
│   ├── manifest.py          # (new) write_manifest/read_manifest: <dir>/manifest.json for a run bundle
│   ├── store.py             # JsonlStore
│   ├── writer.py            # SimTelemetry (instance/*, opt-in instance_detail/*, rollout_step, gateway, request, train, agent), gated by telemetry.level and telemetry.exclude
│   ├── psrl_log.py          # convert_psrl_logs, extract_workload_trace
│   └── verl_log.py          # (new) convert_verl_logs: a real verl separate_async run's telemetry -> JsonlStore
├── visualizer/
│   ├── plots.py              # SimPlotter
│   ├── diagnosis.py           # (new) figures derived from srl/diagnosis outputs
│   └── staleness_sweep.py      # (new) stacked-bar staleness-throughput sweep figure
└── workload/
    ├── distributions.py     # uniform, fixed, bimodal, lognormal, normal, powerlaw
    ├── sequence.py          # GroupedSequence (new)
    ├── trace_io.py          # write_jsonl_trace, iter_trace_records (new)
    ├── stats.py             # summary_stats (new)
    ├── fit_core.py          # ContinuousFit, fit_continuous_family, sample_continuous_family (new)
    ├── trace.py             # RequestGroup trace read/write
    ├── grouped.py           # GroupedWorkload, the simulator's single-turn request source
    ├── fit.py               # Single-turn trace fitting
    ├── agentic/             # (new) Multi-turn agentic trajectory and collection
    │   ├── __init__.py
    │   ├── source.py         # AgenticTrajectory, AgenticWorkload, ToolTurn
    │   ├── trace.py         # Agentic trace I/O and serialization
    │   ├── fit.py            # Multi-turn trace fitting
    │   └── collect.py        # Parses psrl batch-rollout output into agentic source.py's dataclasses
    └── collect/             # (new) Shared workload collection
        ├── __init__.py
        ├── vllm.py          # Joint group collection against a served vLLM engine
        └── sharding.py      # Worker topology, shard merge, collection validation
deprecated/                  # Archive. Not packaged, not collected, not importable
workflow/                    # Agent-oriented workflow units
├── README.md                 # Conventions, the validate/analysis handoff contract
├── validate/                  # Decide whether a change improves end-to-end performance (renamed
│                               #   from workflow/validate_performance/)
├── analysis/                  # Diagnose where a finished run's span went (new unit)
└── _shared/                   # Lessons, permissions, and the scripts every unit shares
    └── scripts/
        ├── tier_check.py          # What a unit changed since a snapshot of the working tree
        └── workspace/             # Package, run as `python workflow/_shared/scripts/workspace <subcommand>`
            ├── __main__.py        # The command line: new, ls, check, candidates, note, run, merge, discard, allows
            ├── git.py             # git worktree mechanics: run git, file_lock, add and remove worktrees
            ├── identity.py        # Code identity: fingerprint, launch, launched_identity, code_root, same_code
            ├── registry.py        # WORKSPACES.md: parse, render, invariants. Never runs git
            ├── store.py           # Where workspaces live, registry load and save under the registry lock
            ├── placement.py       # What a workspace gets from its parent and the main checkout: copy_ignored, link_shared
            ├── summary.py         # What a workspace changed relative to a commit, read from git when asked
            ├── run.py             # run: a command in a dev workspace or root where it stands, live-run markers, fingerprint compare
            ├── guard.py           # Why a child cannot be forked, why a workspace cannot be merged, where an agent may write
            ├── dev.py             # Dev workspaces: new_dev, describe, check, candidates, note
            └── close.py           # merge and discard: close a leaf into its parent or remove its branch
scripts/                     # Standalone analysis scripts
examples/                    # profile/, regress/, simulate/, analysis/, visualize/, workload/ configs and arms
tests/                       # Flat. Prefixes group them (kernel_, engine_, training_, workload_, rollout_,
                              #   fsdp_, diagnosis_, kv_, forecast_, router_, policy_, dynamic_, ...)
```

## Running tests

`pyproject.toml` marks the invariant set `core` and runs it by default.

```bash
pytest                                         # The invariant set. About 20 minutes.
pytest -m ""                                   # The full suite. About 2 hours, run it before a merge.
pytest -m "" tests/test_workspace_registry.py  # One unmarked file on its own.
```

## Key Interfaces

### Request (`srl/component/rollout/engine/request.py`)
The unit of work every component handles. Import from the engine package:
`from ..component.rollout.engine import Request`. The C++ backend substitutes `CppRequest` with
the same attribute surface.
- `remaining`, `ctx`, `v_min`, `v_max` properties
- `add_tokens(version, n)`, which appends to the request's current `Segment`
- `staleness_true()`, `staleness_reported()`

### Trajectory (`srl/component/agent/trajectory.py`)
The full multi-turn container for one response, across every turn it takes, the thing a
`Request`'s `rid` identifies end to end. The rollout engine never sees this type: it only ever
operates on a bare `Request`, one turn's worth of live state at a time.
- `request: Request`, `pending_turns: list[ToolTurn]`, `tool_wait: PendingToolCall | None`
- `has_next_turn -> bool`: whether a turn ending here is a handoff rather than a real completion.
  A query, so the caller can tell those apart before changing anything.
- `begin_tool_call(now) -> None`: pops the next turn and parks, resetting `prefilled`
- `resume() -> None`: folds a returned tool call's output back into `request`

### AgentProxy (`srl/component/agent/proxy.py`)
The single agent-layer participant in `Simulator._run_engine`'s shared event queue, shaped like a
`RolloutInstance` on purpose: it contributes at most one speculative event (the earliest of a
pending tool-call return and the session scheduler's next tick) at a time, through the same
`Component` surface (`srl/component/base.py`). It has no `advance_to`: every pending call and the
armed tick both hold an absolute time, so there is no clock to fast-forward and alignment is a
rollout-instance operation.

Also the session router for `srl/component/agent/session/`'s pluggable hang/continue policy
(`SessionScheduler`), named and shaped after PSRL's own session router rather than ThunderAgent's
upstream vocabulary. A park already frees a trajectory's KV while keeping its hashes, so hanging a
session is not a KV release, it is admission control: withholding a resumed or new trajectory so a
held one's still-cached blocks are not evicted from under it.
- `accept(traj) -> None`: take over a trajectory whose call has already been started.
  Unconditional -- whether to hand off is `Trajectory.has_next_turn`'s question. Also applies a
  deferred hang mark here, PSRL's own `finally`-block conversion.
- `discard(rid) -> None`: this rid was written off, stop waiting for its call and forget its session
- `register_session(rid) -> None`, `end_session(rid) -> None`: start and stop tracking a trajectory
  as a session, independent of whether it has ever parked
- `apply_hang(sids) -> HangResult`, `apply_continue(pairs) -> list[Request]`: PSRL's
  `/control/hang` and `/control/continue`
- `speculate(version, bound=None) -> AgentEvent | None`, `commit() -> Request | None` (None when the
  session is hung, the trajectory moved to `hung` instead), `rollback() -> None`

### TrainingSystem (`srl/component/training/system.py`)
The single training-layer participant in the same shared queue, representing the training step
currently in progress if any. Unlike the other two kinds, its one event is never revised once
`start(deadline)` sets it, so `undo_last_event` asserts rather than no-ops. It has no `advance_to`,
for the same reason `AgentProxy` has none.

### RolloutCostModel (`srl/cost/rollout/base.py`)
- `predict(workload) -> float` (abstract)
- `decode_coeffs(n_d, ctxsum) -> (floor, alpha, beta)` (abstract)
- `step_time(n_tokens, t2, ctxsum, n_reqs=0, prefill_ctx=0.0)`
- `decode_segment_time`, `decode_steps_within`, `decode_saturated_steps`, `saturated`

### TrainingCostModel (`srl/cost/training/base.py`)
- `estimate(workload: TrainingWorkload, parallelism: TrainingParallelism) -> TrainingCostEstimate`
- `TrainingCostEstimate.latency_s`, `.peak_memory_bytes`, `.diagnostics`
- Fitted variants add `fit(records, ...)` and `from_artifact(path, **selectors)`. Unknown selectors
  raise.

### Training cost package layout (`srl/cost/training/`)
- `graph/`: backend-agnostic IR. `KernelNode` (query or duration, stream, phase, family,
  multiplier, `scale`), `TrainingGraph` (per-stream issue order as dependencies),
  `StreamScheduler` (list scheduling, critical path, slack), `GraphEvaluator` (typed query
  dispatch). `TrainingGraphLatencyModel` adapts a builder plus evaluator to `TrainingLatencyModel`.
- `fsdp/`: `ops.py` (`FsdpTrainingOps`), `builder.py` (`FsdpGraphBuilder`), `inventory.py`,
  `memory.py` (analytic live-set terms), `host.py` (`HostCalibration`), `cost.py`
  (`build_composed_fsdp_cost`), `fitted.py` (the regression `fsdp` model).
- `megatron/`: `ops.py` (`MegatronTrainingOps`, one pass per direction), `builder.py`
  (`MegatronGraphBuilder`, pp compute streams plus p2p handoffs, 1F1B order, recompute replay
  inside the backward), `composed.py` (`ComposedTraining` graph model), `cost.py`, `fitted.py`
  (`hydraulis`).
- Shared at the package root: `base.py`, `latency.py`, `fitting.py`, `inventory.py`,
  `activation.py`, `microbatch.py`, `validate.py`, and the constant/linear/analytic models.

### PythonRolloutInstance (`srl/component/rollout/engine/instance.py`)
Renamed from `NativeInstance`. The C++ backend's equivalent is `CppRolloutInstance`
(`srl/component/rollout/engine_cpp/bindings.cc`), selected by `Simulator(backend=...)`.
- `add_request(req, t) -> bool` (the authority on admission, while the router only gates eligibility)
- `advance_one_event(version) -> EngineEvent | None` with `undo_last_event()` or
  `commit_last_event()`. Exactly one of the two must follow. A snapshot left open outlives its event.
- `advance_to(t_limit, version) -> (completed, reached_limit)`
- `advance_iterations`, `run_until`, `step_time_delta`
- `abort_all(requeue)`, `cancel(reqs, keep_tokens, requeue)`
- `blocks_used()`, `free_blocks()`, `committed_blocks()`. A queued request holds no blocks yet, so a
  router comparing raw free blocks sees no difference between instances.

### Router (`srl/component/rollout/router/router.py`)
- `enqueue(reqs, t)`, `remove(reqs)`, `rekey(reqs)`, `release_group_pins(group_ids)`
- `dispatch(t) -> [(req, instance_id)]`. Runs only after a committed capacity release.
- `has_dispatchable()`. The engine loop must break out for this as well as for admission quota.
- `reclaim_preempted(t)` (vLLM's `preemption_notification_threshold`)
- `queue_len`, `queue_depths`
- Strategies are duck-typed beyond `select`: `narrow_candidates`, `allow_version_bypass`,
  `select_context`, `rank_queued`, `pick_queued`, `observe_enqueue`. `RoutingContext` carries the
  blocked versions, the fleet TP bounds and the clock.
- 13 registered strategies (`grep -rn "@register_strategy" srl/component/rollout/router/strategies/`):
  `request_num_balance` (default), `round_robin`, `random`, `kv_cache_aware`, `prefix_aware`,
  `cache_aware_v1` (new, ported from PSRL's smg policy of the same name), `throughput_balance`,
  `length_aware`, `inventory_deadline`, three lane/tier strategies: `slack_lane`, `length_lane`,
  `tier_threshold`, and `session_pinned` (an executor: places only the sessions the paired session
  scheduler pinned, and refuses to run behind an admission cap).

### EvictionStrategy (`srl/component/rollout/engine/eviction/strategy.py`)
4 registered strategies (`grep -rn "@register_eviction" srl/component/rollout/engine/eviction/`):
`vllm_lru` (default), `longest_ctx`, `latest_deadline`, and the new `shortest_ctx`.

### SessionScheduler (`srl/component/agent/session/base.py`)
Decides which agentic sessions `AgentProxy` hangs and continues. A scheduler is a pure function of
two snapshots, `InstanceCapacity` and `SessionInfo`, so it never touches the fleet, the router or
the proxy's own containers directly.
- `decide(instances, sessions) -> (session_ids_to_hang, [(session_id, continue_instance_id), ...])`
- `check_interval_in_ms`: how often `Simulator` ticks this scheduler. 0, `passthrough`'s value,
  means never.
- 4 registered schedulers (`grep -rn "@register_session_scheduler" srl/component/agent/session/`):
  `passthrough` (default, hangs nothing), `thunder_agent` (PSRL's corrected variant of the
  paper's hang/continue policy), `thunder_agent_original` (the paper's own algorithm:
  first placement, two-tier global BFD resume), and `shadow_length_agent` (the same policy with
  each session priced by `SessionInfo.remaining_gen` under an explicit occupancy watermark).
  The last two decide first placement, so both must be paired with `router.strategy:
  session_pinned`, which places only what the scheduler pinned.
- `decides_tool_return` / `admit_at_return`: a scheduler may also take over the engine's
  unconditional placement at a tool return. Only `shadow_length_agent` sets it today.

### StalenessPolicy (`srl/policy/base.py`)
- `admit_quota(st) -> int` and `peek_batch(st) / take_batch(st)` are abstract
- `on_admit`, `on_route`, `on_group_complete`, `on_batch_unavailable`, `on_publish`,
  `on_train_version_advance`, `on_interrupt`, `on_discard`
- `can_sample(st)`, `pause_mode(st)`, `will_sync_after_train(st)`,
  `rollout_version_after_train(st)`, `replacement_groups_on_drop`
- Preset knobs live on the dataclasses in `srl/config/policies/` and become a policy through
  `preset_config(cfg).build(max_inflight=...)`. `preset.horizon` and
  `preset.ingress_window_groups(batch_size)` reach `SimConfig`.

### Simulator (`srl/simulator/simulator.py`)
- `__init__(rollout_cost, policy, cfg, training_cost=None, sync_cost=None, recompute_cost=None,
  store=None, backend="native", rollout_costs=None)`
- `rollout_costs` (TP degree -> cost model) is required instead of `rollout_cost` when
  `cfg.dynamic_parallel` is set, since the fleet then spans multiple TP degrees.
- `run() -> SimResult`
- `_run_engine()`: the unified priority-queue loop, no parameters. Queue entries are
  `(time, ComponentKind, cid)` and `self.components[kind, cid]` resolves one; a rollout instance's
  `cid` is its own id, both singletons use 0. Returns when a batch is worth taking, when the
  training step publishes, or when the queue drains (which is normal, not a livelock).
- `_start_training(batch)` / `_finish_training(step)`: the two halves of a training step, split
  because it is priced when the batch is taken but reported when its deadline fires. The middle is
  the loop, which keeps generating -- that overlap is what makes the run async.
- `SimConfig` requires `group_size` to match `workload.group_size` (or `agentic_workload.group_size`
  when set).
- `SimResult`: `throughput`, `scg(s)`, `scg_count(s)`, `scg_curve()`, `staleness_report()`

### Coordinator (`srl/component/coordinator/`)
The authority on which GPU consumer may serve, and when.
- `PodTable(n_gpus, rollout_gpus, tp_degrees)`: the pod budget and the legal slot windows, plus
  `slot` / `is_slot` / `slots_of_degree`.
- `Assignment(version, claims, training_parallelism)`: tenant -> pods, with `claims_of`,
  `conflicts_of`, `is_awake_set_valid`, `describe` and the `static_assignment` /
  `slot_degrees_assignment` builders. Claims may overlap: that overlap is colocation.
- `Coordinator.plan(target)` validates the target awake set before anything mutates and returns a
  `Transition(to_sleep, to_wake, unchanged)`; `plan_serving(required)` derives a target that wakes
  exactly what conflicts with `required`. `apply(transition, t)` sets `SLEEPING`/`WAKING` with each
  tenant's `ready_at`, and `commit()` (its queue event) flips them. Lifecycle state is kept per
  pod and per tenant, so a handover can have a sleeper and a waker in flight on one pod.
- `plan_handover(target, serving)` returns a `Handover(sleep, assignment, serving)` without
  mutating, and `install(assignment, t)` adopts the new claims once every pod that changes owner,
  and every tenant whose claim changes, is asleep. Those two plus a wake are the only way a pod
  moves between tenants.
- `srl/simulator/elastic/` holds the `ElasticPlanner` protocol and `ElasticState`. With
  `SimConfig.elastic` enabled, `Simulator._maybe_elastic` asks the planner at three committed
  points and runs its answer as plan, sleep, install, wake. Disabled by default, and then never
  consulted.
- `LifecycleCost` prices the four operations; `Lifecycle` is the four-state enum.

### SlotFleet (`srl/simulator/dynamic_parallel/fleet.py`)
Owns every slot's `PythonRolloutInstance` for the whole run. Built once by `Simulator.__init__` when
`cfg.dynamic_parallel` is set, then reshaped by `Simulator._maybe_reshape` after a batch-ending
completion.
- `reshape(target, t) -> ReshapeResult`: aborts everything leaving the awake set (charging
  `reprefill_tokens` the same way a weight-update rebuild does), applies the transition through the
  coordinator, and hands the aborted requests and the applied transition back for the caller to
  re-enqueue and report.
- `instances` (fixed-length, position-equals-slot-id, awake or not), `awake_instances` (what the
  router may place work on), `awake_resources` (what the coordinator wants awake)
- The one shipped planner, `ResidentThresholdPlanner` (`srl/simulator/dynamic_parallel/planner.py`),
  merges same-degree sibling slots whose resident counts both drop below `merge_below` and splits a
  merged slot back down once its own residents exceed `split_above`.

### CostArtifact (`srl/cost/artifact.py`)
- `load(path)`, `save(path)` (atomic)
- `entry_for(parallelism, *, selector=None, ignore_pp=False)`. Exact match or `KeyError`.
- Entry fields: `coefficients`, `feature_ranges`, `train_metrics`, `validation_metrics`,
  `selector`, `diagnostics`

### SchedulingRuntime (`srl/simulator/runtime.py`)
Read-only facade for a routing strategy that declares `bind_runtime`: `now`, `train_version`,
`rollout_version`, `horizon`, `ingress_window_groups`, `inventory()` (psrl only), `cycle_time`,
`mean_cycle`, `train_state`, `instances`, `inflight`, `staged_groups`, `admitted_group_ids`,
`pending`, `queued`, `cost_model`, `instance_state`.

### `srl/diagnosis` entry points (`srl/diagnosis/__init__.py`)
Post-hoc diagnosis of a finished run: reads only the JSONL telemetry streams the run already
wrote, so a diagnosis never re-simulates and never changes what it measures.
- `request_phases` (`timeline.py`): reconstructs each `RequestTimeline`'s phases (`router_queue`,
  `engine_wait`, `prefill`, `reprefill`, `decode`, `weight_load`, ...) from the opt-in
  `instance_detail/N` stream (`telemetry.level=full`), cross-checked against the `request`
  stream it does not use to build phases.
- `steps` / `decompose` (`critical_path.py`): attribute each training step's wait to the request
  that bound it, the last member of that step's batch to finish.
- `idle_windows` / `instance_imbalance` (`fleet.py`): whether an idle window was fleet saturation
  (every instance busy) or missing work (empty router queue with idle instances).
- `span_solo_all` / `span_tail_only` (`bounds.py`): optimistic counterfactual spans that hold the
  consumed set and training durations fixed and remove only contention. An upper bound on what any
  scheduling change could still win, never a sufficient condition for one to win.
- `staleness_breakdown` (`staleness.py`): which staleness level produced each part of the run's
  generation throughput, tokens consumed per level plus tokens generated and discarded.
- `SoloPricer` (`pricer.py`): prices one request as if it had an instance to itself, the shared
  counterfactual both `bounds.py` and `critical_path.py` build on.

This is the purpose-reversal of `srl/forecast/`: `forecast` predicts ahead of time, inside a
running simulation, what a scheduler may act on. `diagnosis` explains after the fact, from a
finished run's telemetry, why it turned out the way it did. Neither package imports the other.

## Import Dependency Order

1. `_logging` (no internal deps)
2. `_vllm_server` (imports `_logging`). `profiler.schema`, `profiler.io` (import `_logging`). `cost.kernel.hardware`, `sol`, `interp`,
   `surface`. `workload.distributions`, `workload.trace`, `workload.collect.sharding`
3. `profiler.kernel.utils.{model_dims,validators}`, `profiler.kernel.sweep.*`,
   `profiler.kernel.grid.*` (depend on `profiler.schema`, and `grid.gemm` dispatches through
   `grid.families`, whose tail imports every `families_*` module). All must stay torch-free.
4. `cost.kernel.ops.*` (depend on `cost.kernel.{hardware,sol,interp}`. `ops/__init__` imports every
   op module, the only registration path. `parse_sweep` and `measure` import the profiler lazily).
   MUST stay torch-free.
5. `cost.kernel.{table,floor,holdout,database}` (depend on `ops.base`, and `floor` imports `holdout`
   lazily).
6. `cost.kernel.model_ops` (depends on `profiler.kernel.grid.gemm`, `cost.kernel.database`).
7. `cost.artifact` (imports `profiler.schema`). `cost.rollout.segment`, `cost.rollout.advance`.
8. `cost.training.{base,inventory,fsdp_inventory,latency,microbatch,fitting,activation}`.
   `cost.training.{analytical,fixed,linear,hydraulis,fsdp}`. `cost.training.composed` and
   `cost.training.training_ops`. `cost.training.__init__` (registry).
   `cost.training.validate`.
9. `cost.rollout.{base,roofline,distserve,psrl,composed}` (`composed` depends on
   `cost.kernel.database`, `cost.rollout.base`, `cost.rollout.segment`). `cost.rollout.__init__`.
10. `cost.kernel.validate` (depends on `cost.rollout.base`).
11. `component.rollout.engine.{request,event,state,snapshot,undo,kv,eviction}`. Importing
    `eviction` registers the strategies.
12. `component.rollout.engine.instance` (depends on the engine modules and `cost.rollout.advance`).
    `component.agent.session.*` (no internal deps beyond stdlib, imported by `proxy`, registers
    every scheduler). `component.agent.{trajectory,proxy}` (depend on `component.rollout.engine`,
    `workload.agentic` and `component.agent.session`). `component.training.system` (no internal
    deps beyond stdlib).
13. `forecast.{length,snapshot}`, then `forecast.{drain,pipeline,fleet,plan,lanes}`.
14. `component.rollout.router.*` (depends on the engine and `forecast.length`. `strategies/` imports
    `forecast` at module level, and importing the package registers every strategy).
15. `policy.base`, `policy.ledger`, `policy.rules`, `policy.*`, `policy.registry`.
16. `workload.sequence`, `workload.stats`, `workload.trace_io`, `workload.trace`,
    `workload.grouped`, `workload.fit_core`, `workload.fit`, `workload.agentic.source`,
    `workload.agentic.trace`, `workload.agentic.fit`, `workload.agentic.collect`,
    `workload.collect.vllm`, `workload.collect.sharding`.
17. `buffer.queue`.
18. `telemetry.store`, `telemetry.writer` (depends on the engine), `telemetry.psrl_log`,
    `telemetry.verl_log`.
19. `visualizer.plots` (depends on `telemetry.store` only). `visualizer.diagnosis` (depends on
    `diagnosis.*`). `visualizer.staleness_sweep` (depends on `diagnosis.staleness`).
20. `simulator.config` (depends on the engine, `workload.grouped`, `workload.agentic`).
    `simulator.report`. `simulator.runtime` (depends on `forecast`). `simulator.simulator`
    (depends on `component.agent`, `component.training.system`, `simulator.dynamic_parallel`
    when `cfg.dynamic_parallel` is set). `simulator.dynamic_parallel.{plan,planner,fleet}`.
21. `diagnosis.{timeline,pricer}`, then `diagnosis.{critical_path,fleet,staleness}`, then
    `diagnosis.bounds`, then `diagnosis.__init__`. Depends only on `telemetry.store` and stdlib,
    never on `simulator` or `component`.
22. `config.policies.*` (import the policy classes). `config.schema`. `config.__init__`.
23. `profiler.hf`, `profiler.adapters.base`.
    `profiler.adapters.fsdp.search_space`, `profiler.adapters.megatron.search_space`.
    `profiler.adapters.{vllm,megatron,fsdp}`. `profiler.adapters.__init__`.
24. `cli.*`, with `cli.main` on top of almost everything.

Two cycles are deliberate and confined to torch-free modules:

- `cost` imports `profiler.schema`, `profiler.io`, `profiler.hf`, `profiler.kernel.grid` and
  `profiler.kernel.utils.model_dims`, while `profiler.adapters` calls the cost fitters. The
  modules `cost` imports must stay free of `torch` and vLLM,
  `tests/test_kernel_package_imports.py` enforces that module by module.
- `component.rollout.router.strategies` imports `forecast`, and `forecast.fleet`/`plan`/`lanes`
  import the engine's request views. `forecast.snapshot` reads an instance through `TrajView`, so
  the forecast cannot mutate either backend.

`srl.diagnosis` reads `psrl.workers.ps.staleness` (`cadence.py`) and `srl.forecast.lanes` does too,
an external dependency on the real psrl package's staleness internals rather than on anything in
`srl` itself. `srl.diagnosis.cadence` is not on the import path of `simulator` or `cli.main`, but
`srl.forecast.lanes` is, reached through `component.rollout.router.strategies`, so importing either
entry point pulls that psrl dependency in.

The modules of `workflow/_shared/scripts/workspace/` import in one direction. `git.py` and `registry.py` import no
other module of the package. `identity.py` imports `git.py` and `registry.py`, `store.py` imports `git.py` and
`registry.py`, and `summary.py` imports `git.py`. `placement.py` imports `git.py` and `identity.py`. `run.py` imports
`git.py`, `identity.py`, `placement.py`, `registry.py` and `store.py`. `guard.py` imports `git.py`, `registry.py`,
`run.py` and `store.py`. `dev.py` imports `git.py`, `guard.py`, `placement.py`, `registry.py`, `run.py`, `store.py` and
`summary.py`, and `close.py` imports `git.py`, `guard.py`, `identity.py`, `registry.py`, `run.py`, `store.py` and
`summary.py`. `__main__.py` imports `close.py`, `dev.py`, `git.py`, `guard.py`, `identity.py`, `registry.py`, `run.py`
and `store.py`, and no module imports it.

## Naming Notes

**The engine rename.** `NativeInstance` was renamed to `PythonRolloutInstance`, and the C++
binding gained its own explicit name, `CppRolloutInstance` (previously the C++ side had no
separate Python-facing name in this doc). `Request` is unchanged in Python, its C++ counterpart is
`CppRequest`. Other docs, specs and tests in this repository may still say `NativeInstance`. That
name no longer exists in `srl`, read `srl/component/rollout/engine/instance.py` for the current
one.

Two unrelated concepts use the word "segment":

- `Segment` in `engine/request.py` is a stretch of generated tokens produced under one weight
  version. It is what the staleness metrics read.
- A decode segment in `cost/rollout/advance.py` is a run of decode steps over a fixed batch with
  no prefill mixed in. It is a unit of time integration. `LatticeIntegrator` in
  `cost/rollout/segment.py` integrates it numerically when the step cost has no closed form.

`config` appears in two unrelated places. `srl/config/` is the Hydra configuration. Every
adapter's `config.py` is its workflow YAML type, and `srl/simulator/config.py` holds `SimConfig`,
the simulator's own run input rather than a Hydra node.

`srl/component/training/` no longer an empty namespace: it holds `TrainingSystem`, the
shared-event-queue participant. The training cost *models* still live in `srl/cost/training/`, and
`srl/profiler/adapters/` still holds the training profilers. Do not confuse "the training system
component" with "a training cost model". The FSDP adapter's `ulysses.py` is profiling-only: it
reimplements the Ulysses attention all-to-all and the gathered-logits step against torch's own
collectives, so the profiler never depends on verl.

`srl/diagnosis/` and `srl/forecast/` are mirror images, not duplicates. `forecast` runs inside a
live simulation and predicts. `diagnosis` runs after a simulation ends and explains, reading only
what telemetry already recorded. A module that needs to change simulator state belongs in
`forecast` or `component`, never in `diagnosis`.

`workflow/validate_performance/` no longer exists. It is now `workflow/validate/`, alongside the
new `workflow/analysis/` unit. `.claude/agents/validate.md` and `.claude/skills/validate/SKILL.md`
point at `workflow/validate/AGENT.md`. The new `.claude/agents/analysis.md` and
`.claude/skills/analysis/SKILL.md` point at `workflow/analysis/AGENT.md`.
