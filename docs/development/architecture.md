# Architecture

SimRL answers questions about a running asynchronous RL system without running it. The answer is
assembled in four layers, each a separate package group with a documented seam to the next:
measurement, modelling, simulation, and analysis.

---

## The four layers

**Profiler adapters** (`srl/profiler/`) drive real systems, a vLLM server, Megatron-Bridge, an
FSDP2 launcher or individual CUDA kernels, and normalise what they observe into versioned
JSONL or parquet. An adapter records and never models.

**Cost models** (`srl/cost/`) turn those records into latency and memory predictions. A fitted
model is a small coefficient set plus the input range it is valid over. A composed model sums
measured kernels. Either way, a cost model interpolates and never measures.

**The simulator** (`srl/simulator/`, `srl/component/`, `srl/policy/`, `srl/workload/`) runs a
rollout and training loop over simulated time, asking the cost models for every engine step and
training step. It never touches a GPU.

**Analysis** (`srl/diagnosis/`, `srl/forecast/`, `srl/visualizer/`) answers questions about a run
and never changes it. Diagnosis explains where a finished run's time went, from its telemetry
alone. Forecast predicts when the work in flight will finish, from a read-only view of the
instances. The visualizer draws plots from telemetry.

The seams are on-disk files: `ProfileRecord` JSONL between adapters and fitters, `CostArtifact`
JSON or kernel parquet between fitters and the simulator, and the telemetry streams between the
simulator and analysis. {doc}`/reference/schemas` defines all of them.

:::{image} /_static/img/simrl-layers.png
:alt: How SimRL is built
:width: 100%
:align: center
:::

---

## Package tree

```text
srl/
├── _logging.py                  srl_logger, the one logger for the package
├── buffer/queue.py              CompletionBuffer, RecomputeQueue
├── component/                   One subpackage per stage of the RL loop
│   ├── agent/                   Trajectory, PendingToolCall (trajectory.py); AgentProxy, AgentEvent
│   │                            (proxy.py): multi-turn tool-call park/resume, see below
│   ├── recompute/cost.py        Log-prob recomputation cost models
│   ├── rollout/
│   │   ├── backend.py           RolloutBackend (the face both engines share), build_rollout_fleet
│   │   ├── engine/              Request, PythonRolloutInstance, events, KV pool, eviction, undo
│   │   │   ├── request.py       Request, Segment, ReqStatus (the shared vocabulary)
│   │   │   ├── instance.py      PythonRolloutInstance: continuous batching, KV, preemption
│   │   │   ├── event.py         EventKind, EngineEvent
│   │   │   ├── state.py         StepStat, InstanceLoad, InstanceView, TrajView
│   │   │   ├── snapshot.py      record_request (what an event must register to reverse)
│   │   │   ├── eviction/        vllm_lru, longest_ctx, latest_deadline
│   │   │   ├── kv/              BlockPool, KVCacheManager, free list, provenance lineage
│   │   │   └── undo/            Reversible mutations and the per-event undo log
│   │   ├── engine_cpp/          C++ engine (pybind11), built to srl/_engine_cpp*.so
│   │   └── router/              RouterQueue, Router, AdmissionGate, eleven strategies
│   ├── sync/cost.py             Weight sync cost models
│   └── training/system.py       TrainingSystem, TrainEvent: the training-deadline queue entry
├── config/                      Hydra: schema.py, defaults/, policies/ presets
├── cost/
│   ├── artifact.py              CostArtifact, ArtifactEntry, FitMetrics
│   ├── kernel/                  Kernel op registry, perf tables, SOL, utility surfaces, holdout
│   ├── rollout/                 Fitted models (roofline, psrl, distserve), composed model,
│   │                            segment advance, and the KV capacity probe the simulator reads
│   └── training/                Fitted and analytic models (fixed, analytical, linear, hydraulis,
│                                fsdp), composed model, the memory inventories, and the fit/validate
│                                helpers srl-regress drives
├── diagnosis/                   Post-hoc diagnosis of a finished run from telemetry alone: phases,
│                                critical path, idle windows, staleness breakdown, solo-price bounds
├── forecast/                    Per-instance drain and training-pipeline forecasts
├── policy/                      StalenessPolicy ABC, twelve presets, shared rule primitives
├── profiler/
│   ├── schema.py, io.py, hf.py  ProfileRecord and its validated I/O
│   ├── adapters/                vllm, megatron, fsdp, and the shared base
│   ├── kernel/                  Kernel sweeps: config, grid, runner, sweep, measurements
│   ├── search_space.py          Training candidate enumeration and constraints
│   └── fsdp_search_space.py     FSDP mesh candidate enumeration
├── simulator/                   SimConfig, SimResult, Simulator, SchedulingRuntime
│   └── dynamic_parallel/        SlotTable, SlotFleet, ReshapePlanner: a mixed-TP fleet shape,
│                                wired into Simulator, see below
├── telemetry/                   JsonlStore, SimTelemetry, PSRL log conversion
├── visualizer/plots.py          SimPlotter: one implementation for simulated and real runs
└── cli/                         The nine console scripts
```

Two sibling trees feed it: `workflow/` holds agent-oriented validation workflows, `examples/`
holds profiling configs and analysis scripts, and `third_party/` holds pinned upstream checkouts.

---

## Dependency direction

An import arrow means "imports at module level". The graph is a DAG with two deliberate
exceptions, each harmless because only torch-free leaves are involved.

```text
_logging  <-  everything

workload        depends on: _logging, (trace format only)
profiler        depends on: _logging, cost.kernel (grid/model_dims for shape derivation)
cost            depends on: _logging, profiler.schema/io/hf, profiler.kernel.grid.*, profiler.kernel.utils.model_dims
policy          depends on: component.rollout.engine
component       depends on: cost.rollout (instance prices a step), forecast (length_aware)
forecast        depends on: component.rollout.engine, cost, psrl
simulator       depends on: component, cost, forecast, policy, telemetry, workload
telemetry       depends on: _logging, component.rollout.engine, workload (trace writer)
visualizer      depends on: telemetry.store
cli             depends on: config, cost, policy, profiler, simulator, telemetry, visualizer, workload
config          depends on: policy (typed presets reference the policy classes)
```

Two pairs point both ways:

`cost` and `profiler`
: `cost` reads `profiler.schema`, `profiler.io`, `profiler.hf` and the shape derivation in
  `profiler.kernel.grid` and `profiler.kernel.utils.model_dims`. In the other direction
  `profiler.adapters` writes `ProfileRecord` and calls the cost fitters. The profiler modules that
  `cost` imports must stay importable without `torch`, which
  `tests/test_kernel_package_imports.py` enforces module by module.

`component` and `forecast`
: The `length_aware` and `inventory_deadline` router strategies import `srl.forecast`, and
  `forecast.fleet` and `forecast.plan` import the engine's request views. `forecast.snapshot` reads
  an instance through the read-only `TrajView` projection, so the forecast cannot mutate the
  engine whichever backend holds it.

Two rules hold the layering together:

- **The cost path stays free of the GPU stack.** A simulation prices kernels from parquet and must
  not import `torch` or vLLM. Every module on that path is gated by a fresh-interpreter test.
- **Registration happens as an import side effect, in one place.** `cost/kernel/ops/__init__.py`
  imports every op module, `profiler/kernel/grid/families.py` imports every family module at its
  tail, and `component/rollout/router/__init__.py` imports the strategies package. Each registry
  has exactly one population path, so import order cannot change what is registered.

---

What one iteration of `Simulator.run` does, and when the router places requests, is
described in {doc}`/pipeline/simulation/index`.

---

## The closed-form decode advance

Simulating every token would make cost grow with output length, which is expensive at the mean
output lengths real runs reach. A pure-decode segment, a run of steps over a fixed batch with no
prefill and no arrival or departure, is integrated in closed form instead.

Each model exposes `decode_coeffs(n_d, ctxsum) -> (F, alpha, beta)`, and the step cost is modelled
as `tau(k) = max(F, alpha + beta * k)` for KV history `k`. `advance.elapsed`,
`advance.steps_within` and `advance.crossing_step` in `srl/cost/rollout/advance.py` sum that
exactly, and they use `Fraction` arithmetic when given rational inputs. `ComposedRollout` can
instead integrate numerically with `LatticeIntegrator` (`srl/cost/rollout/segment.py`) when its
utility surface is too steep for the closed form. `decode_coeffs` is an abstract method on
`RolloutCostModel`, so a new rollout model cannot omit it.

---

## Speculative events and undo

The engine loop must be able to stop in the middle of an event, because a training deadline or a
ready batch can land between two events. Rather than recompute from a snapshot, an event is
executed against the instance, and its mutations are recorded in an undo log. If the loop stops,
`undo_last_event` reverses it. If the loop continues, `commit_last_event` drops the log.

Every event is produced with an open undo log. There is no configuration that turns this off,
which is what makes two properties guarantees rather than defaults: an instance the loop wants to
invalidate always has a log to roll back, and no instance's clock can run past the alignment
target.

---

## Multi-turn agentic trajectories

`srl/component/agent/`, `srl/component/training/system.py` and `srl/workload/agentic.py` let a
response pause mid-generation for a simulated tool call and resume with more context, rather than
generating its whole output in one pass. `workload.source=agentic` (config group
`workload=agentic_trace`) builds an `AgenticWorkload` from a collected trace through the regular
Hydra/CLI path, the same way `workload.source=trace` builds a `GroupedWorkload`; see "Running
one" below for the one place it differs, the config key it is bound to.

The three kinds of participant that share the event queue, and the contract they
implement, are described in {doc}`/pipeline/simulation/how-it-works/index`.

### Trajectory and AgentProxy

`srl/component/agent/trajectory.py` defines `Trajectory`, the full multi-turn container for one
response: it wraps one `Request` plus `pending_turns: list[ToolTurn]` and
`tool_wait: PendingToolCall | None`. `Trajectory.has_next_turn` answers whether a turn ending here
is a handoff, and `Trajectory.begin_tool_call` then pops the next `ToolTurn`, puts the wrapped
request into `ReqStatus.WAITING` with `prefilled` reset to 0, and records a `PendingToolCall` with
its fire time. `Trajectory.resume` folds the call's `tool_tokens` and
`next_gen_len` into `generated`/`target_len` and clears the wait. `Simulator.trajectories: dict[int,
Trajectory]` holds one entry per response ever staged, agentic or not. `component.rollout.engine`
never sees `Trajectory`, only the bare `Request` it wraps.

`srl/component/agent/proxy.py` defines `AgentProxy`. It is shaped like a `PythonRolloutInstance` on
purpose: it manages a set of pending trajectories and contributes at most one speculative event
(`AgentEvent`, the earliest-firing pending call) to the shared queue at a time.

### The workload source

`srl/workload/agentic.py` is the request source, parallel to `workload/grouped.py` rather than a
change to it:

- `ToolTurn(tool_tokens, tool_latency, next_gen_len)`: one tool round's effect. The context tokens
  it injects, the simulated wall-clock delay, and the length of the turn that follows.
- `AgenticTrajectory(first_gen_len, turns=(...))`: one group member's full multi-turn plan.
- `AgenticGroup` and `AgenticWorkload` (`.from_groups`, `.from_trace`), with
  `write_agentic_trace`/`read_agentic_trace` for the JSONL round trip.

### Running one

Reached via `workload.source=agentic` (see above): `run_simulate` builds the workload with
`build_workload(cfg.workload)` and, based on `isinstance(workload, AgenticWorkload)`, passes it
as `SimConfig(agentic_workload=...)` instead of, not alongside, `SimConfig(workload=...)`.
`SimConfig.__post_init__` checks `group_size` against whichever one is active. `SimConfig` itself
is a plain Python dataclass assembled by `run_simulate`, not a Hydra structured config, so there
is no dotted CLI override path directly onto it -- every field, agentic or not, is populated this
same way. The programmatic API below remains available too, for callers that build a `SimConfig`
directly. `clip_agentic_trajectory` (`srl/simulator/config.py`) caps a trajectory turn by turn
against `max_prompt_length`/`max_output_length`, the same budget `clip_total_length` caps a
single-turn request against, dropping a turn once it no longer fits instead of clipping it to a
degenerate length. `tests/test_agentic_simulator.py` is the one working example:

```python
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn

trajectory = AgenticTrajectory(
    first_gen_len=40,
    turns=(
        ToolTurn(tool_tokens=8, tool_latency=1.0, next_gen_len=30),
        ToolTurn(tool_tokens=5, tool_latency=0.5, next_gen_len=20),
    ),
)
cfg = SimConfig(
    batch_size=1,
    group_size=1,
    n_versions=1,
    agentic_workload=AgenticWorkload.from_groups(
        [AgenticGroup(group_id=0, prompt_len=32, trajectories=(trajectory,))]
    ),
    ingress_window_groups=1,
)
```

### prompt_len stays frozen, and the KV fix that makes it work

`prompt_len` is set once at admission and never grows across turns; only `generated` and
`target_len` do. This is load-bearing for KV block-hash stability: `kv/lineage.py`'s
`block_hashes()` classifies a block as prompt-shared (`"p"`) or response-private (`"r"`) from
`prompt_len`, and a growing `prompt_len` would reclassify a prior turn's own output blocks between
turns and make them unfindable.

That stability depends on a fix that landed immediately before agentic trajectories did.
`block_hashes()` used to clamp its `stop` argument down to the request's current block count,
which silently defeated `allocate()`'s incremental hash registration for every resumed request
(preemption, abort-resume, and now a turn boundary), because past the first decode call that clamp
always left `stop <= start`. `block_hashes()` now trusts an explicit `stop` rather than clamping
it; `stop is None` still defaults to the context's own block count exactly as before.

### Backend support

`SIMRL_BACKEND=cpp` fully supports agentic trajectories and the unified three-component queue.
`tests/test_agentic_simulator.py::test_native_and_cpp_agree_on_a_multi_turn_trajectory_with_batching`
asserts byte-identical native and cpp results. Agentic trajectories are not one of the
`python_engine_only` features described below; `dynamic_parallel` is.

Do not confuse this with `rollout.router.enable_trajectory_sticky` (default `true`), an unrelated,
pre-existing Hydra key that pins a request resumed after an abort or a preemption back to its prior
instance. Both use the word "trajectory", but one is this multi-turn tool-call mechanism and the
other is a routing placement rule; they do not interact.

---

## The C++ engine

`srl/component/rollout/engine_cpp/` is a pybind11 module built to `srl/_engine_cpp*.so`. It
reimplements `PythonRolloutInstance`, its KV pool, the free list, the request model, the undo log and the
closed-form helpers in C++, and mirrors CPython's semantics for the arithmetic its keys depend on:
`float // float` and half-to-even `round` are reimplemented in `bindings.cc` rather than taken from
`std`.

The two engines are selected per run:

- `SIMRL_BACKEND=cpp`, the default, uses `CppRolloutInstance` and `CppRequest`.
- `native` uses `PythonRolloutInstance` and `Request`.
- `auto` uses C++ when the module imports and no configured component is `python_engine_only`,
  otherwise Python.

The simulator wraps whatever rollout cost model was selected in `PyWrappedCostModel`, so the C++
engine calls the same Python `predict` and `decode_coeffs`. A model that publishes `cpp_term_spec`
is served from C++ side memos and reaches Python only on a miss. The eviction strategy object is the
same one the Python engine uses, so the two backends cannot disagree about eviction policy.

The module is committed for CPython 3.12 on Linux x86_64. Building it needs CMake 3.15, pybind11,
and a C++17 compiler:

```bash
cmake -S srl/component/rollout/engine_cpp -B srl/component/rollout/engine_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build srl/component/rollout/engine_cpp/build -j
```

The build writes `_engine_cpp<abi>.so` in the build directory. Install it as
`srl/_engine_cpp<abi>.so`, moving it into place rather than copying over a file a running
simulation has mapped.

---

## Dynamic parallelism

`srl/simulator/dynamic_parallel/` is a second fleet shape, alongside the static
`n_instances`-uniform-TP-1 path: a fixed catalogue of TP-degree slots, of which only a
GPU-disjoint subset is awake at any moment, reshaped mid-run by a planner.

`SlotTable` and `Slot` (`plan.py`) are the catalogue: every slot has a stable id, a TP degree and a
GPU set that never change for the whole run, only whether it is awake. Slot identity staying fixed
is what keeps per-instance telemetry history and `Simulator.instances[event.instance_id]` indexing
valid across a reshape; renumbering instances on every reshape would break both.

`SlotFleet` (`fleet.py`) owns every slot's `PythonRolloutInstance`, built once at construction, and
reshapes which GPU-disjoint subset is awake (`reshape`). A slot leaving the awake set has every
resident request aborted and handed back to the caller to re-enqueue into the router, charging the
same `reprefill_tokens` cost a weight-update rebuild always has.

`ReshapePlanner` (`planner.py`) is a narrow `Protocol`: given the `SlotTable` and a `ReshapeState`
snapshot (occupancy, queue depth, train version), it returns a target awake set or `None`. The one
shipped planner, `ResidentThresholdPlanner`, merges drained same-degree sibling slots into the next
TP degree up once both fall below `merge_below` residents, and splits a merged slot back down once
its own residents climb past `split_above`. `build_reshape_planner` constructs a planner by name.
`DynamicParallelConfig` (`plan.py`) is the declarative shape all of this lives under
(`SimConfig.dynamic_parallel`): the TP degrees in play, the GPU budget, KV capacity per degree, and
the planner name and args. The per-degree cost models are not part of it; they go through
`Simulator`'s own `rollout_costs` argument instead.

It is wired into `Simulator`, not a separate harness. When `cfg.dynamic_parallel` is set,
`Simulator.__init__` builds a `SlotFleet` in place of the static instance list
(`self.instances = self._dynamic_fleet.instances`), and `_run_engine` calls `_maybe_reshape()`
after every batch-ending completion. `n_instances` is ignored once `dynamic_parallel` is set;
instance count then comes from the slot table. `dynamic_parallel` is one of the names
`python_engine_only_components` returns, alongside any router strategy or eviction that declares
itself `python_engine_only`: on `backend="auto"` this resolves to `native`, and `backend="cpp"`
raises outright, because `SlotFleet` builds plain `PythonRolloutInstance` objects and reshapes them
with Python-side bookkeeping the C++ engine has no equivalent for.

There is no Hydra or CLI key for any of this. Reaching it is programmatic only:
`SimConfig(dynamic_parallel=DynamicParallelConfig(...))` plus a `Simulator(...,
rollout_costs={tp: cost_model, ...})` dict covering every degree in `tp_degrees`.

Nothing has yet measured whether a reshape's re-prefill tax pays for itself on a real workload; no
sweep output exists to cite either way.

---

## Forecasting

`srl/forecast/` answers what a scheduling decision can know before it is made:

- `drain.py` replays one instance's engine without running it and predicts when every resident
  finishes, matching `PythonRolloutInstance`'s segment and prefill-chunk order.
- `length.py` provides the length predictors: `oracle` reads the trace's target length, and
  `noisy_oracle` perturbs it deterministically to test how much prediction error a policy survives.
- `snapshot.py` holds the read-only instance view the forecast replays.
- `pipeline.py` chains training buffers through the loop to get each one's ready and training-end
  times.
- `fleet.py` and `plan.py` price one placement or one admission against every instance and the
  pending buffers in one session.

`SchedulingRuntime` in `srl/simulator/runtime.py` is the read-only facade a strategy binds to. A
strategy opts in by declaring `bind_runtime`. The `inventory_deadline` router strategy is the
current user, and it requires `policy=psrl` because it forecasts against the PSRL inventory.

---

## Guards

A run that cannot make progress returns instead of hanging. `rollout.livelock_rounds` bounds
consecutive rounds with no state change. `SimResult.livelocked` reports it.

---

## Programmatic API

The simulator is importable without Hydra:

```python
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingCost
from srl.policy.areal import ArealPolicy
from srl.simulator import SimConfig, Simulator
from srl.workload.distributions import bimodal
from srl.workload.grouped import GroupedWorkload

lengths = bimodal(200, short_len=50, long_len=500, long_frac=0.25, seed=42)
cfg = SimConfig(
    batch_size=8,
    staleness_horizon=2,
    n_versions=5,
    n_instances=2,
    workload=GroupedWorkload.from_lengths([512], lengths),
    log_telemetry=False,
)
sim = Simulator(
    rollout_cost=UnifiedRoofline(F=0.005, W=0.001, G=0.0001, A_d=1e-7),
    policy=ArealPolicy(),
    cfg=cfg,
    training_cost=FixedTrainingCost(0.5, 0),
    backend="native",
)
result = sim.run()
print(result.versions_done, result.n_consumed, result.throughput)
```

`SimConfig` validates its own consistency: `group_size` must equal the workload's arity.
`SimResult` exposes `consumed`, `dropped`,
`dropped_reasons`, `sim_time`, `versions_done`, `livelocked`, `train_timestamps`,
`train_peak_memory_bytes`, and the properties `n_consumed`, `staleness_true_values`,
`staleness_reported_values`, `max_staleness_true`, `max_staleness_reported` and `throughput`,
plus `scg(s)`, `scg_count(s)`, `scg_curve()` and `staleness_report()`.

Importing this module needs the `psrl` package, as {doc}`/reference/limitations` explains.
