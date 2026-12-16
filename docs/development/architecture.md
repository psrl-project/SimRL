# Architecture

SimRL answers questions about a running asynchronous RL system without running it. The answer is
assembled in four layers, each a separate package group with a documented seam to the next:
measurement, modelling, simulation, and analysis.

{doc}`/pipeline/simulation/how-it-works/index` owns the clock, the event queue, speculation and
the multi-turn agent narrative, not this page.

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
training step. It touches no GPU, apart from the optional KV capacity probe
(`srl/cost/rollout/kv_probe.py`), which starts vLLM on a cache miss to size the KV pool.

**Analysis** (`srl/telemetry/`, `srl/diagnosis/`, `srl/forecast/`, `srl/visualizer/`) answers
questions about a run and never rewrites what a run recorded. Diagnosis explains where a finished
run's time went, from its telemetry alone. Forecast predicts when the work in flight will finish,
from a read-only view of the instances, and two router strategies call it mid-run, so it can
change where work goes. The visualizer draws plots from telemetry.

Three seams are on-disk files: `ProfileRecord` JSONL between adapters and fitters, `CostArtifact`
JSON or kernel parquet between fitters and the simulator, and the telemetry streams from the
simulator to diagnosis and the plots. {doc}`/reference/schemas` defines all of them. Forecast is
the one analysis path with no file seam, because it reads a running simulator's live state.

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
│   ├── agent/                   Trajectory, PendingToolCall (trajectory.py), AgentProxy, AgentEvent
│   │                            (proxy.py): multi-turn tool-call park/resume, and the optional
│   │                            session schedulers in session/, documented in
│   │                            pipeline/simulation/how-it-works/agent.md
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
│   │   └── router/              RouterQueue, Router, AdmissionGate, thirteen strategies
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
├── policy/                      StalenessPolicy ABC, thirteen presets, shared rule primitives
├── profiler/
│   ├── schema.py, io.py, hf.py  ProfileRecord and its validated I/O
│   ├── adapters/                per-framework profilers (vllm, megatron, fsdp) and the shared base
│   │                            fsdp/ and megatron/ carry search_space.py, vllm/ carries prefix_cache/
│   └── kernel/                  Kernel sweeps: config, grid, runner, sweep, measurements
├── simulator/                   SimConfig, SimResult, Simulator, SchedulingRuntime
│   └── elastic/                 ElasticPlanner, ElasticState, ElasticPlan, ElasticTPPlanner,
│                                and the slot builder: pod ownership and serving-set switches,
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
component       depends on: cost.rollout (instance prices a step), forecast (five router strategies)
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
: Five router strategies import `srl.forecast`. `length_aware`, `length_lane` and
  `tier_threshold` take the length predictors, while `inventory_deadline` and `slack_lane` drive
  the fleet forecast. In the other direction `forecast.fleet` and `forecast.plan` import the
  engine's request views. `forecast.snapshot` reads an instance through the read-only `TrajView`
  projection, so the forecast cannot mutate the engine whichever backend holds it.

Two rules hold the layering together:

- **The cost path stays free of the GPU stack.** A simulation prices kernels from parquet and must
  not import `torch` or vLLM. Every module on that path is gated by a fresh-interpreter test.
- **Registration happens as an import side effect, in one place.** `cost/kernel/ops/__init__.py`
  imports every op module, `profiler/kernel/grid/families.py` imports every family module at its
  tail, and `component/rollout/router/__init__.py` imports the strategies package. Each registry
  has exactly one population path, so import order cannot change what is registered.

---

What one iteration of `Simulator.run` does, and when the router places requests, is
described in {doc}`/pipeline/simulation/index`. How the rollout instances share one clock, by
running ahead and taking back every run-ahead on the fleet when a commit may give the router work
to place, is described in {doc}`/pipeline/simulation/how-it-works/fleet`. How the training step's
deadline enters that same queue, and what happens when it fires, is described in
{doc}`/pipeline/simulation/how-it-works/training`. How a response pauses for a tool call and
resumes with more context is described in {doc}`/pipeline/simulation/how-it-works/agent`.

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

Heterogeneous dynamic TP is one strategy of the elastic planner seam, not a second fleet
shape, and it is the only mechanism: a switch picks which declared roles are awake, and the
catalogue never changes.

The catalogue is an `Assignment` (`srl/component/coordinator/assignment.py`): every role that
could ever be awake, the resources it may claim, and the parallelism of each training role.
It is frozen for the run — no version, no install, nothing to go stale. Overlap between claims
is allowed, and is what makes a run colocated.

A `Placement` (`placement.py`) is one cut of that catalogue: a `resource -> role` map, so
resource-disjointness is the type's shape rather than a check. `Coordinator.placement` is the
one that is awake now. `Placement.diff` names every resource that changes hands, which is all
an executor needs to act on a switch.

`ElasticState` (`elastic/planner.py`) is the snapshot every strategy reads, and `trigger` says
which committed point is asking (`mid_round`, `publish`, `training_start`, `commit`), so a
strategy that only means to reshape acts only mid-round and is inert at the coarse points.
`ElasticPlan` is one field: the target `Placement`. `build_elastic_planner` constructs a
planner by name from the one registry.

`elastic/fleet.py` builds every slot's `PythonRolloutInstance` once, in `Assignment.rollout`
order, with per-degree cost and KV. Slot identity staying fixed is what keeps per-instance
telemetry history and `Simulator.instances[event.instance_id]` indexing valid across a switch.

`ElasticTPPlanner` (`planner.py`, registered as `resident_threshold`) merges drained same-degree
sibling slots into the next TP degree up once both fall below `merge_below` residents, and
splits a merged slot back down once its own residents climb past `split_above`. It answers only
a `mid_round` trigger.

It is wired into `Simulator`, not a separate harness. `_maybe_elastic(trigger)` reads the plan,
checks it against the catalogue (`_check_placement`), diffs it against the placement in force,
and applies the difference in one transition (`_apply_diff`): abort the leaving slots, apply,
re-enqueue, emit as `reshape`. `_run_engine` calls it with `mid_round` after every batch-ending
completion, and the coarse points pass their own trigger. `n_instances` is ignored once
`elastic.multi_tp` is set; instance count then comes from the catalogue. A multi-TP run is one
of the names `python_engine_only_components` returns (`elastic_tp`): on `backend="auto"` this
resolves to `native`, and `backend="cpp"` raises, because the builder makes plain
`PythonRolloutInstance` objects and reshapes them with Python-side bookkeeping the C++ engine
has no equivalent for.

Multi-TP shape is reachable from Hydra (`elastic.tp_degrees`, `n_gpus`, `kv_blocks_per_tp`,
`initial_tp`) or programmatically via `SimConfig(elastic=ElasticConfig(...))` plus a
`Simulator(..., rollout_costs={tp: cost_model, ...})` dict covering every degree in
`tp_degrees`. Which strategy runs is `elastic.planner`, a config string.

Nothing has yet measured whether a reshape's re-prefill tax pays for itself on a real workload.
No sweep output exists to cite either way.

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
strategy opts in by declaring `bind_runtime`. The `inventory_deadline` and `slack_lane` router
strategies are the current users, and both require `policy=psrl` because they forecast against the
PSRL inventory.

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
    telemetry_level="off",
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
