# Engine backends

The rollout engine exists twice. The Python engine is the reference and the only place
every feature is implemented. The C++ engine is a port of the same event loop, request
model and KV pool, built as a pybind11 extension for speed. Everything above the engine
(simulator, router, policy, forecast, telemetry) is Python and shared, so a backend is a
choice of how one interface is implemented, not a different simulator. That interface is
`RolloutBackend` (`srl/component/rollout/backend.py`), which is also the one place a fleet
is built: `build_rollout_fleet` resolves `"auto"`, refuses `"cpp"` for a configuration the
C++ engine cannot serve, and hides the two engines' construction differences.

| | Python engine | C++ engine |
|---|---|---|
| Location | `srl/component/rollout/engine/` | `srl/component/rollout/engine_cpp/` |
| Instance class | `PythonRolloutInstance` | `CppRolloutInstance` (`srl._engine_cpp`) |
| Request class | `Request` dataclass | `CppRequest` |
| KV pool, free list, undo | `kv/`, `undo/` | `kv_manager.h`, `pool.h`, `free_list.h`, `undo.h` and their sources |
| Cost model | called directly | called through `PyWrappedCostModel`, see below |
| Eviction strategy | Python object | the same Python object, called back from C++ |

## Selecting a backend

`srl/cli/main.py` reads `SIMRL_BACKEND` and passes it to `Simulator(backend=...)`.

| `SIMRL_BACKEND` | Behaviour |
|---|---|
| `cpp` (default) | require the C++ engine. An `ImportError` is raised if the extension is not built, a `ValueError` if a configured strategy or eviction is `python_engine_only` |
| `auto` | use the C++ engine if it imports and nothing configured is `python_engine_only`, otherwise the Python engine. Never raises on its own account |
| `native` | the Python engine |

Any other value raises `ValueError`. The `Simulator` constructor itself defaults to `native`,
since it is the reference implementation used directly by tests and scripts. The CLI defaults
to `cpp`.

The run log does not print which engine was chosen. To check, run
`python -c "import srl._engine_cpp"`, or read `Simulator._backend` after construction, which
`auto` resolves to `cpp` or `native`.

```bash
srl policy=psrl ...                        # cpp by default
SIMRL_BACKEND=native srl policy=psrl ...   # the reference engine
SIMRL_BACKEND=auto   srl policy=verl ...   # degrade to native if the extension is missing
```

Some components declare themselves `python_engine_only`
(`srl/component/rollout/router/strategies/`, `srl/component/rollout/engine/eviction/`). The
default `cpp` then raises `ValueError` rather than silently degrading, and `auto` resolves to
the Python engine instead of trying the extension:

- `inventory_deadline` (router strategy) and `latest_deadline` (eviction) stamp
  `deadline_buffer` on requests, which a `CppRequest`'s fixed schema cannot carry.
- `slack_lane` (router strategy) also declares `python_engine_only`: its `begin_dispatch`
  binds to `SchedulingRuntime.inventory()`, the same psrl-only staleness snapshot
  `inventory_deadline` reads. The lane planner it feeds that snapshot to,
  `srl/forecast/lanes.py`, is its own. `inventory_deadline` goes through
  `srl/forecast/plan.py` instead.
- A fleet shape can trigger the same gate without naming a strategy or eviction object at
  all: `python_engine_only_components` (`srl/component/rollout/backend.py`) appends the
  literal string `"elastic_tp"` to the same list whenever `cfg.elastic.multi_tp` is set,
  because the elastic slot builder makes plain `PythonRolloutInstance` objects and reshapes
  them with Python-side abort/requeue bookkeeping the C++ engine has no equivalent for.

Importing `srl.forecast` is not what trips the gate. Five router strategies import it.
`length_aware`, `length_lane` and `tier_threshold` take only the length predictors and run on
either backend. `inventory_deadline` and `slack_lane` drive the fleet forecast and bind a live
`SchedulingRuntime`, and those two are the ones marked `python_engine_only`.
{doc}`/pipeline/analyze/forecast` owns the split.

Not every new rollout feature needs the Python engine this way. `SIMRL_BACKEND=cpp` fully
supports multi-turn agentic trajectories and the unified `RolloutInstance`/`TrainingSystem`/
`AgentProxy` event queue they run on: `tests/test_agentic_simulator.py` runs the same
configuration under both backends and asserts identical results. See
{doc}`/pipeline/simulation/how-it-works/agent` for what agentic trajectories are.

Use the Python engine also when you want to step through engine code, or when the
extension is stale.

## Building the extension

The extension is the single module `_engine_cpp`, loaded as `srl._engine_cpp`. Its
interpreter-specific file lives next to the package:

```
srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so
```

The file is tracked by git and is **not** built by `pip install`: the package metadata
(`pyproject.toml`) is pure setuptools. The suffix must match the running interpreter, so a
different Python version needs its own build. The C++ sources compile with C++17 and need
CMake 3.15 or later and pybind11. `$SIMRL_ENV` below names the script that activates the
environment SimRL runs in, so `python` is the interpreter the suffix has to match.

```bash
source "$SIMRL_ENV"
cmake -S srl/component/rollout/engine_cpp -B /tmp/engine_cpp_build \
    -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build /tmp/engine_cpp_build -j4
# Install by writing a temporary name in srl/ and renaming it over the old file.
cp /tmp/engine_cpp_build/_engine_cpp.cpython-312-x86_64-linux-gnu.so \
    srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so.tmp
mv srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so.tmp \
    srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so
```

Build out of the source tree: the repository's `.gitignore` excludes `build/`, and a
`CMakeCache.txt` records the absolute source path it was configured from, so a stale cache
refuses to be reused from another checkout. Keep the parallelism low on a memory-constrained
host.

Two cautions about replacing the file:

- Install by rename, not by copying over the old file. A running simulation has the extension
  mapped, and overwriting it in place can crash that process. Do not rebuild while sweeps are
  running. The sweep scripts under `examples/analysis/` record the file's checksum before and
  after to catch this.
- After any change under `engine_cpp/`, rebuild and rerun `tests/test_engine_cpp_*`, because
  the Python and C++ engines must be changed together.

`tests/test_engine_cpp_*` skip when the extension cannot be imported.

## Cost models across the boundary

The simulator chooses a pricing interface in `_make_cpp_cost` when building a fleet.

**Request schedules.** `PyScheduledCostModel` passes one array of ordered request rows and the current
instance history to the callable returned by `cpp_step_pricer()`. It defaults to `scheduled_time`.
C++ schedules each iteration, including pure decode. The program returns a price and a successor history. The actual step and a hypothetical decode batch
start from the same snapshot. Only the actual step advances the history. The undo journal restores
that snapshot together with the KV blocks, request counters and statistics. A settled checkpoint
saves the history of each instance and one shared calibration.

**Repeated decode.** The rollout program binds the same physical graph on both engines. For repeated
single replica FULL decode with one implementation and fixed routing coordinates, Python contracts
constant paths into a replay schedule. The C++ engine caches the numeric plan, finds the nearest
attention samples and evaluates the rank clocks. Python selects the interpolation weights on both
engines. A tie at the cutoff uses the original operator lookup. First dispatches, explicit routes and
unsupported replay shapes use the full graph evaluator. A missing price still prevents a total.

**Aggregate models.** `PyWrappedCostModel` forwards scalar queries to Python.
Each of `step_time`, `decode_segment_time`, `decode_steps_within`,
`decode_saturated_steps`, `decode_coeffs` and `saturated` calls the Python object's method of
the same name. Forwarding all of them matters. A model such as `ComposedRollout` integrates a
decode segment numerically on a lattice by default, while the C++ defaults rebuild each segment
query from `decode_coeffs`, which is a secant approximation. A model overriding only some methods
would otherwise be priced differently on the two backends.

**Term memos.** A model may publish `cpp_term_spec()`. `ComposedRollout` does so for dense
models, and returns `None` for a model with gated delta-net layers or routed experts. When
the spec exists, `PyWrappedCostModel.step_time` is assembled inside C++ from two memos: the
GEMM and communication term keyed by `(tokens, requests)`, and one layer's attention term
keyed by the integer shapes `ComposedRollout` itself would query. Python is called only on
a memo miss. The keys are derived with CPython's `//`, `round` (half to even) and `int`
semantics, and the terms are summed in the order `predict` sums them, so the result is
bit-identical to `predict`. Inputs Python would reject go to Python so it raises. Each memo
is cleared when it reaches 2^18 entries. Entries are exact, so clearing costs only
recomputation. `PyWrappedCostModel.term_fast_path` reports whether the memo path is active.

A model without a spec is called through Python on every step. That is slower and exact.
The native `UnifiedRooflineCostModel` and `PsrlCostModel` classes in C++ are used by tests
that build a `CppRolloutInstance` directly. The simulator always goes through the trampoline.

The router and the forecast package see the Python cost model, not the wrapper, so a strategy
that prices a hypothetical batch uses the same coefficients on both backends.

## Undo on both engines

The event loop takes back run-ahead events, as {doc}`/pipeline/simulation/how-it-works/fleet`
describes, so every mutation of engine state is reversible:

- The Python engine records old values into an `UndoLog` only for what an event touches
  (`record_once` / `record_attrs_once`, unwound newest-first). Commit clears the log.
  Cost is proportional to the work done by the event, never to the size of the pool.
- The C++ engine keeps a journal of typed inverse operations (`undo.h`): field snapshots,
  list restores and truncations, per-request snapshots, free-list relinks, reference-count
  and hash journals. The same discipline applies.

`undo_last_event` after `advance_one_event`, then advancing again, must be invisible. The
test `test_engine_cpp_undo_invisible.py` runs two instances in lockstep, one with
undo-and-replay before every commit, and compares full block-level state at every step on
pools tight enough to force preemption.

**Every event is speculative.** There is no setting that produces an event without an open
undo log, on either backend. Two properties depend on that being unconditional: an instance the
loop wants to take back always has a log to roll back, and no instance's clock can run past the
alignment target, so alignment never has to tolerate one that did.

**Iteration batching.** When neither `instance/<id>` nor `instance_detail/<id>` is written, the
simulator lets the engine commit consecutive `ITERATION_DONE` events itself
(`advance_iterations`), stopping at the first event that is not `ITERATION_DONE`, or does not
sort before `queue_top(queue)`: whatever is nearest-pending in the shared queue right now, of any
kind (another instance, training, or the agent proxy). `telemetry.exclude=[instance]` is enough while
`telemetry.level` stays at its default of `standard`. With `telemetry.level=full`, also exclude
`instance_detail`. The
order of steps is the same. Every committed state and written row is reproduced except the
per-event occupancy samples, which is why it is only enabled when neither stream is written.

## What is exact and what is not

The engines are deterministic, and the C++ engine is meant to reproduce the Python one
exactly, not approximately. Equivalence is asserted by tests rather than assumed. For the same
configuration:

| Quantity | Relationship | Test |
|---|---|---|
| Event-by-event state of one instance (queues, counters, per-request progress, KV counters) | equal | `test_engine_cpp_instance.py` |
| Undo then replay, including block-level KV state | equal | `test_engine_cpp_undo_invisible.py` |
| `versions_done`, `livelocked`, consumed and dropped counts, per-request lengths, versions and staleness | equal | `test_engine_cpp_integration.py` |
| `sim_time` | relative 1e-9, relative 1e-3 for the long bimodal case | same |
| `request.jsonl` rows and `sim_time` under `vllm_lru` and `longest_ctx` eviction on a pool that preempts | identical | `test_engine_cpp_eviction.py` |
| `ComposedRollout.step_time` through the term memos | bit-identical to `predict` (needs the measured kernel tables) | `test_composed_term_memo.py` |
| Every cost-model method overridden in Python | reached from C++ | `test_engine_cpp_cost_dispatch.py` |

The tolerances in the integration test are looser than the behaviour. A default two-instance
`psrl` run on the roofline model, and the test's own long bimodal case, gave identical
`sim_time` on both backends when checked for this page, and the default run produced
byte-identical `request`, `train`, `gateway`, `rollout_step` and `instance/*` streams. Those
are observations, not guarantees: the table is the guarantee.

What is **not** the same:

- **Fast undo mode** is an approximation on either backend, see above.
- **Requests have a fixed schema in C++.** `CppRequest` rejects new attributes. This is why
  the simulator keeps drop reasons in `SimResult.dropped_reasons` rather than on the request,
  and why `deadline_buffer` is unavailable.
- **Reads that convert.** A C++ `waiting`, `running`, `completed` or `step_stats` read builds a
  new Python list each time. The simulator and telemetry avoid this with `n_active`,
  `n_running`, `n_waiting`, `n_step_stats` and `step_stats_since`. A strategy that reads
  `inst.waiting` per placement pays for it.
- **Cost-model speed.** A model with no `cpp_term_spec` pays a Python call per step. The
  results are the same.

## Verifying a change

`examples/analysis/diff_backends.py` runs both backends in-process on a set of cases that
reach preemption, chunked prefill, prefix caching on and off, partial-rollout aborts,
concurrency caps and several instances, and compares every telemetry stream row by row. Its
`--mode batching` compares the iteration-batched engines against event-by-event stepping.
`examples/analysis/bench_backends.sh` runs four arms (native and C++, exact and fast undo) on
one configuration and reports an arm as DIVERGED if its request telemetry is not
byte-identical to native exact undo. For a new cost model or a new engine feature,
run the same configuration under `SIMRL_BACKEND=native` and `SIMRL_BACKEND=cpp` and compare
`logs/request.jsonl` and `logs/train.jsonl`.
