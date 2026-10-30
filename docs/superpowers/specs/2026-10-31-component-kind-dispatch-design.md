# Component-kind dispatch and a unified iteration-batching bound

## Context

The engine's shared event queue (`srl/simulator/simulator.py` `_run_engine`) was recently
rebuilt so `RolloutInstance`, `TrainingSystem`, and `AgentProxy` share one priority queue,
each contributing at most one speculative event, tagged by a plain integer "component id":
real instances occupy `[0, n_instances)`, `TrainingSystem` is `n_instances`, `AgentProxy` is
`n_instances + 1`. Dispatch reads:

```python
if cid == n_instances:
    ...  # training
if cid == n_instances + 1:
    ...  # agent
# else: a real instance
```

This was flagged as a regression to the same smell it replaced (the old `_TRAINING_DEADLINE_KEY
= math.inf` / negative-tie-break scheme) — just with different magic values. The fix is to make
the queue's tie-break carry an explicit `ComponentKind` rather than relying on numeric ranges
the reader has to reverse-engineer.

Pulling on that thread surfaced a second, real issue: `advance_iterations` (the batched-decode
fast path used when an instance's per-instance telemetry stream is suppressed) takes two
separate, overlapping bounds — `top_instance_event` (other instances only, via
`_top_instance_event`'s `item[1] < n_instances` filter) and `deadline` (training only, passed
as a distinct argument). `AgentProxy` was never included in either, so in that specific
performance path, batched decode has no bound against a pending tool return at all — it can
silently overshoot past the moment a tool call should have fired. This is documented as a known,
pre-existing gap in `SimRL-demo/agentic-simulation-walkthrough.md` §5.5.

Once dispatch is kind-tagged, both of these collapse into one fix: `advance_iterations`'s "top"
bound becomes "whatever is nearest-pending in the shared queue, of any kind" — which naturally
includes `AgentProxy`, and makes the separate `deadline` parameter provably redundant (training's
own queue entry *is* `deadline` whenever training is active, since `TrainingSystem.start(deadline)`
is what puts it there).

**Goal**: replace numeric-range dispatch with an explicit `ComponentKind` tag end to end
(Python *and* C++), and use that to close the `AgentProxy` batching-bound gap as part of the
same change — not just rename things.

## Design

### `ComponentKind`

A plain Python `IntEnum` in `srl/component/rollout/engine/event.py` (**not** `simulator.py` —
corrected after checking the layering: `PythonRolloutInstance.advance_iterations`, which also
needs this value for its own comparison, lives in `component.rollout.engine`, a layer *below*
`simulator`. Putting `ComponentKind` in `simulator.py` would force the engine to import from the
simulator, inverting the established dependency direction. `event.py` already holds `EventKind`
for exactly this reason — a small tagging enum shared by the engine and everything above it —
and is re-exported through `engine/__init__.py`, so `simulator.py` imports `ComponentKind` the
same way it already imports `EngineEvent`/`PythonRolloutInstance`/etc.):

```python
class ComponentKind(IntEnum):
    INSTANCE = 0
    TRAINING = 1
    AGENT = 2
```

Ordering is chosen to preserve today's exact-tie precedence (instance before training before
agent on an identical timestamp — same as today's `cid < n_instances < n_instances + 1`).

This does **not** get a `py::enum_` pybind binding the way `EventKind`/`ReqStatus` do.
`EventKind` is exposed because it flows C++ → Python as real engine output Python code
inspects (`event.kind.name == "REQUEST_COMPLETE"`). `ComponentKind` only ever flows
Python → C++, as an opaque tie-break tag C++ never hands back — a plain int crossing the
boundary (exactly like `t_top`/`id_top` already do today) is sufficient. C++ keeps its own
internal, unexposed `enum class ComponentKind` purely for its own comparison readability; the
two enums' integer values are kept in sync by convention, the same way `instance_id` values
already are.

### Heap entries: `(float, ComponentKind, int)`

Every heap-construction site changes from `(t, cid)` to `(t, ComponentKind.X, id)`:
- `_seed_events`: instances push `(event.t, ComponentKind.INSTANCE, inst.instance_id)`;
  training pushes `(train_event.t, ComponentKind.TRAINING, 0)`; agent pushes
  `(agent_event.t, ComponentKind.AGENT, 0)`.
- `_refresh_agent_proxy_event`: same agent push.
- `_run_engine`'s "produce next event" tail: same instance push.

`_run_engine`'s dispatch:

```python
t_event, kind, extra = heapq.heappop(queue)
if kind is ComponentKind.TRAINING:
    ...
    break
if kind is ComponentKind.AGENT:
    ...
    continue
iid = extra
event = events.pop(iid)
inst = self.instances[iid]
```

`n_instances = len(self.instances)` stops being threaded through `_run_engine`/`_seed_events`/
`_top_instance_event` as a per-iteration local — it was only ever needed to compute the two
magic boundary values, which no longer exist.

### The unified "top" bound

`_top_instance_event(queue, n_instances)` is deleted. In its place, a trivial peek:

```python
def _queue_top(queue: list[tuple[float, ComponentKind, int]]) -> tuple[float, ComponentKind, int] | None:
    """Whatever is nearest-pending in the shared queue right now, of any kind.

    Correct as the iteration-batching bound for whichever instance is currently
    producing its next event: that instance's own entry was already popped this
    loop iteration, so everything left in `queue` is legitimately "someone else"
    (another instance, training, or the agent proxy) -- heapq's own invariant
    guarantees `queue[0]` is the minimum, no scan needed.
    """
    return queue[0] if queue else None
```

Called at `_run_engine`'s one `advance_iterations` call site, replacing both
`_top_instance_event(queue, n_instances)` and the separate `math.inf if deadline is None else
deadline` argument:

```python
next_event, n_done, t_done, n_stats = inst.advance_iterations(
    self.rollout_version,
    speculative,
    self._iteration_speculative,
    _queue_top(queue),
)
```

**Why this is sound, not just shorter** (verified, not assumed):
- *Training*: when `deadline is not None`, `training_system.start(deadline)` guarantees a
  `(deadline, ComponentKind.TRAINING, 0)` entry exists in the queue for the whole duration
  training is in progress, so it was always exactly representable as a `queue` entry — passing
  it a second time as `deadline` was redundant 100% of the time it mattered, not just usually.
  When `deadline is None`, there is and was no training bound at all.
- *Stale `AgentProxy` duplicates* (from `_refresh_agent_proxy_event`'s targeted refresh, which
  can leave an old, superseded entry physically in the heap): a stale entry's time is always
  `>=` the current true nearest `AgentProxy` answer, by construction (parking only ever adds
  calls, which can only make "nearest" earlier-or-equal, never later). So a stale duplicate can
  never make `queue[0]` incorrectly *tight*; at worst it ties with the fresh, correct entry,
  which is harmless for a bound.
- *Nothing pending*: `queue` empty → `None` → `has_top=False` on both backends, identical to
  today's `has_top=False` case.

### `advance_iterations`: both backends, mirrored

Native Python (`srl/component/rollout/engine/instance.py`, `PythonRolloutInstance`):

```python
def advance_iterations(
    self,
    version: int,
    first_speculative: bool,
    iter_speculative: bool,
    top: tuple[float, ComponentKind, int] | None,
) -> tuple[EngineEvent | None, int, float, int]:
    ...
    earliest = top is None or (event.t, ComponentKind.INSTANCE, self.instance_id) < top
    if event.kind is not EventKind.ITERATION_DONE or not earliest:
        return event, n_committed, last_committed_t, n_stats
    ...
```

(`deadline` parameter and the `event.t > deadline` check are both removed; `earliest` now
subsumes what `deadline` used to check.)

C++ (`srl/component/rollout/engine_cpp/include/engine/instance.h`, `src/instance.cc`):

```cpp
enum class ComponentKind : int { kInstance = 0, kTraining = 1, kAgent = 2 };

IterationBatch advance_iterations(int version, bool first_speculative,
                                  bool iter_speculative, bool has_top,
                                  double t_top, ComponentKind kind_top, int id_top);
```

```cpp
bool earliest = !has_top ||
                std::tie(ev->t, ComponentKind::kInstance, instance_id_) <
                std::tie(t_top, kind_top, id_top);
if (ev->kind != EventKind::kIterationDone || !earliest) {
  out.pending = std::move(ev);
  return out;
}
```

(`double deadline` parameter and the `ev->t > deadline` disjunct are both removed.)

**Verified landmine this avoids**: the current comparison is `instance_id_ < iid_top` — a bare
int comparison. If a generalized "top" reused bare `0` as a placeholder id for both
`TRAINING` and `AGENT` without a kind discriminator, instance 0 would compare `0 < 0 → False`
against either on an exact-time tie, silently conflating "instance 0" with "training" or
"agent" in the ordering. The `(t, kind, id)` lexicographic comparison avoids this: kind is
compared before id, so the collision can't happen.

### `bindings.cc` trampoline

```cpp
.def(
    "advance_iterations",
    [](srl::engine::RolloutInstance& self, int version,
       bool first_speculative, bool iter_speculative, py::object top) -> py::tuple {
      bool has_top = !top.is_none();
      double t_top = 0.0;
      auto kind_top = srl::engine::ComponentKind::kInstance;
      int id_top = 0;
      if (has_top) {
        auto tup = top.cast<py::tuple>();
        t_top = tup[0].cast<double>();
        kind_top = static_cast<srl::engine::ComponentKind>(tup[1].cast<int>());
        id_top = tup[2].cast<int>();
      }
      auto batch = self.advance_iterations(version, first_speculative,
                                           iter_speculative, has_top,
                                           t_top, kind_top, id_top);
      ...  // unchanged below this point
    },
    py::arg("version"), py::arg("first_speculative"),
    py::arg("iter_speculative"), py::arg("top"));
```

(`py::arg("deadline")` removed; `top` now expected as a 3-tuple.)

## Files touched

- `srl/component/rollout/engine/event.py` — `ComponentKind`, re-exported via `engine/__init__.py`.
- `srl/simulator/simulator.py` — `_queue_top` (replacing `_top_instance_event`),
  all heap-construction sites, `_run_engine` dispatch, the one `advance_iterations` call site.
- `srl/component/rollout/engine/instance.py` — `PythonRolloutInstance.advance_iterations`.
- `srl/component/rollout/engine_cpp/include/engine/instance.h`, `src/instance.cc` — mirror enum,
  signature, comparison.
- `srl/component/rollout/engine_cpp/bindings.cc` — trampoline.
- `.so` rebuild: fresh CMake directory, atomic swap (established procedure from earlier in this
  project's history — never rebuild the committed `.so` in place).
- `tests/test_agentic_simulator.py` — fix the stale `_run_engine`'s `iid < 0` branch" docstring
  reference (line 7), left over from before the component-queue unification landed.

## Testing

1. **New regression test**: the batched-decode path (`_batches_iterations` true, i.e. no
   `JsonlStore` or an excluded instance stream) must now stop exactly at a pending `AgentProxy`
   fire time, not overshoot it. Mirrors the existing non-batched
   `TestTargetedRefreshFixesStaleness` in `tests/test_run_engine_components.py`, but forces the
   batched path instead of passing a real store.
2. `examples/analysis/diff_backends.py`, both modes — the primary gate for native/C++ drift in
   the new comparison; this is exactly the kind of divergence it exists to catch.
3. Full `pytest` suite — exact FAILED/ERROR node-id set comparison against current `HEAD`, not
   just counts.
4. `examples/simulate/psrl_aligned.sh` / `verl_aligned.sh` — expected byte-identical: neither
   config is agentic, so no `AgentProxy` entries ever exist in those runs, meaning the new bound
   is a no-op there. Any difference would be a real finding, not expected.
5. A dedicated agentic-workload run through the batched path (new, not one of the aligned
   scripts) showing the before/after behavior delta directly — the overshoot closing is the
   actual fix, so it should be demonstrated, not just asserted absent in the other gates.

## Out of scope (follow-up, not this change)

- Updating `SimRL-demo/agentic-simulation-walkthrough.md` (§2.2's dispatch code excerpt, §5.5's
  "known gap, not fixed" framing) to reflect this change once it lands.
- Any further unification of `RolloutInstance.advance_one_event`/`commit_last_event`/
  `undo_last_event` signatures — out of scope, untouched by this change.
