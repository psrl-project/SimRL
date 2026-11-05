# Component-Kind Dispatch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the engine's numeric-range component dispatch (`cid == n_instances` / `cid == n_instances + 1`) with an explicit `ComponentKind` tag on every shared-queue entry, and use that to unify `advance_iterations`' two separate, overlapping bounds (`top_instance_event` + `deadline`) into one — closing a real gap where the batched-decode path had no bound against `AgentProxy`'s pending time at all.

**Architecture:** `ComponentKind` (`IntEnum`: `INSTANCE=0, TRAINING=1, AGENT=2`) lives in `srl/component/rollout/engine/event.py` next to `EventKind`, re-exported through `engine/__init__.py` — not in `simulator.py`, since `PythonRolloutInstance.advance_iterations` (a layer below `simulator`) also needs it, and the engine must not import from the simulator. Every heap entry becomes `(float, ComponentKind, int)`. `advance_iterations` on both backends drops its separate `deadline` parameter and widens `top` from 2 elements to 3; the "top" bound passed in becomes simply "whatever's nearest-pending in the shared queue right now" (`queue[0]`, correct because the calling instance's own entry was already popped this loop iteration), which subsumes training's old separate bound and — new — bounds against `AgentProxy` too.

**Tech Stack:** Python 3.12, pybind11, CMake, pytest.

## Global Constraints

- Activate the project's conda environment before running anything: `source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh`.
- No backward-compatibility shims. Remove the old `_top_instance_event`/2-tuple/`deadline`-parameter paths outright; do not keep them alongside the new ones.
- Never rebuild the committed `.so` in place. Always configure a fresh, empty CMake build directory and atomically swap the result in (`cp ... .so.new && mv .so.new .so`), never edit the committed path's `.so` directly mid-build.
- This is a cross-language, atomic change: Python call sites, the native backend, and the C++ backend must all agree on the same `(float, ComponentKind, int)` shape before any of it is committed. Do not commit an intermediate state where the two backends disagree — `examples/analysis/diff_backends.py --mode batching` exercises exactly this and will fail loudly if they do.
- Before claiming "byte-identical" or "no regression" for any verification gate, capture a true before-baseline first (swap the touched files back to `git show HEAD:<path>`, run the gate, restore, run again, diff) — do not assume past runs in this conversation still reflect the current `HEAD`.
- Full pytest comparisons must be by exact FAILED/ERROR node-ID set, not just counts (`grep -E "^(FAILED|ERROR) " | sed -E 's/^(FAILED|ERROR) ([^ ]+).*/\2/' | sort -u`, then `diff`).
- `PYTHONPATH="/tmp/sitecustomize_shim:$PYTHONPATH"` must be set for any pytest run (stubs a broken external `psrl` dependency unrelated to this change) with `--continue-on-collection-errors`.
- Stage files by exact path, never `git add -A`/`git add .` — this is a heavily-shared, concurrently-modified filesystem; `git status`/`git diff --name-only` routinely shows 40-60 unrelated dirty files from other sessions that must never be touched.
- Commit messages end with `Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>`.
- The design this plan implements is fully specified in `docs/superpowers/specs/2026-10-31-component-kind-dispatch-design.md` — read it for the full correctness reasoning (why `queue[0]` is a sound unified bound, the instance-id-0 collision landmine the kind tag avoids) if anything below is unclear.

---

### Task 1: ComponentKind dispatch + unified batching bound, both backends

**Files:**
- Modify: `srl/component/rollout/engine/event.py` (add `ComponentKind`)
- Modify: `srl/component/rollout/engine/__init__.py` (export it)
- Modify: `srl/simulator/simulator.py:16-18,42-52,754-776,1036-1070,1072-1286` (import, `_queue_top`, `_seed_events`, `_refresh_agent_proxy_event`, `_run_engine`)
- Modify: `srl/component/rollout/engine/instance.py:1-16,801-845` (import, `advance_iterations`)
- Modify: `srl/component/rollout/engine_cpp/include/engine/instance.h:143-160` (enum, signature)
- Modify: `srl/component/rollout/engine_cpp/src/instance.cc:546-569` (comparison body)
- Modify: `srl/component/rollout/engine_cpp/bindings.cc:613-637` (trampoline)
- Modify: `tests/test_run_engine_components.py` (new test class)
- Modify: `tests/test_agentic_simulator.py:1-10` (stale docstring reference)
- Rebuild: `srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so`

**Interfaces:**
- Produces: `srl.component.rollout.engine.ComponentKind` (`IntEnum`, importable from the package root same as `EventKind`).
- Produces: `Simulator._queue_top(queue) -> tuple[float, ComponentKind, int] | None` (replaces the deleted `_top_instance_event`).
- Changes (both backends): `advance_iterations(version, first_speculative, iter_speculative, top)` — `top` is now `tuple[float, ComponentKind, int] | None`; the `deadline` parameter is removed entirely.

---

- [ ] **Step 1: Write the failing test**

Append to `tests/test_run_engine_components.py` (all imports it needs — `UnifiedRoofline`, `FixedTrainingLatency`, `FixedTrainingMemory`, `TrainingCostModel`, `VerlPolicy`, `SimConfig`, `Simulator`, `AgenticGroup`, `AgenticTrajectory`, `AgenticWorkload`, `ToolTurn` — are already imported at the top of the file):

```python
class TestBatchedPathBoundsAgainstAgentProxy:
    def test_batched_decode_stops_exactly_at_the_agent_fire_time(self):
        """Without a telemetry store, every instance takes the batched
        advance_iterations path (_batches_iterations is True whenever
        self.store is None). Before this fix, that path had no bound
        against AgentProxy's pending time at all -- only against other
        instances and training's separate deadline argument -- so a tool
        call could resolve later than its real fire_time. This is the
        documented gap in SimRL-demo/agentic-simulation-walkthrough.md's
        5.5 section. Uses the exact scenario and cost model from that
        doc's worked example, not the shared `_sim()` helper's cost model
        -- that one does not have enough batching headroom to exhibit the
        gap (verified: a simpler scenario under `_sim()`'s cost model
        resolves exactly even today).
        """
        cost = UnifiedRoofline(F=0.01, W=0.002, G=0.0005, A_p=0, A_d=0.0005)
        training_cost = TrainingCostModel(FixedTrainingLatency(0.05), FixedTrainingMemory(0))
        group = AgenticGroup(
            group_id=0,
            prompt_len=4,
            trajectories=(
                AgenticTrajectory(first_gen_len=8),
                AgenticTrajectory(
                    first_gen_len=4,
                    turns=(ToolTurn(tool_tokens=2, tool_latency=0.04, next_gen_len=6),),
                ),
                AgenticTrajectory(first_gen_len=8),
                AgenticTrajectory(first_gen_len=2),
            ),
        )
        workload = AgenticWorkload.from_groups([group])
        cfg = SimConfig(
            batch_size=1,
            group_size=4,
            n_versions=1,
            agentic_workload=workload,
            ingress_window_groups=1,
            n_instances=2,
            kv_blocks=4,
            block_size=4,
            token_budget=64,
        )
        sim = Simulator(
            rollout_cost=cost,
            training_cost=training_cost,
            policy=VerlPolicy(staleness_threshold=2.0),
            cfg=cfg,
            backend="native",
        )  # No store passed: every instance takes the batched path.
        assert sim._batches_iterations(0)
        assert sim._batches_iterations(1)

        park_log = []
        orig_park = sim._park_for_tool_call

        def traced_park(req):
            parked = orig_park(req)
            if parked:
                park_log.append(sim.t)
            return parked

        sim._park_for_tool_call = traced_park

        resume_log = []
        orig_commit = sim.agent_proxy.commit_last_event

        def traced_commit():
            req = orig_commit()
            resume_log.append(sim.t)
            return req

        sim.agent_proxy.commit_last_event = traced_commit

        sim.run()

        assert len(park_log) == 1
        assert len(resume_log) == 1
        park_t = park_log[0]
        resume_t = resume_log[0]
        expected = park_t + 0.04
        assert resume_t == expected, (
            f"batched decode must stop exactly at the agent's fire time: "
            f"parked at {park_t}, tool_latency=0.04, expected resume={expected}, "
            f"got {resume_t}"
        )
```

- [ ] **Step 2: Run the test, confirm it fails for the expected reason**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
python -m pytest tests/test_run_engine_components.py::TestBatchedPathBoundsAgainstAgentProxy -v
```

Expected: `FAILED`, with the assertion message showing `expected_resume=0.09 ... got 0.09999999999999999` (or equivalent float literal) — confirms the gap is real on current code, not a typo in the test. Do not proceed if it fails for any other reason (e.g. an import error, an unrelated crash) — that means the test itself is wrong, fix it first.

- [ ] **Step 3: Add `ComponentKind` to `event.py`**

Read the current top of `srl/component/rollout/engine/event.py` (shown in full above) and add the new enum right after `EventKind`'s closing (`PREEMPT = "preempt"` line), before the blank lines leading into `@dataclass class EngineEvent`:

```python
class ComponentKind(IntEnum):
    """Which kind of participant produced a shared-queue entry.

    Ordering matters, not just identity: queue entries sort by
    `(t, kind, id)`, so on an exact-time tie this is the tie-break
    precedence -- an instance's own event is committed before training's,
    which is committed before the agent proxy's, matching the historical
    behavior when these were encoded as numeric ranges
    (`cid < n_instances < n_instances + 1`).
    """

    INSTANCE = 0
    TRAINING = 1
    AGENT = 2
```

Add `IntEnum` to the existing `from enum import Enum` import line, changing it to `from enum import Enum, IntEnum`.

- [ ] **Step 4: Export `ComponentKind` from the engine package**

Edit `srl/component/rollout/engine/__init__.py`:

```python
"""Engine module: the request model and instance simulation."""

from .event import ComponentKind, EngineEvent, EventKind
from .instance import PythonRolloutInstance, blocks_for
from .request import ReqStatus, Request, Segment
from .snapshot import InstanceSnapshot, record_request
from .state import InstanceLoad, InstanceView, StepStat, TrajView, traj_view

__all__ = [
    "ComponentKind",
    "EngineEvent",
    "EventKind",
    "InstanceLoad",
    "InstanceSnapshot",
    "InstanceView",
    "PythonRolloutInstance",
    "ReqStatus",
    "Request",
    "Segment",
    "StepStat",
    "TrajView",
    "blocks_for",
    "record_request",
    "traj_view",
]
```

- [ ] **Step 5: Confirm the new enum imports cleanly**

```bash
python -c "from srl.component.rollout.engine import ComponentKind; print(list(ComponentKind)); print(ComponentKind.INSTANCE < ComponentKind.TRAINING < ComponentKind.AGENT)"
```

Expected: `[<ComponentKind.INSTANCE: 0>, <ComponentKind.TRAINING: 1>, <ComponentKind.AGENT: 2>]` then `True`.

- [ ] **Step 6: Update `simulator.py`'s import line**

Change:

```python
from ..component.rollout.engine import EngineEvent, PythonRolloutInstance, ReqStatus, Request
```

to:

```python
from ..component.rollout.engine import ComponentKind, EngineEvent, PythonRolloutInstance, ReqStatus, Request
```

- [ ] **Step 7: Replace `_top_instance_event` with `_queue_top`**

Replace the entire current function (lines 42-52):

```python
def _top_instance_event(queue: list[tuple[float, int]], n_instances: int) -> tuple[float, int] | None:
    """Earliest real instance event still pending, ignoring the training and agent entries.

    `advance_iterations` prices the deadline cutoff itself from its own `deadline`
    argument, so this must stay instance-only: the C++ binding's `top` parameter
    casts its second element to an instance id. Real instance component ids are
    exactly `[0, n_instances)`; the training system and agent proxy are the two
    fixed component ids right after that range (see `_run_engine`).
    """
    candidates = [item for item in queue if item[1] < n_instances]
    return min(candidates) if candidates else None
```

with:

```python
def _queue_top(
    queue: list[tuple[float, ComponentKind, int]],
) -> tuple[float, ComponentKind, int] | None:
    """Whatever is nearest-pending in the shared queue right now, of any kind.

    Correct as `advance_iterations`' batching bound for whichever instance is
    currently producing its next event: that instance's own entry was already
    popped this loop iteration (see `_run_engine`), so everything left in
    `queue` is legitimately "someone else" -- another instance, training, or
    the agent proxy. `heapq`'s own invariant guarantees `queue[0]` is the
    minimum, no scan needed. This single value replaces two previously
    separate bounds: the old instance-only `_top_instance_event`, and
    `advance_iterations`' old separate `deadline` argument -- whenever
    training is active, its own queue entry already equals `deadline`
    (`TrainingSystem.start(deadline)` is what puts it there), so passing
    both was always redundant.
    """
    return queue[0] if queue else None
```

- [ ] **Step 8: Update `_seed_events`**

Replace the current body (lines 1036-1070):

```python
    def _seed_events(
        self,
        events: dict[int, EngineEvent],
        queue: list[tuple[float, float]],
        deadline: float | None = None,
    ) -> None:
        """Produce one pending event for every active instance, plus the training
        system and the agent proxy if either has something pending.

        `deadline` is only consulted to tell whether a training step is
        meant to be running this call -- it does not (re-)start
        `self.training_system`, which happens once, in `_run_engine`, before
        the first seed. Every later reseed within that same `_run_engine`
        call just re-asks it: `TrainingSystem.advance_one_event` always
        returns the same fixed answer once started, so this is idempotent.
        `_undo_and_align` clears `queue` wholesale, so every reseed after
        that has to put all of this back.
        """
        assert not events and not queue, "Events must be empty before seeding."
        n_instances = len(self.instances)
        for inst in self.instances:
            # `n_active` because reading `running`/`waiting` converts a whole vector on C++.
            if inst.n_active == 0:
                continue
            event = inst.advance_one_event(self.rollout_version)
            if event is not None:
                events[inst.instance_id] = event
                heapq.heappush(queue, (event.t, inst.instance_id))
        if deadline is not None:
            train_event = self.training_system.advance_one_event()
            if train_event is not None:
                heapq.heappush(queue, (train_event.t, n_instances))
        agent_event = self.agent_proxy.advance_one_event()
        if agent_event is not None:
            heapq.heappush(queue, (agent_event.t, n_instances + 1))
```

with:

```python
    def _seed_events(
        self,
        events: dict[int, EngineEvent],
        queue: list[tuple[float, ComponentKind, int]],
        deadline: float | None = None,
    ) -> None:
        """Produce one pending event for every active instance, plus the training
        system and the agent proxy if either has something pending.

        `deadline` is only consulted to tell whether a training step is
        meant to be running this call -- it does not (re-)start
        `self.training_system`, which happens once, in `_run_engine`, before
        the first seed. Every later reseed within that same `_run_engine`
        call just re-asks it: `TrainingSystem.advance_one_event` always
        returns the same fixed answer once started, so this is idempotent.
        `_undo_and_align` clears `queue` wholesale, so every reseed after
        that has to put all of this back.
        """
        assert not events and not queue, "Events must be empty before seeding."
        for inst in self.instances:
            # `n_active` because reading `running`/`waiting` converts a whole vector on C++.
            if inst.n_active == 0:
                continue
            event = inst.advance_one_event(self.rollout_version)
            if event is not None:
                events[inst.instance_id] = event
                heapq.heappush(queue, (event.t, ComponentKind.INSTANCE, inst.instance_id))
        if deadline is not None:
            train_event = self.training_system.advance_one_event()
            if train_event is not None:
                heapq.heappush(queue, (train_event.t, ComponentKind.TRAINING, 0))
        agent_event = self.agent_proxy.advance_one_event()
        if agent_event is not None:
            heapq.heappush(queue, (agent_event.t, ComponentKind.AGENT, 0))
```

(`n_instances = len(self.instances)` is gone — nothing in this function needs it anymore.)

- [ ] **Step 9: Update `_refresh_agent_proxy_event`**

Replace the push at the end of the current body (lines 754-776, only the last 3 lines actually change):

```python
        self.agent_proxy.undo_last_event()
        event = self.agent_proxy.advance_one_event()
        if event is not None:
            heapq.heappush(queue, (event.t, len(self.instances) + 1))
```

with:

```python
        self.agent_proxy.undo_last_event()
        event = self.agent_proxy.advance_one_event()
        if event is not None:
            heapq.heappush(queue, (event.t, ComponentKind.AGENT, 0))
```

Also update the method's type hint on its `queue` parameter from `list[tuple[float, int]]` to `list[tuple[float, ComponentKind, int]]`.

- [ ] **Step 10: Update `_run_engine`'s dispatch and its one `advance_iterations` call site**

In the `_run_engine` method (lines 1072-1286), make these changes:

1. The `events`/`queue` local declarations (inside the method body, right after the docstring):

```python
        events: dict[int, EngineEvent] = {}
        queue: list[tuple[float, float]] = []  # (event_time, component_id)
```

becomes:

```python
        events: dict[int, EngineEvent] = {}
        queue: list[tuple[float, ComponentKind, int]] = []  # (event_time, kind, id)
```

2. The dispatch pop and the training/agent branches:

```python
        while queue:
            t_event, cid = heapq.heappop(queue)
            n_instances = len(self.instances)

            # --- Training deadline reached: broadcast undo, commit, exit ---
            if cid == n_instances:
                self._undo_and_align(events, queue, deadline, force_align_t_local=True)
                self.agent_proxy.undo_last_event()
                self.training_system.commit_last_event()
                self.telemetry.sync_all(self.instances)
                break

            # --- Agent proxy entry: a tool call may have fired ---
            if cid == n_instances + 1:
                # May be a stale duplicate left behind by an earlier targeted
                # refresh (`_refresh_agent_proxy_event`): heapq cannot remove an
                # arbitrary element, so a superseded entry is just discarded
                # once its time no longer matches the live answer.
                current = self.agent_proxy.advance_one_event()
                if current is None or current.t != t_event:
                    continue
                # A tool call genuinely fired. Broadcast: the resumed request can
                # land on any instance once routed, same as any other
                # dispatchable completion -- not targeted, unlike parking.
                self._undo_and_align(events, queue, t_event, force_align_t_local=True)
                self.telemetry.sync_all(self.instances)
                self._resume_from_tool_call()
                if not self._stage():
                    self._dispatch_router()
                self._seed_events(events, queue, deadline)
                continue

            event = events.pop(cid)
            inst = self.instances[cid]
```

becomes:

```python
        while queue:
            t_event, kind, extra = heapq.heappop(queue)

            # --- Training deadline reached: broadcast undo, commit, exit ---
            if kind is ComponentKind.TRAINING:
                self._undo_and_align(events, queue, deadline, force_align_t_local=True)
                self.agent_proxy.undo_last_event()
                self.training_system.commit_last_event()
                self.telemetry.sync_all(self.instances)
                break

            # --- Agent proxy entry: a tool call may have fired ---
            if kind is ComponentKind.AGENT:
                # May be a stale duplicate left behind by an earlier targeted
                # refresh (`_refresh_agent_proxy_event`): heapq cannot remove an
                # arbitrary element, so a superseded entry is just discarded
                # once its time no longer matches the live answer.
                current = self.agent_proxy.advance_one_event()
                if current is None or current.t != t_event:
                    continue
                # A tool call genuinely fired. Broadcast: the resumed request can
                # land on any instance once routed, same as any other
                # dispatchable completion -- not targeted, unlike parking.
                self._undo_and_align(events, queue, t_event, force_align_t_local=True)
                self.telemetry.sync_all(self.instances)
                self._resume_from_tool_call()
                if not self._stage():
                    self._dispatch_router()
                self._seed_events(events, queue, deadline)
                continue

            # kind is ComponentKind.INSTANCE
            iid = extra
            event = events.pop(iid)
            inst = self.instances[iid]
```

3. The rest of the loop body (cross-instance handling, completion processing) references `inst`/`event`/`cross_instance`, never `cid` directly, **except** the "produce next event from this instance" tail and the `advance_iterations` call. Update that tail:

```python
            # --- Produce next event from this instance ---
            if inst.n_active > 0:
                # A non-undoable event's successor is produced without a snapshot.
                speculative = event.kind.name in self._undoable_kinds
                if self._batches_iterations(inst.instance_id):
                    # NOTE(claude): This loop only commits an ITERATION_DONE and asks for the
                    # next event, so the engine does that itself for every one that would be
                    # popped next anyway. The steps and their order are unchanged.
                    next_event, n_done, t_done, n_stats = inst.advance_iterations(
                        self.rollout_version,
                        speculative,
                        self._iteration_speculative,
                        _top_instance_event(queue, n_instances),
                        math.inf if deadline is None else deadline,
                    )
                    if n_done:
                        self.t = max(self.t, t_done)
                        # Leave out the trailing row, which belongs to the pending event.
                        self.telemetry.sync(inst, stats_upto=n_stats)
                elif speculative:
                    next_event = inst.advance_one_event(self.rollout_version)
                else:
                    next_event = inst.advance_one_event_committed(self.rollout_version)
                if next_event is not None:
                    events[inst.instance_id] = next_event
                    heapq.heappush(queue, (next_event.t, inst.instance_id))
```

becomes:

```python
            # --- Produce next event from this instance ---
            if inst.n_active > 0:
                # A non-undoable event's successor is produced without a snapshot.
                speculative = event.kind.name in self._undoable_kinds
                if self._batches_iterations(inst.instance_id):
                    # NOTE(claude): This loop only commits an ITERATION_DONE and asks for the
                    # next event, so the engine does that itself for every one that would be
                    # popped next anyway. The steps and their order are unchanged.
                    next_event, n_done, t_done, n_stats = inst.advance_iterations(
                        self.rollout_version,
                        speculative,
                        self._iteration_speculative,
                        _queue_top(queue),
                    )
                    if n_done:
                        self.t = max(self.t, t_done)
                        # Leave out the trailing row, which belongs to the pending event.
                        self.telemetry.sync(inst, stats_upto=n_stats)
                elif speculative:
                    next_event = inst.advance_one_event(self.rollout_version)
                else:
                    next_event = inst.advance_one_event_committed(self.rollout_version)
                if next_event is not None:
                    events[inst.instance_id] = next_event
                    heapq.heappush(queue, (next_event.t, ComponentKind.INSTANCE, inst.instance_id))
```

4. `math` is still used elsewhere in the file (`self._ingress_cap = ... math.inf`, a docstring reference) — do not remove the `import math` line.

- [ ] **Step 11: Confirm the module still imports cleanly**

```bash
python -c "import srl.simulator.simulator"
```

Expected: no output, no error.

- [ ] **Step 12: Update `PythonRolloutInstance.advance_iterations` (native backend)**

In `srl/component/rollout/engine/instance.py`, change the import line:

```python
from .event import EngineEvent, EventKind
```

to:

```python
from .event import ComponentKind, EngineEvent, EventKind
```

Replace the method (current lines 801-845):

```python
    def advance_iterations(
        self,
        version: int,
        first_speculative: bool,
        iter_speculative: bool,
        top: tuple[float, int] | None,
        deadline: float,
    ) -> tuple[EngineEvent | None, int, float, int]:
        """
        Produce events, committing each ITERATION_DONE the simulator would pop next.

        The simulator only commits an ITERATION_DONE and asks for the next event, so doing
        that here takes the same steps in the same order. An event ends the batch,
        uncommitted, when it is not ITERATION_DONE, ends past `deadline`, or does not sort
        below `top`. Mirrors the C++ engine's method of the same name.

        Args:
            version (int): Rollout version the generated tokens belong to.
            first_speculative (bool): Whether the first event is produced with a snapshot.
            iter_speculative (bool): Whether each event after a committed one is.
            top (tuple[float, int] | None): `(t, instance_id)` of the other instances'
                earliest pending event, or None if there is none.
            deadline (float): Latest time a committed event may end at.

        Returns:
            tuple[EngineEvent | None, int, float, int]: The event left for the caller, how
                many events were committed, the time of the last of them, and how many
                `step_stats` rows are committed.
        """
        n_committed = 0
        last_committed_t = self.t_local
        speculative = first_speculative
        while True:
            n_stats = len(self.step_stats)
            event = (
                self.advance_one_event(version)
                if speculative
                else self.advance_one_event_committed(version)
            )
            if event is None:
                return None, n_committed, last_committed_t, n_stats
            earliest = top is None or (event.t, self.instance_id) < top
            if event.kind is not EventKind.ITERATION_DONE or event.t > deadline or not earliest:
                return event, n_committed, last_committed_t, n_stats
            self.commit_last_event()
```

with:

```python
    def advance_iterations(
        self,
        version: int,
        first_speculative: bool,
        iter_speculative: bool,
        top: tuple[float, ComponentKind, int] | None,
    ) -> tuple[EngineEvent | None, int, float, int]:
        """
        Produce events, committing each ITERATION_DONE the simulator would pop next.

        The simulator only commits an ITERATION_DONE and asks for the next event, so doing
        that here takes the same steps in the same order. An event ends the batch,
        uncommitted, when it is not ITERATION_DONE or does not sort below `top`. `top` is
        "whatever's nearest-pending in the shared queue" (see `Simulator._queue_top`), which
        already covers what a separate `deadline` argument used to: whenever training is
        active, its own queue entry's time already equals the deadline. Mirrors the C++
        engine's method of the same name.

        Args:
            version (int): Rollout version the generated tokens belong to.
            first_speculative (bool): Whether the first event is produced with a snapshot.
            iter_speculative (bool): Whether each event after a committed one is.
            top (tuple[float, ComponentKind, int] | None): `(t, kind, id)` of whatever is
                nearest-pending elsewhere in the shared queue, or None if there is none.

        Returns:
            tuple[EngineEvent | None, int, float, int]: The event left for the caller, how
                many events were committed, the time of the last of them, and how many
                `step_stats` rows are committed.
        """
        n_committed = 0
        last_committed_t = self.t_local
        speculative = first_speculative
        while True:
            n_stats = len(self.step_stats)
            event = (
                self.advance_one_event(version)
                if speculative
                else self.advance_one_event_committed(version)
            )
            if event is None:
                return None, n_committed, last_committed_t, n_stats
            earliest = top is None or (event.t, ComponentKind.INSTANCE, self.instance_id) < top
            if event.kind is not EventKind.ITERATION_DONE or not earliest:
                return event, n_committed, last_committed_t, n_stats
            self.commit_last_event()
```

- [ ] **Step 13: Run the new test — native backend only, confirm it now passes**

```bash
export PYTHONPATH="/tmp/sitecustomize_shim:$PYTHONPATH"
python -m pytest tests/test_run_engine_components.py::TestBatchedPathBoundsAgainstAgentProxy -v
```

Expected: `PASSED`. This confirms the fix is correct in principle on the native backend. The C++ backend is not touched yet — do not commit here, `diff_backends.py --mode batching` would now fail because the two backends disagree on `advance_iterations`' signature.

- [ ] **Step 14: Run the broader native-only regression suite**

```bash
python -m pytest tests/test_run_engine_components.py tests/test_agentic_simulator.py tests/test_trajectory.py tests/test_agent_proxy.py tests/test_training_system.py tests/test_kv_scenarios.py -q
```

Expected: all pass (this file set does not exercise the C++ backend directly, only `backend="native"`).

- [ ] **Step 15: Update the C++ header**

In `srl/component/rollout/engine_cpp/include/engine/instance.h`, insert the new enum directly above the `RolloutInstance` class (or at an equivalent namespace-scope location near the top of the file, alongside `blocks_for`) — read the file's current top (shown above: `blocks_for` is declared right after the `namespace srl::engine {` line) and add:

```cpp
// Which kind of participant produced a shared-queue entry on the Python
// side. Ordering matters: entries there sort by (t, kind, id), so on an
// exact-time tie this is the precedence -- mirrors
// srl.component.rollout.engine.event.ComponentKind. Not exposed to Python
// via pybind: this value only ever flows Python -> C++, as an opaque
// tie-break tag this engine never hands back, so a plain int crossing the
// boundary (same as t_top/id_top already do) is enough -- see the design
// doc for why a shared pybind-registered type isn't needed here.
enum class ComponentKind : int {
  kInstance = 0,
  kTraining = 1,
  kAgent = 2,
};
```

Then replace the `advance_iterations` declaration (current lines 151-160):

```cpp
  // Produce events the way the simulator's loop would, committing each
  // ITERATION_DONE that the loop would pop next anyway.
  //
  // NOTE(claude): An event ends the batch, uncommitted, when it is not
  // ITERATION_DONE, ends after `deadline`, or does not sort below
  // `(t_top, iid_top)`, the other instances' earliest pending event. The flags
  // mirror the loop's `undoable_events` choice for the first event and the rest.
  IterationBatch advance_iterations(int version, bool first_speculative,
                                    bool iter_speculative, bool has_top,
                                    double t_top, int iid_top, double deadline);
```

with:

```cpp
  // Produce events the way the simulator's loop would, committing each
  // ITERATION_DONE that the loop would pop next anyway.
  //
  // NOTE(claude): An event ends the batch, uncommitted, when it is not
  // ITERATION_DONE, or does not sort below (t_top, kind_top, id_top), the
  // nearest other pending entry in the shared queue (any kind -- another
  // instance, training, or the agent proxy). The flags mirror the loop's
  // `undoable_events` choice for the first event and the rest.
  IterationBatch advance_iterations(int version, bool first_speculative,
                                    bool iter_speculative, bool has_top,
                                    double t_top, ComponentKind kind_top,
                                    int id_top);
```

(`#include <tuple>` is already present at the top of this file, needed for `std::tie` in the next step.)

- [ ] **Step 16: Update the C++ implementation**

In `srl/component/rollout/engine_cpp/src/instance.cc`, replace `advance_iterations`'s body (current lines 546-569):

```cpp
RolloutInstance::IterationBatch RolloutInstance::advance_iterations(
    int version, bool first_speculative, bool iter_speculative, bool has_top,
    double t_top, int iid_top, double deadline) {
  IterationBatch out;
  out.last_committed_t = t_local_;
  bool speculative = first_speculative;
  while (true) {
    out.n_stats_committed = step_stats_.size();
    std::optional<EngineEvent> ev = speculative
                                        ? advance_one_event(version)
                                        : advance_one_event_committed(version);
    if (!ev.has_value()) return out;
    bool earliest = !has_top || ev->t < t_top ||
                    (ev->t == t_top && instance_id_ < iid_top);
    if (ev->kind != EventKind::kIterationDone || ev->t > deadline || !earliest) {
      out.pending = std::move(ev);
      return out;
    }
    commit_last_event();
    out.n_committed += 1;
    out.last_committed_t = ev->t;
    speculative = iter_speculative;
  }
}
```

with:

```cpp
RolloutInstance::IterationBatch RolloutInstance::advance_iterations(
    int version, bool first_speculative, bool iter_speculative, bool has_top,
    double t_top, ComponentKind kind_top, int id_top) {
  IterationBatch out;
  out.last_committed_t = t_local_;
  bool speculative = first_speculative;
  while (true) {
    out.n_stats_committed = step_stats_.size();
    std::optional<EngineEvent> ev = speculative
                                        ? advance_one_event(version)
                                        : advance_one_event_committed(version);
    if (!ev.has_value()) return out;
    bool earliest = !has_top ||
                    std::tie(ev->t, ComponentKind::kInstance, instance_id_) <
                        std::tie(t_top, kind_top, id_top);
    if (ev->kind != EventKind::kIterationDone || !earliest) {
      out.pending = std::move(ev);
      return out;
    }
    commit_last_event();
    out.n_committed += 1;
    out.last_committed_t = ev->t;
    speculative = iter_speculative;
  }
}
```

- [ ] **Step 17: Update the pybind trampoline**

In `srl/component/rollout/engine_cpp/bindings.cc`, replace the `advance_iterations` binding (current lines 613-637):

```cpp
      .def(
          "advance_iterations",
          [](srl::engine::RolloutInstance& self, int version,
             bool first_speculative, bool iter_speculative, py::object top,
             double deadline) -> py::tuple {
            bool has_top = !top.is_none();
            double t_top = 0.0;
            int iid_top = 0;
            if (has_top) {
              auto pair = top.cast<py::tuple>();
              t_top = pair[0].cast<double>();
              iid_top = pair[1].cast<int>();
            }
            auto batch = self.advance_iterations(version, first_speculative,
                                                 iter_speculative, has_top,
                                                 t_top, iid_top, deadline);
            py::object pending = batch.pending.has_value()
                                     ? py::cast(*batch.pending)
                                     : py::object(py::none());
            return py::make_tuple(pending, batch.n_committed,
                                  batch.last_committed_t,
                                  batch.n_stats_committed);
          },
          py::arg("version"), py::arg("first_speculative"),
          py::arg("iter_speculative"), py::arg("top"), py::arg("deadline"))
```

with:

```cpp
      .def(
          "advance_iterations",
          [](srl::engine::RolloutInstance& self, int version,
             bool first_speculative, bool iter_speculative,
             py::object top) -> py::tuple {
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
            py::object pending = batch.pending.has_value()
                                     ? py::cast(*batch.pending)
                                     : py::object(py::none());
            return py::make_tuple(pending, batch.n_committed,
                                  batch.last_committed_t,
                                  batch.n_stats_committed);
          },
          py::arg("version"), py::arg("first_speculative"),
          py::arg("iter_speculative"), py::arg("top"))
```

- [ ] **Step 18: Rebuild the `.so` from a fresh CMake directory**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
rm -rf /tmp/engine_cpp_build_component_kind
mkdir -p /tmp/engine_cpp_build_component_kind
cd /tmp/engine_cpp_build_component_kind
cmake /apdcephfs_zwfy/share_303760348/lhy/SimRL/srl/component/rollout/engine_cpp \
  -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR=/apdcephfs_zwfy/share_303760348/lhy/anaconda3/envs/dryrun-rl/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
make -j16
```

Expected: configures and builds with no errors (CMake deprecation warnings, if any, are pre-existing and fine). Produces `_engine_cpp.cpython-312-x86_64-linux-gnu.so` in the build directory.

- [ ] **Step 19: Verify the new build standalone before swapping it in**

```bash
python3 -c "
import sys
sys.path.insert(0, '/tmp/engine_cpp_build_component_kind')
import _engine_cpp
inst = _engine_cpp.CppRolloutInstance
print('CppRolloutInstance present:', inst is not None)
"
```

Expected: `CppRolloutInstance present: True`, no import error (a signature mismatch between the trampoline and the C++ method would surface here or on first real call, not necessarily at import time — Step 20 is the real check).

- [ ] **Step 20: Atomically swap the new `.so` into place**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
cp /tmp/engine_cpp_build_component_kind/_engine_cpp.cpython-312-x86_64-linux-gnu.so \
   srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so.new
mv srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so.new \
   srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so
```

- [ ] **Step 21: Smoke-test the C++ backend end to end**

```bash
python3 -c "
import sys
sys.path.insert(0, '/apdcephfs_zwfy/share_303760348/lhy/SimRL')
from srl.cost.rollout import UnifiedRoofline
from srl.cost.training import FixedTrainingLatency, FixedTrainingMemory, TrainingCostModel
from srl.policy.verl import VerlPolicy
from srl.simulator import SimConfig, Simulator
from srl.workload.agentic import AgenticGroup, AgenticTrajectory, AgenticWorkload, ToolTurn

cost = UnifiedRoofline(F=0.01, W=0.002, G=0.0005, A_p=0, A_d=0.0005)
training_cost = TrainingCostModel(FixedTrainingLatency(0.05), FixedTrainingMemory(0))
group = AgenticGroup(group_id=0, prompt_len=4, trajectories=(
    AgenticTrajectory(first_gen_len=8),
    AgenticTrajectory(first_gen_len=4, turns=(ToolTurn(tool_tokens=2, tool_latency=0.04, next_gen_len=6),)),
    AgenticTrajectory(first_gen_len=8),
    AgenticTrajectory(first_gen_len=2),
))
cfg = SimConfig(batch_size=1, group_size=4, n_versions=1, agentic_workload=AgenticWorkload.from_groups([group]),
    ingress_window_groups=1, n_instances=2, kv_blocks=4, block_size=4, token_budget=64)
sim = Simulator(rollout_cost=cost, training_cost=training_cost, policy=VerlPolicy(staleness_threshold=2.0),
                 cfg=cfg, backend='cpp')
result = sim.run()
print([(r.rid, r.generated, r.num_preemptions, r.prefix_hit_tokens) for r in result.consumed])
print('sim_time:', sim.t)
"
```

Expected: `[(0, 8, 0, 0), (1, 12, 0, 8), (2, 8, 1, 4), (3, 2, 0, 0)]` and `sim_time: 0.20999999999999996` — matches the native backend's result for the same scenario exactly (this is the same scenario the walkthrough doc and Step 1's test both use).

- [ ] **Step 22: Fix the stale docstring in `tests/test_agentic_simulator.py`**

Current (lines 1-10):

```python
"""End-to-end tests for multi-turn agentic trajectories: tool-call pauses and resumes.

Each trajectory is one `Request` object wrapped in a `Trajectory`
(`srl.component.agent`), kept in `Simulator.trajectories`. A turn ending with
more turns left pauses it (`Trajectory.park_for_next_turn`) instead of
retiring it, and it resumes via the engine's unified event queue (see
`_seed_events`/`_run_engine`'s `iid < 0` branch). `tests/test_kv_scenarios.py
::TestAgenticTurnBoundary` covers the KV mechanism in isolation; these tests
cover the Simulator-level wiring around it.
"""
```

Replace the stale parenthetical (`iid < 0` is leftover from before both the `AgentProxy` unification and this change):

```python
"""End-to-end tests for multi-turn agentic trajectories: tool-call pauses and resumes.

Each trajectory is one `Request` object wrapped in a `Trajectory`
(`srl.component.agent`), kept in `Simulator.trajectories`. A turn ending with
more turns left pauses it (`Trajectory.park_for_next_turn`) instead of
retiring it, and it resumes via the engine's unified event queue (see
`_seed_events`/`_run_engine`'s `ComponentKind.AGENT` branch). `tests/test_kv_scenarios.py
::TestAgenticTurnBoundary` covers the KV mechanism in isolation; these tests
cover the Simulator-level wiring around it.
"""
```

- [ ] **Step 23: Capture a true before-baseline**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
mkdir -p /tmp/component_kind_verify/before /tmp/component_kind_verify/after
for f in srl/component/rollout/engine/event.py srl/component/rollout/engine/__init__.py \
         srl/simulator/simulator.py srl/component/rollout/engine/instance.py \
         srl/component/rollout/engine_cpp/include/engine/instance.h \
         srl/component/rollout/engine_cpp/src/instance.cc \
         srl/component/rollout/engine_cpp/bindings.cc \
         tests/test_agentic_simulator.py; do
  cp "$f" "/tmp/component_kind_verify/after/$(echo "$f" | tr / _)"
done
cp tests/test_run_engine_components.py /tmp/component_kind_verify/after/test_run_engine_components.py
cp srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so /tmp/component_kind_verify/after/_engine_cpp.so

git status --short -- srl/component/rollout/engine/event.py srl/component/rollout/engine/__init__.py \
  srl/simulator/simulator.py srl/component/rollout/engine/instance.py \
  srl/component/rollout/engine_cpp/include/engine/instance.h \
  srl/component/rollout/engine_cpp/src/instance.cc srl/component/rollout/engine_cpp/bindings.cc \
  tests/test_agentic_simulator.py tests/test_run_engine_components.py \
  srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so

for f in srl/component/rollout/engine/event.py srl/component/rollout/engine/__init__.py \
         srl/simulator/simulator.py srl/component/rollout/engine/instance.py \
         srl/component/rollout/engine_cpp/include/engine/instance.h \
         srl/component/rollout/engine_cpp/src/instance.cc \
         srl/component/rollout/engine_cpp/bindings.cc \
         tests/test_agentic_simulator.py; do
  git show "HEAD:$f" > "$f"
done
mv tests/test_run_engine_components.py /tmp/component_kind_verify/new_test_run_engine_components.py
# The committed .so already IS HEAD's build (nothing rebuilt it since), so no rebuild
# needed for the before-pass -- it is already the correct "before" artifact.
```

Expected: `git status --short` lists exactly those paths as modified (plus `tests/test_run_engine_components.py` as untracked-diff until moved aside, which the last `mv` does). If it lists anything else, stop and investigate before continuing — do not touch files outside this exact list (this is a shared, concurrently-used filesystem).

- [ ] **Step 24: Run all gates against the before-baseline**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL

python examples/analysis/diff_backends.py > /tmp/component_kind_verify/before/diff_default.log 2>&1
echo "DEFAULT_EXIT=$?"
python examples/analysis/diff_backends.py --mode batching > /tmp/component_kind_verify/before/diff_batching.log 2>&1
echo "BATCHING_EXIT=$?"
tail -3 /tmp/component_kind_verify/before/diff_default.log
tail -3 /tmp/component_kind_verify/before/diff_batching.log

export PYTHONPATH="/tmp/sitecustomize_shim:$PYTHONPATH"
python -m pytest tests/ -q --continue-on-collection-errors > /tmp/component_kind_verify/before/pytest.log 2>&1
tail -5 /tmp/component_kind_verify/before/pytest.log
grep -E "^(FAILED|ERROR) " /tmp/component_kind_verify/before/pytest.log \
  | sed -E 's/^(FAILED|ERROR) ([^ ]+).*/\2/' | sort -u > /tmp/component_kind_verify/before_ids.txt
wc -l /tmp/component_kind_verify/before_ids.txt

export MODEL_PATH=/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B
bash examples/simulate/psrl_aligned.sh > /tmp/component_kind_verify/before/psrl_aligned.log 2>&1
echo "PSRL_EXIT=$?"
bash examples/simulate/verl_aligned.sh > /tmp/component_kind_verify/before/verl_aligned.log 2>&1
echo "VERL_EXIT=$?"
```

Expected: `diff_backends.py` both modes report `0 failing case(s)`; pytest reports `177 failed, ... 172 skipped, 1 error` (178 total FAILED+ERROR node IDs — this is the known pre-existing baseline from unrelated `psrl` dependency issues, not something this change touches); both aligned scripts complete and produce a `Simulation complete` summary.

- [ ] **Step 25: Restore the after-state**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
cp /tmp/component_kind_verify/after/srl_component_rollout_engine_event.py srl/component/rollout/engine/event.py
cp /tmp/component_kind_verify/after/srl_component_rollout_engine___init__.py srl/component/rollout/engine/__init__.py
cp /tmp/component_kind_verify/after/srl_simulator_simulator.py srl/simulator/simulator.py
cp /tmp/component_kind_verify/after/srl_component_rollout_engine_instance.py srl/component/rollout/engine/instance.py
cp /tmp/component_kind_verify/after/srl_component_rollout_engine_cpp_include_engine_instance.h \
   srl/component/rollout/engine_cpp/include/engine/instance.h
cp /tmp/component_kind_verify/after/srl_component_rollout_engine_cpp_src_instance.cc \
   srl/component/rollout/engine_cpp/src/instance.cc
cp /tmp/component_kind_verify/after/srl_component_rollout_engine_cpp_bindings.cc \
   srl/component/rollout/engine_cpp/bindings.cc
cp /tmp/component_kind_verify/after/tests_test_agentic_simulator.py tests/test_agentic_simulator.py
cp /tmp/component_kind_verify/new_test_run_engine_components.py tests/test_run_engine_components.py
cp /tmp/component_kind_verify/after/_engine_cpp.so srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so

git status --short -- srl/component/rollout/engine/event.py srl/component/rollout/engine/__init__.py \
  srl/simulator/simulator.py srl/component/rollout/engine/instance.py \
  srl/component/rollout/engine_cpp/include/engine/instance.h \
  srl/component/rollout/engine_cpp/src/instance.cc srl/component/rollout/engine_cpp/bindings.cc \
  tests/test_agentic_simulator.py tests/test_run_engine_components.py \
  srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so
```

Expected: the same file list as Step 23's `git status`, confirming a clean round-trip.

- [ ] **Step 26: Run all gates against the after-state, compare**

```bash
source /apdcephfs_zwfy/share_303760348/lhy/env/simrl.sh
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL

python examples/analysis/diff_backends.py > /tmp/component_kind_verify/after/diff_default.log 2>&1
echo "DEFAULT_EXIT=$?"
python examples/analysis/diff_backends.py --mode batching > /tmp/component_kind_verify/after/diff_batching.log 2>&1
echo "BATCHING_EXIT=$?"
diff <(grep -E "^OK|^FAIL" /tmp/component_kind_verify/before/diff_default.log) \
     <(grep -E "^OK|^FAIL" /tmp/component_kind_verify/after/diff_default.log)
echo "DEFAULT_DIFF_EXIT=$?"
diff <(grep -E "^OK|^FAIL" /tmp/component_kind_verify/before/diff_batching.log) \
     <(grep -E "^OK|^FAIL" /tmp/component_kind_verify/after/diff_batching.log)
echo "BATCHING_DIFF_EXIT=$?"

export PYTHONPATH="/tmp/sitecustomize_shim:$PYTHONPATH"
python -m pytest tests/ -q --continue-on-collection-errors > /tmp/component_kind_verify/after/pytest.log 2>&1
tail -5 /tmp/component_kind_verify/after/pytest.log
grep -E "^(FAILED|ERROR) " /tmp/component_kind_verify/after/pytest.log \
  | sed -E 's/^(FAILED|ERROR) ([^ ]+).*/\2/' | sort -u > /tmp/component_kind_verify/after_ids.txt
diff /tmp/component_kind_verify/before_ids.txt /tmp/component_kind_verify/after_ids.txt
echo "PYTEST_IDS_DIFF_EXIT=$?"

export MODEL_PATH=/apdcephfs_zwfy10/share_303541817/lhy/models/Qwen3-8B
bash examples/simulate/psrl_aligned.sh > /tmp/component_kind_verify/after/psrl_aligned.log 2>&1
bash examples/simulate/verl_aligned.sh > /tmp/component_kind_verify/after/verl_aligned.log 2>&1
diff <(grep -vE "^\S+ \S+ \[INFO\]|ver/s|Logs saved|Plots saved" /tmp/component_kind_verify/before/psrl_aligned.log) \
     <(grep -vE "^\S+ \S+ \[INFO\]|ver/s|Logs saved|Plots saved" /tmp/component_kind_verify/after/psrl_aligned.log)
echo "PSRL_DIFF_EXIT=$?"
diff <(grep -vE "^\S+ \S+ \[INFO\]|ver/s|Logs saved|Plots saved" /tmp/component_kind_verify/before/verl_aligned.log) \
     <(grep -vE "^\S+ \S+ \[INFO\]|ver/s|Logs saved|Plots saved" /tmp/component_kind_verify/after/verl_aligned.log)
echo "VERL_DIFF_EXIT=$?"
```

Expected: `diff_backends` both modes byte-identical (`*_DIFF_EXIT=0`); pytest's FAILED/ERROR id set identical to before (`PYTEST_IDS_DIFF_EXIT=0`) — the new `TestBatchedPathBoundsAgainstAgentProxy` test is new and passing, so it does not appear in either set, and the passed-count will be +1 higher than before, which is expected and fully explained by that one new test; both aligned scripts byte-identical (`PSRL_DIFF_EXIT=0`, `VERL_DIFF_EXIT=0`) — neither config is agentic, so `AgentProxy` never has a pending entry in those runs and the new bound is a no-op there, exactly as the spec predicted.

If `diff_backends.py --mode batching` shows any difference, or any `*_DIFF_EXIT` is nonzero where `0` was expected: stop, do not proceed to commit, investigate the actual cause before continuing.

- [ ] **Step 27: Stage and commit**

```bash
cd /apdcephfs_zwfy/share_303760348/lhy/SimRL
git add srl/component/rollout/engine/event.py srl/component/rollout/engine/__init__.py \
  srl/simulator/simulator.py srl/component/rollout/engine/instance.py \
  srl/component/rollout/engine_cpp/include/engine/instance.h \
  srl/component/rollout/engine_cpp/src/instance.cc srl/component/rollout/engine_cpp/bindings.cc \
  tests/test_agentic_simulator.py tests/test_run_engine_components.py \
  srl/_engine_cpp.cpython-312-x86_64-linux-gnu.so
git status --short
```

Confirm the staged list matches exactly these 9 paths (plus any genuinely-unrelated dirty files from concurrent sessions remain unstaged — do not touch those). Then:

```bash
git commit -m "$(cat <<'EOF'
refactor(engine): explicit ComponentKind dispatch, unify batching bound

Replaces the shared event queue's numeric-range dispatch (cid ==
n_instances / cid == n_instances + 1) with an explicit ComponentKind tag
(INSTANCE/TRAINING/AGENT) on every heap entry -- (float, ComponentKind,
int) instead of (float, int). Lives in component/rollout/engine/event.py
next to EventKind, not simulator.py: PythonRolloutInstance.advance_iterations
also needs it and sits a layer below simulator, so putting it in
simulator.py would have inverted the established dependency direction.

Not just a rename: advance_iterations' two previously separate, overlapping
bounds (top_instance_event, instance-only; deadline, training-only) collapse
into one -- queue[0], whatever's nearest-pending in the shared queue right
now, of any kind. Sound because the calling instance's own entry was already
popped this loop iteration, so everything left in queue is legitimately
"someone else." Training's old separate deadline argument was always
redundant whenever training is active (its own queue entry's time already
equals it, since TrainingSystem.start(deadline) is what puts it there). The
real fix: AgentProxy now participates in this bound too, closing a
documented gap (SimRL-demo/agentic-simulation-walkthrough.md 5.5) where the
batched-decode path (used when per-instance telemetry is suppressed) had no
bound against a pending tool return at all and could silently resolve it
later than its real fire_time.

Both backends updated in lockstep (advance_iterations drops its deadline
parameter, top widens from 2 elements to 3): native Python
(component/rollout/engine/instance.py) and C++ (engine_cpp/include/engine/
instance.h, src/instance.cc -- std::tie(t, kind, id) lexicographic
comparison, not just t_top/iid_top: a bare-int generalization would have let
instance 0 collide with a placeholder id=0 for training/agent on an exact-
time tie). ComponentKind is not pybind-exposed like EventKind is -- it only
ever flows Python -> C++ as an opaque tie-break tag, never handed back, so a
plain int crossing the boundary is enough; C++ keeps its own internal,
unexposed mirror enum. .so rebuilt from a fresh CMake directory, swapped in
atomically.

New tests/test_run_engine_components.py::TestBatchedPathBoundsAgainstAgentProxy
reproduces the gap directly: without a telemetry store (forcing the batched
path on both instances), a tool call parked at t=0.05 with tool_latency=0.04
resolved at t=0.09999999999999999 before this change, exactly t=0.09 after.
Also fixes one stale docstring line in test_agentic_simulator.py ("iid < 0
branch") left over from the earlier component-queue unification.

Verified true before/after (swapping only the 9 files this commit touches,
rebuilding the .so for the after-pass only -- HEAD's .so already was the
before-pass artifact):
- examples/analysis/diff_backends.py, both modes: byte-identical OK/FAIL
  lines, 0 failing cases both before and after.
- Full tests/ suite: FAILED/ERROR node-id set identical before vs after (177
  failed + 1 error, 178 pre-existing ids, exact match); passed count +1,
  fully accounted for by this commit's own new test.
- examples/simulate/psrl_aligned.sh and verl_aligned.sh: byte-identical --
  neither config is agentic, so AgentProxy never has a pending entry in
  either run and the new bound is a no-op there, as expected.

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 28: Confirm the commit landed cleanly**

```bash
git log -1 --format="%H %s"
git status --short srl/component/rollout/engine/event.py srl/component/rollout/engine/__init__.py \
  srl/simulator/simulator.py srl/component/rollout/engine/instance.py \
  srl/component/rollout/engine_cpp/include/engine/instance.h \
  srl/component/rollout/engine_cpp/src/instance.cc srl/component/rollout/engine_cpp/bindings.cc \
  tests/test_agentic_simulator.py tests/test_run_engine_components.py
```

Expected: the new commit's hash and subject line; the second command produces no output (working tree clean for every file this task touched).

---

## Self-Review

**Spec coverage:** `ComponentKind` definition + correct layering (Steps 3-4, corrected from the spec's first draft), heap entries as 3-tuples everywhere (Steps 8-10), `_run_engine` dispatch by kind (Step 10), `_queue_top` replacing `_top_instance_event` and the redundant `deadline` argument (Steps 7, 10), both backends mirrored (Steps 12, 15-17), the C++ `std::tie` landmine specifically avoided (Step 16), new regression test for the batching-bound gap (Steps 1-2, 13), stale docstring fix (Step 22), full verification plan matching the spec's testing section (Steps 23-26) including the explicit expectation that the aligned scripts stay byte-identical. Every spec section has a corresponding step.

**Placeholder scan:** no TBD/TODO; every code block is complete, copy-pasteable, not a description of what to write.

**Type consistency:** `top`'s type is `tuple[float, ComponentKind, int] | None` consistently across the native signature (Step 12), the call site (Step 10), and the C++ signature (Step 15, modulo `ComponentKind` vs the Python enum, which is expected -- they are deliberately two different types per the layering decision). `_queue_top`'s return type matches what `_seed_events`/`_refresh_agent_proxy_event`/`_run_engine` push onto `queue`. `ComponentKind.INSTANCE`/`TRAINING`/`AGENT` values (0/1/2) match `ComponentKind::kInstance`/`kTraining`/`kAgent` (0/1/2) exactly -- this coupling is called out explicitly in Step 15's comment so a future reader does not change one without the other.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-10-31-component-kind-dispatch.md`. Two execution options:

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
