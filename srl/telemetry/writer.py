"""High-level, schema-owning telemetry writer for one simulation run.

`Simulator` should never format a JSONL record or pick a stream name itself.
It just calls the methods below with the values it already computed. This
class owns:

- the stream schemas (`instance/*`, the opt-in `instance_detail/*`, `rollout_step`,
  `train`, `request`, `transition`, `lifecycle`),
- the small amount of bookkeeping needed to log *committed* state only (a
  de-dup key per instance, and a flush cursor into
  `RolloutBackend.step_stats`), and
- the level: `srl.telemetry.levels` decides which streams are written, and at `off`
  or with `store=None` every method below is a no-op and nothing touches disk.

See `srl.simulator.simulator.Simulator` for the call sites, and
`srl.telemetry.store.JsonlStore` for the underlying file format.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from .levels import TURNS, check_level, writes
from .store import JsonlStore

if TYPE_CHECKING:
    from ..component.rollout.backend import RolloutBackend
    from ..component.rollout.engine import Request
    from ..component.rollout.router import Router


class SimTelemetry:
    """Commit-only JSONL telemetry sink for a single `Simulator` run."""

    def __init__(self, store: JsonlStore | None, level: str = "standard"):
        self.level = check_level(level)
        self.store = store if level != "off" else None
        self._last_instance_key: dict[int, tuple] = {}
        self._last_detail_key: dict[int, tuple] = {}
        self._stats_cursor: dict[int, int] = {}
        self._last_gateway_key: tuple | None = None
        self._last_inventory_key: tuple | None = None
        self._last_agent_key: tuple | None = None
        self._agent_rows: list[tuple[float, tuple[int, ...]]] = []
        self._agent_state: tuple[int, ...] = (0, 0, 0, 0, 0, 0)
        self._agent_base: tuple[int, ...] = (0, 0, 0, 0, 0, 0)

    @property
    def enabled(self) -> bool:
        return self.store is not None

    def writes(self, stream: str) -> bool:
        """Whether `stream` is written: the level includes it and the store does not exclude it."""
        return self.store is not None and writes(self.level, stream) and not self.store.excluded(stream)

    @property
    def instance_detail(self) -> bool:
        return self.writes("instance_detail")

    @property
    def turns(self) -> bool:
        """Whether park/hold/resume rows go to the `request` stream."""
        return self.writes(TURNS)

    # --- instance occupancy ("instance/{id}" and "instance_detail/{id}") ---

    @staticmethod
    def _req_len_snapshot(reqs: Iterable[Request]) -> dict[str, dict[str, int]]:
        """`rid -> {generated, target_len, ctx, prefilled, num_aborts}` for one queue.

        `num_aborts` is here because `generated` alone can no longer identify an
        interrupted request: a weight update discards the generated tokens, so a
        just-aborted waiter looks exactly like a freshly admitted one.
        """
        return {
            str(r.rid): {
                "generated": r.generated,
                "target_len": r.target_len,
                "ctx": r.ctx,
                "prefilled": r.prefilled,
                "num_aborts": r.num_aborts,
            }
            for r in reqs
        }

    def _suppressed(self, stream: str) -> bool:
        """
        Return whether `stream` is switched off, so building its record is waste.

        Callers check this before assembling a record, not only before writing it. On the
        C++ backend the record's inputs are engine vectors that pybind converts to a new
        list on every read, so a suppressed stream that still read them would pay O(n) per
        sync for output nobody keeps.
        """
        return not self.writes(stream)

    def emit_instance(self, inst: RolloutBackend) -> None:
        """Log one aggregate occupancy sample for `inst`, and optionally its residents.

        The aggregate record is scalars only. The per-resident maps are the
        expensive part -- on the C++ backend every queue read rebuilds a Python
        list -- and only phase reconstruction reads them, so they go to their
        own opt-in stream.
        """
        aggregate = f"instance/{inst.instance_id}"
        detail = f"instance_detail/{inst.instance_id}"
        want_aggregate = not self._suppressed(aggregate)
        want_detail = not self._suppressed(detail)
        if not want_aggregate and not want_detail:
            return

        t = inst.t_local
        kv_used = inst.blocks_used()
        # vLLM's own `num_running_reqs`: the decode batch plus the in-flight
        # prefills, which the engine holds in one queue.
        n_running = inst.n_running
        n_waiting = inst.n_waiting

        if want_detail:
            # Read each queue once; every read converts a whole vector on the C++ backend.
            running = inst.running
            waiting = inst.waiting
            gen_fp = tuple((r.rid, r.generated, r.prefilled) for r in (*running, *waiting))
            key = (t, n_running, n_waiting, kv_used, gen_fp)
            if self._last_detail_key.get(inst.instance_id) != key:
                self._last_detail_key[inst.instance_id] = key
                self.store.write(
                    detail,
                    t=t,
                    instance_id=inst.instance_id,
                    running_len=self._req_len_snapshot(running),
                    waiting_len=self._req_len_snapshot(waiting),
                )

        if not want_aggregate:
            return
        # The key covers every field the record carries except `instance_id` and
        # `tp`, which are constant per instance.
        key = (t, n_running, n_waiting, kv_used, inst.n_preemptions)
        if self._last_instance_key.get(inst.instance_id) == key:
            return
        self._last_instance_key[inst.instance_id] = key
        self.store.write(
            aggregate,
            t=t,
            instance_id=inst.instance_id,
            tp=inst.tp,
            num_running_reqs=n_running,
            num_waiting_reqs=n_waiting,
            kv_cache_usage=kv_used / max(1, inst.kv_blocks),
            num_preemptions=inst.n_preemptions,
        )

    def emit_instance_all(self, instances: Iterable[RolloutBackend]) -> None:
        for inst in instances:
            self.emit_instance(inst)

    # --- router queue ("gateway" stream) --------------------------------

    def emit_gateway(
        self,
        t: float,
        router: "Router",
        instances: Iterable[RolloutBackend],
    ) -> None:
        """Log one router queue-depth sample, skipping exact duplicates.

        Deliberately the *same* schema the real-run converter writes from
        `smg_routing_status.jsonl` (`telemetry/psrl_log.py`), so one
        `plot_instance_load` draws both and `srl-compare` puts like against
        like. A separate `router` stream would fork the figure in two.

        `running_request_num` counts what the instances hold, matching the
        gateway's own meaning of requests committed to an instance and not yet
        finished, rather than the queue depth repeated.
        """
        if self._suppressed("gateway"):
            return
        queue_len = router.queue_len
        queue_by_version = router.queue_depths
        # Scalars, not `running`/`waiting`: reading either builds a whole Python list
        # per instance on the C++ backend, and this runs once per committed event.
        running = sum(inst.n_running + inst.n_waiting for inst in instances)
        key = (t, queue_len, tuple(queue_by_version.items()), running)
        if self._last_gateway_key == key:
            return
        self._last_gateway_key = key
        self.store.write(
            "gateway",
            t=t,
            queue_len=queue_len,
            pending_request_num=queue_len,
            running_request_num=running,
            queue_by_version={
                str(version): depth for version, depth in queue_by_version.items()
            },
            n_routed=router.n_routed,
            n_reroutes=router.n_reroutes,
            n_cross_instance_reroutes=router.n_cross_instance_reroutes,
        )

    # --- rollout steps ("rollout_step" stream) --------------------------

    def flush_rollout_step(self, inst: RolloutBackend, upto: int | None = None) -> None:
        """
        Append any `inst.step_stats` entries committed since the last flush.

        Args:
            inst (RolloutBackend): The instance to flush.
            upto (int | None): Flush only rows before this index. After a batch of committed
                events, the trailing row belongs to a still speculative event that may yet
                be undone.
        """
        if self._suppressed("rollout_step"):
            return
        cursor = self._stats_cursor.get(inst.instance_id, 0)
        # Fetch only the new rows. Reading all of `step_stats` on every sync is O(steps^2)
        # on the C++ backend, which converts the whole vector per read.
        new_stats = inst.step_stats_since(cursor)
        total = inst.n_step_stats
        if upto is not None and upto < total:
            new_stats = new_stats[: max(0, upto - cursor)]
            total = max(cursor, upto)
        for stat in new_stats:
            self.store.write(
                "rollout_step",
                t=stat.t,
                instance_id=inst.instance_id,
                phase=stat.phase,
                steps=stat.steps,
                n_prefill=stat.n_prefill,
                n_prefill_hit=stat.n_prefill_hit,
                n_prefill_computed=stat.n_prefill_computed,
                n_decode=stat.n_decode,
                n_tokens=stat.n_tokens,
                dt=stat.dt,
                dt_prefill=stat.dt_prefill,
                saturated=stat.saturated,
                saturated_steps=stat.saturated_steps,
                n_running_after=stat.n_running_after,
                n_waiting_after=stat.n_waiting_after,
            )
        self._stats_cursor[inst.instance_id] = total

    def sync(self, inst: RolloutBackend, stats_upto: int | None = None) -> None:
        """Emit committed occupancy + step telemetry for one instance."""
        self.emit_instance(inst)
        self.flush_rollout_step(inst, upto=stats_upto)

    def instance_stream_suppressed(self, instance_id: int) -> bool:
        """Whether neither per-event occupancy stream is written for `instance_id`."""
        return self._suppressed(f"instance/{instance_id}") and self._suppressed(f"instance_detail/{instance_id}")

    def rebind(self, store: JsonlStore | None, level: str, instances: Iterable[RolloutBackend]) -> None:
        """Point this sink at a new store and level, for a run that is already under way.

        The write position moves past every step row each instance has already made,
        so the run's earlier history is not written into the new store. That is a
        no-op when the sink was already writing, because at a settled boundary every
        row has been flushed. Agent rows are the exception: a same-store rebind keeps
        those later than the caller's safe flush instant buffered, because a resumed
        row can still precede them. The duplicate-sample keys describe the streams the old
        level wrote, so they are kept when the level is unchanged, which makes a
        resumed run write exactly what an uninterrupted one would, and cleared when
        it changes, because the first sample of a newly written stream must appear.
        The keys are kept for an unchanged level even when the store is a different
        one, so a first sample identical to the last one the old store received is not
        written to the new store. A caller that wants a self-contained new store from
        a run under way should change the level or accept that one skipped repeat.

        Args:
            store: Where to write, or None for no output.
            level: The telemetry level.
            instances: The fleet, whose step row counts set the write position.
        """
        changed = level != self.level
        if store is not self.store:
            # The old store receives no rows after this, so its remaining agent rows can
            # be written in one sorted batch. A same-store rebind keeps them buffered
            # because rows emitted after it may still precede them.
            self.flush_agent()
        self.level = check_level(level)
        self.store = store if level != "off" else None
        for inst in instances:
            self._stats_cursor[inst.instance_id] = inst.n_step_stats
        if changed:
            self._last_instance_key.clear()
            self._last_detail_key.clear()
            self._last_gateway_key = None
            self._last_inventory_key = None
            self._last_agent_key = None

    def __getstate__(self) -> dict:
        """The sink without its store, which is an open file and is the loader's to supply."""
        state = self.__dict__.copy()
        state["store"] = None
        return state

    def sync_all(self, instances: Iterable[RolloutBackend]) -> None:
        for inst in instances:
            self.sync(inst)

    # --- request lifecycle ("request" stream) ---------------------------

    def write_request(
        self,
        event: str,
        t: float,
        req: Request,
        drop_reason: str | None = None,
        retry: bool = False,
    ) -> None:
        if self._suppressed("request"):
            return
        self.store.write(
            "request",
            t=t,
            event=event,
            rid=req.rid,
            group_id=req.group_id,
            group_index=req.group_index,
            source_group_id=req.source_group_id,
            instance_id=req.instance_id,
            admit_time=req.admit_time,
            dispatch_time=req.dispatch_time,
            complete_time=req.complete_time,
            consume_version=req.consume_version,
            prompt_len=req.prompt_len,
            target_len=req.target_len,
            generated=req.generated,
            ctx=req.ctx,
            v_traj=req.v_traj,
            v_min=req.v_min,
            v_max=req.v_max,
            staleness_true=(
                req.consume_version - req.v_min if req.consume_version is not None else None
            ),
            staleness_reported=(
                req.consume_version - req.v_max if req.consume_version is not None else None
            ),
            num_preemptions=req.num_preemptions,
            num_aborts=req.num_aborts,
            num_reroutes=req.num_reroutes,
            # Both were already maintained on Request but never written, which
            # left the cost of a loopback inferable but not measurable.
            reprefill_tokens=req.reprefill_tokens,
            prefix_hit_tokens=req.prefix_hit_tokens,
            drop_reason=drop_reason,
            retry=retry,
        )

    # --- route decisions ("route_decision" stream) -----------------------

    def write_route_decision(self, t: float, req: Request, trace: dict) -> None:
        """Log one routing strategy's diagnostic trace for one placement or
        outright refusal.

        Opt-in and independent of whether the strategy itself bothered to
        build a trace: `trace` is whatever `Router._place` popped off the
        strategy, and the caller only reaches this method when that was not
        None. See `component/rollout/router/strategy.py::pop_decision_trace`
        and `strategies/cache_aware_v1.py` for the one producer today.

        `trace` must not supply its own `t`, `rid`, or `group_id` keys: those
        are reserved by this method's own call to `store.write` below, and a
        collision raises `TypeError: got multiple values for keyword argument`.
        """
        if self._suppressed("route_decision"):
            return
        self.store.write(
            "route_decision",
            t=t,
            rid=req.rid,
            group_id=req.group_id,
            **trace,
        )

    # --- train steps ("train" stream) -----------------------------------

    def write_train(
        self,
        t: float,
        start: float,
        end: float,
        version: int,
        n_groups: int,
        group_size: int,
        n_reqs: int,
        total_tokens: int,
        train_time: float,
        peak_memory_bytes: int,
        training_tp: int,
        training_pp: int,
        training_dp: int,
        training_cp: int,
        micro_batch_size: int,
        schedule: str,
        activation_recompute: str,
        sync_time: float,
        recompute_time: float,
        n_inflight: int,
        n_ready: int,
        n_pending: int,
        n_dropped_step: int,
        extrapolation_notes: list[str] | None = None,
        training_ep: int = 1,
    ) -> None:
        if self._suppressed("train"):
            return
        payload: dict = dict(
            t=t,
            start=start,
            end=end,
            dt=end - start,
            version=version,
            n_groups=n_groups,
            group_size=group_size,
            n_reqs=n_reqs,
            total_tokens=total_tokens,
            train_time=train_time,
            peak_memory_bytes=peak_memory_bytes,
            training_tp=training_tp,
            training_pp=training_pp,
            training_dp=training_dp,
            training_cp=training_cp,
            training_ep=training_ep,
            micro_batch_size=micro_batch_size,
            schedule=schedule,
            activation_recompute=activation_recompute,
            sync_time=sync_time,
            recompute_time=recompute_time,
            n_inflight=n_inflight,
            n_ready=n_ready,
            n_pending=n_pending,
            n_dropped_step=n_dropped_step,
        )
        if extrapolation_notes:
            payload["extrapolation_notes"] = extrapolation_notes
        self.store.write("train", **payload)

    # --- resource lifecycle ("lifecycle" and "transition" streams) -------

    def write_lifecycle(
        self,
        t: float,
        resource,
        state,
        ready_at: float | None = None,
    ) -> None:
        """
        Log one resource entering a lifecycle state.

        Args:
            t: Simulation time the state change became effective. For a transition that is
                when it was requested, for a completion the instant it fired.
            resource: The `Role` that changed.
            state: Its new `Lifecycle`.
            ready_at: When the in-flight transition completes, when this row opened one.
        """
        if self._suppressed("lifecycle"):
            return
        payload = {
            "t": t,
            "resource": str(resource),
            "role": resource.kind.value,
            "instance_id": resource.index,
            "state": state.value,
        }
        if ready_at is not None:
            payload["ready_at"] = ready_at
        self.store.write("lifecycle", **payload)

    def write_transition(
        self,
        t: float,
        version: int,
        reason: str,
        assignment,
        transition,
        ready: dict,
        n_interrupted: int = 0,
        reprefill_tokens: int = 0,
        weight_load=frozenset(),
        weight_load_until: float | None = None,
    ) -> None:
        """
        Log one applied awake-set change and when each touched resource reaches its target.

        Args:
            t: Simulation time the transition was applied at.
            version: `train_version` at that instant.
            reason: `training`, `publish`, `reshape` or `elastic`.
            assignment: The claims in force, read only for `describe`.
            transition: The `Transition` applied.
            ready: Resource -> the instant it reaches its target state.
            n_interrupted: Requests aborted off the resources going to sleep.
            reprefill_tokens: Context those requests must compute again.
            weight_load: Resources paused in place to load the published weights.
            weight_load_until: When that pause ends, or None when nothing was paused.
        """
        if self._suppressed("transition"):
            return
        before = transition.unchanged | transition.to_sleep
        after = transition.unchanged | transition.to_wake
        self.store.write(
            "transition",
            t=t,
            version=version,
            reason=reason,
            to_sleep=sorted(str(resource) for resource in transition.to_sleep),
            to_wake=sorted(str(resource) for resource in transition.to_wake),
            unchanged=sorted(str(resource) for resource in transition.unchanged),
            ready={str(resource): when for resource, when in ready.items()},
            from_shape=assignment.describe(before),
            to_shape=assignment.describe(after),
            n_interrupted=n_interrupted,
            reprefill_tokens=reprefill_tokens,
            weight_load=sorted(str(resource) for resource in weight_load),
            weight_load_until=weight_load_until,
        )

    # --- staleness inventory ("buffer" stream) ---------------------------

    def write_inventory(self, t: float, train_version: int, rollout_version: int, snapshot) -> None:
        """
        Log one staleness-inventory sample, skipping exact duplicates.

        Args:
            t (float): Simulation time of the committed change.
            train_version (int): Version the trainer is waiting to assemble.
            rollout_version (int): Version new trajectories are stamped with.
            snapshot: An `InventorySnapshot`, whose `buffers` carry `BufferView`
                entries. `reserved` holds `(prompt_id, entry_id)` pairs, and a
                prompt id is the simulator's group id.

        Reserved group ids are kept rather than only their count, because the
        question this stream exists to answer is which group an unready buffer
        is still waiting on.
        """
        if self._suppressed("buffer"):
            return
        buffers = [
            {
                "buffer_id": view.buffer_id,
                "ready_num_entries": view.ready_num_entries,
                "n_occupied": view.n_occupied,
                "n_reserved": len(view.reserved),
                "reserved_group_ids": sorted(prompt_id for prompt_id, _ in view.reserved),
            }
            for view in snapshot.buffers
        ]
        key = (
            t,
            train_version,
            rollout_version,
            tuple(
                (b["buffer_id"], b["ready_num_entries"], b["n_occupied"], tuple(b["reserved_group_ids"]))
                for b in buffers
            ),
        )
        if self._last_inventory_key == key:
            return
        self._last_inventory_key = key
        self.store.write(
            "buffer",
            t=t,
            train_version=train_version,
            rollout_version=rollout_version,
            buffers=buffers,
        )

    # --- agent proxy ("agent" stream) -----------------------------------

    def emit_agent(self, t: float, proxy, returns: int, continues: int, hangs: int) -> None:
        """
        Buffer the agent proxy's state change for a time-ordered flush.

        Rows are stamped with the physical instant of the change, which the caller can
        produce out of processing order: a park's instance clock can overshoot the instant
        its completion was collected at, and a tool return fires at its own scheduled time
        even when alignment already ran an instance past it. A snapshot taken now would
        describe processing order rather than the instant it is stamped with, so the buffer
        holds the change since the previous emission. `flush_agent` sorts those changes and
        rebuilds the cumulative state, which leaves every row reporting the state at its own
        `t` and the stream non-decreasing in file order.

        Args:
            t (float): The physical instant of the change. A turn's end for a park, the tool's
                return for a hold or resume, the tick's due time for a scheduler decision, or
                the aligned clock for a real completion or a discard. Not necessarily `self.t`.
            proxy (AgentProxy): Read for its `pending`, `hung` and `sessions` sizes only.
            returns (int): Tool calls that have fired so far.
            continues (int): Sessions the scheduler has continued so far.
            hangs (int): Sessions the scheduler has hung so far.
        """
        if self._suppressed("agent"):
            return
        state = (len(proxy.pending), len(proxy.hung), len(proxy.sessions), returns, continues, hangs)
        delta = tuple(s - p for s, p in zip(state, self._agent_state))
        assert all(d >= 0 for d in delta[3:]), (
            f"Agent cumulative counters went backwards from {self._agent_state!r} to {state!r}."
        )
        self._agent_rows.append((t, delta))
        self._agent_state = state

    def register_agent_sessions(self, count: int, t: float) -> None:
        """Record `count` sessions registered at the staging instant `t`.

        Registration emits no other row, so without this its growth would be carried by
        the next emission. That next emission can be a park stamped later than a
        retirement processed after it, and the replay would then apply the decrease
        before the growth. Stamping registration at staging keeps it first.

        Args:
            count (int): How many sessions this staging pass registered.
            t (float): The committed clock when they were registered.
        """
        if count <= 0 or self._suppressed("agent"):
            return
        self._agent_rows.append((t, (0, 0, count, 0, 0, 0)))
        state = self._agent_state
        self._agent_state = (*state[:2], state[2] + count, *state[3:])

    def flush_agent(self, upto: float | None = None) -> None:
        """Write buffered agent changes at or before `upto` in non-decreasing `t`.

        `upto` must be a lower bound on every future row's instant, so a later emission
        cannot precede what this call writes. None flushes the whole buffer, which is
        only safe once the run is over or the buffer's store will receive nothing more.
        Changes after `upto` stay buffered, because only a later instant can place them.
        """
        if not self._agent_rows or self.store is None:
            return
        rows = sorted(self._agent_rows, key=lambda item: item[0])
        state = self._agent_base
        last_key = self._last_agent_key
        stop = len(rows)
        for i, (t, delta) in enumerate(rows):
            if upto is not None and t > upto:
                stop = i
                break
            state = tuple(s + d for s, d in zip(state, delta))
            assert all(v >= 0 for v in state), (
                f"Agent state went negative at t={t!r}, so the buffered changes are not causally orderable: {state!r}."
            )
            key = (t, *state)
            if last_key == key:
                continue
            last_key = key
            self.store.write(
                "agent",
                t=t,
                n_in_tool=state[0],
                n_held=state[1],
                n_sessions=state[2],
                returns=state[3],
                continues=state[4],
                hangs=state[5],
            )
        self._last_agent_key = last_key
        self._agent_base = state
        self._agent_rows = rows[stop:]

    def close(self) -> None:
        self.flush_agent()
        if self.store is not None:
            self.store.close()
