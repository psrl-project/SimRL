"""Single rollout instance: event-driven with closed-form segment advancement.

Models one inference engine instance with continuous batching, KV cache
accounting, and preemption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ....cost.rollout import RolloutCostModel, ScheduledCostModel, ScheduledRequest, advance
from .event import ComponentKind, EngineEvent, EventKind
from .kv import EMPTY_HIT, KvCacheManager
from .kv.decode_bound import decode_replay_steps, decode_segment_bound
from .queue import RequestQueue, SchedulingPolicy, create_request_queue
from .request import ReqStatus, Request, is_decoding
from .snapshot import record_request
from .state import InstanceLoad, StepStat
from .undo import NULL_RECORDER, AttrSnapshot, TruncateList, UndoLog


def blocks_for(n_tokens: int, block_size: int) -> int:
    return (n_tokens + block_size - 1) // block_size


@dataclass(slots=True)
class _QueueSnapshot:
    """Old contents of `waiting` and `running`, as an undo log entry.

    `waiting` is captured by its service order (`list()`) and rebuilt fresh on
    restore rather than mutated back in place, because `abort_all` may replace
    the queue object outright. Nothing holds a reference to the old queue
    object across that rebind, so restoring by rebinding is safe. `running`
    stays a plain list, copied as before.
    """

    inst: "PythonRolloutInstance"
    queue_cls: type[RequestQueue]
    waiting: list[Request]
    running: list[Request]

    @classmethod
    def capture(cls, inst: "PythonRolloutInstance") -> "_QueueSnapshot":
        return cls(
            inst=inst,
            queue_cls=type(inst.waiting),
            waiting=inst.waiting.list(),
            running=list(inst.running),
        )

    def restore(self) -> None:
        self.inst.waiting = self.queue_cls(self.waiting)
        self.inst.running = list(self.running)


class PythonRolloutInstance:
    """A single simulated engine instance."""

    def __init__(
        self,
        cost: RolloutCostModel,
        token_budget: int,
        kv_blocks: int,
        block_size: int = 16,
        max_running: int | None = None,
        max_concurrency: int | None = None,
        chunk_cap: int | None = None,
        instance_id: int = 0,
        tp: int = 1,
        reject_if_kv_full: bool = False,
        reject_if_waiting: bool = False,
        reject_if_running_full: bool = False,
        enable_prefix_caching: bool = True,
        mamba_cache_mode: str = "off",
        eviction=None,
        scheduling_policy: str = "fcfs",
    ):
        self.cost = cost
        self._step_history = None
        if isinstance(cost, ScheduledCostModel):
            self._step_history = cost.new_step_history(tp)
            if self._step_history is None:
                raise ValueError("A scheduled cost model must supply per-instance history.")
        self.M = token_budget
        self.kv_blocks = kv_blocks
        self.block_size = block_size
        self.max_running = max_running
        self.max_concurrency = max_concurrency
        self.chunk_cap = chunk_cap
        self.instance_id = instance_id
        self.reject_if_kv_full = reject_if_kv_full
        self.reject_if_waiting = reject_if_waiting
        self.reject_if_running_full = reject_if_running_full
        self.tp = tp
        """Tensor-parallel degree this instance runs at.

        Recorded here rather than derived from the cost model because only
        ComposedRollout carries a TP degree. The fitted models do not. A TP-aware
        router reads it, and `tier_threshold`-style strategies read it off every
        candidate to split a heterogeneous multi-TP elastic fleet into tiers.
        """
        self.enable_prefix_caching = enable_prefix_caching
        self.mamba_cache_mode = mamba_cache_mode
        if mamba_cache_mode == "align":
            # Align mode quantizes every prefill chunk onto the block grid, so a
            # step that cannot reach the next boundary runs no prefill at all.
            # Capping below one block livelocks the queue in silence.
            if token_budget < block_size:
                raise ValueError(
                    "Align mode needs a token budget of at least one block, got "
                    f"token_budget={token_budget!r} with block_size={block_size!r}."
                )
            if chunk_cap and chunk_cap < block_size:
                raise ValueError(
                    "Align mode needs a chunk cap of at least one block, got "
                    f"chunk_cap={chunk_cap!r} with block_size={block_size!r}."
                )
        self.eviction = eviction
        """Which resident pays when the pool cannot fund a decode step.

        None uses vLLM's own reverse-arrival order. A strategy returning None
        for a particular call falls back to that too, so one may decline to
        rank before it has the evidence to.
        """

        # Occupancy, hit lookup, and eviction all live in the pool. Disabling
        # prefix caching leaves the pool doing block accounting and simply
        # records no hashes, so there is no second code path to keep in step.
        self.kv = KvCacheManager(
            num_blocks=kv_blocks,
            block_size=block_size,
            enable_caching=enable_prefix_caching,
            mamba_cache_mode=mamba_cache_mode,
        )

        self.scheduling_policy = SchedulingPolicy(scheduling_policy)
        self.t_local: float = 0.0
        self.waiting: RequestQueue = create_request_queue(self.scheduling_policy)
        """Requests not admitted yet, plus the ones preemption sent back.

        vLLM's waiting queue exactly: nothing here holds a KV block, and a
        request mid-prefill is *not* here. It is in `running`. Served in
        `scheduling_policy` order, FCFS arrival or priority.
        """
        self.running: list[Request] = []
        """The batch the engine holds: decoding requests and in-flight prefills.

        vLLM's `num_running_reqs`. A request joins the moment it is admitted
        and leaves only by retiring or by preemption, so `is_decoding` rather
        than list membership is what tells the decode batch from the prefills.
        """
        self.step_stats: list[StepStat] = []
        self.n_preemptions: int = 0
        self.completed: list[Request] = []
        self._log: UndoLog | None = None
        # The recorder every mutating pool call receives. Swapped for a real
        # log only while a speculative event is in flight.
        self._recorder = NULL_RECORDER

    @property
    def n_active(self) -> int:
        return len(self.waiting) + len(self.running)

    # The scalar face of `waiting` / `running` / `step_stats`. Reading those three
    # lists on the C++ backend builds a new Python list every time, whatever the
    # return-value policy, so a caller that only needs a count or a tail must go
    # through these instead. Named to match `CppRolloutInstance`, so both backends
    # satisfy one protocol and no caller has to feature-detect.

    @property
    def n_running(self) -> int:
        return len(self.running)

    @property
    def n_waiting(self) -> int:
        return len(self.waiting)

    @property
    def n_step_stats(self) -> int:
        return len(self.step_stats)

    def step_stats_since(self, start: int) -> list[StepStat]:
        """Rows appended at or after index `start`."""
        return self.step_stats[start:]

    def get_load(self) -> InstanceLoad:
        return InstanceLoad(
            instance_id=self.instance_id,
            n_waiting=len(self.waiting),
            n_running=len(self.running),
            kv_utilization=self.blocks_used() / max(1, self.kv_blocks),
            total_ctx=sum(r.ctx for r in self.running),
            tp=self.tp,
        )

    def blocks_used(self) -> int:
        return self.kv.num_used_blocks

    def free_blocks(self) -> int:
        return self.kv.num_free_blocks

    def _state_peak(self) -> int:
        """State blocks a new request may transiently hold at its peak."""
        if self.mamba_cache_mode == "align":
            return 2
        if self.mamba_cache_mode == "none":
            return 1
        return 0

    def committed_blocks(self) -> int:
        """Blocks the resident requests need for the context they already hold.

        Counts queued requests too, which is the point: one that has not been
        prefilled holds no blocks yet but is going to, and a router comparing
        raw `free_blocks` across instances would see no difference between an
        empty instance and one with a hundred requests about to start.

        The state term charges one block per resident, while `add_request`
        reserves `_state_peak()`, which is two under `mamba_cache_mode="align"`.
        A strategy sizing a projected footprint from this number therefore
        understates the state reservation by one block per resident under align.
        """
        committed = sum(r.ctx for r in (*self.waiting, *self.running))
        state = (
            len(self.waiting) + len(self.running)
            if self.mamba_cache_mode != "off"
            else 0
        )
        return blocks_for(committed, self.block_size) + state

    @property
    def has_speculation(self) -> bool:
        """Whether an event is open: executed, but not yet accepted or discarded."""
        return self._log is not None

    def peek_hit_tokens(self, req: Request) -> int:
        """Tokens a prefix cache hit would cover, without recording a query."""
        return self.kv.peek_hit_tokens(req)

    def _open_log(self) -> None:
        """Open an undo log for the event about to run, registering what this
        instance itself owns. Subsystems register their own as the event runs,
        through `self._recorder`.

        `completed` is captured by length rather than per request. An event only
        mutates requests in `waiting` / `running`, and a request retired *by*
        this event was still in `running` when the log opened, so it is already
        covered below. Capturing `completed` per request would make the cost
        grow with the whole run instead of with the live batch.

        `waiting` and `running` are captured as *copies*, because the engine
        reorders them in place and a length is not enough to undo that. The
        copy is shallow: it holds the same `Request` objects, whose own fields
        are captured separately, so the cost stays proportional to the live
        batch. See `_QueueSnapshot` for why `waiting` is rebuilt rather than
        mutated back on restore.
        """
        log = UndoLog()
        log.record(
            AttrSnapshot.capture(self, "t_local", "n_preemptions", "_step_history")
        )
        log.record(_QueueSnapshot.capture(self))
        log.record(TruncateList.capture(self.completed))
        log.record(TruncateList.capture(self.step_stats))
        for req in (*self.waiting, *self.running):
            record_request(req, log)
        self._log = log
        self._recorder = log

    def commit_last_event(self) -> None:
        """Accept the last event, discarding the undo log it recorded into.

        Accepting is the absence of an action: the log is dropped, never
        replayed. Both paths end with no log open, and that is the only thing
        they share.

        The counterpart to `undo_last_event`. Without it a log outlives the
        event that opened it, with two consequences: it keeps growing as later
        committed work records into it, and an `undo_last_event` reaching that
        state would roll back work that was already committed. A router asking
        whether an instance is mid-event needs the answer to be true only when
        one really is.

        Idempotent, so a caller need not track whether an event is open.
        """
        self._log = None
        self._recorder = NULL_RECORDER

    def undo_last_event(self) -> None:
        """Reverse the last event, restoring request, instance and pool state.

        Writes every captured old value back newest-first, then empties the log.
        The emptying is what makes a second call fail loudly rather than write
        stale values over live state.
        """
        assert self._log is not None, "No open log to undo."
        self._log.rollback()
        self._log = None
        self._recorder = NULL_RECORDER

    def add_request(self, req: Request, t: float) -> bool:
        """
        Try to admit `req` onto this instance.

        Returns False when the instance is temporarily unable to take more work
        (concurrency / waiting / reserved-KV gates). Raises if the request can
        never fit in this instance's KV cache, even when empty.
        """
        need = blocks_for(req.prompt_len + req.target_len, self.block_size) + self._state_peak()
        if need > self.kv_blocks:
            raise ValueError(
                f"Request {req.rid} needs {need} KV blocks "
                f"(prompt_len={req.prompt_len}, target_len={req.target_len}, "
                f"block_size={self.block_size}) but instance {self.instance_id} "
                f"only has {self.kv_blocks} blocks. So it can never be admitted."
            )
        if self.max_running is not None and self.n_active >= self.max_running:
            return False
        if self.reject_if_waiting and self.waiting:
            return False
        if self.reject_if_running_full and self._batch_full():
            return False
        if self.reject_if_kv_full:
            # Off by default. vLLM admits into the waiting queue and lets
            # `_engine_step` decide what fits, so this gate duplicates
            # that limit earlier and counts queued context as already committed.
            committed = sum(r.ctx for r in (*self.waiting, *self.running))
            if blocks_for(committed + req.prompt_len, self.block_size) > self.kv_blocks:
                return False
        req.status = ReqStatus.WAITING
        # PRIORITY breaks ties on arrival, which here is the dispatch that put
        # the request on this instance's queue.
        req.arrival_time = t
        req.dispatch_time = t
        req.instance_id = self.instance_id
        self.waiting.add_request(req)
        return True

    def _batch_full(self) -> bool:
        """Whether the running queue has reached `max_concurrency`.

        vLLM's `num_running >= max_num_running_reqs` guard on the waiting loop.
        An in-flight prefill occupies a slot because it is already in `running`,
        which is the whole point of putting it there at admission.
        """
        return self.max_concurrency is not None and len(self.running) >= self.max_concurrency

    def _has_prefill_work(self) -> bool:
        """Whether any request still needs prefill, so the step loop must run.

        The closed-form decode segment advances every running request by whole
        decode tokens, so it is valid only when the running queue holds nothing
        but decoders and nothing is queued behind them.
        """
        return bool(self.waiting) or any(not is_decoding(r) for r in self.running)

    def _align_chunk(self, req: Request, start: int, chunk: int, boundary: int) -> int:
        """Clip a prefill chunk to a position whose linear state can be cached.

        Port of `Scheduler._mamba_block_aligned_split`
        (`vllm/v1/core/sched/scheduler.py:355`). In align mode the recurrent
        state is only materialized at a chunk end, so vLLM steers chunk ends
        onto positions whose state is cacheable: block boundaries, plus the
        mandatory stops below. A step whose budget cannot reach the next
        boundary runs no tokens for this request. The waiting loop stops there,
        while the running loop skips the request and carries on.

        Args:
            req: The request being prefilled.
            start: Tokens already computed, the chunk's first position.
            chunk: The chunk the budget and the pool allowed.
            boundary: The shared-prefix junction to pin, 0 for none, passed
                in as `req.shared_prefix_boundary`.

        Returns:
            The clipped chunk, 0 when the budget cannot reach a cacheable
            position.
        """
        B = self.block_size
        total = req.prompt_len + req.generated
        # Decode is exempt: `num_tokens - 1` extends the split to a resumed
        # request still replaying its own output tokens.
        if start >= max(req.prompt_len, total - 1):
            return chunk
        last_cache_position = total - total % B
        end = start + chunk
        # Below the last cacheable boundary every chunk end must land on the
        # block grid. The tail past it is a single unaligned chunk.
        if end < last_cache_position:
            end = end // B * B
        next_block_boundary = (start // B + 1) * B
        stops = (
            # Resumed mid-block: re-align to the grid before running on.
            next_block_boundary
            if start % B != 0 and next_block_boundary <= last_cache_position
            else 0,
            # Never run past the last cacheable boundary mid-chunk.
            last_cache_position,
            # Marconi shared-prefix junction, block-floored: stop so this
            # request caches the state a sibling's attention hit already
            # reaches, which is what lets later siblings reuse it.
            start + (boundary - start) // B * B
            if start < boundary < end
            else 0,
        )
        end = min((s for s in stops if start < s < end), default=end)
        return max(end - start, 0)

    def _prefill_chunk(self, req: Request, start: int, budget: int) -> int:
        """Tokens of `req` the next prefill would compute, or 0 for none.

        The one place chunk sizing lives, so the running loop and the waiting
        loop size a chunk the same way. Capacity is not asked here at all:
        `allocate_slots` is the authority on what the pool can fund, and asking
        twice with two formulas is how the two come to disagree.

        Args:
            req: The request about to be prefilled.
            start: Tokens already computed, the chunk's first position. The
                running loop passes `req.prefilled`, the waiting loop passes it
                plus the tokens the prefix cache is about to hand back.
            budget: Tokens the step has left.

        Returns:
            The chunk size, clamped by the work remaining, the budget, the
            chunk cap, and in align mode by the block grid. Zero means the
            budget cannot reach a cacheable position, which the running loop
            skips over and the waiting loop stops at.
        """
        chunk = min(req.prompt_len + req.generated - start, budget)
        if self.chunk_cap:
            chunk = min(chunk, self.chunk_cap)
        if chunk <= 0 or self.mamba_cache_mode != "align":
            return max(0, chunk)
        return self._align_chunk(req, start, chunk, req.shared_prefix_boundary)

    def _quote(self, rows: list[ScheduledRequest]):
        """Quote an iteration without installing the successor until the entire step succeeds."""
        if not rows:
            return 0.0, self._step_history
        seconds, after = self.cost.scheduled_time(rows, self._step_history)
        if after is None or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid scheduled step time or successor history.")
        return seconds, after

    def _engine_step(self, version: int):
        """Run one engine iteration: the running queue first, then the waiting queue.

        One iteration, in vLLM's sense of one forward pass, in the shape of
        `Scheduler.schedule` (`vllm/v1/core/sched/scheduler.py:470`). The
        running loop gives every decoder one token and every in-flight prefill
        its next chunk. The waiting loop then spends whatever token budget is
        left admitting new work. It is not a "prefill step" even though only
        this path prefills: on an oversubscribed pool the waiting loop admits
        nothing at all.

        The order is load-bearing. Serving the waiting queue first takes the
        blocks the resident batch then needs, so the step would overflow,
        preempt the request it just admitted, and repeat at one block of
        progress.

        Preemption happens here and nowhere else, inside the retry around the
        allocation that failed: evict a victim, ask the pool again, and give up
        on this request only when the victim was the request itself. A step
        that preempted admits nothing new, which is vLLM's
        `if not preempted_reqs:` guard on the waiting loop. A victim may be a
        request this step already scheduled. Its tokens, budget and pricing
        row are withdrawn, as vLLM's PRIORITY branch unwinds
        `scheduled_running_reqs`, so no request is both preempted and retired
        in one step.

        Returns:
            `(dt, newly_done, preempted)`. `dt` is the iteration's latency.
            `newly_done` are requests the decode pass finished, left for the
            caller to retire so it can shape the event. `preempted` are the
            victims this step evicted, in eviction order.

        Raises:
            ValueError: If the step could neither schedule a token nor preempt
                anything, which means a non-empty instance cannot advance.
        """
        # vLLM opens every `schedule()` this way (`sched/scheduler.py:461`), so
        # a snapshot the previous step hashed becomes readable exactly here.
        self.kv.new_step_starts()
        history = self._step_history is not None
        budget = self.M
        n_decode = 0
        ctxsum = 0
        prefill_hit = 0
        newly_done: list[Request] = []
        preempted: list[Request] = []
        decode_rows: list[ScheduledRequest] = []
        # `(request, first position, tokens)` per chunk, priced together below.
        chunks: list[tuple[Request, int, int]] = []
        # What each request was granted here, `(tokens, was_decode)`, so an
        # already-scheduled victim's work can be withdrawn below.
        work: dict[Request, tuple[int, bool]] = {}

        req_index = 0
        while req_index < len(self.running) and budget > 0:
            req = self.running[req_index]
            decoding = is_decoding(req)
            if decoding:
                n = 1
            else:
                n = self._prefill_chunk(req, req.prefilled, budget)
                if n == 0:
                    # An alignment-starved chunk is skipped rather than ending
                    # the loop, so a request behind it may still run. vLLM does
                    # the same and says why: `continue` instead of `break` gives
                    # up strict FCFS to keep the batch full.
                    req_index += 1
                    continue
            while True:
                granted = self.kv.allocate_slots(
                    req, n, full_sequence_must_fit=False, recorder=self._recorder
                )
                if granted is not None:
                    break
                victim = self._choose_victim(req)
                try:
                    victim_index = self.running.index(victim)
                except ValueError:
                    pass  # `_preempt_request` below raises the documented error.
                else:
                    if victim_index < req_index:
                        # A strategy may name a victim this loop already passed, so
                        # the cursor follows the shrinking list, as vLLM's
                        # `req_index -= 1` does in its PRIORITY branch.
                        req_index -= 1
                withdrawn = work.pop(victim, None)
                if withdrawn is not None:
                    tokens, was_decode = withdrawn
                    # Undo the victim's grant so nothing is priced or retired
                    # for blocks this step is about to free.
                    budget += tokens
                    if was_decode:
                        ctxsum -= victim.ctx
                        victim.undo_tokens(tokens)
                        n_decode -= 1
                        if history:
                            decode_rows = [r for r in decode_rows if r[0] != victim.rid]
                        if victim in newly_done:
                            newly_done.remove(victim)
                    else:
                        chunks = [c for c in chunks if c[0] is not victim]
                self._preempt_request(victim)
                preempted.append(victim)
                if victim is req:
                    break
            if granted is None:
                break
            if decoding:
                req.add_tokens(version, 1)
                req.prefilled += 1
                n_decode += 1
                ctxsum += req.ctx
                if history:
                    decode_rows.append((req.rid, req.prefilled - 1, req.prompt_len, 1))
                if req.remaining <= 0:
                    newly_done.append(req)
                work[req] = (1, True)
            else:
                chunks.append((req, req.prefilled, n))
                req.prefilled += n
                work[req] = (n, False)
            budget -= n
            req_index += 1

        # vLLM refuses to admit anything in a step that had to preempt: a pool
        # too full to fund the resident batch is in no position to take on new
        # work. List order is the queue policy, not an accident, since
        # `_preempt_request` puts its victim at the front.
        while not preempted and self.waiting and budget > 0:
            if self._batch_full():
                break
            req = self.waiting.peek_request()
            # One lookup answers both halves of the admission, as vLLM's does:
            # `get_computed_blocks` runs here and its blocks are handed to
            # `allocate_slots`, so nothing can be credited that the pool then
            # declines to fund.
            hit = (
                self.kv.get_computed_blocks(req, recorder=self._recorder)
                if self.enable_prefix_caching and req.prefilled == 0
                else EMPTY_HIT
            )
            # NOTE(claude): Set from the lookup, not the allocation
            # (`kv_cache_manager.py:268`), so a request the pool refuses
            # still carries the junction into the next step.
            req.shared_prefix_boundary = (
                hit.attention_tokens if hit.attention_tokens > hit.tokens else 0
            )
            start = req.prefilled + hit.tokens
            n = self._prefill_chunk(req, start, budget)
            if n <= 0:
                break
            # vLLM's `scheduler_reserve_full_isl`, default True. A pool that
            # funds only the first chunk must not admit the request at all.
            granted = self.kv.allocate_slots(
                req, n, hit, full_sequence_must_fit=True, recorder=self._recorder
            )
            if granted is None:
                # A deferred hit lands here too: the snapshot it matched was
                # published in this very step, so the request waits one step
                # rather than falling back to an older one.
                break
            self.waiting.pop_request()
            self.running.append(req)
            req.status = ReqStatus.RUNNING
            # The scheduler advances the computed count, not `allocate_slots`,
            # which is where vLLM draws the same line.
            req.prefilled = start + n
            req.prefix_hit_tokens += hit.tokens
            prefill_hit += hit.tokens
            chunks.append((req, start, n))
            budget -= n

        t2 = 0
        prefill_ctx = 0
        prefill_work = 0.0
        prefill_tokens = 0
        prefill_rows: list[ScheduledRequest] = []
        for req, start, n in chunks:
            # A chunk attends over the keys already written for this request as
            # well as its own, so the extent is `start + chunk`. Charging
            # `chunk` alone prices a resume as if its context were absent, which
            # understates a 12800-token step by 18% at an 11k context.
            extent = start + n
            prefill_ctx += extent
            prefill_work += n * (start + n / 2)
            t2 += extent * extent
            prefill_tokens += n
            if history:
                prefill_rows.append((req.rid, start, req.ctx, n))
        n_prefill_reqs = len(chunks)
        n_tokens = n_decode + prefill_tokens
        n_reqs = n_decode + n_prefill_reqs

        if n_tokens == 0:
            if not preempted:
                raise ValueError("No runnable request in a nonempty rollout instance.")
            # A step that scheduled nothing ran no forward pass, so it costs
            # nothing and records no row. It still freed the blocks its
            # preemption released, which is what lets the next step advance.
            return 0.0, [], preempted
        if history:
            dt, next_history = self._quote([*decode_rows, *prefill_rows])
        else:
            dt = self.cost.step_time(
                n_tokens, t2, ctxsum, n_reqs, prefill_ctx, prefill_work, n_prefill_reqs
            )
        assert dt > 0, f"Cost model returned non-positive step time: {dt!r}."
        # What this step's prefill added on top of decoding the batch it also
        # decoded: price the same decode batch with no prefill at all -- same
        # requests that were already running, none of the tokens, none of the
        # extent square sum, which is a prefill feature. The difference is the
        # prefill's marginal cost in this step.
        dt_prefill = 0.0
        if n_prefill_reqs > 0:
            if history:
                dt_decode_only, _ = self._quote(decode_rows)
            else:
                dt_decode_only = self.cost.step_time(n_decode, 0.0, ctxsum, n_decode, 0.0, 0.0, 0)
            dt_prefill = max(0.0, dt - dt_decode_only)
        if history:
            self._step_history = next_history

        self.step_stats.append(
            StepStat(
                n_tokens,
                n_decode,
                prefill_tokens,
                saturated=self.cost.saturated(n_tokens, t2, ctxsum, n_reqs),
                n_prefill_hit=prefill_hit,
                n_prefill_computed=prefill_tokens,
                steps=1,
                dt=dt,
                dt_prefill=dt_prefill,
                phase="decode" if history and not prefill_tokens else "mixed",
                # self.t_local is not yet incremented by the caller at this point.
                t=self.t_local + dt,
                n_running_after=len(self.running),
                n_waiting_after=len(self.waiting),
            )
        )
        return dt, newly_done, preempted

    def _decode_batch(self):
        """Return the decode batch's size and total context, the segment methods' arguments.

        Decoders only. An in-flight prefill shares the running queue with them
        but contributes a prefill chunk to the forward pass, not a decode token,
        so pricing it as a decoder would charge its whole context twice.
        """
        decoding = [r for r in self.running if is_decoding(r)]
        return len(decoding), sum(r.ctx for r in decoding)

    def step_time_delta(self, req: Request) -> float:
        """How much one more decode step would cost if `req` joined this batch.

        What a throughput-balancing router asks before placing a request. The
        comparison is against the current batch's own step, so the answer is
        the marginal cost rather than the absolute one, and an idle instance
        correctly reports the cost of starting a batch of one.

        Nothing is mutated: the request is priced as if it were resident, but
        it is not added to any queue.

        Args:
            req: The request being considered for placement.

        Returns:
            Predicted increase in one decode step's latency, in seconds, never
            negative.
        """
        if self._step_history is not None:
            batch = [
                (r.rid, r.ctx, r.prompt_len, 1) for r in self.running if is_decoding(r)
            ]
            before, _ = self._quote(batch)
            batch.append((req.rid, req.ctx, req.prompt_len, 1))
            after, _ = self._quote(batch)
            return max(0.0, after - before)
        n_d, ctxsum = self._decode_batch()
        before = self.cost.step_time(n_d, 0, ctxsum, n_d) if n_d else 0.0
        after = self.cost.step_time(n_d + 1, 0, ctxsum + req.ctx, n_d + 1)
        return max(0.0, after - before)

    def _iteration_event(self, version: int) -> EngineEvent:
        """Run one engine iteration and report what it did.

        A step can both retire and evict, so the kind reports what the engine
        loop dispatches on while both lists carry what actually happened.
        """
        dt, newly, preempted = self._engine_step(version)
        self.t_local += dt
        if newly:
            return EngineEvent(
                kind=EventKind.REQUEST_COMPLETE,
                instance_id=self.instance_id,
                t=self.t_local,
                completed=self._retire(newly),
                preempted=preempted,
            )
        if preempted:
            return EngineEvent(
                kind=EventKind.PREEMPT,
                instance_id=self.instance_id,
                t=self.t_local,
                preempted=preempted,
            )
        return EngineEvent(
            kind=EventKind.ITERATION_DONE,
            instance_id=self.instance_id,
            t=self.t_local,
        )

    def _decode_segment(self, version: int, k: int) -> None:
        """Advance every running request by `k` decode tokens.

        Args:
            version: Weight version producing these tokens.
            k: Steps to advance. Must be a count the pool can satisfy for every
                running request: `decode_segment_bound` returns the first
                *overflowing* step, so callers pass `k - 1` when it binds.

        Raises:
            AssertionError: If the pool refuses. Advancing `prefilled` past what
                the pool granted would leave the two disagreeing, which is the
                bug this assert exists to catch rather than to tolerate.
        """
        if k <= 0:
            return
        if self.mamba_cache_mode != "align":
            for r in self.running:
                granted = self.kv.allocate_slots(
                    r, n_tokens=k, full_sequence_must_fit=False, recorder=self._recorder
                )
                assert granted is not None, (
                    f"KV pool refused {k} decode tokens for request {r.rid} "
                    f"(prefilled={r.prefilled}, free={self.free_blocks()}). The step "
                    f"count must be one the pool can satisfy for every request."
                )
                r.add_tokens(version, k)
                r.prefilled += k
            return

        # Align mode prunes snapshots as decode crosses boundaries. One call
        # for all k tokens would hold a snapshot per boundary at once, so
        # replay only the steps that change blocks, in the per-token order.
        starts = {id(r): r.prefilled for r in self.running}
        events = [
            (step, order, r, start)
            for order, r in enumerate(self.running)
            for step, start in decode_replay_steps(r, starts[id(r)], k, self.block_size, self.kv.linear)
        ]
        events.sort(key=lambda event: (event[0], event[1]))
        for _, _, r, start in events:
            r.prefilled = start
            granted = self.kv.allocate_slots(
                r, n_tokens=1, full_sequence_must_fit=False, recorder=self._recorder
            )
            assert granted is not None, (
                f"KV pool refused a decode token for request {r.rid} "
                f"(prefilled={r.prefilled}, free={self.free_blocks()}). The step "
                f"count must be one the pool can satisfy for every request."
            )
            r.prefilled = start + 1
        for r in self.running:
            p0 = starts[id(r)]
            remaining = p0 + k - r.prefilled
            if remaining > 0:
                granted = self.kv.allocate_slots(
                    r,
                    n_tokens=remaining,
                    full_sequence_must_fit=False,
                    recorder=self._recorder,
                )
                assert granted is not None, (
                    f"KV pool refused {remaining} decode tokens for request {r.rid} "
                    f"(prefilled={r.prefilled}, free={self.free_blocks()}). The step "
                    f"count must be one the pool can satisfy for every request."
                )
            r.prefilled = p0 + k
            r.add_tokens(version, k)

    def _decode_segment_event(self, version: int) -> EngineEvent:
        """Advance one full decode segment (until completion or KV exhaustion) and return the event.

        Only valid while every running request is decoding, which is what
        `_has_prefill_work` is asked before this is reached.
        """
        n_d, ctxsum = self._decode_batch()
        k_done, _ = advance.next_completion([r.remaining for r in self.running])
        k_kv = decode_segment_bound(self.kv, self.running, self.block_size)
        # `decode_segment_bound` reports the first step that *overflows*, so the
        # last step that fits is one fewer. The pool is authoritative, so the
        # segment has to stop short of overflow.
        kv_bound = k_kv is not None and k_kv <= k_done
        k = max(0, k_kv - 1) if kv_bound else k_done
        if kv_bound and k == 0:
            # Nothing left to advance in closed form. One engine step preempts
            # from inside the allocation that fails, which is the only place
            # this engine preempts at all.
            return self._iteration_event(version)

        if k > 0:
            self._decode_segment(version, k)
            dt = self.cost.decode_segment_time(n_d, ctxsum, k)
            self.t_local += dt
            saturated_steps = self.cost.decode_saturated_steps(n_d, ctxsum, k)
            self.step_stats.append(
                StepStat(
                    n_tokens=n_d * k,
                    n_decode=n_d * k,
                    n_prefill=0,
                    saturated=saturated_steps > 0,
                    steps=k,
                    saturated_steps=saturated_steps,
                    dt=dt,
                    phase="decode",
                    t=self.t_local,
                    n_running_after=len(self.running),
                    n_waiting_after=len(self.waiting),
                )
            )

        newly = [r for r in self.running if r.remaining <= 0]
        if not newly:
            # A KV-bound segment stops one step short of overflow, so it
            # retires nobody. The step that follows finds `k == 0` and preempts.
            return EngineEvent(
                kind=EventKind.ITERATION_DONE,
                instance_id=self.instance_id,
                t=self.t_local,
            )
        return EngineEvent(
            kind=EventKind.REQUEST_COMPLETE,
            instance_id=self.instance_id,
            t=self.t_local,
            completed=self._retire(newly),
        )

    def advance_one_event(self, version: int) -> EngineEvent | None:
        """
        Advance this instance to its next event and leave it undecided.

        The degenerate case of `advance_iterations`: one step, no batching
        bound, so nothing is committed along the way. Read that method for what
        "undecided" means and for why the iteration path exists.

        Returns:
            The event, or None if the instance is idle (nothing waiting or
            running).
        """
        event, _, _, _ = self.advance_iterations(version, batch_until=None)
        return event

    def advance_iterations(
        self,
        version: int,
        batch_until: tuple[float, ComponentKind, int] | None = None,
    ) -> tuple[EngineEvent | None, int, float, int]:
        """
        Advance to the next event, optionally committing a run of iterations.

        **The event returned is already executed.** Tokens are generated, KV
        blocks are allocated, `t_local` moves. It is "undecided" only in that
        the caller has not yet chosen between `commit_last_event` (drop the log)
        and `undo_last_event` (replay it). That is why an instance holding an
        undecided event has its clock at that event's time, not before it.

        Every event is produced with an undo log open, unconditionally. Two
        properties the engine loop relies on follow from that being
        unconditional: an instance the loop wants to invalidate always has a log
        to roll back, and no instance's clock can run past an alignment target,
        so alignment never has to tolerate one that did.

        A non-empty queue takes the iteration path even when nothing in it can
        be admitted, which on an oversubscribed plateau is 99% of iterations.
        Collapsing those into a decode segment is sound for one instance and
        was measured so: identical completions and preemptions, `t_local`
        within 0.016%, 28x fewer events, and the whole aligned run 10x faster.

        It still moves the fleet. `REQUEST_COMPLETE` drives `_rollback_rollout_fleet_and_align`,
        which advances every *other* instance to that moment, so a coarser
        event grid relocates those points and the instances interleave
        differently. Span went +2.3% to +5.2% against the matched run, both
        before and after `_engine_step`'s own pricing gates were corrected, so
        pricing accuracy was not the cause. Event granularity is part of the
        multi-instance timing model here, not only a cost.

        Batching commits each `ITERATION_DONE` the simulator's loop would have
        popped next anyway, taking the same steps in the same order. Mirrors the
        C++ engine's method of the same name.

        Args:
            version (int): Rollout version the generated tokens belong to.
            batch_until (tuple[float, ComponentKind, int] | None): Three states,
                not two.

                - `None`: produce one event, commit nothing.
                - `(t, kind, cid)`: commit every `ITERATION_DONE` that sorts
                  before this entry, and stop at the first event that either is
                  not an `ITERATION_DONE` or does not sort before it. The bound
                  is whatever is nearest-pending elsewhere in the shared queue,
                  of any kind, so batched decode cannot overshoot a tool-call
                  return or a training deadline.
                - `(inf, 0, 0)`: batch with no bound. The caller passes this
                  when the queue is empty, which means nobody else has a pending
                  event. It must not be collapsed into `None`, which would
                  silently give up the batching fast path exactly when it is
                  free.

        Returns:
            tuple[EngineEvent | None, int, float, int]: The event left undecided
                for the caller, how many were committed on the way, the time of
                the last of those, and how many `step_stats` rows are committed.
                The trailing row belongs to the undecided event.
        """
        n_committed = 0
        last_committed_t = self.t_local
        while True:
            n_stats = len(self.step_stats)
            if not self.running and not self.waiting:
                # Idle. Drop any log, so one exists exactly while an undecided
                # event is in flight: otherwise an undo after an idle call would
                # rewind whichever event came before it instead of doing nothing.
                self._log = None
                self._recorder = NULL_RECORDER
                return None, n_committed, last_committed_t, n_stats
            self._open_log()
            try:
                event = (
                    self._iteration_event(version)
                    if self._has_prefill_work() or self._step_history is not None
                    else self._decode_segment_event(version)
                )
            except Exception:
                if self._step_history is not None:
                    self.undo_last_event()
                raise
            if batch_until is None:
                return event, n_committed, last_committed_t, n_stats
            earliest = (
                event.t,
                ComponentKind.ROLLOUT_INSTANCE,
                self.instance_id,
            ) < batch_until
            if event.kind is not EventKind.ITERATION_DONE or not earliest:
                return event, n_committed, last_committed_t, n_stats
            self.commit_last_event()
            n_committed += 1
            last_committed_t = event.t

    def run_until(self, t_limit: float, version: int) -> list[Request]:
        done = []
        while self.t_local < t_limit:
            got, reached = self.advance_to(t_limit, version)
            done.extend(got)
            if reached:
                break
            if not self.running and not self.waiting:
                break
        return done

    def advance_to(
        self,
        t_limit: float,
        version: int,
        max_steps: int = 100_000,
    ) -> tuple[list[Request], bool]:
        """
        Advance this instance up to t_limit. Returns (completed, reached_limit).
        """
        done: list[Request] = []
        steps = 0
        while self.t_local < t_limit:
            if self._has_prefill_work() or (self.running and self._step_history is not None):
                if steps >= max_steps:
                    return done, False
                steps += 1
                newly = self._committed_step(version)
                done.extend(newly)
                if newly:
                    return done, False
                if self.t_local >= t_limit:
                    return done, True
                continue

            if not self.running:
                self.t_local = t_limit
                return done, True

            n_d, ctxsum = self._decode_batch()
            k_done, _ = advance.next_completion([r.remaining for r in self.running])
            k_kv = decode_segment_bound(self.kv, self.running, self.block_size)
            # One short of the first overflowing step, as in `_decode_segment_event`:
            # the pool is authoritative, so the segment must not advance into a
            # block it was never granted.
            kv_bound = k_kv is not None and k_kv <= k_done
            k_int = max(0, k_kv - 1) if kv_bound else k_done
            if kv_bound and k_int == 0:
                # The closed form has nothing left to advance, so hand the step
                # to the loop that preempts, exactly as `_decode_segment_event`
                # does.
                if steps >= max_steps:
                    return done, False
                steps += 1
                done.extend(self._committed_step(version))
                return done, False
            budget = t_limit - self.t_local
            k_budget = self.cost.decode_steps_within(n_d, ctxsum, budget)

            k = min(k_int, k_budget)
            if k < k_int:
                # The budget bounded the segment, not a completion: run one
                # more step so the advance ends just past `t_limit` instead of
                # stopping short. Snapping the clock to the limit instead
                # leaves that interval unexecuted, which over a run is work
                # deleted from the simulation.
                k += 1
            if k > 0:
                self._decode_segment(version, k)
                dt = self.cost.decode_segment_time(n_d, ctxsum, k)
                self.t_local += dt
                saturated_steps = self.cost.decode_saturated_steps(n_d, ctxsum, k)
                self.step_stats.append(
                    StepStat(
                        n_tokens=n_d * k,
                        n_decode=n_d * k,
                        n_prefill=0,
                        saturated=saturated_steps > 0,
                        steps=k,
                        saturated_steps=saturated_steps,
                        dt=dt,
                        phase="decode",
                        t=self.t_local,
                        n_running_after=len(self.running),
                        n_waiting_after=len(self.waiting),
                    )
                )

            newly = [r for r in self.running if r.remaining <= 0]
            if newly:
                done.extend(self._retire(newly))
                return done, False
            if kv_bound and k >= k_int:
                # One step short of overflow. The next pass finds `k_int == 0`
                # and runs the step loop, which preempts.
                return done, False
            if k == 0:
                self.t_local = t_limit
                return done, True
        return done, True

    def _committed_step(self, version: int) -> list[Request]:
        """Run one engine iteration on the committed path and retire what it finished.

        `advance_to` commits as it goes, so the log exists only to roll a step
        back if it raises mid-mutation. Only a scheduled cost model can raise
        there, which is why only it opens one.
        """
        if self._step_history is not None:
            self._open_log()
            try:
                dt, newly, _ = self._engine_step(version)
            except Exception:
                self.undo_last_event()
                raise
            self.commit_last_event()
        else:
            dt, newly, _ = self._engine_step(version)
        # The clock moves by the latency of the step that ran even when that
        # overshoots `t_limit`. Snapping it to the limit instead would consume
        # the interval without executing the work: with a tool return every
        # fraction of a second aligning the fleet, a step longer than the gap
        # would never run at all.
        self.t_local += dt
        return self._retire(newly)

    def _retire(self, reqs: list[Request]) -> list[Request]:
        out = []
        for r in reqs:
            if r in self.running:
                self.running.remove(r)
            self.kv.free(r, recorder=self._recorder)
            r.status = ReqStatus.DONE
            r.complete_time = self.t_local
            self.completed.append(r)
            out.append(r)
        return out

    def _choose_victim(self, req: Request) -> Request:
        """Which resident pays for the allocation `req` was just refused.

        Under `SchedulingPolicy.PRIORITY` the victim is the resident ranked
        worst by `(priority, arrival_time, rid)`, vLLM's own PRIORITY branch.
        That branch has no eviction hook of its own, so a configured
        `eviction` strategy does not get a say when the policy is explicit
        about who pays.

        Otherwise vLLM pops `running[-1]`, reverse arrival order, which the
        default reproduces. That is arbitrary with respect to a deadline,
        though: the newest arrival may be the one most likely to finish in
        time, so `eviction` lets a strategy that can price a trajectory decide
        instead. A strategy declining to rank falls back to vLLM's own order.

        The oldest request needs no protection here. It leads `running`, so the
        pop reaches it only once it is the last resident, and that case ends the
        retry because the victim is then the request itself.
        """
        if self.scheduling_policy is SchedulingPolicy.PRIORITY:
            return max(self.running, key=lambda r: (r.priority, r.arrival_time, r.rid))
        if self.eviction is not None:
            chosen = self.eviction.select(self.running, self.t_local)
            if chosen is not None:
                return chosen
        return self.running[-1]

    def _preempt_request(self, victim: Request) -> None:
        """Evict `victim` and put it back at the head of the waiting queue.

        vLLM's `Scheduler._preempt_request` (`v1/core/sched/scheduler.py:1212`)
        and the only place a request leaves `running` other than by retiring.
        The victim goes to the *front* of `waiting`, as `waiting.prepend_request`
        does there, so the next step readmits it before anything newer. Sorting
        the queue by dispatch time instead sent the victim to the back, so the
        step evicted another request and walked the batch newest to oldest.

        Raises:
            ValueError: If `victim` is not in the running queue, which would
                mean the caller is evicting something it does not hold.
        """
        self.running.remove(victim)
        victim.status = ReqStatus.PREEMPTED
        victim.num_preemptions += 1
        victim.reprefill_tokens += victim.ctx
        self.kv.free(victim, recorder=self._recorder)
        victim.prefilled = 0
        self.waiting.prepend_request(victim)
        self.n_preemptions += 1

    def _release(self, req: Request, keep_tokens: bool = True) -> None:
        req.num_aborts += 1
        if keep_tokens:
            req.reprefill_tokens += req.ctx
        self.kv.free(req, recorder=self._recorder)
        req.prefilled = 0

    def abort_all(self, requeue: bool = True) -> list[Request]:
        """Interrupt every request for a weight update, keeping its tokens but not its KV.

        Args:
            requeue: Whether the aborted requests stay on this instance's
                waiting list. False empties the instance and hands them back,
                which is what a router does so they can be placed again. The
                real gateway re-routes 58.5% of them to a *different*
                instance, so keeping them pinned here is not neutral.

        The request resumes rather than restarting: it keeps `generated` and the
        segments recording which weight version produced what. What it loses is
        the KV cache, and it has to: those tensors were produced by the old
        weights, so reusing them would mix two policies inside one sequence.
        PSRL makes that explicit: `pause_for_sync` calls
        `pause_generation(mode="abort")`, whose default mode reaches
        `scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)` and
        frees every block, and `pull_model` then calls `reset_prefix_cache`,
        which empties the block hash map so nothing can hit on resume.

        Setting `prefilled = 0` is therefore the whole model of a weight update:
        the accumulated context must be re-prefilled before generation can
        continue, and `reprefill_tokens` accumulates how much that cost.

        Verified against a real run of the fixed gateway. Before the smg fix the
        loopback re-dispatched with the *original* prompt and regenerated from
        scratch, which made `prefill_tokens` track the prompt sum (58,280 tokens,
        1.71 s over 10 steps) and wasted 1.7M decode tokens. With the prompt now
        carrying the accumulated output, prefill jumps to 197,097 tokens / 24.4 s
        in two steps and the prefix-cache hit rate collapses from 75% to 9%,
        because `reset_prefix_cache` leaves a long continued prompt with nothing
        to hit against. See `outputs/simulate/SMG_LOOPBACK_FIX.md`.
        """
        aborted = list(self.running) + list(self.waiting)
        for r in aborted:
            self._release(r, keep_tokens=True)
            r.status = ReqStatus.WAITING
        queue_cls = type(self.waiting)
        self.waiting = queue_cls(aborted) if requeue else queue_cls()
        self.running = []
        # `_release` already freed each request's blocks. Clearing the hash map
        # is the second, separate step: it is what `pull_model` ->
        # `reset_prefix_cache` does, and it is deliberately *not* done at an
        # agentic round boundary, where `cancel(keep_tokens=True)` frees blocks
        # but leaves their hashes addressable so the next round hits.
        self.kv.reset_hashes(recorder=self._recorder)
        return aborted

    def cancel(
        self,
        reqs: list[Request],
        keep_tokens: bool = True,
        requeue: bool = True,
    ) -> list[Request]:
        """Remove `reqs` from this instance, freeing their KV.

        Args:
            reqs: Requests to remove. Ones this instance does not hold are
                skipped.
            keep_tokens: Whether the generated tokens survive, charging the
                context to `reprefill_tokens` for the eventual resume.
            requeue: Whether a surviving request goes back onto this
                instance's waiting list. False hands ownership to the caller,
                which is what the router does when it reclaims a request to
                place somewhere else. Ignored when `keep_tokens` is False,
                since a request that kept nothing has nothing to resume.
                `instance_id` deliberately survives either way: it records
                where the request last ran, which is what lets a re-placement
                be identified as same-instance or cross-instance. SMG keeps the
                same thing as its `x-base-worker-id` hint.

        Returns:
            The requests actually removed.
        """
        canceled = []
        for r in reqs:
            if r in self.running:
                self.running.remove(r)
            elif r in self.waiting:
                self.waiting.remove_request(r)
            else:
                continue
            self._release(r, keep_tokens=keep_tokens)
            if keep_tokens:
                r.status = ReqStatus.WAITING
                if requeue:
                    self.waiting.add_request(r)
            canceled.append(r)
        return canceled
