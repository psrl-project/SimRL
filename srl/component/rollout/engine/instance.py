"""Single rollout instance: event-driven with closed-form segment advancement.

Models one inference engine instance with continuous batching, KV cache
accounting, and preemption.
"""

from __future__ import annotations

import math

from ....cost.rollout import RolloutCostModel, ScheduledCostModel, ScheduledRequest, advance
from .event import ComponentKind, EngineEvent, EventKind
from .kv import EMPTY_HIT, KvBlock, KvCacheManager, PrefixHit
from .request import ReqStatus, Request
from .snapshot import record_request
from .state import InstanceLoad, StepStat
from .undo import NULL_RECORDER, AttrSnapshot, TruncateList, UndoLog


def blocks_for(n_tokens: int, block_size: int) -> int:
    return (n_tokens + block_size - 1) // block_size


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

        self.t_local: float = 0.0
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.step_stats: list[StepStat] = []
        self.n_preemptions: int = 0
        self.completed: list[Request] = []
        self._last_decode_blocked: bool = False
        """Whether the last prefill step's decode pass was refused a block.

        The authority on whether the batch is stuck. A full pool is not enough:
        a request mid-block decodes without asking for anything.
        """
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

    def _boundary_cost(self) -> int:
        """Blocks one decode token needs when it crosses a block boundary."""
        return 1 + (1 if self.mamba_cache_mode == "align" else 0)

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
        committed = sum(r.ctx for r in self.waiting + self.running)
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

    def _prefix_hit_lookup(self, req: Request) -> PrefixHit:
        """The cached prefix `req` could reuse right now, or nothing.

        The same lookup `_apply_prefix_hit` performs, exposed so the admission
        gate can charge the sequence net of the blocks the cache will hand back.
        vLLM does this with one call: `get_computed_blocks` runs in the waiting
        loop and its `new_computed_blocks` is passed into `allocate_slots`, so
        the same answer both gates and allocates.

        The `can_allocate` guard is the condition `_apply_prefix_hit` itself
        refuses on. Crediting a hit the allocation would then decline admits a
        request that cannot fund its next token, and the instance stalls.

        Args:
            req: A request about to be admitted, with `prefilled == 0`.

        Returns:
            The hit blocks, state snapshot and token count. Returns `EMPTY_HIT`
            when nothing is reusable.
        """
        if not self.enable_prefix_caching or req.prefilled > 0:
            return EMPTY_HIT
        hit = self.kv.computed_blocks(req, recorder=self._recorder)
        if hit.tokens <= 0:
            return EMPTY_HIT
        if not self.kv.can_allocate(req, n_tokens=1, hit=hit):
            return EMPTY_HIT
        return hit

    def _apply_prefix_hit(
        self, req: Request, lookup: PrefixHit | None = None
    ) -> int:
        """Advance `req.prefilled` over whatever the cache already holds.

        A hit is expressed by moving `prefilled` rather than by a separate
        `num_computed_tokens` field, because both prefill paths already compute
        `prompt_len + generated - prefilled` as the work remaining. The saved
        tokens therefore drop out of `n_tokens` and `t2` on their own, and the
        cost model needs no change at all.

        Args:
            req: A request about to be prefilled, with `prefilled == 0`.

        Returns:
            Tokens the cache covered, 0 when nothing hit.
        """
        if not self.enable_prefix_caching or req.prefilled > 0:
            return 0
        if lookup is not None:
            hit = lookup
        else:
            hit = self.kv.computed_blocks(req, recorder=self._recorder)
        if hit.tokens <= 0:
            return 0
        if not self.kv.can_allocate(req, n_tokens=1, hit=hit):
            return 0
        self.kv.allocate(req, n_tokens=0, hit=hit, recorder=self._recorder)
        self._recorder.record_attrs_once(
            ("hit", id(req)), req, "prefilled", "prefix_hit_tokens"
        )
        req.prefilled = hit.tokens
        req.prefix_hit_tokens += hit.tokens
        return hit.tokens

    def _open_log(self) -> None:
        """Open an undo log for the event about to run, registering what this
        instance itself owns. Subsystems register their own as the event runs,
        through `self._recorder`.

        `completed` is captured by length rather than per request. An event only
        mutates requests in `waiting` / `running`, and a request retired *by*
        this event was still in `running` when the log opened, so it is already
        covered below. Capturing `completed` per request would make the cost
        grow with the whole run instead of with the live batch.

        `waiting` and `running` are captured as *copies* of the lists, because
        the engine reorders them in place and a length is not enough to undo
        that. The copy is shallow: it holds the same `Request` objects, whose
        own fields are captured separately, so the cost stays proportional to
        the live batch.
        """
        log = UndoLog()
        log.record(
            AttrSnapshot.capture(
                self, "t_local", "n_preemptions", "_last_decode_blocked", "_step_history"
            )
        )
        log.record(
            AttrSnapshot(
                target=self,
                names=("waiting", "running"),
                values=(list(self.waiting), list(self.running)),
            )
        )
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
        if self.reject_if_running_full and not self._can_schedule_new():
            return False
        if self.reject_if_kv_full:
            # Off by default. vLLM admits into the waiting queue and lets
            # `_engine_step` decide what fits, so this gate duplicates
            # that limit earlier and counts queued context as already committed.
            committed = sum(r.ctx for r in self.waiting + self.running)
            if blocks_for(committed + req.prompt_len, self.block_size) > self.kv_blocks:
                return False
        req.status = ReqStatus.WAITING
        req.dispatch_time = t
        req.instance_id = self.instance_id
        self.waiting.append(req)
        return True

    def _n_in_batch(self) -> int:
        """vLLM running-queue size: decoding plus already-started prefills."""
        return len(self.running) + sum(1 for r in self.waiting if r.prefilled > 0)

    def _can_run_more(self) -> bool:
        return self.max_concurrency is None or len(self.running) < self.max_concurrency

    def _can_schedule_new(self) -> bool:
        """Whether a not-yet-started waiting request can join the batch.

        Mirrors vLLM `max_num_seqs`: waiting is only pulled into the running
        queue while `len(running) < max_num_seqs`. Mid-prefill requests already
        occupy a slot (`prefilled > 0`).
        """
        return self.max_concurrency is None or self._n_in_batch() < self.max_concurrency

    def _promote_ready(self) -> None:
        for req in list(self.waiting):
            if not self._can_run_more():
                break
            if req.prompt_len + req.generated - req.prefilled <= 0:
                self.waiting.remove(req)
                req.status = ReqStatus.RUNNING
                self.running.append(req)

    def _decode_running_once(self, version: int) -> tuple[list[Request], bool]:
        """Advance every running request by one decode token.

        Served before the waiting queue, as vLLM does, so that a full pool
        starves new admissions rather than the batch already in flight.

        Args:
            version: Weight version producing these tokens.

        Returns:
            The requests that advanced, and whether the pool refused any of
            them. A refusal means the step is KV-bound: the caller admits no new
            prefill work, matching vLLM's `if not preempted_reqs:` guard.
        """
        n_decode = min(len(self.running), self.M)
        decoding = self.running[:n_decode]
        stepped: list[Request] = []
        blocked = False
        # `blocks_for(p + 1) - blocks_for(p) == 1` exactly when
        # `p % block_size == 0`, which is the `grows` flag below. A boundary
        # crossing also allocates a state block in align mode, which
        # `_boundary_cost` accounts for.
        oldest = (
            min(self.running, key=lambda r: (r.dispatch_time, r.rid))
            if self.running
            else None
        )
        free = self.free_blocks()
        for r in decoding:
            grows = (r.prefilled % self.block_size) == 0
            needed = self._boundary_cost() if grows else 0
            # Stale state snapshots this allocation will prune return to the
            # free list, so the gate credits them exactly as the slow path and
            # the twin do.
            freed = 0
            if self.mamba_cache_mode == "align" and self.kv.linear is not None:
                freed = self.kv.linear.freed_by_prune(r, r.prefilled)
            if grows and free + freed < needed and r is not oldest:
                blocked = True
                continue
            if self.kv.allocate(
                r, n_tokens=1, hit=EMPTY_HIT, recorder=self._recorder
            ) is None:
                # The `grows`/`free` test above approximates pool capacity. The
                # pool itself is the authority, so skip rather than advance past
                # what it granted.
                blocked = True
                continue
            r.add_tokens(version, 1)
            r.prefilled += 1
            free = self.free_blocks()
            stepped.append(r)
        return stepped, blocked

    def _prefill_chunk(
        self,
        req: Request,
        prefilled: int,
        budget: int,
        free: int,
        state_held: int,
        state_freed: int,
    ) -> int:
        """Tokens of `req` the next prefill would compute, or 0 for none.

        The one place chunk sizing lives, so the step and its non-mutating twin
        cannot answer differently. Uses the caller's free tally rather than the
        live pool, which the twin has not mutated yet.

        Args:
            req: The request about to be prefilled.
            prefilled: Tokens already computed. The twin tracks this locally
                rather than reading `req.prefilled`, which it must not advance.
            budget: Tokens the step has left.
            free: Blocks the caller believes are free, as a running tally.
            state_held: State blocks the request currently holds. None mode
                charges one on the first allocation.
            state_freed: Align mode state blocks the allocation would actually
                return to the free list. Shared snapshots lose only a reference,
                so they cannot fund the chunk.

        Returns:
            The chunk size, clamped by the budget, the chunk cap, and the
            blocks the tally allows.
        """
        B = self.block_size
        chunk = min(req.prompt_len + req.generated - prefilled, budget)
        if self.chunk_cap:
            chunk = min(chunk, self.chunk_cap)
        if chunk <= 0:
            return 0
        lo = blocks_for(prefilled, B)
        free_eff = max(0, free)
        if self.mamba_cache_mode == "align":
            if prefilled > 0:
                free_eff += max(0, state_freed)
            allowed = free_eff // 2
        elif self.mamba_cache_mode == "none":
            allowed = free_eff - (0 if state_held > 0 else 1)
        else:
            allowed = free_eff
        if allowed < 0:
            return 0
        chunk = min(chunk, (lo + allowed) * B - prefilled)
        return max(0, chunk)

    def _quote(self, rows: list[ScheduledRequest]):
        """Quote an iteration without installing the successor until the entire step succeeds."""
        if not rows:
            return 0.0, self._step_history
        seconds, after = self.cost.scheduled_time(rows, self._step_history)
        if after is None or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid scheduled step time or successor history.")
        return seconds, after

    def _engine_step(self, version: int):
        """Run one engine iteration: decode the running batch, then prefill.

        One iteration, in vLLM's sense of one forward pass. It decodes every
        running request by a token and spends whatever token budget is left
        admitting and prefilling from the queue, so it is not a "prefill step"
        even though only this path prefills. On an oversubscribed pool the
        prefill half usually admits nothing.

        The order is load-bearing. Prefilling first takes the blocks decode
        then needs, so the step overflows, preempts the request it just
        admitted, and repeats at one block of progress. Serving decode first
        means a full pool simply stops admitting.

        Returns:
            `(dt, newly_done)`. `dt` is the iteration's latency. `newly_done`
            are requests the decode pass finished, left for the caller to
            retire so it can shape the event.
        """
        n_d = len(self.running)
        n_decode = min(n_d, self.M)
        budget = self.M - n_decode
        t2 = 0

        prefill_ctx = 0
        prefill_tokens = 0
        prefill_work = 0.0
        n_prefill_reqs = 0
        # Blocks and slots promised to admissions made in this step. They hold
        # nothing yet, so `free_blocks()` cannot see them.
        admitted_blocks = 0
        finished_prefill: list[Request] = []
        n_in_batch = self._n_in_batch()

        # vLLM's order: "First, schedule the RUNNING requests" then "Next,
        # schedule the WAITING requests" (`vllm/v1/core/sched/scheduler.py`).
        stepped, decode_blocked = self._decode_running_once(version)
        newly_done = [r for r in stepped if r.remaining <= 0]
        if self._step_history is not None:
            scheduled = [(r.rid, r.prefilled - 1, r.prompt_len, 1) for r in stepped]
            n_d = n_decode = len(scheduled)

        free = self.free_blocks()
        prefill_hit = 0
        # vLLM also refuses to admit anything in a step that had to preempt
        # (`if not preempted_reqs:` guards its waiting loop). A pool too full to
        # fund one decode token per running request is in no position to take on
        # new work either.
        # List order is the queue policy, not an accident: `_preempt_one`
        # prepends its victim so the next step readmits it first, as vLLM's
        # `waiting.prepend_request` does. Re-sorting by dispatch time discarded
        # that, so an evicted request went to the back and the step evicted
        # another instead, walking the batch from newest to oldest.
        for req in list(self.waiting):
            if budget <= 0:
                break
            if req.prefilled == 0:
                # A KV-bound step admits no *new* work, as vLLM's waiting loop
                # is guarded by `if not preempted_reqs:`. Requests already
                # mid-prefill are exempt and must stay so: they are holding
                # blocks without decoding, so starving them leaves the pool
                # pinned by requests that can never finish.
                if decode_blocked:
                    break
                if self.max_concurrency is not None and n_in_batch >= self.max_concurrency:
                    break
                # Admission is all-or-nothing, like vLLM's waiting loop: it peeks at the
                # queue head, tries to allocate, and breaks on failure, so a request
                # that does not fit never gets a partial foothold. Earlier admissions
                # in this step hold no blocks yet, so they are charged via
                # `admitted_blocks`.
                #
                # The sequence charged is net of what the prefix cache will
                # serve, which is vLLM's own accounting: its waiting loop calls
                # `get_computed_blocks` once and passes the answer into
                # `allocate_slots` as `new_computed_blocks`, so only the
                # remainder is charged against free blocks.
                lookup = self._prefix_hit_lookup(req)
                if self.running or admitted_blocks:
                    want = req.prompt_len + req.generated
                    served = blocks_for(lookup.tokens, self.block_size)
                    need_blocks = blocks_for(want, self.block_size) - served + self._state_peak()
                    if need_blocks > self.free_blocks() - admitted_blocks:
                        break
                    admitted_blocks += need_blocks
                n_in_batch += 1
                prefill_hit += self._apply_prefix_hit(req, lookup)
                free = self.free_blocks()
            need = req.prompt_len + req.generated - req.prefilled
            if need <= 0:
                finished_prefill.append(req)
                continue
            linear = self.kv.linear
            if linear is not None:
                state_held = linear.blocks_held(req)
                state_freed = linear.freed_by_prune(req, req.prefilled)
            else:
                state_held = 0
                state_freed = 0
            chunk = self._prefill_chunk(
                req,
                req.prefilled,
                budget,
                free,
                state_held,
                state_freed,
            )
            if chunk <= 0:
                break
            granted = self.kv.allocate(
                req, n_tokens=chunk, hit=EMPTY_HIT, recorder=self._recorder
            )
            assert granted is not None, (
                f"KV pool refused {chunk} prefill tokens for request {req.rid} "
                f"though the free-block tally priced them as fitting."
            )
            free = self.free_blocks()
            # A chunk attends over the keys already written for this request as
            # well as its own, so the extent is `prefilled + chunk`. Charging
            # `chunk` alone prices a resume as if its context were absent, which
            # understates a 12800-token step by 18% at an 11k context.
            extent = req.prefilled + chunk
            prefill_ctx += extent
            prefill_work += chunk * (req.prefilled + chunk / 2)
            if self._step_history is not None:
                scheduled.append((req.rid, req.prefilled, req.ctx, chunk))
            req.prefilled += chunk
            prefill_tokens += chunk
            n_prefill_reqs += 1
            t2 += extent * extent
            budget -= chunk
            if req.prefilled >= req.prompt_len + req.generated:
                finished_prefill.append(req)

        ctxsum = sum(r.ctx for r in self.running)
        n_tokens = n_decode + prefill_tokens
        n_reqs = n_d + n_prefill_reqs
        if self._step_history is not None:
            if not scheduled:
                self._last_decode_blocked = decode_blocked
                if self._deadlocked():
                    return 0.0, []
                raise ValueError("No runnable request in a nonempty rollout instance.")
            dt, next_history = self._quote(scheduled)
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
            if self._step_history is not None:
                dt_decode_only, _ = self._quote(scheduled[:n_decode])
            else:
                dt_decode_only = self.cost.step_time(n_decode, 0.0, ctxsum, n_d, 0.0, 0.0, 0)
            dt_prefill = max(0.0, dt - dt_decode_only)
        if self._step_history is not None:
            self._step_history = next_history

        for req in finished_prefill:
            if not self._can_run_more():
                break
            self.waiting.remove(req)
            req.status = ReqStatus.RUNNING
            self.running.append(req)
        # Stamped below the promotion loop: the two occupancy fields exist to show
        # how many requests entered the batch in this step, and a value taken before
        # the promotions always reports the pre-step queues.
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
                phase="decode" if self._step_history is not None and not prefill_tokens else "mixed",
                # self.t_local is not yet incremented by the caller at this point.
                t=self.t_local + dt,
                n_running_after=len(self.running),
                n_waiting_after=len(self.waiting),
            )
        )
        self._last_decode_blocked = decode_blocked
        return dt, newly_done

    def _decode_batch(self):
        """Return the running batch size and total context, the segment methods' arguments."""
        return len(self.running), sum(r.ctx for r in self.running)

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
            batch = [(r.rid, r.ctx, r.prompt_len, 1) for r in self.running]
            before, _ = self._quote(batch)
            batch.append((req.rid, req.ctx, req.prompt_len, 1))
            after, _ = self._quote(batch)
            return max(0.0, after - before)
        n_d, ctxsum = self._decode_batch()
        before = self.cost.step_time(n_d, 0, ctxsum, n_d) if n_d else 0.0
        after = self.cost.step_time(n_d + 1, 0, ctxsum + req.ctx, n_d + 1)
        return max(0.0, after - before)

    def _align_prefix_decode(self, cap: int) -> tuple[int | None, int, int]:
        """Simulate the first decode steps exactly, until state sharing is gone.

        State blocks can be shared with waiting requests until a running
        request's first boundary crossing prunes them. Simulating up to that
        point keeps occupancy exact, including blocks whose release does not
        free the pool.

        Args:
            cap: Longest remaining request, the furthest step worth checking.

        Returns:
            `(failed_step, occupancy_at_limit, limit)`. `failed_step` is None
            when the prefix succeeds. Steps after `limit` are steady.
        """
        B = self.block_size
        linear = self.kv.linear
        holders: dict[int, int] = {}
        for req in (*self.waiting, *self.running):
            for block in linear.held_blocks(req):
                bid = block.block_id
                holders[bid] = holders.get(bid, 0) + 1
        held_maps: list[dict[int, int]] = []
        shared_tcs: list[int] = []
        for req in self.running:
            indices = linear.held_indices(req)
            blocks = linear.held_blocks(req)
            held = dict(zip(indices, blocks))
            held_maps.append({j: block.block_id for j, block in held.items()})
            p = req.prefilled
            if p > 0:
                retained = held.get(blocks_for(p, B) - 1)
                if retained is not None and holders[retained.block_id] > 1:
                    tc = (1 - p) % B
                    shared_tcs.append(tc if tc > 0 else B)
        limit = min(cap, max(shared_tcs) + 1 if shared_tcs else 1)
        occupancy = self.blocks_used()
        for step in range(1, limit + 1):
            for i, req in enumerate(self.running):
                p = req.prefilled + step - 1
                held = held_maps[i]
                threshold = linear.prune_threshold(p)
                prunable = [j for j in held if j < threshold]
                crossing = (p % B) == 0
                attn_new = 1 if crossing else 0
                state_new = 1 if crossing else 0
                needed = attn_new + state_new
                if needed > (self.kv_blocks - occupancy) + len(prunable):
                    return step, occupancy, limit
                for j in prunable:
                    bid = held.pop(j)
                    holders[bid] -= 1
                    if holders[bid] == 0:
                        occupancy -= 1
                if needed > self.kv_blocks - occupancy:
                    return step, occupancy, limit
                if state_new:
                    fresh = -(step * len(self.running) + i + 1)
                    held[blocks_for(p, B)] = fresh
                    holders[fresh] = 1
                    occupancy += 1
                occupancy += attn_new
        return None, occupancy, limit

    def _kv_exhaustion_steps(self) -> int | None:
        """
        Steps of decode until this instance would exceed its KV budget.

        Returns the smallest `k >= 0` such that every running request gaining `k`
        tokens overflows `kv_blocks`, or None when even the longest remaining
        request finishes before that happens.
        """
        B = self.block_size
        n_run = len(self.running)
        # `blocks_for(p) == p // B + blocks_for(p % B)`, so the running batch's
        # growth over k steps is `sum(count * blocks_for(residue + k)) - base`,
        # bucketed by residue modulo B, independent of how many requests there
        # are. Waiting requests contribute nothing: they hold blocks but do not
        # grow during a decode segment.
        #
        # Only the *increments* may be computed from `prefilled`. The intercept
        # must come from the pool, because prefix sharing makes a sum over
        # `blocks_for(prefilled)` an over-estimate. Using it drives `k` to 0,
        # preempts, lets the request back in, and livelocks with the pool
        # mostly empty.
        #
        # The increments stay valid because sharing is fixed at the prompt:
        # siblings diverge from their first generated token, so every block a
        # request grows during decode is private, and the difference of the two
        # `blocks_for` calls is exactly that request's growth.
        residues = [0] * B
        for r in self.running:
            residues[r.prefilled % B] += 1
        if self.blocks_used() > self.kv_blocks:
            return 0
        cap = max((r.remaining for r in self.running), default=0)
        if cap == 0:
            return None
        target = self.kv_blocks + 1
        align = self.mamba_cache_mode == "align"

        attn_cum = [0] * B
        for s in range(1, B):
            attn_cum[s] = attn_cum[s - 1] + residues[(1 - s) % B]
        crossing_at = [residues[(1 - s) % B] for s in range(B)]
        state_extra = crossing_at if align else [0] * B

        if align:
            failed, occupancy, limit = self._align_prefix_decode(cap)
            if failed is not None:
                return failed
            if limit >= cap:
                return None
            min_t = limit + 1
            qT, sT = divmod(limit, B)
            base = occupancy - (qT * n_run + attn_cum[sT] + state_extra[sT])
            # Peak occupancy inside a steady step, relative to occupancy(t - 1).
            # A crossing request takes two blocks and the request one phase
            # later prunes one, so a crossing processed before a prune needs
            # the headroom that prune has not released yet.
            phase_cum = [0] * B
            phase_peak = [0] * B
            for r in self.running:
                residue = r.prefilled % B
                cross_phase = (1 - residue) % B
                prune_phase = (2 - residue) % B
                if prune_phase == cross_phase:
                    moves = ((cross_phase, 1),)
                else:
                    moves = ((prune_phase, -1), (cross_phase, 2))
                for phase, delta in moves:
                    phase_cum[phase] += delta
                    if phase_cum[phase] > phase_peak[phase]:
                        phase_peak[phase] = phase_cum[phase]
        else:
            base = self.blocks_used()
            min_t = 1
            phase_peak = crossing_at

        # blocks(t) is periodic-linear rather than merely monotone:
        #     blocks(t + B) == blocks(t) + len(running)   (each request rolls one block)
        # For each phase the overflow point is the first term of an arithmetic
        # progression above the budget, which is one division. Taking the min
        # over the B phases is the exact answer: no search, and cost depends on
        # block_size alone, not on cap or the batch size.
        best = cap + 1
        for s in range(B):
            q_min = max(0, (min_t - s + B - 1) // B)
            if s == 0:
                fixed = base + attn_cum[B - 1] + state_extra[B - 1]
                need = target - (fixed + phase_peak[0])
                q = 0 if need <= 0 else -(-need // n_run)
                q = max(q_min, q + 1)
            else:
                fixed = base + attn_cum[s - 1] + state_extra[s - 1]
                need = target - (fixed + phase_peak[s])
                q = q_min if need <= 0 else max(q_min, -(-need // n_run))
            t = q * B + s
            if t < best:
                best = t
        return best if best <= cap else None

    def _step_time_estimate(self) -> float:
        """
        Compute the step time for the next prefill iteration without mutating state.

        Uses the same allocation logic as `_engine_step` but tracks
        `prefilled` deltas locally so no request field is modified.
        """
        n_d = len(self.running)
        n_decode = min(n_d, self.M)
        budget = self.M - n_decode
        t2 = 0
        prefill_ctx = 0
        prefill_tokens = 0
        prefill_work = 0.0
        free = self.free_blocks()
        held_state: dict[int, int] = {}
        linear = self.kv.linear
        if linear is not None:
            for req in (*self.waiting, *self.running):
                held_state[id(req)] = linear.blocks_held(req)
        # Net reference-count change this replayed step has already applied to
        # each state block, keyed by block id. The twin does not mutate the
        # pool, so a snapshot shared by two holders would otherwise report
        # `ref_cnt == 1` to both prunes and its freeing would be credited twice.
        state_ref_delta: dict[int, int] = {}

        def _pruned(req: Request, start: int) -> list[KvBlock]:
            if linear is None or self.mamba_cache_mode != "align":
                return []
            return list(linear.prunable_blocks(req, start))

        def _freed(blocks: list[KvBlock]) -> int:
            return sum(
                1
                for b in blocks
                if b.ref_cnt + state_ref_delta.get(b.block_id, 0) == 1
            )

        # Replay the decode pass's block demand, so the gates below see the pool and the
        # blocked flag of this step rather than the previous one.
        decode_blocked = False
        if self._step_history is not None:
            scheduled = []
        for r in self.running[:n_decode]:
            p = r.prefilled
            grows = (p % self.block_size) == 0
            needed = self._boundary_cost() if grows else 0
            pruned = _pruned(r, p)
            freed = _freed(pruned)
            blocked = False
            if grows:
                if free + freed < needed:
                    blocked = True
                else:
                    free -= needed
                    free += freed
            else:
                free += freed
            if blocked:
                decode_blocked = True
                if self._step_history is not None:
                    continue
            else:
                for b in pruned:
                    state_ref_delta[b.block_id] = (
                        state_ref_delta.get(b.block_id, 0) - 1
                    )
            if self._step_history is not None:
                scheduled.append((r.rid, p, r.prompt_len, 1))
        effective: dict[int, int] = {}  # id(req) -> effective prefilled
        n_prefill_reqs = 0
        admitted_blocks = 0
        n_in_batch = self._n_in_batch()

        # List order is the queue policy, not an accident: `_preempt_one`
        # prepends its victim so the next step readmits it first, as vLLM's
        # `waiting.prepend_request` does. Re-sorting by dispatch time discarded
        # that, so an evicted request went to the back and the step evicted
        # another instead, walking the batch from newest to oldest.
        for req in list(self.waiting):
            if budget <= 0:
                break
            if req.prefilled == 0:
                # The same two gates `_engine_step` applies, in the same order.
                # Without them this priced a full 12800-token chunk the step
                # then refuses, reading 0.857 s against a real 0.055 s on a
                # blocked queue, and `advance_to` advanced its clock by that.
                if decode_blocked:
                    break
                if self.max_concurrency is not None and n_in_batch >= self.max_concurrency:
                    break
                # The peek sits above the gate: the real step charges the
                # sequence net of what the cache serves, so pricing it at full
                # length would refuse a step the real one takes.
                hit = self.kv.preview_hit(req)
                eff = hit.tokens
                effective[id(req)] = eff
                if self.running or admitted_blocks:
                    want = req.prompt_len + req.generated
                    # `free` rather than `self.free_blocks()`: the real step
                    # re-reads a pool its own allocations have drained, while
                    # nothing here writes, so the live value would still report
                    # the blocks earlier requests in this same loop consumed.
                    # The twin then admitted one request more than the step
                    # does, pricing 12800 tokens against a real 5452.
                    served = blocks_for(eff, self.block_size)
                    need_blocks = (
                        blocks_for(want, self.block_size)
                        - served
                        + self._state_peak()
                    )
                    if need_blocks > free - admitted_blocks:
                        break
                    admitted_blocks += need_blocks
                n_in_batch += 1
                # A hit costs blocks in the real step, where `_apply_prefix_hit`
                # allocates them. Peeking alone leaves the tally believing that
                # room is still free, and the twin then prices a chunk the step
                # cannot take: 12800 tokens against a real 1024 on a 5296-token
                # hit, which is 362% of the step.
                free -= blocks_for(eff, self.block_size) + (
                    1 if hit.state_block is not None else 0
                )
                if hit.state_block is not None:
                    held_state[id(req)] = 1
                    state_ref_delta[hit.state_block.block_id] = (
                        state_ref_delta.get(hit.state_block.block_id, 0) + 1
                    )
            eff = effective.get(id(req), req.prefilled)
            need = req.prompt_len + req.generated - eff
            if need <= 0:
                continue
            have = blocks_for(eff, self.block_size)
            pruned = _pruned(req, eff)
            state_freed = _freed(pruned)
            chunk = self._prefill_chunk(
                req, eff, budget, free, held_state.get(id(req), 0), state_freed
            )
            if chunk <= 0:
                break
            for b in pruned:
                state_ref_delta[b.block_id] = state_ref_delta.get(b.block_id, 0) - 1
            pre = held_state.get(id(req), 0)
            if linear is None:
                new_state = 0
            elif self.mamba_cache_mode == "none":
                post = 1
                new_state = post - pre
                held_state[id(req)] = post
            else:
                lo = blocks_for(eff, self.block_size)
                hi = blocks_for(eff + chunk, self.block_size)
                post = (1 if eff > 0 else 0) + (hi - lo)
                new_state = hi - lo
                held_state[id(req)] = post
            free -= (
                blocks_for(eff + chunk, self.block_size)
                - have
                + new_state
                - state_freed
            )
            effective[id(req)] = eff + chunk
            # Mirrors `_engine_step`: the chunk attends over the keys
            # already written for this request as well as its own.
            if self._step_history is not None:
                scheduled.append((req.rid, eff, req.ctx, chunk))
            extent = eff + chunk
            prefill_ctx += extent
            prefill_work += chunk * (eff + chunk / 2)
            prefill_tokens += chunk
            n_prefill_reqs += 1
            t2 += extent * extent
            budget -= chunk

        ctxsum = sum(r.ctx for r in self.running)
        n_tokens = n_decode + prefill_tokens
        if self._step_history is not None:
            return self._quote(scheduled)[0]
        return self.cost.step_time(
            n_tokens,
            t2,
            ctxsum,
            n_d + n_prefill_reqs,
            prefill_ctx,
            prefill_work,
            n_prefill_reqs,
        )

    def _iteration_event(self, version: int) -> EngineEvent:
        """Run one engine iteration and report what it did."""
        dt, newly = self._engine_step(version)
        self.t_local += dt
        if newly:
            done = self._retire(newly)
            # Retiring frees blocks, so a step that completes may no longer be
            # stuck. Ask again rather than assuming either way, and report both
            # outcomes: the kind the engine loop dispatches on is the
            # completion, but the eviction still happened.
            evicted = self._preempt_for_progress() if self._deadlocked() else []
            return EngineEvent(
                kind=EventKind.REQUEST_COMPLETE,
                instance_id=self.instance_id,
                t=self.t_local,
                completed=done,
                preempted=evicted,
            )
        if self._deadlocked():
            return EngineEvent(
                kind=EventKind.PREEMPT,
                instance_id=self.instance_id,
                t=self.t_local,
                preempted=self._preempt_for_progress(),
            )
        return EngineEvent(
            kind=EventKind.ITERATION_DONE,
            instance_id=self.instance_id,
            t=self.t_local,
        )

    def _align_decode_steps(self, req: Request, p0: int, k: int) -> list[tuple[int, int]]:
        """Steps where `req`'s blocks change under sequential decode.

        Returns `(step, start)` pairs, where `start` is `req.prefilled` before
        that step. Only a block crossing or a state snapshot prune touches the
        pool, so replaying just those steps matches the per-token loop without
        walking all `k`.
        """
        B = self.block_size
        linear = self.kv.linear
        if linear is not None:
            indices = linear.held_indices(req)
            threshold = linear.prune_threshold(p0)
        else:
            indices = ()
            threshold = max(0, blocks_for(p0, B) - 1)
        first_held = indices[0] if indices else blocks_for(p0, B)
        steps: set[int] = set()
        if first_held < threshold:
            steps.add(1)
        s = 1 + ((-p0) % B)
        while s <= k:
            steps.add(s)
            if s + 1 <= k:
                steps.add(s + 1)
            s += B
        return [(s, p0 + s - 1) for s in sorted(steps)]

    def _decode_segment(self, version: int, k: int) -> None:
        """Advance every running request by `k` decode tokens.

        Args:
            version: Weight version producing these tokens.
            k: Steps to advance. Must be a count the pool can satisfy for every
                running request: `_kv_exhaustion_steps` returns the first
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
                granted = self.kv.allocate(
                    r, n_tokens=k, hit=EMPTY_HIT, recorder=self._recorder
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
            for step, start in self._align_decode_steps(r, starts[id(r)], k)
        ]
        events.sort(key=lambda event: (event[0], event[1]))
        for _, _, r, start in events:
            r.prefilled = start
            granted = self.kv.allocate(
                r, n_tokens=1, hit=EMPTY_HIT, recorder=self._recorder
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
                granted = self.kv.allocate(
                    r, n_tokens=remaining, hit=EMPTY_HIT, recorder=self._recorder
                )
                assert granted is not None, (
                    f"KV pool refused {remaining} decode tokens for request {r.rid} "
                    f"(prefilled={r.prefilled}, free={self.free_blocks()}). The step "
                    f"count must be one the pool can satisfy for every request."
                )
            r.prefilled = p0 + k
            r.add_tokens(version, k)

    def _decode_segment_event(self, version: int) -> EngineEvent:
        """Advance one full decode segment (until completion or KV exhaustion) and return the event."""
        n_d, ctxsum = self._decode_batch()
        k_done, _ = advance.next_completion([r.remaining for r in self.running])
        k_kv = self._kv_exhaustion_steps()
        # `_kv_exhaustion_steps` reports the first step that *overflows*, so the
        # last step that fits is one fewer. The pool is authoritative, so the
        # segment has to stop short and preempt instead of advancing into overflow.
        kv_bound = k_kv is not None and k_kv <= k_done
        k = max(0, k_kv - 1) if kv_bound else k_done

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

        if kv_bound:
            return EngineEvent(
                kind=EventKind.PREEMPT,
                instance_id=self.instance_id,
                t=self.t_local,
                preempted=self._preempt_until_decodable(),
            )

        newly = [r for r in self.running if r.remaining <= 0]
        done = self._retire(newly)
        return EngineEvent(
            kind=EventKind.REQUEST_COMPLETE,
            instance_id=self.instance_id,
            t=self.t_local,
            completed=done,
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

        `_promote_ready` runs *before* the log opens, so its reclassification of
        fully-prefilled waiting requests into `running` is not recorded and an
        undo does not reverse it. That is safe because it is idempotent: after
        an undo the request is no longer in `waiting`, so running it again does
        nothing and the state matches either way.

        A non-empty queue takes the iteration path even when nothing in it can
        be admitted, which on an oversubscribed plateau is 99% of iterations.
        Collapsing those into a decode segment is sound for one instance and
        was measured so: identical completions and preemptions, `t_local`
        within 0.016%, 28x fewer events, and the whole aligned run 10x faster.

        It still moves the fleet. `REQUEST_COMPLETE` drives `_rollback_rollout_fleet_and_align`,
        which advances every *other* instance to that moment, so a coarser
        event grid relocates those points and the instances interleave
        differently. Span went +2.3% to +5.2% against the matched run, both
        before and after `_step_time_estimate` was corrected, so the estimate
        was not the cause. Event granularity is part of the multi-instance
        timing model here, not only a cost.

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
            self._promote_ready()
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
                    if self.waiting or self._step_history is not None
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
            self._promote_ready()
            if self.waiting or (self.running and self._step_history is not None):
                if steps >= max_steps:
                    return done, False
                steps += 1
                # Run the step even when it cannot finish before `t_limit`, and
                # let the clock overshoot. Snapping `t_local` to `t_limit`
                # instead would consume the interval without executing the work:
                # with a tool return every fraction of a second aligning the
                # fleet, a step longer than the gap would never run, and an
                # instance with a full waiting queue could idle for the whole
                # run while its own clock advanced. The clock moves by the
                # latency of the step that ran, which is the same `dt` the event
                # path charges, so one instance keeps one clock whichever path
                # advances it.
                if self._step_history is not None:
                    self._open_log()
                    try:
                        dt, newly = self._engine_step(version)
                    except Exception:
                        self.undo_last_event()
                        raise
                    self.commit_last_event()
                else:
                    dt, newly = self._engine_step(version)
                self.t_local += dt
                done.extend(self._retire(newly))
                if newly:
                    return done, False
                if self.t_local >= t_limit:
                    return done, True
                if self._deadlocked():
                    if not self._preempt_for_progress():
                        self.t_local = t_limit
                        return done, True
                continue

            if not self.running:
                self.t_local = t_limit
                return done, True

            n_d, ctxsum = self._decode_batch()
            k_done, _ = advance.next_completion([r.remaining for r in self.running])
            k_kv = self._kv_exhaustion_steps()
            # One short of the first overflowing step, as in `_decode_segment_event`:
            # the pool is authoritative, so the segment must not advance into a
            # block it was never granted.
            kv_bound = k_kv is not None and k_kv <= k_done
            k_int = max(0, k_kv - 1) if kv_bound else k_done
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

            if self.blocks_used() > self.kv_blocks:
                self._preempt_until_decodable()
                return done, False

            newly = [r for r in self.running if r.remaining <= 0]
            if newly:
                done.extend(self._retire(newly))
                return done, False
            if kv_bound and k >= k_int:
                self._preempt_until_decodable()
                return done, False
            if k == 0:
                self.t_local = t_limit
                return done, True
        return done, True

    def _deadlocked(self) -> bool:
        """Whether the pool is too full for the batch to make progress.

        A request sitting exactly on a block boundary needs `_boundary_cost`
        blocks for its next token: one attention block, plus a state block in
        align mode. One mid-block does not. So with less than a full boundary
        cost free, the boundary-sitting requests are stalled.

        The test is whether the pool actually refused a decode token, not
        whether some request *could* need one. Asking the latter makes a full
        pool look deadlocked whenever any resident sits on a block boundary,
        causing false-positive preemptions and oscillation.

        `_decode_running_once` already reports the real answer, since it is the
        code that asks the pool for those blocks.
        """
        if not self.running or self.free_blocks() >= self._boundary_cost():
            return False
        prefill_blocked = any(
            r.prompt_len + r.generated - r.prefilled > 0 for r in self.waiting
        )
        # A full pool with nothing waiting is still stalled if every running
        # request needs a block it cannot get. Preemption is the only way out.
        return self._last_decode_blocked and (prefill_blocked or len(self.running) > 1)

    def _preempt_for_progress(self) -> list[Request]:
        return self._preempt_until_decodable()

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

    def _pick_victim(self, victims: list[Request]) -> Request:
        """Return the request to evict, newest-dispatched unless told otherwise.

        vLLM evicts in reverse arrival order, which the default reproduces. It
        is arbitrary with respect to a deadline, though: the newest arrival may
        be the one most likely to finish in time. `eviction` lets a strategy
        that can price a trajectory decide instead.
        """
        if self.eviction is not None:
            chosen = self.eviction.select(victims, self.t_local)
            if chosen is not None:
                return chosen
        return max(victims, key=lambda r: (r.dispatch_time, r.rid))

    def _preempt_one(self, victim: Request | None = None) -> Request | None:
        if not self.running:
            return None
        if victim is None:
            victim = self.running[-1]
        self.running.remove(victim)
        victim.status = ReqStatus.PREEMPTED
        victim.num_preemptions += 1
        victim.reprefill_tokens += victim.ctx
        self.kv.free(victim, recorder=self._recorder)
        victim.prefilled = 0
        self.waiting.insert(0, victim)
        self.n_preemptions += 1
        return victim

    def _preempt_until_decodable(self) -> list[Request]:
        """Evict until the resident batch can fund its next decode token.

        vLLM preempts inside `allocate_slots`'s retry loop, so one scheduler
        step evicts as many requests as the allocation needs rather than one
        (`v1/core/sched/scheduler.py`, the `while True` around `allocate_slots`).
        The headroom asked for is the boundary cost per resident sitting on a
        block boundary, which is what the next decode step consumes.

        Returns:
            The requests evicted, in eviction order.
        """
        evicted: list[Request] = []
        while self.running:
            needed = sum(
                self._boundary_cost()
                if (r.prefilled % self.block_size) == 0
                else 0
                for r in self.running
            )
            if self.free_blocks() >= needed:
                break
            # The oldest request is never a victim: it is the one guaranteed to
            # finish and release, so evicting it is how a pool-bound instance
            # livelocks.
            oldest = min(
                self.running + self.waiting, key=lambda r: (r.dispatch_time, r.rid)
            )
            victims = [r for r in self.running if r is not oldest]
            if not victims:
                break
            victim = self._preempt_one(self._pick_victim(victims))
            if victim is None:
                break
            evicted.append(victim)
        return evicted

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
        self.waiting = aborted[:] if requeue else []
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
                self.waiting.remove(r)
            else:
                continue
            self._release(r, keep_tokens=keep_tokens)
            if keep_tokens:
                r.status = ReqStatus.WAITING
                if requeue:
                    self.waiting.append(r)
            canceled.append(r)
        return canceled
