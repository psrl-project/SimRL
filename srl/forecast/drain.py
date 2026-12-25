"""Forecast of when every request on one rollout instance finishes.

The forecast replays what `PythonRolloutInstance` does, without running it. With nothing queued the engine
advances whole decode segments, so the replay prices each one with the same
`RolloutCostModel.decode_segment_time` call and matches the engine to rounding error. With a queue
the engine iterates, so the replay does too: a decode pass over the running batch, then first-come
prefill chunks out of the remaining token budget.

KV is an upper bound. A prompt shared by siblings is charged once per sibling, while its prefill is
still skipped on a prefix hit. Preemption is not modelled: the forecast reports the peak block usage
it would need and flags `kv_overflow` when that exceeds the pool, after which the finish times are
void.

An `Interrupt` layers a scheduled weight publish onto the replay: every resident is aborted at its
`time`, the instance idles until `time + resume_delay`, and the aborted set is re-prefilled from
there, exactly like a prefill backlog.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..component.rollout.engine import blocks_for
from .snapshot import Arrival, InstanceState, Interrupt

# Decode-only iterations are priced every this many steps and interpolated between.
_SAMPLE_STRIDE = 16


@dataclass(frozen=True, slots=True)
class DrainResult:
    """What a forecast says about one instance."""

    finish_times: dict[int, float]
    """Absolute simulated completion time of every resident and arrival, `inf` if it never completes."""
    peak_blocks: int
    kv_overflow: bool
    """Whether the pool would have been exceeded, in which case the engine preempts and the times are void."""
    reprefill_tokens: tuple[int, ...] = ()
    """Tokens re-prefilled by each `Interrupt`, in ascending time order. 0 for one the replay never reached."""


class InstanceForecast:
    """The drain of one instance, with arrivals and interrupts layered on without touching the state."""

    def __init__(
        self,
        state: InstanceState,
        arrivals: Sequence[Arrival] = (),
        interrupts: Sequence[Interrupt] = (),
    ) -> None:
        self._state = state
        self._arrivals = tuple(arrivals)
        self._interrupts = tuple(interrupts)
        self._baseline: DrainResult | None = None

    @property
    def state(self) -> InstanceState:
        return self._state

    @property
    def arrivals(self) -> tuple[Arrival, ...]:
        return self._arrivals

    @property
    def interrupts(self) -> tuple[Interrupt, ...]:
        return self._interrupts

    def with_arrival(self, arrival: Arrival) -> InstanceForecast:
        """Return the forecast in which `arrival` also reaches the instance."""
        return InstanceForecast(self._state, (*self._arrivals, arrival), self._interrupts)

    def with_interrupt(self, interrupt: Interrupt) -> InstanceForecast:
        """Return the forecast in which `interrupt` also publishes against the instance."""
        return InstanceForecast(self._state, self._arrivals, (*self._interrupts, interrupt))

    def finish_times(
        self,
        arrivals: Sequence[Arrival] = (),
        interrupts: Sequence[Interrupt] = (),
    ) -> DrainResult:
        """
        Forecast every completion, treating `arrivals` and `interrupts` as extra inputs.

        Args:
            arrivals (Sequence[Arrival]): Requests that reach the instance at their `arrive_time`,
                on top of the ones this forecast already carries. One dated before the
                instance's `now` is queued at `now`.
            interrupts (Sequence[Interrupt]): Weight publishes to replay on top of the ones this
                forecast already carries.
        """
        if not arrivals and not interrupts:
            if self._baseline is None:
                self._baseline = _replay(self._state, self._arrivals, self._interrupts)
            return self._baseline
        return _replay(self._state, (*self._arrivals, *arrivals), (*self._interrupts, *interrupts))


def _replay(
    state: InstanceState,
    arrivals: tuple[Arrival, ...],
    interrupts: tuple[Interrupt, ...] = (),
) -> DrainResult:
    keys = [r.key for r in (*state.waiting, *state.running)] + [a.key for a in arrivals]
    if len(set(keys)) != len(keys):
        raise ValueError("Resident and arrival keys must be unique.")
    return _Drain(state, arrivals, interrupts).run()


class _Queued:
    """A request waiting for prefill, advanced in place as chunks are scheduled."""

    __slots__ = ("key", "ctx", "prefilled", "remaining", "prompt_key", "prompt_len")

    def __init__(self, key: int, ctx: int, prefilled: int, remaining: int, prompt_key: int | None, prompt_len: int):
        self.key = key
        self.ctx = ctx
        self.prefilled = prefilled
        self.remaining = remaining
        self.prompt_key = prompt_key
        self.prompt_len = prompt_len


class _Drain:
    """One replay of the engine over an `InstanceState`, used once."""

    def __init__(
        self,
        state: InstanceState,
        arrivals: tuple[Arrival, ...],
        interrupts: tuple[Interrupt, ...] = (),
    ) -> None:
        self.state = state
        self.cost = state.cost
        self.block = state.block_size
        self.t = state.now
        by_remaining = sorted(state.running, key=lambda r: r.remaining)
        # The running batch, ordered by remaining tokens so that completions are a prefix.
        self.keys = [r.key for r in by_remaining]
        self.ctx = np.array([r.ctx for r in by_remaining], dtype=np.int64)
        self.rem = np.array([r.remaining for r in by_remaining], dtype=np.int64)
        # Carried only so an interrupt can turn a running request back into a `_Queued` one
        # without losing the prompt identity its prefix-cache hit depends on.
        self.prompt_key = [r.prompt_key for r in by_remaining]
        self.prompt_len = [r.prompt_len for r in by_remaining]
        self.waiting = [
            _Queued(r.key, r.ctx, r.prefilled, r.remaining, r.prompt_key, r.prompt_len) for r in state.waiting
        ]
        self.pending = sorted(arrivals, key=lambda a: a.arrive_time)
        self.n_arrived = 0
        # Shared prompt tokens whose KV is cached, by prompt identity.
        self.cached: dict[int, int] = {}
        for r in state.running:
            self._note_cached(r.prompt_key, r.prompt_len, r.prompt_len)
        for r in state.waiting:
            self._note_cached(r.prompt_key, r.prompt_len, r.prefilled if r.prefilled else r.hit)
        self.used = state.used_blocks
        self.peak = self.used
        self.finish: dict[int, float] = {}
        self.all_keys = [*(r.key for r in state.waiting), *self.keys, *(a.key for a in arrivals)]
        self.interrupts = sorted(interrupts, key=lambda ix: ix.time)
        self.n_interrupt = 0
        self.resume_at: float | None = None
        """Set while an interrupt's weight load is in flight. The instance admits nothing until it."""
        self._pending_abort: list[_Queued] = []
        self.reprefill_tokens: list[int] = []

    def run(self) -> DrainResult:
        stuck = False
        while True:
            if self.resume_at is not None:
                # The engine's clock only moves forward, and a straddling step may
                # already have carried it past `time + resume_delay`, so resume at
                # the later of the two.
                self.t = max(self.t, self.resume_at)
                self._resume()
                continue
            if self._interrupt_due():
                # Admissions at or before the publish belong to the state it
                # aborts. One dated inside the straddling iteration arrives
                # after the publish and must wait for the resume.
                self._admit_due(until=self.interrupts[self.n_interrupt].time)
                self._apply_interrupt()
                continue
            self._admit_due()
            if not self.keys and not self.waiting:
                wake = self._next_wake()
                if wake is None:
                    break
                self.t = wake
                continue
            if not self._run_phase(self._next_cut()):
                stuck = True
                break
        finish = {key: self.finish.get(key, math.inf) for key in self.all_keys}
        reprefill = tuple(self.reprefill_tokens) + (0,) * (len(self.interrupts) - len(self.reprefill_tokens))
        return DrainResult(finish, self.peak, stuck or self.peak > self.state.kv_blocks, reprefill)

    def _run_phase(self, cut: float) -> bool:
        if self.waiting:
            return self._iterate(cut)
        self._decode_phase(cut)
        return True

    def _next_arrival(self) -> float:
        return self.pending[self.n_arrived].arrive_time if self.n_arrived < len(self.pending) else math.inf

    def _next_interrupt(self) -> float:
        return self.interrupts[self.n_interrupt].time if self.n_interrupt < len(self.interrupts) else math.inf

    def _interrupt_due(self) -> bool:
        return self.n_interrupt < len(self.interrupts) and self.t >= self.interrupts[self.n_interrupt].time

    def _next_cut(self) -> float:
        return min(self._next_arrival(), self._next_interrupt())

    def _next_wake(self) -> float | None:
        candidates = [t for t in (self._next_arrival(), self._next_interrupt()) if math.isfinite(t)]
        return min(candidates) if candidates else None

    def _apply_interrupt(self) -> None:
        """Abort every resident for the publish at the interrupt's own time, then idle until it resumes."""
        ix = self.interrupts[self.n_interrupt]
        self.n_interrupt += 1
        running = [
            _Queued(key, int(ctx), 0, int(rem), pkey, plen)
            for key, ctx, rem, pkey, plen in zip(
                self.keys, self.ctx.tolist(), self.rem.tolist(), self.prompt_key, self.prompt_len
            )
        ]
        for w in self.waiting:
            w.prefilled = 0
        # Router dispatch re-places this version layer in `rid` order (`SortKey.SMALL_ID`), not the
        # engine's own running-then-waiting order.
        aborted = sorted((*running, *self.waiting), key=lambda w: w.key)
        self.reprefill_tokens.append(sum(w.ctx for w in aborted))
        self._pending_abort = aborted
        self.keys = []
        self.ctx = np.zeros(0, dtype=np.int64)
        self.rem = np.zeros(0, dtype=np.int64)
        self.prompt_key = []
        self.prompt_len = []
        self.waiting = []
        self.used = 0
        self.cached = {}
        self.resume_at = ix.time + ix.resume_delay

    def _resume(self) -> None:
        """Queue the aborted set and whatever arrived during the dead window, aborted set first."""
        self.resume_at = None
        self._admit_due()
        self.waiting = [*self._pending_abort, *self.waiting]
        self._pending_abort = []

    def _note_cached(
        self,
        prompt_key: int | None,
        prompt_len: int,
        computed: int,
        into: dict[int, int] | None = None,
    ) -> None:
        """Record that the first `computed` tokens of a prompt are cached, in whole blocks."""
        if prompt_key is None:
            return
        tokens = min(computed, prompt_len) // self.block * self.block
        target = self.cached if into is None else into
        if tokens > target.get(prompt_key, 0):
            target[prompt_key] = tokens

    def _admit_due(self, until: float | None = None) -> None:
        limit = self.t if until is None else min(self.t, until)
        while self.n_arrived < len(self.pending) and self.pending[self.n_arrived].arrive_time <= limit:
            a = self.pending[self.n_arrived]
            self.waiting.append(_Queued(a.key, a.ctx, 0, a.remaining, a.prompt_key, a.prompt_len))
            self.n_arrived += 1

    def _join(self, entries: list[_Queued]) -> None:
        keys = self.keys + [e.key for e in entries]
        ctx = np.concatenate((self.ctx, np.array([e.ctx for e in entries], dtype=np.int64)))
        rem = np.concatenate((self.rem, np.array([e.remaining for e in entries], dtype=np.int64)))
        prompt_key = self.prompt_key + [e.prompt_key for e in entries]
        prompt_len = self.prompt_len + [e.prompt_len for e in entries]
        order = np.argsort(rem, kind="stable")
        self.keys = [keys[i] for i in order]
        self.ctx = ctx[order]
        self.rem = rem[order]
        self.prompt_key = [prompt_key[i] for i in order]
        self.prompt_len = [prompt_len[i] for i in order]

    def _blocks(self, tokens: np.ndarray) -> int:
        b = self.block
        return int(((tokens + (b - 1)) // b).sum())

    def _advance_batch(self, k: int) -> None:
        """Give every running request `k` more tokens and charge the blocks they cross into."""
        grown = self.ctx + k
        self.used += self._blocks(grown) - self._blocks(self.ctx)
        self.peak = max(self.peak, self.used)
        self.ctx = grown
        self.rem = self.rem - k

    def _retire_done(self) -> None:
        """Complete the running requests with nothing left to generate, at the current time."""
        m = int(np.searchsorted(self.rem, 0, side="right"))
        if not m:
            return
        for key in self.keys[:m]:
            self.finish[key] = self.t
        self.used -= self._blocks(self.ctx[:m])
        self.keys = self.keys[m:]
        self.ctx = self.ctx[m:]
        self.rem = self.rem[m:]
        self.prompt_key = self.prompt_key[m:]
        self.prompt_len = self.prompt_len[m:]

    def _decode_phase(self, cut: float) -> None:
        """Run closed-form decode segments until the batch drains or a segment passes `cut`."""
        assert self.t < cut, (
            "The decode phase must start behind its cut, because every event at or "
            "before the clock is consumed before the next phase."
        )
        n = len(self.keys)
        ctx0 = self.ctx
        rems = self.rem.tolist()
        suffix = np.concatenate((np.cumsum(ctx0[::-1])[::-1], [0])).tolist()
        used_other = self.used - self._blocks(ctx0)
        cost = self.cost
        t = self.t
        first_alive: list[int] = []
        advanced: list[int] = []
        i = 0
        adv = 0
        while i < n and t < cut:
            n_d = n - i
            ctxsum = suffix[i] + n_d * adv
            r = rems[i]
            dt = cost.decode_segment_time(n_d, ctxsum, r - adv)
            budget = cut - t
            if dt > budget:
                # `advance_to` runs the step that straddles the cut and lets the
                # clock overshoot it. `decode_steps_within` counts only the whole
                # steps that finish by the cut, so add the straddling one.
                k = cost.decode_steps_within(n_d, ctxsum, budget) + 1
                adv += k
                t += cost.decode_segment_time(n_d, ctxsum, k)
                first_alive.append(i)
                advanced.append(adv)
                if adv >= r:
                    j = i + 1
                    while j < n and rems[j] == r:
                        j += 1
                    for index in range(i, j):
                        self.finish[self.keys[index]] = t
                    i = j
                break
            t += dt
            adv = r
            first_alive.append(i)
            advanced.append(adv)
            j = i + 1
            while j < n and rems[j] == r:
                j += 1
            for index in range(i, j):
                self.finish[self.keys[index]] = t
            i = j
        # Blocks held at the end of each segment, before its completions leave.
        b = self.block
        tokens = ctx0[None, :] + np.array(advanced, dtype=np.int64)[:, None]
        alive = np.arange(n)[None, :] >= np.array(first_alive, dtype=np.int64)[:, None]
        held = np.where(alive, (tokens + (b - 1)) // b, 0).sum(axis=1)
        self.peak = max(self.peak, used_other + int(held.max()))
        self.ctx = ctx0[i:] + adv
        self.rem = self.rem[i:] - adv
        self.keys = self.keys[i:]
        self.prompt_key = self.prompt_key[i:]
        self.prompt_len = self.prompt_len[i:]
        self.used = used_other + self._blocks(self.ctx)
        self.t = t

    def _iterate(self, cut: float) -> bool:
        """Run one engine iteration while a queue exists. Returns False when the instance cannot progress."""
        st = self.state
        b = self.block
        n_d = len(self.keys)
        if n_d > st.token_budget:
            raise ValueError("The running batch outgrew the token budget, which is not modelled.")
        budget = st.token_budget - n_d
        grow = int(np.count_nonzero(self.ctx % b == 0)) if n_d else 0
        free_after_decode = st.kv_blocks - self.used - grow
        free = free_after_decode
        in_batch = n_d + sum(1 for w in self.waiting if w.prefilled > 0)
        # Each entry is `(request, tokens computed once any prefix hit applies, chunk)`.
        plan: list[tuple[_Queued, int, int]] = []
        joiners: list[_Queued] = []
        overlay: dict[int, int] = {}
        n_chunks = prefill_ctx = t2 = tokens = 0
        prefill_work = 0.0
        for w in self.waiting:
            if budget <= 0:
                break
            fresh = w.prefilled == 0
            start = w.prefilled
            if fresh:
                if st.max_concurrency is not None and in_batch >= st.max_concurrency:
                    break
                start = self._prefix_hit(w, overlay)
            have = blocks_for(w.prefilled, b)
            chunk = min(w.ctx - start, budget)
            if st.chunk_cap:
                chunk = min(chunk, st.chunk_cap)
            # The engine asks the pool for the whole chunk or for nothing:
            # `allocate_slots` refuses rather than handing back a smaller one.
            if chunk <= 0 or blocks_for(start + chunk, b) - have > max(0, free):
                if not fresh:
                    # An admitted request is prefilled from the engine's running
                    # loop, where a refused allocation preempts it on the spot.
                    # Preemption is not modelled, so the replay stops here.
                    return False
                break
            # The engine's waiting loop reserves the whole remaining context, not
            # just this chunk (`full_sequence_must_fit`), so admission waits.
            if fresh and blocks_for(w.ctx, b) - have > max(0, free):
                break
            if fresh:
                in_batch += 1
            free -= blocks_for(start + chunk, b) - have
            extent = start + chunk
            prefill_ctx += extent
            t2 += extent * extent
            prefill_work += chunk * (start + chunk / 2)
            tokens += chunk
            n_chunks += 1
            budget -= chunk
            plan.append((w, start, chunk))
            self._note_cached(w.prompt_key, w.prompt_len, extent, into=overlay)
            if extent >= w.ctx:
                joiners.append(w)
        changed = any(start != w.prefilled or chunk for w, start, chunk in plan)
        if not changed:
            return self._blocked_stretch(cut)
        ctxsum = int(self.ctx.sum()) + n_d
        dt = self.cost.step_time(
            n_d + tokens, t2, ctxsum, n_d + n_chunks, prefill_ctx, prefill_work, n_chunks
        )
        # The engine runs an iteration whenever its clock is behind the cut, even
        # one that ends past it, so the clock overshoots rather than stopping at it.
        self.t += dt
        if n_d:
            self._advance_batch(1)
        self.used += free_after_decode - free
        self.peak = max(self.peak, self.used)
        for w, start, chunk in plan:
            w.prefilled = start + chunk
        for key, cached in overlay.items():
            if cached > self.cached.get(key, 0):
                self.cached[key] = cached
        self._retire_done()
        if joiners:
            joined = {id(w) for w in joiners}
            self.waiting = [w for w in self.waiting if id(w) not in joined]
            self._join(joiners)
        return True

    def _prefix_hit(self, w: _Queued, overlay: dict[int, int]) -> int:
        """Tokens of `w` the prefix cache covers when it is admitted, whole blocks only."""
        if w.prompt_key is None:
            return 0
        hit = max(self.cached.get(w.prompt_key, 0), overlay.get(w.prompt_key, 0))
        # A full hit hands the last block back, so that one token is still computed.
        if hit and hit >= w.ctx:
            hit -= self.block
        return hit

    def _blocked_stretch(self, cut: float) -> bool:
        """Advance iterations in which the queue gets nothing, to the next completion or the one that passes `cut`."""
        n_d = len(self.keys)
        if not n_d:
            return False
        k_done = int(self.rem[0])
        # The engine prices an iteration at the context after its own decode pass.
        first = int(self.ctx.sum()) + n_d
        elapsed = np.cumsum(self._iteration_costs(n_d, first, k_done))
        budget = cut - self.t
        if elapsed[-1] <= budget:
            self.t += float(elapsed[-1])
            self._advance_batch(k_done)
            self._retire_done()
            return True
        # Steps finishing before the cut, then the one that straddles it.
        # `advance_to` runs that straddling iteration and lets the clock overshoot.
        steps = int(np.searchsorted(elapsed, budget, side="left")) + 1
        self._advance_batch(steps)
        self.t += float(elapsed[steps - 1])
        self._retire_done()
        return True

    def _iteration_costs(self, n_d: int, first: int, k: int) -> np.ndarray:
        """
        Price each of `k` decode-only iterations, sampling every `_SAMPLE_STRIDE` steps and interpolating.

        The engine takes these one step at a time, so a closed-form segment would not match it.
        """
        nodes = list(range(k)) if k <= _SAMPLE_STRIDE else list(range(0, k, _SAMPLE_STRIDE))
        if nodes[-1] != k - 1:
            nodes.append(k - 1)
        step_time = self.cost.step_time
        values = [step_time(n_d, 0, first + n_d * i, n_d, 0) for i in nodes]
        return np.interp(np.arange(k), nodes, values)
