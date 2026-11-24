"""The agent proxy: the one component that owns every trajectory currently
parked for a simulated tool call, and the session router for a pluggable
hang/continue policy on top of that.

Shaped like a `RolloutInstance` on purpose: an instance manages a set of
running/waiting requests but contributes at most one speculative event to the
engine's shared queue at a time; `AgentProxy` manages a set of pending
trajectories and contributes at most one speculative event the same way. A
turn parking is a dispatch to this component, exactly as placing a request
onto an instance is a dispatch to that one -- which is what lets the engine
loop's existing "something was dispatched, reseed" rule cover trajectories
parking for free, with no separate mechanism.

See `component/base.py` for the contract it shares with the other two. See
`component/agent/session/base.py` for the hang/continue decision surface and
its vocabulary, named after PSRL's own session router rather than
ThunderAgent's upstream names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

from ..base import Component, QueueEntry
from ..rollout.engine import ComponentKind, Request
from .session.base import SESSION_HUNG, SESSION_RUNNING, STATUS_ENV, SessionInfo, SessionScheduler
from .session.passthrough import PassthroughScheduler
from .trajectory import Trajectory, remaining_generation


class AgentEventKind(Enum):
    """What an `AgentProxy` event is, distinct from a `RolloutInstance`'s.

    Internal to this module: neither value crosses into the C++ engine, since
    `AgentProxy` has no C++ counterpart, so no agreement with
    `engine_cpp/include/engine/instance.h` is at stake here the way it is for
    `ComponentKind`.
    """

    TOOL_RETURN = "tool_return"
    SESSION_TICK = "session_tick"


@dataclass
class AgentEvent:
    """The one thing `AgentProxy` currently expects to happen next: either a
    pending tool call firing, or its next scheduler tick."""

    t: float
    tid: int = -1
    """The trajectory whose call fired. -1 for a `SESSION_TICK`, which names
    no trajectory."""
    kind: AgentEventKind = AgentEventKind.TOOL_RETURN


@dataclass
class HangResult:
    """What `apply_hang` did with each session id it was given."""

    hung: list[int] = field(default_factory=list)
    deferred: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)


@dataclass
class SessionState:
    """PSRL's own session record, minus the fields a running `Simulator`
    already tracks elsewhere (`instance_id` lives on the `Request`)."""

    hang_state: str = SESSION_RUNNING
    marked_for_hang: bool = False
    total_tokens: int = 0
    """High-water mark of `prompt_len + generated`, not a running sum."""


class AgentProxy(Component):
    """The single agent-layer participant in the engine's shared event queue.

    `speculate` is pure computation (scan `pending` and the next tick, return
    the earliest) with no side effects, so unlike a `RolloutInstance` there is
    no undo log: `rollback` just forgets the speculative pointer. Its answer
    still goes stale the same way an instance's does, which is why it is a
    speculation at all.

    There is deliberately no `advance_to`. Every pending call stores an
    absolute `fire_time`, computed from the global clock when the turn parked,
    and a scheduled tick is likewise an absolute instant, so nothing here
    accumulates with time and there is no clock to fast-forward. Aligning the
    fleet to a common instant is a rollout-instance operation, and this
    component takes no part in it.
    """

    kind: ClassVar[ComponentKind] = ComponentKind.AGENT_PROXY

    def __init__(self, scheduler: SessionScheduler | None = None) -> None:
        self.cid = 0
        self.pending: dict[int, Trajectory] = {}
        """Parked, waiting for its tool call to return. PSRL's env-status,
        not-yet-hung sessions."""
        self.held_request: Request | None = None
        """The request the last `commit` diverted to `hung`, None when it returned the request to the caller.
        The caller needs it to say when a session was held back, and `commit` has no second return value."""
        self.hung: dict[int, Trajectory] = {}
        """Parked, its tool call already returned, withheld from the router by
        the scheduler. PSRL's env-status, hung sessions."""
        self.sessions: dict[int, SessionState] = {}
        self.scheduler: SessionScheduler = scheduler if scheduler is not None else PassthroughScheduler()
        self._next_tick: float | None = None
        self._last_advanced: Trajectory | None = None
        self._last_kind: AgentEventKind | None = None

    def register_session(self, rid: int) -> None:
        """Start tracking `rid` as a session, before it ever parks.

        A scheduler's `_hang_order` can only mark a trajectory still resident
        on an instance (PSRL's generate status) if this component already has
        a `SessionState` for it, since `pending`/`hung` hold only parked
        trajectories. `Simulator._stage_group` calls this once per agentic
        trajectory as it builds it. Idempotent, so re-staging a repeating
        workload's rid is harmless.
        """
        self.sessions.setdefault(rid, SessionState())

    def end_session(self, rid: int) -> None:
        """A trajectory really finished, no tool round left: forget it.

        PSRL's `/programs/release`. Distinct from `discard`, which is a write-
        off, because a real completion left nothing in `pending` or `hung` to
        clean up.
        """
        self.sessions.pop(rid, None)

    def accept(self, traj: Trajectory) -> None:
        """Take over a trajectory whose tool call has already been started.

        Unconditional: whether a turn ending is a handoff or a real completion
        is `Trajectory.has_next_turn`'s question, and the caller has already
        asked it. This component's job starts once the call exists.

        Applies a deferred hang here, not at `commit`. A session marked for
        hang while one of its turns was generating could not be hung
        immediately, since nothing here aborts a turn in flight by default
        (`ThunderAgentScheduler.hang_generate_mode`). The turn finishing and
        parking is the first moment it can take effect, PSRL's own `finally`-
        block conversion.
        """
        assert traj.tool_wait is not None, (
            "accept() before begin_tool_call() -- there is no call to wait for, and "
            "`speculate` would fail on the missing fire_time rather than here"
        )
        state = self.sessions.setdefault(traj.tid, SessionState())
        state.total_tokens = max(state.total_tokens, traj.request.prompt_len + traj.request.generated)
        if state.marked_for_hang:
            state.marked_for_hang = False
            state.hang_state = SESSION_HUNG
        self.pending[traj.tid] = traj

    def discard(self, rid: int) -> None:
        """This rid was written off: stop waiting for its tool call, and stop
        tracking it as a session.

        Without the first half the call would still fire and `commit` would
        hand its request back to the router, which would place it and
        generate tokens for a response the rest of the simulator has already
        dropped. Without the second half a scheduler could still be asked to
        hang or continue a session nothing owns any more.

        Clears the outstanding speculation too when it was this trajectory's.
        Nothing would commit that dangling pointer today -- the next reseed
        re-derives it -- but it is a reference to an object this component no
        longer owns.
        """
        removed = self.pending.pop(rid, None) or self.hung.pop(rid, None)
        self.sessions.pop(rid, None)
        if removed is not None and self._last_advanced is removed:
            self._last_advanced = None
            self._last_kind = None

    @property
    def has_speculation(self) -> bool:
        """Whether a pending event has been handed to the queue and not yet
        decided. Nothing was mutated to produce it, so taking it back is just
        dropping the pointer."""
        return self._last_kind is not None

    def arm_tick(self, t: float) -> None:
        """Schedule the scheduler's next tick at absolute time `t`.

        `Simulator` calls this once at construction, when the configured
        interval is positive, and again after every tick fires. None leaves
        the scheduler never ticking, which is what `PassthroughScheduler`
        (interval 0) uses, keeping this component's behaviour exactly what it
        was before this existed.
        """
        self._next_tick = t

    def held_session_infos(self, instance_id: int | None = None) -> list[SessionInfo]:
        """Every session this component itself holds, parked or hung.

        Env status always: both containers hold only trajectories whose turn
        has already ended. `Simulator` adds the generate-status sessions still
        resident on an instance, which this component cannot see.

        `tool_returned` is what distinguishes the two containers: a `pending`
        session is still waiting for its tool and cannot be continued yet; a
        `hung` session's tool has returned and it is ready to run.

        `instance_id` narrows the answer to the sessions that would return to
        one instance, which is what a decision about that instance alone needs;
        the simulator's return gate asks that way at every tool return, too
        often to afford a whole-fleet pass.
        """
        infos = []
        for rid, traj in self.pending.items():
            if instance_id is not None and traj.request.instance_id != instance_id:
                continue
            infos.append(self.session_info(rid, traj, tool_returned=False))
        for rid, traj in self.hung.items():
            if instance_id is not None and traj.request.instance_id != instance_id:
                continue
            infos.append(self.session_info(rid, traj, tool_returned=True))
        return infos

    def session_info(self, rid: int, traj: Trajectory, *, tool_returned: bool) -> SessionInfo:
        """One env-status `SessionInfo`, with the shadow resolved by container.

        `remaining_gen` comes from two different places, and only one of them is
        on the request. A trajectory whose tool has returned has already run
        `Trajectory.resume()`, which folded the tool output into `generated` and
        the next turn's budget into `target_len`, so the subtraction is the next
        turn's generation. One still waiting for its tool has not been resumed,
        so its `target_len` still describes the turn that just ended and its plan
        for the next one lives on `tool_wait`.
        """
        state = self.sessions[rid]
        remaining_gen = (
            remaining_generation(traj.request)
            if tool_returned
            else traj.tool_wait.next_gen_len
        )
        return SessionInfo(
            session_id=rid,
            instance_id=traj.request.instance_id,
            status=STATUS_ENV,
            hang_state=state.hang_state,
            total_tokens=state.total_tokens,
            tool_returned=tool_returned,
            has_run=True,
            remaining_gen=remaining_gen,
        )

    def apply_hang(self, sids: list[int]) -> HangResult:
        """PSRL's `/control/hang`.

        A session currently parked in `pending` (its call has not fired yet)
        hangs immediately: `hang_state` flips now, and `commit` diverts it to
        `hung` when the call fires. A session not in `pending` or `hung` is
        still generating a turn, so it can only be marked: `accept` converts
        the mark once that turn ends and parks.
        """
        result = HangResult()
        for sid in sids:
            if sid in self.hung:
                result.hung.append(sid)
                continue
            state = self.sessions.get(sid)
            if state is None:
                result.missing.append(sid)
                continue
            if state.hang_state == SESSION_HUNG:
                result.hung.append(sid)
                continue
            if sid in self.pending:
                state.hang_state = SESSION_HUNG
                result.hung.append(sid)
            else:
                state.marked_for_hang = True
                result.deferred.append(sid)
        return result

    def apply_continue(self, pairs: list[tuple[int, int]]) -> list[Request]:
        """PSRL's `/control/continue`. Moves each named session out of `hung`
        and returns its already-resumed `Request`, routing it is the caller's
        job. Redirects `instance_id` to the chosen target, which is how a
        scheduler's `global` continue (PSRL's `continue_scope`) overrides the
        router's trajectory-sticky pin rather than fighting it.
        """
        resumed = []
        for sid, instance_id in pairs:
            traj = self.hung.pop(sid, None)
            if traj is None:
                continue
            self.sessions[sid].hang_state = SESSION_RUNNING
            traj.request.instance_id = instance_id
            resumed.append(traj.request)
        return resumed

    def speculate(self, version: int, bound: QueueEntry | None = None) -> AgentEvent | None:
        """The earliest of the earliest-firing pending call and the next
        scheduler tick, or None if neither is outstanding.

        Both arguments are ignored: neither a tool call nor a tick generates
        tokens, and each is one instant rather than a run that could be cut
        short.

        Idempotent while `pending` and the armed tick are unchanged, since
        every time here is an absolute instant: re-asking returns the same
        answer. A caller that has just changed either must `rollback` first,
        so that the answer it gets is the new one rather than a reaffirmation
        of the old (`Simulator._refresh_agent_proxy_entry`).

        A tool return sorts ahead of a tick due at the same instant: it is
        checked first and `min` keeps the first minimum on a tie.
        """
        candidates: list[tuple[float, AgentEventKind, Trajectory | None]] = []
        if self.pending:
            traj = min(self.pending.values(), key=lambda t: t.tool_wait.fire_time)
            candidates.append((traj.tool_wait.fire_time, AgentEventKind.TOOL_RETURN, traj))
        if self._next_tick is not None:
            candidates.append((self._next_tick, AgentEventKind.SESSION_TICK, None))
        if not candidates:
            self._last_advanced = None
            self._last_kind = None
            return None
        t, kind, traj = min(candidates, key=lambda c: c[0])
        self._last_advanced = traj
        self._last_kind = kind
        return AgentEvent(t=t, tid=traj.tid if traj is not None else -1, kind=kind)

    def commit(self) -> Request | None:
        """The call `speculate` last pointed at has actually fired.

        Removes it from `pending`, folds its output into the trajectory, and
        returns the resumed `Request`, unless the session is hung, in which
        case the trajectory moves to `hung` and this returns None: the caller
        (`Simulator._resume_from_tool_call`) must not enqueue anything in that
        case. Asserts the outstanding event was a tool return, never a tick,
        since a tick has no `pending` entry to remove.
        """
        assert self._last_kind is not None, "commit() called with nothing speculated"
        assert self._last_kind is AgentEventKind.TOOL_RETURN, (
            f"commit() expected a tool return, the outstanding event is a {self._last_kind!r}."
        )
        traj = self._last_advanced
        assert traj is not None, "commit() called with nothing speculated"
        del self.pending[traj.tid]
        traj.resume()
        self._last_advanced = None
        self._last_kind = None
        state = self.sessions[traj.tid]
        state.total_tokens = max(state.total_tokens, traj.request.prompt_len + traj.request.generated)
        if state.hang_state == SESSION_HUNG:
            self.hung[traj.tid] = traj
            self.held_request = traj.request
            return None
        self.held_request = None
        return traj.request

    def hold(self, traj: Trajectory) -> None:
        """Withhold a trajectory whose tool call has just returned.

        The mirror of `apply_hang` for a session that was not marked before its
        call fired, and the only way to reach the hung container from a commit:
        `commit` has already removed the trajectory from `pending` and folded
        the tool output into it, so by this point it is in neither container and
        `apply_hang` would only set `marked_for_hang`, which no `accept` is
        coming to honour.

        `hang_state` moves to hung, so a later `apply_continue` can release it;
        its tool has returned, which is what puts it in the ready continue tier.
        """
        state = self.sessions[traj.tid]
        state.hang_state = SESSION_HUNG
        self.hung[traj.tid] = traj

    def rollback(self) -> None:
        """`speculate` has no side effects to roll back."""
        self._last_advanced = None
        self._last_kind = None

    def next_event_time(self) -> float | None:
        """The earliest instant this component could produce an event, or None.

        Read-only, unlike `speculate`, which arms the outstanding pointer. A
        telemetry flush uses this as a lower bound on every future agent row.
        """
        times: list[float] = []
        if self.pending:
            times.append(min(traj.tool_wait.fire_time for traj in self.pending.values()))
        if self._next_tick is not None:
            times.append(self._next_tick)
        return min(times) if times else None
