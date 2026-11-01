"""The agent proxy: the one component that owns every trajectory currently
parked for a simulated tool call.

Shaped like a `RolloutInstance` on purpose: an instance manages a set of
running/waiting requests but contributes at most one speculative event to the
engine's shared queue at a time; `AgentProxy` manages a set of pending
trajectories and contributes at most one speculative event the same way. A
turn parking is a dispatch to this component, exactly as placing a request
onto an instance is a dispatch to that one -- which is what lets the engine
loop's existing "something was dispatched, reseed" rule cover trajectories
parking for free, with no separate mechanism.

See `component/base.py` for the contract it shares with the other two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..base import Component, QueueEntry
from ..rollout.engine import ComponentKind, Request
from .trajectory import Trajectory


@dataclass
class AgentEvent:
    """The one pending tool call `AgentProxy` currently expects to fire next."""

    t: float
    tid: int


class AgentProxy(Component):
    """The single agent-layer participant in the engine's shared event queue.

    `speculate` is pure computation (scan `pending`, return the earliest) with
    no side effects, so unlike a `RolloutInstance` there is no undo log:
    `rollback` just forgets the speculative pointer. Its answer still goes stale
    the same way an instance's does, which is why it is a speculation at all.

    There is deliberately no `advance_to`. Every pending call stores an absolute
    `fire_time`, computed from the global clock when the turn parked, so nothing
    here accumulates with time and there is no clock to fast-forward. Aligning
    the fleet to a common instant is a rollout-instance operation, and this
    component takes no part in it. The invariant a fast-forward would have
    checked (never skip past a pending call) is already guaranteed by the shared
    queue's ordering, which pops this component's entry first.
    """

    kind: ClassVar[ComponentKind] = ComponentKind.AGENT_PROXY

    def __init__(self) -> None:
        self.cid = 0
        self.pending: dict[int, Trajectory] = {}
        self._last_advanced: Trajectory | None = None

    def add_call(self, traj: Trajectory, now: float) -> bool:
        """A turn on `traj` just ended. Parks it for its next turn if any
        remain, registering it here, and returns whether that happened --
        the caller must treat a False return as a real completion, not a
        park.
        """
        if not traj.park_for_next_turn(now):
            return False
        self.pending[traj.tid] = traj
        return True

    @property
    def has_speculation(self) -> bool:
        """Whether a pending call has been handed to the queue and not yet
        decided. Nothing was mutated to produce it, so taking it back is just
        dropping the pointer."""
        return self._last_advanced is not None

    def speculate(self, version: int, bound: QueueEntry | None = None) -> AgentEvent | None:
        """The earliest-firing pending call, or None if nothing is parked.

        Both arguments are ignored: a tool call generates no tokens, and its
        event is one instant rather than a run that could be cut short.

        Idempotent while `pending` is unchanged, since every `fire_time` is an
        absolute instant: re-asking returns the same call. A caller that has
        just changed `pending` must `rollback` first, so that the answer it gets
        is the new one rather than a reaffirmation of the old
        (`Simulator._refresh_agent_proxy_event`).
        """
        if not self.pending:
            self._last_advanced = None
            return None
        traj = min(self.pending.values(), key=lambda t: t.tool_wait.fire_time)
        self._last_advanced = traj
        return AgentEvent(t=traj.tool_wait.fire_time, tid=traj.tid)

    def commit(self) -> Request:
        """The call `speculate` last pointed at has actually fired: remove it
        from `pending`, fold its output into the trajectory, and return the
        resumed `Request`. Routing it onward is the caller's job.
        """
        traj = self._last_advanced
        assert traj is not None, "commit() called with nothing speculated"
        del self.pending[traj.tid]
        traj.resume()
        self._last_advanced = None
        return traj.request

    def rollback(self) -> None:
        """`speculate` has no side effects to roll back."""
        self._last_advanced = None
