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
"""

from __future__ import annotations

from dataclasses import dataclass

from .trajectory import Trajectory


@dataclass
class AgentEvent:
    """The one pending tool call `AgentProxy` currently expects to fire next."""

    t: float
    tid: int


class AgentProxy:
    """The single agent-layer participant in the engine's shared event queue.

    `advance_one_event` is pure computation (scan `pending`, return the
    earliest) with no side effects, so unlike a `RolloutInstance` there is no
    undo log: `undo_last_event` just forgets the speculative pointer.

    There is deliberately no `advance_to`. Every pending call stores an absolute
    `fire_time`, computed from the global clock when the turn parked, so nothing
    here accumulates with time and there is no clock to fast-forward. Aligning
    the fleet to a common instant is a rollout-instance operation, and this
    component takes no part in it. The invariant a fast-forward would have
    checked (never skip past a pending call) is already guaranteed by the shared
    queue's ordering, which pops this component's entry first.
    """

    def __init__(self) -> None:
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

    def advance_one_event(self) -> AgentEvent | None:
        """The earliest-firing pending call, or None if nothing is parked."""
        if not self.pending:
            self._last_advanced = None
            return None
        traj = min(self.pending.values(), key=lambda t: t.tool_wait.fire_time)
        self._last_advanced = traj
        return AgentEvent(t=traj.tool_wait.fire_time, tid=traj.tid)

    def commit_last_event(self):
        """The call `advance_one_event` last pointed at has actually fired:
        remove it from `pending`, fold its output into the trajectory, and
        return the resumed `Request`. Routing it onward is the caller's job.
        """
        traj = self._last_advanced
        assert traj is not None, "commit_last_event() called with nothing advanced"
        del self.pending[traj.tid]
        traj.resume()
        self._last_advanced = None
        return traj.request

    def undo_last_event(self) -> None:
        """`advance_one_event` has no side effects to roll back."""
        self._last_advanced = None
