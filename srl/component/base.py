"""What it takes to be a participant in the engine's shared event queue.

Three kinds of component share that queue -- one `RolloutInstance` per fleet
member, the single `TrainingSystem`, the single `AgentProxy` -- and the loop in
`simulator.py::_run_engine` treats all three the same way: ask what fires next,
then either accept that answer or take it back. This module writes that contract
down once instead of leaving it implied by three classes that happen to have
matching method names.

A component is not required to be cheap, pure, or time-indexed. Producing a
rollout instance's next event *executes* it (tokens generated, KV allocated,
`t_local` moved) because the next event's time cannot be calculated, only tried,
while the other two only scan. That asymmetry is why `commit` and `rollback`
exist at all, and why the verb here is `speculate` rather than something that
sounds free.

Deliberately absent: `advance_to`. Fast-forwarding a clock to a common instant
is a rollout-instance operation. The other two store absolute times, so they
have no clock to move, and alignment is not part of being a component.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Protocol

from .rollout.engine import ComponentKind, Request


class QueuedEvent(Protocol):
    """The only thing the shared queue itself reads off an event: when it fires.

    Structural rather than a base class because the three event types have
    nothing else in common and should not be forced to: an `EngineEvent` carries
    completions and a preemption flag, a `TrainEvent` carries only its deadline,
    an `AgentEvent` carries the trajectory id whose tool call returned.
    """

    t: float


QueueEntry = tuple[float, ComponentKind, int]
"""One entry in the shared queue: when, what kind, which member of that kind.

Ordered by time first, so `heapq` yields the next event regardless of kind. The
other two fields break ties deterministically and say who to go ask.
"""


class Component(ABC):
    """One participant in the engine's shared event queue.

    Usage:
        event = component.speculate()        # None when it has nothing pending
        if event is not None:
            heapq.heappush(queue, (event.t, component.kind, component.cid))
        ...
        resumed = component.commit()         # its event reached the queue head
        # or
        component.rollback()                 # something else invalidated it
    """

    kind: ClassVar[ComponentKind]
    """Which of the three classes this is. Half of a queue entry's identity."""

    cid: int
    """Which member of that class. A rollout instance's own id, 0 for both
    singletons -- they need a value only because a queue entry has that slot."""

    @property
    @abstractmethod
    def has_speculation(self) -> bool:
        """Whether an event this component produced is still undecided.

        "Undecided" is not "not yet executed": a rollout instance's pending
        event has already run, and this is what says there is something to take
        back. Whoever invalidates a component must roll back exactly those whose
        answer this returns True for.
        """

    @abstractmethod
    def speculate(self, version: int, bound: QueueEntry | None = None) -> QueuedEvent | None:
        """Produce the event this component expects to fire next, or None if it
        has nothing pending.

        Idempotent: while a speculation is outstanding, repeated calls return
        that same event rather than producing another. The loop relies on this
        to re-ask a component it has not invalidated.

        Args:
            version: The current weight version. A component that generates
                tokens tags them with it. The other two ignore it.
            bound: The earliest event any *other* component currently has
                pending, which is how far this one may run uninterrupted. None
                means "produce exactly one event, do not run on". A component
                whose event is a single instant rather than a run of them
                ignores it.
        """

    @abstractmethod
    def commit(self) -> Request | None:
        """Accept the outstanding speculation: it reached the queue head and
        really happened.

        Returns:
            The request this component is handing back to the router, if the
            event produced one. Only `AgentProxy` does -- a returning tool call
            puts its trajectory's request back in play. A rollout instance's
            completions travel on the event itself, not through here.
        """

    @abstractmethod
    def rollback(self) -> None:
        """Discard the outstanding speculation, restoring whatever producing it
        changed.

        Only ever called when `has_speculation` is True. A component that never
        speculates may assert here rather than no-op, so that a loop which
        wrongly includes it fails loudly.
        """
