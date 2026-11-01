"""The training system: the one component representing the training step
currently in progress, if any.

Unlike a `RolloutInstance` or `AgentProxy`, this component never speculates: a
training step's duration is a pure function of the batch it was handed, priced
once (by `Simulator._train_cycle`, unchanged) the moment a batch is actually
taken. Nothing else in the simulation can change that number afterward, so once
`start()` sets a deadline, `speculate` returns that same, never-revised answer
until it fires. That is why `has_speculation` is permanently False and
`rollback` asserts: see `component/base.py` for the contract both are part of.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..base import Component, QueueEntry
from ..rollout.engine import ComponentKind, Request


@dataclass
class TrainEvent:
    """The currently in-progress training step's known completion time."""

    t: float


class TrainingSystem(Component):
    """The single training-layer participant in the engine's shared event
    queue. Idle (contributes nothing) until `start()` is called."""

    kind: ClassVar[ComponentKind] = ComponentKind.TRAINING_SYSTEM

    def __init__(self) -> None:
        self.cid = 0
        self._deadline: float | None = None

    def start(self, deadline: float) -> None:
        """A batch was just taken and priced; `deadline` is the absolute
        simulated time the resulting training step will finish at."""
        assert self._deadline is None, "start() called while a training step is already in progress"
        self._deadline = deadline

    @property
    def has_speculation(self) -> bool:
        """Always False: a scheduled deadline is a known fact, not a guess.

        A running step's event is outstanding, but no other component can revise
        it, so there is never anything here for an invalidation to take back.
        An invalidation loop keyed on this therefore skips the training system
        without needing to know that it should.
        """
        return False

    def speculate(self, version: int, bound: QueueEntry | None = None) -> TrainEvent | None:
        """Both arguments are ignored: a training step generates no tokens, and
        its event is one instant rather than a run that could be cut short."""
        if self._deadline is None:
            return None
        return TrainEvent(t=self._deadline)

    def commit(self) -> Request | None:
        self._deadline = None
        return None

    def rollback(self) -> None:
        raise AssertionError("TrainingSystem's speculation is never invalidated by anything else")
