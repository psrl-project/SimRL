"""The training system: the one component representing the training step
currently in progress, if any.

Unlike a `RolloutInstance` or `AgentProxy`, this component never speculates: a
training step's duration is a pure function of the batch it was handed, priced
once the moment that batch is actually taken. Nothing else in the simulation can
change that number afterward, so once `start()` records a step, `speculate`
returns that same, never-revised answer until it fires. That is why
`has_speculation` is permanently False and `rollback` asserts: see
`component/base.py` for the contract both are part of.

It holds the whole in-progress step, not just the deadline. A training step is
priced at its start (`Simulator._start_training`) but reported at its end
(`Simulator._finish_training`), so every value the report needs (the batch, the
cost estimate, the start time, the drop watermark) has to outlive the instant it
was priced. `TrainingStep` is where those values live, which is what lets the
firing event do its own work rather than forcing the engine loop to break out
and reach back into a caller's locals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ...cost.training import TrainingCostEstimate, TrainingWorkload
from ..base import Component, QueueEntry
from ..rollout.engine import ComponentKind, Request


@dataclass
class TrainingStep:
    """One training step, everything about it fixed when it started.

    Priced once, at the instant the batch was taken: nothing in the simulation
    can revise a step's duration once it is running, which is the property the
    whole component rests on.
    """

    batch: list[Request]
    """The requests being trained on. Already out of inventory."""
    deadline: float
    """Absolute time this step publishes at: start + handovers + recompute + train + sync."""
    started_at: float
    """When the batch was taken, for the train row's span."""
    dropped_before: int
    """`len(dropped)` at the start, so the row can report this step's own drops."""
    estimate: TrainingCostEstimate
    workload: TrainingWorkload
    train_time: float
    sync_time: float
    recompute_time: float
    total_tokens: int
    rollout_to_train_time: float
    """Colocated handover into this step, zero when disaggregated."""
    train_to_rollout_time: float
    """Colocated handover out of this step, zero when disaggregated."""
    n_interrupted: int
    """Requests a colocated step cut off when it took the GPUs, zero when disaggregated."""
    interrupted_reprefill_tokens: int
    """Context those requests must compute again once rollout has the GPUs back."""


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
        self._step: TrainingStep | None = None

    @property
    def is_idle(self) -> bool:
        """Whether no training step is running.

        The engine loop reads this to decide whether stopping for a ready batch
        is worth anything: a batch taken while a step is in progress could not
        be trained on anyway, since `start` refuses a second one.
        """
        return self._step is None

    @property
    def step(self) -> TrainingStep | None:
        """The in-progress step, or None while idle. Read it before `commit`,
        which clears it."""
        return self._step

    def start(self, step: TrainingStep) -> None:
        """A batch was just taken and priced."""
        assert self._step is None, "start() called while a training step is already in progress"
        self._step = step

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
        if self._step is None:
            return None
        return TrainEvent(t=self._step.deadline)

    def commit(self) -> Request | None:
        self._step = None
        return None

    def rollback(self) -> None:
        raise AssertionError("TrainingSystem's speculation is never invalidated by anything else")
