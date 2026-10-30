"""The training system: the one component representing the training step
currently in progress, if any.

Unlike a `RolloutInstance` or `AgentProxy`, this component is not
continuously speculating: a training step's duration is a pure function of
the batch it was handed, priced once (by `Simulator._train_cycle`, unchanged)
the moment a batch is actually taken. Nothing else in the simulation can
change that number afterward, so once `start()` sets a deadline,
`advance_one_event` always returns that same, never-revised answer until it
fires. `undo_last_event`/`advance_to` are therefore never legitimately
called on this component -- they assert rather than silently no-op, so a
future bug that does call them fails loudly instead of masking one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainEvent:
    """The currently in-progress training step's known completion time."""

    t: float


class TrainingSystem:
    """The single training-layer participant in the engine's shared event
    queue. Idle (contributes nothing) until `start()` is called."""

    def __init__(self) -> None:
        self._deadline: float | None = None

    def start(self, deadline: float) -> None:
        """A batch was just taken and priced; `deadline` is the absolute
        simulated time the resulting training step will finish at."""
        assert self._deadline is None, "start() called while a training step is already in progress"
        self._deadline = deadline

    def advance_one_event(self) -> TrainEvent | None:
        if self._deadline is None:
            return None
        return TrainEvent(t=self._deadline)

    def commit_last_event(self) -> None:
        self._deadline = None

    def undo_last_event(self) -> None:
        raise AssertionError("TrainingSystem's speculation is never invalidated by anything else")

    def advance_to(self, t: float) -> None:
        raise AssertionError("TrainingSystem should never be asked to skip past its own deadline")
