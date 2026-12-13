"""The step estimate the workflow layer consumes.

A schedule result is a latency. The workflow needs moments: when a step's device work finished,
when a sample became consumable, when training could start. Each moment also needs to say which
window it measured, because the same batch has two durations. The host waits for a result, and
the device computes it. Scoring a prediction against the wrong one turns a 0.94 percent error
into an 8.96 percent error, which is what the timing-boundary experiment found.

So a `CompletionEvent` carries its `TimingWindow` rather than assuming one, and `StepEstimate`
marks whether the estimate is complete. An incomplete estimate is not a cheap one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .node import ExecutionGraph
from .quote import TimingWindow
from .scheduler import ScheduleResult, StreamWindow


@dataclass(frozen=True)
class CompletionEvent:
    """One moment the workflow layer consumes.

    Args:
        kind (str): What completed. `forward_done` is the device finishing the forward pass,
            `logits_done` the logits projection, `sample_ready` the host having a consumable
            sample, `training_start` the training step being able to begin.
        at_s (float): The moment, in seconds from the start of the step.
        window (TimingWindow): Which window `at_s` measures. A device kernel union does not
            include a host wait, and a host sync does not include device overlap.
        request_ids (tuple[str, ...]): The requests this event covers, so a sample can be
            traced back to the batch that produced it.
    """

    kind: str
    at_s: float
    window: TimingWindow
    request_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("Completion event kind must be a non-empty string.")
        if self.at_s < 0.0:
            raise ValueError(f"Completion event time must be non-negative, got {self.at_s!r}.")


@dataclass(frozen=True)
class StepEstimate:
    """What one step costs, how the time split across ranks, and when work becomes usable.

    Args:
        instance_id (str): The instance this step belongs to.
        step_id (int): The instance-local step ordinal.
        device_s (float): The device critical path, the slowest rank's kernel window.
        window (TimingWindow): The window every device moment in `events` measures. A caller
            that models host time sets this and states whether host work is included.
        per_rank (dict[int, StreamWindow]): Per-rank window, so a rank that spends its span
            waiting is distinguishable from one that spends it computing.
        events (tuple[CompletionEvent, ...]): The moments the workflow layer consumes.
        attribution (dict[str, float]): Critical-path seconds per family.
        unpriced (tuple[str, ...]): Nodes with no price, charged zero. Non-empty means the
            estimate is incomplete, not that the step is fast.
        unrecorded (dict[str, int]): Operator families the backend issues that the semantic
            graph does not place, with their per-layer counts.
        schedule (ScheduleResult | None): The full schedule, for a diagnosis that needs a node.
    """

    instance_id: str
    step_id: int
    device_s: float
    window: TimingWindow
    per_rank: dict[int, StreamWindow] = field(default_factory=dict)
    events: tuple[CompletionEvent, ...] = ()
    attribution: dict[str, float] = field(default_factory=dict)
    unpriced: tuple[str, ...] = ()
    unrecorded: dict[str, int] = field(default_factory=dict)
    schedule: ScheduleResult | None = None

    def __post_init__(self) -> None:
        if not self.instance_id:
            raise ValueError("Step estimate instance id must be a non-empty string.")
        if self.step_id < 0:
            raise ValueError(f"Step estimate step id must be non-negative, got {self.step_id!r}.")
        if self.device_s < 0.0:
            raise ValueError(f"Step estimate device time must be non-negative, got {self.device_s!r}.")

    @property
    def complete(self) -> bool:
        """Return whether every node was priced and every issued family was placed."""
        return not self.unpriced and not self.unrecorded

    def event(self, kind: str) -> CompletionEvent:
        """Return the first event of one kind.

        Args:
            kind (str): The event kind to look up.

        Returns:
            CompletionEvent: The matching event.

        Raises:
            KeyError: If the step produced no event of that kind.
        """
        for event in self.events:
            if event.kind == kind:
                return event
        raise KeyError(f"Step estimate has no {kind!r} event.")


def step_estimate(
    graph: ExecutionGraph,
    result: ScheduleResult,
    *,
    instance_id: str,
    step_id: int,
    request_ids: tuple[str, ...] = (),
    window: TimingWindow = TimingWindow.KERNEL_UNION,
    unrecorded: dict[str, int] | None = None,
    logits_s: float | None = None,
) -> StepEstimate:
    """Turn a schedule into the moments the workflow layer consumes.

    The forward pass ends when the last node finishes, which is the slowest rank's kernel
    window because the graph already charges each rank's work on its own stream. The event
    states that window, so a caller comparing it against a host-side measurement is comparing
    two different quantities knowingly rather than by accident.

    Args:
        graph (ExecutionGraph): The scheduled physical graph.
        result (ScheduleResult): Its timeline.
        instance_id (str): The instance the step belongs to.
        step_id (int): The instance-local step ordinal.
        request_ids (tuple[str, ...]): Requests this step covers.
        window (TimingWindow): The window the device time measures.
        unrecorded (dict[str, int] | None): Families the backend issues that the graph omits.
        logits_s (float | None): The logits projection's device time when the graph does not
            place it. The decode trace ends at the last per-layer reduction, so a whole-step
            estimate must add this to reach the moment a sample exists. None means the graph
            already includes it or the caller models only the forward pass.

    Returns:
        StepEstimate: The estimate with its completion events and per-rank windows.
    """
    per_rank = result.rank_windows or {
        stream.index: window_
        for stream, window_ in result.streams.items()
        if stream.kind == "compute"
    }
    events = [
        CompletionEvent(kind="forward_done", at_s=result.total_s, window=window, request_ids=request_ids),
    ]
    device_s = result.total_s
    if logits_s is not None:
        device_s = result.total_s + logits_s
        events.append(
            CompletionEvent(kind="logits_done", at_s=device_s, window=window, request_ids=request_ids)
        )
    return StepEstimate(
        instance_id=instance_id,
        step_id=step_id,
        device_s=device_s,
        window=window,
        per_rank=per_rank,
        events=tuple(events),
        attribution=result.attribution,
        unpriced=result.unpriced,
        unrecorded=dict(unrecorded or {}),
        schedule=result,
    )
