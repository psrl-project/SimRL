"""Schedule kernel nodes on compute, communication and host streams.

A stream executes its nodes in issue order, like a CUDA or NCCL stream. A node
starts when every dependency has finished, and the previous node issued on its
stream counts as a dependency. `ExecutionGraph` adds that edge at construction, so
overlap is a property of the dependency graph, not a coefficient.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from .node import ExecutionGraph, KernelNode, Stream


@dataclass(frozen=True)
class NodeTiming:
    """One node's place on the timeline.

    Args:
        name (str): Node name.
        family (str): Attribution family.
        stream (Stream): Stream the node ran on.
        start_s (float): Start time in seconds.
        finish_s (float): Finish time in seconds.
        duration_s (float): Charged duration in seconds, multiplier included.
        slack_s (float): How late the node could start without moving `total_s`.
        waits_s (dict[str, float]): Per-dependency wait, the gap between a
            dependency's finish and this node's start. For a collective node
            whose dependencies are the per-rank producers, this is the per-rank
            wait the early ranks spend waiting for the join.
    """

    name: str
    family: str
    stream: Stream
    start_s: float
    finish_s: float
    duration_s: float
    slack_s: float = 0.0
    waits_s: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamWindow:
    """How one stream spent its span.

    Args:
        first_start_s (float): Start of the stream's first node.
        last_finish_s (float): Finish of the stream's last node.
        busy_s (float): Sum of the stream's charged durations.
    """

    first_start_s: float
    last_finish_s: float
    busy_s: float

    @property
    def span_s(self) -> float:
        """Return the time between the stream's first start and last finish."""
        return self.last_finish_s - self.first_start_s

    @property
    def idle_s(self) -> float:
        """Return the time inside the span in which the stream ran nothing."""
        return max(self.span_s - self.busy_s, 0.0)


@dataclass(frozen=True)
class ScheduleResult:
    """Timeline and critical-path attribution for one graph.

    Args:
        total_s (float): Critical-path latency in seconds.
        timings (tuple[NodeTiming, ...]): One entry per node, in the chained graph's
            topological order.
        raw_sum_s (float): Sum of every charged duration, including off-path work.
        off_path_s (float): `raw_sum_s - total_s`, the work not on the critical path. On a
            symmetric multi-rank graph this is mostly the other ranks' parallel work, so it
            is not waste. `streams` separates busy from idle time per stream.
        attribution (dict[str, float]): Critical-path seconds per family.
        critical_path (tuple[str, ...]): Node names on the traced critical path.
        streams (dict[Stream, StreamWindow]): Per-stream busy and idle time.
        unpriced (tuple[str, ...]): Nodes that carry no price, charged zero. A non-empty
            tuple means the estimate is incomplete rather than cheap.
        quotes (dict[str, CostQuote]): Per-node quotes, when the evaluator produced them.
    """

    total_s: float
    timings: tuple[NodeTiming, ...]
    raw_sum_s: float
    off_path_s: float
    attribution: dict[str, float]
    critical_path: tuple[str, ...]
    streams: dict[Stream, StreamWindow] = field(default_factory=dict)
    unpriced: tuple[str, ...] = ()
    quotes: dict[str, Any] = field(default_factory=dict)

    rank_windows: dict[int, StreamWindow] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """Return whether every node carried a price."""
        return not self.unpriced


_EPSILON = 1e-12

# The attribution bucket a rank's stream entry offset is charged to. It is not an operator, so
# it must not be folded into any family's time.
_ENTRY_LATENCY = "<entry>"


class StreamScheduler:
    """Turn a `ExecutionGraph` plus per-call durations into a timeline."""

    def schedule(
        self,
        graph: ExecutionGraph,
        durations: Mapping[str, float],
        *,
        stream_offsets: Mapping[Stream, float] | None = None,
    ) -> ScheduleResult:
        """Schedule a graph and attribute the critical path.

        The graph already carries the per-stream issue order as dependencies, so a
        node blocked on a dependency also holds back every later node on its stream.

        Args:
            graph (ExecutionGraph): Validated graph in per-stream issue order.
            durations (Mapping[str, float]): Per-call seconds keyed by node name.
                A node's charged duration is this value times its multiplier.
            stream_offsets (Mapping[Stream, float] | None): A start time a stream's first
                node is delayed by. A rank that enters the step late is modeled as starting
                late, so the collective that joins the ranks waits for the slower one and the
                cross-rank entry skew reaches the critical path. None means every stream
                starts at zero.

        Returns:
            ScheduleResult: The timeline, per-family attribution and critical path.

        Raises:
            ValueError: If a duration is missing, extra, negative or not finite, or if an
                offset is negative or not finite.
            RuntimeError: If the critical path cannot be attributed exactly.
        """
        offsets = dict(stream_offsets or {})
        for stream, offset in offsets.items():
            if not math.isfinite(offset) or offset < 0.0:
                raise ValueError(f"Stream offset for {stream!r} must be finite and non-negative, got {offset!r}.")
        order = graph.topological_order()
        names = {node.name for node in order}
        missing = sorted(names - set(durations))
        if missing:
            raise ValueError(f"Missing durations for nodes: {missing}.")
        extra = sorted(set(durations) - names)
        if extra:
            raise ValueError(f"Durations given for unknown nodes: {extra}.")

        finish_by_name: dict[str, float] = {}
        timings: list[NodeTiming] = []
        raw_sum = 0.0
        for node in order:
            base = float(durations[node.name])
            if not math.isfinite(base) or base < 0.0:
                raise ValueError(f"Node {node.name!r} duration must be finite and non-negative, got {base!r}.")
            duration = base * node.multiplier * node.scale
            # A node with no dependency is a stream root, so its stream's entry offset delays
            # it. A node with dependencies starts when they finish, and the offset has already
            # delayed the root that chains it.
            default_start = offsets.get(node.stream, 0.0) if not node.depends_on else 0.0
            start = max(
                (finish_by_name[dependency] for dependency in node.depends_on),
                default=default_start,
            )
            waits = {dependency: start - finish_by_name[dependency] for dependency in node.depends_on}
            finish = start + duration
            timings.append(
                NodeTiming(
                    name=node.name,
                    family=node.attribution,
                    stream=node.stream,
                    start_s=start,
                    finish_s=finish,
                    duration_s=duration,
                    waits_s=waits,
                )
            )
            finish_by_name[node.name] = finish
            raw_sum += duration

        total = max(finish_by_name.values(), default=0.0)
        successors: dict[str, list[str]] = {timing.name: [] for timing in timings}
        for node in order:
            for dependency in node.depends_on:
                successors[dependency].append(node.name)
        latest_start: dict[str, float] = {}
        for timing in reversed(timings):
            latest_finish = (
                min(latest_start[name] for name in successors[timing.name]) if successors[timing.name] else total
            )
            latest_start[timing.name] = latest_finish - timing.duration_s
        timings = [
            replace(
                timing,
                slack_s=max(latest_start[timing.name] - timing.start_s, 0.0),
            )
            for timing in timings
        ]
        by_name = {timing.name: timing for timing in timings}

        critical_path = self._critical_path(
            by_name=by_name,
            order=order,
            total=total,
        )
        attribution: dict[str, float] = {}
        for name in critical_path:
            timing = by_name[name]
            attribution[timing.family] = attribution.get(timing.family, 0.0) + timing.duration_s
        # The stream entry offset is time a rank spent not computing, so it is charged to its
        # own bucket rather than to any operator. Without this the attribution would not sum
        # to the makespan whenever a rank enters the step late.
        entry = by_name[critical_path[0]].start_s if critical_path else 0.0
        if entry > 0.0:
            attribution[_ENTRY_LATENCY] = attribution.get(_ENTRY_LATENCY, 0.0) + entry
        attributed = sum(attribution.values())
        if not math.isclose(attributed, total, rel_tol=1e-9, abs_tol=_EPSILON):
            raise RuntimeError(f"Critical-path attribution sums to {attributed!r}, expected {total!r}.")
        return ScheduleResult(
            total_s=total,
            timings=tuple(timings),
            raw_sum_s=raw_sum,
            off_path_s=max(raw_sum - total, 0.0),
            attribution=attribution,
            critical_path=critical_path,
            streams=self._stream_windows(timings),
        )

    @staticmethod
    def _stream_windows(timings: Sequence[NodeTiming]) -> dict[Stream, StreamWindow]:
        """Summarize each stream's first start, last finish and busy time.

        Args:
            timings (Sequence[NodeTiming]): Every node's place on the timeline.

        Returns:
            dict[Stream, StreamWindow]: One window per stream that ran a node.
        """
        first: dict[Stream, float] = {}
        last: dict[Stream, float] = {}
        busy: dict[Stream, float] = {}
        for timing in timings:
            stream = timing.stream
            first[stream] = min(first.get(stream, timing.start_s), timing.start_s)
            last[stream] = max(last.get(stream, timing.finish_s), timing.finish_s)
            busy[stream] = busy.get(stream, 0.0) + timing.duration_s
        return {stream: StreamWindow(first[stream], last[stream], busy[stream]) for stream in first}

    @staticmethod
    def _critical_path(
        *,
        by_name: Mapping[str, NodeTiming],
        order: Sequence[KernelNode],
        total: float,
    ) -> tuple[str, ...]:
        """Trace one zero-slack chain from the last finishing node.

        Dependencies include the implicit same-stream edges added by
        `ExecutionGraph`, so the path follows the real issue order.

        Args:
            by_name (Mapping[str, NodeTiming]): Timings after slack is computed.
            order (Sequence[KernelNode]): Chained nodes in topological order.
            total (float): Makespan in seconds.

        Returns:
            tuple[str, ...]: Node names from the start of the chain to its end.

        Raises:
            RuntimeError: If a node starts later than every predecessor's finish.
        """
        if total <= 0.0:
            return ()
        node_by_name = {node.name: node for node in order}
        current = max(
            (timing for timing in by_name.values()),
            key=lambda timing: timing.finish_s,
        )
        chain: list[str] = []
        while True:
            chain.append(current.name)
            # A node with no dependency is a stream root, which may start at a non-zero entry
            # offset. Termination depends on the dependency, not on the start time.
            if not node_by_name[current.name].depends_on:
                break
            predecessor = next(
                (
                    name
                    for name in node_by_name[current.name].depends_on
                    if name in by_name and abs(by_name[name].finish_s - current.start_s) <= _EPSILON
                ),
                None,
            )
            if predecessor is None:
                raise RuntimeError(f"Node {current.name!r} has no predecessor at its start time.")
            current = by_name[predecessor]
        chain.reverse()
        return tuple(chain)
