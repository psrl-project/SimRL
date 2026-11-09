"""Schedule kernel nodes on compute, communication and host streams.

A node starts when its stream is free and every dependency has finished. Overlap
is therefore a property of the dependency graph, not a coefficient. Critical-path
attribution is added in Task 3.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .nodes import KernelNode, Stream, TrainingGraph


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
    """

    name: str
    family: str
    stream: Stream
    start_s: float
    finish_s: float
    duration_s: float
    slack_s: float = 0.0


@dataclass(frozen=True)
class ScheduleResult:
    """Timeline and critical-path attribution for one graph.

    Args:
        total_s (float): Critical-path latency in seconds.
        timings (tuple[NodeTiming, ...]): One entry per node, in schedule order.
        raw_sum_s (float): Sum of every charged duration, including off-path work.
        off_path_s (float): `raw_sum_s - total_s`, the work not on the critical path.
        attribution (dict[str, float]): Critical-path seconds per family.
        critical_path (tuple[str, ...]): Node names on the traced critical path.
    """

    total_s: float
    timings: tuple[NodeTiming, ...]
    raw_sum_s: float
    off_path_s: float
    attribution: dict[str, float]
    critical_path: tuple[str, ...]


class StreamScheduler:
    """Turn a `TrainingGraph` plus per-call durations into a timeline."""

    def schedule(
        self,
        nodes: Sequence[KernelNode],
        durations: Mapping[str, float],
    ) -> ScheduleResult:
        """Schedule nodes and report the makespan.

        Args:
            nodes (Sequence[KernelNode]): Nodes in any order.
            durations (Mapping[str, float]): Per-call seconds keyed by node name.
                A node's charged duration is this value times its multiplier.

        Returns:
            ScheduleResult: The timeline. `attribution` and `critical_path` are
                populated by Task 3.

        Raises:
            ValueError: If a duration is missing, extra, negative or not finite.
        """
        graph = TrainingGraph(tuple(nodes))
        order = graph.topological_order()
        names = {node.name for node in order}
        missing = sorted(names - set(durations))
        if missing:
            raise ValueError(f"Missing durations for nodes: {missing}.")
        extra = sorted(set(durations) - names)
        if extra:
            raise ValueError(f"Durations given for unknown nodes: {extra}.")

        finish_by_name: dict[str, float] = {}
        stream_free = {stream: 0.0 for stream in Stream}
        timings: list[NodeTiming] = []
        raw_sum = 0.0
        for node in order:
            base = float(durations[node.name])
            if not math.isfinite(base) or base < 0.0:
                raise ValueError(
                    f"Node {node.name!r} duration must be finite and non-negative, "
                    f"got {base!r}."
                )
            duration = base * node.multiplier
            dependency_finish = max(
                (finish_by_name[dependency] for dependency in node.depends_on),
                default=0.0,
            )
            start = max(stream_free[node.stream], dependency_finish)
            finish = start + duration
            timings.append(
                NodeTiming(
                    name=node.name,
                    family=node.attribution,
                    stream=node.stream,
                    start_s=start,
                    finish_s=finish,
                    duration_s=duration,
                )
            )
            finish_by_name[node.name] = finish
            stream_free[node.stream] = finish
            raw_sum += duration

        total = max(finish_by_name.values(), default=0.0)
        return ScheduleResult(
            total_s=total,
            timings=tuple(timings),
            raw_sum_s=raw_sum,
            off_path_s=max(raw_sum - total, 0.0),
            attribution={},
            critical_path=(),
        )
