"""Schedule kernel nodes on compute, communication and host streams.

A stream executes its nodes in issue order, like a CUDA or NCCL stream. A node
starts when every dependency has finished, and the previous node issued on its
stream counts as a dependency. Overlap is therefore a property of the dependency
graph, not a coefficient. Critical-path attribution is added in Task 3.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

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

        The order of `nodes` is the issue order within each stream. Each node
        implicitly depends on the previous node on its stream, so a node blocked on
        a dependency also holds back every later node on that stream. A cycle
        created by that order is rejected by `TrainingGraph`.

        Args:
            nodes (Sequence[KernelNode]): Nodes in issue order. Nodes on different
                streams may be interleaved freely.
            durations (Mapping[str, float]): Per-call seconds keyed by node name.
                A node's charged duration is this value times its multiplier.

        Returns:
            ScheduleResult: The timeline. `attribution` and `critical_path` are
                populated by Task 3.

        Raises:
            ValueError: If names are duplicated, a dependency is unknown, the graph
                or the issue order contains a cycle, or a duration is missing,
                extra, negative or not finite.
        """
        issued = tuple(nodes)
        # Validate the explicit graph first so names and dependencies fail clearly.
        TrainingGraph(issued)
        order = TrainingGraph(self._with_stream_order(issued)).topological_order()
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
                raise ValueError(
                    f"Node {node.name!r} duration must be finite and non-negative, "
                    f"got {base!r}."
                )
            duration = base * node.multiplier
            start = max(
                (finish_by_name[dependency] for dependency in node.depends_on),
                default=0.0,
            )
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

    @staticmethod
    def _with_stream_order(nodes: tuple[KernelNode, ...]) -> tuple[KernelNode, ...]:
        """Chain each node to the previous node issued on the same stream.

        Args:
            nodes (tuple[KernelNode, ...]): Nodes in issue order.

        Returns:
            tuple[KernelNode, ...]: The nodes with the stream-order dependency added.
        """
        previous: dict[Stream, str] = {}
        chained: list[KernelNode] = []
        for node in nodes:
            prior = previous.get(node.stream)
            chained_node = node
            if prior is not None and prior not in node.depends_on:
                chained_node = replace(node, depends_on=(*node.depends_on, prior))
            previous[node.stream] = node.name
            chained.append(chained_node)
        return tuple(chained)
