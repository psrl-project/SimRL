"""Kernel-node graph primitives shared by the training and rollout latency models.

The graph is data: a node carries a query or an explicit duration, a stream and
the nodes it waits for. The graph has no arithmetic beyond ordering, which keeps
construction testable without a GPU or a measured table.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, ClassVar


def _is_true_int(value: object) -> bool:
    """Return whether `value` is an `int` that is not a `bool`."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_positive(value: object) -> bool:
    """Return whether `value` is a finite float above zero."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value > 0.0


@dataclass(frozen=True)
class Stream:
    """Execution stream a kernel node runs on.

    A stream is an open identity, so a builder can create as many streams as the
    topology needs, for example one compute stream per pipeline stage. Nodes on
    equal streams serialize, nodes on different streams may overlap.

    Args:
        kind (str): Stream family, such as `"compute"` or `"comm"`.
        index (int): Instance of that family. Defaults to 0.

    Raises:
        ValueError: If `kind` is empty or `index` is not a non-negative integer.
    """

    COMPUTE: ClassVar[Stream]
    COMM: ClassVar[Stream]
    HOST: ClassVar[Stream]

    kind: str
    index: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError(f"Stream kind must be a non-empty string, got {self.kind!r}.")
        if not _is_true_int(self.index) or self.index < 0:
            raise ValueError(f"Stream index must be a non-negative integer, got {self.index!r}.")


Stream.COMPUTE = Stream("compute")
Stream.COMM = Stream("comm")
Stream.HOST = Stream("host")


class Phase(Enum):
    """Training phase a kernel node belongs to."""

    FORWARD = "forward"
    RECOMPUTE = "recompute"
    BACKWARD = "backward"
    SYNC = "sync"
    OPTIMIZER = "optimizer"


@dataclass(frozen=True)
class Unpriced:
    """A query placeholder for a node that exists in the graph but has no price yet.

    A node that carries it still takes part in coverage and scheduling, so a missing price is
    reported as a missing price rather than as a missing kernel.

    Args:
        reason (str): Why no price is available, such as the absent table.
    """

    reason: str

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("Unpriced reason must be a non-empty string.")


@dataclass(frozen=True)
class KernelNode:
    """One repeated kernel or an aggregate of identical kernels.

    Args:
        name (str): Unique node name.
        stream (Stream): Stream the node runs on.
        phase (Phase): Training phase the node belongs to.
        query (Any | None): Typed kernel query resolved by `GraphEvaluator`.
        family (str | None): Attribution bucket. Defaults to `name`.
        multiplier (int): Positive count of identical calls executed back to back
            on `stream`.
        depends_on (tuple[str, ...]): Nodes that must finish before this one starts.
        duration_s (float | None): Per-call seconds when the node has no query.
        scale (float): Fraction of the measured call this node executes, for work a
            parallel degree splits across ranks (ring attention's `1 / cp` share).
            Defaults to 1.0, a full measured call.
        origins (tuple[str, ...]): The logical operators this physical call covers. A fused
            kernel lists every source, so coverage can tell a fused call from a missing one.
            Empty means the node stands for itself.
        kernels (int): Physical kernels one price covers. A backend that splits one projection
            into a body and a reduce issues two kernels, and the table price was timed across
            the whole call, so the pair must not be counted as one kernel in coverage.
        surcharge_s (float): Seconds this call pays for a cost the kernel table cannot see. A
            kernel that streams a large weight also evicts whatever the preceding region left
            dirty in L2, and the write-back lands on its critical path. The charge belongs to
            this node because this node is the one that pays it, not to the region that
            dirtied the cache.

    Raises:
        ValueError: If the node is ambiguous or internally inconsistent.
    """

    name: str
    stream: Stream
    phase: Phase
    query: Any | None = None
    family: str | None = None
    multiplier: int = 1
    depends_on: tuple[str, ...] = ()
    duration_s: float | None = None
    scale: float = 1.0
    origins: tuple[str, ...] = ()
    kernels: int = 1
    surcharge_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Kernel node name must be non-empty.")
        if not _is_true_int(self.multiplier) or self.multiplier <= 0:
            raise ValueError(
                f"Kernel node {self.name!r} multiplier must be a positive integer, got {self.multiplier!r}."
            )
        if not _is_finite_positive(self.scale):
            raise ValueError(f"Kernel node {self.name!r} scale must be finite and positive, got {self.scale!r}.")
        if self.query is None and self.duration_s is None:
            raise ValueError(f"Kernel node {self.name!r} needs a query or an explicit duration.")
        if self.query is not None and self.duration_s is not None:
            raise ValueError(f"Kernel node {self.name!r} must not carry both a query and a duration.")
        if self.duration_s is not None and self.duration_s < 0.0:
            raise ValueError(f"Kernel node {self.name!r} duration must be non-negative, got {self.duration_s!r}.")
        if not math.isfinite(self.surcharge_s) or self.surcharge_s < 0.0:
            raise ValueError(
                f"Kernel node {self.name!r} surcharge must be finite and non-negative, got {self.surcharge_s!r}."
            )
        if self.name in self.depends_on:
            raise ValueError(f"Kernel node {self.name!r} depends on itself.")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"Kernel node {self.name!r} repeats a dependency.")
        if len(set(self.origins)) != len(self.origins):
            raise ValueError(f"Kernel node {self.name!r} repeats an origin.")
        if not _is_true_int(self.kernels) or self.kernels < 1:
            raise ValueError(
                f"Kernel node {self.name!r} kernel count must be a positive integer, got {self.kernels!r}."
            )

    @property
    def attribution(self) -> str:
        """Return the family this node's duration is charged to."""
        return self.family or self.name

    @property
    def claims(self) -> tuple[str, ...]:
        """Return the logical operators this node prices, itself when it lists none."""
        return self.origins or (self.name,)


@dataclass(frozen=True)
class ExecutionGraph:
    """A validated DAG of kernel nodes with explicit per-stream issue order.

    The order of `nodes` is the issue order within each stream, like the order of
    launches on a CUDA or NCCL stream. Nodes on different streams may be
    interleaved freely. Construction chains every node to the previous node on its
    stream, so `nodes` holds those implicit edges in `depends_on` afterwards.

    Args:
        nodes (tuple[KernelNode, ...]): Nodes in issue order.

    Raises:
        ValueError: If names are duplicated, a dependency is unknown, or the
            dependencies together with the per-stream issue order contain a cycle.
    """

    nodes: tuple[KernelNode, ...]

    def __post_init__(self) -> None:
        issued = tuple(self.nodes)
        self._validate_references(issued)
        object.__setattr__(self, "nodes", self._with_stream_order(issued))
        self.topological_order()

    @staticmethod
    def _validate_references(nodes: tuple[KernelNode, ...]) -> None:
        """Reject duplicate names and dependencies on unknown nodes.

        Args:
            nodes (tuple[KernelNode, ...]): The explicit graph before chaining.

        Raises:
            ValueError: If names are duplicated or a dependency is unknown.
        """
        counts = Counter(node.name for node in nodes)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"Execution graph node names must be unique, got duplicates: {duplicates}.")
        names = set(counts)
        for node in nodes:
            for dependency in node.depends_on:
                if dependency not in names:
                    raise ValueError(f"Execution graph node {node.name!r} depends on unknown node {dependency!r}.")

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

    def topological_order(self) -> tuple[KernelNode, ...]:
        """Return the nodes with every dependency before its dependents.

        Returns:
            tuple[KernelNode, ...]: A deterministic topological order. It does not
                preserve the per-stream issue order of `nodes`, which is already
                encoded as dependencies.

        Raises:
            ValueError: If the dependencies, including the per-stream issue order,
                contain a cycle.
        """
        by_name = {node.name: node for node in self.nodes}
        indegree = {node.name: 0 for node in self.nodes}
        dependents: dict[str, list[str]] = {node.name: [] for node in self.nodes}
        for node in self.nodes:
            for dependency in node.depends_on:
                indegree[node.name] += 1
                dependents[dependency].append(node.name)
        ready = deque(node.name for node in self.nodes if indegree[node.name] == 0)
        ordered: list[KernelNode] = []
        while ready:
            name = ready.popleft()
            ordered.append(by_name[name])
            for dependent in dependents[name]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
        if len(ordered) != len(self.nodes):
            remaining = sorted(name for name, degree in indegree.items() if degree > 0)
            raise ValueError(f"Execution graph contains a cycle among: {remaining}.")
        return tuple(ordered)
