"""Kernel-node graph primitives for training latency composition.

The graph is data: a node carries a query or an explicit duration, a stream and
the nodes it waits for. The graph has no arithmetic beyond ordering, which keeps
construction testable without a GPU or a measured table.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Stream(Enum):
    """Execution stream a kernel node runs on."""

    COMPUTE = "compute"
    COMM = "comm"
    HOST = "host"


class Phase(Enum):
    """Training phase a kernel node belongs to."""

    FORWARD = "forward"
    RECOMPUTE = "recompute"
    BACKWARD = "backward"
    SYNC = "sync"
    OPTIMIZER = "optimizer"


@dataclass(frozen=True)
class KernelNode:
    """One repeated kernel or an aggregate of identical kernels.

    Args:
        name (str): Unique node name.
        stream (Stream): Stream the node runs on.
        phase (Phase): Training phase the node belongs to.
        query (Any | None): Typed kernel query resolved by `GraphEvaluator`.
        family (str | None): Attribution bucket. Defaults to `name`.
        multiplier (int): Identical calls executed back to back on `stream`.
        depends_on (tuple[str, ...]): Nodes that must finish before this one starts.
        duration_s (float | None): Per-call seconds when the node has no query.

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

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Kernel node name must be non-empty.")
        if self.multiplier <= 0:
            raise ValueError(
                f"Kernel node {self.name!r} multiplier must be positive, got "
                f"{self.multiplier!r}."
            )
        if self.query is None and self.duration_s is None:
            raise ValueError(
                f"Kernel node {self.name!r} needs a query or an explicit duration."
            )
        if self.query is not None and self.duration_s is not None:
            raise ValueError(
                f"Kernel node {self.name!r} must not carry both a query and a "
                f"duration."
            )
        if self.duration_s is not None and self.duration_s < 0.0:
            raise ValueError(
                f"Kernel node {self.name!r} duration must be non-negative, got "
                f"{self.duration_s!r}."
            )
        if self.name in self.depends_on:
            raise ValueError(f"Kernel node {self.name!r} depends on itself.")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"Kernel node {self.name!r} repeats a dependency.")

    @property
    def attribution(self) -> str:
        """Return the family this node's duration is charged to."""
        return self.family or self.name


@dataclass(frozen=True)
class TrainingGraph:
    """A validated DAG of kernel nodes.

    Args:
        nodes (tuple[KernelNode, ...]): Nodes in any order.

    Raises:
        ValueError: If names are duplicated, a dependency is unknown, or the graph
            contains a cycle.
    """

    nodes: tuple[KernelNode, ...]

    def __post_init__(self) -> None:
        self.topological_order()

    def topological_order(self) -> tuple[KernelNode, ...]:
        """Return the nodes with every dependency before its dependents.

        Returns:
            tuple[KernelNode, ...]: A deterministic topological order.

        Raises:
            ValueError: If names are duplicated, a dependency is unknown, or the
                graph contains a cycle.
        """
        counts = Counter(node.name for node in self.nodes)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(
                f"Training graph node names must be unique, got duplicates: "
                f"{duplicates}."
            )
        by_name = {node.name: node for node in self.nodes}
        indegree = {node.name: 0 for node in self.nodes}
        dependents: dict[str, list[str]] = {node.name: [] for node in self.nodes}
        for node in self.nodes:
            for dependency in node.depends_on:
                if dependency not in by_name:
                    raise ValueError(
                        f"Training graph node {node.name!r} depends on unknown node "
                        f"{dependency!r}."
                    )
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
            raise ValueError(f"Training graph contains a cycle among: {remaining}.")
        return tuple(ordered)
