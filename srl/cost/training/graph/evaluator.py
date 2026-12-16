"""Resolve kernel queries and schedule the resulting graph.

The evaluator is the only place that knows how a typed query reaches
`KernelDatabase`. Keeping that dispatch here lets graph builders stay data-only
and lets tests substitute a resolver without a measured table.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

from srl.cost.kernel.database import (
    AttentionQuery,
    CommQuery,
    ElementwiseQuery,
    GdnQuery,
    GdnScanQuery,
    GdnTrainingQuery,
    GemmQuery,
    HfAttentionQuery,
    HfElementwiseQuery,
    MoeQuery,
    OptimizerQuery,
    TrainingAttentionQuery,
)

from .nodes import TrainingGraph
from .scheduler import ScheduleResult, StreamScheduler


class QueryResolver(Protocol):
    """Return one kernel query's latency in seconds."""

    def __call__(self, query: Any) -> float:
        """Resolve one query."""
        ...


class _DatabaseResolver:
    """Dispatch each typed query to the matching `KernelDatabase` method."""

    def __init__(self, database: Any) -> None:
        self._database = database

    def __call__(self, query: Any) -> float:
        if isinstance(query, GemmQuery):
            return self._database.query_gemm(query)
        if isinstance(query, AttentionQuery):
            return self._database.query_attention(query)
        if isinstance(query, TrainingAttentionQuery):
            return self._database.query_training_attention(query)
        if isinstance(query, HfAttentionQuery):
            return self._database.query_hf_attention(query)
        if isinstance(query, HfElementwiseQuery):
            return self._database.query_hf_elementwise(query)
        if isinstance(query, ElementwiseQuery):
            return self._database.query_elementwise(query)
        if isinstance(query, GdnTrainingQuery):
            return self._database.query_gdn_training(query)
        if isinstance(query, GdnScanQuery):
            return self._database.query_gdn_scan(query)
        if isinstance(query, GdnQuery):
            return self._database.query_gdn(query)
        if isinstance(query, MoeQuery):
            return self._database.query_moe(query)
        if isinstance(query, OptimizerQuery):
            return self._database.query_optimizer(query)
        if isinstance(query, CommQuery):
            return self._database.query_comm(query)
        raise TypeError(f"Unsupported kernel query type {type(query).__name__!r}.")


class GraphEvaluator:
    """Resolve every node's query and schedule the graph."""

    def __init__(self, resolve: QueryResolver) -> None:
        self._resolve = resolve

    @classmethod
    def from_database(cls, database: Any) -> GraphEvaluator:
        """Build an evaluator backed by a `KernelDatabase`."""
        return cls(_DatabaseResolver(database))

    def evaluate(self, graph: TrainingGraph) -> ScheduleResult:
        """Resolve node durations and return the schedule.

        Args:
            graph (TrainingGraph): Validated kernel graph.

        Returns:
            ScheduleResult: Timeline and critical-path attribution.

        Raises:
            ValueError: If a resolved or explicit duration is invalid.
        """
        durations: dict[str, float] = {}
        for node in graph.nodes:
            if node.query is not None:
                base = float(self._resolve(node.query))
            else:
                assert node.duration_s is not None, (
                    f"Node {node.name!r} without a query must carry a duration."
                )
                base = float(node.duration_s)
            if not math.isfinite(base) or base < 0.0:
                raise ValueError(
                    f"Node {node.name!r} duration must be finite and non-negative, "
                    f"got {base!r}."
                )
            durations[node.name] = base
        return StreamScheduler().schedule(graph, durations)
